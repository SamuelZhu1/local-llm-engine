"""kgen: graph passes, layouts, and every generated kernel on an OpenCL
device (PoCL's CPU device in CI) against a numpy reference."""
import os
import random

import numpy as np
import pytest

from kgen import codegen, compile as kcompile, passes, reference as R, schedule, tune
from kgen.ir import build_graph
from kgen.layout import from_tiled16, quantize_q8, to_tiled16
from kgen.model import ModelConfig

QWEN = ModelConfig(24, 896, 4864, 14, 2, 64, 151936)
TINY = ModelConfig(2, 128, 256, 4, 2, 32, 512)
SMALL = ModelConfig(1, 256, 512, 4, 2, 64, 1024)   # Qwen's head_dim, small widths


def layer_ops(prog, mode):
    return [ln["kernel"] for ln in prog.programs[mode]["layer"]]


# ---------------------------------------------------------------- passes --

def test_unfused_layer_is_twelve_launches():
    p = kcompile.compile_model(QWEN, fuse=False)
    assert len(p.programs["decode"]["layer"]) == 12
    assert p.launches("decode") == 1 + 24 * 12 + 2


def test_fused_decode_layer_is_five_launches():
    p = kcompile.compile_model(QWEN, fuse=True)
    assert layer_ops(p, "decode") == [
        "mv_wqkv_rms_bias_rope", "attention", "mv_wo_res", "mv_wgu_rms_swiglu", "mv_wd_res"]


def test_pair_epilogues_stay_out_of_gemm():
    log = []
    g = passes.fuse(build_graph(QWEN, "prefill"), log)
    ops = [n.op for n in g.layer]
    assert "rope_kv" in ops and "swiglu" in ops
    assert any("not fusing swiglu into GEMM" in m for m in log)


def test_norm_with_gamma_is_not_folded():
    g = passes.fuse(build_graph(QWEN, "decode"))
    assert g.post[0].op == "rmsnorm" and g.post[0].attrs["gamma"] == "final_norm"
    assert g.post[1].prologue == []


def test_norm_with_two_readers_is_not_folded():
    g = build_graph(QWEN, "decode")
    # make the normalised vector feed a second op: folding it would be wrong
    g.layer.insert(2, g.layer[0].__class__("residual_add", ["tmp", "xb"], ["tmp"], {"cols": 896}))
    log = []
    f = passes.fuse(g, log)
    assert f.layer[0].op == "rmsnorm"
    assert any("readers" in m for m in log)


def test_tiled16_round_trip():
    rng = np.random.default_rng(0)
    q, s = quantize_q8(rng.normal(size=(64, 256)).astype(np.float32))
    qt, st = to_tiled16(q, s)
    q2, s2 = from_tiled16(qt, st, 64, 256)
    assert (q2 == q).all() and (s2 == s).all()
    # chunk 1 of rows 0..15 is one contiguous 256-byte block
    assert (qt[256:512].reshape(16, 16) == q[:16, 16:32]).all()


def test_tiled_layout_follows_rowthread_schedule():
    cache = {"dev": {codegen._tune_key("matvec", n): {"best": {"variant": "rowthread", "wg": 64,
                                                                "vec": 16, "unroll": 2, "local_x": 1}}
                     for k, n in tune.tunable_nodes(QWEN) if k == "matvec"}}
    p = kcompile.compile_model(QWEN, tune_cache=cache, device="dev")
    assert set(p.layouts.values()) == {"q8_tiled16"}


def test_manifest_written(tmp_path):
    p = kcompile.compile_model(TINY)
    path = kcompile.write(p, tmp_path)
    import json
    m = json.loads(path.read_text())
    assert {k["name"] for k in m["kernels"]} == set(p.kernels)
    for k in m["kernels"]:
        assert (tmp_path / k["file"]).exists()


# --------------------------------------------------------------- OpenCL --

cl = pytest.importorskip("pyopencl")
from kgen import runtime  # noqa: E402


@pytest.fixture(scope="module")
def runner():
    try:
        return runtime.Runner()
    except Exception as e:  # no OpenCL platform on this machine
        pytest.skip(f"no OpenCL device: {e}")


ROWTHREAD = {"variant": "rowthread", "wg": 32, "vec": 16, "unroll": 2, "local_x": 1}


@pytest.mark.parametrize("fuse,rowthread", [(False, False), (True, False), (True, True)])
def test_program_matches_numpy_reference(runner, fuse, rowthread):
    cfg = TINY
    cache = None
    if rowthread:
        cache = {"d": {codegen._tune_key("matvec", n): {"best": ROWTHREAD}
                       for k, n in tune.tunable_nodes(cfg) if k == "matvec"}}
    prog = kcompile.compile_model(cfg, fuse=fuse, tune_cache=cache, device="d")
    w = R.random_weights(cfg)
    max_ctx, tmax = 64, 16
    toks = np.random.default_rng(1).integers(0, cfg.vocab, 12).astype(np.int32)
    ref = R.Reference(cfg, w, max_ctx)
    want = [ref.forward(toks[:8])] + [ref.forward(toks[i:i + 1]) for i in range(8, 12)]
    runner.kernels.clear()
    R.load_runner(runner, prog, w, max_ctx, tmax)
    runner.put("tokens", np.resize(toks[:8], tmax).astype(np.int32))
    runner.run_program(prog, "prefill", 8, 0, max_ctx)
    got = [runner.get("logits", np.float32, cfg.vocab)]
    for i in range(4):
        runner.put("tokens", np.full(tmax, toks[8 + i], np.int32))
        runner.run_program(prog, "decode", 1, 8 + i, max_ctx)
        got.append(runner.get("logits", np.float32, cfg.vocab))
    for g, e in zip(got, want):
        assert np.abs(g - e).max() < 1e-3 * np.abs(e).max()


def _schedules(kind, node):
    space = (schedule.matvec_space(node.attrs["rows"], node.attrs["cols"], False) if kind == "matvec"
             else schedule.gemm_space(node.attrs["rows"], node.attrs["cols"]))
    if os.environ.get("KGEN_FULL_SPACE"):
        return space
    random.Random(1).shuffle(space)
    return space[:30]


@pytest.mark.parametrize("idx", range(len(tune.tunable_nodes(SMALL))))
def test_every_schedule_matches_reference(runner, idx):
    """Each schedule in the search space (a fixed sample of 30 per kernel,
    or all of them with KGEN_FULL_SPACE=1) compiles and gives the reference
    result, including the fused prologue/epilogue."""
    kind, node = tune.tunable_nodes(SMALL)[idx]
    cfg, max_ctx = SMALL, 64
    T = 1 if kind == "matvec" else 24        # 24: not a multiple of any token tile
    env = tune.random_env(node, cfg, T, max_ctx)
    want = R.matmul_node_reference(node, env, cfg, "decode" if kind == "matvec" else "prefill",
                                   T, 7, max_ctx)
    scalars = {"T": T, "pos0": 7, "max_ctx": max_ctx, "Tm1": T - 1, "zero": 0}
    for s in _schedules(kind, node):
        layout = tune.layout_for(kind, s)
        tune.upload(runner, env, node, layout)
        spec = tune.emit(kind, node, cfg, s, layout)
        runner.build(spec)
        runner.launch(spec, spec.binds, scalars, layer=0)
        runner.queue.finish()
        for name, e in want.items():
            g = runner.get(name, e.dtype, e.size)
            err = np.abs(g - e).max() / max(1.0, np.abs(e).max())
            assert err < 1e-4, f"{spec.name} {s} {name}: rel err {err}"


def test_fp16_gemm_if_supported(runner):
    if "cl_khr_fp16" not in runner.dev.extensions:
        pytest.skip("device has no cl_khr_fp16")
    kind, node = [(k, n) for k, n in tune.tunable_nodes(SMALL) if k == "gemm"][2]
    env = tune.random_env(node, SMALL, 24, 64)
    want = R.matmul_node_reference(node, env, SMALL, "prefill", 24, 7, 64)
    for s in schedule.gemm_space(node.attrs["rows"], node.attrs["cols"], half=True)[:10]:
        tune.upload(runner, env, node, "q8_rowmajor")
        spec = tune.emit(kind, node, SMALL, s, "q8_rowmajor")
        runner.build(spec)
        runner.launch(spec, spec.binds, {"T": 24, "pos0": 7, "max_ctx": 64, "Tm1": 23, "zero": 0}, layer=0)
        runner.queue.finish()
        for name, e in want.items():
            g = runner.get(name, e.dtype, e.size)
            assert np.abs(g - e).max() / max(1.0, np.abs(e).max()) < 2e-2
