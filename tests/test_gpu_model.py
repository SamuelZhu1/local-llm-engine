"""The C++ OpenCL backend running kgen's kernels, against the CPU engine,
on the tiny random Qwen2 (PoCL's CPU device in CI)."""
import json

import numpy as np
import pytest

import llmengine
from kgen import codegen, compile as kcompile, model as kmodel, tune

pytestmark = pytest.mark.skipif(not getattr(llmengine, "has_gpu", False),
                                reason="built without the OpenCL backend")


def pcc(a, b):
    return np.corrcoef(np.ravel(a), np.ravel(b))[0, 1]


@pytest.fixture(scope="module")
def kernel_dirs(tiny_model, tmp_path_factory):
    _, _, int8 = tiny_model
    cfg = kmodel.from_weights(int8)
    rowthread = {"d": {codegen._tune_key("matvec", n): {"best": {"variant": "rowthread", "wg": 32, "vec": 16,
                                                                    "unroll": 2, "local_x": 1}}
                       for k, n in tune.tunable_nodes(cfg) if k == "matvec"}}
    out = {}
    for name, kw in {"fused": dict(fuse=True), "unfused": dict(fuse=False),
                     "tiled": dict(fuse=True, tune_cache=rowthread, device="d")}.items():
        d = tmp_path_factory.mktemp(name)
        kcompile.write(kcompile.compile_model(cfg, **kw), d)
        out[name] = str(d)
    return out


@pytest.fixture
def prompt():
    return np.random.default_rng(1).integers(0, 512, size=40).astype(np.int32)


def gpu(int8, d, **kw):
    try:
        return llmengine.GpuModel(str(int8), d, max_ctx=512, **kw)
    except RuntimeError as e:
        if "no OpenCL" in str(e):
            pytest.skip(str(e))
        raise


@pytest.mark.parametrize("variant", ["fused", "unfused", "tiled"])
def test_gpu_matches_cpu_engine(tiny_model, kernel_dirs, prompt, variant):
    _, _, int8 = tiny_model
    cpu = llmengine.Model(str(int8), threads=2, max_ctx=512)
    g = gpu(int8, kernel_dirs[variant], max_chunk=16)  # 40 tokens = chunks of 16, 16, 8
    want = cpu.prefill(prompt[:32])
    got = g.prefill(prompt[:32])
    assert pcc(got, want) > 0.99999
    assert np.abs(got - want).max() < 1e-3 * np.abs(want).max()
    for t in prompt[32:]:
        want, got = cpu.decode(int(t)), g.decode(int(t))
        assert pcc(got, want) > 0.99999
        assert got.argmax() == want.argmax()
    assert g.pos == 40


def test_decode_path_equals_prefill_path(tiny_model, kernel_dirs, prompt):
    _, _, int8 = tiny_model
    g = gpu(int8, kernel_dirs["fused"])
    last = g.prefill(prompt)
    g.reset()
    for t in prompt:
        step = g.decode(int(t))
    assert np.abs(step - last).max() < 1e-3


@pytest.mark.parametrize("variant", ["fused", "unfused"])
def test_prefill_all_matches_cpu_engine(tiny_model, kernel_dirs, prompt, variant):
    _, _, int8 = tiny_model
    cpu = llmengine.Model(str(int8), threads=2, max_ctx=512)
    g = gpu(int8, kernel_dirs[variant], max_chunk=16)
    want, got = cpu.prefill_all(prompt), g.prefill_all(prompt)
    assert got.shape == want.shape
    assert pcc(got, want) > 0.99999
    assert (got.argmax(1) == want.argmax(1)).mean() > 0.97


def test_fused_uses_fewer_launches(tiny_model, kernel_dirs):
    _, _, int8 = tiny_model
    f, u = gpu(int8, kernel_dirs["fused"]), gpu(int8, kernel_dirs["unfused"])
    assert f.launches_per_token == 1 + 2 * 5 + 2
    assert u.launches_per_token == 1 + 2 * 12 + 2


def test_program_binaries_are_cached(tiny_model, kernel_dirs):
    _, _, int8 = tiny_model
    gpu(int8, kernel_dirs["fused"])
    n = len(json.load(open(f"{kernel_dirs['fused']}/manifest.json"))["kernels"])
    assert gpu(int8, kernel_dirs["fused"]).programs_from_cache == n


def test_profile_reports_every_kernel(tiny_model, kernel_dirs, prompt):
    _, _, int8 = tiny_model
    g = gpu(int8, kernel_dirs["fused"], profile=True)
    g.prefill(prompt[:4])
    g.clear_times()
    g.decode(int(prompt[4]))
    times = g.kernel_times()
    assert times["attention"][1] == 2          # once per layer
    assert sum(c for _, c in times.values()) == g.launches_per_token


def test_wrong_model_is_rejected(tiny_model, kernel_dirs, tmp_path):
    _, _, int8 = tiny_model
    other = kcompile.compile_model(kmodel.ModelConfig(2, 128, 256, 4, 2, 32, 1024))
    kcompile.write(other, tmp_path)
    with pytest.raises(RuntimeError, match="different model"):
        llmengine.GpuModel(str(int8), str(tmp_path))


def test_context_overflow_raises(tiny_model, kernel_dirs):
    _, _, int8 = tiny_model
    g = llmengine.GpuModel(str(int8), kernel_dirs["fused"], max_ctx=16)
    with pytest.raises(RuntimeError):
        g.prefill(np.zeros(17, dtype=np.int32))
