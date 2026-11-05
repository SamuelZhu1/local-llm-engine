"""Autotuner: compile every candidate schedule of a kernel on the real
device, read back what the driver's compiler did with it (private memory per
work-item, the largest work-group it can still launch), time it with OpenCL
profiling events and keep the fastest.

A non-zero CL_KERNEL_PRIVATE_MEM_SIZE usually means the compiler ran out of
registers and spilled. A CL_KERNEL_WORK_GROUP_SIZE below the schedule's
work-group size means each work-item needs so many registers that a full
work-group no longer fits on one compute unit; those schedules are rejected.
"""
import json
import random
import time
from pathlib import Path

import numpy as np

from . import codegen, compile as kcompile, passes, schedule
from .ir import build_graph
from .layout import pack
from .model import GROUP, ModelConfig
from .reference import matmul_node_reference, rope_tables

try:
    import pyopencl as cl
except ImportError:  # pragma: no cover
    cl = None


def tunable_nodes(cfg: ModelConfig, fuse=True):
    """(kind, node) for every matmul kernel: decode matvecs and prefill GEMMs."""
    out = []
    for mode, kind in (("decode", "matvec"), ("prefill", "gemm")):
        g = build_graph(cfg, mode)
        if fuse:
            g = passes.fuse(g)
        nodes = g.layer + (g.post if mode == "decode" else [])
        out += [(kind, n) for n in nodes if n.op == "matmul"]
    return out


def layout_for(kind, sched, default="q8_rowmajor"):
    if kind == "matvec":
        return "q8_tiled16" if sched["variant"] == "rowthread" else "q8_rowmajor"
    return default


def emit(kind, node, cfg, sched, layout):
    if kind == "matvec":
        return codegen.emit_matvec(node, cfg, sched, layout)
    return codegen.emit_gemm(node, cfg, sched, layout)


def random_env(node, cfg, T, max_ctx, seed=0):
    """Random inputs for every buffer a matmul node can bind (layer 0)."""
    rng = np.random.default_rng(seed)
    env = {}
    for name, (dt, n) in kcompile.buffer_sizes(cfg, T, max_ctx).items():
        name = "0." + name[2:] if name.startswith("L.") else name
        env[name] = rng.normal(0, 1, n).astype(dt) if dt == "float32" else np.zeros(n, dt)
    cos, sin = rope_tables(cfg, max_ctx)
    env["rope_cos"], env["rope_sin"] = cos.reshape(-1), sin.reshape(-1)
    R, C = node.attrs["rows"], node.attrs["cols"]
    w = node.attrs["weight"]
    pre = "embed" if w == "embed" else f"0.{w}"
    env[pre + ".q"] = rng.integers(-127, 128, (R, C), dtype=np.int8)
    env[pre + ".s"] = (rng.uniform(0.5, 1.5, (R, C // GROUP)) / 127 / np.sqrt(C)).astype(np.float32)
    env["0.bqkv"] = rng.normal(0, 0.1, cfg.qkvdim).astype(np.float32)
    return env


def upload(runner, env, node, layout):
    w = node.attrs["weight"]
    pre = "embed" if w == "embed" else f"0.{w}"
    for name, arr in env.items():
        if name in (pre + ".q", pre + ".s"):
            continue
        runner.put(name, arr)
    q, s = pack(env[pre + ".q"], env[pre + ".s"], layout)
    runner.put(pre + ".q", q)
    runner.put(pre + ".s", s)


def tune_node(runner, kind, node, cfg, budget_s=60.0, T=512, max_ctx=2048, half=False,
              runs=20, seed=0, gemm_layout="q8_rowmajor", log=print):
    space = (schedule.matvec_space(node.attrs["rows"], node.attrs["cols"], False) if kind == "matvec"
             else schedule.gemm_space(node.attrs["rows"], node.attrs["cols"], half))
    default = dict(schedule.DEFAULT_MATVEC) if kind == "matvec" else dict(schedule.DEFAULT_GEMM, half=int(half))
    random.Random(seed).shuffle(space)
    space = [default] + [s for s in space if s != default]
    Tk = 1 if kind == "matvec" else T
    env = random_env(node, cfg, Tk, max_ctx, seed)
    scalars = {"T": Tk, "pos0": max_ctx // 2, "max_ctx": max_ctx, "Tm1": Tk - 1, "zero": 0}
    want = matmul_node_reference(node, env, cfg, "decode" if kind == "matvec" else "prefill",
                                 Tk, scalars["pos0"], max_ctx)
    tol = 3e-2 if half else 1e-3
    uploaded = None
    results = []
    t_end = time.time() + budget_s
    for i, sched in enumerate(space):
        if i > 0 and time.time() > t_end:
            break
        layout = layout_for(kind, sched, gemm_layout)
        if layout != uploaded:
            upload(runner, env, node, layout)
            uploaded = layout
        spec = emit(kind, node, cfg, sched, layout)
        rec = {"schedule": sched, "layout": layout}
        try:
            runner.build(spec)
        except Exception as e:  # driver refused to compile it
            rec.update(status="build_failed", error=str(e).splitlines()[0][:200])
            results.append(rec)
            continue
        info = runner.kernel_info(spec)
        rec.update(info)
        need = schedule.wg_size(kind, sched)
        if info["max_wg"] < need:
            rec["status"] = f"rejected: max work-group {info['max_wg']} < {need}"
            results.append(rec)
            continue
        # Check the candidate's output before timing it.
        for name in want:
            runner.put(name, env[name])
        runner.launch(spec, spec.binds, scalars, layer=0, wait=True)
        err = max(float(np.abs(runner.get(n, e.dtype, e.size) - e).max() / max(1.0, np.abs(e).max()))
                  for n, e in want.items())
        rec["rel_err"] = err
        if not err < tol:
            rec["status"] = "wrong_result"
            results.append(rec)
            continue
        rec["time_us"] = runner.time_kernel(spec, spec.binds, scalars, runs=runs)
        rec["status"] = "ok"
        results.append(rec)
    ok = [r for r in results if r.get("status") == "ok"]
    best = min(ok, key=lambda r: r["time_us"])
    default_us = results[0].get("time_us")
    log(f"  {codegen._tune_key(kind, node)}: {len(ok)}/{len(results)} schedules ran, "
        f"default {default_us and round(default_us, 1)} us, best {best['time_us']:.1f} us "
        f"{best['schedule']}")
    return best, default_us, results


def tune(cfg: ModelConfig, runner, budget_s=60.0, T=512, half=False, only=None, kinds=("matvec", "gemm"),
         cache_path="tune_cache.json", results_path=None, log=print, fuse=True):
    from .runtime import device_name
    dev = device_name(runner.dev)
    cache_path = Path(cache_path)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    entries = cache.setdefault(dev, {})
    all_results = {}
    log(f"tuning on {dev}, {budget_s:.0f} s per kernel")
    # Decode matvecs first: they pick each weight's layout, which the
    # prefill GEMM of the same weight then has to read.
    layouts = {}
    for kind, node in tunable_nodes(cfg, fuse):
        if kind not in kinds:
            continue
        if only and only not in codegen._sig(node, "decode" if kind == "matvec" else "prefill"):
            continue
        w = node.attrs["weight"]
        gl = layouts.get(w) or passes.assign_layouts(
            {w: (entries.get(codegen._tune_key("matvec", _decode_twin(cfg, w, fuse))) or {}).get(
                "best", schedule.DEFAULT_MATVEC)})[w]
        best, default_us, results = tune_node(runner, kind, node, cfg, budget_s, T, half=half and kind == "gemm",
                                              gemm_layout=gl, log=log)
        key = codegen._tune_key(kind, node) + (" fp16" if half and kind == "gemm" else "")
        entries[key] = {"best": best["schedule"], "time_us": best["time_us"], "default_us": default_us,
                        "private_mem": best.get("private_mem"), "T": T if kind == "gemm" else 1}
        if kind == "matvec":
            layouts[w] = best["layout"]
        all_results[key] = results
        cache_path.write_text(json.dumps(cache, indent=1))
    if results_path:
        p = Path(results_path)
        old = json.loads(p.read_text())["results"] if p.exists() else {}
        old.update(all_results)
        p.write_text(json.dumps({"device": dev, "results": old}, indent=1))
    return cache


def _decode_twin(cfg, weight, fuse=True):
    g = build_graph(cfg, "decode")
    if fuse:
        g = passes.fuse(g)
    for n in g.layer + g.post:
        if n.op == "matmul" and n.attrs["weight"] == weight:
            return n
    raise KeyError(weight)
