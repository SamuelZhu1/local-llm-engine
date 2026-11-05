"""Command line:

  python -m kgen devices
  python -m kgen build  --model qwen.bin|cfg.json --out build/kernels_fused [--no-fuse] [--half]
                        [--tune-cache tune_cache.json] [--device-index N] [--explain]
  python -m kgen tune   --model ... [--budget 60] [--kernel wgu] [--kind gemm] [--half] [--no-fuse]
                        [--prefill-tokens 512] [--results results/tune_<gpu>.json]
"""
import argparse
import json
import sys
from pathlib import Path

from . import compile as kcompile
from . import model as kmodel


def _device(args):
    from . import runtime
    return runtime.pick_device(args.device_index)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kgen")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("devices")
    b = sub.add_parser("build")
    t = sub.add_parser("tune")
    for p in (b, t):
        p.add_argument("--model", required=True, help="weights .bin (reads its header) or config .json")
        p.add_argument("--device-index", type=int, default=None)
        p.add_argument("--tune-cache", default="tune_cache.json")
        p.add_argument("--half", action="store_true", help="FP16 prefill GEMM tiles (cl_khr_fp16)")
    b.add_argument("--out", required=True)
    b.add_argument("--no-fuse", action="store_true")
    b.add_argument("--device", default=None, help="device name for the tune cache (default: detect)")
    b.add_argument("--explain", action="store_true")
    t.add_argument("--budget", type=float, default=60.0, help="seconds per kernel")
    t.add_argument("--kernel", default=None, help="only kernels whose name contains this")
    t.add_argument("--kind", choices=["matvec", "gemm", "all"], default="all")
    t.add_argument("--prefill-tokens", type=int, default=512)
    t.add_argument("--results", default=None, help="write every schedule's result here")
    t.add_argument("--no-fuse", action="store_true", help="tune the unfused graph's kernels")
    a = ap.parse_args(argv)

    if a.cmd == "devices":
        import pyopencl as cl
        i = 0
        for p in cl.get_platforms():
            for d in p.get_devices():
                print(f"[{i}] {d.name.strip()} ({p.name.strip()}), {d.max_compute_units} CUs, "
                      f"{d.global_mem_size >> 20} MB, fp16={'cl_khr_fp16' in d.extensions}")
                i += 1
        return 0

    cfg = kmodel.load(a.model)
    if a.cmd == "build":
        cache = {}
        if Path(a.tune_cache).exists():
            cache = json.loads(Path(a.tune_cache).read_text())
        device = a.device
        if device is None and cache:
            try:
                from . import runtime
                device = runtime.device_name(_device(a))
            except Exception:
                device = ""
        prog = kcompile.compile_model(cfg, fuse=not a.no_fuse, tune_cache=cache, device=device or "",
                                      half=a.half)
        path = kcompile.write(prog, a.out)
        tuned = sum(1 for k in prog.kernels.values()
                    if k.kind in ("matvec", "gemm") and cache.get(device or "", {}).get(
                        k.signature + (" fp16" if a.half and k.kind == "gemm" else "")))
        print(f"wrote {path}: {len(prog.kernels)} kernels ({tuned} tuned for '{device or 'default'}'), "
              f"{prog.launches('decode')} launches per decoded token, "
              f"{prog.launches('prefill')} per prefill chunk")
        if a.explain:
            print("\n".join(prog.log))
            for m in kcompile.MODES:
                print(f"{m} layer: " + " -> ".join(ln["kernel"] for ln in prog.programs[m]["layer"]))
            print("layouts:", prog.layouts)
        return 0

    if a.cmd == "tune":
        from . import runtime, tune
        runner = runtime.Runner(_device(a), profile=True)
        kinds = ("matvec", "gemm") if a.kind == "all" else (a.kind,)
        tune.tune(cfg, runner, a.budget, a.prefill_tokens, a.half, a.kernel, kinds,
                  a.tune_cache, a.results, fuse=not a.no_fuse)
        return 0


if __name__ == "__main__":
    sys.exit(main())
