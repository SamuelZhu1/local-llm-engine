"""Every GPU measurement in one go, on the machine with the GPU.

    python scripts/run_gpu_measurements.py --model-dir Qwen2.5-0.5B-Instruct \
        --weights qwen_int8.bin --wikitext test-00000-of-00001.parquet \
        --bench build/Release/bench_gpu.exe [--budget 60] [--skip-accuracy]

1. tunes the fused and the unfused kernels (and FP16 GEMMs if the device
   has cl_khr_fp16), keeping every schedule's result
2. builds five kernel sets: fused / unfused with default schedules, fused /
   unfused tuned, fused tuned with FP16 prefill
3. runs bench_gpu on all of them plus the CPU engine
4. checks accuracy against the CPU engine on WikiText-2 (needs the Python
   module built with the GPU backend)
Everything lands in results/ with the device name in the file names.
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--wikitext", default=None)
    ap.add_argument("--bench", required=True, help="path to the bench_gpu executable")
    ap.add_argument("--budget", type=float, default=60, help="tuning seconds per kernel")
    ap.add_argument("--device-index", type=int, default=None)
    ap.add_argument("--threads", type=int, default=0, help="CPU engine threads (0 = all)")
    ap.add_argument("--skip-tune", action="store_true", help="reuse results/tune_cache_<gpu>.json")
    ap.add_argument("--skip-accuracy", action="store_true")
    a = ap.parse_args()

    sys.path.insert(0, str(ROOT))
    from kgen import runtime
    dev = runtime.pick_device(a.device_index)
    name = runtime.device_name(dev)
    slug = re.sub(r"[^a-z0-9]+", "_", dev.name.strip().lower()).strip("_")
    fp16 = "cl_khr_fp16" in dev.extensions
    print(f"device: {name}; cl_khr_fp16: {fp16}; {dev.max_compute_units} compute units; "
          f"{dev.global_mem_size >> 20} MB", flush=True)
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    cache = res / f"tune_cache_{slug}.json"
    tune_res = res / f"tune_{slug}.json"
    py = sys.executable
    di = [] if a.device_index is None else ["--device-index", a.device_index]

    t0 = time.time()
    if not a.skip_tune:
        common = [py, "-m", "kgen", "tune", "--model", a.weights, "--budget", a.budget,
                  "--tune-cache", cache, "--results", tune_res, *di]
        run(common)
        run(common + ["--no-fuse"])
        if fp16:
            run([py, "-m", "kgen", "tune", "--model", a.weights, "--budget", a.budget, "--kind", "gemm",
                 "--half", "--tune-cache", cache, "--results", res / f"tune_{slug}_fp16.json", *di])
    print(f"tuning took {(time.time() - t0) / 60:.1f} min", flush=True)

    out = ROOT / "gpu_build"
    nocache = out / "no_tune_cache.json"
    sets = {
        "fused_default": ["--tune-cache", nocache],
        "unfused_default": ["--tune-cache", nocache, "--no-fuse"],
        "fused": ["--tune-cache", cache],
        "unfused": ["--tune-cache", cache, "--no-fuse"],
    }
    if fp16:
        sets["fused_fp16"] = ["--tune-cache", cache, "--half"]
    for k, extra in sets.items():
        run([py, "-m", "kgen", "build", "--model", a.weights, "--out", out / k, "--device", name, *extra])

    bench_json = res / f"bench_gpu_{slug}.json"
    cmd = [Path(a.bench).resolve(), "--weights", Path(a.weights).resolve(), "--cpu", "--threads", a.threads,
           "--json", bench_json]
    if a.device_index is not None:
        cmd += ["--device", a.device_index]
    for k in sets:
        cmd += ["--kernels", out / k]
    with open(res / f"bench_gpu_{slug}.txt", "w") as f:
        p = subprocess.run([str(c) for c in cmd], cwd=ROOT, stdout=subprocess.PIPE, text=True)
        f.write(p.stdout)
        print(p.stdout, flush=True)
        if p.returncode:
            sys.exit(p.returncode)

    with open(res / f"tune_report_{slug}.txt", "w") as f:
        files = [tune_res] + ([res / f"tune_{slug}_fp16.json"] if fp16 else [])
        p = subprocess.run([py, "scripts/tune_report.py", *map(str, files)], cwd=ROOT,
                           stdout=subprocess.PIPE, text=True)
        f.write(p.stdout)

    if not a.skip_accuracy and a.wikitext:
        acc = [py, "accuracy_gpu.py", "--model-dir", Path(a.model_dir).resolve(), "--wikitext",
               Path(a.wikitext).resolve(), "--weights", Path(a.weights).resolve(), "--tokens", 4096,
               "--out", res, out / "fused"] + ([out / "fused_fp16"] if fp16 else [])
        if a.device_index is not None:
            acc[2:2] = ["--device", a.device_index]
        subprocess.run([str(c) for c in acc], cwd=ROOT / "scripts", check=True)

    b = {r["kernels"].replace("\\", "/").split("/")[-1]: r for r in json.loads(bench_json.read_text())["results"]}
    print("\n==== summary on", name)

    def ratio(x, y, key):
        return b[x][key] / b[y][key] if x in b and y in b else float("nan")

    print(f"fusion, default schedules: decode {ratio('fused_default', 'unfused_default', 'decode_tok_s'):.2f}x "
          f"({b['fused_default']['launches_per_token']} vs {b['unfused_default']['launches_per_token']} launches)")
    print(f"fusion, tuned schedules:   decode {ratio('fused', 'unfused', 'decode_tok_s'):.2f}x")
    print(f"tuned vs default, fused:   prefill {ratio('fused', 'fused_default', 'prefill_tok_s'):.2f}x, "
          f"decode {ratio('fused', 'fused_default', 'decode_tok_s'):.2f}x")
    if fp16:
        print(f"FP16 vs FP32 prefill (tuned): {ratio('fused_fp16', 'fused', 'prefill_tok_s'):.2f}x")
    print(f"GPU (fused, tuned) vs CPU engine: decode {ratio('fused', 'cpu', 'decode_tok_s'):.2f}x, "
          f"prefill {ratio('fused', 'cpu', 'prefill_tok_s'):.2f}x")
    f = b["fused"]
    print(f"weight reads during decode: {f['decode_weight_gbs']:.1f} GB/s whole step, "
          f"{f['matvec_weight_gbs']:.1f} GB/s inside the matvec kernels, copy probe {f['copy_probe_gbs']:.1f} GB/s")


if __name__ == "__main__":
    main()
