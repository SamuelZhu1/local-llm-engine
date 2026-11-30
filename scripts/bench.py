"""Decode and prefill speed: engine (FP32, INT8, fused or not) vs PyTorch FP32.

Every backend runs on the same CPU with the same thread count. Decode is timed
over --new tokens after a 32-token prompt; prefill over a --prefill-len prompt.
Each measurement is the median of --runs runs after one warm-up.

    python scripts/bench.py --model-dir /path/to/Qwen2.5-0.5B-Instruct \
        --fp32 weights_fp32.bin --int8 weights_int8.bin --threads 4
"""
import argparse
import json
import platform
import resource
import statistics
import time
from pathlib import Path

import numpy as np


def cpu_name() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def median_time(fn, runs: int) -> float:
    fn()  # warm-up
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def bench_engine(path, threads, prompt, long_prompt, new, runs, fused):
    import llmengine

    m = llmengine.Model(str(path), threads=threads, max_ctx=2048)
    m.fused = fused

    def decode():
        m.reset()
        lg = m.prefill(prompt)
        tok = int(lg.argmax())
        for _ in range(new):
            tok = int(m.decode(tok).argmax())

    def prefill_only():
        m.reset()
        m.prefill(prompt)

    def prefill_long():
        m.reset()
        m.prefill(long_prompt)

    t_dec = median_time(decode, runs) - median_time(prefill_only, runs)
    t_pre = median_time(prefill_long, runs)
    return {"decode_tok_s": new / t_dec, "prefill_tok_s": len(long_prompt) / t_pre,
            "weight_bytes": m.weight_bytes}


def bench_torch(model_dir, threads, prompt, long_prompt, new, runs):
    import torch
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(threads)
    hf = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
    p = torch.tensor(prompt[None].astype(np.int64))
    lp = torch.tensor(long_prompt[None].astype(np.int64))

    @torch.inference_mode()
    def decode():
        hf.generate(p, max_new_tokens=new, min_new_tokens=new, do_sample=False)

    @torch.inference_mode()
    def prefill_only():
        hf(p)

    @torch.inference_mode()
    def prefill_long():
        hf(lp)

    t_dec = median_time(decode, runs) - median_time(prefill_only, runs)
    t_pre = median_time(prefill_long, runs)
    n_params = sum(x.numel() for x in hf.parameters())
    return {"decode_tok_s": new / t_dec, "prefill_tok_s": len(long_prompt) / t_pre,
            "weight_bytes": n_params * 4}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--fp32", type=Path)
    ap.add_argument("--int8", type=Path)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--prefill-len", type=int, default=512)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()

    rng = np.random.default_rng(0)
    prompt = rng.integers(1000, 50000, size=32).astype(np.int32)
    long_prompt = rng.integers(1000, 50000, size=a.prefill_len).astype(np.int32)

    results = {"cpu": cpu_name(), "threads": a.threads, "new_tokens": a.new,
               "prefill_len": a.prefill_len, "runs": a.runs, "backends": {}}
    rows = []
    if a.fp32:
        rows.append(("engine_fp32", lambda: bench_engine(a.fp32, a.threads, prompt, long_prompt, a.new, a.runs, True)))
    if a.int8:
        rows.append(("engine_int8", lambda: bench_engine(a.int8, a.threads, prompt, long_prompt, a.new, a.runs, True)))
        rows.append(("engine_int8_unfused", lambda: bench_engine(a.int8, a.threads, prompt, long_prompt, a.new, a.runs, False)))
    rows.append(("torch_fp32", lambda: bench_torch(a.model_dir, a.threads, prompt, long_prompt, a.new, a.runs)))

    for name, fn in rows:
        r = fn()
        results["backends"][name] = r
        print(f"{name:22s} decode {r['decode_tok_s']:6.1f} tok/s   prefill {r['prefill_tok_s']:7.1f} tok/s   "
              f"weights {r['weight_bytes'] / 1e9:.2f} GB", flush=True)

    results["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    a.out.mkdir(exist_ok=True)
    out = a.out / f"bench_{time.strftime('%Y-%m-%d')}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
