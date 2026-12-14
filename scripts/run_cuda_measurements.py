"""Every CUDA measurement in one go, on the machine with the NVIDIA GPU.

    python scripts/run_cuda_measurements.py --weights qwen_int8.bin \
        --model-dir Qwen2.5-0.5B-Instruct --wikitext test-00000-of-00001.parquet \
        [--bench build/Release/bench_cuda.exe] [--rounds 10]

1. memory bandwidth: theoretical peak (memory clock x bus width) and a
   device-to-device copy, the practical ceiling for a memory-bound kernel
2. decode at 128 / 512 / 2,048-token prompts: one kernel per op, fused, and
   fused + CUDA Graph, interleaved over --rounds rounds (median and IQR)
3. prefill at 128 / 512 / 2,048 tokens: custom INT8 GEMM vs cuBLAS FP16 on
   tensor cores, interleaved the same way
4. the decode matvec in its three data layouts, as GB/s and % of peak
5. WikiText-2 perplexity and logit PCC of both prefill paths and of decode,
   against the CPU engine with the same INT8 weights
6. Nsight Systems and Nsight Compute captures with bench_cuda, if nsys / ncu
   are on PATH and --bench is given
Everything lands in results/ with the GPU name in the file names.
"""
import argparse
import datetime
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def med_iqr(v):
    v = np.asarray(v, dtype=np.float64)
    return float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="all-INT8 export (--dtype int8, no --fp32-embed)")
    ap.add_argument("--model-dir", default=None, help="Hugging Face folder, for the tokenizer")
    ap.add_argument("--wikitext", default=None)
    ap.add_argument("--bench", default=None, help="bench_cuda executable, for nsys / ncu")
    ap.add_argument("--prompts", default="128,512,2048")
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--tokens", type=int, default=8192, help="WikiText-2 tokens for perplexity")
    ap.add_argument("--threads", type=int, default=0, help="CPU engine threads (0 = all)")
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()

    import llmengine
    if not getattr(llmengine, "has_cuda", False):
        sys.exit("llmengine was built without -DLLE_CUDA=ON")
    L = llmengine.MatvecLayout
    prompts = [int(p) for p in a.prompts.split(",")]
    max_ctx = 1 << int(np.ceil(np.log2(max(prompts) + a.gen)))
    g = llmengine.CudaModel(a.weights, device=a.device, max_ctx=max_ctx, max_chunk=512)
    name = g.device_name
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    day = datetime.date.today().isoformat()
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    out = {"device": name, "date": day, "weights": Path(a.weights).name, "gen": a.gen, "rounds": a.rounds}
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say(f"device {name}, {g.device_bytes / 2**20:.0f} MB on device, "
        f"{g.decode_weight_bytes / 2**20:.0f} MB of weights read per decode step")

    # 1. bandwidth
    peak, copy = g.peak_bandwidth_gbs, g.copy_bandwidth_gbs()
    out["bandwidth"] = {"peak_gbs": peak, "copy_gbs": copy}
    say(f"memory bandwidth: peak {peak:.0f} GB/s, device copy {copy:.0f} GB/s ({copy / peak:.0%} of peak)")

    rng = np.random.default_rng(0)
    configs = {"unfused": (False, False), "fused": (True, False), "fused_graph": (True, True)}

    # 2. decode
    say(f"\ndecode, {a.gen} greedy tokens, ms per token: median [IQR] over {a.rounds} interleaved rounds")
    out["decode"] = {}
    for P in prompts:
        ids = rng.integers(0, g.vocab, size=P).astype(np.int32)
        g.reset()
        g.prefill(ids)
        ms = {k: [] for k in configs}
        for _ in range(a.rounds):
            for k, (fused, graph) in configs.items():
                g.fused, g.graph = fused, graph
                ms[k] += g.time_decode(int(ids[-1]), a.gen, runs=1)
        row = {}
        for k, v in ms.items():
            m, q1, q3 = med_iqr(np.array(v) / a.gen)
            g.fused = configs[k][0]
            row[k] = {"ms_per_token": m, "iqr": [q1, q3], "tok_s": 1e3 / m, "launches": g.launches_per_token}
        out["decode"][P] = row
        u, f, fg = (row[k]["ms_per_token"] for k in configs)
        say(f"  prompt {P:5d}: unfused {u:.3f} [{row['unfused']['iqr'][0]:.3f}-{row['unfused']['iqr'][1]:.3f}]"
            f"  fused {f:.3f} [{row['fused']['iqr'][0]:.3f}-{row['fused']['iqr'][1]:.3f}]"
            f"  fused+graph {fg:.3f} [{row['fused_graph']['iqr'][0]:.3f}-{row['fused_graph']['iqr'][1]:.3f}]"
            f"   fusion {u / f:.2f}x, graph {f / fg:.2f}x, both {u / fg:.2f}x"
            f"   ({row['unfused']['launches']} -> {row['fused']['launches']} launches)")
        say(f"               weights read at {g.decode_weight_bytes / (fg * 1e-3) / 1e9:.0f} GB/s "
            f"in fused+graph decode ({g.decode_weight_bytes / (fg * 1e-3) / 1e9 / peak:.0%} of peak)")
    g.fused, g.graph = True, True

    # 3. prefill
    say(f"\nprefill, ms: median [IQR] over {a.rounds} interleaved rounds")
    out["prefill"] = {}
    for P in prompts:
        ids = rng.integers(0, g.vocab, size=P).astype(np.int32)
        ms = {"custom": [], "cublas": []}
        for _ in range(a.rounds):
            for k in ms:
                g.prefill_cublas = k == "cublas"
                ms[k] += g.time_prefill(ids, runs=1)
        row = {k: dict(zip(("ms", "q1", "q3"), med_iqr(v))) for k, v in ms.items()}
        for k in row:
            row[k]["tok_s"] = P / (row[k]["ms"] * 1e-3)
        out["prefill"][P] = row
        c, b = row["custom"], row["cublas"]
        say(f"  {P:5d} tokens: custom INT8 {c['ms']:.2f} [{c['q1']:.2f}-{c['q3']:.2f}]  "
            f"cuBLAS FP16 {b['ms']:.2f} [{b['q1']:.2f}-{b['q3']:.2f}]  -> cuBLAS {c['ms'] / b['ms']:.2f}x faster"
            f"  ({b['tok_s']:.0f} vs {c['tok_s']:.0f} tokens/s)")
    g.prefill_cublas = True
    g.reset()

    # 4. matvec layouts
    say("\ndecode matvec (gate/up of layer 0) by data layout")
    out["matvec"] = {}
    for lay in (L.thread_row, L.thread_tiled, L.warp_row):
        gbs = g.matvec_bandwidth_gbs(lay)
        out["matvec"][lay.name] = {"gbs": gbs, "of_peak": gbs / peak, "of_copy": gbs / copy}
        say(f"  {lay.name:13s} {gbs:7.1f} GB/s  {gbs / peak:5.1%} of peak  {gbs / copy:5.1%} of copy")

    # 5. accuracy
    if a.wikitext and a.model_dir:
        import pyarrow.parquet as pq
        from transformers import AutoTokenizer

        from accuracy import log_softmax, row_pcc

        tok = AutoTokenizer.from_pretrained(a.model_dir)
        text = "".join(pq.read_table(a.wikitext).column("text").to_pylist())
        ids = np.array(tok(text)["input_ids"][: a.tokens], dtype=np.int32)
        W = 512
        windows = [ids[i:i + W] for i in range(0, len(ids) - W + 1, W)]
        cpu = llmengine.Model(a.weights, threads=a.threads, max_ctx=W)

        def nll(lg, w):
            lp = log_softmax(lg[:-1].astype(np.float64))
            return -lp[np.arange(len(w) - 1), w[1:]].sum(), len(w) - 1

        acc = {k: {"nll": 0.0, "n": 0, "pcc": [], "agree": []} for k in ("cpu", "custom", "cublas")}
        for i, w in enumerate(windows):
            cpu.reset()
            ref = cpu.prefill_all(w)
            s, n = nll(ref, w)
            acc["cpu"]["nll"] += s
            acc["cpu"]["n"] += n
            for k in ("custom", "cublas"):
                g.prefill_cublas = k == "cublas"
                g.reset()
                lg = g.prefill_all(w)
                s, n = nll(lg, w)
                acc[k]["nll"] += s
                acc[k]["n"] += n
                acc[k]["pcc"].append(row_pcc(lg.astype(np.float64), ref.astype(np.float64)))
                acc[k]["agree"].append(lg.argmax(1) == ref.argmax(1))
            print(f"  window {i + 1}/{len(windows)}", flush=True)
        # decode path, first window token by token
        w = windows[0][:128]
        cpu.reset()
        g.reset()
        ref = np.stack([cpu.decode(int(t)) for t in w])
        lg = np.stack([g.decode(int(t)) for t in w])
        dec = {"pcc_mean": float(row_pcc(lg.astype(np.float64), ref.astype(np.float64)).mean()),
               "top1_agree": float((lg.argmax(1) == ref.argmax(1)).mean())}
        out["accuracy"] = {"tokens": int(len(windows) * W), "window": W, "decode_vs_cpu": dec}
        say(f"\naccuracy on {len(windows) * W} WikiText-2 tokens (512-token windows), vs the CPU engine")
        base = float(np.exp(acc["cpu"]["nll"] / acc["cpu"]["n"]))
        for k, st in acc.items():
            ppl = float(np.exp(st["nll"] / st["n"]))
            e = {"perplexity": ppl}
            if st["pcc"]:
                e["pcc_mean"] = float(np.concatenate(st["pcc"]).mean())
                e["top1_agree"] = float(np.concatenate(st["agree"]).mean())
            out["accuracy"][k] = e
            extra = (f"  PCC {e['pcc_mean']:.6f}  same top-1 {e['top1_agree']:.2%}  "
                     f"perplexity {ppl - base:+.4f}") if st["pcc"] else ""
            say(f"  {k:7s} perplexity {ppl:.4f}{extra}")
        say(f"  decode  PCC {dec['pcc_mean']:.6f}  same top-1 {dec['top1_agree']:.2%} (first 128 tokens)")

    js = res / f"cuda_{slug}_{day}.json"
    js.write_text(json.dumps(out, indent=2))
    (res / f"cuda_{slug}_{day}.txt").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {js}")

    # 6. Nsight captures
    if a.bench:
        bench = [str(Path(a.bench).resolve()), str(Path(a.weights).resolve())]
        if shutil.which("nsys"):
            for mode, extra in {"unfused": ["--decode", "unfused", "--no-graph"],
                                "fused_graph": ["--decode", "fused"]}.items():
                rep = res / f"nsys_{slug}_{mode}"
                subprocess.run(["nsys", "profile", "--capture-range=cudaProfilerApi", "--force-overwrite=true",
                                "--cuda-graph-trace=node", "-o", str(rep), *bench, "--prompt", "512",
                                "--gen", "64", "--runs", "3", *extra], check=False)
                subprocess.run(["nsys", "stats", "--report", "cuda_gpu_kern_sum,cuda_api_sum", "--format", "csv",
                                "--output", str(rep), f"{rep}.nsys-rep"], check=False)
        else:
            print("nsys not on PATH: skipping the Nsight Systems capture")
        if shutil.which("ncu"):
            for lay in ("thread", "tiled", "warp"):
                rep = res / f"ncu_{slug}_matvec_{lay}"
                subprocess.run(["ncu", "--profile-from-start", "off", "--kernel-name", "regex:k_matvec",
                                "--launch-count", "8", "--section", "SpeedOfLight", "--section", "MemoryWorkloadAnalysis",
                                "-f", "-o", str(rep), *bench, "--decode", "unfused", "--no-graph", "--layout", lay,
                                "--prompt", "128", "--gen", "2", "--runs", "1"], check=False)
            rep = res / f"ncu_{slug}_prefill"
            subprocess.run(["ncu", "--profile-from-start", "off", "--kernel-name", "regex:k_gemm_q8|gemm|Kernel",
                            "--launch-count", "12", "--section", "SpeedOfLight", "-f", "-o", str(rep), *bench,
                            "--prefill", "custom", "--prompt", "512", "--gen", "2", "--runs", "1"], check=False)
            subprocess.run(["ncu", "--profile-from-start", "off", "--kernel-name", "regex:gemm|Kernel",
                            "--launch-count", "12", "--section", "SpeedOfLight", "-f", "-o", str(rep) + "_cublas",
                            *bench, "--prefill", "cublas", "--prompt", "512", "--gen", "2", "--runs", "1"],
                           check=False)
        else:
            print("ncu not on PATH: skipping the Nsight Compute capture")


if __name__ == "__main__":
    main()
