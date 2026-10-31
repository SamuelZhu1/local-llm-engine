"""Accuracy of the OpenCL backend against the CPU engine on WikiText-2.

Same windows and perplexity as scripts/accuracy.py, but the reference is the
CPU engine with the same INT8 weights, so any difference comes from the
generated kernels (summation order, FP16 tiles), not from quantization.
Also checks the decode path: token-by-token decode on the first window.

    python scripts/accuracy_gpu.py --model-dir Qwen2.5-0.5B-Instruct \
        --wikitext test-00000-of-00001.parquet --weights qwen_int8.bin \
        gpu_build/fused gpu_build/unfused gpu_build/fused_fp16
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from accuracy import log_softmax, row_pcc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--wikitext", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--decode-check", type=int, default=128, help="decoded positions compared per run")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", type=int, default=-1)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("kernels", nargs="+")
    a = ap.parse_args()

    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    import llmengine

    tok = AutoTokenizer.from_pretrained(a.model_dir)
    text = "".join(pq.read_table(a.wikitext).column("text").to_pylist())
    ids = np.array(tok(text)["input_ids"][: a.tokens], dtype=np.int32)
    windows = [ids[i:i + a.window] for i in range(0, len(ids) - a.window + 1, a.window)]

    def nll(logits, w):
        lp = log_softmax(logits[:-1].astype(np.float64))
        return -lp[np.arange(len(w) - 1), w[1:]].sum(), len(w) - 1

    cpu = llmengine.Model(a.weights, threads=a.threads, max_ctx=a.window)
    gpus = {d: llmengine.GpuModel(a.weights, d, device=a.device, max_ctx=a.window) for d in a.kernels}
    device = next(iter(gpus.values())).device_name
    names = ["cpu_engine", *gpus]
    stats = {n: {"nll": 0.0, "n": 0, "pcc": [], "agree": [], "maxrel": 0.0} for n in names}
    for i, w in enumerate(windows):
        cpu.reset()
        ref = cpu.prefill_all(w)
        s, n = nll(ref, w)
        stats["cpu_engine"]["nll"] += s
        stats["cpu_engine"]["n"] += n
        for d, g in gpus.items():
            g.reset()
            lg = g.prefill_all(w)
            s, n = nll(lg, w)
            st = stats[d]
            st["nll"] += s
            st["n"] += n
            st["pcc"].append(row_pcc(lg.astype(np.float64), ref.astype(np.float64)))
            st["agree"].append(lg.argmax(1) == ref.argmax(1))
            st["maxrel"] = max(st["maxrel"], float(np.abs(lg - ref).max() / np.abs(ref).max()))
        print(f"window {i + 1}/{len(windows)}", flush=True)

    # Decode path (matrix-vector kernels): first window, token by token.
    w = windows[0][: a.decode_check]
    cpu.reset()
    ref = np.stack([cpu.decode(int(t)) for t in w])
    decode = {}
    for d, g in gpus.items():
        g.reset()
        lg = np.stack([g.decode(int(t)) for t in w])
        pcc = row_pcc(lg.astype(np.float64), ref.astype(np.float64))
        decode[d] = {"positions": len(w), "pcc_min": float(pcc.min()),
                     "top1_agree": float((lg.argmax(1) == ref.argmax(1)).mean())}

    results = {"device": device, "tokens": int(sum(len(w) for w in windows)), "window": a.window,
               "backends": {}, "decode_check": decode}
    for name, st in stats.items():
        r = {"ppl": float(np.exp(st["nll"] / st["n"]))}
        if st["pcc"]:
            pcc = np.concatenate(st["pcc"])
            r.update(pcc_mean=float(pcc.mean()), pcc_min=float(pcc.min()),
                     top1_agree=float(np.concatenate(st["agree"]).mean()), max_rel_err=st["maxrel"])
        results["backends"][name] = r
        extra = (f"  PCC mean {r['pcc_mean']:.7f} min {r['pcc_min']:.7f}  top-1 agree {100 * r['top1_agree']:.2f}%"
                 f"  max rel err {r['max_rel_err']:.2e}" if "pcc_mean" in r else "")
        print(f"{name:28s} ppl {r['ppl']:.4f}{extra}", flush=True)
    for d, r in decode.items():
        print(f"decode check {d}: {r['positions']} positions, PCC min {r['pcc_min']:.7f}, "
              f"top-1 agree {100 * r['top1_agree']:.1f}%")
    a.out.mkdir(exist_ok=True)
    out = a.out / f"accuracy_gpu_{time.strftime('%Y-%m-%d')}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
