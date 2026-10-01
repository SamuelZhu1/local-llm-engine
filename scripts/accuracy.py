"""Accuracy of the engine against PyTorch on WikiText-2.

For each weights file and for the Hugging Face PyTorch FP32 model, runs the
first --tokens tokens of the WikiText-2 test split in non-overlapping
--window-token windows and reports:
  * perplexity
  * PCC (Pearson correlation coefficient) between the engine's logits and
    PyTorch's at every position, averaged
  * top-1 agreement: share of positions where both pick the same next token

    python scripts/accuracy.py --model-dir /path/to/Qwen2.5-0.5B-Instruct \
        --wikitext test-00000-of-00001.parquet weights_fp32.bin weights_int8.bin
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np


def log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def row_pcc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--wikitext", required=True, help="WikiText-2 raw test parquet file")
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("weights", nargs="+", type=Path)
    a = ap.parse_args()

    import pyarrow.parquet as pq
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import llmengine

    torch.set_num_threads(a.threads)
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    text = "".join(pq.read_table(a.wikitext).column("text").to_pylist())
    ids = np.array(tok(text)["input_ids"][: a.tokens], dtype=np.int32)
    windows = [ids[i:i + a.window] for i in range(0, len(ids) - a.window + 1, a.window)]

    hf = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=torch.float32).eval()

    def nll(logits, w):
        lp = log_softmax(logits[:-1].astype(np.float64))
        return -lp[np.arange(len(w) - 1), w[1:]].sum(), len(w) - 1

    # Logits are [window x 151,936] floats, so each window is scored and
    # dropped before the next one instead of keeping every window in memory.
    engines = {p.name: llmengine.Model(str(p), threads=a.threads, max_ctx=a.window) for p in a.weights}
    stats = {name: {"nll": 0.0, "n": 0, "pcc": [], "agree": []} for name in ["torch_fp32", *engines]}
    for i, w in enumerate(windows):
        with torch.inference_mode():
            ref = hf(torch.tensor(w[None].astype(np.int64))).logits[0].numpy()
        s, n = nll(ref, w)
        stats["torch_fp32"]["nll"] += s
        stats["torch_fp32"]["n"] += n
        for name, m in engines.items():
            m.reset()
            lg = m.prefill_all(w)
            s, n = nll(lg, w)
            st = stats[name]
            st["nll"] += s
            st["n"] += n
            st["pcc"].append(row_pcc(lg.astype(np.float64), ref.astype(np.float64)))
            st["agree"].append(lg.argmax(1) == ref.argmax(1))
        print(f"window {i + 1}/{len(windows)}", flush=True)

    results = {"tokens": int(sum(len(w) for w in windows)), "window": a.window, "backends": {}}
    for name, st in stats.items():
        r = {"ppl": float(np.exp(st["nll"] / st["n"]))}
        if st["pcc"]:
            pcc = np.concatenate(st["pcc"])
            r.update(pcc_mean=float(pcc.mean()), pcc_min=float(pcc.min()),
                     top1_agree=float(np.concatenate(st["agree"]).mean()))
        results["backends"][name] = r
        extra = (f"  PCC mean {r['pcc_mean']:.5f} min {r['pcc_min']:.5f}  top-1 agree {100 * r['top1_agree']:.2f}%"
                 if "pcc_mean" in r else "")
        print(f"{name:24s} ppl {r['ppl']:.4f}{extra}", flush=True)

    a.out.mkdir(exist_ok=True)
    out = a.out / f"accuracy_{time.strftime('%Y-%m-%d')}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
