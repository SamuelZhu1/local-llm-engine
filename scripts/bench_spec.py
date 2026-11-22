"""Speculative decoding benchmark: real prompts vs synthetic prompts.

Real prompts come from NVIDIA's SPEED-Bench qualitative split (first turn of
each conversation), sampled evenly per category. The Hugging Face copy keeps
386 of its 880 prompts; the rest are placeholders for data that must be
fetched from its original source, and are skipped (summarization has none). Synthetic
prompts are random token ids, the way many serving benchmarks generate load.
For every prompt each method runs back to back on the same machine:

  greedy           plain decoding (baseline)
  lookup_k{K}      prompt lookup drafting, fixed draft length
  lookup_adaptive  prompt lookup, draft length picked per step from the
                   measured cost model and running acceptance rate
  draft_k{K}       small draft model, fixed draft length
  draft_adaptive   small draft model, adaptive draft length

Only the decode phase is timed (the prompt is already in the cache), and every
method's output is compared with greedy's token for token.

    python scripts/bench_spec.py --target q15_int8.bin --draft q05_int8.bin \
        --tokenizer Qwen2.5-1.5B-Instruct/tokenizer.json \
        --speedbench qualitative/test-00000-of-00001.parquet --per-category 4
"""
import argparse
import json
import platform
import random
import time
from pathlib import Path

import numpy as np

import llmengine
from spec_decode import (AdaptiveK, DraftModelDrafter, PromptLookupDrafter,
                         greedy, measure_costs, speculative)


def chat(text: str) -> str:
    return ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n")


def load_prompts(path, per_category, max_tokens, tok, seed):
    import pyarrow.parquet as pq

    rows = pq.read_table(path).to_pylist()
    rng = random.Random(seed)
    by_cat = {}
    for r in rows:
        # The public release replaces prompts from licensed sources with a
        # placeholder telling you to fetch them; those are skipped.
        if "SHOULD BE FETCHED FROM THE SOURCE" in r["turns"][0]:
            continue
        by_cat.setdefault(r["category"], []).append(r)
    out = []
    for cat in sorted(by_cat):
        cands = by_cat[cat][:]
        rng.shuffle(cands)
        n = 0
        for r in cands:
            ids = tok.encode(chat(r["turns"][0])).ids
            if len(ids) > max_tokens:
                continue
            out.append({"id": r["question_id"], "category": cat, "ids": ids})
            n += 1
            if n == per_category:
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--speedbench", required=True)
    ap.add_argument("--per-category", type=int, default=4)
    ap.add_argument("--synthetic", type=int, default=8)
    ap.add_argument("--max-prompt", type=int, default=1200)
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--k-max", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(a.tokenizer)
    eos = {tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")}
    target = llmengine.Model(a.target, threads=a.threads, max_ctx=2048)
    draft = llmengine.Model(a.draft, threads=a.threads, max_ctx=2048)

    prompts = load_prompts(a.speedbench, a.per_category, a.max_prompt, tok, a.seed)
    rng = np.random.default_rng(a.seed)
    for i in range(a.synthetic):
        n = int(rng.integers(64, 512))
        ids = rng.integers(1000, 150000, n).tolist()
        prompts.append({"id": f"synthetic_{i}", "category": "synthetic_random", "ids": ids})

    # Cost model for the adaptive policy, measured once on this machine.
    calib = prompts[0]["ids"][:256]
    t_dec, t_ver, _ = measure_costs(target, PromptLookupDrafter(), calib, a.k_max)
    _, _, t_draft = measure_costs(target, DraftModelDrafter(draft), calib, 0)
    costs = {"decode_ms": t_dec * 1e3, "verify_ms": {n: v * 1e3 for n, v in t_ver.items()},
             "draft_token_ms": t_draft * 1e3}
    print("costs", json.dumps(costs), flush=True)

    methods = {
        f"lookup_k{a.k}": lambda: (PromptLookupDrafter(), a.k, None),
        "lookup_adaptive": lambda: (PromptLookupDrafter(), None,
                                    AdaptiveK(t_dec, t_ver, 0.0, a.k_max)),
        f"draft_k{a.k}": lambda: (DraftModelDrafter(draft), a.k, None),
        "draft_adaptive": lambda: (DraftModelDrafter(draft), None,
                                   AdaptiveK(t_dec, t_ver, t_draft, a.k_max)),
    }

    records = []
    for i, p in enumerate(prompts):
        ref, gst = greedy(target, p["ids"], a.new, eos)
        rec = {"id": p["id"], "category": p["category"], "prompt_tokens": len(p["ids"]),
               "greedy": {"time": gst.decode_time, "tokens": gst.generated}}
        for name, make in methods.items():
            drafter, k, pol = make()
            out, st = speculative(target, drafter, p["ids"], a.new, eos, k=k, adaptive=pol)
            rec[name] = {"time": st.decode_time, "tokens": st.generated,
                         "same_as_greedy": out == ref, "drafted": st.drafted,
                         "accepted": st.accepted, "target_passes": st.target_passes,
                         "plain_steps": st.plain_steps,
                         "k_hist": {str(kk): v for kk, v in st.k_hist.items()}}
        records.append(rec)
        print(i, p["category"], rec["prompt_tokens"], gst.generated,
              " ".join(f"{m}={rec['greedy']['time'] / rec[m]['time']:.2f}x"
                       f"{'' if rec[m]['same_as_greedy'] else '!'}" for m in methods), flush=True)

    summary = {}
    cats = sorted({r["category"] for r in records})
    for group in cats + ["ALL_REAL"]:
        rs = [r for r in records if (r["category"] == group if group != "ALL_REAL"
                                     else r["category"] != "synthetic_random")]
        g_time = sum(r["greedy"]["time"] for r in rs)
        g_tok = sum(r["greedy"]["tokens"] for r in rs)
        row = {"prompts": len(rs), "greedy_tok_s": g_tok / g_time}
        for m in methods:
            t = sum(r[m]["time"] for r in rs)
            dr = sum(r[m]["drafted"] for r in rs)
            ac = sum(r[m]["accepted"] for r in rs)
            row[m] = {"speedup": g_time / t, "tok_s": sum(r[m]["tokens"] for r in rs) / t,
                      "acceptance": ac / dr if dr else 0.0,
                      "tokens_per_pass": sum(r[m]["tokens"] for r in rs) / sum(r[m]["target_passes"] for r in rs),
                      "same_as_greedy": sum(r[m]["same_as_greedy"] for r in rs)}
        summary[group] = row

    result = {"cpu": platform.processor() or "", "threads": a.threads, "new_tokens": a.new,
              "k": a.k, "k_max": a.k_max, "target": Path(a.target).name, "draft": Path(a.draft).name,
              "costs": costs, "summary": summary, "records": records}
    a.out.mkdir(exist_ok=True)
    out = a.out / f"spec_{time.strftime('%Y-%m-%d')}.json"
    out.write_text(json.dumps(result, indent=1))
    for g, row in summary.items():
        print(f"{g:18s} n={row['prompts']:3d} greedy {row['greedy_tok_s']:5.1f} tok/s  " +
              "  ".join(f"{m} {row[m]['speedup']:.2f}x acc {row[m]['acceptance']:.2f}" for m in methods))
    print("saved", out)


if __name__ == "__main__":
    main()
