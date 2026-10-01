"""Decode loop to run under perf, plus a quick fusion on/off comparison.

    perf record -e cpu-clock -g -- python scripts/profile_decode.py weights_int8.bin
    perf report --stdio --no-children | head -40

Without perf, it just prints decode tok/s for each fusion setting.
"""
import argparse
import statistics
import time

import numpy as np

import llmengine


def decode_rate(m, prompt, new, runs):
    rates = []
    for _ in range(runs + 1):
        m.reset()
        tok = int(m.prefill(prompt).argmax())
        t0 = time.perf_counter()
        for _ in range(new):
            tok = int(m.decode(tok).argmax())
        rates.append(new / (time.perf_counter() - t0))
    return statistics.median(rates[1:])  # first run is a warm-up


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=5)
    a = ap.parse_args()

    m = llmengine.Model(a.weights, threads=a.threads, max_ctx=1024)
    prompt = np.random.default_rng(0).integers(1000, 50000, size=32).astype(np.int32)
    settings = [(True, True), (False, True), (True, False), (False, False)]
    rates = {s: [] for s in settings}
    # Settings are interleaved round by round so drift in CPU speed (turbo,
    # other load) hits all of them equally instead of whichever ran last.
    for _ in range(a.rounds):
        for norm, swiglu in settings:
            m.fuse_norm, m.fuse_swiglu = norm, swiglu
            rates[(norm, swiglu)].append(decode_rate(m, prompt, a.new, a.runs))
    base = statistics.median(rates[(False, False)])
    for (norm, swiglu), r in rates.items():
        med = statistics.median(r)
        print(f"fuse_norm={norm!s:5} fuse_swiglu={swiglu!s:5}  decode {med:6.1f} tok/s "
              f"(range {min(r):.1f}-{max(r):.1f}, {100 * (med / base - 1):+.1f}% vs unfused)", flush=True)


if __name__ == "__main__":
    main()
