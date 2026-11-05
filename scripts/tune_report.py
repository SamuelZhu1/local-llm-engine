"""Summarises `kgen tune --results` files: per kernel, default vs best, and
how register-hungry schedules behave (private memory = spills, and the
largest work-group the driver still allows).

    python scripts/tune_report.py results/tune_<gpu>.json [results/tune_<gpu>_fp16.json]
"""
import json
import sys
from collections import defaultdict


def fmt(x, n=1):
    return "-" if x is None else f"{x:.{n}f}"


def report(path):
    data = json.load(open(path))
    print(f"# {path}  ({data['device']})")
    for key, rows in data["results"].items():
        ok = [r for r in rows if r.get("status") == "ok"]
        rej = [r for r in rows if r.get("status", "").startswith("rejected")]
        bad = [r for r in rows if r.get("status") in ("wrong_result", "build_failed")]
        default = rows[0].get("time_us")
        best = min(ok, key=lambda r: r["time_us"]) if ok else None
        print(f"\n## {key}: {len(ok)} ran, {len(rej)} rejected (work-group too big for the registers), "
              f"{len(bad)} wrong/failed")
        if best:
            print(f"default {fmt(default)} us, best {fmt(best['time_us'])} us "
                  f"({fmt(default / best['time_us'], 2) if default else '-'}x), {best['schedule']}, "
                  f"private mem {best.get('private_mem')} B")
        # registers vs speed: group by the knob that sets registers per work-item
        if key.startswith("matvec"):
            knob = lambda s: f"unroll {s['unroll']} x vec {s['vec']}"  # noqa: E731
        else:
            knob = lambda s: f"micro-tile {s['mr']}x{s['mt']}"  # noqa: E731
        groups = defaultdict(list)
        for r in rows:
            if "schedule" in r and r.get("status") != "build_failed":
                groups[knob(r["schedule"])].append(r)
        print(f"{'knob':24s} {'ran':>4s} {'rejected':>8s} {'max private B':>13s} {'min max_wg':>10s} {'best us':>9s}")
        for k in sorted(groups, key=lambda k: [int(t) for t in k.replace('x', ' ').split() if t.isdigit()]):
            g = groups[k]
            ran = [r for r in g if r.get("status") == "ok"]
            print(f"{k:24s} {len(ran):4d} {sum(1 for r in g if r.get('status', '').startswith('rejected')):8d} "
                  f"{max((r.get('private_mem') or 0) for r in g):13d} "
                  f"{min((r.get('max_wg') or 0) for r in g):10d} "
                  f"{fmt(min((r['time_us'] for r in ran), default=None)):>9s}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        report(p)
