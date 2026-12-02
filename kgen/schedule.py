"""Schedules: how a kernel maps its work onto work-groups and registers.

A schedule is a plain dict so it can live in tune_cache.json. Two matvec
variants (decode) and one tiled GEMM (prefill) are searched by the tuner.
"""
import itertools

# Untuned defaults: what you would write by hand without measuring.
DEFAULT_MATVEC = {"variant": "coop", "wg": 128, "rpw": 4, "vec": 4, "unroll": 1, "local_x": 1}
DEFAULT_GEMM = {"tr": 32, "tt": 32, "mr": 2, "mt": 2, "tk": 32, "half": 0}


def matvec_space(rows: int, cols: int, pair: bool):
    """Cooperative variant: `wg // rpw` lanes split each row's columns, then
    reduce in local memory. Row-thread variant: one work-item per row (pair),
    no reduction, weights in the q8_tiled16 layout so neighbouring work-items
    read neighbouring bytes."""
    out = []
    for wg, rpw, vec, unroll, lx in itertools.product(
            (64, 128, 256), (1, 2, 4, 8, 16), (4, 8, 16), (1, 2, 4, 8), (0, 1)):
        lanes = wg // rpw
        if lanes < 4:
            continue
        if unroll * lanes * vec > cols:   # unrolled body longer than a row
            continue
        out.append({"variant": "coop", "wg": wg, "rpw": rpw, "vec": vec,
                    "unroll": unroll, "local_x": lx})
    for wg, unroll, lx in itertools.product((32, 64, 128, 256), (1, 2, 4, 8), (0, 1)):
        if unroll * 16 > cols:
            continue
        out.append({"variant": "rowthread", "wg": wg, "vec": 16, "unroll": unroll, "local_x": lx})
    return out


def gemm_space(rows: int, cols: int, half: bool = False):
    """half=True searches FP16 tiles (cl_khr_fp16) instead of FP32."""
    out = []
    for tr, tt, mr, mt, tk in itertools.product(
            (16, 32, 64), (8, 16, 32, 64), (1, 2, 4, 8), (1, 2, 4), (32, 64)):
        if mr > tr or mt > tt:
            continue
        wg = (tr // mr) * (tt // mt)
        if not 32 <= wg <= 256:
            continue
        if (tr + tt) * (tk + 1) * (2 if half else 4) > 32 * 1024:   # local memory budget
            continue
        out.append({"tr": tr, "tt": tt, "mr": mr, "mt": mt, "tk": tk, "half": int(half)})
    return out


def wg_size(kind: str, s: dict) -> int:
    if kind == "gemm":
        return (s["tr"] // s["mr"]) * (s["tt"] // s["mt"])
    return s["wg"]
