"""The CUDA backend against the CPU engine on the tiny random Qwen2.

Skipped when the module was built without -DLLE_CUDA=ON or no NVIDIA GPU
is present (CI only compiles the CUDA code)."""
import struct

import numpy as np
import pytest

import llmengine

pytestmark = pytest.mark.skipif(not getattr(llmengine, "has_cuda", False),
                                reason="built without the CUDA backend")

L = getattr(llmengine, "MatvecLayout", None)
LAYOUTS = ["warp_row", "thread_row", "thread_tiled"]


def pcc(a, b):
    return np.corrcoef(np.ravel(a), np.ravel(b))[0, 1]


def cuda(int8, **kw):
    try:
        return llmengine.CudaModel(str(int8), max_ctx=512, **kw)
    except RuntimeError as e:
        if "CUDA-capable" in str(e) or "cudaSetDevice" in str(e):
            pytest.skip(str(e))
        raise


@pytest.fixture
def prompt():
    return np.random.default_rng(1).integers(0, 512, size=40).astype(np.int32)


def close(got, want, tol):
    assert pcc(got, want) > 1 - tol
    assert np.abs(got - want).max() < 1e2 * tol * np.abs(want).max()


@pytest.mark.parametrize("fused,graph,layout", [
    (True, False, "warp_row"),
    (True, True, "warp_row"),
    (False, False, "warp_row"),
    (False, False, "thread_row"),
    (False, False, "thread_tiled"),
    (False, True, "thread_tiled"),
])
def test_decode_matches_cpu(tiny_model, prompt, fused, graph, layout):
    _, _, int8 = tiny_model
    cpu = llmengine.Model(str(int8), threads=2, max_ctx=512)
    g = cuda(int8, max_chunk=16, fused=fused, graph=graph, prefill_cublas=False,
             layout=getattr(L, layout))
    close(g.prefill(prompt[:32]), cpu.prefill(prompt[:32]), 1e-5)  # chunks of 16, 16
    for t in prompt[32:]:
        close(g.decode(int(t)), cpu.decode(int(t)), 1e-5)
    assert g.pos == cpu.pos == 40


@pytest.mark.parametrize("cublas,tol", [(False, 1e-5), (True, 1e-3)])
def test_prefill_paths_match_cpu(tiny_model, prompt, cublas, tol):
    _, _, int8 = tiny_model
    cpu = llmengine.Model(str(int8), threads=2, max_ctx=512)
    g = cuda(int8, max_chunk=16, prefill_cublas=cublas)  # 40 tokens = 16, 16, 8
    close(g.prefill(prompt), cpu.prefill(prompt), tol)
    cpu.reset()
    g.reset()
    close(g.prefill_all(prompt), cpu.prefill_all(prompt), tol)


def test_greedy_on_device_matches_cpu(tiny_model, prompt):
    _, _, int8 = tiny_model
    cpu = llmengine.Model(str(int8), threads=2, max_ctx=512)
    cpu.prefill(prompt[:-1])
    want, tok = [], int(prompt[-1])
    for _ in range(24):
        tok = int(np.argmax(cpu.decode(tok)))
        want.append(tok)
    for graph in (False, True):
        g = cuda(int8, prefill_cublas=False, graph=graph)
        g.prefill(prompt[:-1])
        assert g.generate_greedy(int(prompt[-1]), 24) == want
        assert g.pos == len(prompt) - 1 + 24


def test_timing_rolls_back_the_cache(tiny_model, prompt):
    _, _, int8 = tiny_model
    g = cuda(int8, prefill_cublas=False)
    first = g.prefill(prompt[:20])
    ms = g.time_decode(int(prompt[20]), 8, runs=3)
    assert len(ms) == 3 and all(m > 0 for m in ms)
    assert g.pos == 20
    # The next real step still sees the cache as it was after prefill.
    cpu = llmengine.Model(str(int8), threads=2, max_ctx=512)
    cpu.prefill(prompt[:20])
    close(g.decode(int(prompt[20])), cpu.decode(int(prompt[20])), 1e-5)
    assert len(g.time_prefill(prompt, runs=2)) == 2
    assert np.isfinite(first).all()


def test_launch_counts(tiny_model):
    _, _, int8 = tiny_model
    g = cuda(int8)
    assert g.launches_per_token == 5 * 2 + 4
    g.fused = False
    assert g.launches_per_token == 12 * 2 + 4


def read_layer0_gateup(path):
    """Layer 0 gate/up INT8 matrix and scales straight from the LLME file."""
    raw = open(path, "rb").read()
    _, _, dtype, n_layers, H, I, nh, nkv, hd, V = struct.unpack_from("<4s9I", raw)
    qkv = (nh + 2 * nkv) * hd
    off = 64

    def take(nbytes):
        nonlocal off
        off = (off + 63) & ~63
        b = raw[off:off + nbytes]
        off += nbytes
        return b

    take(qkv * 4)                                   # bqkv
    take(qkv * H); take(qkv * H // 64 * 4)          # wqkv
    take(H * nh * hd); take(H * nh * hd // 64 * 4)  # wo
    q = np.frombuffer(take(2 * I * H), np.int8).reshape(2 * I, H)
    s = np.frombuffer(take(2 * I * H // 64 * 4), np.float32).reshape(2 * I, H // 64)
    return q, s


@pytest.mark.parametrize("layout", LAYOUTS)
def test_matvec_layouts(tiny_model, layout):
    _, _, int8 = tiny_model
    q, s = read_layer0_gateup(int8)
    w = q.astype(np.float32) * np.repeat(s, 64, axis=1)
    x = np.random.default_rng(2).standard_normal(q.shape[1]).astype(np.float32)
    g = cuda(int8)
    y = g.test_matvec(0, getattr(L, layout), x)
    np.testing.assert_allclose(y, w @ x, rtol=1e-4, atol=1e-4 * np.abs(w @ x).max())
