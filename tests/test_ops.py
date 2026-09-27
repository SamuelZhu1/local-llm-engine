"""Each kernel against the matching PyTorch op, scored with PCC (Pearson
correlation coefficient) and max absolute error."""
import numpy as np
import pytest
import torch

from export_weights import quantize_q8
from llmengine import kernels as K

rng = np.random.default_rng(0)


def pcc(a, b):
    return np.corrcoef(np.ravel(a), np.ravel(b))[0, 1]


def dequant(q, s):
    rows, cols = q.shape
    return (q.reshape(rows, -1, K.GROUP).astype(np.float32) * s[..., None]).reshape(rows, cols)


@pytest.mark.parametrize("rows,cols", [(1152, 896), (896, 4864), (37, 128)])
def test_gemv_f32(rows, cols):
    w = rng.standard_normal((rows, cols), dtype=np.float32)
    x = rng.standard_normal(cols, dtype=np.float32)
    y = K.gemv_f32(w, x, rows, cols)
    ref = (torch.from_numpy(w) @ torch.from_numpy(x)).numpy()
    assert pcc(y, ref) > 0.99999
    assert np.abs(y - ref).max() < 1e-3


@pytest.mark.parametrize("rows,cols", [(1152, 896), (896, 4864)])
def test_gemv_q8_matches_dequantized_matmul(rows, cols):
    w = rng.standard_normal((rows, cols), dtype=np.float32)
    x = rng.standard_normal(cols, dtype=np.float32)
    q, s = quantize_q8(w)
    y = K.gemv_q8(q, s, x, rows, cols)
    ref = (torch.from_numpy(dequant(q, s)) @ torch.from_numpy(x)).numpy()
    assert pcc(y, ref) > 0.99999
    # and the quantization itself stays close to the FP32 result
    assert pcc(y, w @ x) > 0.999


def test_quantize_round_trip_error_is_within_half_a_step():
    w = rng.standard_normal((16, 256), dtype=np.float32)
    q, s = quantize_q8(w)
    err = np.abs(dequant(q, s) - w).reshape(16, -1, K.GROUP)
    assert (err <= s[..., None] / 2 + 1e-7).all()


@pytest.mark.parametrize("T", [2, 33, 256])
def test_gemm_q8_matches_torch(T):
    rows, cols = 896, 896
    w = rng.standard_normal((rows, cols), dtype=np.float32)
    X = rng.standard_normal((T, cols), dtype=np.float32)
    q, s = quantize_q8(w)
    Y = K.gemm_q8(q, s, X, T, rows, cols)
    ref = (torch.from_numpy(X) @ torch.from_numpy(dequant(q, s)).T).numpy()
    assert pcc(Y, ref) > 0.99999
    assert np.abs(Y - ref).max() < 1e-2


def test_fused_swiglu_matches_torch():
    inter, cols = 4864, 896
    gate = rng.standard_normal((inter, cols), dtype=np.float32) * 0.05
    up = rng.standard_normal((inter, cols), dtype=np.float32) * 0.05
    x = rng.standard_normal(cols, dtype=np.float32)
    q, s = quantize_q8(np.stack([gate, up], 1).reshape(2 * inter, cols))
    h = K.rmsnorm_swiglu_q8(x, q, s, inter, cols, 1e-6)
    wg = dequant(q, s)
    xt = torch.from_numpy(x)
    xn = xt * torch.rsqrt(xt.pow(2).mean() + 1e-6)
    ref = (torch.nn.functional.silu(torch.from_numpy(wg[0::2]) @ xn)
           * (torch.from_numpy(wg[1::2]) @ xn)).numpy()
    assert pcc(h, ref) > 0.99999


def test_rope_matches_transformers():
    from transformers.models.qwen2.modeling_qwen2 import rotate_half
    hd, pos, theta = 64, 77, 1e6
    inv = 1.0 / theta ** (np.arange(0, hd, 2) / hd)
    ang = pos * inv
    v = rng.standard_normal(hd, dtype=np.float32)
    out = K.rope(v, np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32))
    cos = torch.from_numpy(np.concatenate([np.cos(ang)] * 2).astype(np.float32))
    sin = torch.from_numpy(np.concatenate([np.sin(ang)] * 2).astype(np.float32))
    vt = torch.from_numpy(v)
    ref = (vt * cos + rotate_half(vt) * sin).numpy()
    assert np.abs(out - ref).max() < 1e-5


@pytest.mark.parametrize("n", [1, 7, 300])
def test_attention_matches_sdpa(n):
    hd = 64
    q = rng.standard_normal(hd, dtype=np.float32)
    k = rng.standard_normal((n, hd), dtype=np.float32)
    v = rng.standard_normal((n, hd), dtype=np.float32)
    out = K.attention(q, k, v, 1 / np.sqrt(hd))
    ref = torch.nn.functional.scaled_dot_product_attention(
        torch.from_numpy(q)[None, None, None], torch.from_numpy(k)[None, None],
        torch.from_numpy(v)[None, None])[0, 0, 0].numpy()
    assert np.abs(out - ref).max() < 1e-5
