"""Speculative decoding on the tiny random Qwen2: the verify step, cache
rollback, the few-token kernel, and that every drafter reproduces greedy
output token for token."""
import numpy as np
import pytest

import llmengine
from spec_decode import (AdaptiveK, DraftModelDrafter, PromptLookupDrafter,
                         greedy, speculative)

K = llmengine.kernels


@pytest.mark.parametrize("T", [1, 2, 3, 4, 5, 7, 8, 9, 16])
@pytest.mark.parametrize("block", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("avx512", [False, True])
def test_small_batch_kernel_matches_tiled_gemm(T, block, avx512):
    if avx512 and not K.HAS_AVX512:
        pytest.skip("built without LLE_AVX512")
    rng = np.random.default_rng(T)
    rows, cols = 37, 256
    w = rng.standard_normal((rows, cols)).astype(np.float32)
    g = w.reshape(rows, cols // 64, 64)
    s = (np.abs(g).max(2) / 127).astype(np.float32)
    q = np.clip(np.rint(g / s[..., None]), -127, 127).astype(np.int8).reshape(rows, cols)
    X = rng.standard_normal((T, cols)).astype(np.float32)
    K.set_block(block)
    K.set_avx512(avx512)
    try:
        got = K.gemm_q8_small(q, s, X, T, rows, cols)
    finally:
        K.set_block(0)
        K.set_avx512(True)
    ref = K.gemm_q8(q, s, X, T, rows, cols)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


@pytest.fixture
def prompt():
    return np.random.default_rng(3).integers(0, 512, size=24).astype(np.int32)


@pytest.mark.parametrize("which", ["fp32", "int8"])
def test_verify_returns_the_greedy_token_after_each_position(tiny_model, prompt, which):
    _, fp32, int8 = tiny_model
    m = llmengine.Model(str(fp32 if which == "fp32" else int8), threads=2, max_ctx=512)
    m.prefill(prompt[:10])
    chunk = prompt[10:16]
    got = m.verify(chunk)
    assert m.pos == 16
    m.reset()
    m.prefill(prompt[:10])
    want = [int(m.decode(int(t)).argmax()) for t in chunk]
    assert list(got) == want


def test_truncate_rolls_the_cache_back(tiny_model, prompt):
    _, fp32, _ = tiny_model
    m = llmengine.Model(str(fp32), threads=2, max_ctx=512)
    m.prefill(prompt[:12])
    ref = m.decode(int(prompt[12]))
    m.reset()
    m.prefill(prompt[:12])
    m.verify(np.array([7, 8, 9, 10], np.int32))  # tokens that get rejected
    m.truncate(12)
    again = m.decode(int(prompt[12]))
    assert np.abs(again - ref).max() < 1e-5
    with pytest.raises(Exception):
        m.truncate(m.pos + 1)


def test_verify_rejects_too_many_tokens(tiny_model, prompt):
    _, fp32, _ = tiny_model
    m = llmengine.Model(str(fp32), threads=2, max_ctx=512)
    with pytest.raises(Exception):
        m.verify(np.zeros(llmengine.Model.max_verify + 1, np.int32))


def test_prompt_lookup_proposes_what_followed_the_last_match():
    d = PromptLookupDrafter(max_ngram=3)
    seq = [5, 6, 7, 8, 9, 1, 2, 5, 6, 7]
    assert d.propose(seq, 3) == [8, 9, 1]
    assert d.propose([1, 2, 3], 3) == []


@pytest.mark.parametrize("drafter", ["lookup", "model"])
@pytest.mark.parametrize("policy", ["k1", "k4", "k8", "adaptive"])
def test_speculative_output_equals_greedy(tiny_model, prompt, drafter, policy):
    _, fp32, int8 = tiny_model
    target = llmengine.Model(str(fp32), threads=2, max_ctx=512)
    # The INT8 copy of the same model is a cheap, mostly-agreeing drafter.
    draft = llmengine.Model(str(int8), threads=2, max_ctx=512)
    ids = prompt.tolist() * 2  # repeats give prompt lookup something to find
    ref, _ = greedy(target, ids, 40, eos=set())
    d = PromptLookupDrafter() if drafter == "lookup" else DraftModelDrafter(draft)
    if policy == "adaptive":
        t_ver = {n: 1.0 + 0.2 * n for n in range(1, 10)}
        out, st = speculative(target, d, ids, 40, set(),
                              adaptive=AdaptiveK(1.0, t_ver, 0.1 if drafter == "model" else 0.0, 8))
    else:
        out, st = speculative(target, d, ids, 40, set(), k=int(policy[1:]))
    assert out == ref
    assert st.generated == 40
    if drafter == "model":
        assert st.accepted > 0


def test_speculative_stops_at_eos(tiny_model, prompt):
    _, fp32, int8 = tiny_model
    target = llmengine.Model(str(fp32), threads=2, max_ctx=512)
    draft = llmengine.Model(str(int8), threads=2, max_ctx=512)
    ref, _ = greedy(target, prompt.tolist(), 30, eos=set())
    stop = ref[12]
    want, _ = greedy(target, prompt.tolist(), 30, eos={stop})
    out, _ = speculative(target, DraftModelDrafter(draft), prompt.tolist(), 30, {stop}, k=4)
    assert out == want and out[-1] == stop


def test_adaptive_policy_turns_drafting_off_when_drafts_miss():
    t_ver = {n: 1.0 + 0.5 * (n - 1) for n in range(1, 10)}
    pol = AdaptiveK(1.0, t_ver, 0.0, 8, a0=0.9)
    assert pol.choose() > 0
    for _ in range(20):
        pol.update(4, 0)
    picks = [pol.choose() for _ in range(16)]
    assert picks.count(0) >= 14  # only the periodic probes draft
