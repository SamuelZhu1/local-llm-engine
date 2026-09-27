"""Full model against Hugging Face Transformers, on a tiny random Qwen2."""
import numpy as np
import pytest
import torch

import llmengine


def pcc(a, b):
    return np.corrcoef(np.ravel(a), np.ravel(b))[0, 1]


@pytest.fixture
def prompt():
    return np.random.default_rng(1).integers(0, 512, size=40).astype(np.int32)


def reference(model, ids):
    with torch.no_grad():
        out = model(torch.tensor(ids[None].astype(np.int64)), output_hidden_states=True)
    return out.logits[0].numpy(), [h[0].numpy() for h in out.hidden_states]


def test_fp32_engine_matches_pytorch(tiny_model, prompt):
    model, fp32, _ = tiny_model
    ref, _ = reference(model, prompt)
    m = llmengine.Model(str(fp32), threads=2, max_ctx=512)
    logits = m.prefill_all(prompt)
    assert pcc(logits, ref) > 0.99999
    assert (logits.argmax(1) == ref.argmax(1)).all()


def test_per_layer_trace_matches_hidden_states(tiny_model, prompt):
    # The first layer whose PCC drops is where a kernel bug lives.
    model, fp32, _ = tiny_model
    _, hidden = reference(model, prompt)
    m = llmengine.Model(str(fp32), threads=2, max_ctx=512)
    m.trace = True
    m.prefill(prompt)
    tr = m.get_trace()
    # hidden[l+1] is the output of layer l; the last one is after the final norm
    for layer, got in enumerate(tr[:-1]):
        assert pcc(got, hidden[layer + 1]) > 0.99999, f"layer {layer} diverged"


def test_decode_path_equals_prefill_path(tiny_model, prompt):
    _, fp32, _ = tiny_model
    m = llmengine.Model(str(fp32), threads=2, max_ctx=512)
    last = m.prefill(prompt)
    m.reset()
    for t in prompt:
        step = m.decode(int(t))
    assert np.abs(step - last).max() < 1e-4


@pytest.mark.parametrize("fuse_norm,fuse_swiglu", [(False, False), (True, False), (False, True)])
def test_fusion_switches_do_not_change_results(tiny_model, prompt, fuse_norm, fuse_swiglu):
    _, _, int8 = tiny_model
    m = llmengine.Model(str(int8), threads=2, max_ctx=512)
    ref = [m.decode(int(t)) for t in prompt][-1]
    m.reset()
    m.fuse_norm, m.fuse_swiglu = fuse_norm, fuse_swiglu
    got = [m.decode(int(t)) for t in prompt][-1]
    # Only the float summation order changes, so differences stay tiny.
    assert pcc(got, ref) > 0.999999
    assert np.abs(got - ref).max() < 5e-4


def test_int8_engine_stays_close_to_pytorch(tiny_model, prompt):
    model, _, int8 = tiny_model
    ref, _ = reference(model, prompt)
    m = llmengine.Model(str(int8), threads=2, max_ctx=512)
    assert m.quantized
    logits = m.prefill_all(prompt)
    assert pcc(logits, ref) > 0.999


def test_int8_file_is_about_a_quarter_of_fp32(tiny_model):
    _, fp32, int8 = tiny_model
    ratio = int8.stat().st_size / fp32.stat().st_size
    assert 0.25 < ratio < 0.30


def test_context_overflow_raises(tiny_model):
    _, fp32, _ = tiny_model
    m = llmengine.Model(str(fp32), threads=1, max_ctx=16)
    with pytest.raises(RuntimeError):
        m.prefill(np.zeros(17, dtype=np.int32))
