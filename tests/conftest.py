"""Shared fixtures: a tiny randomly initialised Qwen2 model built from a config,
so the full-model tests run in CI without downloading the real 1 GB weights."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # kgen

TINY = dict(
    vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
    rms_norm_eps=1e-6, rope_theta=1_000_000.0, tie_word_embeddings=True,
)


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory):
    torch = pytest.importorskip("torch")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from export_weights import export

    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(**TINY)).eval()
    # Random init leaves norms at 1 and biases at 0; perturb them so the
    # gamma folding and bias paths are actually exercised.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("layernorm.weight") or name.endswith("norm.weight"):
                p.add_(0.1 * torch.randn_like(p))
            if name.endswith("_proj.bias"):
                p.copy_(0.1 * torch.randn_like(p))
    d = tmp_path_factory.mktemp("tiny")
    model.save_pretrained(d)
    fp32, int8 = d / "fp32.bin", d / "int8.bin"
    export(d, fp32, q8=False)
    export(d, int8, q8=True)
    return model, fp32, int8
