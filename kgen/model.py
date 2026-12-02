"""Model dimensions, read from the engine's weights header or a JSON file."""
import json
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

GROUP = 64  # INT8 quantization group along a row (same as the CPU engine)


@dataclass(frozen=True)
class ModelConfig:
    n_layers: int
    hidden: int
    inter: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    vocab: int
    eps: float = 1e-6
    rope_theta: float = 1e6

    @property
    def qdim(self) -> int:
        return self.n_heads * self.head_dim

    @property
    def kvdim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def qkvdim(self) -> int:
        return self.qdim + 2 * self.kvdim

    def to_dict(self) -> dict:
        return asdict(self)


def from_weights(path) -> ModelConfig:
    """Reads the 64-byte LLME header written by scripts/export_weights.py."""
    with open(path, "rb") as f:
        raw = f.read(48)
    magic, version, dtype, L, H, I, nh, nkv, hd, V, eps, theta = struct.unpack("<4s9I2f", raw)
    if magic != b"LLME" or version != 1:
        raise ValueError(f"{path} is not an LLME v1 weights file")
    if dtype != 1:
        raise ValueError("the GPU backend needs an all-INT8 weights file (--dtype int8)")
    return ModelConfig(L, H, I, nh, nkv, hd, V, eps, theta)


def from_json(path) -> ModelConfig:
    return ModelConfig(**json.loads(Path(path).read_text()))


def load(path) -> ModelConfig:
    p = Path(path)
    return from_json(p) if p.suffix == ".json" else from_weights(p)
