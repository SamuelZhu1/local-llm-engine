"""Convert a Hugging Face Qwen2 checkpoint into the engine's flat weights file.

The RMSNorm gammas in front of the QKV and gate/up projections are folded into
those weight matrices here, so the engine can fuse each norm into the matmul
that follows it. Gate and up rows are interleaved for the fused SwiGLU kernel.

Usage:
    python scripts/export_weights.py --model-dir /path/to/Qwen2.5-0.5B-Instruct \
        --dtype int8 --out weights_int8.bin
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

GROUP = 64
ALIGN = 64


class LazyTensors:
    """Reads .safetensors files without PyTorch, one tensor at a time, so a
    3B checkpoint (12 GB as FP32) exports in a few GB of RAM. NumPy has no
    bfloat16, so BF16 tensors are widened to FP32 by shifting their 16 bits
    into the top half of a uint32 (bf16 is the top half of an fp32)."""

    def __init__(self, files):
        self._where = {}
        for path in files:
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(n))
            data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
            for name, info in header.items():
                if name != "__metadata__":
                    self._where[name] = (data, info)

    def __contains__(self, name):
        return name in self._where

    def __getitem__(self, name):
        data, info = self._where[name]
        a, b = info["data_offsets"]
        raw = data[a:b]
        dt = info["dtype"]
        if dt == "BF16":
            arr = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif dt == "F16":
            arr = raw.view(np.float16).astype(np.float32)
        elif dt == "F32":
            arr = np.array(raw.view(np.float32))
        else:
            raise SystemExit(f"{name}: dtype {dt} is not supported")
        return arr.reshape(info["shape"])


def load_tensors(model_dir: Path) -> LazyTensors:
    return LazyTensors(sorted(model_dir.glob("*.safetensors")))


def quantize_q8(w: np.ndarray):
    """Symmetric INT8 per group of 64 values along each row."""
    rows, cols = w.shape
    assert cols % GROUP == 0, f"cols={cols} is not a multiple of {GROUP}"
    g = w.reshape(rows, cols // GROUP, GROUP).astype(np.float32)
    scale = np.abs(g).max(axis=2) / 127.0
    safe = np.where(scale == 0, 1.0, scale)
    q = np.clip(np.rint(g / safe[..., None]), -127, 127).astype(np.int8)
    return q.reshape(rows, cols), scale.astype(np.float32)


class Writer:
    def __init__(self, path: Path):
        self.f = open(path, "wb")

    def pad(self):
        off = self.f.tell()
        rem = (-off) % ALIGN
        if rem:
            self.f.write(b"\0" * rem)

    def raw(self, arr: np.ndarray):
        self.pad()
        self.f.write(np.ascontiguousarray(arr).tobytes())

    def mat(self, w: np.ndarray, q8: bool):
        if q8:
            q, s = quantize_q8(w)
            self.raw(q)
            self.raw(s)
        else:
            self.raw(w.astype(np.float32))

    def close(self):
        self.f.close()


def export(model_dir: Path, out: Path, q8: bool, fp32_embed: bool = False):
    cfg = json.loads((model_dir / "config.json").read_text())
    t = load_tensors(model_dir)
    L = cfg["num_hidden_layers"]
    H = cfg["hidden_size"]
    nh = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    hd = cfg.get("head_dim", H // nh)
    I = cfg["intermediate_size"]
    V = cfg["vocab_size"]
    eps = cfg["rms_norm_eps"]
    # Older configs keep rope_theta at the top level; newer Transformers
    # versions save it inside rope_parameters.
    theta = cfg.get("rope_theta") or cfg.get("rope_parameters", {}).get("rope_theta")
    if theta is None:
        raise SystemExit("config.json has no rope_theta")

    w = Writer(out)
    dtype = (2 if fp32_embed else 1) if q8 else 0
    header = struct.pack("<4s9I2f", b"LLME", 1, dtype, L, H, I, nh,
                         nkv, hd, V, eps, theta)
    w.f.write(header.ljust(64, b"\0"))

    for i in range(L):
        p = f"model.layers.{i}."
        g_in = t[p + "input_layernorm.weight"]
        g_post = t[p + "post_attention_layernorm.weight"]
        wq, wk, wv = (t[p + f"self_attn.{n}_proj.weight"] for n in "qkv")
        bq, bk, bv = (t[p + f"self_attn.{n}_proj.bias"] for n in "qkv")
        wqkv = np.concatenate([wq, wk, wv], axis=0) * g_in[None, :]
        bqkv = np.concatenate([bq, bk, bv]).astype(np.float32)
        gate = t[p + "mlp.gate_proj.weight"] * g_post[None, :]
        up = t[p + "mlp.up_proj.weight"] * g_post[None, :]
        wgu = np.stack([gate, up], axis=1).reshape(2 * I, H)

        w.raw(bqkv)
        w.mat(wqkv, q8)
        w.mat(t[p + "self_attn.o_proj.weight"], q8)
        w.mat(wgu, q8)
        w.mat(t[p + "mlp.down_proj.weight"], q8)

    w.raw(t["model.norm.weight"].astype(np.float32))
    embed = t["model.embed_tokens.weight"]
    if not cfg.get("tie_word_embeddings", False) and "lm_head.weight" in t:
        raise SystemExit("untied lm_head is not supported yet")
    w.mat(embed, q8 and not fp32_embed)
    w.close()
    print(f"wrote {out} ({out.stat().st_size / 1e9:.3f} GB, {'int8' if q8 else 'fp32'})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--dtype", choices=["fp32", "int8"], default="int8")
    ap.add_argument("--fp32-embed", action="store_true",
                    help="keep the tied embedding / lm_head in FP32 (INT8 layers only)")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    export(a.model_dir, a.out, a.dtype == "int8", a.fp32_embed)


if __name__ == "__main__":
    main()
