"""Numpy reference for the whole forward pass, op for op as the unfused graph
describes it, plus helpers to fill a Runner with the same weights."""
import numpy as np

from . import compile as kcompile
from .layout import pack, quantize_q8
from .model import GROUP, ModelConfig


def rope_tables(cfg: ModelConfig, max_ctx: int):
    half = cfg.head_dim // 2
    i = np.arange(half, dtype=np.float64)
    freq = cfg.rope_theta ** (-2.0 * i / cfg.head_dim)
    ang = np.arange(max_ctx, dtype=np.float64)[:, None] * freq[None, :]
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def random_weights(cfg: ModelConfig, seed=0):
    """Random INT8 weights with the same structure as an exported file."""
    rng = np.random.default_rng(seed)
    H, I = cfg.hidden, cfg.inter

    def mat(rows, cols, std):
        return quantize_q8(rng.normal(0, std, (rows, cols)).astype(np.float32))

    layers = []
    for _ in range(cfg.n_layers):
        layers.append({
            "bqkv": rng.normal(0, 0.1, cfg.qkvdim).astype(np.float32),
            "wqkv": mat(cfg.qkvdim, H, 1 / np.sqrt(H)),
            "wo": mat(H, cfg.qdim, 0.5 / np.sqrt(cfg.qdim)),
            "wgu": mat(2 * I, H, 1 / np.sqrt(H)),
            "wd": mat(H, I, 0.5 / np.sqrt(I)),
        })
    return {"layers": layers,
            "final_norm": (1 + 0.1 * rng.normal(size=H)).astype(np.float32),
            "embed": mat(cfg.vocab, H, 1.0)}


def dequant(qs):
    q, s = qs
    return q.astype(np.float32) * np.repeat(s, GROUP, axis=1)


class Reference:
    """Float32 numpy model with a KV cache; same math as the CPU engine."""

    def __init__(self, cfg: ModelConfig, w, max_ctx):
        self.cfg, self.w, self.max_ctx = cfg, w, max_ctx
        self.cos, self.sin = rope_tables(cfg, max_ctx)
        L, nkv, hd = cfg.n_layers, cfg.n_kv_heads, cfg.head_dim
        self.k = np.zeros((L, nkv, max_ctx, hd), np.float32)
        self.v = np.zeros_like(self.k)
        self.pos = 0
        self.W = [{k: (dequant(v) if isinstance(v, tuple) else v) for k, v in lw.items()}
                  for lw in w["layers"]]
        self.E = dequant(w["embed"])

    def _rms(self, x):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + self.cfg.eps)

    def _rope(self, v, pos):
        half = self.cfg.head_dim // 2
        c, s = self.cos[pos][:, None, :], self.sin[pos][:, None, :]
        a, b = v[..., :half], v[..., half:]
        return np.concatenate([a * c - b * s, b * c + a * s], -1)

    def forward(self, tokens):
        c = self.cfg
        T, hd, nh, nkv = len(tokens), c.head_dim, c.n_heads, c.n_kv_heads
        pos = np.arange(self.pos, self.pos + T)
        x = self.E[tokens].copy()
        for l, W in enumerate(self.W):
            qkv = self._rms(x) @ W["wqkv"].T + W["bqkv"]
            q = self._rope(qkv[:, :c.qdim].reshape(T, nh, hd), pos)
            k = self._rope(qkv[:, c.qdim:c.qdim + c.kvdim].reshape(T, nkv, hd), pos)
            v = qkv[:, c.qdim + c.kvdim:].reshape(T, nkv, hd)
            self.k[l][:, pos] = k.transpose(1, 0, 2)
            self.v[l][:, pos] = v.transpose(1, 0, 2)
            att = np.zeros((T, nh, hd), np.float32)
            for t in range(T):
                n = pos[t] + 1
                for h in range(nh):
                    kvh = h // (nh // nkv)
                    s = self.k[l, kvh, :n] @ q[t, h] / np.sqrt(hd)
                    p = np.exp(s - s.max())
                    att[t, h] = (p / p.sum()) @ self.v[l, kvh, :n]
            x = x + att.reshape(T, -1) @ W["wo"].T
            gu = self._rms(x) @ W["wgu"].T
            g, u = gu[:, 0::2], gu[:, 1::2]
            x = x + (g / (1 + np.exp(-g)) * u) @ W["wd"].T
        self.pos += T
        xn = self._rms(x[-1]) * self.w["final_norm"]
        return self.E @ xn


def load_runner(runner, prog, w, max_ctx, tmax):
    """Allocates every buffer the program binds and uploads the weights in the
    layouts the compiler chose."""
    cfg = prog.cfg
    for name, (dt, n) in kcompile.buffer_sizes(cfg, tmax, max_ctx).items():
        if name.startswith("L."):
            for l in range(cfg.n_layers):
                runner.put(f"{l}.{name[2:]}", np.zeros(n, dt))
        else:
            runner.put(name, np.zeros(n, dt))
    cos, sin = rope_tables(cfg, max_ctx)
    runner.put("rope_cos", cos.reshape(-1))
    runner.put("rope_sin", sin.reshape(-1))
    for l, lw in enumerate(w["layers"]):
        runner.put(f"{l}.bqkv", lw["bqkv"])
        for m in ("wqkv", "wo", "wgu", "wd"):
            q, s = pack(*lw[m], prog.layouts[m])
            runner.put(f"{l}.{m}.q", q)
            runner.put(f"{l}.{m}.s", s)
    q, s = pack(*w["embed"], prog.layouts["embed"])
    runner.put("embed.q", q)
    runner.put("embed.s", s)
    runner.put("final_norm", w["final_norm"])


def matmul_node_reference(node, env, cfg: ModelConfig, mode, T, pos0, max_ctx):
    """Expected effect of one (possibly fused) matmul node on `env`, a dict
    of numpy arrays keyed by buffer name (layer 0 for "L." names)."""
    def key(n):
        return "0." + n[2:] if n.startswith("L.") else n

    R, C = node.attrs["rows"], node.attrs["cols"]
    Wd = dequant((env[key(node.inputs[0])].reshape(R, C), env[key(node.inputs[1])].reshape(R, C // GROUP)))
    rows = 1 if (mode == "decode" or node.attrs.get("last_row")) else T
    X = env[key(node.inputs[2])][:rows * C].reshape(rows, C).astype(np.float64)
    Y = X @ Wd.T.astype(np.float64)
    if "inv_rms" in node.prologue:
        Y /= np.sqrt((X * X).mean(1, keepdims=True) + cfg.eps)
    out = {}
    ops = [e["op"] for e in node.epilogue]
    for e in node.epilogue:
        if e["op"] == "add_bias":
            Y += env[key(e["inputs"][0])][None, :R]
    if "residual_add" in ops:
        x = env[node.outputs[0]].copy()
        x[:rows * R] += Y.reshape(-1)
        out[node.outputs[0]] = x
    elif "rope_kv" in ops:
        hd, half, nh, nkv = cfg.head_dim, cfg.head_dim // 2, cfg.n_heads, cfg.n_kv_heads
        cos, sin = rope_tables(cfg, max_ctx)
        y = Y[0]
        q = env["q"].copy()
        kc = env["0.kcache"].copy().reshape(nkv, max_ctx, hd)
        vc = env["0.vcache"].copy().reshape(nkv, max_ctx, hd)
        for head in range(nh + 2 * nkv):
            v = y[head * hd:(head + 1) * hd]
            if head < nh + nkv:
                a, b = v[:half], v[half:]
                v = np.concatenate([a * cos[pos0] - b * sin[pos0], b * cos[pos0] + a * sin[pos0]])
            if head < nh:
                q[head * hd:(head + 1) * hd] = v
            elif head < nh + nkv:
                kc[head - nh, pos0] = v
            else:
                vc[head - nh - nkv, pos0] = v
        out.update({"q": q, "0.kcache": kc.reshape(-1), "0.vcache": vc.reshape(-1)})
    elif "swiglu" in ops:
        g, u = Y[0, 0::2], Y[0, 1::2]
        h = env[node.outputs[0]].copy()
        h[:len(g)] = g / (1 + np.exp(-g)) * u
        out[node.outputs[0]] = h
    else:
        y = env[node.outputs[0]].copy()
        y[:rows * R] = Y.reshape(-1)
        out[node.outputs[0]] = y
    return out
