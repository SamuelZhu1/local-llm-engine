"""Graph IR for one decoder layer, plus the embedding and the output head.

Each node is one op as a textbook implementation would launch it. Tensor
names double as the buffer names the host binds ("L." = per-layer weight or
cache). `T` (tokens in the chunk) stays symbolic; mode picks decode (T == 1,
matrix-vector) or prefill (T > 1, matrix-matrix).
"""
from dataclasses import dataclass, field

from .model import ModelConfig

# Ops a matmul may absorb as an epilogue.
POINTWISE = {"add_bias", "residual_add"}   # out[t, r] depends on acc[t, r] only
PAIRWISE = {"rope_kv", "swiglu"}           # out depends on acc at two rows


@dataclass
class Node:
    op: str
    inputs: list
    outputs: list
    attrs: dict = field(default_factory=dict)
    # Filled in by the fusion pass for matmul nodes.
    prologue: list = field(default_factory=list)
    epilogue: list = field(default_factory=list)

    def __repr__(self) -> str:
        extra = ""
        if self.prologue or self.epilogue:
            extra = f" [{'+'.join(self.prologue + ['matmul'] + [e['op'] for e in self.epilogue])}]"
        return f"{self.op}({', '.join(self.inputs)}) -> {', '.join(self.outputs)}{extra}"


@dataclass
class Graph:
    mode: str                    # "decode" or "prefill"
    cfg: ModelConfig
    pre: list                    # runs once before the layers
    layer: list                  # runs once per layer
    post: list                   # runs once after the layers

    def all_nodes(self):
        return self.pre + self.layer + self.post

    def launches_per_token(self) -> int:
        return len(self.pre) + self.cfg.n_layers * len(self.layer) + len(self.post)


def matmul(w: str, x: str, y: str, rows: int, cols: int) -> Node:
    return Node("matmul", [f"L.{w}.q", f"L.{w}.s", x], [y],
                {"weight": w, "rows": rows, "cols": cols})


def build_graph(cfg: ModelConfig, mode: str) -> Graph:
    """The unfused op sequence of the Qwen2 forward pass, as the CPU engine
    runs it with fusion switched off. RMSNorm gammas are already folded into
    the QKV and gate/up weights by the exporter, so the in-layer norms have
    no gamma (gamma=None)."""
    assert mode in ("decode", "prefill")
    H, I = cfg.hidden, cfg.inter
    pre = [Node("embed", ["tokens", "embed.q", "embed.s"], ["x"])]
    layer = [
        Node("rmsnorm", ["x"], ["xb"], {"gamma": None, "cols": H}),
        matmul("wqkv", "xb", "qkv", cfg.qkvdim, H),
        Node("add_bias", ["qkv", "L.bqkv"], ["qkv"], {"cols": cfg.qkvdim}),
        Node("rope_kv", ["qkv", "rope_cos", "rope_sin"], ["q", "L.kcache", "L.vcache"]),
        Node("attention", ["q", "L.kcache", "L.vcache"], ["att"]),
        matmul("wo", "att", "tmp", H, cfg.qdim),
        Node("residual_add", ["x", "tmp"], ["x"], {"cols": H}),
        Node("rmsnorm", ["x"], ["xb"], {"gamma": None, "cols": H}),
        matmul("wgu", "xb", "gu", 2 * I, H),
        Node("swiglu", ["gu"], ["h"], {"inter": I}),
        matmul("wd", "h", "tmp", H, I),
        Node("residual_add", ["x", "tmp"], ["x"], {"cols": H}),
    ]
    post = [
        Node("rmsnorm", ["x", "final_norm"], ["xb"], {"gamma": "final_norm", "cols": H, "last_row": True}),
        Node("matmul", ["embed.q", "embed.s", "xb"], ["logits"],
             {"weight": "embed", "rows": cfg.vocab, "cols": H, "last_row": True}),
    ]
    return Graph(mode, cfg, pre, layer, post)


def logits_all_post(cfg: ModelConfig) -> list:
    """Output head for every position of a prefill chunk (for perplexity):
    final norm on all rows, then the lm_head as a GEMM into all_logits."""
    return [
        Node("rmsnorm", ["x", "final_norm"], ["xb"], {"gamma": "final_norm", "cols": cfg.hidden}),
        Node("matmul", ["embed.q", "embed.s", "xb"], ["all_logits"],
             {"weight": "embed", "rows": cfg.vocab, "cols": cfg.hidden}),
    ]
