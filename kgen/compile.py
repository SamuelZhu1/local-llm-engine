"""Driver: graph -> passes -> schedules -> kernels -> manifest for the host."""
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from . import codegen, passes, schedule
from .ir import build_graph, logits_all_post
from .model import ModelConfig

MODES = ("decode", "prefill")


@dataclass
class Program:
    cfg: ModelConfig
    fused: bool
    half: bool
    device: str
    layouts: dict
    kernels: dict = field(default_factory=dict)     # name -> KernelSpec
    programs: dict = field(default_factory=dict)    # mode -> {"pre"|"layer"|"post": [launch]}
    log: list = field(default_factory=list)

    def launches(self, mode: str):
        p = self.programs[mode]
        return len(p["pre"]) + self.cfg.n_layers * len(p["layer"]) + len(p["post"])


def _lookup(cache: dict, device: str, key: str):
    entry = (cache or {}).get(device, {}).get(key)
    return dict(entry["best"]) if entry else None


def _lower(node, mode, cfg, dsched, gsched, layouts):
    op = node.op
    if op == "matmul":
        w = node.attrs["weight"]
        if mode == "decode" or node.attrs.get("last_row"):
            return codegen.emit_matvec(node, cfg, dsched[w], layouts[w])
        return codegen.emit_gemm(node, cfg, gsched[w], layouts[w])
    if op == "embed":
        return codegen.emit_embed(node, cfg, layouts["embed"])
    if op == "rmsnorm":
        return codegen.emit_rmsnorm(node, cfg)
    if op == "add_bias":
        return codegen.emit_add_bias(node, cfg)
    if op == "residual_add":
        return codegen.emit_residual_add(node, cfg)
    if op == "swiglu":
        return codegen.emit_swiglu(node, cfg)
    if op == "rope_kv":
        return codegen.emit_rope_kv(cfg)
    if op == "attention":
        return codegen.emit_attention(cfg)
    raise ValueError(op)


def compile_model(cfg: ModelConfig, fuse: bool = True, tune_cache: dict = None,
                  device: str = "", half: bool = False) -> Program:
    log = []
    graphs = {m: build_graph(cfg, m) for m in MODES}
    if fuse:
        graphs = {m: passes.fuse(g, log) for m, g in graphs.items()}

    # Schedules: tuned entry for this device if there is one, else default.
    dsched = {}
    for n in graphs["decode"].layer + graphs["decode"].post:
        if n.op == "matmul":
            key = codegen._tune_key("matvec", n)
            dsched[n.attrs["weight"]] = _lookup(tune_cache, device, key) or dict(schedule.DEFAULT_MATVEC)
    layouts = passes.assign_layouts(dsched)
    gsched = {}
    for n in graphs["prefill"].layer + logits_all_post(cfg):
        if n.op == "matmul":
            key = codegen._tune_key("gemm", n) + (" fp16" if half else "")
            default = dict(schedule.DEFAULT_GEMM, half=int(half))
            gsched[n.attrs["weight"]] = _lookup(tune_cache, device, key) or default

    prog = Program(cfg, fuse, half, device, layouts, log=log)
    for m, g in graphs.items():
        prog.programs[m] = {}
        for part in ("pre", "layer", "post"):
            launches = []
            for node in getattr(g, part):
                spec = _lower(node, m, cfg, dsched, gsched, layouts)
                old = prog.kernels.get(spec.name)
                if old is not None and old.source != spec.source:
                    raise RuntimeError(f"two different kernels named {spec.name}")
                prog.kernels[spec.name] = spec
                launches.append({"kernel": spec.name, "bind": dict(spec.binds)})
            prog.programs[m][part] = launches
    # prefill_all: same layers as prefill, logits for every position.
    launches = []
    for node in logits_all_post(cfg):
        spec = _lower(node, "prefill", cfg, dsched, gsched, layouts)
        prog.kernels[spec.name] = spec
        launches.append({"kernel": spec.name, "bind": dict(spec.binds)})
    prog.programs["prefill_all"] = dict(prog.programs["prefill"], post=launches)
    return prog


def write(prog: Program, out_dir) -> Path:
    out = Path(out_dir)
    (out / "kernels").mkdir(parents=True, exist_ok=True)
    kernels = []
    for name, k in prog.kernels.items():
        path = out / "kernels" / f"{name}.cl"
        path.write_text(k.source)
        kernels.append({
            "name": name, "file": f"kernels/{name}.cl", "kind": k.kind,
            "args": [[a, t] for a, t in k.args], "global": k.glob, "local": k.local,
            "schedule": k.schedule, "signature": k.signature,
            "hash": hashlib.sha1(k.source.encode()).hexdigest()[:16],
        })
    manifest = {
        "version": 1,
        "model": prog.cfg.to_dict(),
        "fused": prog.fused,
        "half": prog.half,
        "device": prog.device,
        "layouts": prog.layouts,
        "kernels": kernels,
        "programs": prog.programs,
        "launches_per_token": {m: prog.launches(m) for m in MODES},  # prefill: per chunk
        "fusion_log": prog.log,
    }
    path = out / "manifest.json"
    path.write_text(json.dumps(manifest, indent=1))
    return path


def buffer_sizes(cfg: ModelConfig, tmax: int, max_ctx: int) -> dict:
    """Activation, cache and table buffers the host allocates: name -> (dtype, count).
    Weight buffers come from the weights file."""
    H, I = cfg.hidden, cfg.inter
    return {
        "tokens": ("int32", tmax),
        "x": ("float32", tmax * H), "xb": ("float32", tmax * H), "tmp": ("float32", tmax * H),
        "qkv": ("float32", tmax * cfg.qkvdim), "q": ("float32", tmax * cfg.qdim),
        "att": ("float32", tmax * cfg.qdim), "gu": ("float32", tmax * 2 * I),
        "h": ("float32", tmax * I), "logits": ("float32", cfg.vocab),
        "rope_cos": ("float32", max_ctx * cfg.head_dim // 2),
        "rope_sin": ("float32", max_ctx * cfg.head_dim // 2),
        "L.kcache": ("float32", cfg.n_kv_heads * max_ctx * cfg.head_dim),
        "L.vcache": ("float32", cfg.n_kv_heads * max_ctx * cfg.head_dim),
    }
