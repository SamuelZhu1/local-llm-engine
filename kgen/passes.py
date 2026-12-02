"""Graph passes: operator fusion and weight layout assignment.

Fusion folds the ops around each matmul into the matmul kernel itself, so
their intermediates never go through global memory and each fused op costs
no extra launch. Every decision (and every refusal) is logged with its reason
so `kgen build --explain` can print it.
"""
import copy

from .ir import PAIRWISE, POINTWISE, Graph, Node


def _readers(nodes, name, start):
    """Nodes from `start` on that read `name` before something overwrites it."""
    out = []
    for n in nodes[start:]:
        if name in n.inputs:
            out.append(n)
        if name in n.outputs:      # overwritten (in-place ops make a new value)
            break
    return out


def fuse(graph: Graph, log=None) -> Graph:
    """Returns a fused copy of `graph`.

    Legality rules:
      * Prologue: an RMSNorm without gamma whose output only feeds one matmul
        becomes a per-token scale on the matmul's result, because
        W @ (x * r) == (W @ x) * r for a scalar r. (The exporter folds the
        gammas into W, which is what makes the in-layer norms gamma-free.)
        A norm with a gamma vector (the final norm) does not qualify.
      * Pointwise epilogue (bias add, residual add): the consumer reads each
        matmul output element exactly once, at the same index, so the work-item
        that produced the element can apply it before the store.
      * Pair epilogue (RoPE + KV-cache write, SwiGLU): the consumer reads two
        output rows together (r and r + head_dim/2 for RoPE, 2i and 2i+1 for
        SwiGLU). Legal only for the matrix-vector kernel, where one work-item
        owns both rows of a pair. In the GEMM tile the two rows of a pair land
        on different work-items, so prefill keeps these as separate kernels.
      * Never fused: attention. It reduces over the whole KV cache, including
        the K/V row written for this position by another work-group.
    """
    log = log if log is not None else []
    g = copy.deepcopy(graph)
    nodes = g.layer
    out = []
    i = 0
    while i < len(nodes):
        n = nodes[i]
        if n.op != "matmul":
            out.append(n)
            i += 1
            continue
        # prologue
        prev = out[-1] if out else None
        if prev is not None and prev.op == "rmsnorm" and prev.outputs[0] == n.inputs[2]:
            readers = _readers(nodes, prev.outputs[0], i)
            if prev.attrs.get("gamma") is not None:
                log.append(f"{n.attrs['weight']}: keep rmsnorm (has a gamma vector)")
            elif readers != [n]:
                log.append(f"{n.attrs['weight']}: keep rmsnorm (output has {len(readers)} readers)")
            else:
                out.pop()
                n.inputs[2] = prev.inputs[0]
                n.prologue.append("inv_rms")
                log.append(f"{n.attrs['weight']}: rmsnorm -> per-token scale in the {g.mode} kernel")
        # epilogues
        j = i + 1
        while j < len(nodes):
            c = nodes[j]
            val = n.outputs[0]
            if val not in c.inputs:
                break
            if c.op not in POINTWISE and c.op not in PAIRWISE:
                log.append(f"{n.attrs['weight']}: stop at {c.op} (not an epilogue op)")
                break
            readers = _readers(nodes, val, j)
            if readers != [c]:
                log.append(f"{n.attrs['weight']}: stop at {c.op} ({val} has other readers)")
                break
            if c.op in POINTWISE:
                n.epilogue.append({"op": c.op, "inputs": [x for x in c.inputs if x != val]})
                n.outputs = list(c.outputs)
                log.append(f"{n.attrs['weight']}: fused {c.op}")
                j += 1
                continue
            if c.op in PAIRWISE:
                if g.mode == "decode":
                    n.epilogue.append({"op": c.op, "inputs": [x for x in c.inputs if x != val]})
                    n.outputs = list(c.outputs)
                    log.append(f"{n.attrs['weight']}: fused {c.op} (pair epilogue)")
                    j += 1
                else:
                    log.append(f"{n.attrs['weight']}: not fusing {c.op} into GEMM "
                               "(pair rows split across work-items)")
                break
        out.append(n)
        i = j
    g.layer = out
    return g


def pair_kind(node: Node):
    for e in node.epilogue:
        if e["op"] in PAIRWISE:
            return e["op"]
    return None


def assign_layouts(decode_schedules: dict) -> dict:
    """Weight layout follows the decode matvec schedule chosen for it: the
    one-row-per-work-item kernel needs `q8_tiled16` to coalesce, the
    cooperative kernel reads plain row-major rows. Prefill GEMMs then read
    whichever layout the weight ended up in."""
    layouts = {}
    for weight, sched in decode_schedules.items():
        layouts[weight] = "q8_tiled16" if sched["variant"] == "rowthread" else "q8_rowmajor"
    return layouts
