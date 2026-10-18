"""INT8 weight layouts (numpy). The C++ host repacks the same way at load."""
import numpy as np

from .model import GROUP


def to_tiled16(q: np.ndarray, s: np.ndarray):
    """Row-major q [rows, cols] int8 and s [rows, cols/64] float32 ->
    q8_tiled16. Rows are grouped in tiles of 16; inside a tile the 16-byte
    chunk k of each of the 16 rows is stored together (256 bytes), so 16
    work-items that each own one row read one contiguous 256-byte block per
    step. The 16 scales of a group are stored together too."""
    rows, cols = q.shape
    assert rows % 16 == 0 and cols % 16 == 0
    qt = q.reshape(rows // 16, 16, cols // 16, 16).transpose(0, 2, 1, 3)
    st = s.reshape(rows // 16, 16, cols // GROUP).transpose(0, 2, 1)
    return np.ascontiguousarray(qt).reshape(-1), np.ascontiguousarray(st).reshape(-1)


def from_tiled16(qt: np.ndarray, st: np.ndarray, rows: int, cols: int):
    q = qt.reshape(rows // 16, cols // 16, 16, 16).transpose(0, 2, 1, 3).reshape(rows, cols)
    s = st.reshape(rows // 16, cols // GROUP, 16).transpose(0, 2, 1).reshape(rows, cols // GROUP)
    return np.ascontiguousarray(q), np.ascontiguousarray(s)


def pack(q: np.ndarray, s: np.ndarray, layout: str):
    if layout == "q8_rowmajor":
        return np.ascontiguousarray(q).reshape(-1), np.ascontiguousarray(s).reshape(-1)
    if layout == "q8_tiled16":
        return to_tiled16(q, s)
    raise ValueError(layout)


def quantize_q8(w: np.ndarray):
    """Same symmetric per-group quantization as scripts/export_weights.py."""
    rows, cols = w.shape
    g = w.reshape(rows, cols // GROUP, GROUP).astype(np.float32)
    scale = np.abs(g).max(axis=2) / 127.0
    safe = np.where(scale == 0, 1.0, scale)
    q = np.clip(np.rint(g / safe[..., None]), -127, 127).astype(np.int8)
    return q.reshape(rows, cols), scale.astype(np.float32)
