"""Box utilities. All boxes are float arrays in (x1, y1, x2, y2) pixel coordinates."""

from __future__ import annotations

import numpy as np


def as_boxes(a) -> np.ndarray:
    """Return an (N, 4) float64 array (empty arrays get shape (0, 4))."""
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return np.zeros((0, 4), dtype=np.float64)
    return a.reshape(-1, a.shape[-1])[:, :4]


def xywh_to_xyxy(b) -> np.ndarray:
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    out = b.copy()
    out[:, 2] = b[:, 0] + b[:, 2]
    out[:, 3] = b[:, 1] + b[:, 3]
    return out


def heights(b) -> np.ndarray:
    b = as_boxes(b)
    return b[:, 3] - b[:, 1]


def iou_matrix(a, b) -> np.ndarray:
    """IoU between every box in a (N,4) and every box in b (M,4); returns (N, M).

    Continuous coordinates (no +1), so a box's area is (x2-x1)*(y2-y1).
    """
    a, b = as_boxes(a), as_boxes(b)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(union > 0, inter / union, 0.0)
    return out


def scale_boxes(b, sx: float, sy: float) -> np.ndarray:
    """Scale boxes (and score column if present is kept) by factors sx, sy."""
    b = np.asarray(b, dtype=np.float64).copy()
    if b.size == 0:
        return b.reshape(0, b.shape[-1] if b.ndim == 2 else 5)
    b[:, [0, 2]] *= sx
    b[:, [1, 3]] *= sy
    return b
