"""Run-to-run comparison of detections for notebook checks.

Detections on a restored image can differ slightly between two runs on the same GPU type (cuDNN picks
convolution algorithms at run time; the restored pixels, and so the boxes, move by fractions of a pixel).
`similar` therefore matches confident boxes by IoU and score instead of demanding equal numbers."""

from __future__ import annotations

import numpy as np

from .boxes import iou_matrix


def similar(a, b, floor: float = 0.3, iou_min: float = 0.9, dscore: float = 0.02) -> tuple[bool, dict]:
    """True if every box with score >= floor in one list has a partner in the other with
    IoU >= iou_min and |score difference| <= dscore (partners may score down to floor - dscore)."""
    a = np.asarray(a, float).reshape(-1, 5)
    b = np.asarray(b, float).reshape(-1, 5)
    info = {"n_a": int((a[:, 4] >= floor).sum()), "n_b": int((b[:, 4] >= floor).sum()),
            "unmatched": 0, "min_iou": 1.0, "max_dscore": 0.0}
    for x, y in ((a, b), (b, a)):
        xs = x[x[:, 4] >= floor]
        ys = y[y[:, 4] >= floor - dscore]
        if not len(xs):
            continue
        if not len(ys):
            info["unmatched"] += len(xs)
            continue
        iou = iou_matrix(xs[:, :4], ys[:, :4])
        j = iou.argmax(1)
        best = iou[np.arange(len(xs)), j]
        ds = np.abs(xs[:, 4] - ys[j, 4])
        bad = (best < iou_min) | (ds > dscore)
        info["unmatched"] += int(bad.sum())
        info["min_iou"] = round(min(info["min_iou"], float(best.min())), 4)
        info["max_dscore"] = round(max(info["max_dscore"], float(ds.max())), 4)
    return info["unmatched"] == 0, info
