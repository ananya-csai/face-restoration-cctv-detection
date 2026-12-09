"""Sanity gate before the main runs (DECISIONS 10.2).

`p3_split` runs the face restoration arm three ways on one image: restoring all
candidates, only candidates that match a ground-truth face, and only background
candidates. Comparing their AP with P1 tells whether a drop comes from damaged real
faces or from invented faces. With `restore.IdentityRestorer` it measures what the
align-and-paste step alone costs.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import boxes as B
from .degrade import degrade, parse_condition
from .pipeline import _to_orig, merge_candidates
from .restore import restore_candidates


def candidate_kinds(cand_orig: np.ndarray, gt_boxes: np.ndarray, gt_ignore: np.ndarray,
                    face_iou: float = 0.5, bg_iou: float = 0.3):
    """-> (is_face, is_background) masks. Face: IoU >= face_iou with a scored face.
    Background: IoU < bg_iou with every annotated face, ignored ones included."""
    n = len(cand_orig)
    if n == 0:
        return np.zeros(0, bool), np.zeros(0, bool)
    gt_boxes = np.asarray(gt_boxes, float).reshape(-1, 4)
    gt_ignore = np.asarray(gt_ignore, bool).reshape(-1)
    if len(gt_boxes) == 0:
        return np.zeros(n, bool), np.ones(n, bool)
    m = B.iou_matrix(cand_orig[:, :4], gt_boxes)
    scored = m[:, ~gt_ignore] if (~gt_ignore).any() else np.zeros((n, 1))
    return scored.max(1) >= face_iou, m.max(1) < bg_iou


def p3_split(img: np.ndarray, cond: str, image_id: str, det, restorer, gt_boxes, gt_ignore,
             w: float = 0.5, cand_thr: float = 0.05, max_cands: int = 100, score_thr: float = 0.02) -> dict:
    """-> {"P1", "P3_all", "P3_face_only", "P3_bg_only": dets (N,5) in original pixels,
           "n": {"all", "face", "bg"}}"""
    H, W = img.shape[:2]
    if cond.startswith("real"):
        s, lr = int(cond.rsplit("_s", 1)[1]), img
    else:
        s, _ = parse_condition(cond)
        lr, _ = degrade(img, cond, image_id)
    h, w_ = lr.shape[:2]
    p1 = cv2.resize(lr, (w_ * s, h * s), interpolation=cv2.INTER_CUBIC)
    fx, fy = W / p1.shape[1], H / p1.shape[0]
    d, k = det.detect(p1, score_thr)
    out = {"P1": _to_orig(d, None, fx, fy)[0]}
    cd, ck = merge_candidates([(d, k)], cand_thr, max_cands)
    is_face, is_bg = candidate_kinds(_to_orig(cd, None, fx, fy)[0], gt_boxes, gt_ignore)
    out["n"] = {"all": int(len(cd)), "face": int(is_face.sum()), "bg": int(is_bg.sum())}
    for name, mask in (("P3_all", np.ones(len(cd), bool)), ("P3_face_only", is_face), ("P3_bg_only", is_bg)):
        p3 = restore_candidates(p1, ck[mask], restorer, w=w) if mask.any() else p1
        dd, _ = det.detect(p3, score_thr)
        out[name] = _to_orig(dd, None, fx, fy)[0]
    return out
