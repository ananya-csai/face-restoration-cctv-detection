"""Detection evaluation used by every experiment.

Protocol (fixed in DECISIONS.md):
- A detection is a true positive if its IoU with an unmatched, non-ignored
  ground-truth face is >= iou_thr (greedy, highest score first, each face once).
- A detection that instead overlaps an ignored face (WIDER 'invalid', or a face
  outside the size bin being scored) by >= iou_thr is ignored, not counted.
- For a size bin, unmatched detections whose own height is outside the bin are
  also ignored (COCO-style area-range rule), so small-bin AP is not punished by
  detections of large faces.
- AP = area under the all-point interpolated precision envelope (VOC 2010+).

Per-image records are kept so that paired bootstrap confidence intervals can be
computed by resampling images.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .boxes import as_boxes, heights, iou_matrix

SIZE_BINS = {"<8": (0, 8), "8-16": (8, 16), "16-32": (16, 32), ">=32": (32, np.inf)}


@dataclass
class ImageRecord:
    scores: np.ndarray   # scores of non-ignored detections
    tp: np.ndarray       # bool, same length as scores
    n_pos: int           # number of non-ignored ground-truth faces


def match_image(dets, gt_boxes, gt_ignore, iou_thr: float = 0.5,
                size_range=None, size_scale: float = 1.0) -> ImageRecord:
    """Match one image's detections (M,5: x1,y1,x2,y2,score) to its ground truth.

    size_range: (lo, hi) on *effective* face height = box height / size_scale.
    """
    dets = np.asarray(dets, dtype=np.float64).reshape(-1, 5)
    gt = as_boxes(gt_boxes)
    ign = np.asarray(gt_ignore, dtype=bool).reshape(-1).copy()
    if len(ign) != len(gt):
        raise ValueError("gt_ignore length does not match gt_boxes")

    if size_range is not None:
        lo, hi = size_range
        gh = heights(gt) / size_scale
        ign |= (gh < lo) | (gh >= hi)

    order = np.argsort(-dets[:, 4], kind="stable")
    dets = dets[order]
    ious = iou_matrix(dets[:, :4], gt)
    # Fast path (same result): a detection with IoU < iou_thr to every face can neither match
    # nor be ignored, so it is a false positive (or dropped by the size rule) and changes no
    # state. Only detections near some face go through the greedy loop, in score order.
    near = (ious >= iou_thr).any(1) if len(gt) else np.zeros(len(dets), bool)
    status = np.full(len(dets), 2, dtype=np.int8)        # 0 TP, 1 skip, 2 FP
    matched = np.zeros(len(gt), dtype=bool)
    for k in np.flatnonzero(near):
        cand = np.where(~ign & ~matched, ious[k], -1.0)
        j = int(np.argmax(cand))
        if cand[j] >= iou_thr:
            matched[j] = True
            status[k] = 0
        elif np.any(ign) and np.max(np.where(ign, ious[k], -1.0)) >= iou_thr:
            status[k] = 1
    if size_range is not None:
        dh = (dets[:, 3] - dets[:, 1]) / size_scale
        out_of_bin = (dh < size_range[0]) | (dh >= size_range[1])
        status[(status == 2) & out_of_bin] = 1
    keep = status != 1
    return ImageRecord(dets[keep, 4].astype(np.float64), status[keep] == 0, int((~ign).sum()))


def _pr_from_records(records: list[ImageRecord], idx=None):
    if idx is None:
        idx = range(len(records))
    recs = [records[i] for i in idx]
    n_pos = sum(r.n_pos for r in recs)
    if not recs:
        return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), 0
    scores = np.concatenate([r.scores for r in recs]) if recs else np.zeros(0)
    tp = np.concatenate([r.tp for r in recs]) if recs else np.zeros(0, bool)
    order = np.argsort(-scores, kind="stable")
    scores, tp = scores[order], tp[order]
    ctp = np.cumsum(tp)
    cfp = np.cumsum(~tp)
    recall = ctp / max(n_pos, 1)
    precision = ctp / np.maximum(ctp + cfp, 1)
    return scores, recall, precision, cfp, n_pos


def average_precision(records: list[ImageRecord], idx=None) -> float:
    _, recall, precision, _, n_pos = _pr_from_records(records, idx)
    if n_pos == 0 or len(recall) == 0:
        return float("nan")
    mrec = np.concatenate([[0.0], recall, [recall[-1]]])
    mpre = np.concatenate([[1.0], precision, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    steps = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[steps + 1] - mrec[steps]) * mpre[steps + 1]))


def threshold_at_fppi(records: list[ImageRecord], fppi: float) -> float:
    """Lowest score threshold whose false positives per image stay <= fppi."""
    scores, _, _, cfp, _ = _pr_from_records(records)
    n_img = len(records)
    ok = np.where(cfp / max(n_img, 1) <= fppi)[0]
    if len(ok) == 0:
        return float("inf")
    return float(scores[ok[-1]])


def operating_point(records: list[ImageRecord], thr: float) -> dict:
    """Recall, precision and FP per image at a fixed score threshold."""
    tp = sum(int(r.tp[r.scores >= thr].sum()) for r in records)
    fp = sum(int((~r.tp[r.scores >= thr]).sum()) for r in records)
    n_pos = sum(r.n_pos for r in records)
    return {
        "threshold": thr,
        "recall": tp / max(n_pos, 1),
        "precision": tp / max(tp + fp, 1),
        "fp_per_image": fp / max(len(records), 1),
        "tp": tp, "fp": fp, "n_pos": n_pos, "n_images": len(records),
    }


def evaluate(dets_by_id: dict, gts: list[dict], iou_thr: float = 0.5,
             size_scale: float = 1.0, bins=SIZE_BINS) -> dict:
    """AP overall and per effective-size bin. Images with no detections count as misses."""
    out = {}
    recs = [match_image(dets_by_id.get(g["image_id"], np.zeros((0, 5))), g["boxes"],
                        g["ignore"], iou_thr) for g in gts]
    out["all"] = {"ap": average_precision(recs), "n_pos": sum(r.n_pos for r in recs)}
    for name, rng in (bins or {}).items():
        r = [match_image(dets_by_id.get(g["image_id"], np.zeros((0, 5))), g["boxes"],
                         g["ignore"], iou_thr, rng, size_scale) for g in gts]
        out[name] = {"ap": average_precision(r), "n_pos": sum(x.n_pos for x in r)}
    out["_records"] = recs
    return out


def paired_bootstrap_ap(rec_a: list[ImageRecord], rec_b: list[ImageRecord],
                        n_boot: int = 1000, seed: int = 0) -> dict:
    """Bootstrap CI for AP(b) - AP(a), resampling the same images for both arms."""
    if len(rec_a) != len(rec_b):
        raise ValueError("records must cover the same images in the same order")
    rng = np.random.default_rng(seed)
    n = len(rec_a)
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[k] = average_precision(rec_b, idx) - average_precision(rec_a, idx)
    point = average_precision(rec_b) - average_precision(rec_a)
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return {"diff": point, "ci_low": float(lo), "ci_high": float(hi)}
