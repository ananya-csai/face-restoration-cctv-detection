"""The fast matcher must give exactly the result of the original greedy loop."""
import numpy as np

from frcd import evaluate as E
from frcd.boxes import as_boxes, heights, iou_matrix


def _reference_match(dets, gt_boxes, gt_ignore, iou_thr: float = 0.5,
                size_range=None, size_scale: float = 1.0) -> "E.ImageRecord":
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
    matched = np.zeros(len(gt), dtype=bool)
    scores, tps = [], []
    for k in range(len(dets)):
        if len(gt):
            cand = np.where(~ign & ~matched, ious[k], -1.0)
            j = int(np.argmax(cand))
            if cand[j] >= iou_thr:
                matched[j] = True
                scores.append(dets[k, 4]); tps.append(True)
                continue
            # overlaps an ignored face -> neither TP nor FP
            if np.any(ign) and np.max(np.where(ign, ious[k], -1.0)) >= iou_thr:
                continue
        if size_range is not None:
            dh = (dets[k, 3] - dets[k, 1]) / size_scale
            if dh < size_range[0] or dh >= size_range[1]:
                continue
        scores.append(dets[k, 4]); tps.append(False)
    return E.ImageRecord(np.array(scores, dtype=np.float64), np.array(tps, dtype=bool),
                       int((~ign).sum()))




def test_fast_matcher_equals_reference():
    rng = np.random.default_rng(1)
    for t in range(800):
        ng, nd = rng.integers(0, 8), rng.integers(0, 40)
        g = rng.uniform(0, 100, (ng, 2)); gb = np.c_[g, g + rng.uniform(2, 40, (ng, 2))]
        ig = rng.random(ng) < .25
        d = []
        for _ in range(nd):
            if ng and rng.random() < .5:
                b = gb[rng.integers(ng)] + rng.normal(0, 3, 4)
            else:
                x = rng.uniform(0, 100, 2); b = np.r_[x, x + rng.uniform(2, 40, 2)]
            d.append(np.r_[b, np.round(rng.random(), 2)])
        d = np.array(d).reshape(-1, 5)
        for thr in (0.5, 0.75):
            for rb in (None, (8, 16), (32, np.inf)):
                a, b = _reference_match(d, gb, ig, thr, rb, 2.0), E.match_image(d, gb, ig, thr, rb, 2.0)
                assert a.n_pos == b.n_pos and np.array_equal(a.scores, b.scores) and np.array_equal(a.tp, b.tp)
