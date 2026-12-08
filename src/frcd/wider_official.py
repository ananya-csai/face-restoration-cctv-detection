"""Port of the standard WIDER FACE validation evaluation (Easy / Medium / Hard).

Why this file exists
--------------------
Our own evaluator (`evaluate.py`) is the one used for every experiment in the
study. It differs from the official WIDER FACE protocol on purpose (continuous
IoU, size bins, all non-invalid faces scored). This file is only used to check
that the detector wrappers are correct: run a detector on the full WIDER FACE
validation set, score it here, and compare with the numbers its authors
published. If the numbers do not match, the wrapper has a bug.

Source and licence
------------------
Faithful re-implementation of `widerface_evaluate/evaluation.py` and
`box_overlaps.pyx` from https://github.com/biubug6/Pytorch_Retinaface
(MIT licence; the evaluation code there is by wondervictor, and
`bbox_overlaps` is from Fast R-CNN, MIT licence, Copyright (c) 2015 Microsoft).
The logic is unchanged; the loops are vectorised with NumPy and the Cython
dependency is removed.

Conventions kept from the original (do not "fix" them here)
-----------------------------------------------------------
- Boxes are [x, y, w, h]; x2 = x + w; areas and overlaps use the +1 pixel rule.
- Each prediction is matched to the single ground-truth face with the highest
  IoU (argmax over all faces, no fall-back to the next face).
- If that face is not in the setting's keep list, the prediction is dropped
  (neither true nor false positive).
- A second prediction on an already-found face counts as a false positive.
- Scores are min-max normalised over the whole prediction set, and the
  precision-recall curve is sampled at 1,000 score thresholds.
- Images whose prediction list is empty, or which have no faces, add their
  kept faces to the face count but nothing else.
- Predictions must be sorted by score, highest first (enforced here).

Ground truth: `wider_face_val.mat`, `wider_easy_val.mat`,
`wider_medium_val.mat`, `wider_hard_val.mat` from the same repository
(`widerface_evaluate/ground_truth/`). They are derived from WIDER FACE
annotations (CC BY-NC-ND 4.0) and are downloaded at run time, not stored here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SETTINGS = ("easy", "medium", "hard")
THRESH_NUM = 1000

# Pinned source of the ground-truth .mat files (Pytorch_Retinaface, MIT).
GT_COMMIT = "b984b4b775b2c4dced95c1eadd195a5c7d32a60b"
GT_BASE = ("https://raw.githubusercontent.com/biubug6/Pytorch_Retinaface/"
           f"{GT_COMMIT}/widerface_evaluate/ground_truth/")
GT_SHA256 = {
    "wider_face_val.mat": "1dfe6a9853950f9dde256b5e8bb75d8f272e6bc02a15ae1968f5a9b883f458cb",
    "wider_easy_val.mat": "c2fb672d16f75653eb89fb8bc437a7d060896a71cd7a65c1a5a3e4479024099c",
    "wider_medium_val.mat": "4a031970bc132cef5cfacd05068aabcf4fe15d4a31a1e9f4f00eb134fdf449c1",
    "wider_hard_val.mat": "bb1af19dc5bc4dd9517dd8ae8096326c68175f2c3411763bdd4f23fa98638b78",
}
GT_FILES = tuple(GT_SHA256)

# Published single-scale, original-image-size results on WIDER FACE val
# (AP %, Easy / Medium / Hard).
PUBLISHED = {
    # Pytorch_Retinaface README, "Pytorch (original image scale)", ResNet-50.
    "retinaface_r50": (95.48, 94.04, 84.43),
}


def bbox_overlaps(boxes: np.ndarray, query: np.ndarray) -> np.ndarray:
    """IoU with the +1 pixel convention (x1, y1, x2, y2 inputs). Shape (N, K)."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    q = np.asarray(query, dtype=np.float64).reshape(-1, 4)
    q_area = (q[:, 2] - q[:, 0] + 1) * (q[:, 3] - q[:, 1] + 1)
    b_area = (b[:, 2] - b[:, 0] + 1) * (b[:, 3] - b[:, 1] + 1)
    iw = np.minimum(b[:, None, 2], q[None, :, 2]) - np.maximum(b[:, None, 0], q[None, :, 0]) + 1
    ih = np.minimum(b[:, None, 3], q[None, :, 3]) - np.maximum(b[:, None, 1], q[None, :, 1]) + 1
    inter = iw * ih
    ua = b_area[:, None] + q_area[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where((iw > 0) & (ih > 0), inter / ua, 0.0)
    return out


def image_eval(pred: np.ndarray, gt: np.ndarray, keep: np.ndarray, iou_thresh: float):
    """One image. pred (N,5) xywh+score sorted by score; gt (M,4) xywh; keep (M,) 0/1.

    Returns pred_recall (N,): faces found so far after each prediction, and
    proposal_list (N,): 1 = counted prediction, -1 = dropped (best face not kept).
    """
    p = np.asarray(pred, dtype=np.float64).copy()
    g = np.asarray(gt, dtype=np.float64).copy()
    p[:, 2] += p[:, 0]
    p[:, 3] += p[:, 1]
    g[:, 2] += g[:, 0]
    g[:, 3] += g[:, 1]
    overlaps = bbox_overlaps(p[:, :4], g)
    recall_list = np.zeros(len(g))
    proposal_list = np.ones(len(p))
    pred_recall = np.zeros(len(p))
    found = 0
    for h in range(len(p)):
        row = overlaps[h]
        j = int(row.argmax())
        if row[j] >= iou_thresh:
            if keep[j] == 0:
                recall_list[j] = -1
                proposal_list[h] = -1
            elif recall_list[j] == 0:
                recall_list[j] = 1
                found += 1
        pred_recall[h] = found
    return pred_recall, proposal_list


def img_pr_info(pred_scores: np.ndarray, proposal_list: np.ndarray,
                pred_recall: np.ndarray, thresh_num: int = THRESH_NUM) -> np.ndarray:
    """(thresh_num, 2): [number of counted proposals, faces found] at each threshold."""
    t = np.arange(thresh_num)
    thresh = 1 - (t + 1) / thresh_num
    s = np.asarray(pred_scores, dtype=np.float64)
    # scores are sorted descending -> last index with score >= thresh
    n_above = np.array([(s >= th).sum() for th in thresh])
    out = np.zeros((thresh_num, 2))
    has = n_above > 0
    r_index = n_above[has] - 1
    cum_prop = np.cumsum(proposal_list == 1)
    out[has, 0] = cum_prop[r_index]
    out[has, 1] = pred_recall[r_index]
    return out


def voc_ap(rec: np.ndarray, prec: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def norm_scores(preds: dict) -> dict:
    """Global min-max normalisation of scores (copy). preds: {key: (N,5)}."""
    lo, hi = 1.0, 0.0
    for v in preds.values():
        if len(v):
            lo = min(lo, float(np.min(v[:, 4])))
            hi = max(hi, float(np.max(v[:, 4])))
    diff = hi - lo
    out = {}
    for k, v in preds.items():
        v = np.asarray(v, dtype=np.float64).reshape(-1, 5).copy()
        if len(v) and diff > 0:
            v[:, 4] = (v[:, 4] - lo) / diff
        out[k] = v
    return out


def load_gt(gt_dir: str | Path) -> list[dict]:
    """Read the four .mat files. One dict per image, in the official order:
    {"event", "name", "boxes" (M,4 xywh), "keep": {"easy": idx, ...}} (0-based idx)."""
    from scipy.io import loadmat

    gt_dir = Path(gt_dir)
    face = loadmat(gt_dir / "wider_face_val.mat")
    sets = {s: loadmat(gt_dir / f"wider_{s}_val.mat")["gt_list"] for s in SETTINGS}
    images = []
    for i in range(len(face["event_list"])):
        event = str(face["event_list"][i][0][0])
        files = face["file_list"][i][0]
        boxes = face["face_bbx_list"][i][0]
        for j in range(len(files)):
            keep = {s: np.asarray(sets[s][i][0][j][0], dtype=np.int64).reshape(-1) - 1
                    for s in SETTINGS}
            images.append({"event": event, "name": str(files[j][0][0]),
                           "boxes": np.asarray(boxes[j][0], dtype=np.float64).reshape(-1, 4),
                           "keep": keep})
    return images


def to_official_format(dets: np.ndarray) -> np.ndarray:
    """(N,5) x1,y1,x2,y2,score -> (N,5) x,y,w,h,score as Pytorch_Retinaface's
    test script writes them (integer-truncated corners), sorted by score."""
    d = np.asarray(dets, dtype=np.float64).reshape(-1, 5)
    d = d[np.argsort(-d[:, 4], kind="stable")]
    x1, y1 = np.trunc(d[:, 0]), np.trunc(d[:, 1])
    return np.stack([x1, y1, np.trunc(d[:, 2]) - x1, np.trunc(d[:, 3]) - y1, d[:, 4]], 1)


def evaluate_official(preds: dict, gt: list[dict], iou_thresh: float = 0.5,
                      thresh_num: int = THRESH_NUM, normalise: bool = True) -> dict:
    """preds: {image name (no .jpg): (N,5) x,y,w,h,score}. Missing images = no predictions.

    Returns {"easy": AP, "medium": AP, "hard": AP} (fractions, not %).
    """
    preds = {k: np.asarray(v, dtype=np.float64).reshape(-1, 5) for k, v in preds.items()}
    for k, v in preds.items():
        if len(v) > 1 and np.any(np.diff(v[:, 4]) > 0):
            raise ValueError(f"predictions for {k} are not sorted by score (highest first)")
    if normalise:
        preds = norm_scores(preds)
    out = {}
    for s in SETTINGS:
        count_face = 0
        pr_curve = np.zeros((thresh_num, 2))
        for im in gt:
            keep_idx = im["keep"][s]
            count_face += len(keep_idx)
            p = preds.get(im["name"], np.zeros((0, 5)))
            if len(im["boxes"]) == 0 or len(p) == 0:
                continue
            keep = np.zeros(len(im["boxes"]))
            if len(keep_idx):
                keep[keep_idx] = 1
            pred_recall, proposal_list = image_eval(p, im["boxes"], keep, iou_thresh)
            pr_curve += img_pr_info(p[:, 4], proposal_list, pred_recall, thresh_num)
        with np.errstate(divide="ignore", invalid="ignore"):
            precision = pr_curve[:, 1] / pr_curve[:, 0]
        recall = pr_curve[:, 1] / max(count_face, 1)
        out[s] = voc_ap(recall, precision)
    return out


def download_gt(dest: str | Path) -> Path:
    """Fetch the four ground-truth .mat files (pinned commit) into dest and
    check their SHA-256 against the values recorded here."""
    import hashlib
    import urllib.request

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for f, want in GT_SHA256.items():
        if not (dest / f).exists():
            urllib.request.urlretrieve(GT_BASE + f, dest / f)
        got = hashlib.sha256((dest / f).read_bytes()).hexdigest()
        if got != want:
            raise RuntimeError(f"{f}: SHA-256 {got} does not match the pinned file")
    return dest
