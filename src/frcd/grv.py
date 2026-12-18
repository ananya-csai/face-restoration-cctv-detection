"""GRV verify step (DECISIONS 10.10 A-B): logistic re-scoring of final detections.

Inputs of each final detection d of an arm (original-image pixels):
  f1 logit of its score (clipped to [0.02, 0.999])
  f2 logit of the matched bicubic score: highest P1 detection score with IoU >= 0.5 to d (0.02 if none)
  f3 p_gate of the P3 candidate with the highest IoU to d, if that IoU >= 0.5, else 0
  f4 log of its height in P1-image pixels
V-P1 ("gate-only") uses f1, f3, f4 (its bicubic score is its own score).
Label for fitting: 1 = IoU >= 0.5 with a scored face; excluded = overlaps only an ignored face by >= 0.5;
0 otherwise. LogisticRegression(lbfgs, C=1, max_iter=1000), no class weights, standardised inputs.
Only scores change; boxes stay.
"""

from __future__ import annotations

import numpy as np

from .analysis import LOG_FLOOR, arr, best_score, p1_to_orig
from .boxes import iou_matrix

ALL = ("f_score", "f_bicubic", "f_gate", "f_logh")
NO_BIC = ("f_score", "f_gate", "f_logh")


def logit(p):
    p = np.clip(np.asarray(p, float), LOG_FLOOR, 0.999)
    return np.log(p / (1 - p))


def det_features(dets: np.ndarray, p1_dets: np.ndarray, cands_orig: np.ndarray, gate_p, fy: float) -> np.ndarray:
    """(N, 4) inputs for the detections `dets` (orig pixels). fy maps P1 pixels to orig pixels (y)."""
    d = arr(dets)
    if not len(d):
        return np.zeros((0, 4))
    f1 = logit(d[:, 4])
    f2 = logit(best_score(d, arr(p1_dets)))
    c = arr(cands_orig)
    gp = np.asarray(gate_p if gate_p is not None else [], float).reshape(-1)
    f3 = np.zeros(len(d))
    if len(c) and len(gp) == len(c):
        iou = iou_matrix(d[:, :4], c[:, :4])
        j = iou.argmax(1)
        hit = iou[np.arange(len(d)), j] >= 0.5
        f3[hit] = gp[j[hit]]
    elif len(c) and len(gp) != len(c):
        raise ValueError(f"{len(gp)} gate probabilities for {len(c)} candidates")
    f4 = np.log(np.maximum((d[:, 3] - d[:, 1]) / fy, 1e-3))
    return np.stack([f1, f2, f3, f4], 1)


def det_labels(dets: np.ndarray, gt_boxes, gt_ignore) -> np.ndarray:
    """1 / 0 / -1 (excluded) per detection, as in the 10.10 label rule."""
    d = arr(dets)
    g = np.asarray(gt_boxes, float).reshape(-1, 4)
    ig = np.asarray(gt_ignore, bool).reshape(-1)
    y = np.zeros(len(d), np.int8)
    if not len(d) or not len(g):
        return y
    iou = iou_matrix(d[:, :4], g)
    face = np.where(~ig[None, :], iou, -1).max(1) >= 0.5
    ign = np.where(ig[None, :], iou, -1).max(1) >= 0.5
    y[face] = 1
    y[~face & ign] = -1
    return y


def record_features(rec: dict, cond: str, arm_key: str, det: str, gate_p, cands_p1=None):
    """Inputs for one logged record: (features (N,4), dets (N,5)). The candidates and P1 detections come
    from `rec` unless given; gate_p from the GRV log of the same image-condition."""
    pre = "LL_" if arm_key.startswith("LL_") else ""
    fx, fy = p1_to_orig(rec, cond)
    c = arr(cands_p1 if cands_p1 is not None else rec["cands"].get(pre + det))
    co = c.copy()
    co[:, [0, 2]] *= fx
    co[:, [1, 3]] *= fy
    d = arr(rec["dets"].get(f"{arm_key}|{det}"))
    p1 = arr(rec["dets"].get(f"{pre}P1|{det}"))
    return det_features(d, p1, co, gate_p, fy), d


def fit(X: np.ndarray, y: np.ndarray, cols=ALL) -> dict:
    from sklearn.linear_model import LogisticRegression
    idx = [ALL.index(c) for c in cols]
    X = np.asarray(X, float)[:, idx]
    y = np.asarray(y)
    keep = y >= 0
    X, y = X[keep], y[keep].astype(int)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    m = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000).fit((X - mu) / sd, y)
    return {"cols": list(cols), "mean": mu.tolist(), "std": sd.tolist(), "coef": m.coef_[0].tolist(),
            "intercept": float(m.intercept_[0]), "n": int(len(y)), "n_pos": int(y.sum())}


def apply(model: dict, X: np.ndarray) -> np.ndarray:
    """New scores (probabilities) for inputs X (N,4)."""
    X = np.asarray(X, float).reshape(-1, 4)
    if not len(X):
        return np.zeros(0)
    idx = [ALL.index(c) for c in model["cols"]]
    z = ((X[:, idx] - np.asarray(model["mean"])) / np.asarray(model["std"])) @ np.asarray(model["coef"]) + model["intercept"]
    return 1.0 / (1.0 + np.exp(-z))


def rescore(model: dict, dets: np.ndarray, X: np.ndarray) -> np.ndarray:
    d = arr(dets).copy()
    if len(d):
        d[:, 4] = apply(model, X)
    return d
