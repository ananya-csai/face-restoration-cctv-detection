"""Paired image bootstrap for AP, recall and rates (DECISIONS §6, §10.8).

A bootstrap resample is a vector of image multiplicities (how many times each image was
drawn). The same matrix of resamples is used for every comparison on one image set, so all
comparisons are paired and the Holm correction works on p-values from the same resamples.
AP is computed with weighted cumulative TP/FP; with all weights 1 it equals
`evaluate.average_precision` exactly.
"""

from __future__ import annotations

import numpy as np

from .evaluate import ImageRecord

N_BOOT, SEED, MARGIN = 1000, 0, 0.01


def resample_weights(n_images: int, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """(n_boot, n_images) multiplicities; row k = how often each image is in resample k."""
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, n_images), dtype=np.float64)
    for k in range(n_boot):
        W[k] = np.bincount(rng.integers(0, n_images, n_images), minlength=n_images)
    return W


def _flat(records: list[ImageRecord]):
    s = [r.scores for r in records]
    scores = np.concatenate(s) if s else np.zeros(0)
    tp = np.concatenate([r.tp for r in records]) if s else np.zeros(0, bool)
    img = np.concatenate([np.full(len(r.scores), i) for i, r in enumerate(records)]) if s else np.zeros(0, int)
    npos = np.array([r.n_pos for r in records], dtype=np.float64)
    order = np.argsort(-scores, kind="stable")
    return tp[order].astype(bool), img[order], npos


def _count_tables(records: list[ImageRecord]):
    """For every true positive (in score order): how many TPs and FPs of each image come
    at or before it. Precision only needs to be known at true positives: the precision
    envelope's maximum to the right of a TP is always reached at a TP."""
    tp, img, npos = _flat(records)
    pos = np.arange(len(tp))
    P = pos[tp]                       # sorted positions of true positives
    n_img = len(records)
    T = np.zeros((len(P), n_img), np.float32)
    C = np.zeros((len(P), n_img), np.float32)
    for i in range(n_img):
        mine = img == i
        T[:, i] = np.searchsorted(pos[mine & tp], P, side="right")
        C[:, i] = np.searchsorted(pos[mine & ~tp], P, side="left")
    return T, C, img[P], npos


def weighted_ap(records: list[ImageRecord], W: np.ndarray, batch: int = 250) -> np.ndarray:
    """AP for every row of W (all-point interpolated, as evaluate.average_precision)."""
    W = np.atleast_2d(np.asarray(W, np.float64))
    T, C, tp_img, npos = _count_tables(records)
    n = W @ npos
    out = np.full(len(W), np.nan)
    if not len(tp_img):
        return np.where(n > 0, 0.0, np.nan)
    Tt, Ct = T.T.astype(np.float64), C.T.astype(np.float64)
    for b0 in range(0, len(W), batch):
        Wb = W[b0:b0 + batch]
        ctp = Wb @ Tt
        cfp = Wb @ Ct
        w = Wb[:, tp_img]                                  # weight of each TP in this resample
        with np.errstate(invalid="ignore", divide="ignore"):
            prec = np.where(w > 0, ctp / np.maximum(ctp + cfp, 1e-12), 0.0)
            env = np.maximum.accumulate(prec[:, ::-1], axis=1)[:, ::-1]
            ap = (w * env).sum(1) / n[b0:b0 + batch]
        out[b0:b0 + batch] = np.where(n[b0:b0 + batch] > 0, ap, np.nan)
    return out


def weighted_ap_reference(records: list[ImageRecord], W: np.ndarray) -> np.ndarray:
    """Slow, direct version (cumulative sums over every detection); used in tests."""
    W = np.atleast_2d(W)
    tp, img, npos = _flat(records)
    tp = tp.astype(np.float64)
    out = np.full(len(W), np.nan)
    for k, Wb in enumerate(W):
        w = Wb[img]
        ctp, cfp, n = np.cumsum(w * tp), np.cumsum(w * (1 - tp)), Wb @ npos
        if n <= 0:
            continue
        rec = ctp / n
        prec = np.where(ctp + cfp > 0, ctp / np.maximum(ctp + cfp, 1e-12), 0.0)
        env = np.maximum.accumulate(prec[::-1])[::-1]
        out[k] = float((np.diff(np.r_[0.0, rec]) * env).sum()) if len(rec) else 0.0
    return out


def point_and_boot(records: list[ImageRecord], W: np.ndarray) -> tuple[float, np.ndarray]:
    return float(weighted_ap(records, np.ones((1, len(records))))[0]), weighted_ap(records, W)


def summarize(point: float, boot: np.ndarray, margin: float = MARGIN) -> dict:
    """Point estimate, 95% percentile CI, two-sided bootstrap p (H0: 0), verdict with margin."""
    b = boot[np.isfinite(boot)]
    if not len(b) or not np.isfinite(point):
        return {"diff": point, "lo": np.nan, "hi": np.nan, "p": np.nan, "verdict": "n/a"}
    lo, hi = np.percentile(b, [2.5, 97.5])
    p = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))
    verdict = "help" if lo > margin else "harm" if hi < -margin else "no practical difference"
    return {"diff": point, "lo": float(lo), "hi": float(hi), "p": float(p), "verdict": verdict}


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (NaNs stay NaN and are not counted)."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    m = len(ok)
    if not m:
        return out
    order = ok[np.argsort(p[ok], kind="stable")]
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    out[order] = adj
    return out


def per_image_counts(records: list[ImageRecord], thr: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """TP, FP and positives per image at a fixed score threshold."""
    tp = np.array([int(r.tp[r.scores >= thr].sum()) for r in records], float)
    fp = np.array([int((~r.tp[r.scores >= thr]).sum()) for r in records], float)
    npos = np.array([r.n_pos for r in records], float)
    return tp, fp, npos


def weighted_ratio(num: np.ndarray, den: np.ndarray, W: np.ndarray) -> np.ndarray:
    """sum(w * num) / sum(w * den) for every row of W (recall, FP per image, rates)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.atleast_2d(W) @ num) / (np.atleast_2d(W) @ den)
