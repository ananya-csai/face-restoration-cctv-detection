"""Analysis of the run logs (DECISIONS §6, §10.1, §10.5).

Everything here works on the JSONL records written by `study.run_shard`; no model is run.
Coordinates: detections are in original-image pixels; P3 candidates are logged in
bicubic (P1) image pixels and are mapped back with `p1_to_orig`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluate as E
from .boxes import iou_matrix

FPPI_BUDGET = 1.0          # §10.5: operating threshold = 1 FP per image for P1 on WIDER val
LOG_FLOOR = 0.02           # detections are logged from this score up
FACE_IOU, BG_IOU = 0.5, 0.3
FEATURES = ("log_h", "s_u", "blur")
RESTORERS = {"P3_gfpgan": "gfpgan", "P3_codeformer_0.5": "codeformer_0.5"}


# ------------------------------------------------------------------ basics
def arr(x) -> np.ndarray:
    return np.asarray(x if x is not None else [], dtype=np.float64).reshape(-1, 5)


def scale_of(cond: str) -> int:
    return int(cond.rsplit("_s", 1)[1]) if cond.startswith("real") else int(cond[1])


def down_of(cond: str) -> int:
    """'real_down4_s4' -> 4 (the real frame was shrunk 4 times first, §10.9 B); otherwise 1."""
    return int(cond.split("_down")[1].split("_")[0]) if "_down" in cond else 1


def size_scale(cond: str) -> float:
    """Effective face height = box height / size_scale (§10.5; real_down<k>: k)."""
    return float(down_of(cond)) if cond.startswith("real") else float(scale_of(cond))


def p1_to_orig(rec: dict, cond: str) -> tuple[float, float]:
    """Factors that map P1-image pixels to original pixels."""
    s = scale_of(cond)
    if cond.startswith("real"):
        k = down_of(cond)          # P1 = (frame / k) x s
        return k / s, k / s
    (lw, lh), (W, H) = rec["params"]["lr_size"], rec["params"]["hr_size"]
    return W / (lw * s), H / (lh * s)


def keys_of(recs: dict) -> list[str]:
    ks = set()
    for r in recs.values():
        ks |= set(r["dets"])
    return sorted(ks)


def split_key(key: str) -> tuple[str, str]:
    arm, det = key.split("|")
    return arm, det


# ------------------------------------------------------------------ AP tables
def image_records(recs: dict, gts: dict, ids: list[str], key: str, iou_thr: float = 0.5,
                  size_range=None, scale: float = 1.0, dets_override: dict | None = None):
    out = []
    for i in ids:
        d = dets_override[i] if dets_override is not None else arr(recs[i]["dets"].get(key))
        b, ig = gts[i]
        out.append(E.match_image(d, b, ig, iou_thr, size_range, scale))
    return out


def condition_table(recs: dict, gts: dict, cond: str, keys=None, bins=E.SIZE_BINS) -> tuple[pd.DataFrame, dict]:
    """AP50 (overall + size bins) and AP75 per arm|detector. Returns (table, records at IoU 0.5)."""
    ids = sorted(recs)
    sc = size_scale(cond)
    rows, keep = [], {}
    for key in keys or keys_of(recs):
        arm, det = split_key(key)
        r50 = image_records(recs, gts, ids, key)
        keep[key] = r50
        row = {"cond": cond, "arm": arm, "det": det, "n_images": len(ids),
               "ap50": E.average_precision(r50), "n_pos": sum(r.n_pos for r in r50),
               "ap75": E.average_precision(image_records(recs, gts, ids, key, 0.75))}
        for name, rng in (bins or {}).items():
            rb = image_records(recs, gts, ids, key, 0.5, rng, sc)
            row[f"ap50_{name}"] = E.average_precision(rb)
            row[f"npos_{name}"] = sum(r.n_pos for r in rb)
        rows.append(row)
    return pd.DataFrame(rows), keep


def operating_thresholds(p1_records: dict[str, list], budget: float = FPPI_BUDGET) -> dict:
    """tau_d per detector from pooled P1 image records (§10.5)."""
    return {d: E.threshold_at_fppi(r, budget) for d, r in p1_records.items()}


def operating_table(records: dict, cond: str, taus: dict) -> pd.DataFrame:
    rows = []
    for key, r in records.items():
        arm, det = split_key(key)
        op = E.operating_point(r, taus[det])
        rows.append({"cond": cond, "arm": arm, "det": det, "tau": taus[det], "recall": op["recall"],
                     "precision": op["precision"], "fp_per_image": op["fp_per_image"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ candidates (H7, H)
def best_score(cands: np.ndarray, dets: np.ndarray, thr: float = FACE_IOU) -> np.ndarray:
    """Highest detection score with IoU >= thr to each candidate; LOG_FLOOR if none."""
    if not len(cands):
        return np.zeros(0)
    if not len(dets):
        return np.full(len(cands), LOG_FLOOR)
    iou = iou_matrix(cands[:, :4], dets[:, :4])
    s = np.where(iou >= thr, dets[None, :, 4], -1.0).max(1)
    return np.where(s < 0, LOG_FLOOR, s)


def candidate_kind(cands: np.ndarray, gt_boxes, gt_ignore) -> np.ndarray:
    """'face' (IoU >= 0.5 to a scored face, not overlapping an ignored one by >= 0.5),
    'bg' (IoU < 0.3 to every face incl. ignored), else 'mid'."""
    g = np.asarray(gt_boxes, float).reshape(-1, 4)
    ig = np.asarray(gt_ignore, bool).reshape(-1)
    n = len(cands)
    if n == 0:
        return np.array([], dtype=object)
    if not len(g):
        return np.array(["bg"] * n, dtype=object)
    iou = iou_matrix(cands[:, :4], g)
    best_all = iou.max(1)
    best_face = np.where(~ig[None, :], iou, -1).max(1)
    best_ign = np.where(ig[None, :], iou, -1).max(1)
    kind = np.full(n, "mid", dtype=object)
    kind[(best_face >= FACE_IOU) & (best_ign < FACE_IOU)] = "face"
    kind[best_all < BG_IOU] = "bg"
    return kind


def candidate_table(recs: dict, gts: dict, cond: str, arms=None) -> pd.DataFrame:
    """One row per (image, prefix, detector, P3/P3o arm, candidate): H7 inputs, s_R, kind, label."""
    rows = []
    prefixes = ("", "LL_") if "lowlight" in cond else ("",)
    for iid in sorted(recs):
        rec = recs[iid]
        fx, fy = p1_to_orig(rec, cond)
        b, ig = gts[iid]
        for key in rec["dets"]:
            arm, det = split_key(key)
            pre = "LL_" if arm.startswith("LL_") else ""
            base = arm[len(pre):]
            if pre not in prefixes or not base.startswith("P3"):
                continue
            if arms is not None and base not in arms:
                continue
            c = arr(rec["cands"].get(pre + det))
            if not len(c):
                continue
            co = c.copy()
            co[:, [0, 2]] *= fx
            co[:, [1, 3]] *= fy
            s_r = best_score(co, arr(rec["dets"][key]))
            kind = candidate_kind(co, b, ig)
            h = np.maximum(c[:, 3] - c[:, 1], 1e-3)
            blur = np.asarray(rec["cand_blur"].get(pre + det, [np.nan] * len(c)), float)
            for k in range(len(c)):
                y = (s_r[k] > c[k, 4]) if kind[k] == "face" else (s_r[k] < c[k, 4]) if kind[k] == "bg" else np.nan
                rows.append({"cond": cond, "image_id": iid, "pre": pre, "arm": base, "det": det, "cand": k,
                             "log_h": float(np.log(h[k])), "s_u": float(c[k, 4]), "blur": float(blur[k]),
                             "s_r": float(s_r[k]), "kind": kind[k], "y": y})
    return pd.DataFrame(rows)


def hallucination_table(cand: pd.DataFrame, taus: dict) -> pd.DataFrame:
    """H per (cond, prefix+arm, detector), §10.5."""
    if cand.empty:
        return pd.DataFrame()
    c = cand[cand.kind == "bg"].copy()
    c["tau"] = c.det.map(taus)
    c = c[c.s_u < c.tau]
    c["hit"] = c.s_r >= c.tau
    g = c.groupby(["cond", "pre", "arm", "det"])
    return g.agg(n_bg=("hit", "size"), hallucinated=("hit", "sum"), H=("hit", "mean")).reset_index()


# ------------------------------------------------------------------ H7 rules
def fit_rules(cand: pd.DataFrame, seed: int = 0) -> dict:
    """§10.1: class-balanced logistic regression and depth-2 tree on standardised
    (log h, s_U, blur), per restorer x detector, non-LL P3 arms, labelled candidates."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier

    d = cand[(cand.pre == "") & cand.arm.isin(list(RESTORERS)) & cand.y.notna()]
    out = {"version": 1, "features": list(FEATURES), "fit_on": "WIDER val, 14 conditions, non-LL P3 arms",
           "rules": {}}
    for (arm, det), g in d.groupby(["arm", "det"]):
        X = g[list(FEATURES)].to_numpy(float)
        y = g.y.astype(bool).to_numpy()
        mu, sd = X.mean(0), X.std(0)
        sd[sd == 0] = 1.0
        Z = (X - mu) / sd
        entry = {"n": int(len(y)), "n_pos": int(y.sum()), "mean": mu.tolist(), "std": sd.tolist()}
        if y.all() or not y.any():
            entry["constant"] = bool(y[0])
        else:
            lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(Z, y)
            tr = DecisionTreeClassifier(max_depth=2, class_weight="balanced", random_state=seed).fit(Z, y)
            t = tr.tree_
            entry["logistic"] = {"coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}
            entry["tree"] = {"feature": t.feature.tolist(), "threshold": t.threshold.tolist(),
                             "left": t.children_left.tolist(), "right": t.children_right.tolist(),
                             "leaf_restore": (t.value[:, 0, 1] > t.value[:, 0, 0]).tolist()}
        out["rules"][f"{RESTORERS[arm]}|{det}"] = entry
    return out


def gate(rule_entry: dict, kind: str, log_h, s_u, blur) -> np.ndarray:
    """Restore (True) or not, for arrays of candidate inputs. kind: 'logistic' or 'tree'."""
    X = np.stack([np.asarray(log_h, float), np.asarray(s_u, float), np.asarray(blur, float)], 1)
    if not len(X):
        return np.zeros(0, bool)
    if "constant" in rule_entry:
        return np.full(len(X), rule_entry["constant"])
    Z = (X - np.asarray(rule_entry["mean"])) / np.asarray(rule_entry["std"])
    if kind == "logistic":
        m = rule_entry["logistic"]
        return Z @ np.asarray(m["coef"]) + m["intercept"] >= 0.0      # p >= 0.5
    t = rule_entry["tree"]
    out = np.zeros(len(Z), bool)
    for i, z in enumerate(Z):
        n = 0
        while t["left"][n] != -1:
            n = t["left"][n] if z[t["feature"][n]] <= t["threshold"][n] else t["right"][n]
        out[i] = t["leaf_restore"][n]
    return out


def fuse(p1: np.ndarray, p3: np.ndarray, cands_orig: np.ndarray, g: np.ndarray) -> np.ndarray:
    """§10.5 detection-level fusion: a detection goes to the candidate whose box holds its
    centre (highest IoU if several); taken from P3 if that candidate has g = 1, else from P1."""
    p1, p3 = arr(p1), arr(p3)
    c = arr(cands_orig)
    g = np.asarray(g, bool)

    def owner(d):
        if not len(d) or not len(c):
            return np.full(len(d), -1)
        cx, cy = (d[:, 0] + d[:, 2]) / 2, (d[:, 1] + d[:, 3]) / 2
        inside = (cx[:, None] >= c[None, :, 0]) & (cx[:, None] <= c[None, :, 2]) & \
                 (cy[:, None] >= c[None, :, 1]) & (cy[:, None] <= c[None, :, 3])
        iou = np.where(inside, iou_matrix(d[:, :4], c[:, :4]), -1.0)
        o = iou.argmax(1)
        return np.where(inside.any(1), o, -1)

    o1, o3 = owner(p1), owner(p3)
    keep1 = (o1 < 0) | ~g[np.maximum(o1, 0)] if len(c) else np.ones(len(p1), bool)
    keep3 = (o3 >= 0) & g[np.maximum(o3, 0)] if len(c) else np.zeros(len(p3), bool)
    return np.concatenate([p1[keep1], p3[keep3]])


def gated_dets(recs: dict, cond: str, rules: dict | None, restorer_arm: str, det: str, kind: str,
               pre: str = "", gts: dict | None = None) -> dict:
    """Fused detections per image. kind: 'logistic' / 'tree' (the H7 rules), or the checks
    'all' (g = 1 everywhere; should be close to P3), 'none' (g = 0; equals P1) and
    'oracle' (g = 1 on true faces; should be close to P3o; needs gts)."""
    entry = rules["rules"][f"{RESTORERS[restorer_arm]}|{det}"] if kind in ("logistic", "tree") else None
    out = {}
    for iid, rec in recs.items():
        c = arr(rec["cands"].get(pre + det))
        fx, fy = p1_to_orig(rec, cond)
        co = c.copy()
        co[:, [0, 2]] *= fx
        co[:, [1, 3]] *= fy
        h = np.log(np.maximum(c[:, 3] - c[:, 1], 1e-3))
        blur = np.asarray(rec["cand_blur"].get(pre + det, []), float)
        if not len(c):
            g = np.zeros(0, bool)
        elif kind == "all":
            g = np.ones(len(c), bool)
        elif kind == "none":
            g = np.zeros(len(c), bool)
        elif kind == "oracle":
            g = candidate_kind(co, *gts[iid]) == "face"
        else:
            g = gate(entry, kind, h, c[:, 4], blur)
        out[iid] = fuse(arr(rec["dets"].get(f"{pre}P1|{det}")),
                        arr(rec["dets"].get(f"{pre}{restorer_arm}|{det}")), co, g)
    return out


def save_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=float))
