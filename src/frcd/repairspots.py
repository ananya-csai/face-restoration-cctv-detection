"""Notebook 17c (DECISIONS 10.15): which spots does each rule repair, and how many of them are real faces?

Uses only the saved logs of the gated runs. For every image the candidates (P1 detections >= 0.05, at most 100), their
bicubic score and their gate probability are in the log, so each rule can be read off exactly:

  all       every candidate (the P3 pipeline)
  gate      gate probability >= frozen cut-off (GRV)
  score     bicubic score >= a cut-off that keeps 90% of the true faces on WIDER val (as the gate's own cut-off)
  reported  bicubic score >= the detector's operating threshold: only faces that the detector already reports
  gate_m    gate probability >= a second cut-off that keeps, on WIDER val, the same share of true faces as `reported`

Rules that keep different shares of the real faces cannot be compared by cleanness alone, so the two decisive comparisons
are at the same share of faces kept on val: gate against score (90%), gate_m against reported.

Nothing is simulated: no detection result is claimed for `score` or `reported`, because they were never run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as A
from . import evaluate as E
from . import grvanalysis as G
from . import paperlogs as L
from . import stats as S
from . import testanalysis as T
from .gate import threshold_for_share

RULES = ("all", "gate", "score", "reported", "gate_m")
PAIRS = (("gate", "score"), ("gate_m", "reported"), ("gate", "reported"))      # the first two decide, the third is descriptive
OUT_ARMS = ("P1s", "VP1", "GRV_gfpgan", "GRV_codeformer_0.5")
MARGIN = 0.01                                  # 10.15: cleaner by more than 1 point, at most 1 point fewer faces


def cutoffs(val: pd.DataFrame, gates: dict, taus: dict) -> tuple[dict, float]:
    """Cut-offs of `score` and `gate_m` from the WIDER val candidates of notebook 19a (non-LL, label face). Also re-derives the
    frozen gate cut-offs from the same rows; returns the largest difference."""
    out, worst = {"score": {}, "gate_m": {}}, 0.0
    v = val[val.label == 1]
    for d in T.DETS:
        x = v[v.det == d]
        out["score"][d] = threshold_for_share(x.s_u.to_numpy())
        out["gate_m"][d] = threshold_for_share(x.p_gate.to_numpy(), float((x.s_u >= taus[d]).mean()))
        worst = max(worst, abs(threshold_for_share(x.p_gate.to_numpy()) - gates[d]["threshold"]))
    return out, worst


def image_row(rec: dict, gt: tuple, cond: str, cuts: dict, models: dict, tau) -> dict:
    """{(pre, det): counts} of one image from one gated-run record."""
    boxes, ign = np.asarray(gt[0], float).reshape(-1, 4), np.asarray(gt[1], bool).reshape(-1)
    faces = boxes[~ign]
    fx, fy = A.p1_to_orig(rec, cond)
    m = G.merge(None, rec, None, cond, models)["dets"]
    out = {}
    for pre in (("", "LL_") if "lowlight" in cond else ("",)):
        for d in T.DETS:
            if pre + d not in rec.get("gate_p", {}):
                continue
            c = A.arr(rec["cands"][pre + d])
            p = np.asarray(rec["gate_p"][pre + d], float).reshape(-1)
            if len(p) != len(c):
                raise AssertionError(f"{rec['image_id']} {cond}: {len(p)} gate values for {len(c)} candidates")
            o = c.copy()
            o[:, [0, 2]] *= fx
            o[:, [1, 3]] *= fy
            kind = A.candidate_kind(o, boxes, ign)
            pick = {"all": np.ones(len(c), bool), "gate": p >= cuts["gate"][d], "score": c[:, 4] >= cuts["score"][d],
                    "reported": c[:, 4] >= cuts["reported"][d], "gate_m": p >= cuts["gate_m"][d]}
            row = {"n_gt": len(faces), "bg_low": int(((kind == "bg") & (c[:, 4] < cuts["reported"][d])).sum())}
            hit = A.iou_matrix(faces, o[:, :4]) >= 0.5 if len(faces) and len(c) else np.zeros((len(faces), len(c)), bool)
            for r in RULES:
                s = pick[r]
                row |= {f"{r}_face": int((s & (kind == "face")).sum()), f"{r}_bg": int((s & (kind == "bg")).sum()),
                        f"{r}_mid": int((s & (kind == "mid")).sum()), f"{r}_cov": int(hit[:, s].any(1).sum())}
            for r in G.RESTORERS:
                n = rec.get("gated_n", {}).get(f"{pre}P3e_{r}|{d}")
                near = int((np.abs(p - cuts["gate"][d]) < 1e-6).sum())          # the log holds 6 decimals
                if n is not None and abs(int(n) - int(pick["gate"].sum())) > near:
                    raise AssertionError(f"{rec['image_id']} {cond} {pre}{d}: the run repaired {n} spots, the rule gives {pick['gate'].sum()}")
            seen = None
            for a in OUT_ARMS:
                k = f"{pre}{a}|{d}"
                det = A.arr(m[k])
                t = tau(k)
                tp, fp, _ = S.per_image_counts([E.match_image(det, boxes, ign)], t)
                rep = A.best_score(faces, det[det[:, 4] >= t]) >= t if len(faces) else np.zeros(0, bool)
                row |= {f"{a}_tp": int(tp[0]), f"{a}_fp": int(fp[0])}
                if a == "P1s":
                    seen = rep
                else:
                    row |= {f"{a}_new": int((rep & ~seen).sum()), f"{a}_lost": int((seen & ~rep).sum())}
            out[(pre, d)] = row
    return out


def condition_table(outd, tag: str, cond: str, ids: list, gts: dict, cuts: dict, models: dict, tau) -> pd.DataFrame:
    """One row per image x prefix x detector."""
    want = set(ids)
    got = L.stream(outd, tag, cond, lambda r: image_row(r, gts[r["image_id"]], cond, cuts, models, tau) if r["image_id"] in want else None)
    miss = [i for i in ids if got.get(i) is None]
    if miss:
        raise AssertionError(f"{tag} {cond}: {len(miss)} of {len(ids)} images missing, e.g. {miss[:3]}")
    return pd.DataFrame([{"image_id": i, "cond": cond, "pre": p or "none", "det": d, **row} for i in ids for (p, d), row in got[i].items()])


def check_16c(t: pd.DataFrame, hal: pd.DataFrame, met: pd.DataFrame) -> float:
    """Background spots and the recall / false alarms of bicubic, gate + verify and GRV must equal 16c's tables."""
    worst, n = 0.0, 0
    s = t.groupby(["cond", "pre", "det"]).sum(numeric_only=True)
    h = hal[hal.arm == "GRV_gfpgan"].set_index(["cond", "pre", "det"]).n_bg
    q = met.set_index(["cond", "arm", "det"])
    imgs = t.image_id.nunique()
    for (c, p, d), r in s.iterrows():
        worst = max(worst, abs(r.bg_low - h[c, p, d]))
        for a in OUT_ARMS:
            m = q.loc[(c, ("LL_" if p == "LL_" else "") + a, d)]
            worst = max(worst, abs(r[f"{a}_tp"] / r.n_gt - m.recall), abs(r[f"{a}_fp"] / imgs - m.fp_per_image))
        n += 1
    if worst > 1e-9 or not n:
        raise AssertionError(f"differs from 16c by {worst:.3g}")
    return worst


def summary(t: pd.DataFrame, ids: list, W: np.ndarray, data: str, pre: str = "none") -> pd.DataFrame:
    """Real-face share and coverage of every rule, and the differences of PAIRS with 95% intervals. Conditions are pooled; the
    resampling unit is the image (or the person walk, through W), so all conditions of one image move together."""
    one = np.ones((1, len(ids)))
    rows = []
    for d in T.DETS:
        x = t[(t.pre == pre) & (t.det == d)].groupby("image_id").sum(numeric_only=True).reindex(ids).fillna(0)
        n_im = len(t[(t.pre == pre) & (t.det == d)]) / len(ids)
        share, cov = {}, {}
        for r in RULES:
            a, b, g = x[f"{r}_face"].to_numpy(float), x[f"{r}_bg"].to_numpy(float), x.n_gt.to_numpy(float)
            share[r] = (S.weighted_ratio(a, a + b, one)[0], S.weighted_ratio(a, a + b, W))
            cov[r] = (S.weighted_ratio(x[f"{r}_cov"].to_numpy(float), g, one)[0], S.weighted_ratio(x[f"{r}_cov"].to_numpy(float), g, W))
        row = {"data": data, "pre": pre, "det": d}
        for r in RULES:
            row |= {f"share_{r}": share[r][0], f"cov_{r}": cov[r][0],
                    f"spots_{r}": float(x[[f"{r}_face", f"{r}_bg", f"{r}_mid"]].to_numpy().sum() / len(ids) / n_im)}
        for u, v in PAIRS:
            for nm, q in (("share", share), ("cov", cov)):
                z = S.summarize(q[u][0] - q[v][0], q[u][1] - q[v][1], margin=MARGIN)
                k = f"d{nm}_{u}_{v}"
                row |= {k: z["diff"], f"{k}_lo": z["lo"], f"{k}_hi": z["hi"]}
        for nm, (u, v) in (("same90", PAIRS[0]), ("same_reported", PAIRS[1])):
            row[nm] = bool(row[f"dshare_{u}_{v}_lo"] > MARGIN and row[f"dcov_{u}_{v}"] >= -MARGIN)
        g = float(x.n_gt.sum())
        for a in OUT_ARMS[1:]:
            row |= {f"new_{a}": x[f"{a}_new"].sum() / g, f"lost_{a}": x[f"{a}_lost"].sum() / g}
        for a in OUT_ARMS:
            row |= {f"recall_{a}": x[f"{a}_tp"].sum() / g, f"fp_{a}": x[f"{a}_fp"].sum() / len(ids) / n_im}
        rows.append(row)
    return pd.DataFrame(rows)


def verdict(s: pd.DataFrame) -> tuple[str, dict]:
    """The rule of 10.15: a comparison counts if it holds for at least 2 of 3 detectors on test-A and on test-B."""
    n = {k: {d: int(s[(s.data == d) & (s.pre == "none")][k].sum()) for d in ("test-A", "test-B")} for k in ("same90", "same_reported")}
    ok = [all(v >= 2 for v in n[k].values()) for k in n]
    w = {2: "THE GATE EARNS ITS PLACE: at the same share of real faces kept it is cleaner than a simple score rule, at both working points",
         1: "PARTLY: the gate is cleaner than a simple score rule at one of the two working points only",
         0: "A SIMPLE SCORE RULE IS ENOUGH: the gate network is not clearly cleaner"}[sum(ok)]
    return w, n


def frozen(repo=".") -> dict:
    r = Path(repo) / "configs" / "frozen"
    g = json.loads((r / "e3_gate_v1.json").read_text())["gates"]
    return {"gate": {d: g[d]["threshold"] for d in T.DETS}, "reported": json.loads((r / "operating_thresholds_v1.json").read_text())["taus"],
            **json.loads((r / "repair_rules_v1.json").read_text())["thresholds"]}
