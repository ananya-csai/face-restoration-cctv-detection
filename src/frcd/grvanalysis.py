"""Notebook 16c: GRV, the 4 x 2 ablation, hypotheses G1-G5 (DECISIONS 10.10 C), the fine-tuned detectors
(10.9 E, 10.10 D), the P3e and E1 families (10.9 F, D) and test-B. Works on the run logs only.

Record merging. For one image-condition the analysis builds one record whose `dets` hold every arm under
one name (key "<arm>|<det>", det = the pretrained detector's name, also for the fine-tuned detectors):
  - pretrained arms of the main run (notebook 12 for test-A, 21 for test-B): P0, P1, P2, P3_r, P3o_r, P3g_r
  - P4 arms (notebook 20): P4_gfpgan, P4_codeformer
  - the GRV run (19c for test-A; for test-B the main run itself): P1s (its own P1), P3e_r
  - fine-tuned detectors: E2 (P1 input, 18c / 21), E2s (its P1 in the GRV run), E2P3e_r
  - re-scored (verify) arms: VP1, GRV_r, VP3_r, VP3o_r, E2GRV_r
  - E1-filtered arms: E1P3_r, E1P3g_r, E1P3e_r, E1P4_*
with LL_ in front on low-light conditions; r is 'gfpgan' or 'codeformer_0.5'.
Comparisons of GRV / P3e with P1 use P1s (same session, DECISIONS 10.10 H); P3, P3o, P3g come from the main run."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import analysis as A
from . import evaluate as E
from . import grv
from . import stats as S
from . import testanalysis as T

DETS = T.DETS
FT = {"retinaface_r50": "retinaface_r50_e2", "yolo5face_m": "yolo5face_m_e2"}
RESTORERS = ("gfpgan", "codeformer_0.5")
P4_ARMS = ("P4_gfpgan", "P4_codeformer")
E1_FLOORS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
H7_SHARE, ALPHA = 0.8, 0.05


def base(arm: str) -> str:
    """Arm name without the low-light prefix."""
    return arm[3:] if arm.startswith("LL_") else arm


def keys(arms, dets=DETS) -> list[str]:
    return [f"{a}|{d}" for a in arms for d in dets]


# ------------------------------------------------------------------ E1 (§10.9 D)
def e1_filter(dets, p1_dets, f: float) -> np.ndarray:
    """Keep a detection only if a P1 detection with IoU >= 0.5 exists and scores >= f."""
    d, p = A.arr(dets), A.arr(p1_dets)
    if not len(d) or not len(p):
        return d[:0]
    iou = A.iou_matrix(d[:, :4], p[:, :4])
    return d[((iou >= 0.5) & (p[None, :, 4] >= f)).any(1)]


def e1_source_floor(arm: str, floors: dict, det: str):
    """Floor for an E1 source arm (P3 / P3g / P3e / P4), None if the arm gets no E1 version."""
    a = base(arm)
    for pre in ("P3_", "P3g_", "P3e_"):
        if a.startswith(pre):
            return floors.get(f"{a[len(pre):]}|{det}")
    if a in P4_ARMS:
        return floors.get(f"{'gfpgan' if a == 'P4_gfpgan' else 'codeformer_0.5'}|{det}")
    return None


def add_e1(out: dict, floors: dict) -> None:
    """Adds E1<arm>|<det> next to each source arm; P3e is filtered with the P1 of its own session (P1s)."""
    for k in list(out["dets"]):
        arm, det = A.split_key(k)
        if det not in DETS:
            continue
        f = e1_source_floor(arm, floors, det)
        if f is None:
            continue
        pre = "LL_" if arm.startswith("LL_") else ""
        own = f"{pre}P1s|{det}" if base(arm).startswith("P3e_") else f"{pre}P1|{det}"
        p1 = out["dets"].get(own, out["dets"].get(f"{pre}P1|{det}"))
        out["dets"][f"{pre}E1{base(arm)}|{det}"] = e1_filter(out["dets"][k], p1, f)


def choose_e1(recs_by_cond: dict, gts: dict, ids: list, floors=E1_FLOORS) -> dict:
    """§10.9 D on WIDER val: per restorer x detector the floor with the highest mean AP50 (over the
    conditions) of the E1-filtered non-LL P3 arm; ties: the smaller floor."""
    out, table = {}, []
    for det in DETS:
        for r in RESTORERS:
            best = None
            for f in sorted(floors):
                aps = []
                for cond in sorted(recs_by_cond):
                    recs = recs_by_cond[cond]
                    ov = {i: e1_filter(recs[i]["dets"][f"P3_{r}|{det}"], recs[i]["dets"][f"P1|{det}"], f) for i in ids}
                    aps.append(E.average_precision(A.image_records(recs, gts, ids, "", dets_override=ov)))
                m = float(np.mean(aps))
                table.append({"restorer": r, "det": det, "floor": f, "mean_ap50": m})
                if best is None or m > best[1] + 1e-12:
                    best = (f, m)
            out[f"{r}|{det}"] = best[0]
    return {"version": 1, "fit_on": "WIDER val, 200 images x 14 conditions, non-LL P3 arms (DECISIONS 10.9 D)",
            "floors": out, "table": table}


# ------------------------------------------------------------------ merging and re-scoring
def _rescore(model: dict, rec: dict, cond: str, src_key: str, det_log: str, gate_p, cands):
    X, d = grv.record_features(rec, cond, src_key, det_log, gate_p, cands_p1=cands)
    return grv.rescore(model, d, X)


def merge(main: dict | None, grvrec: dict | None, e2: dict | None, cond: str, models: dict,
          p4: dict | None = None, e1: dict | None = None) -> dict:
    """One merged record (see the module text). `main`: notebook 12 / 13 / 20 / 21 record (or None);
    `grvrec`: the record with P3e and gate probabilities (19b / 19c; for test-B the main record itself);
    `e2`: the fine-tuned detectors' P1 record (18c / 21); `p4`: notebook 20 record (P4 arms taken);
    `e1`: E1 floors (adds the E1 arms)."""
    first = main if main is not None else grvrec
    out = {"image_id": first["image_id"], "params": first["params"], "dets": {}, "ms": {}}
    pres = ("", "LL_") if "lowlight" in cond else ("",)
    if main is not None:
        for k, v in main["dets"].items():
            arm, det = A.split_key(k)
            if det in DETS and not base(arm).startswith("P3e"):
                out["dets"][k] = v
        out["ms"].update(main.get("ms", {}))
    if grvrec is not None:
        gp_all = grvrec.get("gate_p", {})
        for pre in pres:
            for det in DETS:
                p1 = grvrec["dets"].get(f"{pre}P1|{det}")
                if p1 is None or pre + det not in gp_all:
                    continue
                gp, cd = gp_all[pre + det], grvrec["cands"][pre + det]
                out["dets"][f"{pre}P1s|{det}"] = p1
                if f"V-P1|{det}" in models:
                    out["dets"][f"{pre}VP1|{det}"] = _rescore(models[f"V-P1|{det}"], grvrec, cond, f"{pre}P1", det, gp, cd)
                for r in RESTORERS:
                    k3e = f"{pre}P3e_{r}|{det}"
                    if k3e in grvrec["dets"]:
                        out["dets"][k3e] = grvrec["dets"][k3e]
                        out["dets"][f"{pre}GRV_{r}|{det}"] = _rescore(models[f"GRV|{r}|{det}"], grvrec, cond,
                                                                     f"{pre}P3e_{r}", det, gp, cd)
                    if main is not None:
                        for src, name, mk in ((f"P3_{r}", "VP3", "V-P3"), (f"P3o_{r}", "VP3o", "V-P3o")):
                            if f"{pre}{src}|{det}" in main["dets"] and f"{mk}|{r}|{det}" in models:
                                out["dets"][f"{pre}{name}_{r}|{det}"] = _rescore(
                                    models[f"{mk}|{r}|{det}"], main, cond, f"{pre}{src}", det, gp, cd)
            for det, ft in FT.items():
                p1 = grvrec["dets"].get(f"{pre}P1|{ft}")
                if p1 is None or pre + ft not in gp_all:
                    continue
                gp, cd = gp_all[pre + ft], grvrec["cands"][pre + ft]
                out["dets"][f"{pre}E2s|{det}"] = p1
                for r in RESTORERS:
                    k3e = f"{pre}P3e_{r}|{ft}"
                    if k3e in grvrec["dets"]:
                        out["dets"][f"{pre}E2P3e_{r}|{det}"] = grvrec["dets"][k3e]
                        out["dets"][f"{pre}E2GRV_{r}|{det}"] = _rescore(models[f"GRV|{r}|{ft}"], grvrec, cond,
                                                                       f"{pre}P3e_{r}", ft, gp, cd)
        out["cands_grv"] = grvrec.get("cands", {})
        if grvrec is not main:
            out["ms"].update({f"grv|{k}": v for k, v in grvrec.get("ms", {}).items()})
    if e2 is not None:
        for pre in pres:
            for det, ft in FT.items():
                k = f"{pre}P1|{ft}"
                if k in e2["dets"]:
                    out["dets"][f"{pre}E2|{det}"] = e2["dets"][k]
    if p4 is not None:
        for k, v in p4["dets"].items():
            arm, det = A.split_key(k)
            if det in DETS and base(arm) in P4_ARMS:
                out["dets"][k] = v
    if e1:
        add_e1(out, e1)
    return out


def tau_of(key: str, taus: dict, taus_e2: dict, models: dict) -> float:
    """Operating threshold of an arm: verified arms their own (19b), E2 arms the fine-tuned
    detector's (18c), every other arm the pretrained detector's (16; P3, P3g, P3e, P4, E1 as in §10.5)."""
    arm, det = A.split_key(key)
    a = base(arm)
    if a == "VP1":
        return models[f"V-P1|{det}"]["tau"]
    for pre, name in (("GRV_", "GRV"), ("VP3o_", "V-P3o"), ("VP3_", "V-P3")):
        if a.startswith(pre):
            return models[f"{name}|{a[len(pre):]}|{det}"]["tau"]
    if a.startswith("E2GRV_"):
        return models[f"GRV|{a[6:]}|{FT[det]}"]["tau"]
    if a.startswith("E2"):
        return taus_e2[FT[det]]
    return taus[det]


def val_thresholds(merged_by_cond: dict, e2_by_cond: dict, gts: dict, ids: list) -> dict:
    """Re-derives every frozen operating threshold from the WIDER val logs through this module's merge path:
    P1 (notebook 16), E2 P1 (18c) and the 25 verify models (19b). name -> recomputed threshold."""
    pool = {}
    for cond, M in merged_by_cond.items():        # pooled in the order given (as notebooks 16, 18c and 19b did)
        for det in DETS:
            pool.setdefault(f"P1|{det}", []).extend(A.image_records(M, gts, ids, f"P1|{det}"))
            pool.setdefault(f"V-P1|{det}", []).extend(A.image_records(M, gts, ids, f"VP1|{det}"))
            for r in RESTORERS:
                for name, arm in (("GRV", "GRV"), ("V-P3", "VP3"), ("V-P3o", "VP3o")):
                    pool.setdefault(f"{name}|{r}|{det}", []).extend(A.image_records(M, gts, ids, f"{arm}_{r}|{det}"))
        for det, ft in FT.items():
            pool.setdefault(f"P1|{ft}", []).extend(A.image_records(e2_by_cond[cond], gts, ids, f"P1|{ft}"))
            for r in RESTORERS:
                pool.setdefault(f"GRV|{r}|{ft}", []).extend(A.image_records(M, gts, ids, f"E2GRV_{r}|{det}"))
    return {k: E.threshold_at_fppi(v, A.FPPI_BUDGET) for k, v in pool.items()}


# ------------------------------------------------------------------ per-condition results
def point_table(records: dict, cond: str, tau) -> pd.DataFrame:
    """AP50 (overall, size bins), AP75, and recall / precision / FP per image at each arm's own threshold."""
    rows = {}
    for (key, part), r in records.items():
        arm, det = A.split_key(key)
        row = rows.setdefault(key, {"cond": cond, "arm": arm, "det": det, "n_images": len(r)})
        name = {"all": "ap50", "ap75": "ap75"}.get(part, f"ap50_{part}")
        row[name] = E.average_precision(r)
        if part == "all":
            row["n_pos"] = sum(x.n_pos for x in r)
            t = tau(key)
            op = E.operating_point(r, t)
            row.update(tau=t, recall=op["recall"], precision=op["precision"], fp_per_image=op["fp_per_image"])
        elif part in E.SIZE_BINS:
            row[f"npos_{part}"] = sum(x.n_pos for x in r)
    return pd.DataFrame(rows.values())


def hallucination(recs: dict, gts: dict, ids: list, cond: str, arms, tau, taus: dict) -> dict:
    """(cond, pre, arm, det) -> (hits, background candidates) per image, in ids order (§10.5, G5):
    background candidates of the GRV run (IoU < 0.3 to every face, ignored included) with s_U < tau_P1;
    hit = the arm's best matching detection (IoU >= 0.5) scores >= the arm's operating threshold."""
    out = {}
    pres = ("", "LL_") if "lowlight" in cond else ("",)
    for pre in pres:
        for det in DETS:
            sel = {}
            for iid in ids:
                rec = recs[iid]
                c = A.arr(rec.get("cands_grv", rec.get("cands", {})).get(pre + det))
                if not len(c):
                    continue
                fx, fy = A.p1_to_orig(rec, cond)
                co = c.copy()
                co[:, [0, 2]] *= fx
                co[:, [1, 3]] *= fy
                s = (A.candidate_kind(co, *gts[iid]) == "bg") & (c[:, 4] < taus[det])
                if s.any():
                    sel[iid] = co[s]
            for arm in arms:
                key = f"{pre}{arm}|{det}"
                if not all(key in recs[i]["dets"] for i in ids):
                    continue
                t = tau(key)
                hits, nbg = np.zeros(len(ids)), np.zeros(len(ids))
                for j, iid in enumerate(ids):
                    if iid in sel:
                        s_r = A.best_score(sel[iid], A.arr(recs[iid]["dets"][key]))
                        hits[j], nbg[j] = float((s_r >= t).sum()), float(len(sel[iid]))
                out[(cond, pre, arm, det)] = (hits, nbg)
    return out


def counts(records: dict, tau) -> dict:
    """key -> (TP, FP, positives) per image at the key's operating threshold."""
    return {k: S.per_image_counts(r, tau(k)) for (k, part), r in records.items() if part == "all"}


def timing(recs: dict, cond: str) -> pd.DataFrame:
    """Median ms per image: P1, P3 (main run) and P3e (= GRV without the gate and verify steps, which the
    logs do not time) from the GRV run; for test-B (one session) all from the same record."""
    rows = []
    ms = [r["ms"] for r in recs.values()]
    g = "grv|" if any(k.startswith("grv|") for k in ms[0]) else ""

    def med(parts):
        v = [sum(m.get(p, np.nan) for p in parts) for m in ms]
        return float(np.nanmedian(v)) if v else np.nan
    for det in DETS:
        rows.append({"cond": cond, "det": det, "arm": "P1", "ms": med(["bicubic", f"P1|{det}"])})
        for r in RESTORERS:
            rows.append({"cond": cond, "det": det, "arm": f"P3_{r}",
                         "ms": med(["bicubic", f"P1|{det}", f"P3_{r}|restore|{det}", f"P3_{r}|{det}"])})
            rows.append({"cond": cond, "det": det, "arm": f"P3e_{r}",
                         "ms": med([f"{g}bicubic", f"{g}P1|{det}", f"{g}P3e_{r}|restore|{det}", f"{g}P3e_{r}|{det}"])})
    return pd.DataFrame(rows)


def condition_results(M: dict, gts: dict, ids: list, cond: str, W: np.ndarray, tau, taus: dict,
                      hal_arms, size_arms) -> dict:
    """Everything 16c needs from one condition of one data set, small enough to cache:
    point table, bootstrap cache (overall AP50; size bins for `size_arms`), per-image counts, H, timing."""
    allk = sorted({k for i in ids for k in M[i]["dets"]})
    R = T.condition_records(M, gts, ids, cond, allk, bins=())
    sc = A.size_scale(cond)
    for k in [k for k in allk if A.split_key(k)[0] in size_arms and (k, "all") in R]:
        for b in T.BINS:
            R[(k, b)] = A.image_records(M, gts, ids, k, 0.5, E.SIZE_BINS[b], sc)
    return {"PT": point_table(R, cond, tau),
            "C": T.boot_cache(R, W, parts=("all",) + T.BINS),
            "N": counts(R, tau),
            "HAL": hallucination(M, gts, ids, cond, hal_arms, tau, taus),
            "TIM": timing(M, cond),
            "keys": sorted(k for k, p in R if p == "all")}


# ------------------------------------------------------------------ statistics
def h_table(hal: dict, W: np.ndarray) -> pd.DataFrame:
    """H (§10.5, each arm at its own operating threshold) with a bootstrap CI per (cond, pre, arm, det)."""
    rows = []
    ones = np.ones((1, W.shape[1]))
    for (cond, pre, arm, det), (hits, nbg) in hal.items():
        hb = S.weighted_ratio(hits, nbg, W)
        lo, hi = np.nanpercentile(hb, [2.5, 97.5]) if np.isfinite(hb).any() else (np.nan, np.nan)
        rows.append({"cond": cond, "pre": pre or "none", "arm": arm, "det": det,
                     "H": S.weighted_ratio(hits, nbg, ones)[0], "H_lo": lo, "H_hi": hi, "n_bg": float(nbg.sum())})
    return pd.DataFrame(rows)


def h_diff(hal: dict, W: np.ndarray, cond: str, pre: str, a: str, b: str, det: str) -> dict | None:
    """H(b) - H(a) with bootstrap CI (same images)."""
    ha, hb = hal.get((cond, pre, a, det)), hal.get((cond, pre, b, det))
    if ha is None or hb is None:
        return None
    ones = np.ones((1, W.shape[1]))
    return S.summarize(S.weighted_ratio(*hb, ones)[0] - S.weighted_ratio(*ha, ones)[0],
                       S.weighted_ratio(*hb, W) - S.weighted_ratio(*ha, W), margin=0.0)


def fp_diff(cnt: dict, W: np.ndarray, a: str, b: str) -> dict | None:
    """FP/image(b) - FP/image(a), each at its own operating threshold (counts from `counts`)."""
    if a not in cnt or b not in cnt:
        return None
    fa, fb = cnt[a][1], cnt[b][1]
    n = np.ones(len(fa))
    return S.summarize(float(fb.mean() - fa.mean()), S.weighted_ratio(fb, n, W) - S.weighted_ratio(fa, n, W), margin=0.0)


def ratio_ci(cache: dict, num: tuple, den: tuple) -> tuple[float, float, float]:
    """share = (AP(num[1]) - AP(num[0])) / (AP(den[1]) - AP(den[0])) with a percentile CI (same resamples)."""
    (pa, ba), (pb, bb) = cache[(num[0], "all")], cache[(num[1], "all")]
    (pc, bc), (pd_, bd) = cache[(den[0], "all")], cache[(den[1], "all")]
    with np.errstate(invalid="ignore", divide="ignore"):
        sb = (bb - ba) / (bd - bc)
    sb = sb[np.isfinite(sb)]
    lo, hi = np.percentile(sb, [2.5, 97.5]) if len(sb) else (np.nan, np.nan)
    return (pb - pa) / (pd_ - pc), float(lo), float(hi)


def g_tables(caches: dict, counts_by_cond: dict, hals: dict, W: np.ndarray, alpha: float = ALPHA) -> dict:
    """G1-G5 tables for one test set (DECISIONS 10.10 C; non-LL arms, 6 pairs x 14 conditions = 84 cells).
    caches[cond]: bootstrap cache; counts_by_cond[cond]: per-image counts; hals[cond]: H dict."""
    rows = {"G1": [], "G2": [], "G4": []}
    g3, g5 = [], []
    for cond in sorted(caches):
        c = caches[cond]
        for det in DETS:
            for r in RESTORERS:
                grv_k, p3, p3o = f"GRV_{r}|{det}", f"P3_{r}|{det}", f"P3o_{r}|{det}"
                p1s, p1, vp1 = f"P1s|{det}", f"P1|{det}", f"VP1|{det}"
                cell = {"cond": cond, "det": det, "restorer": r}
                for fam, ref in (("G1", p3), ("G2", p1s), ("G4", vp1)):
                    d = T.diff(c, ref, grv_k)
                    if d is not None:
                        rows[fam].append({**cell, "family": fam, "ref": A.split_key(ref)[0], "arm": f"GRV_{r}",
                                          "part": "all", **d})
                gap = T.diff(c, p1, p3o)
                if gap is not None and (grv_k, "all") in c and (p1s, "all") in c:
                    row = {**cell, "gap": gap["diff"], "gap_lo": gap["lo"], "gap_hi": gap["hi"],
                           "applicable": bool(gap["lo"] > S.MARGIN)}
                    if row["applicable"]:
                        sh, lo, hi = ratio_ci(c, (p1s, grv_k), (p1, p3o))
                        row.update(share=sh, share_lo=lo, share_hi=hi, recovers_half=bool(sh >= 0.5))
                    g3.append(row)
                dh = h_diff(hals.get(cond, {}), W, cond, "", f"P3_{r}", f"GRV_{r}", det)
                df = fp_diff(counts_by_cond.get(cond, {}), W, p3, grv_k)
                if dh is not None and df is not None:
                    g5.append({**cell, "dH": dh["diff"], "dH_lo": dh["lo"], "dH_hi": dh["hi"],
                               "dFP": df["diff"], "dFP_lo": df["lo"], "dFP_hi": df["hi"],
                               "fewer": bool(dh["hi"] < 0 and df["diff"] < 0)})
    out = {}
    for fam, rr in rows.items():
        d = pd.DataFrame(rr)
        if len(d):
            d["p_holm"] = S.holm(d.p.to_numpy())
            d["sig_help"] = (d.p_holm < alpha) & (d.verdict == "help")
            d["sig_harm"] = (d.p_holm < alpha) & (d.verdict == "harm")
        out[fam] = d
    out["G3"] = pd.DataFrame(g3)
    g4 = out["G4"]
    if len(g4) and len(out["G3"]):
        app = out["G3"][out["G3"].applicable][["cond", "det", "restorer"]]
        out["G4_applicable"] = g4.merge(app, on=["cond", "det", "restorer"])
    else:
        out["G4_applicable"] = g4.iloc[0:0]
    out["G5"] = pd.DataFrame(g5)
    return out


def g_verdicts(g: dict) -> pd.DataFrame:
    """One line per hypothesis with its committed decision rule (DECISIONS 10.10 C)."""
    rows = []
    g1 = g["G1"]
    if len(g1):
        rows.append({"hypothesis": "G1 GRV better than P3", "cells": len(g1), "sig_harm": int(g1.sig_harm.sum()),
                     "sig_help": int(g1.sig_help.sum()), "rule": "no Holm harm, Holm help in >= half",
                     "supported": bool(g1.sig_harm.sum() == 0 and g1.sig_help.sum() >= len(g1) / 2)})
    g2 = g["G2"]
    if len(g2):
        per = g2.groupby(["det", "restorer"]).sig_harm.sum()
        ok = int((per <= 2).sum())
        rows.append({"hypothesis": "G2 GRV safe vs P1", "cells": len(g2), "sig_harm": int(g2.sig_harm.sum()),
                     "sig_help": int(g2.sig_help.sum()), "pairs_ok": f"{ok} of {len(per)}",
                     "rule": "<= 2 Holm harms of 14 in >= 5 of 6 pairs", "supported": bool(ok >= 5)})
    g3 = g["G3"]
    if len(g3):
        app = g3[g3.applicable]
        n = int(len(app))
        k = int(app.recovers_half.sum()) if n else 0
        rows.append({"hypothesis": "G3 recovers >= 50% of the oracle gap", "cells": len(g3), "applicable": n,
                     "recovers_half": k, "rule": "share >= 0.5 in most applicable cells",
                     "supported": bool(n > 0 and k > n / 2)})
        g4 = g["G4_applicable"]
        n4 = int(len(g4))
        h4 = int((g4.verdict == "help").sum()) if n4 else 0
        rows.append({"hypothesis": "G4 GRV better than gate-only", "applicable": n4, "help": h4,
                     "rule": "help in most applicable cells", "supported": bool(n4 > 0 and h4 > n4 / 2)})
    g5 = g["G5"]
    if len(g5):
        rows.append({"hypothesis": "G5 fewer invented faces than P3", "cells": len(g5), "fewer": int(g5.fewer.sum()),
                     "rule": "CI of dH < 0 and dFP < 0 in most cells", "supported": bool(g5.fewer.sum() > len(g5) / 2)})
    return pd.DataFrame(rows)


def f_table(counts_by_cond: dict, hals: dict, W: np.ndarray, gated: str = "P3e_", p1: str = "P1") -> pd.DataFrame:
    """§10.9 F: the §10.8 H7 rule applied to a gated arm (recall share of the gain of always restoring,
    ΔH vs P3); supported in a cell if the share's CI lower end >= 0.8 and the CI of ΔH is below 0."""
    rows = []
    ones = np.ones((1, W.shape[1]))
    for cond in sorted(counts_by_cond):
        cnt = counts_by_cond[cond]
        for pre in ("", "LL_"):
            for det in DETS:
                for r in RESTORERS:
                    ks = [f"{pre}{p1}|{det}", f"{pre}P3_{r}|{det}", f"{pre}{gated}{r}|{det}"]
                    if not all(k in cnt for k in ks):
                        continue
                    rb = [S.weighted_ratio(cnt[k][0], cnt[k][2], W) for k in ks]
                    rp = [S.weighted_ratio(cnt[k][0], cnt[k][2], ones)[0] for k in ks]
                    gain = S.summarize(rp[1] - rp[0], rb[1] - rb[0], margin=0.0)
                    row = {"cond": cond, "pre": pre or "none", "det": det, "restorer": r, "R_never": rp[0],
                           "R_always": rp[1], "R_gated": rp[2], "gain_always": gain["diff"],
                           "gain_always_lo": gain["lo"], "applicable": bool(gain["lo"] > 0)}
                    if row["applicable"]:
                        with np.errstate(invalid="ignore", divide="ignore"):
                            sb = (rb[2] - rb[0]) / (rb[1] - rb[0])
                        sb = sb[np.isfinite(sb)]
                        row.update(share=(rp[2] - rp[0]) / (rp[1] - rp[0]),
                                   share_lo=float(np.percentile(sb, 2.5)) if len(sb) else np.nan)
                    d = h_diff(hals.get(cond, {}), W, cond, pre, f"P3_{r}", f"{gated}{r}", det)
                    if d is not None:
                        row.update(dH=d["diff"], dH_lo=d["lo"], dH_hi=d["hi"])
                    if row["applicable"] and "dH_hi" in row:
                        row["supported"] = bool(row["share_lo"] >= H7_SHARE and row["dH_hi"] < 0)
                    rows.append(row)
    return pd.DataFrame(rows)


def pairs_for(cond: str, test_a: bool) -> dict:
    """family -> [(ref, arm)]. Holm within family x reference arm (16b convention); '-desc' families are
    descriptive (no Holm). E2 / F / E1 are the committed families of §10.9 H."""
    ll = "lowlight" in cond
    R_ = RESTORERS
    out = {
        "E2": [(ref, "E2") for ref in ("P1", "P2") + tuple(f"{a}_{r}" for a in ("P3", "P3o") for r in R_)],
        "F": [(ref, f"P3e_{r}") for r in R_ for ref in ("P1s", f"P3o_{r}") + ((f"P3g_{r}",) if test_a else ())],
        "E1": [(ref, f"E1P3_{r}") for r in R_ for ref in ("P1", f"P3_{r}")],
        "E1-desc": [(f"P3e_{r}", f"E1P3e_{r}") for r in R_]
                   + ([(f"P3g_{r}", f"E1P3g_{r}") for r in R_] + [(a, "E1" + a) for a in P4_ARMS] if test_a else []),
        "ablation-desc": [("P1s", "VP1")] + [(ref, f"{a}_{r}") for r in R_ for ref, a in
                                             (("P1s", "P3e"), ("P1s", "GRV"), ("P1", "P3"), ("P1", "VP3"),
                                              ("P1", "P3o"), ("P1", "VP3o"), ("P3e", "GRV"), ("P3o", "GRV"))],
        "E2-GRV-desc": [("E2s", f"E2{a}_{r}") for a in ("P3e", "GRV") for r in R_] + [("P1s", "E2s")],
        "P4-desc": [("P1", a) for a in P4_ARMS] if test_a else [],
    }
    if ll:
        out["LL-desc"] = [("P1", "LL_P1"), ("LL_P1", "LL_E2"), ("LL_P1s", "LL_VP1")] + [
            (f"LL_{a}", f"LL_{b}") for r in R_ for a, b in
            (("P1s", f"GRV_{r}"), (f"P3_{r}", f"GRV_{r}"), ("P1", f"P3_{r}"), ("P1", f"P3o_{r}"))]
    return {k: v for k, v in out.items() if v}


SIZE_PAIRS = [("P1s", "GRV_gfpgan"), ("P1s", "GRV_codeformer_0.5"), ("P3_gfpgan", "GRV_gfpgan"),
              ("P3_codeformer_0.5", "GRV_codeformer_0.5"), ("P1", "P3o_gfpgan"), ("P1", "P3o_codeformer_0.5"),
              ("P1s", "P3e_gfpgan"), ("P1s", "P3e_codeformer_0.5"), ("P1", "E2")]
SIZE_ARMS = tuple(sorted({a for p in SIZE_PAIRS for a in p}))


def comparisons(caches: dict, test_a: bool) -> pd.DataFrame:
    """Every family of `pairs_for` (overall AP50) plus 'size-desc' (AP50 per face-size bin)."""
    rows = []
    for cond in sorted(caches):
        c = caches[cond]
        for fam, pr in pairs_for(cond, test_a).items():
            rows += T.comparisons(c, cond, pr, family=fam)
        rows += T.comparisons(c, cond, SIZE_PAIRS, parts=T.BINS, family="size-desc")
    d = T.add_holm(pd.DataFrame(rows))
    d.loc[d.family.str.endswith("-desc"), "p_holm"] = np.nan
    return d


def verdict_counts(cmp: pd.DataFrame, family: str) -> pd.DataFrame:
    """help / harm / no practical difference per (ref, arm), overall AP50; a CI verdict whose Holm p >= 0.05
    counts as 'not significant (Holm)'."""
    d = cmp[(cmp.family == family) & (cmp.part == "all")].copy()
    if not len(d):
        return d
    d["result"] = np.where(d.p_holm.notna() & (d.p_holm >= ALPHA) & (d.verdict != "no practical difference"),
                           "not significant (Holm)", d.verdict)
    return d.groupby(["ref", "arm"]).result.value_counts().unstack(fill_value=0)


def session_drift(pt: pd.DataFrame, a: str = "P1", b: str = "P1s") -> pd.DataFrame:
    """|AP50(a) - AP50(b)| per detector over conditions: the same pipeline from two Colab sessions."""
    x = pt[pt.arm == a].set_index(["cond", "det"]).ap50
    y = pt[pt.arm == b].set_index(["cond", "det"]).ap50
    d = (x - y).abs().dropna()
    if not len(d):
        return pd.DataFrame()
    return d.groupby(level="det").agg(["mean", "max"]).rename(columns={"mean": f"mean |{a}-{b}|", "max": f"max |{a}-{b}|"})


# ------------------------------------------------------------------ E3 gate vs the H7 inputs (§10.9 F, F1)
def gate_vs_logistic(train: dict, val: pd.DataFrame, n_boot: int = 200, seed: int = 0) -> pd.DataFrame:
    """Face-vs-background separation on WIDER val candidates (19a's table): the E3 gate (CNN on the crop + the
    three H7 inputs, trained on WIDER train) vs a class-balanced logistic regression on the three H7 inputs alone
    (log h, s_U, blur), fitted on the same WIDER train candidates (19a's tables). AUC with a CI over val images
    (paired), and the share of background candidates passed when 90% of face candidates are passed."""
    from sklearn.linear_model import LogisticRegression
    from . import gate as GT_
    cols = ["log_h", "s_u", "blur"]
    rng = np.random.default_rng(seed)
    rows = []
    for det in DETS:
        tr = train[det]
        tr = tr[tr.label >= 0]
        X = tr[cols].to_numpy(float)
        mu, sd = X.mean(0), X.std(0)
        sd[sd == 0] = 1.0
        m = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, class_weight="balanced").fit((X - mu) / sd, tr.label)
        v = val[(val.det == det) & (val.label >= 0)].reset_index(drop=True)
        p_log = m.predict_proba((v[cols].to_numpy(float) - mu) / sd)[:, 1]
        y = v.label.to_numpy().astype(bool)
        a_e3, a_lg = GT_.auc(v.p_gate.to_numpy(), y), GT_.auc(p_log, y)
        img = v.image_id.to_numpy()
        uniq = np.unique(img)
        idx = {u: np.flatnonzero(img == u) for u in uniq}
        diffs = []
        for _ in range(n_boot):
            k = np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))])
            diffs.append(GT_.auc(v.p_gate.to_numpy()[k], y[k]) - GT_.auc(p_log[k], y[k]))
        lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
        t_e3 = GT_.threshold_for_share(v.p_gate.to_numpy()[y])
        t_lg = GT_.threshold_for_share(p_log[y])
        rows.append({"det": det, "n_train": len(tr), "n_val_face": int(y.sum()), "n_val_bg": int((~y).sum()),
                     "auc_e3": a_e3, "auc_logistic": a_lg, "auc_diff": a_e3 - a_lg, "auc_diff_lo": lo, "auc_diff_hi": hi,
                     "bg_passed_e3": float((v.p_gate.to_numpy()[~y] >= t_e3).mean()),
                     "bg_passed_logistic": float((p_log[~y] >= t_lg).mean())})
    return pd.DataFrame(rows)
