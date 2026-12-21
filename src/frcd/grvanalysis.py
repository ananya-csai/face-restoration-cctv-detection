"""Notebook 16c: GRV, the 4 x 2 ablation, hypotheses G1-G5 (DECISIONS 10.10 C), the E2 comparisons
(10.9 E) and test-B. Works on the logs only.

Record merging. For one image-condition the analysis builds one record whose `dets` hold every arm
under one name per arm (key "<arm>|<det>", det = the pretrained detector's name):
  - pretrained arms of the main run (notebook 12 for test-A, 21 for test-B): P0, P1, P2, P3_r, P3o_r, P3g_r
  - the GRV run (19c for test-A; for test-B the same run as above): P1s (its own P1), P3e_r
  - fine-tuned detectors: E2 (its P1), E2s (its P1 in the GRV run), E2P3e_r
  - re-scored (verify) arms: VP1, GRV_r, VP3_r, VP3o_r, E2GRV_r
with LL_ in front on low-light conditions. r is 'gfpgan' or 'codeformer_0.5'.
Every paired comparison of GRV with P1 uses P1s (same session); P3 / P3o come from the main run."""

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


E1_FLOORS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)


def base(arm: str) -> str:
    return arm[3:] if arm.startswith("LL_") else arm


def e1_filter(dets, p1_dets, f: float) -> np.ndarray:
    """§10.9 D: keep a detection only if a P1 detection with IoU >= 0.5 has score >= f."""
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
    if a in ("P4_gfpgan", "P4_codeformer"):
        return floors.get(f"{'gfpgan' if a == 'P4_gfpgan' else 'codeformer_0.5'}|{det}")
    return None


def add_e1(out: dict, floors: dict) -> None:
    """Adds E1<arm>|<det> (E1P3_gfpgan, E1P3g_..., E1P3e_..., E1P4_...) next to each source arm."""
    for k in list(out["dets"]):
        arm, det = A.split_key(k)
        if det not in DETS:
            continue
        f = e1_source_floor(arm, floors, det)
        if f is None:
            continue
        pre = "LL_" if arm.startswith("LL_") else ""
        p1 = out["dets"].get(f"{pre}P1|{det}", out["dets"].get(f"{pre}P1s|{det}"))
        out["dets"][f"{pre}E1{base(arm)}|{det}"] = e1_filter(out["dets"][k], p1, f)


def choose_e1(recs_by_cond: dict, gts: dict, ids: list, floors=E1_FLOORS) -> dict:
    """§10.9 D on WIDER val: per restorer x detector the floor with the highest mean AP50 of the
    E1-filtered non-LL P3 arm over the conditions (ties: smaller floor)."""
    out, table = {}, []
    for det in DETS:
        for r in RESTORERS:
            best = None
            for f in floors:
                aps = []
                for cond, recs in recs_by_cond.items():
                    ov = {i: e1_filter(recs[i]["dets"][f"P3_{r}|{det}"], recs[i]["dets"][f"P1|{det}"], f) for i in ids}
                    aps.append(E.average_precision(A.image_records(recs, gts, ids, "", dets_override=ov)))
                m = float(np.mean(aps))
                table.append({"restorer": r, "det": det, "floor": f, "mean_ap50": m})
                if best is None or m > best[1] + 1e-12:
                    best = (f, m)
            out[f"{r}|{det}"] = best[0]
    return {"version": 1, "fit_on": "WIDER val, 200 images x 14 conditions, non-LL P3 arms", "floors": out,
            "table": table}


def _rescore(model: dict, rec: dict, cond: str, src_key: str, det_log: str, gate_p, cands):
    X, d = grv.record_features(rec, cond, src_key, det_log, gate_p, cands_p1=cands)
    return grv.rescore(model, d, X)


def merge(main: dict | None, grvrec: dict | None, e2: dict | None, cond: str, models: dict,
          same_session: bool = False, p4: dict | None = None, e1: dict | None = None) -> dict:
    """One merged record (see the module text). `main`: notebook 12 / 13 / 20 / 21 record;
    `grvrec`: the record with P3e and gate probabilities (19c; for test-B = main);
    `e2`: the fine-tuned detectors' P1 record (18c / 21 e2 job); any may be None."""
    first = main or grvrec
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
                m = models.get(f"V-P1|{det}")
                if m:
                    out["dets"][f"{pre}VP1|{det}"] = _rescore(m, grvrec, cond, f"{pre}P1", det, gp, cd)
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
        if same_session:
            out["cands"] = grvrec.get("cands", {})
        out["cands_grv"] = grvrec.get("cands", {})
        out["gate_p"] = gp_all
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
            if det in DETS and base(arm) in ("P4_gfpgan", "P4_codeformer"):
                out["dets"][k] = v
    if e1:
        add_e1(out, e1)
    return out


def tau_of(key: str, taus: dict, taus_e2: dict, models: dict) -> float:
    """Operating threshold of an arm: verified arms their own (19b), E2 arms the fine-tuned
    detector's (18c), every other arm the pretrained detector's (16)."""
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


def point_table(records: dict, cond: str, tau) -> pd.DataFrame:
    """Like testanalysis.point_table, with an operating threshold per arm (tau(key))."""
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
    return pd.DataFrame(rows.values())


def hallucination(recs: dict, gts: dict, ids: list, cond: str, arms: list, tau, taus: dict) -> dict:
    """(pre, arm, det) -> (hits, background candidates) per image, ids order (10.10 C, G5):
    background P3 candidates (IoU < 0.3 to every face) with s_U < tau_P1 whose best matching
    detection (IoU >= 0.5) in the arm scores >= the arm's operating threshold."""
    out = {}
    pres = ("", "LL_") if "lowlight" in cond else ("",)
    for pre in pres:
        for det in DETS:
            for arm in arms:
                key = f"{pre}{arm}|{det}"
                t = tau(key)
                hits, nbg = np.zeros(len(ids)), np.zeros(len(ids))
                ok = False
                for j, iid in enumerate(ids):
                    rec = recs[iid]
                    c = A.arr(rec.get("cands_grv", rec.get("cands", {})).get(pre + det))
                    if key not in rec["dets"]:
                        continue
                    ok = True
                    if not len(c):
                        continue
                    fx, fy = A.p1_to_orig(rec, cond)
                    co = c.copy()
                    co[:, [0, 2]] *= fx
                    co[:, [1, 3]] *= fy
                    kind = A.candidate_kind(co, *gts[iid])
                    sel = (kind == "bg") & (c[:, 4] < taus[det])
                    if not sel.any():
                        continue
                    s_r = A.best_score(co[sel], A.arr(rec["dets"][key]))
                    hits[j], nbg[j] = float((s_r >= t).sum()), float(sel.sum())
                if ok:
                    out[(cond, pre, arm, det)] = (hits, nbg)
    return out


def h_table(hal: dict, W: np.ndarray) -> pd.DataFrame:
    """H (§10.5, arm's own operating threshold) with a bootstrap CI per (cond, pre, arm, det)."""
    rows = []
    ones = np.ones((1, W.shape[1]))
    for (cond, pre, arm, det), (hits, nbg) in hal.items():
        hb = S.weighted_ratio(hits, nbg, W)
        lo, hi = np.nanpercentile(hb, [2.5, 97.5]) if np.isfinite(hb).any() else (np.nan, np.nan)
        rows.append({"cond": cond, "pre": pre or "none", "arm": arm, "det": det,
                     "H": S.weighted_ratio(hits, nbg, ones)[0], "H_lo": lo, "H_hi": hi, "n_bg": float(nbg.sum())})
    return pd.DataFrame(rows)


def h_diff(hal: dict, W: np.ndarray, cond: str, pre: str, a: str, b: str, det: str) -> dict | None:
    """H(b) - H(a) with bootstrap CI."""
    ha, hb = hal.get((cond, pre, a, det)), hal.get((cond, pre, b, det))
    if ha is None or hb is None:
        return None
    ones = np.ones((1, W.shape[1]))
    return S.summarize(S.weighted_ratio(*hb, ones)[0] - S.weighted_ratio(*ha, ones)[0],
                       S.weighted_ratio(*hb, W) - S.weighted_ratio(*ha, W), margin=0.0)


def fp_diff(records: dict, W: np.ndarray, a: str, b: str, tau) -> dict | None:
    """FP/image(b) - FP/image(a), each at its own operating threshold."""
    if (a, "all") not in records or (b, "all") not in records:
        return None
    _, fa, _ = S.per_image_counts(records[(a, "all")], tau(a))
    _, fb, _ = S.per_image_counts(records[(b, "all")], tau(b))
    n = np.ones(len(fa))
    return S.summarize(float(fb.mean() - fa.mean()), S.weighted_ratio(fb, n, W) - S.weighted_ratio(fa, n, W), margin=0.0)


def ratio_ci(cache: dict, num: tuple, den: tuple) -> tuple[float, float, float]:
    """share = (AP(num[1]) - AP(num[0])) / (AP(den[1]) - AP(den[0])) with a percentile CI."""
    (pa, ba), (pb, bb) = cache[(num[0], "all")], cache[(num[1], "all")]
    (pc, bc), (pd_, bd) = cache[(den[0], "all")], cache[(den[1], "all")]
    with np.errstate(invalid="ignore", divide="ignore"):
        sb = (bb - ba) / (bd - bc)
    sb = sb[np.isfinite(sb)]
    lo, hi = np.percentile(sb, [2.5, 97.5]) if len(sb) else (np.nan, np.nan)
    return (pb - pa) / (pd_ - pc), float(lo), float(hi)


def g_tables(caches: dict, recs_by_cond: dict, hals: dict, W: np.ndarray, tau, alpha: float = 0.05) -> dict:
    """G1-G5 tables for one test set (DECISIONS 10.10 C). caches[cond] = boot cache;
    recs_by_cond[cond] = records (key, part) -> ImageRecords; hals[cond] = hallucination dict."""
    rows = {"G1": [], "G2": [], "G4": []}
    g3, g5 = [], []
    for cond, c in caches.items():
        for det in DETS:
            for r in RESTORERS:
                grv_k, p3, p3o = f"GRV_{r}|{det}", f"P3_{r}|{det}", f"P3o_{r}|{det}"
                p1s, p1, vp1 = f"P1s|{det}", f"P1|{det}", f"VP1|{det}"
                base = {"cond": cond, "det": det, "restorer": r}
                for fam, ref in (("G1", p3), ("G2", p1s), ("G4", vp1)):
                    d = T.diff(c, ref, grv_k)
                    if d is not None:
                        rows[fam].append({**base, "family": fam, "ref": A.split_key(ref)[0], "arm": f"GRV_{r}",
                                          "part": "all", **d})
                gap = T.diff(c, p1, p3o)
                if gap is not None and (grv_k, "all") in c and (p1s, "all") in c:
                    row = {**base, "gap": gap["diff"], "gap_lo": gap["lo"], "applicable": bool(gap["lo"] > S.MARGIN)}
                    if row["applicable"]:
                        sh, lo, hi = ratio_ci(c, (p1s, grv_k), (p1, p3o))
                        row.update(share=sh, share_lo=lo, share_hi=hi, recovers_half=bool(sh >= 0.5))
                    g3.append(row)
                dh = h_diff(hals.get(cond, {}), W, cond, "", f"P3_{r}", f"GRV_{r}", det)
                df = fp_diff(recs_by_cond.get(cond, {}), W, p3, grv_k, tau)
                if dh is not None and df is not None:
                    g5.append({**base, "dH": dh["diff"], "dH_lo": dh["lo"], "dH_hi": dh["hi"],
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
        out["G4_applicable"] = g4.iloc[0:0] if len(g4) else pd.DataFrame()
    out["G5"] = pd.DataFrame(g5)
    return out


def g_verdicts(g: dict) -> pd.DataFrame:
    """One line per hypothesis with the committed decision rule."""
    rows = []
    g1 = g["G1"]
    if len(g1):
        rows.append({"hypothesis": "G1 GRV better than P3", "cells": len(g1), "sig_harm": int(g1.sig_harm.sum()),
                     "sig_help": int(g1.sig_help.sum()),
                     "supported": bool(g1.sig_harm.sum() == 0 and g1.sig_help.sum() >= len(g1) / 2)})
    g2 = g["G2"]
    if len(g2):
        per = g2.groupby(["det", "restorer"]).sig_harm.sum()
        ok = int((per <= 2).sum())
        rows.append({"hypothesis": "G2 GRV safe vs P1", "cells": len(g2), "pairs_ok": f"{ok} of {len(per)}",
                     "sig_harm": int(g2.sig_harm.sum()), "sig_help": int(g2.sig_help.sum()), "supported": bool(ok >= 5)})
    g3 = g["G3"]
    if len(g3):
        app = g3[g3.applicable]
        n = int(len(app))
        k = int(app.recovers_half.sum()) if n else 0
        rows.append({"hypothesis": "G3 recovers >= 50% of the oracle gap", "cells": len(g3), "applicable": n,
                     "recovers_half": k, "supported": bool(n > 0 and k > n / 2)})
    g4 = g["G4_applicable"]
    n4 = int(len(g4))
    if len(g3):
        rows.append({"hypothesis": "G4 GRV better than gate-only (applicable cells)", "applicable": n4,
                     "help": int((g4.verdict == "help").sum()) if n4 else 0,
                     "supported": bool(n4 > 0 and (g4.verdict == "help").sum() > n4 / 2)})
    g5 = g["G5"]
    if len(g5):
        rows.append({"hypothesis": "G5 fewer invented faces than P3", "cells": len(g5), "fewer": int(g5.fewer.sum()),
                     "supported": bool(g5.fewer.sum() > len(g5) / 2)})
    return pd.DataFrame(rows)


def f_table(records_by_cond: dict, hal: dict, W: np.ndarray, taus: dict) -> pd.DataFrame:
    """§10.9 F: the §10.8 H7 rule applied to P3e (recall share vs always-restore, ΔH vs P3)."""
    return T.h7_table(records_by_cond, hal, W, taus, gated="P3e_")


def timing(recs: dict, cond: str) -> pd.DataFrame:
    """Median ms per image: P1, P3 (main run) and P3e = GRV (GRV run; gate and verify are not in the logs:
    the gate is a 32 x 32 CNN on the candidates and verify a 4-input logistic regression)."""
    rows = []
    ms = [r["ms"] for r in recs.values()]
    def med(parts):
        v = [sum(m.get(p, np.nan) for p in parts) for m in ms]
        return float(np.nanmedian(v)) if v else np.nan
    for det in DETS:
        rows.append({"cond": cond, "det": det, "arm": "P1", "ms": med(["bicubic", f"P1|{det}"])})
        for r in RESTORERS:
            rows.append({"cond": cond, "det": det, "arm": f"P3_{r}",
                         "ms": med(["bicubic", f"P1|{det}", f"P3_{r}|restore|{det}", f"P3_{r}|{det}"])})
            rows.append({"cond": cond, "det": det, "arm": f"P3e/GRV_{r}",
                         "ms": med(["grv|bicubic", f"grv|P1|{det}", f"grv|P3e_{r}|restore|{det}", f"grv|P3e_{r}|{det}"])})
    return pd.DataFrame(rows)
