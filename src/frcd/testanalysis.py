"""Test-set analysis: point metrics, paired bootstrap comparisons and the H1-H7 tables
(DECISIONS §10.8). Works on the logs; no model is run. All comparisons on one image set use
the same resampling matrix W (images in sorted id order, identical across conditions)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import analysis as A
from . import evaluate as E
from . import stats as S

DETS = ("retinaface_r50", "scrfd_10g", "yolo5face_m")
R_ARMS = ("P2", "P3_gfpgan", "P3_codeformer_0.5")
P3_ARMS = ("P3_gfpgan", "P3_codeformer_0.5")
CORE = ("P0", "P1", "P2", "P3_gfpgan", "P3_codeformer_0.5", "P3o_gfpgan", "P3o_codeformer_0.5",
        "P3g_gfpgan", "P3g_codeformer_0.5")
BINS = tuple(E.SIZE_BINS)
HARD = ("s2_h264", "s2_lowlight", "s4_h264", "s4_lowlight")
EASY = ("s2_none", "s2_blur", "s2_motion", "s4_none", "s4_blur", "s4_motion")


# ------------------------------------------------------------------ records
def condition_records(recs: dict, gts: dict, ids: list[str], cond: str, keys, bins=BINS) -> dict:
    """(key, part) -> list[ImageRecord] in `ids` order; part 'all', 'ap75' or a size bin."""
    sc = A.size_scale(cond)
    out = {}
    for key in keys:
        if not all(key in recs[i]["dets"] for i in ids):
            continue
        out[(key, "all")] = A.image_records(recs, gts, ids, key)
        out[(key, "ap75")] = A.image_records(recs, gts, ids, key, 0.75)
        for b in bins:
            out[(key, b)] = A.image_records(recs, gts, ids, key, 0.5, E.SIZE_BINS[b], sc)
    return out


def boot_cache(records: dict, W: np.ndarray, parts=("all",) + BINS) -> dict:
    """(key, part) -> (point AP, bootstrap APs) for the parts that need CIs."""
    return {k: S.point_and_boot(r, W) for k, r in records.items() if k[1] in parts}


def point_table(records: dict, cond: str, taus: dict) -> pd.DataFrame:
    rows = {}
    for (key, part), r in records.items():
        arm, det = A.split_key(key)
        row = rows.setdefault(key, {"cond": cond, "arm": arm, "det": det, "n_images": len(r)})
        name = {"all": "ap50", "ap75": "ap75"}.get(part, f"ap50_{part}")
        row[name] = E.average_precision(r)
        if part == "all":
            row["n_pos"] = sum(x.n_pos for x in r)
            op = E.operating_point(r, taus[det])
            row.update(recall=op["recall"], precision=op["precision"], fp_per_image=op["fp_per_image"])
        elif part in E.SIZE_BINS:
            row[f"npos_{part}"] = sum(x.n_pos for x in r)
    return pd.DataFrame(rows.values())


def diff(cache: dict, a: str, b: str, part: str = "all") -> dict | None:
    """AP(b) - AP(a) with CI, p and verdict; None if either is missing."""
    if (a, part) not in cache or (b, part) not in cache:
        return None
    pa, ba = cache[(a, part)]
    pb, bb = cache[(b, part)]
    return S.summarize(pb - pa, bb - ba)


def comparisons(cache: dict, cond: str, pairs, parts=("all",), family: str = "") -> list[dict]:
    rows = []
    for det in DETS:
        for ref, arm in pairs:
            for part in parts:
                d = diff(cache, f"{ref}|{det}", f"{arm}|{det}", part)
                if d is not None:
                    rows.append({"family": family, "cond": cond, "det": det, "arm": arm, "ref": ref,
                                 "part": part, **d})
    return rows


def add_holm(df: pd.DataFrame, by=("family", "part", "ref")) -> pd.DataFrame:
    df = df.copy()
    df["p_holm"] = np.nan
    for _, g in df.groupby(list(by)):
        df.loc[g.index, "p_holm"] = S.holm(g.p.to_numpy())
    return df


# ------------------------------------------------------------------ hypotheses
def h1_verdict(h1: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Per arm x detector: in how many conditions is the gain Holm-significant and > margin."""
    h1 = h1.assign(sig_help=(h1.p_holm < alpha) & (h1.verdict == "help"))
    t = h1.groupby(["arm", "det"]).agg(conditions=("cond", "nunique"), helped=("sig_help", "sum")).reset_index()
    t["helps_everywhere"] = t.helped == t.conditions
    return t


def h2_table(caches: dict) -> pd.DataFrame:
    """share = ΔAP(P1-P0) / ΔAP(P2-P0) where the CI of ΔAP(P2-P0) is above 0."""
    rows = []
    for cond, cache in caches.items():
        for det in DETS:
            k0, k1, k2 = (f"{a}|{det}" for a in ("P0", "P1", "P2"))
            if not all((k, "all") in cache for k in (k0, k1, k2)):
                continue
            (p0, b0), (p1, b1), (p2, b2) = (cache[(k, "all")] for k in (k0, k1, k2))
            g2 = S.summarize(p2 - p0, b2 - b0)
            row = {"cond": cond, "det": det, "gain_P2": p2 - p0, "gain_P2_lo": g2["lo"], "gain_P1": p1 - p0}
            if g2["lo"] > 0:
                with np.errstate(invalid="ignore", divide="ignore"):
                    sb = (b1 - b0) / (b2 - b0)
                sb = sb[np.isfinite(sb)]
                lo, hi = np.percentile(sb, [2.5, 97.5])
                row.update(share=(p1 - p0) / (p2 - p0), share_lo=lo, share_hi=hi, applicable=True,
                           p1_captures_most=bool(lo >= 0.5))
            else:
                row.update(share=np.nan, share_lo=np.nan, share_hi=np.nan, applicable=False, p1_captures_most=np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def h4_table(caches: dict) -> pd.DataFrame:
    """mean ΔAP(R - P1) over compression/low-light minus over blur/downscale conditions."""
    rows = []
    for det in DETS:
        for arm in R_ARMS:
            def mean_gain(conds):
                pts, bts = [], []
                for c in conds:
                    d = (f"P1|{det}", "all"), (f"{arm}|{det}", "all")
                    if c in caches and all(x in caches[c] for x in d):
                        (pa, ba), (pb, bb) = caches[c][d[0]], caches[c][d[1]]
                        pts.append(pb - pa); bts.append(bb - ba)
                return (np.mean(pts), np.mean(bts, 0)) if pts else (np.nan, None)
            ph, bh = mean_gain(HARD)
            pe, be = mean_gain(EASY)
            if bh is None or be is None:
                continue
            s = S.summarize(ph - pe, bh - be)
            rows.append({"det": det, "arm": arm, "gain_hard": ph, "gain_easy": pe, **s,
                         "helps_less_when_hard": bool(s["hi"] < 0)})
    return pd.DataFrame(rows)


def per_image_hallucination(cand: pd.DataFrame, ids: list[str], taus: dict) -> dict:
    """(cond, pre, arm, det) -> (hits per image, background candidates per image), in ids order."""
    c = cand[cand.kind == "bg"].copy()
    c["tau"] = c.det.map(taus)
    c = c[c.s_u < c.tau]
    c["hit"] = (c.s_r >= c.tau).astype(float)
    out = {}
    index = pd.Index(ids)
    for key, g in c.groupby(["cond", "pre", "arm", "det"]):
        agg = g.groupby("image_id").hit.agg(["sum", "size"]).reindex(index, fill_value=0)
        out[key] = (agg["sum"].to_numpy(float), agg["size"].to_numpy(float))
    return out


def h5_table(hal: dict, W: np.ndarray, records_by_cond: dict, taus: dict) -> pd.DataFrame:
    """H of each P3-type arm with CI, and ΔFP/image (arm - P1) at the operating threshold."""
    rows = []
    ones = np.ones((1, W.shape[1]))
    for (cond, pre, arm, det), (hits, nbg) in hal.items():
        h_pt = S.weighted_ratio(hits, nbg, ones)[0]
        hb = S.weighted_ratio(hits, nbg, W)
        lo, hi = np.nanpercentile(hb, [2.5, 97.5]) if np.isfinite(hb).any() else (np.nan, np.nan)
        row = {"cond": cond, "pre": pre or "none", "arm": arm, "det": det, "H": h_pt, "H_lo": lo, "H_hi": hi,
               "n_bg": float(nbg.sum())}
        recs = records_by_cond.get(cond, {})
        k1, ka = (f"{pre}P1|{det}", "all"), (f"{pre}{arm}|{det}", "all")
        if k1 in recs and ka in recs:
            _, f1, _ = S.per_image_counts(recs[k1], taus[det])
            _, fa, _ = S.per_image_counts(recs[ka], taus[det])
            n = np.ones(len(f1))
            d = S.weighted_ratio(fa, n, W) - S.weighted_ratio(f1, n, W)
            s = S.summarize(float(fa.mean() - f1.mean()), d, margin=0.0)
            row.update(dfp=s["diff"], dfp_lo=s["lo"], dfp_hi=s["hi"])
        rows.append(row)
    return pd.DataFrame(rows)


def h5_trend(hal: dict, W: np.ndarray) -> pd.DataFrame:
    """Paired CIs of H(w=0.2) - H(0.5) and H(0.5) - H(0.8) (CodeFormer, same images)."""
    rows = []
    keys = {(c, p, d) for (c, p, a, d) in hal}
    for cond, pre, det in sorted(keys):
        arms = {w: hal.get((cond, pre, f"P3_codeformer_{w}", det)) for w in ("0.2", "0.5", "0.8")}
        if any(v is None for v in arms.values()):
            continue
        hb = {w: S.weighted_ratio(*arms[w], W) for w in arms}
        hp = {w: S.weighted_ratio(*arms[w], np.ones((1, W.shape[1])))[0] for w in arms}
        a = S.summarize(hp["0.2"] - hp["0.5"], hb["0.2"] - hb["0.5"], margin=0.0)
        b = S.summarize(hp["0.5"] - hp["0.8"], hb["0.5"] - hb["0.8"], margin=0.0)
        rows.append({"cond": cond, "pre": pre or "none", "det": det, "H_0.2": hp["0.2"], "H_0.5": hp["0.5"], "H_0.8": hp["0.8"],
                     "d02_05": a["diff"], "d02_05_lo": a["lo"], "d05_08": b["diff"], "d05_08_lo": b["lo"],
                     "monotonic": bool(a["lo"] > 0 and b["lo"] > 0)})
    return pd.DataFrame(rows)


def h7_table(records_by_cond: dict, hal: dict, W: np.ndarray, taus: dict, gated: str = "P3g_") -> pd.DataFrame:
    """Recall share of the gated arm and ΔH vs always-restore, per restorer x cond x det."""
    rows = []
    ones = np.ones((1, W.shape[1]))
    for cond, recs in records_by_cond.items():
        for pre in ("", "LL_"):
            for det in DETS:
                for p3 in P3_ARMS:
                    pg = p3.replace("P3_", gated)
                    keys = [(f"{pre}{a}|{det}", "all") for a in ("P1", p3, pg)]
                    if not all(k in recs for k in keys):
                        continue
                    cnt = [S.per_image_counts(recs[k], taus[det]) for k in keys]
                    rb = [S.weighted_ratio(c[0], c[2], W) for c in cnt]
                    rp = [S.weighted_ratio(c[0], c[2], ones)[0] for c in cnt]
                    gain = S.summarize(rp[1] - rp[0], rb[1] - rb[0], margin=0.0)
                    row = {"cond": cond, "pre": pre or "none", "det": det, "restorer": p3[3:], "R_never": rp[0],
                           "R_always": rp[1], "R_gated": rp[2], "gain_always": gain["diff"],
                           "gain_always_lo": gain["lo"], "applicable": bool(gain["lo"] > 0)}
                    if row["applicable"]:
                        with np.errstate(invalid="ignore", divide="ignore"):
                            sb = (rb[2] - rb[0]) / (rb[1] - rb[0])
                        sb = sb[np.isfinite(sb)]
                        row.update(share=(rp[2] - rp[0]) / (rp[1] - rp[0]),
                                   share_lo=float(np.percentile(sb, 2.5)) if len(sb) else np.nan)
                    hg, ha = hal.get((cond, pre, pg, det)), hal.get((cond, pre, p3, det))
                    if hg is not None and ha is not None:
                        d = S.summarize(S.weighted_ratio(*hg, ones)[0] - S.weighted_ratio(*ha, ones)[0],
                                        S.weighted_ratio(*hg, W) - S.weighted_ratio(*ha, W), margin=0.0)
                        row.update(dH=d["diff"], dH_lo=d["lo"], dH_hi=d["hi"])
                    if row["applicable"] and "dH_hi" in row:
                        row["supported"] = bool(row["share_lo"] >= 0.8 and row["dH_hi"] < 0)
                    rows.append(row)
    return pd.DataFrame(rows)


def timing_table(recs: dict, cond: str) -> pd.DataFrame:
    """Median ms per image for each pipeline x detector (all steps the pipeline needs)."""
    rows = []
    ms = [r["ms"] for r in recs.values()]
    for det in DETS:
        def total(parts):
            v = [sum(m.get(p, np.nan) for p in parts) for m in ms]
            return float(np.nanmedian(v)) if len(v) else np.nan
        rows.append({"cond": cond, "det": det, "arm": "P0", "ms": total([f"P0|{det}"])})
        rows.append({"cond": cond, "det": det, "arm": "P1", "ms": total(["bicubic", f"P1|{det}"])})
        rows.append({"cond": cond, "det": det, "arm": "P2", "ms": total(["realesrgan", f"P2|{det}"])})
        for a in P3_ARMS + tuple(a.replace("P3_", "P3g_") for a in P3_ARMS):
            rows.append({"cond": cond, "det": det, "arm": a,
                         "ms": total(["bicubic", f"P1|{det}", f"{a}|restore|{det}", f"{a}|{det}"])})
    return pd.DataFrame(rows)
