"""Parts of notebook 17a that need the detection logs, not only the result tables (DECISIONS 10.13, 10.14):

  walk-level intervals for ChokePoint   the correction of 10.13 (16b / 16c / 18e resampled single frames)
  precision-recall curves               drawn from the logs; the area under each curve must equal the AP50 table
  face-height distributions             from the annotations

Nothing here changes a point estimate: each function checks its point values against 16c's tables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as A
from . import evaluate as E
from . import grvanalysis as G
from . import stats as S
from . import study
from . import testanalysis as T

RESTORED = ("P3_gfpgan", "P3_codeformer_0.5", "P3o_gfpgan", "P3o_codeformer_0.5", "P3e_gfpgan", "P3e_codeformer_0.5",
            "GRV_gfpgan", "GRV_codeformer_0.5")
CHOKE = (("ChokePoint s2", "real_s2", {"main": "chokepoint_test", "grv": "chokepoint_test_grv", "e2": "chokepoint_test_e2", "p4": "chokepoint_test_p4"}),
         ("ChokePoint x4", "real_down4_s4", {"main": "chokepoint_test_x4", "grv": "chokepoint_test_grv", "e2": "chokepoint_test_e2", "p4": "chokepoint_test_x4"}),
         ("ChokePoint x8", "real_down8_s4", {"main": "chokepoint_test_x8", "e2": "chokepoint_test_x8_e2", "p4": "chokepoint_test_x8"}))
TOOLS = (("P4_gfpgan", "GRV_gfpgan"), ("P4_codeformer", "GRV_codeformer_0.5"), ("P2", "GRV_gfpgan"), ("P2", "GRV_codeformer_0.5"))
G1 = (("P3_gfpgan", "GRV_gfpgan"), ("P3_codeformer_0.5", "GRV_codeformer_0.5"))


# ------------------------------------------------------------------ walk-level bootstrap (10.13)
def clusters(gt: pd.DataFrame, ids: list, max_gap: int = 15) -> np.ndarray:
    """Cluster number of every image in `ids`: its person walk (`pass`), or for face-free frames a run of frames of the
    same sequence at most `max_gap` apart."""
    g = gt.assign(image_id=gt.image.str.rsplit(".", n=1).str[0]).set_index("image_id").loc[ids]
    lab = {}
    for i, r in g[g["pass"].notna()].iterrows():
        lab[i] = f"walk {r['pass']}"
    e = g[g["pass"].isna()]
    if (e.kind != "empty").any():
        raise ValueError("a frame with a person has no walk label")
    for u, d in e.groupby("unit"):
        k, last = 0, None
        for i in sorted(d.index, key=lambda x: int(x.rsplit("_", 1)[1])):
            n = int(i.rsplit("_", 1)[1])
            if last is not None and n - last > max_gap:
                k += 1
            lab[i] = f"empty {u} {k}"
            last = n
    names = {n: j for j, n in enumerate(sorted(set(lab.values())))}
    return np.array([names[lab[i]] for i in ids])


def cluster_weights(labels: np.ndarray, n_boot: int = S.N_BOOT, seed: int = S.SEED) -> np.ndarray:
    """(n_boot, n_images) multiplicities when whole clusters are drawn with replacement. With one image per cluster
    this is `stats.resample_weights`."""
    k = int(labels.max()) + 1
    return S.resample_weights(k, n_boot, seed)[:, labels]


def _read(outd, tags: dict, cond: str, ids: list) -> dict:
    L = {}
    for k, tag in tags.items():
        d = study.read_condition(outd, tag, cond)
        miss = [i for i in ids if i not in d]
        if miss:
            raise AssertionError(f"{tag} {cond}: {len(miss)} of {len(ids)} images missing")
        L[k] = d
    return L


def merged(outd, tags: dict, cond: str, ids: list, models: dict) -> dict:
    """16c's merge of the logs of one ChokePoint size (without the E1 arms)."""
    L = _read(outd, tags, cond, ids)
    g = L.get("grv", L["main"])
    M = {}
    for i in ids:
        m = G.merge(L["main"][i], g[i], L["e2"][i], cond, models, p4=L["p4"][i])
        if "grv" not in tags:                       # x8: the fine-tuned detectors' gated runs are in the E2 job
            m["dets"].update({k: v for k, v in G.merge(None, L["e2"][i], None, cond, models)["dets"].items()
                              if G.base(A.split_key(k)[0]).startswith("E2")})
        M[i] = m
    return M


def walk_tables(M: dict, gt: dict, ids: list, cond: str, W: np.ndarray, tau, taus: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(AP50 comparisons, invented-face rates) of one ChokePoint size with the resamples W, by 16c's functions."""
    r = G.condition_results(M, gt, ids, cond, W, tau, taus, RESTORED, ())
    c = G.comparisons({cond: r["C"]}, True)
    x = T.comparisons(r["C"], cond, [("P0", "P1"), ("P1", "E2")] + [("P1", a) for a in T.R_ARMS + G.P4_ARMS] + list(TOOLS) + list(G1), family="real-desc")
    c = pd.concat([c, pd.DataFrame(x)], ignore_index=True)
    c = c[c.part == "all"].drop_duplicates(["det", "ref", "arm"]).reset_index(drop=True)
    return c, G.h_table(r["HAL"], W)


def reference(D: dict, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """16c's frame-level rows of one ChokePoint size: AP50 differences (its G1 rows are kept in another table) and invented-face rates."""
    c, g, h = D["real_comparisons"], D["real_G_descriptive"], D["real_hallucination"]
    k = ["det", "ref", "arm", "diff", "lo", "hi", "verdict", "part"]
    g = g[(g.data == name) & (g.table == "G1")].assign(part="all")
    return pd.concat([c[c.data == name][k], g[k]], ignore_index=True), h[h.data == name]


def against_16c(c: pd.DataFrame, h: pd.DataFrame, ref_c: pd.DataFrame, ref_h: pd.DataFrame, tol: float = 1e-9) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Joins the walk-level rows with 16c's frame-level rows; stops if a point estimate differs. Comparisons that 16c
    did not make (GRV against the tools, 10.14) are left out here."""
    k = ["det", "ref", "arm"]
    a = ref_c[ref_c.part == "all"].drop_duplicates(k)
    m = c[k + ["diff", "lo", "hi", "p", "verdict"]].merge(a[k + ["diff", "lo", "hi", "verdict"]], on=k, suffixes=("", "_frame"), validate="1:1")
    kh = ["pre", "arm", "det"]
    n = h[kh + ["H", "H_lo", "H_hi", "n_bg"]].merge(ref_h[kh + ["H", "H_lo", "H_hi", "n_bg"]], on=kh, suffixes=("", "_frame"), validate="1:1")
    if not len(m) or not len(n):
        raise AssertionError("no common rows with 16c")
    worst = max((m["diff"] - m.diff_frame).abs().max(), (n.H - n.H_frame).abs().max(), (n.n_bg - n.n_bg_frame).abs().max())
    if worst > tol:
        raise AssertionError(f"point estimates differ from 16c by {worst:.2e}")
    m["changed"] = m.verdict != m.verdict_frame
    return m, n, float(worst)


# ------------------------------------------------------------------ precision-recall curves
def stream(outd, tag: str, cond: str, keep) -> dict:
    """{image_id: keep(record)} reading line by line, so that a 650 MB log fits in a small memory; last record wins."""
    out = {}
    for p in sorted((Path(outd) / tag / cond).glob("shard*.jsonl")):
        with open(p) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue                                   # a half-written last line
                out[r["image_id"]] = keep(r)
    return out


CURVES = ("P1", "P3_gfpgan", "GRV_gfpgan", "P3o_gfpgan")


def curve_records(outd, tag_main: str, tag_grv: str, cond: str, ids: list, gts: dict, models: dict, dets=T.DETS) -> dict:
    """{(arm, det): [ImageRecord]} for the curves; GRV is re-scored as in 16c."""
    main = stream(outd, tag_main, cond, lambda r: {k: A.arr(r["dets"][k]) for a in ("P1", "P3_gfpgan", "P3o_gfpgan") for k in (f"{a}|{d}" for d in dets) if k in r["dets"]})

    def grv(r):
        m = G.merge(None, r, None, cond, models)["dets"]
        return {f"GRV_gfpgan|{d}": A.arr(m[f"GRV_gfpgan|{d}"]) for d in dets if f"GRV_gfpgan|{d}" in m}
    g = stream(outd, tag_grv, cond, grv)
    out = {}
    for d in dets:
        for a in CURVES:
            src = g if a.startswith("GRV") else main
            miss = [i for i in ids if i not in src or f"{a}|{d}" not in src[i]]
            if miss:
                raise AssertionError(f"{a}|{d} {cond}: {len(miss)} images missing")
            out[(a, d)] = [E.match_image(src[i][f"{a}|{d}"], *gts[i]) for i in ids]
    return out


def curves(records: dict, table: pd.DataFrame, taus: dict, tol: float = 1e-9) -> tuple[dict, float]:
    """{(arm, det): dict(recall, precision, ap, point)}: precision envelope as used for AP, and the operating point.
    `table`: 16c metrics rows of this condition; AP, recall and precision of every curve must equal it."""
    ref = table.set_index(["arm", "det"])
    out, worst = {}, 0.0
    for (a, d), rec in records.items():
        s, r, p, _, _ = E._pr_from_records(rec)
        ap = E.average_precision(rec)
        env = np.maximum.accumulate(p[::-1])[::-1]
        step = max(1, len(r) // 4000)                          # enough points for print
        idx = np.unique(np.r_[0:len(r):step, len(r) - 1])
        op = E.operating_point(rec, taus[(a, d)])
        worst = max(worst, abs(ap - ref.ap50[a, d]), abs(op["recall"] - ref.recall[a, d]), abs(op["precision"] - ref.precision[a, d]))
        out[(a, d)] = {"recall": r[idx], "precision": env[idx], "ap": ap, "op": (op["recall"], op["precision"])}
    if worst > tol:
        raise AssertionError(f"curves differ from the table of 16c by {worst:.2e}")
    return out, worst


# ------------------------------------------------------------------ face heights
def heights_of(gts: dict, ids: list, scale: float = 1.0) -> np.ndarray:
    """Heights of all scored faces, divided by the resolution loss."""
    h = [np.asarray(gts[i][0], float).reshape(-1, 4)[~np.asarray(gts[i][1], bool)] for i in ids]
    h = np.concatenate(h) if h else np.zeros((0, 4))
    return (h[:, 3] - h[:, 1]) / scale


# ------------------------------------------------------------------ GRV against the other whole pipelines (10.14)
def against_tools(cache_dir, conds, table: pd.DataFrame, tol: float = 1e-9) -> pd.DataFrame:
    """GRV_r - P4_r and GRV_r - P2 for every condition and detector, from the bootstrap values that 16c saved
    (`final/cache/testA_<cond>.pkl`). Differences must equal those of the AP50 table."""
    import pickle
    ap = table.set_index(["cond", "arm", "det"]).ap50
    rows = []
    for c in conds:
        C = pickle.loads((Path(cache_dir) / f"testA_{c}.pkl").read_bytes())["res"]["C"]
        for r, tool in (("gfpgan", "P4_gfpgan"), ("codeformer_0.5", "P4_codeformer")):
            for ref in (tool, "P2"):
                for x in T.comparisons(C, c, [(ref, f"GRV_{r}")], family="GRV-tools-desc"):
                    rows.append({**x, "restorer": r})
    t = pd.DataFrame(rows)
    if len(t) != len(conds) * 12:
        raise AssertionError(f"{len(t)} rows, expected {len(conds) * 12}")
    worst = max(abs(x["diff"] - (ap[x["cond"], x["arm"], x["det"]] - ap[x["cond"], x["ref"], x["det"]])) for x in rows)
    if worst > tol:
        raise AssertionError(f"differences do not equal the AP50 table ({worst:.2e})")
    return t


def cached(path) -> dict:
    import pickle
    return pickle.loads(Path(path).read_bytes())["res"]


def dark_against_p2(cache_file, table: pd.DataFrame, tol: float = 1e-9) -> pd.DataFrame:
    """GRV_r - P2 on DARK FACE (the tools' own runs are incomplete there), from 16c's saved bootstrap values."""
    ap = table[table.data == "DARK FACE"].set_index(["arm", "det"]).ap50
    C = cached(cache_file)["all"]["C"]
    t = pd.DataFrame(T.comparisons(C, "real_lowlight_s2", TOOLS[2:], family="GRV-tools-desc"))
    worst = max(abs(x["diff"] - (ap[x["arm"], x["det"]] - ap["P2", x["det"]])) for x in t.to_dict("records"))
    if len(t) != 6 or worst > tol:
        raise AssertionError(f"{len(t)} rows, difference to the AP50 table {worst:.2e}")
    return t


OVERVIEW = ("P0", "P2", "P4_gfpgan", "P4_codeformer", "P3_gfpgan", "P3_codeformer_0.5", "GRV_gfpgan", "GRV_codeformer_0.5", "VP1",
            "P3o_gfpgan", "P3o_codeformer_0.5", "E2")


def mean_changes(cache_dir, conds, table: pd.DataFrame, arms=OVERVIEW, tol: float = 1e-9) -> pd.DataFrame:
    """Mean change of AP50 against bicubic over all conditions, and without the two low-light conditions, with a 95% CI.
    All conditions use the same 600 images and the same resamples, so averaging the saved bootstrap values per resample gives
    the interval of the mean."""
    diff, boot = {}, {}
    for c in conds:
        C = cached(Path(cache_dir) / f"testA_{c}.pkl")["C"]
        for d in T.DETS:
            p1, b1 = C[(f"P1|{d}", "all")]
            for a in arms:
                if (f"{a}|{d}", "all") in C:
                    p, b = C[(f"{a}|{d}", "all")]
                    diff[a, d, c], boot[a, d, c] = p - p1, np.asarray(b) - np.asarray(b1)
    ap = table.set_index(["cond", "arm", "det"]).ap50
    rows, worst = [], 0.0
    for a in arms:
        for d in T.DETS:
            if (a, d, conds[0]) not in diff:
                continue
            for name, cs in (("all", conds), ("no low light", [c for c in conds if "lowlight" not in c])):
                v = float(np.mean([diff[a, d, c] for c in cs]))
                lo, hi = np.percentile(np.mean([boot[a, d, c] for c in cs], axis=0), [2.5, 97.5])
                worst = max(worst, abs(v - float(np.mean([ap[c, a, d] - ap[c, "P1", d] for c in cs]))))
                rows.append({"arm": a, "det": d, "conditions": name, "n": len(cs), "diff": v, "lo": float(lo), "hi": float(hi)})
    if worst > tol:
        raise AssertionError(f"means do not equal the AP50 table ({worst:.2e})")
    return pd.DataFrame(rows)


def levels(cache_file, part: str, arms) -> pd.DataFrame:
    """AP50 with its 95% CI from 16c's saved bootstrap values."""
    C = cached(cache_file)[part]["C"]
    out = []
    for a in arms:
        for d in T.DETS:
            if (f"{a}|{d}", "all") in C:
                p, b = C[(f"{a}|{d}", "all")]
                lo, hi = np.percentile(b, [2.5, 97.5])
                out.append({"arm": a, "det": d, "ap50": float(p), "lo": float(lo), "hi": float(hi)})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ annotations without the image archives
def darkface_gt(zip_path, ids: list) -> dict:
    """{image_id: (boxes, ignore)} read from the label files inside the DARK FACE archive (the 6,000 images stay packed)."""
    import tempfile
    import zipfile
    from .datasets import load_darkface_label
    want = {i.split("_", 1)[1]: i for i in ids}
    out = {}
    with zipfile.ZipFile(zip_path) as z, tempfile.TemporaryDirectory() as tmp:
        for n in z.namelist():
            p = Path(n)
            if p.suffix == ".txt" and p.stem in want and "__MACOSX" not in n:
                f = Path(tmp) / f"{p.stem}.txt"
                f.write_bytes(z.read(n))
                b = load_darkface_label(f)
                out[want[p.stem]] = (b, np.zeros(len(b), bool))
    miss = [i for i in ids if i not in out]
    if miss:
        raise AssertionError(f"DARK FACE labels missing for {len(miss)} images, e.g. {miss[:3]}")
    return out
