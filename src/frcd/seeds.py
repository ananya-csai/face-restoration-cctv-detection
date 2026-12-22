"""More training seeds for the fine-tuned YOLO5Face (DECISIONS 10.11), notebook 18e.

Compares the fine-tuned detector of every seed with the pretrained one on the P1 input, from the run logs.
The logs of notebooks 12, 13, 19c and 21 hold many pipelines; only the needed ones are kept while reading,
so this runs on a free Colab machine (about 12 GB of memory)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as A
from . import evaluate as E
from . import stats as S

DET = "yolo5face_m"
FIRST_SEED = 2                      # the repo's own seed, used by the first run (18b)
NEED_HELP, ALPHA = 7, 0.05          # wording rule of 10.11

# test set -> (label, [(conditions key, pretrained log tag, first-run log tag)])
REAL = {"ChokePoint s2": ("real_s2", "chokepoint_test", "chokepoint_test_e2"),
        "ChokePoint x4": ("real_down4_s4", "chokepoint_test_x4", "chokepoint_test_e2"),
        "ChokePoint x8": ("real_down8_s4", "chokepoint_test_x8", "chokepoint_test_x8_e2"),
        "DARK FACE": ("real_lowlight_s2", "darkface_test", "darkface_test_e2")}


def det_name(seed: int) -> str:
    return f"{DET}_e2s{seed}"


def read_dets(out_dir, tag: str, cond: str, keep: dict) -> dict:
    """{image_id: {new name: detections}} for the pipelines in `keep` (log key -> new name); last record wins.
    Read line by line, everything else is dropped at once."""
    out = {}
    for p in sorted((Path(out_dir) / tag / cond).glob("shard*.jsonl")):
        with open(p) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    out[r["image_id"]] = {new: r["dets"][k] for k, new in keep.items() if k in r["dets"]}
                except (json.JSONDecodeError, KeyError):
                    continue                    # a half-written line after a disconnect
    return out


def load(out_dir, cond: str, tag_pre: str, tag_first: str, tag_seed: dict, ids: list) -> dict:
    """{image_id: {'dets': {'P1': .., 'E2 seed 2': .., 'E2 seed 3': .., 'LL_P1': ..}}}; stops if anything is missing.
    tag_seed: {seed: log tag}."""
    pres = ("", "LL_") if "lowlight" in cond else ("",)
    parts = [(tag_pre, {f"{p}P1|{DET}": f"{p}P1" for p in pres}),
             (tag_first, {f"{p}P1|{DET}_e2": f"{p}E2 seed {FIRST_SEED}" for p in pres})]
    parts += [(t, {f"{p}P1|{det_name(s)}": f"{p}E2 seed {s}" for p in pres}) for s, t in tag_seed.items()]
    recs = {i: {"dets": {}} for i in ids}
    for tag, keep in parts:
        d = read_dets(out_dir, tag, cond, keep)
        for i in ids:
            got = d.get(i, {})
            if set(got) != set(keep.values()):
                raise AssertionError(f"{tag} {cond}: image {i} is missing or incomplete")
            recs[i]["dets"].update(got)
    return recs


def compare(recs: dict, gts: dict, ids: list, cond: str, W: np.ndarray, taus: dict) -> pd.DataFrame:
    """One row per pipeline: AP50, recall and FP/image at its threshold, and AP50 minus the pretrained
    detector's on the same input (paired bootstrap). taus: pipeline name without LL_ -> threshold."""
    names = sorted(next(iter(recs.values()))["dets"])
    R = {n: A.image_records(recs, gts, ids, n) for n in names}
    B = {n: S.point_and_boot(r, W) for n, r in R.items()}
    rows = []
    for n in names:
        ll = n.startswith("LL_")
        ref = "LL_P1" if ll else "P1"
        op = E.operating_point(R[n], taus[n[3:] if ll else n])
        row = {"cond": cond, "pipeline": n, "ref": ref, "ap50": B[n][0], "recall": op["recall"], "fp_per_image": op["fp_per_image"]}
        if n != ref:
            row.update(S.summarize(B[n][0] - B[ref][0], B[n][1] - B[ref][1]))
        rows.append(row)
    return pd.DataFrame(rows)


def add_holm(t: pd.DataFrame) -> pd.DataFrame:
    """Holm over the conditions, per pipeline (one test set)."""
    t = t.copy()
    t["p_holm"] = np.nan
    for _, g in t[t["diff"].notna()].groupby("pipeline"):
        t.loc[g.index, "p_holm"] = S.holm(g.p.to_numpy())
    return t


def reference_check(t: pd.DataFrame, ref: pd.DataFrame, tol: float = 1e-6) -> float:
    """Largest difference between this code's first-seed rows and 16c's published E2 - P1 rows (diff, lo, hi)."""
    worst, n = 0.0, 0
    for a, b in (("P1", "E2"), ("LL_P1", "LL_E2")):
        r = ref[(ref.ref == a) & (ref.arm == b) & (ref.det == DET) & (ref.part == "all")].drop_duplicates("cond").set_index("cond")
        x = t[t.pipeline == f"{'LL_' if a.startswith('LL_') else ''}E2 seed {FIRST_SEED}"].set_index("cond")
        if set(r.index) != set(x.index):
            raise AssertionError(f"{b} - {a}: conditions differ from 16c: {sorted(set(r.index) ^ set(x.index))}")
        for c in ("diff", "lo", "hi"):
            if len(x):
                worst = max(worst, float((x[c] - r.loc[x.index, c]).abs().max())); n += len(x)
    if not n or worst > tol:
        raise AssertionError(f"first-seed rows do not reproduce 16c (largest difference {worst:.2e}, {n} numbers)")
    return worst


def wording(test_a: pd.DataFrame, test_b: pd.DataFrame, dark: pd.DataFrame, seeds: list) -> pd.DataFrame:
    """The 10.11 rule, one row per seed (the first run is shown too, but the rule is about the new seeds)."""
    rows = []
    for s in seeds:
        n = f"E2 seed {s}"
        row = {"seed": s, "new": s != FIRST_SEED}
        for lab, t in (("testA", test_a), ("testB", test_b)):
            g = t[t.pipeline == n]
            row[f"{lab}_help"] = int(((g.p_holm < ALPHA) & (g.verdict == "help")).sum())
            row[f"{lab}_harm"] = int(((g.p_holm < ALPHA) & (g.verdict == "harm")).sum())
            row[f"{lab}_mean_diff"] = float(g["diff"].mean())
        d = dark[dark.pipeline == n].iloc[0]
        row.update(darkface_diff=float(d["diff"]), darkface_lo=float(d.lo), darkface_hi=float(d.hi))
        row["synthetic_gain_holds"] = row["testA_help"] >= NEED_HELP and row["testB_help"] >= NEED_HELP
        row["real_loss_holds"] = bool(d.hi < 0)
        rows.append(row)
    return pd.DataFrame(rows)
