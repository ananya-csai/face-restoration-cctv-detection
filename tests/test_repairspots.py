import numpy as np
import pandas as pd

from frcd import repairspots as R
from frcd import testanalysis as T


def test_counts_of_one_image():
    face, bg = [10, 10, 30, 30], [100, 100, 130, 130]
    d = "scrfd_10g"
    rec = {"image_id": "a", "params": {"cond": "real_s2"}, "ms": {}, "cands": {d: [[*(2 * np.array(face)), .9], [*(2 * np.array(bg)), .1]]},
           "gate_p": {d: [.95, .9]}, "gated_n": {f"P3e_{r}|{d}": 2 for r in ("gfpgan", "codeformer_0.5")},
           "dets": {f"{a}|{d}": [[*face, .9], [*bg, .1]] for a in ("P1", "P3e_gfpgan", "P3e_codeformer_0.5")}}
    m = {"mean": [0] * 4, "scale": [1] * 4, "coef": [1, 0, 0, 0], "intercept": 0}
    cuts = {"gate": {d: .5}, "gate_m": {d: .93}, "score": {d: .05}, "reported": {d: .23}}
    import frcd.grvanalysis as G
    old, G.merge = G.merge, lambda *a, **k: {"dets": {f"{x}|{d}": rec["dets"][f"P1|{d}"] for x in R.OUT_ARMS}}
    try:
        r = R.image_row(rec, (np.array([face], float), np.array([False])), "real_s2", cuts, {"m": m}, lambda k: .23)[("", d)]
    finally:
        G.merge = old
    assert (r["all_face"], r["all_bg"], r["gate_bg"], r["score_bg"], r["reported_bg"], r["gate_m_bg"], r["bg_low"]) == (1, 1, 1, 1, 0, 0, 1)
    assert r["reported_cov"] == r["n_gt"] == 1 and r["P1s_tp"] == 1 and r["GRV_gfpgan_new"] == r["GRV_gfpgan_lost"] == 0


def test_verdict_needs_two_detectors_on_both_sets():
    def s(a, b):
        return pd.DataFrame([{"data": k, "pre": "none", "det": d, "same90": i < a[j], "same_reported": i < b[j]}
                             for j, k in enumerate(("test-A", "test-B")) for i, d in enumerate(T.DETS)])
    assert R.verdict(s((3, 2), (2, 2)))[0].startswith("THE GATE EARNS")
    assert R.verdict(s((3, 1), (2, 2)))[0].startswith("PARTLY")
    assert R.verdict(s((1, 3), (0, 3)))[0].startswith("A SIMPLE SCORE RULE")


def test_frozen_cutoffs_are_complete():
    f = R.frozen()
    assert set(f) == {"gate", "reported", "score", "gate_m"} and all(set(v) == set(T.DETS) for v in f.values())
