import numpy as np
import pandas as pd

from frcd import grvanalysis as G

M1 = {"cols": ["f_score", "f_bicubic", "f_gate", "f_logh"], "mean": [0, 0, 0, 0], "std": [1, 1, 1, 1],
      "coef": [1.0, 1.0, 1.0, 0.0], "intercept": 0.0, "tau": 0.3}
MODELS = {"V-P1|retinaface_r50": {**M1, "cols": ["f_score", "f_gate", "f_logh"], "mean": [0, 0, 0], "std": [1, 1, 1],
                                  "coef": [1.0, 1.0, 0.0], "tau": 0.4},
          **{f"{n}|{r}|retinaface_r50": {**M1, "tau": 0.5} for n in ("GRV", "V-P3", "V-P3o") for r in G.RESTORERS},
          **{f"GRV|{r}|retinaface_r50_e2": {**M1, "tau": 0.6} for r in G.RESTORERS}}
TAUS = {"retinaface_r50": 0.1, "scrfd_10g": 0.2, "yolo5face_m": 0.15}
TAUS_E2 = {"retinaface_r50_e2": 0.27, "yolo5face_m_e2": 0.28}


def test_tau_of():
    t = lambda k: G.tau_of(k, TAUS, TAUS_E2, MODELS)  # noqa: E731
    assert t("P3_gfpgan|retinaface_r50") == 0.1 and t("LL_P1s|retinaface_r50") == 0.1
    assert t("E1P3e_gfpgan|retinaface_r50") == 0.1
    assert t("VP1|retinaface_r50") == 0.4 and t("LL_GRV_gfpgan|retinaface_r50") == 0.5
    assert t("VP3o_codeformer_0.5|retinaface_r50") == 0.5
    assert t("E2|retinaface_r50") == 0.27 and t("E2P3e_gfpgan|retinaface_r50") == 0.27
    assert t("E2GRV_gfpgan|retinaface_r50") == 0.6


def test_e1_filter_needs_a_real_match():
    d = np.array([[0, 0, 10, 10, .9], [50, 50, 60, 60, .8]])
    p1 = np.array([[0, 0, 10, 10, .03], [100, 100, 110, 110, .9]])
    assert len(G.e1_filter(d, p1, 0.02)) == 1          # the unmatched detection goes even at the lowest floor
    assert len(G.e1_filter(d, p1, 0.05)) == 0
    assert len(G.e1_filter(d, np.zeros((0, 5)), 0.02)) == 0
    assert G.e1_source_floor("LL_P3e_gfpgan", {"gfpgan|scrfd_10g": .2}, "scrfd_10g") == .2
    assert G.e1_source_floor("P4_codeformer", {"codeformer_0.5|scrfd_10g": .1}, "scrfd_10g") == .1
    assert G.e1_source_floor("P3o_gfpgan", {"gfpgan|scrfd_10g": .2}, "scrfd_10g") is None


def _rec(arms, dets_names, gate=True):
    box = [[10, 10, 30, 34, .9]]
    r = {"image_id": "a", "params": {"lr_size": [50, 50], "hr_size": [100, 100]}, "ms": {},
         "dets": {f"{a}|{n}": box for a in arms for n in dets_names}, "cands": {n: box for n in dets_names}}
    if gate:
        r["gate_p"] = {n: [0.8] for n in dets_names}
    return r


def test_merge_names_and_rescoring():
    main = _rec(("P0", "P1", "P3_gfpgan", "P3o_gfpgan", "P3e_gfpgan"), ("retinaface_r50",), gate=False)
    grv = _rec(("P1", "P3e_gfpgan"), ("retinaface_r50", "retinaface_r50_e2"))
    e2 = _rec(("P1",), ("retinaface_r50_e2",), gate=False)
    m = G.merge(main, grv, e2, "s2_none", MODELS, e1={"gfpgan|retinaface_r50": 0.5})
    k = set(m["dets"])
    for want in ("P0", "P1", "P3_gfpgan", "P3o_gfpgan", "P1s", "VP1", "P3e_gfpgan", "GRV_gfpgan", "VP3_gfpgan",
                 "VP3o_gfpgan", "E2", "E2s", "E2P3e_gfpgan", "E2GRV_gfpgan", "E1P3_gfpgan", "E1P3e_gfpgan"):
        assert f"{want}|retinaface_r50" in k, want
    assert not any(x.endswith("_e2") for x in k)
    assert m["dets"]["P3e_gfpgan|retinaface_r50"] == grv["dets"]["P3e_gfpgan|retinaface_r50"]   # P3e from the GRV run
    s = np.asarray(m["dets"]["GRV_gfpgan|retinaface_r50"])[0, 4]
    assert 0 < s < 1 and abs(s - 0.9) > 1e-6                     # re-scored, box unchanged
    assert list(np.asarray(m["dets"]["GRV_gfpgan|retinaface_r50"])[0, :4]) == [10, 10, 30, 34]


def test_g_verdicts_rules():
    rows = []
    for det in G.DETS:
        for r in G.RESTORERS:
            for c in range(14):
                rows.append({"cond": f"c{c}", "det": det, "restorer": r, "verdict": "help", "sig_help": True,
                             "sig_harm": c < 3 and det == "scrfd_10g"})   # 3 harms in 2 pairs -> G2 holds 4 of 6
    g1 = pd.DataFrame(rows)
    g = {"G1": g1, "G2": g1, "G3": pd.DataFrame([{"applicable": True, "recovers_half": True}] * 3 + [{"applicable": False}]),
         "G4_applicable": g1.iloc[:3], "G5": pd.DataFrame({"fewer": [True, True, False]})}
    v = G.g_verdicts(g).set_index("hypothesis").supported
    assert not v.iloc[0]        # G1: any Holm harm fails it
    assert not v.iloc[1]        # G2: 4 of 6 pairs < 5
    assert v.iloc[2] and v.iloc[3] and v.iloc[4]


def test_pairs_and_counts_helpers():
    fa = G.pairs_for("s2_lowlight", True)
    fb = G.pairs_for("s2_none", False)
    assert "LL-desc" in fa and "LL-desc" not in fb and "P4-desc" in fa and "P4-desc" not in fb
    assert not any(ref.startswith("P3g") for ref, _ in fb["F"]) and any(ref.startswith("P3g") for ref, _ in fa["F"])
    W = np.ones((5, 4))
    cnt = {"a": (np.ones(4), np.full(4, 2.0), np.ones(4)), "b": (np.ones(4), np.zeros(4), np.ones(4))}
    d = G.fp_diff(cnt, W, "a", "b")
    assert d["diff"] == -2.0 and d["hi"] < 0 and G.fp_diff(cnt, W, "a", "x") is None
    pt = pd.DataFrame({"cond": ["c", "c"], "det": ["d", "d"], "arm": ["P1", "P1s"], "ap50": [0.5, 0.48]})
    assert abs(G.session_drift(pt).iloc[0, 0] - 0.02) < 1e-12


def test_f_table_rule():
    W = np.ones((3, 2))
    n = np.ones(2) * 10
    cnt = {"c": {"P1s|scrfd_10g": (np.ones(2) * 2, np.zeros(2), n), "P3_gfpgan|scrfd_10g": (np.ones(2) * 6, np.zeros(2), n),
                 "P3e_gfpgan|scrfd_10g": (np.ones(2) * 6, np.zeros(2), n)}}
    hal = {"c": {("c", "", "P3_gfpgan", "scrfd_10g"): (np.ones(2), np.ones(2) * 2),
                 ("c", "", "P3e_gfpgan", "scrfd_10g"): (np.zeros(2), np.ones(2) * 2)}}
    f = G.f_table(cnt, hal, W, p1="P1s")
    assert len(f) == 1 and f.applicable.iloc[0] and f.share.iloc[0] == 1.0 and f.supported.iloc[0]
