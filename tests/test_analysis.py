import numpy as np
import pandas as pd
import pytest

from frcd import analysis as A


def test_scale_and_mapping():
    assert A.scale_of("s4_blur") == 4 and A.scale_of("real_lowlight_s2") == 2
    assert A.size_scale("s2_none") == 2.0 and A.size_scale("real_s2") == 1.0
    rec = {"params": {"lr_size": [250, 187], "hr_size": [1000, 750]}}
    fx, fy = A.p1_to_orig(rec, "s4_none")
    assert fx == pytest.approx(1.0) and fy == pytest.approx(750 / 748)
    assert A.p1_to_orig({"params": {}}, "real_s2") == (0.5, 0.5)


def test_best_score_and_kind():
    c = np.array([[0, 0, 10, 10, .3], [50, 50, 60, 60, .2], [100, 100, 110, 110, .1]], float)
    d = np.array([[0, 0, 10, 11, .9], [0, 0, 10, 10, .7], [52, 52, 70, 70, .8]], float)
    s = A.best_score(c, d)
    assert s[0] == .9 and s[1] == A.LOG_FLOOR and s[2] == A.LOG_FLOOR
    g = np.array([[0, 0, 10, 10], [49, 49, 61, 61], [104, 104, 114, 114]], float)
    k = A.candidate_kind(c, g, np.array([False, True, False]))
    assert list(k) == ["face", "mid", "bg"]          # IoU 0.22 < 0.3 -> background
    assert list(A.candidate_kind(c, np.zeros((0, 4)), np.zeros(0, bool))) == ["bg"] * 3


def test_fuse_takes_p3_only_inside_restored_candidates():
    cands = np.array([[0, 0, 20, 20, .5], [100, 100, 120, 120, .5]], float)
    p1 = np.array([[1, 1, 19, 19, .4], [101, 101, 119, 119, .3], [300, 300, 320, 320, .6]], float)
    p3 = np.array([[1, 1, 19, 19, .95], [101, 101, 119, 119, .9], [300, 300, 320, 320, .6]], float)
    out = A.fuse(p1, p3, cands, np.array([True, False]))
    got = sorted(map(tuple, out.round(2)))
    assert got == sorted([(1, 1, 19, 19, .95), (101, 101, 119, 119, .3), (300, 300, 320, 320, .6)])
    assert len(A.fuse(p1, p3, np.zeros((0, 5)), np.zeros(0, bool))) == 3   # no candidates -> P1


def _cand_table(n=600, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for arm in A.RESTORERS:
        for det in ("retinaface_r50", "scrfd_10g"):
            lh = rng.uniform(1, 5, n); su = rng.uniform(.05, 1, n); bl = rng.uniform(0, 8, n)
            y = (lh + rng.normal(0, .5, n) < 3)          # small faces benefit
            rows.append(pd.DataFrame({"pre": "", "arm": arm, "det": det, "log_h": lh, "s_u": su, "blur": bl,
                                      "y": y.astype(float), "kind": "face", "cond": "s4_blur"}))
    return pd.concat(rows, ignore_index=True)


def test_fit_rules_and_gate_match_sklearn():
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    cand = _cand_table()
    rules = A.fit_rules(cand)
    assert set(rules["rules"]) == {f"{r}|{d}" for r in ("gfpgan", "codeformer_0.5")
                                   for d in ("retinaface_r50", "scrfd_10g")}
    g = cand[(cand.arm == "P3_gfpgan") & (cand.det == "scrfd_10g")]
    X = g[list(A.FEATURES)].to_numpy(); y = g.y.astype(bool).to_numpy()
    Z = (X - X.mean(0)) / X.std(0)
    e = rules["rules"]["gfpgan|scrfd_10g"]
    lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(Z, y)
    tr = DecisionTreeClassifier(max_depth=2, class_weight="balanced", random_state=0).fit(Z, y)
    assert (A.gate(e, "logistic", *X.T) == lr.predict(Z)).all()
    assert (A.gate(e, "tree", *X.T) == tr.predict(Z)).all()
    assert A.gate(e, "logistic", [1.5], [.5], [3.0])[0] and not A.gate(e, "logistic", [4.8], [.5], [3.0])[0]


def test_condition_table_and_operating_points():
    gts = {"a": (np.array([[0, 0, 40, 40]], float), np.array([False])),
           "b": (np.array([[10, 10, 30, 30]], float), np.array([False]))}
    recs = {"a": {"dets": {"P1|x": [[0, 0, 40, 40, .9], [200, 200, 240, 240, .5]], "P0|x": []}},
            "b": {"dets": {"P1|x": [[10, 10, 30, 30, .8]], "P0|x": [[10, 10, 30, 30, .4]]}}}
    t, keep = A.condition_table(recs, gts, "s2_none")
    p1 = t[t.arm == "P1"].iloc[0]
    assert p1.ap50 == 1.0 and p1.n_pos == 2
    assert p1["npos_8-16"] == 1 and p1["npos_16-32"] == 1 and p1["npos_>=32"] == 0   # 20/2=10, 40/2=20
    taus = A.operating_thresholds({"x": keep["P1|x"]}, budget=0.0)
    assert taus["x"] == pytest.approx(0.8)
    op = A.operating_table(keep, "s2_none", taus)
    assert op[op.arm == "P0"].recall.iloc[0] == 0.0 and op[op.arm == "P1"].recall.iloc[0] == 1.0


def test_candidate_and_hallucination_tables():
    gts = {"a": (np.array([[0, 0, 20, 20]], float), np.array([False]))}
    rec = {"params": {"lr_size": [50, 50], "hr_size": [100, 100]},
           "cands": {"x": [[0, 0, 20, 20, .3], [60, 60, 80, 80, .1]]},
           "cand_blur": {"x": [2.0, 1.0]},
           "dets": {"P1|x": [[0, 0, 20, 20, .3]], "P3_gfpgan|x": [[0, 0, 20, 20, .9], [60, 60, 80, 80, .7]],
                    "P0|x": []}}
    c = A.candidate_table({"a": rec}, gts, "s2_none")
    assert len(c) == 2 and list(c.kind) == ["face", "bg"]
    assert c.y.tolist() == [True, False]          # face got better; background got worse (score rose)
    h = A.hallucination_table(c, {"x": 0.5})
    assert h.H.iloc[0] == 1.0 and h.n_bg.iloc[0] == 1


def test_gated_dets_end_to_end():
    cand = _cand_table()
    rules = A.fit_rules(cand)
    rec = {"params": {"lr_size": [50, 50], "hr_size": [100, 100]},
           "cands": {"scrfd_10g": [[0, 0, 4, 4, .3], [60, 60, 100, 100, .3]]},   # log h 1.4 (small), 3.7 (large)
           "cand_blur": {"scrfd_10g": [2.0, 2.0]},
           "dets": {"P1|scrfd_10g": [[0, 0, 4, 4, .3], [60, 60, 100, 100, .35]],
                    "P3_gfpgan|scrfd_10g": [[0, 0, 4, 4, .9], [60, 60, 100, 100, .1]]}}
    out = A.gated_dets({"a": rec}, "s2_none", rules, "P3_gfpgan", "scrfd_10g", "logistic")["a"]
    assert sorted(out[:, 4].round(2).tolist()) == [0.35, 0.9]       # small face restored, large kept from P1


def test_fusion_checks_all_none_oracle():
    rec = {"params": {"lr_size": [50, 50], "hr_size": [100, 100]},
           "cands": {"x": [[0, 0, 20, 20, .3], [60, 60, 80, 80, .3]]}, "cand_blur": {"x": [1, 1]},
           "dets": {"P1|x": [[0, 0, 20, 20, .3], [60, 60, 80, 80, .3]],
                    "P3_gfpgan|x": [[0, 0, 20, 20, .9], [60, 60, 80, 80, .8]]}}
    gts = {"a": (np.array([[0, 0, 20, 20]], float), np.array([False]))}
    f = lambda k: sorted(A.gated_dets({"a": rec}, "s2_none", None, "P3_gfpgan", "x", k, gts=gts)["a"][:, 4].tolist())
    assert f("all") == [0.8, 0.9] and f("none") == [0.3, 0.3] and f("oracle") == [0.3, 0.9]


def test_down_conditions_scale_and_mapping():
    from frcd import analysis as A
    assert A.down_of('real_down4_s4') == 4 and A.down_of('real_s2') == 1 and A.down_of('s4_blur') == 1
    assert A.size_scale('real_down4_s4') == 4.0 and A.size_scale('real_s2') == 1.0 and A.size_scale('s2_h264') == 2.0
    assert A.p1_to_orig({}, 'real_down4_s4') == (1.0, 1.0)      # (frame / 4) x 4 = frame size
    assert A.p1_to_orig({}, 'real_s2') == (0.5, 0.5)            # unchanged
