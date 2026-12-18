"""GRV: the P3e arm in the pipeline (gate selection, logging, crop reuse) and the verify step."""
import numpy as np

from frcd import grv, pipeline, study
from tests.test_pipeline import StubDet, StubRestorer


class FixedGate:
    def __init__(self, p, threshold=0.5):
        self.p, self.threshold, self.calls = p, threshold, 0
    def prob(self, crops, feats):
        self.calls += 1
        return np.full(len(crops), self.p)


def _img():
    return (np.random.default_rng(0).random((96, 128, 3)) * 255).astype(np.uint8)


def test_p3e_restores_only_when_gate_selects():
    dets = {"d": StubDet(0.9)}
    for p, want in ((0.9, 1), (0.1, 0)):
        g = FixedGate(p)
        o = pipeline.run_image(_img(), "s2_blur", "x", dets, {"gfpgan": StubRestorer(), "e3_gates": {"d": g}},
                               arms=("P1", "P3e_gfpgan"))
        assert o["gated_n"]["P3e_gfpgan|d"] == want
        assert np.allclose(o["gate_p"]["d"], [p]) and ("P3e_gfpgan", "d") in o["dets"]
        assert g.calls == 1
        r = study.record(o, "x")
        assert r["gate_p"] == {"d": [p]}


def test_p3e_gate_computed_once_for_two_restorers_and_ll():
    g = FixedGate(0.9)
    o = pipeline.run_image(_img(), "s2_lowlight", "x", {"d": StubDet(0.9)},
                           {"gfpgan": StubRestorer(), "codeformer": StubRestorer(), "zerodce": lambda x: x,
                            "e3_gates": {"d": g}},
                           arms=("P1", "P3e_gfpgan", "P3e_codeformer_0.5", "LL_P1", "LL_P3e_gfpgan"))
    assert g.calls == 2 and set(o["gate_p"]) == {"d", "LL_d"}


def test_reuse_pastes_p3_crops():
    class CountRestorer(StubRestorer):
        n = 0
        def __call__(self, faces, w=0.5, **kw):
            CountRestorer.n += len(faces); return super().__call__(faces, w, **kw)
    gt = (np.array([[0.2 * 128, 0.2 * 96, 0.4 * 128, 0.4 * 96]]), np.array([False]))
    o = pipeline.run_image(_img(), "s2_none", "x", {"d": StubDet(0.9)},
                           {"gfpgan": CountRestorer(), "e3_gates": {"d": FixedGate(0.9)}, "reuse_p3_crops": True},
                           arms=("P1", "P3_gfpgan", "P3o_gfpgan", "P3e_gfpgan"), gt=gt)
    assert CountRestorer.n == 1 and o["reused"]["P3e_gfpgan|d"] == 1 and o["reused"]["P3o_gfpgan|d"] == 1


def test_features_labels_fit_apply():
    d = np.array([[10, 10, 30, 30, 0.9], [50, 50, 60, 60, 0.3], [80, 10, 90, 20, 0.5]])
    p1 = np.array([[11, 11, 31, 31, 0.6]])
    c = np.array([[10, 10, 30, 30, 0.6], [70, 70, 75, 75, 0.1]])
    X = grv.det_features(d, p1, c, [0.8, 0.2], fy=1.0)
    assert np.allclose(X[:, 2], [0.8, 0, 0]) and np.isclose(X[0, 1], grv.logit(0.6)) and np.isclose(X[1, 1], grv.logit(0.02))
    assert np.allclose(X[:, 3], np.log([20, 10, 10]))
    y = grv.det_labels(d, np.array([[10, 10, 30, 30], [80, 10, 90, 20]]), np.array([False, True]))
    assert y.tolist() == [1, 0, -1]
    rng = np.random.default_rng(0)
    Xs = rng.normal(size=(300, 4)); ys = (Xs[:, 0] + Xs[:, 2] > 0).astype(int)
    m = grv.fit(Xs, ys)
    p = grv.apply(m, Xs)
    assert ((p > 0.5) == ys).mean() > 0.9 and m["n"] == 300
    m3 = grv.fit(Xs, ys, grv.NO_BIC)
    assert len(m3["coef"]) == 3 and grv.apply(m3, Xs).shape == (300,)
    r = grv.rescore(m, d, Xs[:3])
    assert np.allclose(r[:, :4], d[:, :4]) and np.allclose(r[:, 4], p[:3])
