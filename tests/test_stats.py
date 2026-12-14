import numpy as np
import pytest

from frcd import evaluate as E
from frcd import stats as S


def _records(seed=0, n=40):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        g = rng.uniform(0, 200, (rng.integers(0, 5), 2)); gb = np.c_[g, g + rng.uniform(8, 40, (len(g), 2))]
        ig = rng.random(len(gb)) < .2
        d = [np.r_[b + rng.normal(0, 3, 4), np.round(rng.random(), 2)] for b in gb if rng.random() < .7]
        for _ in range(rng.integers(0, 6)):
            x = rng.uniform(0, 200, 2); d.append(np.r_[x, x + rng.uniform(8, 40, 2), np.round(rng.random(), 2)])
        out.append(E.match_image(np.array(d).reshape(-1, 5), gb, ig))
    return out


def test_weighted_ap_equals_ap_with_unit_weights_and_with_index_resamples():
    for seed in range(5):
        r = _records(seed)
        assert S.weighted_ap(r, np.ones((1, len(r))))[0] == pytest.approx(E.average_precision(r), abs=1e-12)
    # a resample without repeated images equals AP on that subset
    r = _records(7)
    idx = np.array(sorted(np.random.default_rng(1).choice(len(r), 25, replace=False)))
    w = np.zeros(len(r)); w[idx] = 1
    assert S.weighted_ap(r, w[None])[0] == pytest.approx(E.average_precision(r, idx), abs=1e-12)


def test_weights_and_summary():
    W = S.resample_weights(30, n_boot=200, seed=0)
    assert W.shape == (200, 30) and (W.sum(1) == 30).all()
    assert np.array_equal(W, S.resample_weights(30, n_boot=200, seed=0))
    s = S.summarize(0.05, np.random.default_rng(0).normal(0.05, 0.01, 1000))
    assert s["verdict"] == "help" and s["p"] < 0.01 and s["lo"] > 0.02
    assert S.summarize(0.0, np.random.default_rng(0).normal(0, 0.01, 1000))["verdict"] == "no practical difference"
    assert S.summarize(-0.05, np.random.default_rng(0).normal(-0.05, 0.01, 1000))["verdict"] == "harm"


def test_holm():
    adj = S.holm(np.array([0.01, 0.04, 0.03, np.nan]))
    assert np.allclose(adj[:3], [0.03, 0.06, 0.06]) and np.isnan(adj[3])


def test_paired_difference_is_zero_for_identical_arms_and_ratio_helpers():
    r = _records(3)
    W = S.resample_weights(len(r), 100)
    a = S.weighted_ap(r, W)
    assert np.allclose(a - S.weighted_ap(r, W), 0)
    tp, fp, npos = S.per_image_counts(r, 0.5)
    rec = S.weighted_ratio(tp, npos, np.ones((1, len(r))))[0]
    assert rec == pytest.approx(E.operating_point(r, 0.5)["recall"])


def test_fast_weighted_ap_equals_reference_on_random_resamples():
    for seed in range(4):
        r = _records(seed, n=60)
        W = S.resample_weights(len(r), n_boot=60, seed=seed)
        assert np.allclose(S.weighted_ap(r, W), S.weighted_ap_reference(r, W), atol=1e-10, equal_nan=True)
