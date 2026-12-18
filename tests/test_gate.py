"""E3 gate (notebook 19a): crops, labels, threshold rule, training and loading."""
import numpy as np

from frcd import gate
from tests.test_pipeline import StubDet


def test_crop_is_enlarged_box_and_padded_black():
    img = np.zeros((100, 100, 3), np.uint8)
    img[40:60, 40:60] = (0, 0, 255)                      # red square (BGR)
    c = gate.crops(img, np.array([[40, 40, 60, 60, 0.9]]))
    assert c.shape == (1, 32, 32, 3) and c.dtype == np.uint8
    assert c[0, 16, 16, 0] == 255 and c[0, 16, 16, 2] == 0   # RGB order: red in channel 0
    assert c[0, 1, 1].sum() == 0                          # the 1.5x margin around the box is black here
    edge = gate.crops(img, np.array([[0, 0, 10, 10, 0.5]]))  # box at the corner: outside part black
    assert edge[0, 0, 0].sum() == 0


def test_labels_follow_candidate_kind():
    gt = np.array([[10, 10, 30, 30], [60, 60, 80, 80]], float)
    ign = np.array([False, True])
    c = np.array([[10, 10, 30, 30, .9], [11, 11, 31, 31, .8], [61, 61, 79, 79, .7],
                  [0, 50, 8, 58, .6], [15, 15, 35, 35, .5]])
    y = gate.labels(c, gt, ign)
    assert y.tolist() == [1, 1, -1, 0, -1]                 # ignored face is not a positive; IoU 0.39 left out


def test_candidates_match_pipeline_rules():
    img = np.zeros((120, 160, 3), np.uint8)
    cd, k = gate.candidates(StubDet(0.04), img)
    assert len(cd) == 0                                   # below 0.05: not a candidate
    cd, k = gate.candidates(StubDet(0.3), img)
    assert len(cd) == 1 and k.shape == (1, 5, 2)


def test_threshold_keeps_at_least_share():
    p = np.linspace(0, 1, 101)
    t = gate.threshold_for_share(p, 0.9)
    assert (p >= t).mean() >= 0.9 and (p >= t + 1e-9).mean() < 0.9


def test_training_is_repeatable_and_learns():
    rng = np.random.default_rng(0)
    n = 400
    y = (rng.random(n) < 0.3).astype(np.int8)
    cr = (rng.random((n, 32, 32, 3)) * 60).astype(np.uint8)
    cr[y == 1, 10:22, 10:22] = 220                       # faces: a bright centre
    f = np.stack([rng.normal(3, 1, n), rng.random(n), rng.random(n)], 1)
    a = gate.train(cr, f, y, epochs=3, batch=64, log=lambda s: None)
    b = gate.train(cr, f, y, epochs=3, batch=64, log=lambda s: None)
    assert a["loss"] == b["loss"]                         # seed 0: same run twice
    g = gate.Gate(a, threshold=0.5)
    p = g.prob(cr, f)
    assert gate.auc(p, y) > 0.95 and g.select(cr, f).shape == (n,)
    assert np.allclose(gate.Gate(a).prob(cr[:5], f[:5]), p[:5])


def test_auc_simple():
    assert gate.auc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == 0.75
