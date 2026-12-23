"""Notebook 17a: walk-level resampling, diagrams, registry. The numbers themselves are checked by the notebook and its dry run."""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from frcd import degrade, gate, paperdiagrams as G, paperfigs as P, paperlogs as L, paperplots as Q, paperset as PS, stats as S

FROZEN = Path(__file__).resolve().parents[1] / "configs" / "frozen"


def _gt():
    R = [("P1E_S1_C1_%08d" % i, "P1E_S1_C1", "person", "w1") for i in (10, 25, 40)] + [("P1E_S1_C1_%08d" % i, "P1E_S1_C1", "person", "w2") for i in (300, 315)]
    R += [("P1E_S1_C1_%08d" % i, "P1E_S1_C1", "empty", None) for i in (500, 515, 530, 600)] + [("P2E_S1_C3.1_00000505", "P2E_S1_C3.1", "empty", None)]
    return pd.DataFrame(R, columns=["id", "unit", "kind", "pass"]).assign(image=lambda d: d.id + ".jpg")


def test_clusters_are_walks_and_runs_of_empty_frames():
    g = _gt()
    ids = sorted(g.id)
    c = dict(zip(ids, L.clusters(g, ids)))
    k = lambda n: c["P1E_S1_C1_%08d" % n]                                                       # noqa: E731
    assert k(10) == k(25) == k(40) != k(300) == k(315)
    assert k(500) == k(515) == k(530) != k(600)                                                  # a gap above 15 frames starts a new group
    assert len(set(c.values())) == 5                                                              # the other sequence has its own group
    with pytest.raises(ValueError):
        L.clusters(g.assign(kind="person"), ids)


def test_cluster_weights_draw_whole_groups_and_reduce_to_the_image_bootstrap():
    lab = np.array([0, 0, 1, 2, 2, 2])
    W = L.cluster_weights(lab, 200)
    assert W.shape == (200, 6) and (W[:, 0] == W[:, 1]).all() and (W[:, 3] == W[:, 4]).all() and (W[:, 4] == W[:, 5]).all()
    assert (W[:, [0, 2, 3]].sum(1) == 3).all()                                                    # three groups drawn each time
    assert np.array_equal(L.cluster_weights(np.arange(9), 50), S.resample_weights(9, 50))


def test_walk_rows_must_repeat_the_point_values():
    c = pd.DataFrame({"det": ["d"], "ref": ["P1"], "arm": ["E2"], "diff": [.1], "lo": [0.], "hi": [.2], "p": [.1], "verdict": ["help"], "part": ["all"]})
    h = pd.DataFrame({"pre": ["none"], "arm": ["GRV"], "det": ["d"], "H": [.5], "H_lo": [.4], "H_hi": [.6], "n_bg": [10.]})
    m, n, w = L.against_16c(c, h, c.assign(verdict="no practical difference"), h)
    assert w == 0 and m.changed.tolist() == [True]
    with pytest.raises(AssertionError):
        L.against_16c(c.assign(diff=.101), h, c, h)


@pytest.mark.parametrize("make", [lambda: G.fig_study(PS.COUNTS), G.fig_pipelines, lambda: G.fig_protocol(PS.COUNTS), G.fig_damage, G.fig_invented_rule, G.fig_networks, P.fig_method])
def test_diagrams_text_is_readable_and_inside(make):
    import matplotlib.pyplot as plt
    P.style()
    fig = make()
    fig.canvas.draw()
    box = fig.bbox
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_text().strip() and t.get_visible():
            b = t.get_window_extent()
            assert t.get_fontsize() >= 6.85, t.get_text()
            assert b.x0 >= -1 and b.y0 >= -1 and b.x1 <= box.x1 + 1 and b.y1 <= box.y1 + 1, t.get_text()
    plt.close(fig)


def test_diagram_facts_come_from_the_code():
    t = G.tab_damage()
    assert "0.8--1.6 & 0.4--0.8" in t and "32--40 & 26--30" in t and f"{degrade.LOWLIGHT_NOISE['read']:g}" in t
    x = " ".join(o.get_text() for o in G.fig_networks().findobj(matplotlib.text.Text))
    n = sum(p.numel() for p in gate.make_net().parameters())
    assert f"{n:,} weights" in x and "16$\\times$16$\\times$16" in x and f"{gate.EXPAND:g}" in x
    assert "0.137" in G.tab_thresholds(FROZEN) and "0.301" in G.tab_thresholds(FROZEN)


def test_latex_text_is_balanced():
    for t in (G.equations(), G.algorithm(), G.tab_damage(), G.tab_models(), G.tab_training(FROZEN), G.tab_thresholds(FROZEN)):
        t = re.sub(r"(?<!\\)%.*", "", t)
        assert t.count("{") == t.count("}") and sorted(re.findall(r"\\begin\{(\w+)", t)) == sorted(re.findall(r"\\end\{(\w+)", t))
        assert "\t" not in t and "\\\\tau" not in t
    lab = re.findall(r"\\label\{([^}]*)\}", G.equations())
    assert len(lab) == len(set(lab)) == 14 and "eq:features" in lab


def test_registry():
    for n, v in PS.FIGURES.items():
        assert len(v) == 5 and v[1] in ("main", "extra") and v[2] in ("wide", "column", "wide15") and v[3].endswith(".") and n.startswith("fig_" if v[1] == "main" else "figx_"), n
    for n, v in PS.TABLES.items():
        assert len(v) == 5 and v[2] in ("table", "table*") and v[3].endswith(".") and n.startswith("tab_" if v[1] == "main" else "tabx_"), n


def test_yolo_log_columns():
    y = Q.yolo_log("       0/8     1.43G   0.03594   0.01006         0         0     0.046       254       800         0\n")
    assert y.iloc[0].to_dict() == {"epoch": 1, "box": .03594, "obj": .01006, "landmark": 0, "total": .046}
