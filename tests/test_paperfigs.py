import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from frcd import paperfigs as P


def test_one_row_rules():
    d = pd.DataFrame({"a": [1, 1, 2, 2], "diff": [.1, .1, .1, .2], "lo": 0.0, "hi": 1.0})
    assert P.one(d, a=1)["diff"] == .1                       # the same pair in two families
    with pytest.raises(ValueError):
        P.one(d, a=2)
    with pytest.raises(KeyError):
        P.one(d, a=3)


def test_mean_needs_all_14_conditions():
    m = pd.DataFrame({"cond": P.CONDS, "arm": "P1", "det": "x", "ap50": np.arange(14) / 14})
    assert P.mean_ap(m, "P1", "x") == pytest.approx(6.5 / 14)
    with pytest.raises(ValueError):
        P.mean_ap(m.iloc[1:], "P1", "x")


def test_numbers_text_and_guards():
    N = P.Numbers()
    N.pct("Ap", .5418, "s"); N.pts("Down", -.0275, "s"); N.count("G", 64, "s")
    t = N.tex()
    assert "{54.2\\xspace}" in t and "${-}2.8$" in t and "\\newcommand{\\G}{64\\xspace}" in t
    with pytest.raises(ValueError):
        N.count("G", 1, "s")
    with pytest.raises(ValueError):
        N.count("G1", 1, "s")
    P.compare_numbers(N, {"Ap": .5418, "Down": -.0275, "G": 64})
    with pytest.raises(AssertionError):
        P.compare_numbers(N, {"Ap": .5419, "Down": -.0275, "G": 64})


def test_half_up_and_preview():
    assert P._ms(18.5) == 19 and P._ms(340.5) == 341 and P._ms(67.4) == 67
    h = P.preview("\\toprule\n & \\multicolumn{2}{c}{A} \\\\\n\\cmidrule(lr){2-3} x & \\textbf{1.0} & $-2.0$ \\\\\n").to_html()
    assert "*1.0*" in h and "-2.0" in h and "cmidrule" not in h


def test_checked_numbers_file_matches_the_documents():
    r = json.loads((Path(__file__).resolve().parents[1] / "configs" / "paper_numbers_v1.json").read_text())["numbers"]
    assert (r["GOneHelpA"], r["GOneHelpB"], r["GFiveFewerA"], r["GFiveFewerB"], r["GTwoHarmA"], r["GTwoHarmB"]) == (64, 63, 62, 60, 31, 28)
    assert round(r["DfFtRF"], 3) == -.046 and round(r["DfFtYFOne"], 3) == -.028 and round(r["DfFtYFTwo"], 3) == -.035
    assert round(r["ApGrvGfpRFA"], 3) == .540 and round(r["ApBicRFA"], 3) == .542 and r["DfGrvBeatsAll"] == 6 and r["DfGrvHarm"] == 6
