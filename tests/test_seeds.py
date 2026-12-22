import json

import numpy as np
import pandas as pd
import pytest

from frcd import seeds as D
from frcd import stats as S


def _log(root, tag, cond, ids, keys, score, name="shard0of1.jsonl"):
    p = root / tag / cond
    p.mkdir(parents=True, exist_ok=True)
    with open(p / name, "w") as f:
        for i in ids:
            f.write(json.dumps({"image_id": i, "dets": {k: [[10, 10, 30, 30, score]] for k in keys}}) + "\n")


def test_load_compare_and_missing(tmp_path):
    ids = [f"i{k}" for k in range(12)]
    c = "real_lowlight_s2"
    _log(tmp_path, "pre", c, ids, ["P1|yolo5face_m", "LL_P1|yolo5face_m", "P3_gfpgan|yolo5face_m"], .5)
    _log(tmp_path, "one", c, ids, ["P1|yolo5face_m_e2", "LL_P1|yolo5face_m_e2", "P1|retinaface_r50_e2"], .6)
    _log(tmp_path, "s3", c, ids, ["P1|yolo5face_m_e2s3", "LL_P1|yolo5face_m_e2s3"], .7)
    r = D.load(tmp_path, c, "pre", "one", {3: "s3"}, ids)
    assert set(r["i0"]["dets"]) == {"P1", "LL_P1", "E2 seed 2", "LL_E2 seed 2", "E2 seed 3", "LL_E2 seed 3"}
    r["i0"]["dets"]["E2 seed 3"] = []                       # misses one face
    gts = {i: (np.array([[10., 10, 30, 30]]), np.array([False])) for i in ids}
    W = S.resample_weights(12, 50)
    t = D.compare(r, gts, ids, c, W, {"P1": .1, "E2 seed 2": .1, "E2 seed 3": .1})
    t = D.add_holm(t).set_index("pipeline")
    assert t.loc["E2 seed 2", "diff"] == 0 and t.loc["E2 seed 3", "diff"] < 0
    assert np.isnan(t.loc["P1", "diff"]) and t.loc["LL_E2 seed 3", "ref"] == "LL_P1"
    _log(tmp_path, "s3", c, ids[:-1], ["P1|yolo5face_m_e2s3", "LL_P1|yolo5face_m_e2s3"], .7)
    with pytest.raises(AssertionError, match="missing"):
        D.load(tmp_path, c, "pre", "one", {3: "s3"}, ids)


def test_last_record_wins_over_chunks(tmp_path):
    _log(tmp_path, "t", "c", ["a"], ["P1|yolo5face_m"], .1)
    _log(tmp_path, "t", "c", ["a"], ["P1|yolo5face_m"], .9, name="shard0of1_c1_0.jsonl")
    with open(tmp_path / "t/c/shard0of1_c1_0.jsonl", "a") as f:
        f.write('{"image_id": "b", "de')
    d = D.read_dets(tmp_path, "t", "c", {"P1|yolo5face_m": "P1"})
    assert set(d) == {"a"} and d["a"]["P1"][0][4] == .9


def test_reference_check_and_wording():
    t = pd.DataFrame({"cond": ["c1", "c2"], "pipeline": "E2 seed 2", "diff": [.1, .2], "lo": [.05, .1], "hi": [.2, .3]})
    ref = pd.DataFrame({"cond": ["c1", "c2"], "ref": "P1", "arm": "E2", "det": "yolo5face_m", "part": "all",
                        "diff": [.1, .2], "lo": [.05, .1], "hi": [.2, .3]})
    assert D.reference_check(t, ref) == 0
    with pytest.raises(AssertionError, match="reproduce"):
        D.reference_check(t.assign(lo=[.06, .1]), ref)

    def syn(k):
        return pd.DataFrame({"pipeline": "E2 seed 3", "p_holm": 0.0, "diff": .1, "verdict": ["help"] * k + ["harm"] * (14 - k)})
    dark = pd.DataFrame({"pipeline": ["E2 seed 3"], "diff": [-.02], "lo": [-.03], "hi": [-.01]})
    w = D.wording(syn(7), syn(8), dark, [3]).iloc[0]
    assert w.synthetic_gain_holds and w.real_loss_holds
    w = D.wording(syn(7), syn(6), dark.assign(hi=.001), [3]).iloc[0]
    assert not w.synthetic_gain_holds and not w.real_loss_holds
