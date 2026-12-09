import numpy as np
import pandas as pd
import cv2

from frcd import study, pipeline as P
from tests.test_pipeline import StubDet, StubRestorer


def test_shards_cover_all_images_once():
    ids = [f"i{k:03d}" for k in range(23)]
    parts = [study.shard_ids(ids, k, 4) for k in range(4)]
    assert sorted(sum(parts, [])) == sorted(ids)
    assert len(set(sum(parts, []))) == 23


def test_run_shard_is_resumable_and_merges(tmp_path):
    rng = np.random.default_rng(0)
    for k in range(3):
        cv2.imwrite(str(tmp_path / f"im{k}.png"), (rng.random((80, 120, 3)) * 255).astype(np.uint8))
    man = pd.DataFrame({"image_id": [f"im{k}" for k in range(3)], "file": [f"im{k}.png" for k in range(3)]})
    models = {"esr2": lambda lr: np.repeat(np.repeat(lr, 2, 0), 2, 1),
              "gfpgan": StubRestorer(), "codeformer": StubRestorer()}
    dets = {"a": StubDet(0.9), "b": StubDet(0.8)}
    arms = ("P0", "P1", "P2", "P3_gfpgan")
    out = tmp_path / "out"
    for shard in (0, 1):
        study.run_shard(man, tmp_path, out, "t", ["s2_blur"], dets, models, arms, shard, 2)
    c = study.run_shard(man, tmp_path, out, "t", ["s2_blur"], dets, models, arms, 0, 2)
    assert c["s2_blur"] == 0                      # nothing left to do: resumed
    recs = study.read_condition(out, "t", "s2_blur")
    assert set(recs) == {"im0", "im1", "im2"}
    r = recs["im1"]
    assert "P3_gfpgan|a" in r["dets"] and len(r["cand_blur"]["union"]) == r["n_cands"]["union"]
    assert study.progress_table(out, "t", ["s2_blur"], 3).percent.iloc[0] == 100.0


def test_candidate_blur_lower_for_blurred_crop():
    rng = np.random.default_rng(1)
    sharp = (rng.random((100, 100, 3)) * 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(sharp, (0, 0), 3)
    box = np.array([[10, 10, 90, 90, 0.9]])
    assert P.candidate_blur(blurred, box)[0] < P.candidate_blur(sharp, box)[0]
