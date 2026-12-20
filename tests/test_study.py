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
    assert "P3_gfpgan|a" in r["dets"] and len(r["cand_blur"]["a"]) == r["n_cands"]["a"]
    assert study.progress_table(out, "t", ["s2_blur"], 3).percent.iloc[0] == 100.0


def test_candidate_blur_lower_for_blurred_crop():
    rng = np.random.default_rng(1)
    sharp = (rng.random((100, 100, 3)) * 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(sharp, (0, 0), 3)
    box = np.array([[10, 10, 90, 90, 0.9]])
    assert P.candidate_blur(blurred, box)[0] < P.candidate_blur(sharp, box)[0]


class _FailOn:
    """Detector stub that fails on chosen image sizes (simulates one bad image)."""
    def __init__(self, base, bad_width):
        self.base, self.bad_width = base, bad_width

    def detect(self, img, thr=0.02):
        if img.shape[1] == self.bad_width:
            raise RuntimeError("CUDA out of memory (simulated)")
        return self.base.detect(img, thr)


def _images(tmp_path, widths):
    rng = np.random.default_rng(0)
    for k, w in enumerate(widths):
        cv2.imwrite(str(tmp_path / f"im{k}.png"), (rng.random((80, w, 3)) * 255).astype(np.uint8))
    return pd.DataFrame({"image_id": [f"im{k}" for k in range(len(widths))],
                         "file": [f"im{k}.png" for k in range(len(widths))]})


def test_one_bad_image_is_logged_and_retried(tmp_path):
    from frcd import runlog
    man = _images(tmp_path, [120, 100, 120])          # im1 is the "bad" image (width 100 -> 50 at s2)
    models = {"esr2": lambda lr: np.repeat(np.repeat(lr, 2, 0), 2, 1), "gfpgan": StubRestorer()}
    dets = {"a": _FailOn(StubDet(0.9), 50)}
    out = tmp_path / "out"
    c = study.run_shard(man, tmp_path, out, "t", ["s2_blur"], dets, models, ("P0", "P1"), meta={"p": tmp_path})
    assert c["s2_blur"] == 2 and c["errors"] == 1
    errs = runlog.read(out / "t" / "errors.jsonl")
    assert errs[0]["image_id"] == "im1" and "out of memory" in errs[0]["error"]
    assert study.progress_table(out, "t", ["s2_blur"], 3).done.iloc[0] == 2
    info = runlog.read(out / "t" / "run_info.jsonl")[0]
    assert info["meta"]["p"] == str(tmp_path)
    # next run: the bad image is tried again (here it now works)
    dets = {"a": StubDet(0.9)}
    c = study.run_shard(man, tmp_path, out, "t", ["s2_blur"], dets, models, ("P0", "P1"))
    assert c["s2_blur"] == 1 and set(study.read_condition(out, "t", "s2_blur")) == {"im0", "im1", "im2"}


def test_many_failures_in_a_row_stop_the_run(tmp_path):
    import pytest
    man = _images(tmp_path, [100] * 6)
    dets = {"a": _FailOn(StubDet(0.9), 50)}
    with pytest.raises(RuntimeError, match="in a row"):
        study.run_shard(man, tmp_path, tmp_path / "out", "t", ["s2_blur"], dets, {}, ("P0",),
                        max_consecutive_errors=5)


def test_half_written_line_does_not_swallow_next_record(tmp_path):
    from frcd import runlog
    p = tmp_path / "log.jsonl"
    runlog.append(p, {"image_id": "a", "x": 1})
    with open(p, "a") as f:
        f.write('{"image_id": "b", "x": [1, 2')       # disconnect in the middle of a write
    runlog.append(p, {"image_id": "c", "x": 3})
    assert runlog.done_ids(p) == {"a", "c"}
    assert study.fast_ids(p) == {"a", "c"}


def test_count_done_among_this_shards_ids(tmp_path):
    from frcd import runlog
    for k, shard in enumerate(("shard0of2", "shard1of2")):
        for i in range(3):
            runlog.append(tmp_path / "t" / "c" / f"{shard}.jsonl", {"image_id": f"{shard}_{i}", "x": 1})
    assert study.count_done(tmp_path, "t", "c") == 6
    assert study.count_done(tmp_path, "t", "c", ["shard1of2_0", "shard1of2_1", "other"]) == 2


def test_chunked_writes_resume_and_merge(tmp_path):
    """Records go to once-written chunk files; resume reads main file + chunks; a time stop writes the buffer."""
    from frcd import runlog
    man = _images(tmp_path, [100] * 7)
    out = tmp_path / "out"
    d = out / "t" / "s2_blur"
    runlog.append(d / "shard0of1.jsonl", {"image_id": "im0", "params": {}, "dets": {}})   # an old single-file line
    c = study.run_shard(man, tmp_path, out, "t", ["s2_blur"], {"a": StubDet(0.9)}, {}, ("P0",), chunk=3)
    assert c["s2_blur"] == 6                                   # im0 was already saved
    chunks = sorted(d.glob("shard0of1_c*.jsonl"))
    assert [sum(1 for _ in open(p)) for p in chunks] == [3, 3]
    assert not list(d.glob(".*tmp"))
    assert study.count_done(out, "t", "s2_blur") == 7 and len(study.read_condition(out, "t", "s2_blur")) == 7
    assert study.shard_done(d / "shard0of1.jsonl") == {f"im{i}" for i in range(7)}
    c = study.run_shard(man, tmp_path, out, "t", ["s2_blur"], {"a": StubDet(0.9)}, {}, ("P0",), chunk=3)
    assert c["s2_blur"] == 0                                   # nothing left
    out2 = tmp_path / "out2"                                   # time limit: the partial buffer is written
    c = study.run_shard(man, tmp_path, out2, "t", ["s2_blur"], {"a": StubDet(0.9)}, {}, ("P0",), chunk=50,
                        time_budget_s=0.0)
    assert c.get("stopped_early")
    c = study.run_shard(man, tmp_path, out2, "t", ["s2_blur"], {"a": StubDet(0.9)}, {}, ("P0",), chunk=50)
    assert study.count_done(out2, "t", "s2_blur") == 7
