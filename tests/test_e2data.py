import numpy as np
import pandas as pd
import pytest

from frcd import e2data
from frcd.degrade import CONDITIONS, degrade


def test_condition_is_fixed_and_balanced():
    ids = [f"img_{i}" for i in range(20000)]
    c = [e2data.e2_condition(i) for i in ids]
    assert c == [e2data.e2_condition(i) for i in ids]          # deterministic
    s = pd.Series(c).value_counts(normalize=True)
    assert abs(s["clean"] - 0.15) < 0.01
    for cond in CONDITIONS:                                     # uniform over the 14
        assert abs(s[cond] - 0.85 / 14) < 0.01


def test_assignment_rejects_duplicate_ids():
    recs = [{"image_id": "a", "file": "x/a.jpg", "boxes": np.zeros((0, 4))}] * 2
    with pytest.raises(ValueError):
        e2data.assignment(recs)


def _fake_images(tmp_path, n=6):
    rng = np.random.default_rng(0)
    import cv2
    rows = []
    for k in range(n):
        img = rng.integers(0, 255, (120 + 7 * k, 160 + 5 * k, 3), dtype=np.uint8)
        rel = f"0--Parade/img_{k}.jpg"
        (tmp_path / "0--Parade").mkdir(exist_ok=True)
        cv2.imwrite(str(tmp_path / rel), img)
        rows.append((f"img_{k}", rel))
    return rows


def test_degraded_image_matches_study_degradation_and_p1(tmp_path):
    import cv2
    rows = _fake_images(tmp_path)
    for (iid, rel), cond in zip(rows, ["clean", "s2_h264", "s4_lowlight", "s2_blur", "s4_compound", "s2_none"]):
        row, b = e2data.process_one((iid, rel, cond, str(tmp_path)))
        stored = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        img = cv2.imread(str(tmp_path / rel))
        if cond == "clean":
            assert np.array_equal(stored, img) and row["scale"] == 1
        else:
            lr, p = degrade(img, cond, iid)
            assert np.array_equal(stored, lr)                      # lossless, same as the study generator
            assert row["scale"] == p["scale"] and (row["lr_w"], row["lr_h"]) == (lr.shape[1], lr.shape[0])
        x = e2data.p1_input(stored, row["scale"])
        assert x.shape[:2] == (row["lr_h"] * row["scale"], row["lr_w"] * row["scale"])
        # a box covering the whole original image maps to the whole input image
        bb = e2data.boxes_to_input(np.array([[0, 0, row["orig_w"], row["orig_h"]]]), row)
        assert np.allclose(bb, [[0, 0, x.shape[1], x.shape[0]]])


def test_shard_write_check_resume(tmp_path):
    rows = _fake_images(tmp_path, 4)
    items = [e2data.process_one((i, r, "s2_noise", str(tmp_path))) for i, r in rows]
    dest = tmp_path / "out" / e2data.shard_name(0)
    dest.parent.mkdir()
    ids = [i for i, _ in rows]
    assert not e2data.shard_ok(dest, ids)
    df = e2data.write_shard(items, dest)
    assert list(df.columns) == e2data.COLUMNS
    assert e2data.shard_ok(dest, ids)
    assert not e2data.shard_ok(dest, ids + ["missing"])
    assert set(e2data.read_rows(dest).image_id) == set(ids)
    dest.write_bytes(dest.read_bytes()[:100])                  # broken copy is not taken as done
    assert not e2data.shard_ok(dest, ids)
    assert not list(dest.parent.glob("*.part"))
