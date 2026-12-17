"""E2 training files: box mapping, label formats, and the files written for both trainers."""
import numpy as np
import cv2

from frcd import e2data, e2train


def _row(scale=4, ow=400, oh=300):
    return {"lr_w": ow // scale, "lr_h": oh // scale, "scale": scale, "orig_w": ow, "orig_h": oh}


def test_p1_boxes_drops_invalid_clips_and_dedups():
    rec = {"boxes": np.array([[10, 20, 50, 80], [10, 20, 50, 80], [380, 280, 420, 330], [5, 5, 5.5, 9], [0, 0, 30, 30]]),
           "ignore": np.array([False, False, False, False, True])}
    b = e2train.p1_boxes(rec, _row())
    assert len(b) == 2                                 # duplicate merged, sub-pixel box dropped, invalid dropped
    assert b[:, 2].max() <= 400 and b[:, 3].max() <= 300   # clipped to the P1 image


def test_p1_boxes_follow_rounding_of_lr_size():
    row = {"lr_w": 101, "lr_h": 75, "scale": 4, "orig_w": 405, "orig_h": 301}
    rec = {"boxes": np.array([[0, 0, 405, 301.0]]), "ignore": np.array([False])}
    b = e2train.p1_boxes(rec, row)
    assert np.allclose(b[0], [0, 0, 404, 300])


def test_yolo_rows_are_normalised_with_masked_landmarks():
    rows = e2train.yolo_rows(np.array([[100, 50, 140, 110.0]]), 400, 200)
    v = [float(x) for x in rows[0].split()]
    assert len(v) == 15 and v[0] == 0
    assert np.allclose(v[1:5], [0.3, 0.4, 0.1, 0.3])
    assert v[5:] == [-1.0] * 10


def test_retina_rows_format():
    r = e2train.retina_rows(np.array([[10, 20, 30, 60.0]]))[0].split()
    assert [float(x) for x in r[:4]] == [10, 20, 20, 40]
    assert len(r) == 20 and float(r[4]) == -1.0 and float(r[-1]) == 1.0


def test_build_one_and_finish(tmp_path):
    root = tmp_path / "imgs"; (root / "0--x").mkdir(parents=True)
    rng = np.random.default_rng(0)
    recs = []
    for k in range(3):
        img = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
        cv2.imwrite(str(root / "0--x" / f"im{k}.jpg"), img)
        boxes = np.array([[20, 30, 60, 90.0]]) if k < 2 else np.zeros((0, 4))
        recs.append({"image_id": f"im{k}", "file": f"0--x/im{k}.jpg", "boxes": boxes,
                     "ignore": np.zeros(len(boxes), bool)})
    out = tmp_path / "data"; e2train.prepare_dirs(out)
    rows = [e2train.build_one((r["image_id"], r["file"], cond, str(root), r, str(out)))
            for r, cond in zip(recs, ["s4_blur", "clean", "s2_none"])]
    m = e2train.finish(rows, out, n_val=1)
    assert list(m.n_faces) == [1, 1, 0]
    # image written in the P1 form: bicubic x s of the degraded image, as the study pipeline
    lr, p = e2data.degrade(cv2.imread(str(root / "0--x/im0.jpg")), "s4_blur", "im0")
    ref = e2data.p1_input(lr, 4)
    got = cv2.imread(str(out / "yolo/images/train/im0.png"))
    assert np.array_equal(got, ref)
    assert np.array_equal(cv2.imread(str(out / "yolo/images/train/im1.png")), cv2.imread(str(root / "0--x/im1.jpg")))
    assert not (out / "yolo/images/train/im2.png").exists()      # no face -> not used
    lab = (out / "retina/label.txt").read_text().splitlines()
    assert lab[0] == "# im0.png" and lab[2] == "# im1.png" and len(lab) == 4
    assert (out / "retina/images/im0.png").exists()              # images/ next to label.txt (repo convention)
    assert len(list((out / "yolo/images/val").iterdir())) == 1


def test_build_shard_equals_build_one(tmp_path):
    """Training files made from the stored 18a shard are identical to rebuilding the image."""
    import tarfile
    root = tmp_path / "imgs"; (root / "0--x").mkdir(parents=True)
    rng = np.random.default_rng(1)
    recs = {}
    for k in range(4):
        cv2.imwrite(str(root / "0--x" / f"j{k}.jpg"), rng.integers(0, 255, (150, 200, 3), dtype=np.uint8))
        recs[f"j{k}"] = {"image_id": f"j{k}", "file": f"0--x/j{k}.jpg", "boxes": np.array([[30, 40, 90, 120.0]]),
                         "ignore": np.zeros(1, bool)}
    conds = ["s2_noise", "clean", "s4_motion", "s4_h264"]
    items = [e2data.process_one((i, recs[i]["file"], c, str(root))) for i, c in zip(sorted(recs), conds)]
    e2data.write_shard(items, tmp_path / "shard_000.tar")
    a, b = tmp_path / "a", tmp_path / "b"
    e2train.prepare_dirs(a); e2train.prepare_dirs(b)
    ra = e2train.build_shard((str(tmp_path / "shard_000.tar"), recs, str(a)))
    rb = [e2train.build_one((i, recs[i]["file"], c, str(root), recs[i], str(b))) for i, c in zip(sorted(recs), conds)]
    for x, y in zip(ra, rb):
        assert {k: v for k, v in x.items() if k != "boxes"} == {k: v for k, v in y.items() if k != "boxes"}
        assert np.allclose(x["boxes"], y["boxes"])
        f = f"yolo/images/train/{x['image_id']}.png"
        assert (a / f).read_bytes() == (b / f).read_bytes()
