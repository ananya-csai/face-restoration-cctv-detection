import json
import shutil

import numpy as np
import pytest

from frcd import boxes, datasets, degrade, evaluate, runlog


# ---------------------------------------------------------------- boxes
def test_iou_basic():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(boxes.iou_matrix(a, b), [[1.0, 50 / 150, 0.0]])


# ------------------------------------------------------------- evaluation
GT = np.array([[0, 0, 20, 20], [100, 100, 110, 110]], float)


def test_perfect_detection_ap_one():
    dets = np.hstack([GT, [[0.9], [0.8]]])
    rec = evaluate.match_image(dets, GT, [False, False])
    assert rec.tp.tolist() == [True, True]
    assert evaluate.average_precision([rec]) == pytest.approx(1.0)


def test_false_positive_and_miss():
    dets = np.array([[0, 0, 20, 20, 0.9], [50, 50, 60, 60, 0.95]])
    rec = evaluate.match_image(dets, GT, [False, False])
    # sorted by score: FP first, then TP; one face missed
    assert rec.tp.tolist() == [False, True]
    assert rec.n_pos == 2
    ap = evaluate.average_precision([rec])
    assert ap == pytest.approx(0.5 * 0.5)  # recall reaches 0.5 at precision 0.5


def test_duplicate_detection_is_fp():
    dets = np.array([[0, 0, 20, 20, 0.9], [1, 1, 21, 21, 0.8]])
    rec = evaluate.match_image(dets, GT[:1], [False])
    assert rec.tp.tolist() == [True, False]


def test_ignored_face_not_counted():
    dets = np.array([[100, 100, 110, 110, 0.9]])
    rec = evaluate.match_image(dets, GT, [False, True])
    assert len(rec.tp) == 0 and rec.n_pos == 1


def test_size_bin_rules():
    # GT heights 20 and 10; bin 16-32 keeps only the first
    dets = np.array([[0, 0, 20, 20, 0.9], [100, 100, 110, 110, 0.8], [200, 200, 205, 205, 0.7]])
    rec = evaluate.match_image(dets, GT, [False, False], size_range=(16, 32))
    assert rec.n_pos == 1
    # det on the 10-px face overlaps an ignored face -> dropped; 5-px FP is out of bin -> dropped
    assert rec.tp.tolist() == [True]


def test_size_scale_uses_effective_height():
    rec = evaluate.match_image(np.zeros((0, 5)), GT, [False, False], size_range=(8, 16), size_scale=2)
    assert rec.n_pos == 1  # 20/2=10 in bin, 10/2=5 out


def test_fppi_threshold_and_operating_point():
    recs = [evaluate.match_image(np.array([[0, 0, 20, 20, 0.9], [50, 50, 60, 60, 0.5]]), GT, [False, False])]
    thr = evaluate.threshold_at_fppi(recs, 0.0)
    assert thr == pytest.approx(0.9)
    op = evaluate.operating_point(recs, thr)
    assert op["recall"] == pytest.approx(0.5) and op["fp_per_image"] == 0


def test_bootstrap_zero_diff_for_identical_arms():
    recs = [evaluate.match_image(np.hstack([GT, [[0.9], [0.4]]]), GT, [False, False]) for _ in range(20)]
    out = evaluate.paired_bootstrap_ap(recs, recs, n_boot=50)
    assert out["diff"] == 0 and out["ci_low"] == 0 and out["ci_high"] == 0


# --------------------------------------------------------------- datasets
WIDER_TXT = """0--Parade/0_Parade_a.jpg
2
10 20 30 40 0 0 0 0 0 0
5 5 0 10 0 0 0 0 0 0
0--Parade/0_Parade_b.jpg
0
0 0 0 0 0 0 0 0 0 0
1--Handshaking/1_H_c.jpg
1
1 2 3 4 0 0 0 1 0 0
"""


def test_wider_parser(tmp_path):
    p = tmp_path / "gt.txt"
    p.write_text(WIDER_TXT)
    recs = datasets.load_wider_annotations(p)
    assert [r["image_id"] for r in recs] == ["0_Parade_a", "0_Parade_b", "1_H_c"]
    np.testing.assert_allclose(recs[0]["boxes"], [[10, 20, 40, 60]])  # zero-width box dropped
    assert len(recs[1]["boxes"]) == 0
    assert recs[2]["ignore"].tolist() == [True]


def test_darkface_label(tmp_path):
    p = tmp_path / "1.txt"
    p.write_text("2\n10 20 30 40\n50 60 70 80\n")
    np.testing.assert_allclose(datasets.load_darkface_label(p), [[10, 20, 30, 40], [50, 60, 70, 80]])


def test_subset_is_deterministic_and_split():
    rng = np.random.default_rng(0)
    recs = []
    for i in range(400):
        h = rng.uniform(5, 200)
        b = np.array([[0, 0, h, h]])
        recs.append({"image_id": f"im{i}", "file": f"x/im{i}.jpg", "boxes": b, "ignore": np.array([False])})
    a = datasets.select_wider_subset(recs, n_total=80, n_val=20, seed=1)
    b = datasets.select_wider_subset(recs, n_total=80, n_val=20, seed=1)
    assert a.equals(b)
    assert len(a) == 80 and (a["split"] == "val").sum() == 20
    assert a["bin"].value_counts().min() == 20


# -------------------------------------------------------------- degrade
@pytest.fixture
def img():
    rng = np.random.default_rng(0)
    x = (rng.uniform(0, 255, (96, 128, 3))).astype(np.uint8)
    return cv2_blur(x)


def cv2_blur(x):
    import cv2
    return cv2.GaussianBlur(x, (0, 0), 2)


@pytest.mark.parametrize("cond", [c for c in degrade.CONDITIONS
                                  if "h264" not in c and "compound" not in c])
def test_degrade_shapes_and_determinism(img, cond):
    a, pa = degrade.degrade(img, cond, "id1")
    b, pb = degrade.degrade(img, cond, "id1")
    s = pa["scale"]
    assert a.shape == (96 // s, 128 // s, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b) and pa == pb
    c, _ = degrade.degrade(img, cond, "id2")
    if pa["factor"] in ("noise", "lowlight"):
        assert not np.array_equal(a, c)


def test_lowlight_darkens(img):
    lr, p = degrade.degrade(img, "s2_lowlight", "id1")
    ref = degrade.downscale(img, 2)
    assert lr.mean() < 0.7 * ref.mean()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
@pytest.mark.parametrize("cond", ["s2_h264", "s4_compound"])
def test_h264_and_compound(img, cond):
    lr, p = degrade.degrade(img, cond, "id1")
    assert lr.shape[:2] == (96 // p["scale"], 128 // p["scale"])
    json.dumps(p)  # params must be loggable


# ---------------------------------------------------------------- runlog
def test_runlog_resume(tmp_path):
    f = tmp_path / "log.jsonl"
    runlog.append(f, {"image_id": "a", "dets": np.zeros((1, 5))})
    with open(f, "a") as fh:
        fh.write('{"image_id": "b", "de')  # half-written line after a disconnect
    assert runlog.done_ids(f) == {"a"}
    assert runlog.dets_by_id(f)["a"].shape == (1, 5)


# ------------------------------------------------------- detector wrappers
def test_scrfd_canvas_and_box_mapping():
    from frcd import detectors

    class FakeModel:
        def detect(self, canvas, input_size, max_num, det_thresh):
            self.seen = (canvas.shape, input_size)
            # one face inside the image, one centred in the black padding
            return (np.array([[10, 10, 50, 50, 0.9], [700, 700, 760, 760, 0.8]], np.float32),
                    np.zeros((2, 5, 2), np.float32))

    d = detectors.SCRFD10G.__new__(detectors.SCRFD10G)
    d.model = FakeModel()
    img = np.zeros((480, 600, 3), np.uint8)          # fits the 640 canvas, scale 1
    dets, kps = d.detect(img, 0.02)
    assert d.model.seen == ((640, 640, 3), (640, 640))
    np.testing.assert_allclose(dets, [[10, 10, 50, 50, 0.9]], rtol=1e-6)

    big = np.zeros((1500, 2000, 3), np.uint8)          # capped to 1024 long side
    dets, _ = d.detect(big, 0.02)
    np.testing.assert_allclose(dets[0, :4], np.array([10, 10, 50, 50]) * 2000 / 1024, rtol=1e-6)


def test_pick_chokepoint_prefixes():
    from frcd.colab import pick_chokepoint
    files = [{"key": k, "size": 1, "url": "u"} for k in
             ["README.txt", "groundtruth.zip", "P1E_S1.tar.xz", "P1E_S2.tar.xz", "P2E_S1.tar.xz", "P1L_S1.tar.xz"]]
    got = [f["key"] for f in pick_chokepoint(files)]
    assert got == ["README.txt", "groundtruth.zip", "P1E_S1.tar.xz", "P2E_S1.tar.xz"]


def test_extract_local_two_archives_same_folder(tmp_path):
    """WIDER images and annotations are two zips extracted into one folder;
    the second must not be skipped because the first left a marker."""
    import zipfile
    from frcd import colab

    a, b = tmp_path / "a.zip", tmp_path / "b.zip"
    with zipfile.ZipFile(a, "w") as z:
        z.writestr("A/one.txt", "1")
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("B/two.txt", "2")
    root = tmp_path / "local"
    colab.extract_local(a, "same", local_root=root)
    colab.extract_local(b, "same", local_root=root)
    assert (root / "same" / "A" / "one.txt").exists()
    assert (root / "same" / "B" / "two.txt").exists()


def test_apply_wider_keep_ignores_faces_outside_list():
    from frcd import datasets

    recs = [{"image_id": "a", "boxes": np.array([[10, 10, 30, 30], [0, 0, 5, 5], [50, 50, 70, 70]], float),
             "ignore": np.array([False, False, True])}]
    official = [{"name": "a", "boxes": np.array([[10, 10, 20, 20], [0, 0, 5, 5], [50, 50, 20, 20]], float),
                 "keep": {"hard": np.array([0, 2])}}]
    info = datasets.apply_wider_keep(recs, official)
    assert recs[0]["ignore"].tolist() == [False, True, True]   # tiny face now ignored; invalid stays ignored
    assert info == {"kept_faces_matched": 1, "kept_faces_in_list": 2, "newly_ignored": 1}


def test_scrfd_real_data_cap_2048():
    from frcd import detectors

    class FakeModel:
        def detect(self, canvas, input_size, max_num, det_thresh):
            self.seen = canvas.shape
            return np.array([[10, 10, 50, 50, 0.9]], np.float32), np.zeros((1, 5, 2), np.float32)

    d = detectors.SCRFD10G.__new__(detectors.SCRFD10G)
    d.model = FakeModel()
    d.max_side = detectors.MAX_SIDE_REAL
    dets, _ = d.detect(np.zeros((1440, 2160, 3), np.uint8), 0.02)   # DARK FACE x2
    assert d.model.seen == (2048, 2048, 3)
    np.testing.assert_allclose(dets[0, :4], np.array([10, 10, 50, 50]) * 2160 / 2048, rtol=1e-6)


def test_yolo5face_padding_and_box_mapping():
    import torch
    from frcd import detectors

    assert detectors.yolo5face_pad(480, 600) == (16, 16, 20, 20)   # padded to 512 x 640

    class FakeNet:
        def __call__(self, t):
            self.shape = tuple(t.shape)
            return [None]

    d = detectors.YOLO5Face.__new__(detectors.YOLO5Face)
    d.model, d.device, d.input_size = FakeNet(), "cpu", None
    # one face at (100,50)-(140,100) in the padded tensor; landmarks all at (120,70)
    row = [100, 50, 140, 100, 0.9] + [120, 70] * 5 + [0]
    d.nms = lambda pred, thr, iou: [torch.tensor([row], dtype=torch.float32)]
    dets, kps = d.detect(np.zeros((480, 600, 3), np.uint8), 0.02)
    assert d.model.shape == (1, 3, 512, 640)
    np.testing.assert_allclose(dets[0], [80, 34, 120, 84, 0.9], atol=1e-4)   # minus left 20, top 16
    np.testing.assert_allclose(kps[0, 0], [100, 54], atol=1e-4)
    d.input_size = 640                                                       # published setting
    dets, _ = d.detect(np.zeros((480, 600, 3), np.uint8), 0.02)
    g = 640 / 600
    top, _, left, _ = detectors.yolo5face_pad(512, 640)
    np.testing.assert_allclose(dets[0, :4], [(100 - left) / g, (50 - top) / g, (140 - left) / g, (100 - top) / g],
                               atol=1e-4)


def test_numpy_dtype_classes_allow_weights_only_load(tmp_path):
    """The YOLO5Face checkpoint pickles numpy dtypes; the weights-only loader must accept them."""
    import torch
    from frcd import detectors
    try:
        from numpy._core import multiarray as ma
    except ImportError:
        from numpy.core import multiarray as ma
    f = tmp_path / "x.pt"
    torch.save({"dt": np.dtype("float64"), "v": np.float64(1.5), "arr": np.arange(3.0)}, f)
    allowed = [np.ndarray, np.dtype, (ma._reconstruct, "numpy.core.multiarray._reconstruct"),
               (ma.scalar, "numpy.core.multiarray.scalar"), ma._reconstruct, ma.scalar] + detectors.numpy_dtype_classes()
    with torch.serialization.safe_globals(allowed):
        ck = torch.load(f, weights_only=True)
    assert ck["dt"] == np.dtype("float64") and float(ck["v"]) == 1.5
