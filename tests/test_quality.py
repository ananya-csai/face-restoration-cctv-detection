import numpy as np
import pandas as pd
import pytest

from frcd import quality as Q
from frcd import boxes as B


def test_face_boxes_filter_and_enlarge():
    b = np.array([[10, 10, 30, 40], [50, 50, 54, 55], [60, 10, 100, 70]], float)   # heights 30, 5, 60
    ig = np.array([False, False, True])
    out = Q.face_boxes(b, ig, s=2, W=200, H=100)
    assert out.tolist() == [[8, 7, 32, 43]]          # small face (5/2 px) and ignored face dropped; x1.2


def test_psnr_ssim_basic():
    rng = np.random.default_rng(0)
    a = (rng.random((40, 40, 3)) * 255).astype(np.uint8)
    assert Q.psnr(a, a) == float("inf") and Q.ssim(a, a) == pytest.approx(1.0)
    b = np.clip(a.astype(int) + 10, 0, 255).astype(np.uint8)
    assert 20 < Q.psnr(a, b) < 40 and Q.ssim(a, b) < 1
    assert Q.ssim(a[:9, :9], b[:9, :9]) <= 1          # small crops work (odd window <= side)


def test_score_image_resizes_and_counts():
    class FakeLP:
        def __call__(self, a, b, size=None):
            assert a.shape == b.shape and (size is None or a.shape[:2] == (size, size) or True)
            return float(np.abs(a.astype(float) - b).mean() / 255)
    rng = np.random.default_rng(1)
    hr = (rng.random((100, 150, 3)) * 255).astype(np.uint8)
    out = hr[:-1, :-1]                                  # one pixel smaller, like w*s rounding
    r = Q.score_image(hr, out, np.array([[10, 10, 40, 40]]), FakeLP())
    assert r["n_faces"] == 1 and np.isfinite(r["face_psnr"]) and np.isfinite(r["img_lpips"])
    r = Q.score_image(hr, hr, np.zeros((0, 4), int), FakeLP())
    assert r["n_faces"] == 0 and np.isnan(r["face_psnr"]) and r["img_psnr"] == float("inf")


def test_background_box_avoids_faces_and_template_fits():
    rng = np.random.default_rng(2)
    faces = np.array([[0, 0, 150, 100]], float)
    for _ in range(50):
        b = Q.background_box(faces, 300, 200, rng)
        assert b is not None and B.iou_matrix(b[None], faces).max() == 0
        assert 16 <= b[2] - b[0] <= 64 and b[2] <= 300 and b[3] <= 200
    k = Q.template_kps([100, 50, 164, 114])
    assert k.shape == (1, 5, 2) and (k[0, :, 0] > 100).all() and (k[0, :, 0] < 164).all()
    assert k[0, 0, 1] < k[0, 3, 1]                     # eyes above mouth
    assert Q.background_box(faces, 10, 10, rng) is None


def test_hit():
    box = [10, 10, 50, 50]
    assert Q.hit(np.array([[12, 11, 49, 52, 0.9]]), box, 0.5)
    assert not Q.hit(np.array([[12, 11, 49, 52, 0.3]]), box, 0.5)
    assert not Q.hit(np.array([[100, 100, 140, 140, 0.9]]), box, 0.5)
    assert not Q.hit(np.zeros((0, 5)), box, 0.5)


def test_lowlight_stats_orders_dark_and_noisy():
    rng = np.random.default_rng(3)
    base = (rng.random((200, 200, 3)) * 120 + 60).astype(np.uint8)
    base = __import__("cv2").GaussianBlur(base, (15, 15), 5)
    dark = (base * 0.2).astype(np.uint8)
    noisy = np.clip(base.astype(int) + rng.normal(0, 20, base.shape), 0, 255).astype(np.uint8)
    a, d, n = Q.lowlight_stats(base), Q.lowlight_stats(dark), Q.lowlight_stats(noisy)
    assert d["mean_luma"] < a["mean_luma"] and n["noise_sigma"] > a["noise_sigma"]


def test_h6_table_detects_planted_correlation():
    rng = np.random.default_rng(4)
    conds = [f"c{i}" for i in range(14)]
    rows, mrows = [], []
    for c in conds:
        for det in ("d1", "d2"):
            mrows.append({"cond": c, "arm": "P1", "det": det, "ap50": 0.5})
        for arm in ("P2", "P3_x"):
            q = rng.random()
            for det in ("d1", "d2"):
                rows.append({"arm": arm, "det": "all" if arm == "P2" else det, "cond": c,
                             "face_psnr": q, "face_ssim": q, "face_lpips": -q})
                dap = q * 0.2 if det == "d1" else rng.normal(0, 0.05)       # d1: strong link, d2: none
                mrows.append({"cond": c, "arm": arm, "det": det, "ap50": 0.5 + dap})
    t = Q.h6_table(pd.DataFrame(rows).drop_duplicates(), pd.DataFrame(mrows).drop_duplicates(["cond", "arm", "det"]),
                   ("P2", "P3_x"), n_boot=200)
    r1 = t[(t.det == "d1") & (t.metric == "face_psnr")].iloc[0]
    assert r1.rho > 0.5 and not r1.weak and r1.n_cells == 28
    assert t[(t.det == "d1") & (t.metric == "face_lpips")].iloc[0].rho < -0.5


def test_long_side_never_enlarges():
    a = np.zeros((96, 128, 3), np.uint8)
    assert Q.long_side(a, 1024).shape == (96, 128, 3)
    assert Q.long_side(np.zeros((1000, 2000, 3), np.uint8), 512).shape == (256, 512, 3)


def test_h6_table_has_no_all_detector_row():
    q = pd.DataFrame([{"arm": "P2", "det": "all", "cond": f"c{i}", "face_psnr": i, "face_ssim": i, "face_lpips": -i} for i in range(5)] +
                     [{"arm": "P3_x", "det": "d1", "cond": f"c{i}", "face_psnr": i, "face_ssim": i, "face_lpips": -i} for i in range(5)])
    m = pd.DataFrame([{"cond": f"c{i}", "arm": a, "det": "d1", "ap50": 0.5 + (0 if a == "P1" else i / 100)}
                      for i in range(5) for a in ("P1", "P2", "P3_x")])
    t = Q.h6_table(q, m, ("P2", "P3_x"), n_boot=50)
    assert set(t.det) == {"d1"} and (t.n_cells == 10).all()
