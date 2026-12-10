import numpy as np

from frcd import pipeline as P
from frcd.restore import FFHQ_TEMPLATE_512


class StubDet:
    """Finds one 'face' at a fixed place in relative coordinates (20%-40% of width/height)."""

    def __init__(self, score=0.9):
        self.score = score

    def detect(self, img, thr):
        h, w = img.shape[:2]
        box = np.array([[0.2 * w, 0.2 * h, 0.4 * w, 0.4 * h, self.score]])
        k = (FFHQ_TEMPLATE_512 / 512.0 * 0.2 + 0.2) * np.array([w, h])
        return box, k[None]


class StubRestorer:
    def __call__(self, faces, w=0.5, **kw):
        return [f.copy() for f in faces]


def test_all_arms_return_boxes_in_original_coordinates():
    img = (np.random.default_rng(0).random((200, 300, 3)) * 255).astype(np.uint8)
    models = {"esr4": lambda lr: np.repeat(np.repeat(lr, 4, 0), 4, 1),
              "gfpgan": StubRestorer(), "codeformer": StubRestorer()}
    dets = {"a": StubDet(0.9), "b": StubDet(0.8)}
    out = P.run_image(img, "s4_none", "img1", dets, models, cand_mode="union")
    want = np.array([60, 40, 120, 80])                 # 20%-40% of the ORIGINAL 300x200 image
    assert set(out["dets"]) == {(arm, d) for arm in ("P0", "P1", "P2", "P3_gfpgan", "P3_codeformer_0.5")
                                for d in ("a", "b")}
    for key, d in out["dets"].items():
        np.testing.assert_allclose(d[0, :4], want, atol=1.5, err_msg=str(key))
    assert len(out["cands"]["union"]) == 1              # the two detectors' candidates merged


def test_own_mode_keeps_candidates_per_detector():
    img = np.zeros((100, 100, 3), np.uint8)
    models = {"gfpgan": StubRestorer()}
    out = P.run_image(img, "s2_none", "x", {"a": StubDet(0.9), "b": StubDet(0.03)}, models,
                      arms=("P1", "P3_gfpgan"), cand_mode="own")
    assert len(out["cands"]["a"]) == 1 and len(out["cands"]["b"]) == 0   # 0.03 < 0.05 threshold


def test_merge_candidates_cap_and_nms():
    d1 = np.array([[0, 0, 10, 10, 0.9], [50, 50, 60, 60, 0.2]])
    d2 = np.array([[1, 1, 11, 11, 0.95], [80, 80, 90, 90, 0.04]])
    k = np.zeros((2, 5, 2))
    d, kk = P.merge_candidates([(d1, k), (d2, k)], thr=0.05, max_n=100)
    assert d[:, 4].tolist() == [0.95, 0.2]
    d, _ = P.merge_candidates([(d1, k), (d2, k)], thr=0.05, max_n=1)
    assert len(d) == 1


def test_low_light_factorial_arms():
    img = (np.random.default_rng(0).random((120, 160, 3)) * 255).astype(np.uint8)
    models = {"esr2": lambda lr: np.repeat(np.repeat(lr, 2, 0), 2, 1),
              "gfpgan": StubRestorer(), "codeformer": StubRestorer(), "zerodce": lambda lr: lr}
    dets = {"a": StubDet(0.9), "b": StubDet(0.8)}
    arms = ("P0", "P1", "P2", "P3_gfpgan", "LL_P0", "LL_P1", "LL_P2", "LL_P3_gfpgan")
    out = P.run_image(img, "s2_lowlight", "x", dets, models, arms=arms)
    want = {(a, d) for a in arms for d in ("a", "b")}
    assert set(out["dets"]) == want
    assert set(out["cands"]) == {"a", "b", "LL_a", "LL_b"}   # own mode: per detector


def test_p3_split_kinds_and_identity():
    from frcd import diagnostics as D
    from frcd.restore import IdentityRestorer
    img = (np.random.default_rng(0).random((200, 300, 3)) * 255).astype(np.uint8)
    gt = np.array([[60, 40, 120, 80]])           # where StubDet finds its face (original pixels)
    out = D.p3_split(img, "s2_none", "x", StubDet(0.9), IdentityRestorer(), gt, np.array([False]))
    assert out["n"] == {"all": 1, "face": 1, "bg": 0}
    for k in ("P1", "P3_all", "P3_face_only", "P3_bg_only"):
        np.testing.assert_allclose(out[k][0, :4], gt[0], atol=1.5)
    f, b = D.candidate_kinds(np.array([[0, 0, 10, 10, 1.0], [60, 40, 120, 80, 1.0]]), gt, np.array([False]))
    assert list(f) == [False, True] and list(b) == [True, False]
    f, b = D.candidate_kinds(np.array([[60, 40, 120, 80, 1.0]]), gt, np.array([True]))   # ignored face
    assert list(f) == [False] and list(b) == [False]


def test_real_condition_has_no_damage():
    img = (np.random.default_rng(1).random((100, 120, 3)) * 255).astype(np.uint8)
    models = {"esr2": lambda lr: np.repeat(np.repeat(lr, 2, 0), 2, 1), "gfpgan": StubRestorer()}
    out = P.run_image(img, "real_s2", "y", {"a": StubDet(0.9)}, models, arms=("P0", "P1", "P2", "P3_gfpgan"))
    assert out["lr_hw"] == (100, 120)
    np.testing.assert_allclose(out["dets"][("P0", "a")][0, :4], [24, 20, 48, 40], atol=1e-6)


def test_oracle_arm_restores_only_true_faces():
    img = (np.random.default_rng(2).random((200, 300, 3)) * 255).astype(np.uint8)
    models = {"gfpgan": StubRestorer()}
    gt_hit = (np.array([[60, 40, 120, 80]]), np.array([False]))      # StubDet's face, original pixels
    gt_miss = (np.array([[200, 150, 260, 190]]), np.array([False]))
    for gt, n in ((gt_hit, 1), (gt_miss, 0)):
        out = P.run_image(img, "s2_none", "z", {"a": StubDet(0.9)}, models, arms=("P1", "P3o_gfpgan"), gt=gt)
        assert out["oracle_n"]["P3o_gfpgan|a"] == n
        assert ("P3o_gfpgan", "a") in out["dets"]
    import pytest
    with pytest.raises(ValueError):
        P.run_image(img, "s2_none", "z", {"a": StubDet(0.9)}, models, arms=("P3o_gfpgan",))
