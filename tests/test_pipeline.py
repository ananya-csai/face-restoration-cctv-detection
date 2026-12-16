import numpy as np
from frcd import pipeline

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


def _rules(const=None):
    e = {"n": 1, "n_pos": 1, "mean": [0, 0, 0], "std": [1, 1, 1]}
    if const is None:
        e["logistic"] = {"coef": [-1.0, 0.0, 0.0], "intercept": 3.0}     # restore if log h < 3 (h < 20 px)
    else:
        e["constant"] = const
    return {"rules": {f"{r}|a": dict(e) for r in ("gfpgan", "codeformer_0.5")}}


def test_gated_arm_matches_p3_or_p1_for_constant_rules():
    img = (np.random.default_rng(3).random((120, 160, 3)) * 255).astype(np.uint8)

    class Brighten:
        def __call__(self, faces, w=0.5, **kw):
            return [np.clip(f.astype(int) + 60, 0, 255).astype(np.uint8) for f in faces]

    class ScoreByBrightness(StubDet):
        def detect(self, im, thr):
            b, k = super().detect(im, thr)
            b = b.copy(); b[:, 4] = im.mean() / 255.0
            return b, k

    base = {"esr2": lambda lr: np.repeat(np.repeat(lr, 2, 0), 2, 1), "gfpgan": Brighten(), "codeformer": Brighten()}
    arms = ("P1", "P3_gfpgan", "P3g_gfpgan", "P3g_codeformer_0.5")
    on = pipeline.run_image(img, "s2_none", "x", {"a": ScoreByBrightness()}, dict(base, h7_rules=_rules(True)), arms=arms)
    off = pipeline.run_image(img, "s2_none", "x", {"a": ScoreByBrightness()}, dict(base, h7_rules=_rules(False)), arms=arms)
    np.testing.assert_allclose(on["dets"][("P3g_gfpgan", "a")], on["dets"][("P3_gfpgan", "a")])
    np.testing.assert_allclose(off["dets"][("P3g_gfpgan", "a")], off["dets"][("P1", "a")])
    assert on["gated_n"]["P3g_gfpgan|a"] == 1 and off["gated_n"]["P3g_gfpgan|a"] == 0
    assert not np.allclose(on["dets"][("P3_gfpgan", "a")][:, 4], on["dets"][("P1", "a")][:, 4])


def test_gated_arm_needs_rules_and_uses_box_height():
    import pytest
    img = (np.random.default_rng(4).random((120, 160, 3)) * 255).astype(np.uint8)
    base = {"esr2": lambda lr: np.repeat(np.repeat(lr, 2, 0), 2, 1), "gfpgan": StubRestorer(), "codeformer": StubRestorer()}
    with pytest.raises(ValueError, match="h7_rules"):
        pipeline.run_image(img, "s2_none", "x", {"a": StubDet()}, base, arms=("P3g_gfpgan",))
    c = np.array([[0, 0, 10, 10, .5], [0, 0, 40, 40, .5]], float)          # heights 10 and 40 px
    assert pipeline.h7_gate(_rules(), "P3g_gfpgan", "a", c, [1.0, 1.0]).tolist() == [True, False]
    assert pipeline.h7_gate(_rules(), "P3g_codeformer_0.5", "a", c, [1.0, 1.0]).tolist() == [True, False]


def test_oracle_reuses_p3_crops_when_restorer_asks():
    """DECISIONS 10.7a: for a stochastic, slow restorer (DifFace) P3o pastes the crops P3 restored."""
    class Counting:
        oracle_reuses_p3 = True
        def __init__(self): self.calls = 0; self.n = 0
        def __call__(self, faces, w=0.5, **kw):
            self.calls += 1; self.n += len(faces)
            return [np.full_like(f, 10 * self.calls) for f in faces]   # output depends on the call
    img = (np.random.default_rng(3).random((200, 300, 3)) * 255).astype(np.uint8)
    gt_hit = (np.array([[60, 40, 120, 80]]), np.array([False]))
    r = Counting()
    out = P.run_image(img, "s2_none", "z", {"a": StubDet(0.9)}, {"gfpgan": r},
                      arms=("P1", "P3_gfpgan", "P3o_gfpgan"), gt=gt_hit)
    assert r.calls == 1 and r.n == 1                      # restored once, reused for the oracle arm
    assert out["reused"]["P3o_gfpgan|a"] == 1 and out["oracle_n"]["P3o_gfpgan|a"] == 1
    np.testing.assert_array_equal(out["dets"][("P3_gfpgan", "a")], out["dets"][("P3o_gfpgan", "a")])
    # oracle with no true face: nothing pasted, no restorer call
    r2 = Counting()
    gt_miss = (np.array([[200, 150, 260, 190]]), np.array([False]))
    out = P.run_image(img, "s2_none", "z", {"a": StubDet(0.9)}, {"gfpgan": r2},
                      arms=("P1", "P3_gfpgan", "P3o_gfpgan"), gt=gt_miss)
    assert r2.calls == 1 and out["reused"]["P3o_gfpgan|a"] == 0
    np.testing.assert_array_equal(out["dets"][("P1", "a")], out["dets"][("P3o_gfpgan", "a")])


def test_reuse_path_gives_same_p3_image_as_restore_candidates():
    """The split align/restore/paste path must equal restore_candidates exactly."""
    from frcd.restore import restore_candidates, align_faces, paste_faces
    img = (np.random.default_rng(4).random((240, 320, 3)) * 255).astype(np.uint8)
    _, k = StubDet().detect(img, 0.1)
    class Shift:
        def __call__(self, faces, w=0.5, **kw):
            return [np.clip(f.astype(int) + 37, 0, 255).astype(np.uint8) for f in faces]
    a = restore_candidates(img, k, Shift())
    crops, mats = align_faces(img, k)
    b = paste_faces(img, Shift()(crops), mats)
    np.testing.assert_array_equal(a, b)


def test_non_reusing_restorers_unchanged():
    class Counting:
        def __init__(self): self.calls = 0
        def __call__(self, faces, w=0.5, **kw):
            self.calls += 1
            return [f.copy() for f in faces]
    img = (np.random.default_rng(3).random((200, 300, 3)) * 255).astype(np.uint8)
    r = Counting()
    out = P.run_image(img, "s2_none", "z", {"a": StubDet(0.9)}, {"gfpgan": r},
                      arms=("P1", "P3_gfpgan", "P3o_gfpgan"), gt=(np.array([[60, 40, 120, 80]]), np.array([False])))
    assert r.calls == 2 and "reused" not in out
