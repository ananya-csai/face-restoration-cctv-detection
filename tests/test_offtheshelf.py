import numpy as np
import pytest

from frcd import offtheshelf as O
from frcd import pipeline as P
from tests.test_pipeline import StubDet


class FakeHelper:
    """Records the calls GFPGANer.enhance makes on facexlib's FaceRestoreHelper."""
    made = []
    def __init__(self, s, **kw):
        self.s, self.kw, self.calls = s, kw, []
        FakeHelper.made.append(self)
    def clean_all(self): self.calls.append("clean"); self.cropped_faces, self.restored = [], []
    def read_image(self, img): self.calls.append("read"); self.img = img
    def get_face_landmarks_5(self, **kw): self.calls.append(("lm", kw))
    def align_warp_face(self): self.calls.append("align"); self.cropped_faces = [np.full((512, 512, 3), 100, np.uint8)] * 2
    def add_restored_face(self, f): self.restored.append(f)
    def get_inverse_affine(self, p): self.calls.append("inv")
    def paste_faces_to_input_image(self, upsample_img=None):
        self.calls.append("paste"); assert upsample_img.shape[:2] == (self.img.shape[0] * self.s, self.img.shape[1] * self.s)
        return upsample_img


class FakeBG:
    scale = 2; weights = "bg"
    def __call__(self, img): return np.repeat(np.repeat(img, 2, 0), 2, 1)


class FakeNet:
    def __init__(self): self.kw = []
    def __call__(self, x, **kw):
        self.kw.append(kw); import torch
        return (torch.tanh(x + torch.randn_like(x) * 0.1 if kw.get("weight") is not None else x),)


class FakeFace:
    def __init__(self): self.net = FakeNet(); self.device = "cpu"; self.weights = "w"


def _make(name):
    return O.WholeImageRestorer(name, "/tmp", helper_cls=FakeHelper, bg=FakeBG(), face=FakeFace())


def test_follows_gfpganer_steps_and_sizes():
    img = (np.random.default_rng(0).random((50, 70, 3)) * 255).astype(np.uint8)
    for s in (2, 4):
        r = _make("gfpgan")
        out = r(img, s)
        assert out.shape == (50 * s, 70 * s, 3) and r.last_n_faces == 2
        h = r.helpers[s]
        assert h.kw["use_parse"] and h.kw["det_model"] == "retinaface_resnet50" and h.kw["crop_ratio"] == (1, 1)
        assert h.calls[:3] == ["clean", "read", ("lm", {"only_center_face": False, "eye_dist_threshold": 5})]
        assert h.calls[3:] == ["align", "inv", "paste"] and len(h.restored) == 2
        assert r.face.net.kw[0] == {"return_rgb": False, "weight": 0.5}          # official call, random noise on


def test_codeformer_call_and_repeatable_seed():
    img = (np.random.default_rng(1).random((40, 40, 3)) * 255).astype(np.uint8)
    r = _make("codeformer"); r(img, 2)
    assert r.face.net.kw[0] == {"w": 0.5, "adain": True}
    g = _make("gfpgan")
    g(img, 2); a = g.helpers[2].restored[0].copy()
    g(img, 2); b = g.helpers[2].restored[0].copy()
    np.testing.assert_array_equal(a, b)                    # seeded from the image: same input, same output


def test_restore_crop_matches_official_tensor_conversion():
    import torch
    crop = (np.random.default_rng(2).random((512, 512, 3)) * 255).astype(np.uint8)
    r = _make("codeformer")
    r.face.net = lambda x, **kw: (x,)                        # identity network
    out = r.restore_crop(crop)
    np.testing.assert_array_equal(out, crop)                 # [-1,1] round trip and BGR/RGB order are exact


def test_pipeline_p4_arms_and_downscaled_real_condition():
    img = (np.random.default_rng(3).random((200, 300, 3)) * 255).astype(np.uint8)
    class P4:
        last_n_faces = 3
        def __call__(self, im, s): self.got = (im.shape, s); return np.repeat(np.repeat(im, s, 0), s, 1)
    m = {"p4_gfpgan": P4(), "zerodce": lambda x: x}
    out = P.run_image(img, "real_down4_s4", "x", {"a": StubDet()}, m, arms=("P0", "P4_gfpgan"))
    assert m["p4_gfpgan"].got == ((50, 75, 3), 4) and out["params"]["down"] == 4
    want = np.array([60, 40, 120, 80])                        # back in original 300x200 pixels
    for k in (("P0", "a"), ("P4_gfpgan", "a")):
        np.testing.assert_allclose(out["dets"][k][0, :4], want, atol=2)
    assert out["p4_faces"] == {"P4_gfpgan": 3} and "P4_gfpgan|restore" in out["ms"]
    out = P.run_image(img, "real_lowlight_s2", "x", {"a": StubDet()}, m, arms=("P4_gfpgan", "LL_P4_gfpgan"))
    assert {("P4_gfpgan", "a"), ("LL_P4_gfpgan", "a")} <= set(out["dets"]) and set(out["p4_faces"]) == {"P4_gfpgan", "LL_P4_gfpgan"}


def test_first_call_equals_second_call_even_if_building_helper_uses_random_numbers():
    """Bug found in a CPU run with the real models (16 Dec): building the helper on the first call
    drew random numbers after seeding, so GFPGAN's noise differed between the first and later calls."""
    import torch
    class RandomInitHelper(FakeHelper):
        def __init__(self, s, **kw):
            torch.randn(1000)                      # like initialising network weights
            super().__init__(s, **kw)
    img = (np.random.default_rng(5).random((40, 40, 3)) * 255).astype(np.uint8)
    r = O.WholeImageRestorer("gfpgan", "/tmp", helper_cls=RandomInitHelper, bg=FakeBG(), face=FakeFace())
    r(img, 2); a = r.helpers[2].restored[0].copy()
    r(img, 2); b = r.helpers[2].restored[0].copy()
    np.testing.assert_array_equal(a, b)
