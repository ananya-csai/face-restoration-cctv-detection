"""Tests for restore.py that need no downloaded weights (CPU, random weights).

The real weights were checked separately (8 Dec 2026): all five files load with
strict=True into the vendored networks, and GFPGAN / CodeFormer / Real-ESRGAN
give normal-looking faces on a GFPGAN sample image degraded x4.
"""

import numpy as np
import torch

from frcd import restore as R


def _face_landmarks(scale=0.2, shift=(40, 30)):
    return (R.FFHQ_TEMPLATE_512 * scale + np.array(shift, np.float32))[None]


def test_align_then_paste_identity_keeps_image():
    rng = np.random.default_rng(0)
    img = cv2_smooth((rng.random((200, 220, 3)) * 255).astype(np.uint8))
    kps = _face_landmarks()
    crops, mats = R.align_faces(img, kps)
    assert crops[0].shape == (512, 512, 3)
    out = R.paste_faces(img, crops, mats)      # paste back the unchanged crop
    x0, y0 = 40 + 0.2 * 230, 30 + 0.2 * 260     # well inside the face square
    core = (slice(int(y0), int(y0) + 30), slice(int(x0), int(x0) + 30))
    assert np.abs(out[core].astype(int) - img[core]).mean() < 3
    far = (slice(150, 200), slice(170, 220))     # outside the face: untouched
    assert np.array_equal(out[far], img[far])


def test_no_candidates_returns_copy():
    img = np.zeros((10, 10, 3), np.uint8)
    out = R.restore_candidates(img, np.zeros((0, 5, 2)), restorer=None)
    assert out is not img and np.array_equal(out, img)


def test_vendored_networks_build_and_run():
    from frcd.vendor.rrdbnet_arch import RRDBNet
    from frcd.vendor.zerodce_model import enhance_net_nopool

    x = torch.rand(1, 3, 16, 18)
    assert RRDBNet(3, 3, num_feat=8, num_block=1, num_grow_ch=4, scale=2)(x).shape == (1, 3, 32, 36)
    assert RRDBNet(3, 3, num_feat=8, num_block=1, num_grow_ch=4, scale=4)(x).shape == (1, 3, 64, 72)
    assert enhance_net_nopool()(x)[1].shape == x.shape


def test_weight_table_is_pinned():
    for name, (url, sha) in R.WEIGHTS.items():
        assert url.startswith("https://") and len(sha) == 64, name


def cv2_smooth(img):
    import cv2

    return cv2.GaussianBlur(img, (9, 9), 3)


def test_paste_faces_roi_equals_full_image_version():
    import time
    import numpy as np
    from frcd import restore as R
    rng = np.random.default_rng(3)
    img = (rng.random((768, 1024, 3)) * 255).astype(np.uint8)
    tmpl = R.FFHQ_TEMPLATE_512
    kps = []
    for cx, cy, sc in [(500, 400, 0.05), (30, 20, 0.04), (1010, 760, 0.06), (300, 600, 0.2), (700, 100, 0.012),
                       (512, 384, 0.8)]:
        kps.append((tmpl - 256) * sc + [cx, cy])
    crops, mats = R.align_faces(img, np.array(kps))
    faces = [(rng.random(c.shape) * 255).astype(np.uint8) for c in crops]
    t0 = time.perf_counter(); a = R.paste_faces(img, faces, mats); t1 = time.perf_counter()
    b = R._paste_faces_full(img, faces, mats); t2 = time.perf_counter()
    d = np.abs(a.astype(int) - b)
    # identical up to OpenCV's fixed-point rounding in warpAffine (1 grey level, ~1% of pixels)
    assert d.max() <= 1 and (d > 0).mean() < 0.03
    assert (t1 - t0) < (t2 - t1)


def test_identity_round_trip_small_faces_has_no_dark_halo():
    """Align -> unchanged crop -> paste must nearly reproduce the image, also for tiny faces."""
    import numpy as np
    import cv2
    from frcd import restore as R
    rng = np.random.default_rng(0)
    img = np.zeros((300, 400, 3), np.float32)
    for s in (2, 4, 8, 16):
        n = rng.random((300 // s + 1, 400 // s + 1, 3)).astype(np.float32)
        img += cv2.resize(n, (400, 300), interpolation=cv2.INTER_CUBIC)[:300, :400]
    img = (255 * (img - img.min()) / (img.max() - img.min())).astype(np.uint8)
    tm = R.FFHQ_TEMPLATE_512
    for face_px in (8, 16, 32, 64):
        sc = face_px / (tm[:, 0].max() - tm[:, 0].min()) * 0.5
        crops, mats = R.align_faces(img, ((tm - 256) * sc + [200, 150])[None])
        out = R.paste_faces(img, crops, mats)
        d = np.abs(out.astype(int) - img.astype(int)).astype(float)
        changed = d.sum(2) > 0
        assert d[changed].mean() < 3.0, (face_px, d[changed].mean())
