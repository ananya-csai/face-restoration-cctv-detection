"""P4: face restoration used "off the shelf", on the whole image (DECISIONS 10.9 A).

This is how GFPGAN's official `GFPGANer.enhance` (gfpgan 1.3.8, used by `inference_gfpgan.py`
with its default options) restores an image: its own face finder (facexlib RetinaFace, score >= 0.97,
eyes >= 5 px apart), aligned 512x512 crops, the face restorer, the background upscaled by
Real-ESRGAN x2plus (tile 400, fp16, then resized to x s with Lanczos if s != 2) and the faces pasted
back with facexlib's face-parsing mask. The steps are copied from the official code; the networks
are our vendored copies with the official weights (basicsr does not build on Colab's Python 3.13).

The same helper is used for CodeFormer (w = 0.5), so that P4_gfpgan and P4_codeformer differ only in
the restorer. GFPGAN keeps its official random noise (`randomize_noise=True`); the random state is
seeded from the input image so that a run can be repeated exactly.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch

from .restore import FaceRestorer, RealESRGAN

DET_THRESHOLD_NOTE = "facexlib FaceRestoreHelper.get_face_landmarks_5 uses score 0.97"


def image_seed(img: np.ndarray) -> int:
    return int(hashlib.md5(np.ascontiguousarray(img).tobytes()).hexdigest()[:8], 16)


def background_x(bg: RealESRGAN, img: np.ndarray, s: int) -> np.ndarray:
    """RealESRGANer.enhance(img, outscale=s) with the x2plus model."""
    out = bg(img)
    if s != bg.scale:
        h, w = img.shape[:2]
        out = cv2.resize(out, (int(w * s), int(h * s)), interpolation=cv2.INTER_LANCZOS4)
    return out


class WholeImageRestorer:
    """Callable (image BGR uint8, s) -> restored image of size x s. `last_n_faces` = faces it restored."""

    def __init__(self, name: str, weights_dir, device=None, w: float = 0.5, helper_cls=None, bg=None, face=None):
        assert name in ("gfpgan", "codeformer")
        self.name, self.w = name, w
        self.weights_dir = str(weights_dir)
        self.face = face or FaceRestorer(name, weights_dir, device)
        self.device = self.face.device
        self.bg = bg or RealESRGAN(2, weights_dir, device, half=True, tile=400)
        self._helper_cls = helper_cls
        self.helpers = {}
        self.last_n_faces = 0
        self.weights = {"restorer": str(self.face.weights), "background": str(self.bg.weights)}

    def helper(self, s: int):
        if s not in self.helpers:
            cls = self._helper_cls
            if cls is None:
                from facexlib.utils.face_restoration_helper import FaceRestoreHelper as cls
            self.helpers[s] = cls(s, face_size=512, crop_ratio=(1, 1), det_model="retinaface_resnet50",
                                  save_ext="png", use_parse=True, device=self.device,
                                  model_rootpath=self.weights_dir)
        return self.helpers[s]

    @torch.no_grad()
    def restore_crop(self, crop: np.ndarray) -> np.ndarray:
        x = torch.from_numpy((crop / 255.0).astype(np.float32)[..., ::-1].copy()).permute(2, 0, 1)
        x = ((x - 0.5) / 0.5).unsqueeze(0).to(self.device)
        if self.name == "gfpgan":
            y = self.face.net(x, return_rgb=False, weight=0.5)[0]        # official: random noise on
        else:
            y = self.face.net(x, w=self.w, adain=True)[0]
        y = y.squeeze(0).float().detach().cpu().clamp_(-1, 1)
        y = ((y + 1) / 2).numpy().transpose(1, 2, 0)[..., ::-1]
        return (y * 255.0).round().astype(np.uint8)

    def __call__(self, img: np.ndarray, s: int) -> np.ndarray:
        h = self.helper(s)          # built before seeding: building it draws random numbers (weight init)
        seed = image_seed(img)
        torch.manual_seed(seed)
        np.random.seed(seed % (2 ** 32))
        h.clean_all()
        h.read_image(img)
        h.get_face_landmarks_5(only_center_face=False, eye_dist_threshold=5)
        h.align_warp_face()
        for crop in h.cropped_faces:
            h.add_restored_face(self.restore_crop(crop))
        self.last_n_faces = len(h.cropped_faces)
        bg = background_x(self.bg, img, s)
        h.get_inverse_affine(None)
        return h.paste_faces_to_input_image(upsample_img=bg)
