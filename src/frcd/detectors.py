"""Pretrained face detectors behind one interface.

detect(img_bgr, score_thr) -> (dets (N,5) x1,y1,x2,y2,score ; kps (N,5,2))

Both detectors see the image at its own resolution (long side capped at
MAX_SIDE, DECISIONS.md section 2). Neither detector is allowed to upscale a
small image internally, because that would hide the very resolution effect the
study measures.

- RetinaFace-R50 via facexlib 0.3.0 (PyTorch), `use_origin_size=True`.
  Weights: facexlib release `detection_Resnet50_Final.pth`.
- SCRFD-10GF via insightface 2.1 (ONNX), `det_10g.onnx` from the buffalo_l
  pack. insightface pretrained models are for non-commercial research only.
  The image is pasted at scale 1 onto a square canvas of 320/640/1024 px, so
  SCRFD's own resize factor is exactly 1 and at most three ONNX sessions exist.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import cv2
import numpy as np

MAX_SIDE = 1024
SCRFD_CANVASES = (320, 640, 1024)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cap_size(img: np.ndarray, max_side: int = MAX_SIDE):
    """Downscale so the long side is <= max_side. Returns (image, factor applied)."""
    h, w = img.shape[:2]
    r = min(1.0, max_side / max(h, w))
    if r < 1.0:
        img = cv2.resize(img, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA)
    return img, r


class RetinaFaceR50:
    name = "retinaface_r50"

    def __init__(self, weights_dir: str | Path | None = None, device: str | None = None):
        import torch
        from facexlib.detection import init_detection_model

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        root = str(weights_dir) if weights_dir else None
        self.model = init_detection_model("retinaface_resnet50", half=False,
                                          device=self.device, model_rootpath=root)
        self.model.eval()
        wdir = Path(root) if root else Path(__import__("facexlib").__file__).parent / "weights"
        cands = sorted(wdir.glob("detection_Resnet50*.pth"))
        self.weights = {"path": str(cands[0]), "sha256": sha256_file(cands[0])} if cands else {}

    def detect(self, img: np.ndarray, score_thr: float = 0.02):
        import torch

        x, r = cap_size(img)
        with torch.no_grad():
            out = self.model.detect_faces(x, conf_threshold=score_thr, nms_threshold=0.4,
                                          use_origin_size=True)
        out = np.asarray(out, dtype=np.float64).reshape(-1, 15)
        dets = out[:, :5].copy()
        kps = out[:, 5:15].reshape(-1, 5, 2).copy()
        dets[:, :4] /= r
        kps /= r
        return dets, kps


class SCRFD10G:
    name = "scrfd_10g"

    def __init__(self, onnx_path: str | Path, use_gpu: bool = True):
        from insightface import model_zoo

        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"] if use_gpu
                     else ["CPUExecutionProvider"])
        self.model = model_zoo.get_model(str(onnx_path), providers=providers)
        self.model.prepare(ctx_id=0 if use_gpu else -1, det_thresh=0.02)
        self.providers = self.model.session.get_providers()
        self.weights = {"path": str(onnx_path), "sha256": sha256_file(onnx_path)}

    def detect(self, img: np.ndarray, score_thr: float = 0.02):
        x, r = cap_size(img)
        h, w = x.shape[:2]
        c = next(s for s in SCRFD_CANVASES if s >= max(h, w))
        canvas = np.zeros((c, c, 3), dtype=np.uint8)
        canvas[:h, :w] = x
        dets, kps = self.model.detect(canvas, input_size=(c, c), max_num=0, det_thresh=score_thr)
        dets = np.asarray(dets, dtype=np.float64).reshape(-1, 5)
        kps = (np.asarray(kps, dtype=np.float64).reshape(-1, 5, 2) if kps is not None
               else np.zeros((len(dets), 5, 2)))
        # drop anything centred in the black padding
        cx, cy = (dets[:, 0] + dets[:, 2]) / 2, (dets[:, 1] + dets[:, 3]) / 2
        keep = (cx < w) & (cy < h)
        dets, kps = dets[keep], kps[keep]
        dets[:, :4] /= r
        kps /= r
        return dets, kps


def build_detector(name: str, weights_dir: str | Path, use_gpu: bool = True):
    weights_dir = Path(weights_dir)
    if name == RetinaFaceR50.name:
        return RetinaFaceR50(weights_dir=weights_dir / "facexlib",
                             device="cuda" if use_gpu else "cpu")
    if name == SCRFD10G.name:
        return SCRFD10G(weights_dir / "buffalo_l" / "det_10g.onnx", use_gpu=use_gpu)
    raise ValueError(f"unknown detector {name}")


def timed_detect(det, img, score_thr: float = 0.02):
    t0 = time.perf_counter()
    d, k = det.detect(img, score_thr)
    return d, k, (time.perf_counter() - t0) * 1000.0
