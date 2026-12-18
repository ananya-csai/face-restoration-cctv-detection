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

MAX_SIDE = 1024          # synthetic WIDER conditions
MAX_SIDE_REAL = 2048     # real data (DARK FACE, ChokePoint) after x2 upscaling (DECISIONS 10.2)
SCRFD_CANVASES = (320, 640, 1024, 2048)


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
    max_side = MAX_SIDE

    def __init__(self, weights_dir: str | Path | None = None, device: str | None = None,
                 finetuned: str | Path | None = None):
        """finetuned: a state_dict saved by the E2 trainer (DECISIONS 10.9 E2), loaded with
        strict keys over the released weights; the detector is then named `retinaface_r50_e2`."""
        import torch
        from facexlib.detection import init_detection_model

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        root = str(weights_dir) if weights_dir else None
        self.model = init_detection_model("retinaface_resnet50", half=False,
                                          device=self.device, model_rootpath=root)
        self.model.eval()
        self.max_side = MAX_SIDE
        wdir = Path(root) if root else Path(__import__("facexlib").__file__).parent / "weights"
        cands = sorted(wdir.glob("detection_Resnet50*.pth"))
        self.weights = {"path": str(cands[0]), "sha256": sha256_file(cands[0])} if cands else {}
        if finetuned is not None:
            sd = torch.load(str(finetuned), map_location="cpu", weights_only=True)
            sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
            self.model.load_state_dict(sd, strict=True)
            self.model.eval()
            self.name = self.name + "_e2"
            self.weights = {"path": str(finetuned), "sha256": sha256_file(finetuned), "start": self.weights}

    def detect(self, img: np.ndarray, score_thr: float = 0.02):
        import torch

        x, r = cap_size(img, self.max_side)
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
    max_side = MAX_SIDE

    def __init__(self, onnx_path: str | Path, use_gpu: bool = True):
        from insightface import model_zoo

        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"] if use_gpu
                     else ["CPUExecutionProvider"])
        self.model = model_zoo.get_model(str(onnx_path), providers=providers)
        self.model.prepare(ctx_id=0 if use_gpu else -1, det_thresh=0.02)
        self.providers = self.model.session.get_providers()
        self.max_side = MAX_SIDE
        self.weights = {"path": str(onnx_path), "sha256": sha256_file(onnx_path)}

    def detect(self, img: np.ndarray, score_thr: float = 0.02):
        x, r = cap_size(img, self.max_side)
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


# YOLO5Face (Qi et al., ECCV Workshops 2022): a face detector built on the general
# YOLOv5 object detector, so a different design family from RetinaFace/SCRFD.
# Code: fork clibdev/yolov5-face (PyTorch >= 2.5 fixes) at a pinned commit; weights:
# original YOLOv5m-Face release, checked by SHA-256 and loaded with the weights-only
# unpickler (only the model classes listed below are allowed; a static scan of the
# pickle found no other globals).
YOLO5FACE_REPO = "https://github.com/clibdev/yolov5-face.git"
YOLO5FACE_COMMIT = "d3246815d8747d26a91bf980afef2485bc29f839"
YOLO5FACE_WEIGHTS = {
    "url": "https://github.com/clibdev/yolov5-face/releases/latest/download/yolov5m-face.pt",
    "file": "yolov5m-face.pt",
    "sha256": "ca90ccc1b76c06d330a501bdb2cba63d3740fd3ef39baea89c7acc602557a4a2",
}
YOLO5FACE_PUBLISHED_640 = (95.30, 93.76, 85.28)   # Easy, Medium, Hard (repo README, 640 input)


def yolo5face_pad(h: int, w: int, stride: int = 64):
    """Centred padding to a multiple of `stride`, as in the repo's letterbox."""
    H, W = int(np.ceil(h / stride) * stride), int(np.ceil(w / stride) * stride)
    dw, dh = (W - w) / 2, (H - h) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    return top, bottom, left, right


def numpy_dtype_classes() -> list:
    """numpy's dtype classes (numpy >= 1.25: numpy.dtypes.Float64DType, ...). Pickled
    numpy dtypes refer to them; they are plain type descriptors, safe to allow."""
    try:
        import numpy.dtypes as nd
    except ImportError:
        return []
    return [getattr(nd, n) for n in dir(nd) if n.endswith("DType") and isinstance(getattr(nd, n), type)]


class YOLO5Face:
    name = "yolo5face_m"
    max_side = MAX_SIDE

    def __init__(self, repo_dir: str | Path, weights_path: str | Path, device: str | None = None,
                 input_size: int | None = None, finetuned_sha256: str | None = None):
        """input_size=None: the image at its own resolution (our protocol, like the
        other detectors); input_size=640: long side resized to 640 (the published
        setting, used only for the reproduction check).
        finetuned_sha256: weights_path is our E2 checkpoint (DECISIONS 10.9 E2) with this
        SHA-256 (from its summary.json); the detector is then named `yolo5face_m_e2`."""
        import sys
        import torch

        sha = finetuned_sha256 or YOLO5FACE_WEIGHTS["sha256"]
        if sha256_file(weights_path) != sha:
            raise ValueError(f"{Path(weights_path).name} SHA-256 mismatch: expected {sha[:12]}...")
        if finetuned_sha256:
            self.name = self.name + "_e2"
        repo_dir = str(repo_dir)
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        from models import common, yolo  # noqa: the repo's own model code
        from utils.general import non_max_suppression_face

        allowed = [yolo.Model, yolo.Detect, common.Conv, common.C3, common.Bottleneck, common.SPP,
                   common.StemBlock, common.Concat, torch.nn.SiLU, torch.nn.BatchNorm2d,
                   torch.nn.ModuleList, torch.nn.Sequential, torch.nn.Conv2d, torch.nn.MaxPool2d,
                   torch.nn.Upsample, set, np.ndarray, np.dtype]
        try:
            from numpy._core import multiarray as _ma
        except ImportError:  # numpy < 2
            from numpy.core import multiarray as _ma
        # the checkpoint was pickled with numpy 1.x names; allow both spellings
        allowed += [(_ma._reconstruct, "numpy.core.multiarray._reconstruct"),
                    (_ma.scalar, "numpy.core.multiarray.scalar"), _ma._reconstruct, _ma.scalar]
        allowed += numpy_dtype_classes()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            with torch.serialization.safe_globals(allowed):
                ck = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        except Exception:
            if not finetuned_sha256:
                raise
            # our own E2 checkpoint (SHA-256 checked above against its run summary) may hold
            # objects outside the allow-list, depending on the training environment
            ck = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        self.model = ck["model"].float().fuse().eval().to(self.device)
        self.nms = non_max_suppression_face
        self.input_size = input_size
        self.max_side = MAX_SIDE
        self.weights = {"path": str(weights_path), "sha256": sha,
                        "code": f"{YOLO5FACE_REPO}@{YOLO5FACE_COMMIT}"}

    def detect(self, img: np.ndarray, score_thr: float = 0.02):
        import torch

        x, r = cap_size(img, self.max_side)
        h, w = x.shape[:2]
        if self.input_size:
            g = self.input_size / max(h, w)
            nh, nw = int(round(h * g)), int(round(w * g))
            im = cv2.resize(x, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nh, nw) != (h, w) else x
        else:
            g, nh, nw, im = 1.0, h, w, x
        top, bottom, left, right = yolo5face_pad(nh, nw)
        im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        t = torch.from_numpy(np.ascontiguousarray(im[..., ::-1].transpose(2, 0, 1))).to(self.device)
        t = (t.float() / 255.0)[None]
        with torch.no_grad():
            pred = self.model(t)[0]
            det = self.nms(pred, score_thr, 0.5)[0]
        det = (det.detach().float().cpu().numpy() if det is not None else np.zeros((0, 16))).astype(np.float64)
        dets = det[:, :5].copy()
        kps = det[:, 5:15].reshape(-1, 5, 2).copy()
        dets[:, [0, 2]] = (dets[:, [0, 2]] - left) / g
        dets[:, [1, 3]] = (dets[:, [1, 3]] - top) / g
        kps[..., 0] = (kps[..., 0] - left) / g
        kps[..., 1] = (kps[..., 1] - top) / g
        dets[:, [0, 2]] = dets[:, [0, 2]].clip(0, w)
        dets[:, [1, 3]] = dets[:, [1, 3]].clip(0, h)
        dets[:, :4] /= r
        kps /= r
        return dets, kps


def build_detector(name: str, weights_dir: str | Path, use_gpu: bool = True,
                   yolo5face_repo: str | Path = "/content/yolov5-face", input_size: int | None = None):
    weights_dir = Path(weights_dir)
    if name == RetinaFaceR50.name:
        return RetinaFaceR50(weights_dir=weights_dir / "facexlib",
                             device="cuda" if use_gpu else "cpu")
    if name == SCRFD10G.name:
        return SCRFD10G(weights_dir / "buffalo_l" / "det_10g.onnx", use_gpu=use_gpu)
    if name == YOLO5Face.name:
        return YOLO5Face(yolo5face_repo, weights_dir / "yolo5face" / YOLO5FACE_WEIGHTS["file"],
                         device="cuda" if use_gpu else "cpu", input_size=input_size)
    raise ValueError(f"unknown detector {name}")


def build_e2_detector(name: str, weights_dir: str | Path, e2_dir: str | Path, use_gpu: bool = True,
                      yolo5face_repo: str | Path = "/content/yolov5-face"):
    """E2 fine-tuned detector (DECISIONS 10.9 E2) from the notebook 18b output folder
    `e2_dir` (= outputs/e2_v1). The weights file must have the SHA-256 written in the
    run's summary.json, and the run must have finished all its planned epochs."""
    import json
    e2_dir, weights_dir = Path(e2_dir), Path(weights_dir)
    part = {"retinaface_r50_e2": "retinaface", "yolo5face_m_e2": "yolo5face"}[name]
    run = e2_dir / f"run_{part}" / part
    info = json.loads((run / "summary.json").read_text())
    planned = info.get("epochs")
    done = info.get("epochs_done", planned)
    if done != planned:
        raise ValueError(f"{name}: {done} of {planned} epochs finished")
    w = run / info["weights"]
    if part == "retinaface":
        if sha256_file(w) != info["sha256"]:
            raise ValueError(f"{w.name} SHA-256 differs from summary.json")
        d = RetinaFaceR50(weights_dir=weights_dir / "facexlib", device="cuda" if use_gpu else "cpu",
                          finetuned=w)
    else:
        d = YOLO5Face(yolo5face_repo, w, device="cuda" if use_gpu else "cpu",
                      finetuned_sha256=info["sha256"])
    d.weights["epochs"] = done
    return d


def timed_detect(det, img, score_thr: float = 0.02):
    t0 = time.perf_counter()
    d, k = det.detect(img, score_thr)
    return d, k, (time.perf_counter() - t0) * 1000.0
