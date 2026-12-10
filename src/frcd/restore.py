"""Restoration models used as plug-ins in front of the detectors.

P2  : Real-ESRGAN x2plus / x4plus on the whole image.
P3  : face restoration (GFPGAN v1.4, CodeFormer) on candidate faces found by the
      detector, aligned with the detector's own 5 landmarks, then pasted back.
LL  : Zero-DCE low-light enhancement.

The network code is vendored in `frcd/vendor/` (basicsr does not build on
Colab's Python 3.13). Weights are downloaded from the official releases and
checked with SHA-256. Licences: docs/licences.md. Weights are never committed.

All functions take and return BGR uint8 images (OpenCV convention).
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch

# name: (url, sha256)
WEIGHTS = {
    "RealESRGAN_x2plus.pth": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb"),
    "RealESRGAN_x4plus.pth": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"),
    "GFPGANv1.4.pth": (
        "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
        "e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad"),
    "codeformer.pth": (
        "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
        "1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7"),
    # Zero-DCE keeps its weights in the repository (pinned commit)
    "zerodce_Epoch99.pth": (
        "https://raw.githubusercontent.com/Li-Chongyi/Zero-DCE/"
        "e0f4adc54d0f23348c4a9b84acc08fe8778d5bfd/Zero-DCE_code/snapshots/Epoch99.pth",
        "a4395acb874f320375d9704997cef874eaaaaa26a1777ceb29a92b70f74c3612"),
}

# Standard 5-point template of FFHQ-aligned 512x512 faces (eyes, nose, mouth
# corners), as used by GFPGAN and CodeFormer (facexlib, MIT).
FFHQ_TEMPLATE_512 = np.array([[192.98138, 239.94708], [318.90277, 240.1936],
                              [256.63416, 314.01935], [201.26117, 371.41043],
                              [313.08905, 371.15118]], dtype=np.float32)
BORDER_VALUE = (135, 133, 132)  # facexlib's constant border colour


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_weights(name: str, weights_dir: str | Path) -> Path:
    """Download (once) and checksum a weight file into weights_dir/restoration/."""
    url, want = WEIGHTS[name]
    d = Path(weights_dir) / "restoration"
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    if not p.exists():
        tmp = p.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(p)
    got = _sha256(p)
    if got != want:
        raise RuntimeError(f"{name}: SHA-256 {got} does not match the official file")
    return p


def _load_state(path: Path) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    for k in ("params_ema", "params"):
        if isinstance(ck, dict) and k in ck:
            return ck[k]
    return ck


def _device(device):
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


# ------------------------------------------------------------------ Real-ESRGAN
class RealESRGAN:
    """Whole-image super-resolution, x2 or x4 (P2)."""

    def __init__(self, scale: int, weights_dir, device=None, half: bool = True, tile: int = 0):
        from .vendor.rrdbnet_arch import RRDBNet

        assert scale in (2, 4)
        self.scale, self.tile = scale, tile
        self.device = _device(device)
        self.half = half and self.device.type == "cuda"
        self.weights = get_weights(f"RealESRGAN_x{scale}plus.pth", weights_dir)
        net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=scale)
        net.load_state_dict(_load_state(self.weights), strict=True)
        net.eval().to(self.device)
        self.net = net.half() if self.half else net

    @torch.no_grad()
    def _run(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @torch.no_grad()
    def __call__(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        x = torch.from_numpy(img[..., ::-1].astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        x = x.to(self.device)
        x = x.half() if self.half else x
        # x2 model uses pixel-unshuffle: input sides must be even (as in RealESRGANer)
        ph, pw = (h % 2, w % 2) if self.scale == 2 else (0, 0)
        if ph or pw:
            x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect")
        y = self._tiled(x) if self.tile else self._run(x)
        y = y[..., : h * self.scale, : w * self.scale]
        y = y.float().clamp_(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        return (y[..., ::-1] * 255.0).round().astype(np.uint8)

    def _tiled(self, x: torch.Tensor, pad: int = 10) -> torch.Tensor:
        """Tile inference for large images (fallback if the GPU runs out of memory)."""
        b, c, h, w = x.shape
        s, t = self.scale, self.tile
        out = x.new_zeros((b, c, h * s, w * s))
        for y0 in range(0, h, t):
            for x0 in range(0, w, t):
                y1, x1 = min(y0 + t, h), min(x0 + t, w)
                ya, xa = max(y0 - pad, 0), max(x0 - pad, 0)
                yb, xb = min(y1 + pad, h), min(x1 + pad, w)
                if self.scale == 2:  # keep tiles even
                    yb, xb = yb - (yb - ya) % 2, xb - (xb - xa) % 2
                o = self._run(x[..., ya:yb, xa:xb])
                out[..., y0 * s:y1 * s, x0 * s:x1 * s] = \
                    o[..., (y0 - ya) * s:(y1 - ya) * s, (x0 - xa) * s:(x1 - xa) * s]
        return out


# ---------------------------------------------------------- face restoration
class FaceRestorer:
    """GFPGAN v1.4 or CodeFormer on aligned 512x512 face crops (P3)."""

    def __init__(self, name: str, weights_dir, device=None):
        self.name = name
        self.device = _device(device)
        if name == "gfpgan":
            from .vendor.gfpganv1_clean_arch import GFPGANv1Clean

            self.weights = get_weights("GFPGANv1.4.pth", weights_dir)
            net = GFPGANv1Clean(out_size=512, num_style_feat=512, channel_multiplier=2,
                                decoder_load_path=None, fix_decoder=False, num_mlp=8,
                                input_is_latent=True, different_w=True, narrow=1, sft_half=True)
        elif name == "codeformer":
            from .vendor.codeformer_arch import CodeFormer

            self.weights = get_weights("codeformer.pth", weights_dir)
            net = CodeFormer(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
                             connect_list=["32", "64", "128", "256"])
        else:
            raise ValueError(name)
        net.load_state_dict(_load_state(self.weights), strict=True)
        self.net = net.eval().to(self.device)

    @torch.no_grad()
    def __call__(self, faces: list[np.ndarray], w: float = 0.5, batch: int = 8,
                 fp16: bool = False) -> list[np.ndarray]:
        """faces: list of 512x512 BGR uint8 crops. w: CodeFormer fidelity weight
        (0 = most hallucination, 1 = closest to input); GFPGAN uses its default 0.5.
        Crops are processed `batch` at a time; fp16 uses autocast on the GPU (speed
        only; checked against fp32 in the pilot before use)."""
        out = []
        use_amp = fp16 and self.device.type == "cuda"
        for i in range(0, len(faces), batch):
            chunk = np.stack([f[..., ::-1] for f in faces[i:i + batch]]).astype(np.float32) / 255.0
            x = torch.from_numpy(chunk).permute(0, 3, 1, 2).contiguous()
            x = ((x - 0.5) / 0.5).to(self.device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                if self.name == "gfpgan":
                    # fixed noise maps stored in the official weights (reproducible, batch-independent)
                    y = self.net(x, return_rgb=False, weight=0.5, randomize_noise=False)[0]
                else:
                    y = self.net(x, w=w, adain=True)[0]
            y = ((y.float().clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1).cpu().numpy()
            out += [(im[..., ::-1] * 255.0).round().astype(np.uint8) for im in y]
        return out


def align_faces(img: np.ndarray, kps: np.ndarray, size: int = 512):
    """Warp each face to the FFHQ 512 template using the detector's 5 landmarks.

    kps: (N,5,2) in image pixels. Returns (list of crops, list of 2x3 matrices).
    """
    crops, mats = [], []
    tmpl = FFHQ_TEMPLATE_512 * (size / 512.0)
    for k in np.asarray(kps, dtype=np.float32).reshape(-1, 5, 2):
        M = cv2.estimateAffinePartial2D(k, tmpl, method=cv2.LMEDS)[0]
        crops.append(cv2.warpAffine(img, M, (size, size), borderMode=cv2.BORDER_CONSTANT,
                                    borderValue=BORDER_VALUE))
        mats.append(M)
    return crops, mats


def paste_faces(img: np.ndarray, faces: list[np.ndarray], mats: list[np.ndarray]) -> np.ndarray:
    """Inverse-warp restored faces into the image with a soft square mask
    (facexlib's method without face parsing, upscale factor 1).

    Each face is processed only inside its own region of the image (plus a margin
    larger than the erode/blur kernels), which gives the same result as working on
    the whole image (tested against `_paste_faces_full`) but is much faster when an
    image has many candidates."""
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    for face, M in zip(faces, mats):
        inv = cv2.invertAffineTransform(M)
        fh, fw = face.shape[:2]
        corners = np.array([[0, 0], [fw, 0], [0, fh], [fw, fh]], np.float32)
        pts = corners @ inv[:, :2].T + inv[:, 2]
        side = float(np.sqrt(abs(np.linalg.det(inv[:, :2])))) * max(fw, fh)
        pad = int(side // 10) + 8                     # > 2 x edge + blur radius
        x0, y0 = max(int(np.floor(pts[:, 0].min())) - pad, 0), max(int(np.floor(pts[:, 1].min())) - pad, 0)
        x1, y1 = min(int(np.ceil(pts[:, 0].max())) + pad, w), min(int(np.ceil(pts[:, 1].max())) + pad, h)
        if x1 <= x0 or y1 <= y0:
            continue
        sh = inv.copy()
        sh[:, 2] -= (x0, y0)
        rw, rh = x1 - x0, y1 - y0
        # replicated borders: the soft blend must never mix in the black area outside the
        # crop (that created a dark halo around very small faces; identity control, 10 Dec)
        restored = cv2.warpAffine(face, sh, (rw, rh), borderMode=cv2.BORDER_REPLICATE)
        mask = cv2.warpAffine(np.ones(face.shape[:2], np.float32), sh, (rw, rh))
        mask = cv2.erode(mask, np.ones((2, 2), np.uint8))
        area = float(mask.sum())
        if area < 1:
            continue
        edge = max(int(area ** 0.5) // 20, 1)
        core = cv2.erode(mask, np.ones((2 * edge, 2 * edge), np.uint8))
        soft = cv2.GaussianBlur(core, (2 * edge + 1, 2 * edge + 1), 0)[..., None]
        roi = out[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = soft * restored.astype(np.float32) + (1 - soft) * roi
    return np.clip(out, 0, 255).round().astype(np.uint8)


def _paste_faces_full(img: np.ndarray, faces: list[np.ndarray], mats: list[np.ndarray]) -> np.ndarray:
    """Reference version on the whole image (slow); kept for the equality test."""
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    for face, M in zip(faces, mats):
        inv = cv2.invertAffineTransform(M)
        restored = cv2.warpAffine(face, inv, (w, h), borderMode=cv2.BORDER_REPLICATE)
        mask = cv2.warpAffine(np.ones(face.shape[:2], np.float32), inv, (w, h))
        mask = cv2.erode(mask, np.ones((2, 2), np.uint8))
        area = float(mask.sum())
        if area < 1:
            continue
        edge = max(int(area ** 0.5) // 20, 1)
        core = cv2.erode(mask, np.ones((2 * edge, 2 * edge), np.uint8))
        soft = cv2.GaussianBlur(core, (2 * edge + 1, 2 * edge + 1), 0)[..., None]
        out = soft * restored.astype(np.float32) + (1 - soft) * out
    return np.clip(out, 0, 255).round().astype(np.uint8)


class IdentityRestorer:
    """Control for the sanity gate: returns the aligned crops unchanged, so P3 with this
    "restorer" measures only what aligning and pasting back costs (DECISIONS 10.2)."""

    weights = {}

    def __call__(self, faces, w: float = 0.5, **kw):
        return [f.copy() for f in faces]


def restore_candidates(img: np.ndarray, kps: np.ndarray, restorer: FaceRestorer,
                       w: float = 0.5, **kw) -> np.ndarray:
    """P3 core: align candidates, restore, paste back. kps: (N,5,2)."""
    if len(kps) == 0:
        return img.copy()
    crops, mats = align_faces(img, kps)
    return paste_faces(img, restorer(crops, w=w, **kw), mats)


# ------------------------------------------------------------------- Zero-DCE
class ZeroDCE:
    """Zero-DCE low-light enhancement (LL arm). Uses the network's final output,
    as in the official lowlight_test.py."""

    def __init__(self, weights_dir, device=None):
        from .vendor.zerodce_model import enhance_net_nopool

        self.device = _device(device)
        self.weights = get_weights("zerodce_Epoch99.pth", weights_dir)
        net = enhance_net_nopool()
        net.load_state_dict(_load_state(self.weights), strict=True)
        self.net = net.eval().to(self.device)

    @torch.no_grad()
    def __call__(self, img: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(img[..., ::-1].astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(self.device)
        _, y, _ = self.net(x)
        y = y.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        return (y[..., ::-1] * 255.0).round().astype(np.uint8)
