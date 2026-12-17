"""Image quality vs detection (H6), negative control and low-light realism (DECISIONS 10.9 C, 10.9c).

Reference = the original (undamaged) WIDER image. Each arm's output is resized to the original size
(bicubic) before scoring. Face regions: scored faces (not ignored) with effective height
h / s >= 8 px, box enlarged x1.2 around its centre. PSNR and SSIM on the native crop, LPIPS
(AlexNet) on the crop resized to 64x64; whole-image LPIPS on the image resized to a 512 px long side.
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from .restore import FFHQ_TEMPLATE_512

MIN_EFF = 8
ENLARGE = 1.2
LPIPS_FACE = 64
LPIPS_IMAGE = 512


def to_size(img: np.ndarray, hw) -> np.ndarray:
    H, W = hw
    return img if img.shape[:2] == (H, W) else cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC)


def face_boxes(gt_boxes, gt_ignore, s: int, W: int, H: int) -> np.ndarray:
    """Scored faces with effective height >= MIN_EFF, enlarged x1.2, clipped, integer pixels."""
    b = np.asarray(gt_boxes, float).reshape(-1, 4)
    ig = np.asarray(gt_ignore, bool).reshape(-1)
    out = []
    for (x1, y1, x2, y2), i in zip(b, ig):
        if i or (y2 - y1) / s < MIN_EFF:
            continue
        cx, cy, bw, bh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * ENLARGE, (y2 - y1) * ENLARGE
        X1, Y1 = int(max(0, np.floor(cx - bw / 2))), int(max(0, np.floor(cy - bh / 2)))
        X2, Y2 = int(min(W, np.ceil(cx + bw / 2))), int(min(H, np.ceil(cy + bh / 2)))
        if X2 - X1 >= 7 and Y2 - Y1 >= 7:
            out.append((X1, Y1, X2, Y2))
    return np.array(out, int).reshape(-1, 4)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity
    win = min(7, min(a.shape[:2]))
    win -= (win + 1) % 2   # odd
    return float(structural_similarity(a, b, channel_axis=2, data_range=255, win_size=win))


class LPIPS:
    """lpips package (AlexNet, v0.1); inputs BGR uint8 of equal size."""

    def __init__(self, device="cuda", net=None):
        import torch
        if net is None:
            import lpips
            net = lpips.LPIPS(net="alex", verbose=False)
        self.net, self.device, self.torch = net.to(device).eval(), device, torch

    def __call__(self, a: np.ndarray, b: np.ndarray, size: int | None = None) -> float:
        if size:
            a = cv2.resize(a, (size, size), interpolation=cv2.INTER_CUBIC)
            b = cv2.resize(b, (size, size), interpolation=cv2.INTER_CUBIC)
        t = lambda x: (self.torch.from_numpy(x[..., ::-1].astype(np.float32) / 127.5 - 1)  # noqa: E731
                       .permute(2, 0, 1)[None].to(self.device))
        with self.torch.no_grad():
            return float(self.net(t(a), t(b)).item())


def long_side(img: np.ndarray, n: int) -> np.ndarray:
    """Shrink so that the long side is at most n (never enlarges)."""
    h, w = img.shape[:2]
    if max(h, w) <= n:
        return img
    f = n / max(h, w)
    return cv2.resize(img, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)


def score_image(hr: np.ndarray, out: np.ndarray, boxes: np.ndarray, lp: LPIPS) -> dict:
    """Face-region means and whole-image values for one arm output."""
    out = to_size(out, hr.shape[:2])
    f = [(hr[y1:y2, x1:x2], out[y1:y2, x1:x2]) for x1, y1, x2, y2 in boxes]
    row = {"n_faces": len(f),
           "face_psnr": float(np.mean([psnr(a, b) for a, b in f])) if f else np.nan,
           "face_ssim": float(np.mean([ssim(a, b) for a, b in f])) if f else np.nan,
           "face_lpips": float(np.mean([lp(a, b, LPIPS_FACE) for a, b in f])) if f else np.nan,
           "img_psnr": psnr(hr, out), "img_ssim": ssim(long_side(hr, 1024), long_side(out, 1024)),
           "img_lpips": lp(long_side(hr, LPIPS_IMAGE), long_side(out, LPIPS_IMAGE))}
    return row


# ---------------------------------------------------------------- negative control
def background_box(all_boxes, W: int, H: int, rng: np.random.Generator, tries: int = 200):
    """A square box, height 16-64 px, inside the image, IoU 0 with every face (ignored included)."""
    from . import boxes as B
    g = np.asarray(all_boxes, float).reshape(-1, 4)
    for _ in range(tries):
        h = int(rng.integers(16, 65))
        if W <= h or H <= h:
            return None
        x, y = int(rng.integers(0, W - h)), int(rng.integers(0, H - h))
        b = np.array([[x, y, x + h, y + h]], float)
        if not len(g) or B.iou_matrix(b, g).max() == 0:
            return b[0]
    return None


def template_kps(box) -> np.ndarray:
    """Canonical five face points placed in the box (the FFHQ 512 template scaled to the box)."""
    x1, y1, x2, y2 = box
    t = FFHQ_TEMPLATE_512 / 512.0
    return np.stack([x1 + t[:, 0] * (x2 - x1), y1 + t[:, 1] * (y2 - y1)], 1)[None].astype(np.float32)


def hit(dets: np.ndarray, box, thr: float) -> bool:
    from . import boxes as B
    d = np.asarray(dets, float).reshape(-1, 5)
    d = d[d[:, 4] >= thr]
    return bool(len(d) and B.iou_matrix(np.asarray(box, float)[None], d[:, :4]).max() >= 0.5)


# ---------------------------------------------------------------- low-light realism
def lowlight_stats(img: np.ndarray) -> dict:
    from skimage.restoration import estimate_sigma
    y = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[..., 0].astype(np.float64) / 255.0
    small = long_side(img, 512).astype(np.float64) / 255.0
    return {"mean_luma": float(y.mean()),
            "noise_sigma": float(estimate_sigma(small, channel_axis=-1, average_sigmas=True))}


# ---------------------------------------------------------------- H6
def h6_table(quality: pd.DataFrame, metrics: pd.DataFrame, arms, metric_cols=("face_psnr", "face_ssim", "face_lpips"),
             n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Spearman rho, per detector, over arm x condition cells: mean face quality vs ΔAP50(arm - P1)."""
    from scipy.stats import spearmanr
    q = quality[quality.arm.isin(arms)]
    m = metrics.set_index(["cond", "arm", "det"]).ap50
    rows = []
    rng = np.random.default_rng(seed)
    for det in sorted(d for d in quality.det.dropna().unique() if d != "all"):
        qd = q[(q.det == det) | (q.det == "all")]
        cells = qd.groupby(["arm", "cond"])[list(metric_cols)].mean().reset_index()
        cells["dap"] = [m.get((c, a, det), np.nan) - m.get((c, "P1", det), np.nan) for a, c in zip(cells.arm, cells.cond)]
        cells = cells.dropna(subset=["dap"])
        for col in metric_cols:
            x, y = cells[col].to_numpy(), cells.dap.to_numpy()
            ok = np.isfinite(x) & np.isfinite(y)
            x, y = x[ok], y[ok]
            rho = spearmanr(x, y).statistic if len(x) > 2 else np.nan
            bs = []
            for _ in range(n_boot):
                i = rng.integers(0, len(x), len(x))
                if len(np.unique(x[i])) > 2:
                    bs.append(spearmanr(x[i], y[i]).statistic)
            lo, hi = (np.nanpercentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan))
            rows.append({"det": det, "metric": col, "n_cells": len(x), "rho": rho, "lo": lo, "hi": hi,
                         "weak": bool(abs(rho) < 0.5) if np.isfinite(rho) else None})
    t = pd.DataFrame(rows)
    return t
