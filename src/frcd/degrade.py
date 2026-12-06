"""Seeded CCTV-style degradation generator.

Every condition = distance downscale by s in {2, 4}, then one factor:
    none | blur | motion | noise | h264 | lowlight | compound
Order inside a condition (physical capture order):
    downscale -> optical blur -> motion blur -> low light -> sensor noise -> codec
Every sampled parameter is returned so it can be logged per image.

Parameter ranges are the v0.2 draft; they are checked visually in notebook 03
and frozen with the protocol (DECISIONS.md) after the pilot.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

from .datasets import stable_seed

SCALES = (2, 4)
FACTORS = ("none", "blur", "motion", "noise", "h264", "lowlight", "compound")
CONDITIONS = [f"s{s}_{f}" for s in SCALES for f in FACTORS]

# (low, high) ranges, sampled uniformly per image
RANGES = {
    "blur_sigma":      (0.8, 1.6),     # Gaussian sigma in LR pixels
    "motion_len":      (3, 7),         # kernel length in LR pixels
    "noise_shot":      (0.002, 0.010), # Poisson-like variance gain (linear light, [0,1])
    "noise_read":      (0.010, 0.030), # read-noise std (linear light, [0,1])
    "h264_crf":        (32, 40),       # x264 CRF; higher = stronger compression
    "lowlight_exp":    (0.01, 0.05),   # exposure multiplier in linear light (night-like)
    # compound = everything at a milder level
    "c_blur_sigma":    (0.4, 0.8),
    "c_motion_len":    (2, 4),
    "c_noise_shot":    (0.001, 0.004),
    "c_noise_read":    (0.005, 0.012),
    "c_h264_crf":      (26, 30),
    "c_lowlight_exp":  (0.15, 0.35),
}
LOWLIGHT_NOISE = {"shot": 0.002, "read": 0.006}  # fixed sensor noise in the lowlight condition
GAMMA = 2.2


def parse_condition(cond: str) -> tuple[int, str]:
    s, f = cond.split("_", 1)
    scale = int(s[1:])
    if scale not in SCALES or f not in FACTORS:
        raise ValueError(f"unknown condition {cond}")
    return scale, f


# ------------------------------------------------------------------ primitives
def downscale(img: np.ndarray, s: int) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, round(w / s)), max(1, round(h / s))), interpolation=cv2.INTER_AREA)


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)


def motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    length = max(1, int(round(length)))
    size = length if length % 2 == 1 else length + 1
    k = np.zeros((size, size), np.float32)
    c = size // 2
    a = np.deg2rad(angle_deg)
    for t in np.linspace(-(length - 1) / 2, (length - 1) / 2, 4 * length):
        x, y = int(round(c + t * np.cos(a))), int(round(c + t * np.sin(a)))
        k[y, x] = 1.0
    return k / k.sum()


def motion_blur(img: np.ndarray, length: int, angle_deg: float) -> np.ndarray:
    return cv2.filter2D(img, -1, motion_kernel(length, angle_deg), borderType=cv2.BORDER_REFLECT)


def to_linear(img_u8: np.ndarray) -> np.ndarray:
    return (img_u8.astype(np.float32) / 255.0) ** GAMMA


def to_srgb_u8(lin: np.ndarray) -> np.ndarray:
    return (np.clip(lin, 0, 1) ** (1 / GAMMA) * 255.0 + 0.5).astype(np.uint8)


def sensor_noise_linear(lin: np.ndarray, shot: float, read: float, rng: np.random.Generator) -> np.ndarray:
    std = np.sqrt(np.clip(lin, 0, 1) * shot + read ** 2)
    return lin + rng.standard_normal(lin.shape).astype(np.float32) * std


def h264_roundtrip(img: np.ndarray, crf: int, preset: str = "medium") -> np.ndarray:
    """Encode one frame with libx264 (yuv420p) and decode it back. Needs ffmpeg."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found; it is required for the h264 condition")
    h, w = img.shape[:2]
    with tempfile.TemporaryDirectory() as d:
        src, enc, dec = (os.path.join(d, n) for n in ("in.png", "enc.mp4", "out.png"))
        cv2.imwrite(src, img)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src,
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                        "-c:v", "libx264", "-preset", preset, "-crf", str(int(crf)),
                        "-pix_fmt", "yuv420p", enc], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", enc,
                        "-frames:v", "1", dec], check=True)
        out = cv2.imread(dec, cv2.IMREAD_COLOR)
    return out[:h, :w]


# ------------------------------------------------------------------- generator
def sample_params(cond: str, rng: np.random.Generator) -> dict:
    s, f = parse_condition(cond)
    u = lambda key: float(rng.uniform(*RANGES[key]))  # noqa: E731
    p = {"condition": cond, "scale": s, "factor": f}
    if f == "blur":
        p["blur_sigma"] = u("blur_sigma")
    elif f == "motion":
        p["motion_len"] = int(round(u("motion_len"))); p["motion_angle"] = float(rng.uniform(0, 180))
    elif f == "noise":
        p["noise_shot"] = u("noise_shot"); p["noise_read"] = u("noise_read")
    elif f == "h264":
        p["h264_crf"] = int(round(u("h264_crf")))
    elif f == "lowlight":
        p["lowlight_exp"] = u("lowlight_exp")
        p["noise_shot"] = LOWLIGHT_NOISE["shot"]; p["noise_read"] = LOWLIGHT_NOISE["read"]
    elif f == "compound":
        p["blur_sigma"] = u("c_blur_sigma")
        p["motion_len"] = int(round(u("c_motion_len"))); p["motion_angle"] = float(rng.uniform(0, 180))
        p["lowlight_exp"] = u("c_lowlight_exp")
        p["noise_shot"] = u("c_noise_shot"); p["noise_read"] = u("c_noise_read")
        p["h264_crf"] = int(round(u("c_h264_crf")))
    p["noise_seed"] = int(rng.integers(0, 2**31 - 1))
    return p


def apply_params(img: np.ndarray, p: dict) -> np.ndarray:
    """Apply sampled parameters to a BGR uint8 image; returns the degraded LR image."""
    out = downscale(img, p["scale"])
    if "blur_sigma" in p:
        out = gaussian_blur(out, p["blur_sigma"])
    if "motion_len" in p:
        out = motion_blur(out, p["motion_len"], p["motion_angle"])
    if "lowlight_exp" in p or "noise_shot" in p:
        lin = to_linear(out)
        if "lowlight_exp" in p:
            lin = lin * p["lowlight_exp"]
        if "noise_shot" in p:
            lin = sensor_noise_linear(lin, p["noise_shot"], p["noise_read"],
                                      np.random.default_rng(p["noise_seed"]))
        out = to_srgb_u8(lin)
    if "h264_crf" in p:
        out = h264_roundtrip(out, p["h264_crf"])
    return out


def degrade(img: np.ndarray, cond: str, image_id: str, global_seed: int = 2026):
    """Degrade one image deterministically. Returns (lr_image, params)."""
    rng = np.random.default_rng(stable_seed(global_seed, image_id, cond))
    p = sample_params(cond, rng)
    p["image_id"] = image_id
    p["global_seed"] = global_seed
    lr = apply_params(img, p)
    p["lr_size"] = [int(lr.shape[1]), int(lr.shape[0])]
    p["hr_size"] = [int(img.shape[1]), int(img.shape[0])]
    return lr, p
