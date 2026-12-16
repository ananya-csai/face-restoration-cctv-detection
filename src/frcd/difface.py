"""DifFace (Yue and Loy, TPAMI 2024) as a P3 face restorer, using the official code unchanged.

The official repository has top-level packages named `utils` and `models`, which clash with
the YOLO5Face repository used in the same notebook. So DifFace runs in its own Python process
(started with 'spawn'), and aligned 512x512 crops are passed to it and back. The restoration
call is the official one for aligned faces (`inference_difface.py --task restoration
--aligned`): SwinIR diffused estimator, DDIM with 250 respaced steps started at t = 100,
eta = 0.5, gamma = 0. Licence: NTU S-Lab 1.0 (non-commercial research use).
"""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
import sys
import traceback
from pathlib import Path

import numpy as np

DIFFACE_REPO = "https://github.com/zsyOAOA/DifFace.git"
DIFFACE_COMMIT = "5c9ab801b2872544b221d4bfdeead7d430af4ed2"
DIFFACE_WEIGHTS = {   # official release V1.0; SHA-256 recorded 13 Dec 2026
    "iddpm_ffhq512_ema500000.pth": (
        "https://github.com/zsyOAOA/DifFace/releases/download/V1.0/iddpm_ffhq512_ema500000.pth",
        "e16446b14cff4fedf1102ba67945fcced2074500a3fe8fd2bfad5d818928d1d0"),
    "swinir_restoration512_L1.pth": (
        "https://github.com/zsyOAOA/DifFace/releases/download/V1.0/swinir_restoration512_L1.pth",
        "6d2b3f7fc68421ba9b4a62c55785d670433d86169d61f5f28d79c1dfc1a5ab3b"),
}
START_T, ETA, GAMMA, RESPACING, SEED = 100, 0.5, 0.0, "ddim250", 12345


def get_difface_weights(weights_dir: str | Path) -> dict:
    """Download (once) and checksum the two official weight files."""
    import urllib.request
    d = Path(weights_dir) / "difface"
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, (url, want) in DIFFACE_WEIGHTS.items():
        p = d / name
        if not p.exists():
            tmp = p.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(p)
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != want:
            raise RuntimeError(f"{name}: SHA-256 {h.hexdigest()} does not match the official file")
        out[name] = str(p)
    return out


def crop_seed(faces: list[np.ndarray]) -> int:
    """Deterministic seed from the crops themselves (same input -> same output)."""
    h = hashlib.md5()
    for f in faces:
        h.update(np.ascontiguousarray(f).tobytes())
    return int(h.hexdigest()[:8], 16)


NAMESPACE_DIRS = ("models", "facelib", "ResizeRight")   # DifFace folders without __init__.py


def pin_repo_imports(repo: str) -> None:
    """Make DifFace's top-level imports resolve to its own repository.

    `models`, `facelib` and `ResizeRight` have no __init__.py in DifFace (namespace packages).
    Python prefers a regular package anywhere on sys.path over a namespace package, so the
    YOLO5Face `models` package (inherited on sys.path by the spawned process) would be imported
    instead (ModuleNotFoundError: models.unet). Here those names are bound to DifFace's folders,
    and other repositories that ship `models`/`utils` packages are taken off sys.path.
    DifFace's own code is not changed.
    """
    import importlib.machinery
    import types

    repo = str(Path(repo).resolve())
    keep = []
    for p in sys.path:
        q = Path(p or ".").resolve()
        if str(q) != repo and any((q / n / "__init__.py").exists() for n in ("models", "utils", "facelib")):
            continue
        keep.append(p)
    sys.path[:] = [repo] + [p for p in keep if str(Path(p or ".").resolve()) != repo]
    for name in ("models", "utils", "facelib", "ResizeRight", "basicsr", "datapipe"):
        for k in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
            del sys.modules[k]
    for name in NAMESPACE_DIRS:
        path = str(Path(repo) / name)
        spec = importlib.machinery.ModuleSpec(name, None, is_package=True)
        spec.submodule_search_locations = [path]
        mod = types.ModuleType(name)
        mod.__path__, mod.__package__, mod.__spec__ = [path], name, spec
        sys.modules[name] = mod


def _worker(conn, repo: str, weights: dict, device: str, batch: int) -> None:   # pragma: no cover (child process)
    try:
        import torch
        pin_repo_imports(repo)
        os.chdir(repo)
        from omegaconf import OmegaConf
        from sampler import DifFaceSampler

        cfg = OmegaConf.load("configs/sample/iddpm_ffhq512_swinir.yaml")
        cfg.seed = SEED
        cfg.diffusion.params.timestep_respacing = RESPACING
        cfg.model.ckpt_path = weights["iddpm_ffhq512_ema500000.pth"]
        cfg.model_ir.ckpt_path = weights["swinir_restoration512_L1.pth"]
        cfg.aligned = True
        sampler = DifFaceSampler(cfg, im_size=cfg.model.params.image_size, use_fp16=False)
        conn.send(("ready", None))
    except Exception:
        conn.send(("error", traceback.format_exc()))
        return
    while True:
        msg = conn.recv()
        if msg is None:
            break
        try:
            faces, seed = msg
            if seed is not None:          # None only in the fidelity check (keeps the official RNG state)
                torch.manual_seed(seed)
                np.random.seed(seed % (2 ** 32))
            out = []
            for i in range(0, len(faces), batch):
                x = np.stack([f[..., ::-1] for f in faces[i:i + batch]]).astype(np.float32) / 255.0
                y0 = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()
                with torch.no_grad():
                    s, _ = sampler.sample_func_ir_aligned(y0, start_timesteps=START_T, need_restoration=True,
                                                          gamma=GAMMA, num_update=1, eta=ETA)
                s = s.permute(0, 2, 3, 1).cpu().numpy()
                out += [np.clip(np.round(r[..., ::-1] * 255.0), 0, 255).astype(np.uint8) for r in s]
            conn.send(("ok", out))
        except Exception:
            conn.send(("error", traceback.format_exc()))


class DifFaceRestorer:
    """Callable like FaceRestorer: list of aligned 512x512 BGR uint8 crops -> restored crops.
    `w` is accepted and ignored (DifFace has no fidelity weight)."""

    oracle_reuses_p3 = True   # DECISIONS 10.7a: P3o pastes the crops P3 already restored

    def __init__(self, repo_dir: str | Path, weights_dir: str | Path, device: str = "cuda", batch: int = 4):
        self.weights = get_difface_weights(weights_dir)
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker, args=(child, str(repo_dir), self.weights, device, batch), daemon=True)
        self.proc.start()
        status, info = self.conn.recv()
        if status != "ready":
            raise RuntimeError(f"DifFace worker failed to start:\n{info}")

    def __call__(self, faces: list[np.ndarray], w: float = 0.5, seed="crops", **kw) -> list[np.ndarray]:
        """seed="crops" (normal use): seed from the crops. seed=None: no re-seeding, so the first
        call after start-up uses the same random state as the official script (fidelity check)."""
        if not faces:
            return []
        if isinstance(seed, str):
            seed = crop_seed(faces)
        self.conn.send((list(faces), seed))
        status, out = self.conn.recv()
        if status != "ok":
            raise RuntimeError(f"DifFace worker error:\n{out}")
        return out

    def close(self) -> None:
        try:
            self.conn.send(None)
            self.proc.join(timeout=30)
        except Exception:
            pass
