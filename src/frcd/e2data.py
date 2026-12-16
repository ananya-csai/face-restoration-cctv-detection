"""E2 training data (DECISIONS 10.9 E): degraded WIDER FACE *train* images.

Per training image (seed `stable_seed('e2_train_v1', image_id)`): with probability 0.15 the
image stays clean, otherwise one of the 14 study conditions is drawn uniformly. The degraded
low-resolution image is stored losslessly (PNG) with its parameters (clean images: the original file); the detector input is the
bicubic x s upscale of it (the P1 form), made at load time by `p1_input`, exactly as in the
study pipeline. Clean images are stored unchanged (scale 1).

Shards of `SHARD_SIZE` images are written as tar files, each with a CSV of its rows, so an
interrupted run continues with the next missing shard.
"""

from __future__ import annotations

import io
import json
import os
import tarfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .datasets import stable_seed
from .degrade import CONDITIONS, degrade

TAG = "e2_train_v1"
CLEAN_PROB = 0.15
SHARD_SIZE = 500
COLUMNS = ["image_id", "file", "cond", "scale", "orig_w", "orig_h", "lr_w", "lr_h", "member", "params"]


def e2_condition(image_id: str) -> str:
    """'clean' or one of the 14 conditions, fixed per image id."""
    rng = np.random.default_rng(stable_seed(TAG, image_id))
    if rng.random() < CLEAN_PROB:
        return "clean"
    return CONDITIONS[int(rng.integers(len(CONDITIONS)))]


def assignment(records: list[dict]) -> pd.DataFrame:
    """One row per training image, sorted by image id (the order that defines the shards)."""
    ids = [r["image_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("WIDER train image ids are not unique")
    df = pd.DataFrame({"image_id": ids, "file": [r["file"] for r in records],
                       "n_faces": [int(len(r["boxes"])) for r in records]})
    df["cond"] = [e2_condition(i) for i in df.image_id]
    return df.sort_values("image_id").reset_index(drop=True)


def shard_name(k: int) -> str:
    return f"shard_{k:03d}.tar"


def n_shards(n_images: int) -> int:
    return (n_images + SHARD_SIZE - 1) // SHARD_SIZE


def process_one(args) -> tuple[dict, bytes]:
    """(image_id, file, cond, images_root) -> (row, encoded image bytes)."""
    image_id, rel, cond, images_root = args
    cv2.setNumThreads(1)
    img = cv2.imread(str(Path(images_root) / rel), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(Path(images_root) / rel)
    h, w = img.shape[:2]
    if cond == "clean":   # the original file itself (no re-encoding)
        row = dict(image_id=image_id, file=rel, cond=cond, scale=1, orig_w=w, orig_h=h,
                   lr_w=w, lr_h=h, member=f"{image_id}{Path(rel).suffix.lower()}", params="{}")
        return row, (Path(images_root) / rel).read_bytes()
    else:
        lr, p = degrade(img, cond, image_id)
        ok, buf = cv2.imencode(".png", lr)
        row = dict(image_id=image_id, file=rel, cond=cond, scale=int(p["scale"]), orig_w=w, orig_h=h,
                   lr_w=int(lr.shape[1]), lr_h=int(lr.shape[0]), member=f"{image_id}.png",
                   params=json.dumps(p, sort_keys=True))
    if not ok:
        raise RuntimeError(f"PNG encoding failed for {image_id}")
    return row, buf.tobytes()


def write_shard(rows_and_bytes: list[tuple[dict, bytes]], dest: Path) -> pd.DataFrame:
    """Write a tar (images + rows.csv) to `dest` via a temporary name, so a broken copy is never
    taken as done."""
    rows = [r for r, _ in rows_and_bytes]
    df = pd.DataFrame(rows, columns=COLUMNS)
    tmp = dest.with_name(dest.name + ".part")
    with tarfile.open(tmp, "w") as tf:
        for r, b in rows_and_bytes:
            ti = tarfile.TarInfo(r["member"]); ti.size = len(b)
            tf.addfile(ti, io.BytesIO(b))
        csv = df.to_csv(index=False).encode()
        ti = tarfile.TarInfo("rows.csv"); ti.size = len(csv)
        tf.addfile(ti, io.BytesIO(csv))
    os.replace(tmp, dest)
    return df


def shard_ok(path: Path, expected_ids: list[str]) -> bool:
    """A shard counts as done only if it opens and holds every expected image plus rows.csv."""
    if not path.exists():
        return False
    try:
        with tarfile.open(path) as tf:
            names = set(tf.getnames())
            rows = pd.read_csv(tf.extractfile("rows.csv"))
    except Exception:
        return False
    return (len(rows) == len(expected_ids) and set(rows.image_id) == set(expected_ids)
            and set(rows.member) <= names)


def read_rows(path: Path) -> pd.DataFrame:
    with tarfile.open(path) as tf:
        return pd.read_csv(tf.extractfile("rows.csv"))


def p1_input(lr: np.ndarray, scale: int) -> np.ndarray:
    """The detector input: bicubic x s upscale of the stored image (as in the study pipeline)."""
    if scale == 1:
        return lr
    h, w = lr.shape[:2]
    return cv2.resize(lr, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)


def boxes_to_input(boxes: np.ndarray, row) -> np.ndarray:
    """Map original-image boxes (xyxy) to the coordinates of `p1_input` for this row."""
    sx = row["lr_w"] * row["scale"] / row["orig_w"]
    sy = row["lr_h"] * row["scale"] / row["orig_h"]
    return np.asarray(boxes, float).reshape(-1, 4) * np.array([sx, sy, sx, sy])
