"""E2 training files (DECISIONS 10.9 E, Kaggle amendment 10.9 E2).

The degraded WIDER FACE *train* images are rebuilt with `frcd.e2data` (same code and seeds as
notebook 18a). Each training image is the detector input of the study, the P1 form: the stored
low-resolution image upscaled x s with bicubic interpolation (clean images unchanged). It is
written once as a lossless PNG and used by both trainers:

- YOLO5Face: `images/<id>.png` + `labels/<id>.txt`, one row per face
  `0 cx cy w h` (0-1) followed by 10 landmark values of -1 (no landmarks; the repo's loss masks them).
- RetinaFace (Pytorch_Retinaface): `label.txt` with `# <id>.png` and one row per face
  `x y w h` + 15 values of -1 (landmarks absent; the repo then trains box + class only) + `1.0`.

Faces: WIDER train boxes that are not flagged invalid, mapped to the P1 image, clipped to it,
kept if at least 1 px wide and high; duplicate rows removed. Images left without a face are not
used (Pytorch_Retinaface cannot train on them).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import e2data

MIN_SIDE = 1.0


def p1_boxes(rec: dict, row: dict) -> np.ndarray:
    """Valid (not invalid-flagged) faces of one WIDER record in P1-image pixels, xyxy, clipped."""
    b = np.asarray(rec["boxes"], float).reshape(-1, 4)
    keep = ~np.asarray(rec["ignore"], bool).reshape(-1) if len(b) else np.zeros(0, bool)
    b = e2data.boxes_to_input(b[keep], row)
    W, H = row["lr_w"] * row["scale"], row["lr_h"] * row["scale"]
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, W)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, H)
    ok = ((b[:, 2] - b[:, 0]) >= MIN_SIDE) & ((b[:, 3] - b[:, 1]) >= MIN_SIDE)
    b = b[ok]
    if len(b):
        b = np.unique(np.round(b, 2), axis=0)
    return b


def yolo_rows(b: np.ndarray, W: int, H: int) -> list[str]:
    rows = set()
    for x1, y1, x2, y2 in b:
        cx, cy, w, h = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H
        vals = [min(max(v, 0.0), 1.0) for v in (cx, cy, w, h)]
        rows.add("0 " + " ".join(f"{v:.6f}" for v in vals) + " -1" * 10)
    return sorted(rows)


def retina_rows(b: np.ndarray) -> list[str]:
    return [f"{x1:.2f} {y1:.2f} {x2 - x1:.2f} {y2 - y1:.2f}" + " -1.0" * 15 + " 1.0" for x1, y1, x2, y2 in b]


def write_p1(image_id: str, cond: str, row: dict, data: bytes, rec: dict, out_dir) -> dict:
    """Write the P1 training image (PNG) and its YOLO label from the stored 18a bytes; manifest row."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    p1 = e2data.p1_input(img, int(row["scale"]))
    H, W = p1.shape[:2]
    b = p1_boxes(rec, row)
    out = dict(image_id=image_id, cond=cond, scale=int(row["scale"]), p1_w=W, p1_h=H, n_faces=int(len(b)),
               stored_md5=hashlib.md5(data).hexdigest())
    if len(b) == 0:
        return out
    out_dir = Path(out_dir)
    ok, buf = cv2.imencode(".png", p1, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError(f"PNG encoding failed for {image_id}")
    (out_dir / "yolo" / "images" / "train" / f"{image_id}.png").write_bytes(buf.tobytes())
    (out_dir / "yolo" / "labels" / "train" / f"{image_id}.txt").write_text("\n".join(yolo_rows(b, W, H)) + "\n")
    out["boxes"] = b
    return out


def build_one(args) -> dict:
    """(image_id, file, cond, images_root, rec, out_dir) -> manifest row (rebuilds the degraded image)."""
    image_id, rel, cond, images_root, rec, out_dir = args
    row, data = e2data.process_one((image_id, rel, cond, images_root))
    return write_p1(image_id, cond, row, data, rec, out_dir)


def build_shard(args) -> list[dict]:
    """(shard path, {image_id: WIDER record}, out_dir) -> manifest rows; uses the stored 18a images."""
    import tarfile
    shard, recs, out_dir = args
    cv2.setNumThreads(1)
    rows = e2data.read_rows(shard)
    out = []
    with tarfile.open(shard) as tf:
        for r in rows.to_dict("records"):
            data = tf.extractfile(r["member"]).read()
            out.append(write_p1(r["image_id"], r["cond"], r, data, recs[r["image_id"]], out_dir))
    return out


def prepare_dirs(out_dir: Path) -> None:
    for d in ("yolo/images/train", "yolo/labels/train", "yolo/images/val", "yolo/labels/val", "retina"):
        (Path(out_dir) / d).mkdir(parents=True, exist_ok=True)


def finish(rows: list[dict], out_dir: Path, n_val: int = 100) -> pd.DataFrame:
    """RetinaFace label.txt, a small YOLO val folder (links to train images; the repo needs one),
    and the manifest (without boxes)."""
    out_dir = Path(out_dir)
    used = sorted((r for r in rows if r["n_faces"] > 0), key=lambda r: r["image_id"])
    lines = []
    for r in used:
        lines.append(f"# {r['image_id']}.png")
        lines += retina_rows(r["boxes"])
    (out_dir / "retina" / "label.txt").write_text("\n".join(lines) + "\n")
    img_link = out_dir / "retina" / "images"
    if not img_link.exists():
        img_link.symlink_to(out_dir / "yolo" / "images" / "train", target_is_directory=True)
    for r in used[:n_val]:
        for sub, ext in (("images", ".png"), ("labels", ".txt")):
            dst = out_dir / "yolo" / sub / "val" / f"{r['image_id']}{ext}"
            if not dst.exists():
                dst.symlink_to(out_dir / "yolo" / sub / "train" / f"{r['image_id']}{ext}")
    m = pd.DataFrame([{k: v for k, v in r.items() if k != "boxes"} for r in rows]).sort_values("image_id")
    return m.reset_index(drop=True)
