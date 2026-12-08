"""Dataset readers and the stratified WIDER FACE subset.

Ground truth is returned as dicts with:
    image_id : str   stable id used everywhere (file names, logs, splits)
    file     : str   path relative to the dataset image root
    boxes    : (N,4) float xyxy in original-image pixels
    ignore   : (N,) bool, True for faces excluded from scoring (e.g. WIDER 'invalid')
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .boxes import xywh_to_xyxy


# --------------------------------------------------------------------- WIDER FACE
def load_wider_annotations(txt_path: str | Path) -> list[dict]:
    """Parse WIDER FACE `wider_face_val_bbx_gt.txt` (or train).

    Format per image: relative path line, count line, then `count` lines of
    `x y w h blur expression illumination invalid occlusion pose`.
    An image with 0 faces is followed by a single all-zero line.
    Zero-area boxes are dropped; boxes flagged invalid are kept but ignored.
    """
    lines = [ln.strip() for ln in Path(txt_path).read_text().splitlines()]
    out, i = [], 0
    while i < len(lines):
        if not lines[i]:
            i += 1
            continue
        rel = lines[i]
        n = int(lines[i + 1])
        rows = lines[i + 2: i + 2 + max(n, 1)]
        i += 2 + max(n, 1)
        boxes, ignore, attrs = [], [], []
        if n > 0:
            for r in rows:
                v = [int(x) for x in r.split()]
                x, y, w, h = v[:4]
                if w <= 0 or h <= 0:
                    continue
                boxes.append((x, y, w, h))
                ignore.append(bool(v[7]) if len(v) > 7 else False)
                attrs.append(v[4:10])
        b = xywh_to_xyxy(np.array(boxes, dtype=np.float64)) if boxes else np.zeros((0, 4))
        out.append({
            "image_id": Path(rel).stem,
            "file": rel,
            "boxes": b,
            "ignore": np.array(ignore, dtype=bool),
            "attrs": np.array(attrs, dtype=np.int64).reshape(-1, 6),
        })
    return out


def apply_wider_keep(records: list[dict], official_gt: list[dict],
                     setting: str = "hard") -> dict:
    """DECISIONS v0.3 rule 1: faces outside the official keep list are ignored.

    `official_gt` is `wider_official.load_gt(...)`. Faces are matched by their
    exact integer box (same annotation source), so the order of faces in the
    .txt and .mat files does not matter. Changes `ignore` in place and returns
    counts so the notebook can check that every kept face was found.
    """
    kept = {}
    for g in official_gt:
        b = g["boxes"][g["keep"][setting]]
        kept[g["name"]] = {(x, y, x + w, y + h) for x, y, w, h in b.tolist()}
    n_kept_matched = n_ignored_extra = 0
    for r in records:
        k = kept.get(r["image_id"], set())
        in_list = np.array([tuple(b) in k for b in r["boxes"].tolist()], dtype=bool)
        newly = ~in_list & ~r["ignore"]
        n_ignored_extra += int(newly.sum())
        n_kept_matched += int((in_list & ~r["ignore"]).sum())
        r["ignore"] = r["ignore"] | ~in_list
    return {"kept_faces_matched": n_kept_matched,
            "kept_faces_in_list": sum(len(v) for v in kept.values()),
            "newly_ignored": n_ignored_extra}


# ---------------------------------------------------------------------- DARK FACE
def load_darkface_label(txt_path: str | Path) -> np.ndarray:
    """DARK FACE label file: first line = count, then `x1 y1 x2 y2` per face.

    Format confirmed from the official eval tools (read_gt.m, boxoverlap.m).
    """
    lines = [ln.strip() for ln in Path(txt_path).read_text().splitlines() if ln.strip()]
    if not lines:
        return np.zeros((0, 4))
    n = int(float(lines[0]))
    rows = [[float(x) for x in ln.split()[:4]] for ln in lines[1:1 + n]]
    return np.array(rows, dtype=np.float64).reshape(-1, 4)


def load_darkface(image_dir: str | Path, label_dir: str | Path) -> list[dict]:
    image_dir, label_dir = Path(image_dir), Path(label_dir)
    out = []
    for lab in sorted(label_dir.glob("*.txt"), key=lambda p: (len(p.stem), p.stem)):
        img = None
        for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG"):
            cand = image_dir / f"{lab.stem}{ext}"
            if cand.exists():
                img = cand
                break
        if img is None:
            continue
        boxes = load_darkface_label(lab)
        out.append({
            "image_id": f"darkface_{lab.stem}",
            "file": img.name,
            "boxes": boxes,
            "ignore": np.zeros(len(boxes), dtype=bool),
        })
    return out


# ------------------------------------------------------------- stratified subset
def stable_seed(*parts) -> int:
    """Deterministic 32-bit seed from any parts (independent of PYTHONHASHSEED)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:8], 16)


def select_wider_subset(records: list[dict], n_total: int = 800, n_val: int = 200,
                        max_faces: int = 60, seed: int = 2026) -> pd.DataFrame:
    """Pick a face-size-stratified subset of WIDER FACE val and split it.

    - keep images with 1..max_faces valid faces (caps the cost of per-face restoration)
    - stratify on the median valid face height, in four quartile bins
    - equal draw per bin; the val/test split is stratified the same way
    """
    rows = []
    for r in records:
        valid = ~r["ignore"]
        n = int(valid.sum())
        if n < 1 or n > max_faces:
            continue
        h = r["boxes"][valid, 3] - r["boxes"][valid, 1]
        rows.append({"image_id": r["image_id"], "file": r["file"], "n_faces": n,
                     "median_h": float(np.median(h))})
    df = pd.DataFrame(rows)
    df["bin"] = pd.qcut(df["median_h"], 4, labels=False, duplicates="drop")
    rng = np.random.default_rng(seed)
    per_bin = n_total // df["bin"].nunique()
    picks = []
    for _, g in df.groupby("bin"):
        idx = rng.choice(len(g), size=min(per_bin, len(g)), replace=False)
        picks.append(g.iloc[np.sort(idx)])
    sub = pd.concat(picks).reset_index(drop=True)
    sub["split"] = "test"
    val_per_bin = n_val // sub["bin"].nunique()
    for _, g in sub.groupby("bin"):
        idx = rng.choice(g.index.to_numpy(), size=min(val_per_bin, len(g)), replace=False)
        sub.loc[idx, "split"] = "val"
    return sub.sort_values(["split", "image_id"]).reset_index(drop=True)
