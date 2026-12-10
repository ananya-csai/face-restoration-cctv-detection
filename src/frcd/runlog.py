"""Resumable JSONL logs on Google Drive.

Each line is one finished item. On restart, ids already in the file are skipped,
so a Colab disconnect loses at most the item in progress.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np


def done_ids(path: str | Path) -> set:
    path = Path(path)
    if not path.exists():
        return set()
    ids = set()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ids.add(json.loads(line)["image_id"])
            except (json.JSONDecodeError, KeyError):
                continue  # a half-written last line after a disconnect
    return ids


def append(path: str | Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, default=_np) + "\n"
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb") as f:   # a disconnect can leave a half-written last line:
            f.seek(-1, 2)              # start a new line so this record stays readable
            if f.read(1) != b"\n":
                line = "\n" + line
    with open(path, "a") as f:
        f.write(line)


def read(path: str | Path) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def dets_by_id(path: str | Path) -> dict:
    """Detections keyed by image id, as (N,5) arrays (last record wins)."""
    out = {}
    for r in read(path):
        out[r["image_id"]] = np.asarray(r["dets"], dtype=np.float64).reshape(-1, 5)
    return out


def environment() -> dict:
    env = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "python": platform.python_version()}
    try:
        import torch
        env["torch"] = torch.__version__
        env["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return env


def _np(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))
