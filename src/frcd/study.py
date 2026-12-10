"""Main-study runner: the same code on Colab, a lab GPU or a laptop.

Work is split into shards (image k, k+n, k+2n, ... of a sorted list), so several
machines can run different shards of the same experiment at the same time. Every
finished image is appended to its own shard log, so a run can stop at any moment and
continue later. Shard logs of one condition are merged with `read_condition`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import runlog
from .pipeline import run_image


def shard_ids(ids: list[str], shard: int, num_shards: int) -> list[str]:
    if not 0 <= shard < num_shards:
        raise ValueError("need 0 <= shard < num_shards")
    return sorted(ids)[shard::num_shards]


def shard_log(out_dir: str | Path, tag: str, cond: str, shard: int, num_shards: int) -> Path:
    return Path(out_dir) / tag / cond / f"shard{shard}of{num_shards}.jsonl"


def record(o: dict, image_id: str) -> dict:
    return {"image_id": image_id, "params": o["params"], "ms": o["ms"],
            "n_cands": {k: len(v) for k, v in o["cands"].items()},
            "cands": o["cands"], "cand_blur": o.get("cand_blur", {}), "oracle_n": o.get("oracle_n", {}),
            "dets": {f"{a}|{d}": v for (a, d), v in o["dets"].items()}}


def run_shard(manifest: pd.DataFrame, images_root: str | Path, out_dir: str | Path, tag: str,
              conds: list[str], detectors: dict, models: dict, arms: tuple, shard: int = 0,
              num_shards: int = 1, cand_mode: str = "own", fp16: bool = False, sync=None,
              progress=None, time_budget_s: float | None = None, gt: dict | None = None) -> dict:
    """Run every condition on this shard's images. Returns counts per condition.
    Stops cleanly (after a finished image) when `time_budget_s` is used up."""
    t_start = time.time()
    files = dict(zip(manifest.image_id.astype(str), manifest.file))
    mine = shard_ids(list(files), shard, num_shards)
    info = Path(out_dir) / tag / "run_info.jsonl"
    runlog.append(info, {"image_id": f"start-{time.time():.0f}", "shard": shard, "num_shards": num_shards,
                         "arms": list(arms), "conds": conds, "cand_mode": cand_mode, "fp16": fp16,
                         "env": runlog.environment()})
    counts = {}
    for cond in conds:
        log = shard_log(out_dir, tag, cond, shard, num_shards)
        done = runlog.done_ids(log)
        todo = [i for i in mine if i not in done]
        extra = tuple("LL_" + a for a in arms) if "lowlight" in cond else ()
        it = progress(todo, desc=f"{tag} {cond} [{shard}/{num_shards}]") if progress else todo
        n = 0
        for image_id in it:
            if time_budget_s is not None and time.time() - t_start > time_budget_s:
                counts[cond] = n
                counts["stopped_early"] = True
                return counts
            img = cv2.imread(str(Path(images_root) / files[image_id]))
            if img is None:
                raise FileNotFoundError(Path(images_root) / files[image_id])
            o = run_image(img, cond, image_id, detectors, models, arms=tuple(arms) + extra,
                          cand_mode=cand_mode, sync=sync, fp16=fp16,
                          gt=gt.get(image_id) if gt is not None else None)
            runlog.append(log, record(o, image_id))
            n += 1
        counts[cond] = n
    return counts


def read_condition(out_dir: str | Path, tag: str, cond: str) -> dict[str, dict]:
    """All shard logs of one condition merged: {image_id: record} (last one wins)."""
    recs = {}
    for p in sorted((Path(out_dir) / tag / cond).glob("shard*.jsonl")):
        for r in runlog.read(p):
            recs[r["image_id"]] = r
    return recs


def progress_table(out_dir: str | Path, tag: str, conds: list[str], n_images: int) -> pd.DataFrame:
    rows = [{"cond": c, "done": len(read_condition(out_dir, tag, c)), "of": n_images} for c in conds]
    d = pd.DataFrame(rows)
    d["percent"] = (100 * d.done / max(n_images, 1)).round(1)
    return d
