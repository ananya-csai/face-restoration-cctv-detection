"""Main-study runner: the same code on Colab, a lab GPU or a laptop.

Work is split into shards (image k, k+n, k+2n, ... of a sorted list), so several
machines can run different shards of the same experiment at the same time. Every
finished image is appended to its own shard log, so a run can stop at any moment and
continue later. Shard logs of one condition are merged with `read_condition`.
"""

from __future__ import annotations

import json
import os
import re
import time
import traceback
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
            "gated_n": o.get("gated_n", {}), "reused": o.get("reused", {}),
            "p4_faces": o.get("p4_faces", {}),
            "gate_p": {k: np.asarray(v, float).round(6).tolist() for k, v in o.get("gate_p", {}).items()},
            "dets": {f"{a}|{d}": v for (a, d), v in o["dets"].items()}}


def run_shard(manifest: pd.DataFrame, images_root: str | Path, out_dir: str | Path, tag: str,
              conds: list[str], detectors: dict, models: dict, arms: tuple, shard: int = 0,
              num_shards: int = 1, cand_mode: str = "own", fp16: bool = False, sync=None,
              progress=None, time_budget_s: float | None = None, gt: dict | None = None,
              meta: dict | None = None, max_consecutive_errors: int = 5, add_ll: bool = True,
              chunk: int = 20) -> dict:
    """Run every condition on this shard's images. Returns counts per condition.
    Stops cleanly (after a finished image) when `time_budget_s` is used up.

    An image that fails (for example a CUDA out-of-memory on one unusual image) is written
    to `<tag>/errors.jsonl` and skipped, so one bad image cannot end an overnight run; it is
    not marked as done, so the next run tries it again, and the analysis reports any image
    that is still missing. `max_consecutive_errors` failures in a row stop the run, because
    that means a real bug and not one bad image.

    Records are written in chunks of `chunk` images, each to a NEW file
    `<shard>_c<time>_<k>.jsonl` written once (temporary name, then renamed). Appending many
    times to one large file on the Google Drive mount lost already-written lines on 19 Dec
    (Drive restored an older copy), so a file is never appended to after it is written.
    `chunk=0` keeps the old single-file appending (tests only). A disconnect loses at most
    the unwritten chunk; those images are redone on the next run."""
    t_start = time.time()
    files = dict(zip(manifest.image_id.astype(str), manifest.file))
    mine = shard_ids(list(files), shard, num_shards)
    info = Path(out_dir) / tag / "run_info.jsonl"
    errlog = Path(out_dir) / tag / "errors.jsonl"
    runlog.append(info, {"image_id": f"start-{time.time():.0f}", "shard": shard, "num_shards": num_shards,
                         "arms": list(arms), "conds": conds, "cand_mode": cand_mode, "fp16": fp16,
                         "meta": json.loads(json.dumps(meta or {}, default=str)),
                         "env": runlog.environment()})
    counts = {"errors": 0}
    streak = 0
    for cond in conds:
        log = shard_log(out_dir, tag, cond, shard, num_shards)
        done = shard_done(log)
        todo = [i for i in mine if i not in done]
        buf = []
        extra = tuple("LL_" + a for a in arms) if ("lowlight" in cond and add_ll) else ()
        it = progress(todo, desc=f"{tag} {cond} [{shard}/{num_shards}]") if progress else todo
        n = 0
        for image_id in it:
            if time_budget_s is not None and time.time() - t_start > time_budget_s:
                _write_chunk(log, buf)
                counts[cond] = n
                counts["stopped_early"] = True
                return counts
            try:
                img = cv2.imread(str(Path(images_root) / files[image_id]))
                if img is None:
                    raise FileNotFoundError(Path(images_root) / files[image_id])
                o = run_image(img, cond, image_id, detectors, models, arms=tuple(arms) + extra,
                              cand_mode=cand_mode, sync=sync, fp16=fp16,
                              gt=gt.get(image_id) if gt is not None else None)
            except Exception as e:  # noqa: BLE001 - logged, retried on the next run
                streak += 1
                counts["errors"] += 1
                runlog.append(errlog, {"image_id": image_id, "cond": cond, "shard": shard,
                                       "error": repr(e), "trace": traceback.format_exc(),
                                       "time": time.strftime("%Y-%m-%d %H:%M:%S")})
                _free_gpu()
                if streak >= max_consecutive_errors:
                    _write_chunk(log, buf)
                    raise RuntimeError(f"{streak} images failed in a row; last error: {e!r}. "
                                       f"Details in {errlog}") from e
                continue
            streak = 0
            if chunk:
                buf.append(record(o, image_id))
                if len(buf) >= chunk:
                    _write_chunk(log, buf)
                    buf = []
            else:
                runlog.append(log, record(o, image_id))
            n += 1
        _write_chunk(log, buf)
        counts[cond] = n
    return counts


def shard_done(log: str | Path) -> set:
    """Image ids saved for one shard: its main file plus every chunk file."""
    log = Path(log)
    ids = runlog.done_ids(log)
    if log.parent.exists():
        for p in log.parent.glob(f"{log.stem}_c*.jsonl"):
            ids |= runlog.done_ids(p)
    return ids


_CHUNK_N = [0]


def _write_chunk(log: Path, recs: list) -> None:
    """Write `recs` to a new chunk file next to `log`, once: temporary name, then rename."""
    if not recs:
        return
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    _CHUNK_N[0] += 1
    name = f"{log.stem}_c{int(time.time() * 1000)}_{_CHUNK_N[0]}.jsonl"
    tmp = log.parent / ("." + name + ".tmp")
    with open(tmp, "w") as f:
        for r in recs:
            f.write(json.dumps(r, default=runlog._np) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, log.parent / name)


def _free_gpu() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


_ID = re.compile(r'^\{"image_id": "([^"]+)"')


def fast_ids(path: str | Path) -> set:
    """Image ids of complete lines, read from the start of each line only (display use:
    much faster than parsing every detection on Drive). A line counts only if it is
    closed (ends with '}' and a newline), so a half-written line is not counted."""
    path = Path(path)
    if not path.exists():
        return set()
    ids = set()
    with open(path, "rb") as f:
        for line in f:
            if not line.rstrip(b"\r\n").endswith(b"}") or not line.endswith(b"\n"):
                continue
            m = _ID.match(line[:300].decode("utf-8", "replace"))
            if m:
                ids.add(m.group(1))
    return ids


def count_done(out_dir: str | Path, tag: str, cond: str, among=None) -> int:
    """Images saved for a condition, over all shard files; with `among`, only those ids
    (use this shard's ids, so other shards' images are not counted as this shard's)."""
    ids = set()
    for p in sorted((Path(out_dir) / tag / cond).glob("shard*.jsonl")):
        ids |= fast_ids(p)
    return len(ids & set(among)) if among is not None else len(ids)


def read_condition(out_dir: str | Path, tag: str, cond: str) -> dict[str, dict]:
    """All shard logs of one condition merged: {image_id: record} (last one wins)."""
    recs = {}
    for p in sorted((Path(out_dir) / tag / cond).glob("shard*.jsonl")):
        for r in runlog.read(p):
            recs[r["image_id"]] = r
    return recs


def progress_table(out_dir: str | Path, tag: str, conds: list[str], n_images: int) -> pd.DataFrame:
    rows = [{"cond": c, "done": count_done(out_dir, tag, c), "of": n_images} for c in conds]
    d = pd.DataFrame(rows)
    d["percent"] = (100 * d.done / max(n_images, 1)).round(1)
    return d
