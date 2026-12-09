"""Run one shard of the main study from the command line (lab GPU / laptop).

Example (WIDER test, shard 0 of 3, all 14 conditions):
  python tools/run_study.py --manifest manifests/wider_test.csv --images /data/WIDER_val/images \
      --weights /data/weights --out /data/outputs --tag wider_test --shard 0 --num-shards 3

The manifest needs columns image_id, file (path relative to --images).
Copy the finished shard folders back to Drive outputs/<tag>/ ; logs from different
machines never overwrite each other.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

ARMS = ("P0", "P1", "P2", "P3_gfpgan", "P3_codeformer_0.5")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--conds", default="all", help="comma list or 'all'")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--cand-mode", default="union", choices=["union", "own"])
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--hours", type=float, default=None, help="stop cleanly after this many hours")
    a = ap.parse_args()

    import torch
    from tqdm import tqdm
    from frcd import degrade, detectors, restore, study

    gpu = torch.cuda.is_available()
    print("GPU:", torch.cuda.get_device_name(0) if gpu else "none (this will be very slow)")
    conds = degrade.CONDITIONS if a.conds == "all" else a.conds.split(",")
    arms = tuple(a.arms.split(","))
    DET = {n: detectors.build_detector(n, a.weights, use_gpu=gpu) for n in ("retinaface_r50", "scrfd_10g")}
    MODELS = {"esr2": restore.RealESRGAN(2, a.weights), "esr4": restore.RealESRGAN(4, a.weights),
              "gfpgan": restore.FaceRestorer("gfpgan", a.weights),
              "codeformer": restore.FaceRestorer("codeformer", a.weights),
              "zerodce": restore.ZeroDCE(a.weights)}
    man = pd.read_csv(a.manifest, dtype={"image_id": str})
    sync = torch.cuda.synchronize if gpu else None
    counts = study.run_shard(man, a.images, a.out, a.tag, conds, DET, MODELS, arms, a.shard, a.num_shards,
                             a.cand_mode, a.fp16, sync, tqdm, a.hours * 3600 if a.hours else None)
    print(counts)


if __name__ == "__main__":
    main()
