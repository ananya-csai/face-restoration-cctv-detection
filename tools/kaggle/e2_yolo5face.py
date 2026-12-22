"""E2 fine-tuning of YOLO5Face-m (DECISIONS 10.9 E / E2). Runs on one GPU.

The repo's own `train.py` (pinned commit) does the training, through `yolo5face_launch.py`:
start from the released yolov5m-face weights, `hyp.finetune.yaml` (its fine-tuning settings;
plus the landmark gain 0.005 of hyp.scratch.yaml, which the fine-tune file lacks and the loss
needs; our faces have no landmarks, which the loss masks), image size 800 and batch 16 (repo
defaults; batch 8 if 16 does not fit in memory), --noautoanchor (keep the released anchors),
--notest (the repo still tests the final epoch on a 100-image folder; not used by us).

Number of epochs: a speed check runs train.py for one epoch on 1,000 training images; seconds
per image x training images gives the epoch time; epochs = floor(budget / epoch time), at least 1.
The last checkpoint (weights/last.pt) is the result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True, help="yolov5-face folder (pinned commit)")
ap.add_argument("--data-dir", required=True, help="folder with images/{train,val} and labels/{train,val}")
ap.add_argument("--weights", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--budget-h", type=float, required=True)
ap.add_argument("--img", type=int, default=800)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--device", default="0")
ap.add_argument("--check-images", type=int, default=1000)
ap.add_argument("--max-epochs", type=int, default=0, help="dry runs only")
ap.add_argument("--epochs", type=int, default=0, help="fixed number of epochs: no speed check (DECISIONS 10.11)")
ap.add_argument("--seed", type=int, default=2, help="training seed (the repo's own is 2)")
args = ap.parse_args()

HERE = Path(__file__).resolve().parent
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
D = Path(args.data_dir)
CODE = Path(args.code)


def log(msg):
    print(time.strftime("%H:%M:%S"), "[yolo5face]", msg, flush=True)


hyp = yaml.safe_load(open(CODE / "data" / "hyp.finetune.yaml"))
hyp["landmark"] = yaml.safe_load(open(CODE / "data" / "hyp.scratch.yaml"))["landmark"]
(OUT / "hyp_e2.yaml").write_text(yaml.safe_dump(hyp, sort_keys=False))
(OUT / "data_e2.yaml").write_text(yaml.safe_dump(
    {"train": str(D / "images" / "train"), "val": str(D / "images" / "val"), "nc": 1, "names": ["face"]}))
n_train = len(list((D / "images" / "train").glob("*.png")))

# Start checkpoint: the released model weights unchanged, with the old training state removed
# (the released file still holds epoch 118 and its optimizer; train.py would then add our epochs
# to 118 and restore that optimizer). Same form as the repo's own strip_optimizer().
sys.path.insert(0, str(CODE))
import torch  # noqa: E402

ck = torch.load(args.weights, map_location="cpu", weights_only=False)
released_epoch = ck.get("epoch")
start = {"epoch": -1, "best_fitness": None, "training_results": None, "model": ck["model"], "optimizer": None,
         "wandb_id": None}
START = OUT / "start_from_released.pt"
torch.save(start, START)
del ck, start
log(f"start checkpoint written (released file had epoch {released_epoch}; now -1, no optimizer state)")

# speed-check subset: links to the first N training images
S = Path("/tmp/e2_yolo_check")
shutil.rmtree(S, ignore_errors=True)
for sub in ("images/train", "labels/train"):
    (S / sub).mkdir(parents=True)
for p in sorted((D / "images" / "train").glob("*.png"))[: args.check_images]:
    (S / "images" / "train" / p.name).symlink_to(p)
    (S / "labels" / "train" / (p.stem + ".txt")).symlink_to(D / "labels" / "train" / (p.stem + ".txt"))
(OUT / "data_check.yaml").write_text(yaml.safe_dump(
    {"train": str(S / "images" / "train"), "val": str(D / "images" / "val"), "nc": 1, "names": ["face"]}))
env = dict(os.environ, WANDB_MODE="disabled", WANDB_DISABLED="true", PYTHONUNBUFFERED="1", E2_SEED=str(args.seed))


def run(data_yaml, epochs, batch, name, logfile):
    cmd = [sys.executable, str(HERE / "yolo5face_launch.py"), str(CODE),
           "--weights", str(START), "--cfg", "", "--data", str(data_yaml), "--hyp", str(OUT / "hyp_e2.yaml"),
           "--epochs", str(epochs), "--batch-size", str(batch), "--img-size", str(args.img), str(args.img),
           "--device", args.device, "--workers", str(args.workers), "--noautoanchor", "--notest",
           "--project", str(OUT), "--name", name, "--exist-ok"]
    t = time.time()
    with open(logfile, "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    return r.returncode, time.time() - t


def tail(p, n=15):
    return "\n".join(Path(p).read_text(errors="replace").splitlines()[-n:])


batch = args.batch
if args.epochs:   # fixed run (another seed of a finished one): same epochs and batch, no speed check
    epochs, sec_img = args.epochs, 0.0
    log(f"{n_train} images, {epochs} epochs (fixed), batch {batch}, seed {args.seed}")
else:
    for attempt in range(2):
        code, sec = run(OUT / "data_check.yaml", 1, batch, "speed_check", OUT / "speed_check.log")
        if code == 0:
            break
        txt = Path(OUT / "speed_check.log").read_text(errors="replace")
        if "out of memory" in txt.lower() and batch > 8:
            log(f"batch {batch} does not fit in GPU memory; using 8")
            batch = 8
            continue
        log("speed check FAILED:\n" + tail(OUT / "speed_check.log", 30))
        sys.exit(1)
    else:
        log("speed check FAILED twice:\n" + tail(OUT / "speed_check.log", 30))
        sys.exit(1)
    n_check = len(list((S / "images" / "train").glob("*.png")))
    sec_img = sec / n_check
    epochs = max(1, int(args.budget_h * 3600 // (sec_img * n_train)))
    if args.max_epochs:
        epochs = min(epochs, args.max_epochs)
    log(f"speed check: {sec:.0f} s for one epoch of {n_check} images (incl. start-up) -> "
        f"{sec_img * n_train / 60:.1f} min/epoch for {n_train} images -> {epochs} epochs in {args.budget_h} h (batch {batch})")
info = dict(detector="yolo5face_m", images=n_train, batch=batch, img=args.img, sec_per_image_check=round(sec_img, 4),
            epochs=epochs, seed=args.seed, budget_h=args.budget_h, hyp=hyp, started=time.strftime("%Y-%m-%d %H:%M:%S"))
(OUT / "plan.json").write_text(json.dumps(info, indent=1))
shutil.rmtree(OUT / "speed_check", ignore_errors=True)
shutil.rmtree(OUT / "train", ignore_errors=True)   # leftovers of an interrupted run

code, sec = run(OUT / "data_e2.yaml", epochs, batch, "train", OUT / "train.log")
w = OUT / "train" / "weights" / "last.pt"
if code != 0 or not w.exists():
    log(f"TRAINING FAILED (exit {code}):\n" + tail(OUT / "train.log", 30))
    sys.exit(1)
info.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), train_hours=round(sec / 3600, 3), epochs_done=epochs,
            weights="train/weights/last.pt", sha256=hashlib.sha256(w.read_bytes()).hexdigest())
(OUT / "summary.json").write_text(json.dumps(info, indent=1))
log(f"FINISHED: {epochs} epochs, {info['train_hours']} h, sha256 {info['sha256'][:12]}")
