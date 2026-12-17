"""E2 fine-tuning of RetinaFace-R50 (DECISIONS 10.9 E / E2). Runs on one GPU.

The loop is the one of Pytorch_Retinaface `train.py` (pinned commit): its WiderFaceDetection
dataset, `preproc` augmentation (840 px crops), MultiBoxLoss(2, 0.35, True, 0, True, 7, 0.35, False),
PriorBox, loss = 2 * loc + conf + landmark, SGD (momentum 0.9, weight decay 5e-4), no warm-up.
Changes for fine-tuning (as committed): start from the released weights (the facexlib file our
detector uses; identical network), learning rate 1e-4 (0.1 x the repo's 1e-3), constant (the
repo's decay epochs 70/90 are never reached), one GPU with batch size --batch.

Number of epochs: a speed check times 30 iterations (after 5 warm-up iterations) with the real
data loader; epochs = floor(budget / (seconds per iteration x iterations per epoch)), at least 1.
The weights are then reloaded, so the check does not change the model. The last checkpoint
(end of the last epoch) is the result; a checkpoint is written after every epoch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True, help="Pytorch_Retinaface folder (pinned commit)")
ap.add_argument("--label", required=True, help="label.txt (images/ next to it)")
ap.add_argument("--weights", required=True, help="released RetinaFace-R50 weights")
ap.add_argument("--out", required=True)
ap.add_argument("--budget-h", type=float, required=True)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--img", type=int, default=0, help="0 = the repo's 840 (dry runs use less)")
ap.add_argument("--max-epochs", type=int, default=0, help="dry runs only")
ap.add_argument("--max-iters-per-epoch", type=int, default=0, help="dry runs only")
ap.add_argument("--cpu", action="store_true", help="dry runs only")
ap.add_argument("--n-timed", type=int, default=120, help="speed-check iterations (dry runs use fewer)")
args = ap.parse_args()

sys.path.insert(0, args.code)
if args.cpu:   # the repo calls .cuda() directly; make it a no-op for a CPU dry run
    torch.Tensor.cuda = lambda self, *a, **k: self
import layers.modules.multibox_loss as mbl  # noqa: E402
from data import WiderFaceDetection, cfg_re50, detection_collate, preproc  # noqa: E402
from layers.functions.prior_box import PriorBox  # noqa: E402
from layers.modules import MultiBoxLoss  # noqa: E402
from models.retinaface import RetinaFace  # noqa: E402

if args.cpu:
    mbl.GPU = False
DEV = torch.device("cpu" if args.cpu else "cuda:0")
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "train_log.csv", "a")


def log(msg):
    print(time.strftime("%H:%M:%S"), "[retinaface]", msg, flush=True)


def seed_all(s=0):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def load_released(net):
    sd = torch.load(args.weights, map_location="cpu", weights_only=False)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    net.load_state_dict(sd, strict=True)


cfg = dict(cfg_re50); cfg["pretrain"] = False
img_dim = args.img or cfg["image_size"]
rgb_mean = (104, 117, 123)
seed_all(0)
net = RetinaFace(cfg=cfg, phase="train"); load_released(net); net.to(DEV).train()
torch.backends.cudnn.benchmark = True
criterion = MultiBoxLoss(2, 0.35, True, 0, True, 7, 0.35, False)
with torch.no_grad():
    priors = PriorBox(cfg, image_size=(img_dim, img_dim)).forward().to(DEV)
dataset = WiderFaceDetection(args.label, preproc(img_dim, rgb_mean))
BATCH = args.batch
N_TIMED = args.n_timed
CAP_H = 1.1 * args.budget_h   # safety stop at an epoch boundary (learning rate is constant, so harmless)


def n_iters(batch):
    n = math.ceil(len(dataset) / batch)
    return min(n, args.max_iters_per_epoch) if args.max_iters_per_epoch else n


def make_opt():
    return torch.optim.SGD(net.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)


def loader(epoch):
    g = torch.Generator(); g.manual_seed(1000 + epoch)
    return torch.utils.data.DataLoader(dataset, BATCH, shuffle=True, num_workers=args.workers,
                                       collate_fn=detection_collate, generator=g, drop_last=False,
                                       worker_init_fn=lambda w: np.random.seed(1000 * (epoch + 1) + w))  # >= 0 (check: epoch -1)


def step(opt, images, targets):
    images = images.to(DEV)
    targets = [a.to(DEV) for a in targets]
    out = net(images)
    loss_l, loss_c, loss_landm = criterion(out, priors, targets)
    loss = cfg["loc_weight"] * loss_l + loss_c + loss_landm
    opt.zero_grad(); loss.backward(); opt.step()
    if not torch.isfinite(loss):
        raise FloatingPointError(f"loss not finite: {loss_l.item()} {loss_c.item()} {loss_landm.item()}")
    return loss_l.item(), loss_c.item(), loss_landm.item()


def sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize()


def speed_check():
    """Seconds per iteration over N_TIMED iterations after 5 warm-up ones (the weights are reloaded after).
    About 2 minutes on a T4, so it overlaps YOLO5Face's start and speed check (shared CPUs)."""
    opt = make_opt(); it = iter(loader(-1))
    for _ in range(5):
        step(opt, *next(it))
    sync(); t0 = time.time(); done = 0
    for _ in range(N_TIMED):
        try:
            b = next(it)
        except StopIteration:
            break
        step(opt, *b); done += 1
    sync()
    return (time.time() - t0) / max(done, 1)


# ---- speed check; batch halved if it does not fit in GPU memory (before any real training) ----
while True:
    try:
        sec_it = speed_check()
        break
    except torch.cuda.OutOfMemoryError:
        if BATCH <= 2:
            raise
        BATCH //= 2
        torch.cuda.empty_cache(); load_released(net); net.train()
        log(f"out of GPU memory: batch size now {BATCH}")
epoch_size = n_iters(BATCH)
log(f"{len(dataset)} training images, batch {BATCH}, {epoch_size} iterations per epoch, image {img_dim} px")
epochs = max(1, int(args.budget_h * 3600 // (sec_it * epoch_size)))
if args.max_epochs:
    epochs = min(epochs, args.max_epochs)
mem = torch.cuda.max_memory_allocated() / 1e9 if DEV.type == "cuda" else 0.0
log(f"speed check: {sec_it:.3f} s/iteration -> {sec_it * epoch_size / 60:.1f} min/epoch -> {epochs} epochs "
    f"in the {args.budget_h} h budget (peak GPU memory {mem:.1f} GB)")
seed_all(0); load_released(net); net.train(); opt = make_opt()
info = dict(detector="retinaface_r50", images=len(dataset), batch=BATCH, lr=args.lr, img=img_dim,
            iters_per_epoch=epoch_size, sec_per_iter_check=round(sec_it, 4), epochs=epochs,
            budget_h=args.budget_h, peak_mem_gb=round(mem, 2), started=time.strftime("%Y-%m-%d %H:%M:%S"))
(OUT / "plan.json").write_text(json.dumps(info, indent=1))
if LOG.tell() == 0:
    LOG.write("epoch,iteration,loc,conf,landm,seconds\n")

# ---- training ----
t_start = time.time()
for ep in range(1, epochs + 1):
    sums, n = np.zeros(3), 0
    for i, (images, targets) in enumerate(loader(ep)):
        if i >= epoch_size:
            break
        ls = step(opt, images, targets)
        sums += ls; n += 1
        if (i + 1) % 200 == 0 or i + 1 == epoch_size:
            m = sums / n
            LOG.write(f"{ep},{i + 1},{m[0]:.4f},{m[1]:.4f},{m[2]:.4f},{time.time() - t_start:.0f}\n"); LOG.flush()
    tmp = OUT / "retinaface_e2_last.pth.part"
    torch.save(net.state_dict(), tmp); tmp.replace(OUT / "retinaface_e2_last.pth")
    m = sums / max(n, 1)
    log(f"epoch {ep}/{epochs} done: loc {m[0]:.4f} conf {m[1]:.4f} | {(time.time() - t_start) / 3600:.2f} h")
    (OUT / "progress.json").write_text(json.dumps({"epoch": ep, "epochs": epochs, "hours": round((time.time() - t_start) / 3600, 3)}))
    if ep < epochs and (time.time() - t_start) / 3600 > CAP_H:
        log(f"time cap {CAP_H:.1f} h passed: stopping after epoch {ep} of {epochs} (recorded)")
        epochs_done = ep
        break
else:
    epochs_done = epochs

w = OUT / "retinaface_e2_last.pth"
info.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), train_hours=round((time.time() - t_start) / 3600, 3),
            epochs_done=epochs_done, stopped_by_cap=epochs_done < epochs, weights=w.name, sha256=hashlib.sha256(w.read_bytes()).hexdigest())
(OUT / "summary.json").write_text(json.dumps(info, indent=1))
log(f"FINISHED: {epochs_done} of {epochs} epochs, {info['train_hours']} h, sha256 {info['sha256'][:12]}")
