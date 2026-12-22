"""Runs YOLO5Face `train.py` (pinned commit) with five environment fixes, nothing else changed
(plus the seed, if E2_SEED is set; the repo's own seed is 2, DECISIONS 10.11):
- torch.load defaults to weights_only=False (the repo's checkpoints are full pickled models;
  PyTorch >= 2.6 refuses them by default),
- Weights & Biases off: the module is blocked, so train.py's `import wandb` fails and it runs with
  wandb = None (WANDB_MODE=disabled alone was not enough: with wandb installed, as on Colab, train.py
  still opened its batch pictures for wandb while they were being written and crashed),
- `plot_labels` (a seaborn pair plot of every training box, minutes for 150k boxes) is skipped,
- NumPy >= 2.4 removed np.trapz (renamed np.trapezoid, same function); the repo's AP code
  (utils/metrics.py) calls np.trapz, so the old name is pointed at the new one,
- the fork writes results and checkpoints only after epoch 20 (`... and epoch > 20:`); that
  condition is removed (in a copy, train_e2.py) so that every epoch, and above all the last one,
  is saved even when fewer than 21 epochs fit in the time budget.
Usage: python yolo5face_launch.py <yolov5-face folder> <train.py arguments...>
"""
import functools
import os
import runpy
import sys

sys.modules["wandb"] = None   # makes `import wandb` raise ImportError -> train.py uses wandb = None

code = os.path.abspath(sys.argv[1])
os.chdir(code)
sys.path.insert(0, code)
import numpy as np  # noqa: E402
import torch  # noqa: E402

if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid
torch.load = functools.partial(torch.load, weights_only=False)
import utils.plots  # noqa: E402

utils.plots.plot_labels = lambda *a, **k: None

OLD = "        if rank in [-1, 0] and epoch > 20:\n"
NEW = "        if rank in [-1, 0]:  # E2: save every epoch (fork had: and epoch > 20)\n"
src = open(os.path.join(code, "train.py")).read()
if src.count(OLD) != 1:
    raise SystemExit("train.py differs from the pinned commit (save condition not found once)")
src = src.replace(OLD, NEW)
SEED = int(os.environ.get("E2_SEED", "2"))
if src.count("    init_seeds(2 + rank)\n") != 1:
    raise SystemExit("train.py differs from the pinned commit (seed line not found once)")
src = src.replace("    init_seeds(2 + rank)\n", f"    init_seeds({SEED} + rank)\n")
dst = os.path.join(code, "train_e2.py")
with open(dst, "w") as f:
    f.write(src)
print(f"E2 launcher: init_seeds({SEED} + rank)", flush=True)
sys.argv = ["train_e2.py"] + sys.argv[2:]
runpy.run_path(dst, run_name="__main__")
