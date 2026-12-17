"""Kaggle environment check before E2 training (notebook 18b). Changes nothing; prints a REPORT.

Run in a Kaggle notebook with Accelerator = GPU T4 x2 and Internet = on:
    !git clone -q https://github.com/ananya-csai/face-restoration-cctv-detection /kaggle/working/repo
    !python -u /kaggle/working/repo/tools/kaggle/probe.py

Checks: GPUs and speed, CPU/RAM/disk, ffmpeg, library versions, facexlib install + RetinaFace
weights + a training step (forward/backward) on GPU 0, YOLO5Face code at the pinned commit +
weights (SHA-256) + a training step with its own loss on GPU 1, import of its training code,
WIDER FACE train download from Hugging Face, and the time to rebuild degraded E2 images.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("/tmp/kaggle_working")
TMP = Path("/tmp/probe")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
R: dict = {}
PROBLEMS: list[str] = []
YOLO_DIR = TMP / "yolov5-face"
# Local test only (no GPU here): PROBE_LOCAL=1 runs the training steps on CPU with a small batch.
LOCAL = os.environ.get("PROBE_LOCAL") == "1"
BATCH, SIZE = (2, 320) if LOCAL else (8, 640)


def devices():
    import torch
    n = torch.cuda.device_count()
    return ("cuda:0", "cuda:1" if n > 1 else "cuda:0") if n else ("cpu", "cpu")


def sync(dev):
    import torch
    if dev.startswith("cuda"):
        torch.cuda.synchronize(dev)


def sh(cmd: str) -> tuple[int, str]:
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()


def step(name):
    def wrap(fn):
        t = time.time()
        try:
            R[name] = fn()
        except Exception as e:  # report and go on with the next check
            R[name] = f"FAILED: {type(e).__name__}: {e}"
            PROBLEMS.append(name)
            traceback.print_exc(limit=2)
        print(f"[{time.time() - t:7.1f} s] {name}: {R[name]}", flush=True)
        return fn
    return wrap


TMP.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)


@step("1 gpus")
def _():
    import torch
    n = torch.cuda.device_count()
    names = [torch.cuda.get_device_name(i) for i in range(n)]
    mem = [round(torch.cuda.get_device_properties(i).total_memory / 1e9, 1) for i in range(n)]
    if n < 2:
        raise RuntimeError(f"{n} GPU(s) visible; set Accelerator = GPU T4 x2 ({names})")
    return {"torch": torch.__version__, "cuda": torch.version.cuda, "n": n, "names": names, "mem_gb": mem}


@step("2 gpu speed (50 fp16 matmuls 4096)")
def _():
    import torch
    out = {}
    for i in range(torch.cuda.device_count()):
        x = torch.randn(4096, 4096, device=f"cuda:{i}", dtype=torch.float16)
        torch.cuda.synchronize(i); t = time.time()
        for _ in range(50):
            y = x @ x
        torch.cuda.synchronize(i); out[f"gpu{i}_s"] = round(time.time() - t, 2)
        del x, y
    return out


@step("3 machine")
def _():
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    return {"cpus": os.cpu_count(), "ram_gb": round(ram, 1),
            "free_working_gb": round(shutil.disk_usage(WORK).free / 1e9, 1),
            "free_tmp_gb": round(shutil.disk_usage("/tmp").free / 1e9, 1), "python": sys.version.split()[0]}


@step("4 tools and libraries")
def _():
    import cv2, numpy, pandas, scipy, skimage, torchvision
    code, ff = sh("ffmpeg -version")
    if code != 0:
        raise RuntimeError("ffmpeg missing (needed for the h264 condition)")
    import huggingface_hub
    return {"ffmpeg": ff.splitlines()[0][:60], "opencv": cv2.__version__, "numpy": numpy.__version__,
            "pandas": pandas.__version__, "scipy": scipy.__version__, "skimage": skimage.__version__,
            "torchvision": torchvision.__version__, "hf_hub": huggingface_hub.__version__,
            "repo_commit": sh(f"git -C {REPO} log --oneline -1")[1]}


@step("5 facexlib install + RetinaFace weights")
def _():
    code, out = sh(f"{sys.executable} -m pip install -q facexlib==0.3.0")
    if code != 0:
        raise RuntimeError(out[-400:])
    import facexlib, numpy
    from facexlib.detection import init_detection_model
    net = init_detection_model("retinaface_resnet50", half=False, device="cpu",
                               model_rootpath=str(TMP / "weights"))
    n = sum(p.numel() for p in net.parameters())
    return {"facexlib": facexlib.__version__, "numpy_after": numpy.__version__, "params_M": round(n / 1e6, 1)}


@step("6 RetinaFace training step on GPU 0")
def _():
    import torch
    from facexlib.detection import init_detection_model
    dev = devices()[0]
    net = init_detection_model("retinaface_resnet50", half=False, device=dev,
                               model_rootpath=str(TMP / "weights"))
    net.train()
    net.phase = "train"
    opt = torch.optim.SGD(net.parameters(), lr=1e-4, momentum=0.9)
    x = torch.randn(BATCH, 3, SIZE, SIZE, device=dev)
    if dev.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(dev)
    t = time.time()
    for _ in range(5):
        out = net(x)
        loss = sum(o.float().pow(2).mean() for o in out)
        opt.zero_grad(); loss.backward(); opt.step()
    sync(dev)
    mem = torch.cuda.max_memory_allocated(dev) / 1e9 if dev.startswith("cuda") else 0
    return {"device": dev, "outputs": [tuple(o.shape) for o in out], "s_per_step": round((time.time() - t) / 5, 2),
            "peak_mem_gb": round(mem, 1)}


@step("7 YOLO5Face code (pinned) + weights SHA-256")
def _():
    from frcd.detectors import YOLO5FACE_COMMIT, YOLO5FACE_REPO, YOLO5FACE_WEIGHTS, sha256_file
    code, out = sh(f"{sys.executable} -m pip install -q thop")   # models/yolo.py imports it
    if code != 0:
        raise RuntimeError(out[-400:])
    if not (YOLO_DIR / ".git").exists():
        code, out = sh(f"git clone -q {YOLO5FACE_REPO} {YOLO_DIR}")
        if code != 0:
            raise RuntimeError(out)
    code, out = sh(f"git -C {YOLO_DIR} checkout -q {YOLO5FACE_COMMIT}")
    if code != 0:
        raise RuntimeError(out)
    w = TMP / "weights" / YOLO5FACE_WEIGHTS["file"]
    w.parent.mkdir(parents=True, exist_ok=True)
    if not w.exists():
        code, out = sh(f"wget -q -O {w} {YOLO5FACE_WEIGHTS['url']}")
        if code != 0:
            raise RuntimeError(out)
    if sha256_file(w) != YOLO5FACE_WEIGHTS["sha256"]:
        raise RuntimeError("weights SHA-256 mismatch")
    return {"commit": YOLO5FACE_COMMIT[:8], "weights_mb": round(w.stat().st_size / 1e6, 1), "sha256": "ok"}


@step("8 YOLO5Face training step on GPU 1 (its own loss)")
def _():
    import torch, yaml
    sys.path.insert(0, str(YOLO_DIR))
    from utils.loss import compute_loss
    ck = torch.load(TMP / "weights" / "yolov5m-face.pt", map_location="cpu", weights_only=False)
    dev = devices()[1]
    m = ck["model"].float().to(dev)
    m.train()
    for p in m.parameters():
        p.requires_grad_(True)
    hyp = yaml.safe_load(open(YOLO_DIR / "data" / "hyp.finetune.yaml"))
    hyp["landmark"] = yaml.safe_load(open(YOLO_DIR / "data" / "hyp.scratch.yaml"))["landmark"]
    m.hyp, m.gr, m.nc = hyp, 1.0, 1
    x = torch.rand(BATCH, 3, SIZE, SIZE, device=dev)
    # image index, class, x, y, w, h (0-1), 10 landmark values = -1 (no landmarks; masked by the loss)
    t = torch.tensor([[0, 0, .5, .5, .10, .12] + [-1] * 10, [1, 0, .3, .4, .05, .06] + [-1] * 10,
                      [BATCH - 1, 0, .7, .2, .02, .03] + [-1] * 10], device=dev)
    opt = torch.optim.SGD(m.parameters(), lr=1e-4, momentum=0.9)
    if dev.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.time()
    for _ in range(5):
        p = m(x)
        loss, items = compute_loss(p, t, m)
        opt.zero_grad(); loss.backward(); opt.step()
    sync(dev)
    if not torch.isfinite(loss).all():
        raise RuntimeError(f"loss not finite: {items.tolist()}")
    mem = torch.cuda.max_memory_allocated(dev) / 1e9 if dev.startswith("cuda") else 0
    return {"device": dev, "loss_items(box,obj,cls,lmk,total)": [round(v, 4) for v in items.tolist()],
            "s_per_step": round((time.time() - t0) / 5, 2), "peak_mem_gb": round(mem, 1)}


@step("9 YOLO5Face training code imports")
def _():
    code, out = sh(f"cd {YOLO_DIR} && {sys.executable} -c \"import train; from utils.face_datasets import "
                   f"LoadFaceImagesAndLabels; print('ok')\"")
    return "ok" if code == 0 and out.strip().endswith("ok") else f"not importable (we use our own loop): {out[-300:]}"


@step("10 WIDER FACE train + labels from Hugging Face")
def _():
    from huggingface_hub import hf_hub_download, list_repo_files
    from frcd.colab import WIDER_FILES
    files = list_repo_files(WIDER_FILES["repo_id"], repo_type="dataset")
    zname = [f for f in files if f.endswith("WIDER_train.zip")][0]
    t = time.time()
    z = hf_hub_download(WIDER_FILES["repo_id"], zname, repo_type="dataset", local_dir=TMP / "hf")
    s = hf_hub_download(WIDER_FILES["repo_id"], WIDER_FILES["split_zip"], repo_type="dataset", local_dir=TMP / "hf")
    dl = time.time() - t
    t = time.time()
    sh(f"unzip -q -o {z} -d {TMP / 'wider'} && unzip -q -o {s} -d {TMP / 'wider'}")
    n = sum(1 for _ in (TMP / "wider" / "WIDER_train" / "images").rglob("*.jpg"))
    if n != 12880:
        raise RuntimeError(f"{n} train images (expected 12,880)")
    return {"zip_mb": round(Path(z).stat().st_size / 1e6), "download_s": round(dl), "unzip_s": round(time.time() - t),
            "images": n}


@step("11 rebuild 300 degraded E2 images (all CPUs)")
def _():
    from multiprocessing import Pool
    from frcd import datasets, e2data
    base = TMP / "wider"
    recs = datasets.load_wider_annotations(base / "wider_face_split" / "wider_face_train_bbx_gt.txt")
    a = e2data.assignment(recs).head(300)
    jobs = [(r.image_id, r.file, r.cond, str(base / "WIDER_train" / "images")) for r in a.itertuples()]
    t = time.time()
    with Pool(os.cpu_count()) as pool:
        out = pool.map(e2data.process_one, jobs, chunksize=4)
    s = time.time() - t
    conds = a.cond.value_counts().to_dict()
    return {"s_per_300": round(s, 1), "est_all_12880_min": round(s / 300 * 12880 / 60, 1),
            "conditions_seen": len(conds), "bytes_MB": round(sum(len(b) for _, b in out) / 1e6, 1)}


print("=" * 70)
print("REPORT")
print(json.dumps(R, indent=1, default=str))
print("PROBLEMS:", PROBLEMS if PROBLEMS else "none")
print("=" * 70)
(WORK / "probe_report.json").write_text(json.dumps({"report": R, "problems": PROBLEMS}, indent=1, default=str))
