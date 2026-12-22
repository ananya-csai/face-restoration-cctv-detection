"""Notebook 18b (Colab: one detector per session on the L4, with --single-gpu --only; written first for
Kaggle, where both trained at once on 2 GPUs): E2 degradation-aware fine-tuning of RetinaFace-R50 and YOLO5Face-m
(DECISIONS 10.9 E and its Kaggle amendment E2). Start it with "Save Version -> Save & Run All";
it runs in the background (about 10 h) and leaves its results in /kaggle/working/e2_out.

Steps: code and weights (pinned, SHA-256 checked) -> WIDER FACE train from Hugging Face ->
rebuild the E2 training images (frcd.e2data, same code and seeds as notebook 18a; P1 form,
lossless PNG) -> train both detectors at the same time, RetinaFace on GPU 0 and YOLO5Face on
GPU 1, each with its own time budget -> summary.

This script never stops with an error on purpose: a failure is printed in the log and in
e2_out/STATUS.txt, so whatever was finished is still saved by Kaggle.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from frcd import datasets, e2data, e2train  # noqa: E402
from frcd.detectors import YOLO5FACE_COMMIT, YOLO5FACE_REPO, YOLO5FACE_WEIGHTS, sha256_file  # noqa: E402

RETINA_REPO = "https://github.com/biubug6/Pytorch_Retinaface.git"
RETINA_COMMIT = "b984b4b775b2c4dced95c1eadd195a5c7d32a60b"
RETINA_WEIGHTS = {"url": "https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth",
                  "file": "detection_Resnet50_Final.pth",
                  "sha256": "6d1de9c2944f2ccddca5f5e010ea5ae64a39845a86311af6fdf30841b0a5a16d"}
N_TRAIN_IMAGES = 12880

ap = argparse.ArgumentParser()
ap.add_argument("--budget-h", type=float, default=9.0, help="training hours per detector")
ap.add_argument("--work", default="/tmp/e2")
ap.add_argument("--out", default="/kaggle/working/e2_out")
ap.add_argument("--shards", default="", help="folder with the notebook 18a shards (Colab): use these stored images")
ap.add_argument("--labels", default="", help="wider_face_train_bbx_gt.txt (with --shards)")
ap.add_argument("--single-gpu", action="store_true", help="one GPU: train with --only on cuda:0 (Colab)")
ap.add_argument("--workers", type=int, default=2, help="data-loader workers per trainer")
ap.add_argument("--yolo-epochs", type=int, default=0, help="YOLO5Face: fixed epochs, no speed check (DECISIONS 10.11)")
ap.add_argument("--yolo-seed", type=int, default=2, help="YOLO5Face training seed (the repo's own is 2)")
# dry runs only:
ap.add_argument("--wider-dir", default="", help="use this WIDER train folder instead of downloading")
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--small", action="store_true", help="tiny images/epochs for a dry run")
ap.add_argument("--only", choices=["both", "retinaface", "yolo5face"], default="both",
                help="train one detector only (used to rerun one that failed)")
ap.add_argument("--session-cap-h", type=float, default=11.4, help="stop any trainer still running (Kaggle: 12 h)")
args = ap.parse_args()

WORK, OUT = Path(args.work), Path(args.out)
OUT.mkdir(parents=True, exist_ok=True); WORK.mkdir(parents=True, exist_ok=True)
STATUS = OUT / "STATUS.txt"


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def sh(cmd, **kw):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd}\n{(r.stdout + r.stderr)[-1500:]}")
    return r.stdout.strip()


def fail(stage, e):
    msg = f"FAILED at {stage}: {type(e).__name__}: {e}"
    traceback.print_exc()
    STATUS.write_text(msg + "\n")
    print("=" * 70 + f"\n{msg}\nSend this to Claude (screenshot of the last 40 lines of the log).\n" + "=" * 70,
          flush=True)
    sys.exit(0)


def get_file(spec, folder):
    p = Path(folder) / spec["file"]
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        sh(f"wget -q -O {p}.part {spec['url']} && mv {p}.part {p}")
    if sha256_file(p) != spec["sha256"]:
        p.unlink()
        raise RuntimeError(f"{spec['file']}: SHA-256 check failed")
    return p


T0 = time.time()
STATUS.write_text("running\n")
# ---------------------------------------------------------------- 1. code, weights, versions
try:
    log("1/5 code and weights")
    sh(f"{sys.executable} -m pip install -q thop")
    code = {}
    for name, url, commit in (("yolov5-face", YOLO5FACE_REPO, YOLO5FACE_COMMIT),
                              ("Pytorch_Retinaface", RETINA_REPO, RETINA_COMMIT)):
        d = WORK / name
        if not (d / ".git").exists():
            sh(f"git clone -q {url} {d}")
        sh(f"git -C {d} checkout -q {commit}")
        code[name] = d
    wdir = WORK / "weights"
    w_yolo, w_retina = get_file(YOLO5FACE_WEIGHTS, wdir), get_file(RETINA_WEIGHTS, wdir)
    import cv2, numpy, torch  # noqa: E401
    env = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
           "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
           "opencv": cv2.__version__, "numpy": numpy.__version__,
           "ffmpeg": sh("ffmpeg -version").splitlines()[0][:60], "cpus": os.cpu_count(),
           "repo_commit": sh(f"git -C {REPO} rev-parse HEAD"), "yolov5_face_commit": YOLO5FACE_COMMIT,
           "pytorch_retinaface_commit": RETINA_COMMIT, "budget_h": args.budget_h}
    (OUT / "env.json").write_text(json.dumps(env, indent=1))
    log(f"   {env}")
    if args.single_gpu and args.only == "both":
        raise RuntimeError("with one GPU, train one detector per run (--only)")
    if not args.cpu and torch.cuda.device_count() < (1 if args.single_gpu else 2):
        raise RuntimeError("not enough GPUs for this run")
except Exception as e:  # noqa: BLE001
    fail("code and weights", e)

# ---------------------------------------------------------------- 2. WIDER FACE train
try:
    log("2/5 WIDER FACE train labels" + (" (images: the notebook 18a shards)" if args.shards else " and images"))
    if args.shards:
        recs = datasets.load_wider_annotations(args.labels)
    else:
        if args.wider_dir:
            base = Path(args.wider_dir)
        else:
            from huggingface_hub import hf_hub_download, list_repo_files
            from frcd.colab import WIDER_FILES
            base = WORK / "wider"
            if not (base / "WIDER_train" / "images").exists():
                files = list_repo_files(WIDER_FILES["repo_id"], repo_type="dataset")
                zname = [f for f in files if f.endswith("WIDER_train.zip")][0]
                z = hf_hub_download(WIDER_FILES["repo_id"], zname, repo_type="dataset", local_dir=WORK / "hf")
                s_ = hf_hub_download(WIDER_FILES["repo_id"], WIDER_FILES["split_zip"], repo_type="dataset",
                                     local_dir=WORK / "hf")
                sh(f"unzip -q -o {z} -d {base} && unzip -q -o {s_} -d {base}")
                shutil.rmtree(WORK / "hf", ignore_errors=True)
        recs = datasets.load_wider_annotations(base / "wider_face_split" / "wider_face_train_bbx_gt.txt")
    if not args.small and len(recs) != N_TRAIN_IMAGES:
        raise RuntimeError(f"{len(recs)} train images, expected {N_TRAIN_IMAGES}")
    log(f"   {len(recs)} images, {sum(len(r['boxes']) for r in recs)} boxes")
except Exception as e:  # noqa: BLE001
    fail("WIDER FACE train", e)

# ---------------------------------------------------------------- 3. E2 training images
try:
    log("3/5 rebuilding the E2 training images (P1 form, PNG)")
    D = WORK / "data"
    free = shutil.disk_usage(WORK).free / 1e9
    log(f"   free disk: {free:.0f} GB")
    if (D / "done.json").exists():   # same session, second run: reuse
        log("   already built in this session: reused " + (D / "done.json").read_text())
    else:
        e2train.prepare_dirs(D)
        a = e2data.assignment(recs)
        by_id = {r["image_id"]: r for r in recs}
        t = time.time()
        rows = []
        if args.shards:   # the stored notebook 18a images (exactly the committed training data)
            S = Path(args.shards)
            shards = [S / e2data.shard_name(k) for k in range(e2data.n_shards(len(a)))]
            for k, sp in enumerate(shards):
                ids = a.iloc[k * e2data.SHARD_SIZE:(k + 1) * e2data.SHARD_SIZE].image_id.tolist()
                if not e2data.shard_ok(sp, ids):
                    raise RuntimeError(f"{sp.name} missing or incomplete (run notebook 18a)")
            jobs = [(str(sp), {i: by_id[i] for i in e2data.read_rows(sp).image_id}, str(D)) for sp in shards]
            with Pool(os.cpu_count()) as pool:
                for k, part in enumerate(pool.imap(e2train.build_shard, jobs)):
                    rows += part
                    if (k + 1) % 5 == 0:
                        log(f"   {k + 1}/{len(jobs)} shards ({time.time() - t:.0f} s)")
            got = {r["image_id"]: r["cond"] for r in rows}
            if got != dict(zip(a.image_id, a.cond)):
                raise RuntimeError("shard contents differ from the E2 assignment")
        else:
            jobs = [(r.image_id, r.file, r.cond, str(base / "WIDER_train" / "images"), by_id[r.image_id], str(D))
                    for r in a.itertuples()]
            with Pool(os.cpu_count()) as pool:
                for k, row in enumerate(pool.imap(e2train.build_one, jobs, chunksize=8)):
                    rows.append(row)
                    if (k + 1) % 2000 == 0:
                        log(f"   {k + 1}/{len(jobs)} images ({time.time() - t:.0f} s)")
        m = e2train.finish(rows, D)
        m.to_csv(OUT / "e2_train_manifest.csv", index=False)
        used = int((m.n_faces > 0).sum())
        log(f"   done in {time.time() - t:.0f} s: {used} images with faces used ({len(m) - used} without), "
            f"{int(m.n_faces.sum())} faces; conditions: {m.cond.value_counts().to_dict()}")
        log(f"   disk used by the images: {sum(p.stat().st_size for p in (D / 'yolo/images/train').glob('*.png')) / 1e9:.1f} GB")
        (D / "done.json").write_text(json.dumps({"images_used": used, "faces": int(m.n_faces.sum())}))
        del rows, jobs, by_id
except Exception as e:  # noqa: BLE001
    fail("building training images", e)

# ---------------------------------------------------------------- 4. training (both at once)
where = ", one GPU" if args.single_gpu else ": RetinaFace on GPU 0, YOLO5Face on GPU 1"
log(f"4/5 training ({args.only}{where}), {args.budget_h} h each "
    f"(+ speed checks). Progress is printed every 10 minutes.")
small = args.small
r_cmd = [sys.executable, "-u", str(REPO / "tools/kaggle/e2_retinaface.py"), "--code", str(code["Pytorch_Retinaface"]),
         "--label", str(D / "retina" / "label.txt"), "--weights", str(w_retina), "--out", str(OUT / "retinaface"),
         "--budget-h", str(args.budget_h), "--batch", "2" if small else "8", "--workers", str(args.workers)] + \
        (["--img", "320", "--max-epochs", "2", "--max-iters-per-epoch", "6", "--n-timed", "5"]
         if small else []) + \
        (["--cpu"] if args.cpu else [])
y_cmd = [sys.executable, "-u", str(REPO / "tools/kaggle/e2_yolo5face.py"), "--code", str(code["yolov5-face"]),
         "--data-dir", str(D / "yolo"), "--weights", str(w_yolo), "--out", str(OUT / "yolo5face"),
         "--budget-h", str(args.budget_h), "--device", "cpu" if args.cpu else "0", "--workers", str(args.workers),
         "--seed", str(args.yolo_seed)] + \
        (["--epochs", str(args.yolo_epochs)] if args.yolo_epochs else []) + \
        (["--img", "320", "--batch", "4", "--check-images", "20", "--max-epochs", "2"] if small else [])
procs = {}
for name, cmd, gpu in (("retinaface", r_cmd, "0"), ("yolo5face", y_cmd, "0" if args.single_gpu else "1")):
    if args.only not in ("both", name):
        continue
    (OUT / name).mkdir(parents=True, exist_ok=True)
    f = open(OUT / name / "stdout.log", "w")
    procs[name] = (subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
                                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1")), f)


def last_line(name):
    p = OUT / name / "stdout.log"
    lines = [ln for ln in p.read_text(errors="replace").replace("\r", "\n").splitlines() if ln.strip()] if p.exists() else []
    keep = [ln for ln in lines if f"[{name}]" in ln] or lines
    return keep[-1][:200] if keep else "(no output yet)"


last_print = 0.0
capped = []
while any(p.poll() is None for p, _ in procs.values()):
    time.sleep(15 if small else 60)
    if (time.time() - T0) / 3600 > args.session_cap_h:
        for name, (p, _) in procs.items():
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM); capped.append(name)   # the trainer and its children
                log(f"   session cap {args.session_cap_h} h: stopped {name}; its last saved epoch is kept")
    if time.time() - last_print > (30 if small else 600):
        last_print = time.time()
        log(f"   elapsed {(time.time() - T0) / 3600:.2f} h")
        for name in procs:
            pr = OUT / name / "progress.json"
            rt = OUT / name / "train" / "results.txt"          # YOLO5Face: one line per finished epoch
            if pr.exists():
                log(f"   {name}: {last_line(name)} | {pr.read_text().strip()}")
            elif rt.exists() and rt.read_text().strip():
                ep = rt.read_text().strip().splitlines()
                log(f"   {name}: epochs finished {len(ep)} (last: {' '.join(ep[-1].split()[:7])})")
            else:
                log(f"   {name}: {last_line(name)}")

# ---------------------------------------------------------------- 5. summary
log("5/5 summary")
ok = {}
for name, (p, f) in procs.items():
    p.wait(); f.close()
    s = OUT / name / "summary.json"
    ok[name] = p.returncode == 0 and s.exists()
    if name in capped:
        last = {"retinaface": OUT / name / "retinaface_e2_last.pth",
                "yolo5face": OUT / name / "train" / "weights" / "last.pt"}[name]
        info = {"stopped_by_session_cap": True, "weights": str(last.relative_to(OUT / name)) if last.exists() else None,
                "sha256": hashlib.sha256(last.read_bytes()).hexdigest() if last.exists() else None}
        pr = OUT / name / "progress.json"
        info["progress"] = json.loads(pr.read_text()) if pr.exists() else None
        s.write_text(json.dumps(info, indent=1)); ok[name] = last.exists()
    if not ok[name]:
        log(f"   {name}: FAILED (exit {p.returncode}); last lines:\n" +
            "\n".join((OUT / name / "stdout.log").read_text(errors="replace").replace("\r", "\n").splitlines()[-25:]))
    else:
        log(f"   {name}: {json.loads(s.read_text())}")
for extra in (OUT / "yolo5face" / "train" / "weights" / "best.pt", OUT / "yolo5face" / "start_from_released.pt"):
    if extra.exists():
        extra.unlink()   # not needed afterwards (we take the last checkpoint); saves space
files = sorted(str(p.relative_to(OUT)) + f"  ({p.stat().st_size / 1e6:.0f} MB)" for p in OUT.rglob("*")
               if p.is_file() and p.suffix in (".pt", ".pth", ".json"))
status = "E2 TRAINING FINISHED" if all(ok.values()) else f"E2 TRAINING INCOMPLETE: {ok}"
STATUS.write_text(status + "\n")
print("=" * 70)
print(status, f"| total {(time.time() - T0) / 3600:.2f} h")
print("Files to download from the Output tab (folder e2_out):")
print("\n".join("  " + x for x in files))
print("=" * 70, flush=True)
