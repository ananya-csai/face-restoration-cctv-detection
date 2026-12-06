"""Generate the Colab notebooks in notebooks/ (run: python tools/build_notebooks.py)."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n")}


BOOT = code(r'''
# Setup: mount Drive, get the latest code. Run this first in every session.
import base64, os, subprocess, sys
from google.colab import drive
drive.mount('/content/drive')

REPO = 'ananya-csai/face-restoration-cctv-detection'
REPO_DIR = '/content/face-restoration-cctv-detection'
git = ['git']
try:  # token only needed if the repo is ever made private again
    from google.colab import userdata
    tok = userdata.get('GITHUB_TOKEN')
    auth = base64.b64encode(f"x-access-token:{tok}".encode()).decode()
    git += ['-c', f'http.extraheader=AUTHORIZATION: basic {auth}']
except Exception:
    pass
if os.path.isdir(REPO_DIR):
    r = subprocess.run(git + ['-C', REPO_DIR, 'pull', '--ff-only'], capture_output=True, text=True)
else:
    r = subprocess.run(git + ['clone', f'https://github.com/{REPO}.git', REPO_DIR], capture_output=True, text=True)
print('code updated' if r.returncode == 0 else 'GIT FAILED:\n' + r.stderr)
os.chdir(REPO_DIR)
sys.path.insert(0, f'{REPO_DIR}/src')
print(subprocess.run(['git', 'log', '-1', '--format=%h %s'], capture_output=True, text=True).stdout)
''')

INSTALL = code(r'''
# Packages (about 2 minutes the first time in a session).
# If Colab asks you to restart the session, do it and run the notebook again from the top.
!pip install -q -r requirements-core.txt
!pip uninstall -q -y onnxruntime && pip install -q onnxruntime-gpu
!pip install -q -e . --no-deps
''')

NB = {}

# --------------------------------------------------------------------------- 00
NB["00_colab_setup.ipynb"] = [
    md("""
# 00 — Colab setup check

Runtime → Change runtime type → **T4 GPU**, then Runtime → **Run all**.
Accept the Google Drive popup. The last cell must print `ALL CHECKS PASSED`.
"""),
    BOOT, INSTALL,
    code(r'''
import torch, cv2, numpy as np, onnxruntime as ort, shutil
from frcd import colab
dirs = colab.drive_dirs()
print('Drive folders:', {k: str(v) for k, v in dirs.items()})
print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')
print('onnxruntime providers:', ort.get_available_providers())
print('ffmpeg:', shutil.which('ffmpeg'))
'''),
    code(r'''
# Unit tests for evaluation, degradation and logging code
!python -m pytest -q tests
'''),
    code(r'''
ok = torch.cuda.is_available() and shutil.which('ffmpeg') is not None
print('ALL CHECKS PASSED' if ok else 'SOMETHING IS MISSING - send Claude the output above')
'''),
]

# --------------------------------------------------------------------------- 01
NB["01_download_data.ipynb"] = [
    md("""
# 01 — Download datasets and model weights to Google Drive

Run once. Everything goes to `MyDrive/cvbl_face_restoration/`. Re-running skips
files that are already there. Total about 3–4 GB; takes 10–30 minutes.

| Item | Source | Licence |
| --- | --- | --- |
| WIDER FACE val + annotations | Hugging Face mirror `CUHK-CSE/wider_face` | CC BY-NC-ND 4.0 |
| DARK FACE train/val | Google Drive link on the official page | research use, cite |
| ChokePoint (ground truth + 2 sequences) | Zenodo record 815657 | non-commercial research |
| SCRFD-10GF (`det_10g.onnx`) | insightface buffalo_l release | non-commercial research |
| RetinaFace-R50 | facexlib release | via facexlib |
"""),
    BOOT, INSTALL,
    code(r'''
from frcd import colab
dirs = colab.drive_dirs()
colab.download_wider()
colab.download_buffalo_l()
'''),
    code(r'''
colab.download_darkface()
'''),
    code(r'''
# ChokePoint: ground truth + sequences P1E_S1 and P2E_S1 (~1 GB). Needed in Week 2.
DOWNLOAD_CHOKEPOINT = True
if DOWNLOAD_CHOKEPOINT:
    try:
        colab.download_chokepoint()
    except Exception as e:  # not needed until Week 2, so do not stop the notebook
        print('ChokePoint download failed - send this to Claude:', repr(e))
'''),
    code(r'''
# RetinaFace weights (downloaded by facexlib into Drive/weights/facexlib)
from frcd import detectors
det = detectors.RetinaFaceR50(weights_dir=dirs['weights'] / 'facexlib')
print(det.weights)
'''),
    md("## Verify"),
    code(r'''
from frcd import datasets
W = colab.wider_local()
recs = datasets.load_wider_annotations(W['gt_txt'])
n_faces = sum(len(r['boxes']) for r in recs)
print(f"WIDER val: {len(recs)} images, {n_faces} faces with non-zero size (expected 3,226 images)")
missing = [r['file'] for r in recs[:200] if not (W['images'] / r['file']).exists()]
print('missing image files in first 200:', len(missing))

D = colab.darkface_local()
print('DARK FACE:', D)
'''),
]

# --------------------------------------------------------------------------- 02
NB["02_clean_baseline.ipynb"] = [
    md("""
# 02 — Clean-image baseline (sanity check)

Runs RetinaFace-R50 and SCRFD-10GF on the **clean** 800-image WIDER subset.
This checks the detectors and the evaluation code before any degradation or
restoration is added. Resumable: if Colab disconnects, run all again.

Outputs (Drive `outputs/`): `manifests/wider_subset_v1.csv`,
`baseline_clean/*.jsonl`, `baseline_clean/baseline_clean_results.csv`.
"""),
    BOOT, INSTALL,
    code(r'''
import json, cv2, numpy as np, pandas as pd, torch
from tqdm.auto import tqdm
from frcd import colab, datasets, detectors, evaluate, runlog

dirs = colab.drive_dirs()
W = colab.wider_local()
recs = datasets.load_wider_annotations(W['gt_txt'])
GT = {r['image_id']: r for r in recs}

man = dirs['outputs'] / 'manifests' / 'wider_subset_v1.csv'
if man.exists():
    sub = pd.read_csv(man)
    print('loaded existing subset manifest')
else:
    sub = datasets.select_wider_subset(recs, n_total=800, n_val=200, max_faces=60, seed=2026)
    man.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(man, index=False)
    print('created subset manifest')
print(sub.groupby(['split', 'bin']).size().unstack())
print('faces in subset:', int(sub.n_faces.sum()))
'''),
    code(r'''
OUT = dirs['outputs'] / 'baseline_clean'
OUT.mkdir(parents=True, exist_ok=True)
DETECTORS = ['retinaface_r50', 'scrfd_10g']

for name in DETECTORS:
    det = detectors.build_detector(name, dirs['weights'], use_gpu=torch.cuda.is_available())
    meta = {'detector': name, 'weights': det.weights, 'env': runlog.environment(),
            'providers': getattr(det, 'providers', None), 'score_thr': 0.02,
            'max_side': detectors.MAX_SIDE}
    (OUT / f'{name}_meta.json').write_text(json.dumps(meta, indent=2))
    print(name, meta['providers'] or meta['env'].get('gpu'))
    log = OUT / f'{name}.jsonl'
    done = runlog.done_ids(log)
    todo = sub[~sub.image_id.isin(done)]
    for row in tqdm(list(todo.itertuples()), desc=name):
        img = cv2.imread(str(W['images'] / row.file), cv2.IMREAD_COLOR)
        dets, kps, ms = detectors.timed_detect(det, img, 0.02)
        runlog.append(log, {'image_id': row.image_id, 'dets': dets, 'kps': kps, 'ms': ms})
    del det
    torch.cuda.empty_cache()
'''),
    code(r'''
rows = []
for name in DETECTORS:
    log = OUT / f'{name}.jsonl'
    D = runlog.dets_by_id(log)
    ms = np.median([r['ms'] for r in runlog.read(log)])
    for split in ['val', 'test']:
        g = [GT[i] for i in sub[sub.split == split].image_id]
        r50 = evaluate.evaluate(D, g, iou_thr=0.5)
        r75 = evaluate.evaluate(D, g, iou_thr=0.75, bins=None)
        row = {'detector': name, 'split': split, 'images': len(g),
               'AP50': r50['all']['ap'], 'AP75': r75['all']['ap']}
        for b in evaluate.SIZE_BINS:
            row[f'AP50 {b}px'] = r50[b]['ap']
            row[f'faces {b}px'] = r50[b]['n_pos']
        row['median ms/img'] = ms
        rows.append(row)
res = pd.DataFrame(rows)
res.to_csv(OUT / 'baseline_clean_results.csv', index=False)
res.round(3)
'''),
    code(r'''
# Sanity check (plausibility, not a target): clean AP50 on all valid faces should be
# roughly in the high 0.8s or above for both detectors. Below 0.75 means a bug to fix
# before any restoration experiment.
for _, r in res[res.split == 'val'].iterrows():
    flag = 'OK' if r.AP50 >= 0.75 else 'TOO LOW - stop and send Claude this table'
    print(f"{r.detector:16s} val AP50 = {r.AP50:.3f}  -> {flag}")
'''),
    code(r'''
# Visual check: green = ground truth, red = detections with score >= 0.5
import matplotlib.pyplot as plt
D = runlog.dets_by_id(OUT / 'retinaface_r50.jsonl')
ids = sub[sub.split == 'val'].groupby('bin').head(1).image_id.tolist()
fig, axes = plt.subplots(1, len(ids), figsize=(5 * len(ids), 5))
for ax, i in zip(axes, ids):
    img = cv2.imread(str(W['images'] / GT[i]['file']))
    for b in GT[i]['boxes'].astype(int):
        cv2.rectangle(img, tuple(b[:2]), tuple(b[2:]), (0, 255, 0), 2)
    for d in D[i][D[i][:, 4] >= 0.5].astype(int):
        cv2.rectangle(img, tuple(d[:2]), tuple(d[2:4]), (0, 0, 255), 1)
    ax.imshow(img[..., ::-1]); ax.set_title(i); ax.axis('off')
plt.tight_layout(); plt.savefig(OUT / 'baseline_examples.png', dpi=80); plt.show()
'''),
]

# --------------------------------------------------------------------------- 03
NB["03_degradation_preview.ipynb"] = [
    md("""
# 03 — Look at the CCTV-style degradations

Shows the 14 conditions on 4 subset images (one per face-size bin). Look at the
grid and tell Claude if anything looks unrealistic (too dark, too blurred,
compression too blocky, etc.). Ranges are frozen only after this check.
"""),
    BOOT, INSTALL,
    code(r'''
import json, cv2, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from frcd import colab, datasets, degrade

dirs = colab.drive_dirs()
W = colab.wider_local()
sub = pd.read_csv(dirs['outputs'] / 'manifests' / 'wider_subset_v1.csv')
picks = sub[sub.split == 'val'].groupby('bin').head(1)
OUT = dirs['outputs'] / 'previews'
OUT.mkdir(parents=True, exist_ok=True)
print(degrade.RANGES)
'''),
    code(r'''
for row in picks.itertuples():
    img = cv2.imread(str(W['images'] / row.file))
    h, w = img.shape[:2]
    tiles, params = [], []
    for cond in degrade.CONDITIONS:
        lr, p = degrade.degrade(img, cond, row.image_id)
        params.append(p)
        up = cv2.resize(lr, (w, h), interpolation=cv2.INTER_NEAREST)  # nearest: shows real pixels
        cv2.putText(up, cond, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        tiles.append(cv2.resize(up, (w // 2, h // 2)))
    grid = np.vstack([np.hstack(tiles[:7]), np.hstack(tiles[7:])])
    cv2.imwrite(str(OUT / f'{row.image_id}_conditions.jpg'), grid)
    with open(OUT / f'{row.image_id}_params.json', 'w') as f:
        json.dump(params, f, indent=1)
    plt.figure(figsize=(28, 8)); plt.imshow(grid[..., ::-1]); plt.axis('off')
    plt.title(f'{row.image_id}  (median face height {row.median_h:.0f}px)'); plt.show()
print('saved to', OUT)
'''),
]


def main():
    out = ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    for name, cells in NB.items():
        nb = {"cells": cells,
              "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                           "kernelspec": {"name": "python3", "display_name": "Python 3"},
                           "language_info": {"name": "python"}},
              "nbformat": 4, "nbformat_minor": 5}
        (out / name).write_text(json.dumps(nb, indent=1))
        print("wrote", name)


if __name__ == "__main__":
    main()
