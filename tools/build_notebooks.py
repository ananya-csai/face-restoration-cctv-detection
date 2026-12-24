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
drive.mount('/content/drive', force_remount=True)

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
if 'CUDAExecutionProvider' not in ort.get_available_providers():
    print('WARNING: onnxruntime has no CUDA provider, so SCRFD will run on the CPU (slow but correct).')
print('ALL CHECKS PASSED' if ok else 'SOMETHING IS MISSING - see the output above')
'''),
]

# --------------------------------------------------------------------------- 01
NB["01_download_data.ipynb"] = [
    md("""
# 01 — Download datasets and model weights to Google Drive

Run once. Everything goes to `MyDrive/cvbl_face_restoration/`. Re-running skips
files that are already there. Total about 3–4 GB; takes 10–30 minutes.

| Item | Source | Licence / terms (details in `docs/licences.md`) |
| --- | --- | --- |
| WIDER FACE val + annotations | Hugging Face mirror `CUHK-CSE/wider_face` | CC BY-NC-ND 4.0 |
| WIDER FACE Easy/Medium/Hard lists (`.mat`) | Pytorch_Retinaface repo, pinned commit | derived from WIDER FACE |
| DARK FACE train/val | Google Drive link on the official page | no licence stated; cite, do not redistribute |
| ChokePoint (ground truth + 2 sequences) | Zenodo record 815657 | CC BY-NC 4.0 |
| SCRFD-10GF (`det_10g.onnx`) | insightface buffalo_l release | non-commercial research only |
| RetinaFace-R50 | facexlib release (from Pytorch_Retinaface) | MIT |

Nothing downloaded here is ever committed to GitHub.
"""),
    BOOT, INSTALL,
    code(r'''
from frcd import colab
dirs = colab.drive_dirs()
colab.download_wider()
colab.download_buffalo_l()
# Easy/Medium/Hard ground-truth lists for the official-protocol check (SHA-256 verified)
from frcd import wider_official
print(wider_official.download_gt(dirs['datasets'] / 'wider_face' / 'eval_gt'))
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
        print('ChokePoint download failed:', repr(e))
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

gt_official = wider_official.load_gt(dirs['datasets'] / 'wider_face' / 'eval_gt')
print('official lists:', len(gt_official), 'images (expected 3,226)')
print('image ids match:', {g['name'] for g in gt_official} == {r['image_id'] for r in recs})

import zipfile
z = dirs['datasets'] / 'dark_face' / 'DarkFace_Train.zip'
if z.exists() and zipfile.is_zipfile(z):
    D = colab.darkface_local()
    print('DARK FACE:', D)
else:
    print('DARK FACE zip missing - see the message from the download cell')
'''),
]

# --------------------------------------------------------------------------- 02
NB["02_clean_baseline.ipynb"] = [
    md("""
# 02 — Clean-image baseline and detector check

1. Runs RetinaFace-R50 and SCRFD-10GF on **all 3,226 clean WIDER FACE val images**
   (resumable; about 15–30 min on a T4).
2. Scores them with the **official WIDER FACE protocol** (Easy / Medium / Hard)
   and compares RetinaFace with its published numbers. This is the check that
   the detector wrapper is correct. **This is the gate.**
3. Scores the 200-image **validation** part of our subset with **our** protocol
   (faces in the official Hard list, size bins; DECISIONS v0.3). These numbers are *not* comparable with
   published WIDER numbers (see `docs/evaluation_protocol.md`). The 600 test
   images are not scored here.

No restoration is used. Outputs (Drive `outputs/`): `manifests/wider_subset_v2.csv`,
`wider_val_full/*.jsonl`, `baseline_clean/official_check.csv`,
`baseline_clean/baseline_clean_val.csv`.
"""),
    BOOT, INSTALL,
    code(r'''
import json, cv2, numpy as np, pandas as pd, torch
from tqdm.auto import tqdm
from frcd import colab, datasets, detectors, evaluate, runlog, wider_official

dirs = colab.drive_dirs()
W = colab.wider_local()
recs = datasets.load_wider_annotations(W['gt_txt'])
# DECISIONS v0.3 rule 1: faces outside the official Hard list (almost all < 10 px) are ignored
gt_off = wider_official.load_gt(wider_official.download_gt(dirs['datasets'] / 'wider_face' / 'eval_gt'))
info = datasets.apply_wider_keep(recs, gt_off, 'hard')
print(info)
assert info['kept_faces_matched'] >= 0.999 * info['kept_faces_in_list'], 'keep-list matching failed - see the output above'
GT = {r['image_id']: r for r in recs}

man = dirs['outputs'] / 'manifests' / 'wider_subset_v2.csv'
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
# Step 1: detect on every clean val image (resumable)
FULL = dirs['outputs'] / 'wider_val_full'
OUT = dirs['outputs'] / 'baseline_clean'
FULL.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
DETECTORS = ['retinaface_r50', 'scrfd_10g']

for name in DETECTORS:
    det = detectors.build_detector(name, dirs['weights'], use_gpu=torch.cuda.is_available())
    meta = {'detector': name, 'weights': det.weights, 'env': runlog.environment(),
            'providers': getattr(det, 'providers', None), 'score_thr': 0.02,
            'max_side': detectors.MAX_SIDE}
    (FULL / f'{name}_meta.json').write_text(json.dumps(meta, indent=2))
    print(name, meta['providers'] or meta['env'].get('gpu'))
    if meta['providers'] and 'CUDAExecutionProvider' not in meta['providers']:
        print('  WARNING: SCRFD is on the CPU. Correct but slow; timings are not GPU timings.')
    log = FULL / f'{name}.jsonl'
    done = runlog.done_ids(log)
    todo = [r for r in recs if r['image_id'] not in done]
    for r in tqdm(todo, desc=name):
        img = cv2.imread(str(W['images'] / r['file']), cv2.IMREAD_COLOR)
        dets, kps, ms = detectors.timed_detect(det, img, 0.02)
        runlog.append(log, {'image_id': r['image_id'], 'hw': img.shape[:2],
                            'dets': dets, 'kps': kps, 'ms': ms})
    del det
    torch.cuda.empty_cache()
'''),
    code(r'''
# Step 2 (THE GATE): official WIDER protocol vs published numbers
PUBLISHED_VGA_SCRFD = (95.40, 94.01, 82.80)  # SCRFD_10G_KPS, insightface README, VGA input: NOT our setting
rows = []
for name in DETECTORS:
    D = runlog.dets_by_id(FULL / f'{name}.jsonl')
    missing = [g['name'] for g in gt_off if g['name'] not in D]
    assert not missing, f'{len(missing)} images not detected yet - run step 1 again'
    preds = {k: wider_official.to_official_format(v) for k, v in D.items()}
    ap = wider_official.evaluate_official(preds, gt_off)
    ref = wider_official.PUBLISHED.get(name)
    for i, s in enumerate(wider_official.SETTINGS):
        rows.append({'detector': name, 'setting': s, 'AP (ours, %)': 100 * ap[s],
                     'published (%)': ref[i] if ref else PUBLISHED_VGA_SCRFD[i],
                     'published setting': 'original scale' if ref else 'VGA (640) - not comparable'})
chk = pd.DataFrame(rows)
chk['diff'] = chk['AP (ours, %)'] - chk['published (%)']
chk.to_csv(OUT / 'official_check.csv', index=False)
display(chk.round(2))
r = chk[chk.detector == 'retinaface_r50']
worst = r['diff'].abs().max()
if worst <= 0.5:
    print(f'RetinaFace reproduces the published numbers (max diff {worst:.2f} points): GATE PASSED')
elif worst <= 1.5:
    print(f'RetinaFace is close but not exact (max diff {worst:.2f}): check this table before going on')
else:
    print(f'RetinaFace is off by {worst:.2f} points: GATE FAILED - stop and check this table')
print('SCRFD is only a plausibility check (different input size from the published table).')
'''),
    code(r'''
# Step 3: our protocol on the 200 validation images of the subset (no pass/fail threshold)
val_ids = sub[sub.split == 'val'].image_id.tolist()
g = [GT[i] for i in val_ids]
rows = []
for name in DETECTORS:
    allD = runlog.dets_by_id(FULL / f'{name}.jsonl')
    D = {i: allD[i] for i in val_ids}
    ms = np.median([x['ms'] for x in runlog.read(FULL / f'{name}.jsonl')])
    r50 = evaluate.evaluate(D, g, iou_thr=0.5)
    r75 = evaluate.evaluate(D, g, iou_thr=0.75, bins=None)
    row = {'detector': name, 'split': 'val', 'images': len(g),
           'AP50': r50['all']['ap'], 'AP75': r75['all']['ap'], 'faces': r50['all']['n_pos']}
    for b in evaluate.SIZE_BINS:
        row[f'AP50 {b}px'] = r50[b]['ap']
        row[f'faces {b}px'] = r50[b]['n_pos']
    row['median ms/img (full val)'] = ms
    rows.append(row)
res = pd.DataFrame(rows)
res.to_csv(OUT / 'baseline_clean_val.csv', index=False)
res.round(3)
'''),
    code(r'''
# Visual check: green = ground truth, red = detections with score >= 0.5
import matplotlib.pyplot as plt
D = runlog.dets_by_id(FULL / 'retinaface_r50.jsonl')
ids = sub[sub.split == 'val'].groupby('bin').head(1).image_id.tolist()
fig, axes = plt.subplots(1, len(ids), figsize=(5 * len(ids), 5))
for ax, i in zip(axes, ids):
    img = cv2.imread(str(W['images'] / GT[i]['file']))
    for b in GT[i]['boxes'].astype(int):
        cv2.rectangle(img, tuple(b[:2]), tuple(b[2:]), (0, 255, 0), max(2, img.shape[1] // 300) + 2)
    t = max(2, img.shape[1] // 300)   # line width that stays visible after the figure is shrunk
    for d in D[i][D[i][:, 4] >= 0.5].astype(int):
        cv2.rectangle(img, tuple(d[:2]), tuple(d[2:4]), (0, 0, 255), t)
    ax.imshow(img[..., ::-1]); ax.set_title(i[:28], fontsize=8); ax.axis('off')
plt.tight_layout(); plt.savefig(OUT / 'baseline_examples.png', dpi=80); plt.show()
'''),
]

# --------------------------------------------------------------------------- 03
NB["03_degradation_preview.ipynb"] = [
    md("""
# 03 — Look at the CCTV-style degradations

Needs the subset manifest written by notebook 02 (run 02 first).

Shows the 14 conditions on 4 subset images (one per face-size bin). Look at the
grid and note anything that looks unrealistic (too dark, too blurred,
compression too blocky, etc.). Ranges are frozen only after this check.
"""),
    BOOT, INSTALL,
    code(r'''
import json, cv2, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from frcd import colab, datasets, degrade

dirs = colab.drive_dirs()
W = colab.wider_local()
man = dirs['outputs'] / 'manifests' / 'wider_subset_v2.csv'
assert man.exists(), 'Run notebook 02 first: it creates the subset manifest this notebook uses.'
sub = pd.read_csv(man)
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

# --------------------------------------------------------------------------- 04
NB["04_restoration_check.ipynb"] = [
    md("""
# 04 — Restoration models: load, look, time

Checks the restoration arms before any experiment. **No results for the paper
come from this notebook**; it uses 4 validation images only.

1. Downloads the official weights (Real-ESRGAN x2/x4, GFPGAN v1.4, CodeFormer,
   Zero-DCE) to Drive `weights/restoration/` and checks their SHA-256.
2. On one degraded image per face-size bin (condition `s4_blur`): shows
   P0 (low-res), P1 (bicubic), P2 (Real-ESRGAN), P3-G (GFPGAN), P3-C (CodeFormer, w=0.5)
   zoomed on one face.
3. Zero-DCE on the `s4_lowlight` version.
4. Times every step on the T4 (median of 4 images, after a warm-up).

Outputs: Drive `outputs/restoration_check/`.
"""),
    BOOT, INSTALL,
    code(r'''
import time, cv2, numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from frcd import colab, datasets, degrade, detectors, restore

dirs = colab.drive_dirs()
W = colab.wider_local()
recs = {r['image_id']: r for r in datasets.load_wider_annotations(W['gt_txt'])}
sub = pd.read_csv(dirs['outputs'] / 'manifests' / 'wider_subset_v2.csv')
picks = sub[sub.split == 'val'].groupby('bin').head(1)
OUT = dirs['outputs'] / 'restoration_check'
OUT.mkdir(parents=True, exist_ok=True)
for name in restore.WEIGHTS:
    print(name, restore.get_weights(name, dirs['weights']).stat().st_size // 2**20, 'MB, checksum OK')
'''),
    code(r'''
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', dev, torch.cuda.get_device_name(0) if dev == 'cuda' else '')
det = detectors.build_detector('retinaface_r50', dirs['weights'], use_gpu=(dev == 'cuda'))
esr = restore.RealESRGAN(4, dirs['weights'], device=dev)
gfp = restore.FaceRestorer('gfpgan', dirs['weights'], device=dev)
cdf = restore.FaceRestorer('codeformer', dirs['weights'], device=dev)
dce = restore.ZeroDCE(dirs['weights'], device=dev)

def tick():
    if dev == 'cuda':
        torch.cuda.synchronize()
    return time.perf_counter()

S = 4
rows, panels = [], []
for i, row in enumerate(picks.itertuples()):
    img = cv2.imread(str(W['images'] / row.file))
    lr, _ = degrade.degrade(img, f's{S}_blur', row.image_id)
    t0 = tick(); p1 = cv2.resize(lr, (lr.shape[1] * S, lr.shape[0] * S), interpolation=cv2.INTER_CUBIC)
    t1 = tick(); p2 = esr(lr)
    t2 = tick(); d, k = det.detect(p1, 0.05)
    t3 = tick(); p3g = restore.restore_candidates(p1, k, gfp)
    t4 = tick(); p3c = restore.restore_candidates(p1, k, cdf, w=0.5)
    t5 = tick()
    ll, _ = degrade.degrade(img, f's{S}_lowlight', row.image_id)
    t6 = tick(); en = dce(ll)
    t7 = tick()
    rows.append({'image_id': row.image_id, 'candidates': len(d), 'bicubic_ms': 1e3 * (t1 - t0),
                 'realesrgan_x4_ms': 1e3 * (t2 - t1), 'detect_p1_ms': 1e3 * (t3 - t2),
                 'gfpgan_all_cands_ms': 1e3 * (t4 - t3), 'codeformer_all_cands_ms': 1e3 * (t5 - t4),
                 'zerodce_ms': 1e3 * (t7 - t6)})
    # zoom on the largest scored face
    g = recs[row.image_id]
    b = g['boxes'][~g['ignore']]
    x1, y1, x2, y2 = b[np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))].astype(int)
    m = max(x2 - x1, y2 - y1)
    ys, xs = slice(max(y1 - m, 0), y2 + m), slice(max(x1 - m, 0), x2 + m)
    lr_up = cv2.resize(lr, (p1.shape[1], p1.shape[0]), interpolation=cv2.INTER_NEAREST)
    tiles = [im[ys, xs] for im in (img, lr_up, p1, p2, p3g, p3c)]
    tiles = [cv2.resize(t, (256, 256)) for t in tiles]
    panels.append(np.hstack(tiles))
    if i == 0:
        cv2.imwrite(str(OUT / 'lowlight_zerodce.jpg'), np.hstack([ll, en]))
grid = np.vstack(panels)
cv2.imwrite(str(OUT / 'restoration_grid_s4_blur.jpg'), grid)
plt.figure(figsize=(18, 3 * len(panels))); plt.imshow(grid[..., ::-1]); plt.axis('off')
plt.title('clean | P0 low-res (nearest) | P1 bicubic | P2 Real-ESRGAN | P3 GFPGAN | P3 CodeFormer w=0.5'); plt.show()
ll_img = cv2.imread(str(OUT / 'lowlight_zerodce.jpg'))
plt.figure(figsize=(12, 4)); plt.imshow(ll_img[..., ::-1]); plt.axis('off'); plt.title('s4_lowlight | Zero-DCE'); plt.show()
'''),
    code(r'''
# Timing on this GPU (first image includes warm-up, so look at the median)
t = pd.DataFrame(rows)
t.to_csv(OUT / 'timing_s4_blur.csv', index=False)
display(t.round(1))
print('median ms:'); print(t.drop(columns=['image_id']).median().round(1))
if dev == 'cuda':
    print('peak GPU memory (GB):', round(torch.cuda.max_memory_allocated() / 2**30, 2))
'''),
]

# --------------------------------------------------------------------------- 05
NB["05_chokepoint_inspect.ipynb"] = [
    md("""
# 05 — Look inside ChokePoint (CPU is enough)

Run 2: the sequence archive contains one archive per camera (C1, C2, C3);
this version unpacks those too, prints an annotated frame from the XML, and
draws the eye positions. Check every printed output and the picture.
"""),
    BOOT, INSTALL,
    code(r'''
import tarfile, re, cv2, numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from frcd import colab

dirs = colab.drive_dirs()
CP = dirs['datasets'] / 'chokepoint'
LOCAL = Path('/content/data/chokepoint'); LOCAL.mkdir(parents=True, exist_ok=True)

def untar(path, dest):
    marker = dest / f'.extracted_{path.name}'
    if not marker.exists():
        with tarfile.open(path) as t:
            t.extractall(dest, filter='data')
        marker.touch()

untar(CP / 'groundtruth.tar.xz', LOCAL)
untar(CP / 'P1E_S1.tar.xz', LOCAL)
for inner in sorted(LOCAL.glob('P1E_S1_C*.tar.xz')):   # one archive per camera
    untar(inner, LOCAL)
imgs = sorted(p for p in LOCAL.rglob('*.jpg'))
print(len(imgs), 'jpg frames; examples:', [str(p.relative_to(LOCAL)) for p in imgs[:3]])
folders = sorted({str(p.parent.relative_to(LOCAL)) for p in imgs})
print('frame folders:', folders)
print('one frame size (h, w):', cv2.imread(str(imgs[0])).shape[:2] if imgs else None)
'''),
    code(r'''
# Find annotated frames in the XML (frames that are not empty "<frame .../>")
for cam in ['C1', 'C2', 'C3']:
    txt = (LOCAL / 'groundtruth' / f'P1E_S1_{cam}.xml').read_text()
    full = re.findall(r'<frame number="(\d+)">(.*?)</frame>', txt, re.S)
    n_people = [len(re.findall(r'<person', body)) for _, body in full]
    print(f'P1E_S1_{cam}: {txt.count("<frame ")} frames listed, {len(full)} with annotations, '
          f'people per annotated frame: {sorted(set(n_people))}')
txt = (LOCAL / 'groundtruth' / 'P1E_S1_C1.xml').read_text()
i = txt.find('<person')
print('----- first annotated frame (raw XML):')
print(txt[max(0, txt.rfind('<frame', 0, i)): i + 600])
'''),
    code(r'''
# Draw eye positions on 4 annotated frames of camera C1 (attribute order does not matter)
def eyes_in(body):
    out = []
    for tag in re.findall(r'<(?:leftEye|rightEye)[^>]*>', body):
        x = re.search(r'x="([\d.]+)"', tag); y = re.search(r'y="([\d.]+)"', tag)
        if x and y:
            out.append((float(x.group(1)), float(y.group(1))))
    return out

full = re.findall(r'<frame number="(\d+)">(.*?)</frame>', txt, re.S)
by_name = {p.stem: p for p in imgs if 'C1' in str(p.parent)}
picks = full[:: max(len(full) // 4, 1)][:4]
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
for ax, (num, body) in zip(axes, picks):
    p = by_name.get(num)
    if p is None:
        ax.set_title(f'frame {num}: image not found'); continue
    im = cv2.imread(str(p))
    for x, y in eyes_in(body):
        cv2.circle(im, (int(x), int(y)), 4, (0, 255, 0), -1)
    ax.imshow(im[..., ::-1]); ax.set_title(f'C1 frame {num}'); ax.axis('off')
plt.show()
'''),
]

# --------------------------------------------------------------------------- 06
NB["06_chokepoint_annotation_package.ipynb"] = [
    md("""
# 06 — ChokePoint: draft face boxes for hand correction

Makes the package you correct in makesense.ai. GPU is faster, CPU works (~20–30 min).

| Split | Sequence / camera | Frames with a person | Empty frames |
| --- | --- | --- | --- |
| val | P1E_S2 / C2 (indoor) | ~100 | ~20 |
| test | P1E_S1 / C1 (indoor) | ~200 | ~50 |
| test | P2E_S1 / C3 (outdoor) | ~200 | ~50 |

Frames are spread along each person's walk (far → near), about 10 per walk.

Draft boxes:
- **from the ChokePoint eye positions** with one fixed rule (box size and position in
  units of the eye distance). The rule is measured from RetinaFace and SCRFD boxes on
  clean *validation* frames and printed below;
- **extra suggestions**: RetinaFace detections (score ≥ 0.5) away from the annotated
  person — ChokePoint labels only one person per frame.

Output on Drive `outputs/chokepoint_annot/`: `package_v1.zip` (images + YOLO labels +
`labels.txt`), `manifest_v1.csv`, `box_rule_v1.json`, `draft_examples.jpg`.
"""),
    BOOT, INSTALL,
    code(r'''
import json, shutil, tarfile, zipfile, cv2, numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from pathlib import Path
from frcd import colab, chokepoint as cp, detectors, boxes as B

dirs = colab.drive_dirs()
colab.download_chokepoint(want=['readme', 'groundtruth', 'p1e_s1', 'p2e_s1', 'p1e_s2'])
CP = dirs['datasets'] / 'chokepoint'
LOCAL = Path('/content/data/chokepoint'); LOCAL.mkdir(parents=True, exist_ok=True)

def untar(path, dest):
    marker = dest / f'.extracted_{path.name}'
    if not marker.exists():
        with tarfile.open(path) as t:
            t.extractall(dest, filter='data')
        marker.touch()

SEQS = [('P1E_S2', 'C2', 'val', 100, 20), ('P1E_S1', 'C1', 'test', 200, 50), ('P2E_S1', 'C3', 'test', 200, 50)]
untar(CP / 'groundtruth.tar.xz', LOCAL)
for seq, cam, *_ in SEQS:
    untar(CP / f'{seq}.tar.xz', LOCAL)
    inner = sorted(LOCAL.glob(f'{seq}_{cam}*.tar.xz'))
    print(seq, cam, 'camera archives:', [p.name for p in inner])
    for p in inner:
        untar(p, LOCAL)
GT_XML = {(seq, cam): sorted((LOCAL / 'groundtruth').glob(f'{seq}_{cam}*.xml')) for seq, cam, *_ in SEQS}
FRAME_DIRS = {(seq, cam): sorted(d for d in LOCAL.glob(f'{seq}_{cam}*') if d.is_dir()) for seq, cam, *_ in SEQS}
print('xml:', {k: [p.name for p in v] for k, v in GT_XML.items()})
print('frame folders:', {k: [d.name for d in v] for k, v in FRAME_DIRS.items()})
'''),
    code(r'''
# Pair each XML file with its frame folder (same name without extension)
units = []   # (seq, cam, split, xml, frame_dir)
for seq, cam, split, n_ann, n_empty in SEQS:
    for x in GT_XML[(seq, cam)]:
        d = LOCAL / x.stem
        assert d.is_dir(), f'no frame folder for {x.name}'
        units.append((seq, cam, split, x, d))
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', dev)
ret = detectors.build_detector('retinaface_r50', dirs['weights'], use_gpu=(dev == 'cuda'))
scr = detectors.build_detector('scrfd_10g', dirs['weights'], use_gpu=(dev == 'cuda'))

def match_eyes(dets, kps, le, re_):
    """Detection whose two eye landmarks are within 0.3 eye-distances of the annotated eyes."""
    d = np.linalg.norm(np.subtract(le, re_))
    best, best_err = None, 0.3 * d
    for i in range(len(dets)):
        if dets[i, 4] < 0.5:
            continue
        e1, e2 = kps[i, 0], kps[i, 1]
        err = min(max(np.linalg.norm(e1 - le), np.linalg.norm(e2 - re_)),
                  max(np.linalg.norm(e1 - re_), np.linalg.norm(e2 - le)))
        if err < best_err:
            best, best_err = i, err
    return best

# Step 1: measure the box rule on VALIDATION frames only
rules = {}
val_units = [u for u in units if u[2] == 'val']
for name, det in [('retinaface_r50', ret), ('scrfd_10g', scr)]:
    pairs, bxs = [], []
    for seq, cam, split, x, d in val_units:
        gt = cp.parse_gt(x)
        for num, _, _ in cp.sample_frames(gt, per_pass=6):
            img = cv2.imread(str(d / f'{num}.jpg'))
            if img is None:
                continue
            dets, kps = det.detect(img, 0.5)
            p = gt[num][0]
            i = match_eyes(dets, kps, np.array(p['le']), np.array(p['re']))
            if i is not None:
                pairs.append((p['le'], p['re'])); bxs.append(dets[i, :4])
    rules[name] = cp.fit_rule(pairs, np.array(bxs))
RULE = {k: (rules['retinaface_r50'][k] + rules['scrfd_10g'][k]) / 2 for k in ('W', 'H', 'DX', 'DY')}
print(json.dumps(rules, indent=1)); print('rule used (mean of the two detectors):', RULE)
OUT = dirs['outputs'] / 'chokepoint_annot'; OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'box_rule_v1.json').write_text(json.dumps({'per_detector': rules, 'rule': RULE}, indent=1))
'''),
    code(r'''
# Step 2: pick frames, draft boxes, write the package
PKG = Path('/content/annot_pkg')
shutil.rmtree(PKG, ignore_errors=True)
(PKG / 'images').mkdir(parents=True); (PKG / 'labels').mkdir()
(PKG / 'labels.txt').write_text('\n'.join(cp.CLASSES) + '\n')
rows = []
for seq, cam, split, n_ann, n_empty in SEQS:
    us = [u for u in units if u[0] == seq and u[1] == cam]
    n_pass = sum(len(cp.passes(cp.parse_gt(u[3]))) for u in us)
    per_pass = max(2, round(n_ann / max(n_pass, 1)))
    for _, _, _, x, d in us:
        gt = cp.parse_gt(x)
        picks = [(f, pid, k, 'person') for f, pid, k in cp.sample_frames(gt, per_pass=per_pass)]
        picks += [(f, '', -1, 'empty') for f in cp.empty_frames(cp.all_frame_numbers(x), gt, n_empty // len(us))]
        for num, pid, k, kind in picks:
            src = d / f'{num}.jpg'
            img = cv2.imread(str(src))
            if img is None:
                continue
            h, w = img.shape[:2]
            gt_boxes = np.array([cp.eyes_to_box(p['le'], p['re'], RULE) for p in gt.get(num, [])]).reshape(-1, 4)
            dets, _ = ret.detect(img, 0.5)
            extra = dets[:, :4]
            if len(gt_boxes) and len(extra):
                extra = extra[B.iou_matrix(extra, gt_boxes).max(1) < 0.3]
            allb = np.vstack([gt_boxes, extra])
            name = f'{x.stem}_{num}'
            shutil.copy(src, PKG / 'images' / f'{name}.jpg')
            (PKG / 'labels' / f'{name}.txt').write_text(cp.to_yolo(allb, [0] * len(allb), w, h))
            rows.append({'image': f'{name}.jpg', 'seq': seq, 'camera': cam, 'unit': x.stem, 'frame': num,
                         'split': split, 'kind': kind, 'person': pid, 'pass': f'{x.stem}_p{k}' if k >= 0 else '',
                         'n_from_eyes': len(gt_boxes), 'n_suggested': len(extra)})
man = pd.DataFrame(rows)
man.to_csv(OUT / 'manifest_v1.csv', index=False); shutil.copy(OUT / 'manifest_v1.csv', PKG / 'manifest_v1.csv')
zpath = OUT / 'package_v1.zip'
with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_STORED) as z:
    for p in sorted(PKG.rglob('*')):
        if p.is_file():
            z.write(p, p.relative_to(PKG))
print(man.groupby(['split', 'seq', 'kind']).size())
print('suggested extra boxes:', int(man.n_suggested.sum()), '| zip:', zpath, zpath.stat().st_size // 2**20, 'MB')
'''),
    code(r'''
# Step 3: look at 8 drafts (green = from eyes, yellow = extra suggestion)
show = pd.concat([man[man.kind == 'person'].groupby('seq').head(2), man[man.n_suggested > 0].head(2)]).head(8)
tiles = []
for r in show.itertuples():
    img = cv2.imread(str(PKG / 'images' / r.image))
    b, _ = cp.from_yolo((PKG / 'labels' / (r.image[:-4] + '.txt')).read_text(), img.shape[1], img.shape[0])
    for j, bb in enumerate(b.astype(int)):
        cv2.rectangle(img, tuple(bb[:2]), tuple(bb[2:]), (0, 255, 0) if j < r.n_from_eyes else (0, 255, 255), 2)
    tiles.append(cv2.resize(img, (400, 300)))
while len(tiles) % 4:
    tiles.append(np.zeros_like(tiles[0]))
grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
cv2.imwrite(str(OUT / 'draft_examples.jpg'), grid)
plt.figure(figsize=(20, 5 * len(tiles) // 4)); plt.imshow(grid[..., ::-1]); plt.axis('off'); plt.show()
'''),
]

# --------------------------------------------------------------------------- 07
NB["07_chokepoint_review_pass1.ipynb"] = [
    md("""
# 07 — ChokePoint boxes, pass 1: quick OK / Fix review (CPU is enough)

For every frame, decide only: are the draft boxes **OK** as they are, or does the frame
**need a fix** (a box wrong, a face missing, a non-face boxed, a reflection that should be
`ignore`)? Fixing happens later in makesense.ai, only for frames marked Fix.

- Green box = drafted from ChokePoint's eye positions. Yellow box = extra suggestion.
- Frames marked in **red** were flagged by the code (suggestion, box at the image edge,
  small face, or an empty frame with a box) — look at those carefully.
- **Look over the whole frame for unboxed faces**, especially far down the corridor.
- Order: validation sequence first, then the two test sequences.
- Every click is saved to Drive (`outputs/chokepoint_annot/review_pass1.csv`), so you can
  stop and continue later: just run all cells again.

Rules: `docs/data/chokepoint_annotation_guide.md`. When everything is reviewed, run the
last cell to build the makesense.ai packages of frames to fix.
"""),
    BOOT, INSTALL,
    code(r'''
import io, zipfile, cv2, numpy as np, pandas as pd
from pathlib import Path
from frcd import colab, chokepoint as cp

dirs = colab.drive_dirs()
A = dirs['outputs'] / 'chokepoint_annot'
PKG = Path('/content/review_pkg')
if not (PKG / 'manifest_v1.csv').exists():
    with zipfile.ZipFile(A / 'package_v1.zip') as z:
        z.extractall(PKG)
man = pd.read_csv(PKG / 'manifest_v1.csv', dtype={'frame': str, 'person': str})
ROW = {r.image: r for r in man.itertuples()}
BOXES, FLAGS = {}, {}
for r in man.itertuples():
    b, _ = cp.from_yolo((PKG / 'labels' / (r.image[:-4] + '.txt')).read_text(), 800, 600)
    BOXES[r.image] = b
    FLAGS[r.image] = cp.review_flags(r, b)
ORDER = cp.review_order(man, FLAGS)
REVIEW = A / 'review_pass1.csv'
DEC = cp.load_review(REVIEW)
print(len(ORDER), 'frames |', sum(bool(v) for v in FLAGS.values()), 'flagged |', len(DEC), 'already reviewed')
'''),
    code(r'''
# The review screen: 6 frames per page. Click OK or Fix under each frame.
import ipywidgets as W
from IPython.display import display
try:
    from google.colab import output
    output.enable_custom_widget_manager()
except Exception:
    pass

PER_PAGE = 6
state = {'page': 0}

def render(name):
    img = cv2.imread(str(PKG / 'images' / name))
    n_eye = ROW[name].n_from_eyes
    for j, b in enumerate(BOXES[name].astype(int)):
        cv2.rectangle(img, tuple(b[:2]), tuple(b[2:]), (0, 255, 0) if j < n_eye else (0, 255, 255), 2)
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return buf.tobytes()

status = W.HTML()
grid_box = W.VBox()

def refresh_status():
    n_ok = sum(v == 'ok' for v in DEC.values()); n_fix = sum(v == 'fix' for v in DEC.values())
    last = (len(ORDER) - 1) // PER_PAGE
    status.value = (f"<b>Page {state['page'] + 1} / {last + 1}</b> &nbsp; reviewed {n_ok + n_fix} / {len(ORDER)} "
                    f"&nbsp; (OK {n_ok}, Fix {n_fix})")

def on_choice(name):
    def f(change):
        DEC[name] = {'OK': 'ok', 'Fix': 'fix'}.get(change['new'], '')
        cp.save_review(REVIEW, DEC)
        refresh_status()
    return f

def show_page():
    names = ORDER[state['page'] * PER_PAGE:(state['page'] + 1) * PER_PAGE]
    cells = []
    for n in names:
        flags = FLAGS[n]
        title = W.HTML(f"<b>{n}</b> ({ROW[n].kind})" + (f" <span style='color:red'>⚑ {', '.join(flags)}</span>" if flags else ''))
        pic = W.Image(value=render(n), format='jpg', width=560)
        cur = {'ok': 'OK', 'fix': 'Fix'}.get(DEC.get(n, ''), '—')
        tb = W.ToggleButtons(options=['—', 'OK', 'Fix'], value=cur, style={'button_width': '80px'})
        tb.observe(on_choice(n), names='value')
        cells.append(W.VBox([title, pic, tb], layout=W.Layout(margin='0 12px 18px 0')))
    rows = [W.HBox(cells[i:i + 2]) for i in range(0, len(cells), 2)]
    grid_box.children = rows
    refresh_status()

def go(delta=0, to=None):
    last = (len(ORDER) - 1) // PER_PAGE
    state['page'] = to if to is not None else min(max(state['page'] + delta, 0), last)
    show_page()

def first_unreviewed(_=None):
    idx = next((i for i, n in enumerate(ORDER) if n not in DEC), len(ORDER) - 1)
    go(to=idx // PER_PAGE)

def all_ok_on_page(_=None):
    for n in ORDER[state['page'] * PER_PAGE:(state['page'] + 1) * PER_PAGE]:
        DEC.setdefault(n, 'ok')
    cp.save_review(REVIEW, DEC); show_page()

prev_b = W.Button(description='◀ Previous'); next_b = W.Button(description='Next ▶')
jump_b = W.Button(description='First unreviewed'); okall_b = W.Button(description='Unset → OK on this page', button_style='warning')
prev_b.on_click(lambda _: go(-1)); next_b.on_click(lambda _: go(+1))
jump_b.on_click(first_unreviewed); okall_b.on_click(all_ok_on_page)
display(W.VBox([status, W.HBox([prev_b, next_b, jump_b, okall_b]), grid_box, W.HBox([prev_b, next_b])]))
first_unreviewed()
'''),
    code(r'''
# When every frame is reviewed: build one makesense.ai package per sequence with the frames to fix
DEC = cp.load_review(REVIEW)
missing = [n for n in ORDER if n not in DEC]
print('not reviewed yet:', len(missing))
FIX = A / 'fix'; FIX.mkdir(exist_ok=True)
for unit, g in man.groupby('unit'):
    names = [n for n in g.image if DEC.get(n) == 'fix']
    if not names:
        continue
    zp = FIX / f'fix_{unit}.zip'
    with zipfile.ZipFile(zp, 'w') as z:
        z.write(PKG / 'labels.txt', 'labels.txt')
        z.write(PKG / 'labels.txt', 'labels/labels.txt')   # makesense needs it next to the .txt files
        for n in names:
            z.write(PKG / 'images' / n, f'images/{n}')
            z.write(PKG / 'labels' / (n[:-4] + '.txt'), f'labels/{n[:-4]}.txt')
    print(unit, len(names), 'frames to fix ->', zp.name)
'''),
]

# --------------------------------------------------------------------------- 08
NB["08_chokepoint_merge.ipynb"] = [
    md("""
# 08 — ChokePoint: merge pass 1 (OK) and pass 2 (makesense fixes) into the final boxes

Needs: `review_pass1.csv` (notebook 07) and every `done_*.zip` from makesense.ai in
Drive `outputs/chokepoint_annot/reviewed/`. CPU is enough.

Writes Drive `outputs/chokepoint_annot/final_v1/` (`labels_final_v1.zip`, `labels.txt`,
`gt_final_v1.csv`, `merge_report.json`) and shows the frames whose boxes changed.
"""),
    BOOT, INSTALL,
    code(r'''
import io, json, zipfile, shutil, cv2, numpy as np, pandas as pd
from pathlib import Path
from frcd import colab, chokepoint as cp

dirs = colab.drive_dirs()
A = dirs['outputs'] / 'chokepoint_annot'
PKG = Path('/content/review_pkg')
if not (PKG / 'manifest_v1.csv').exists():
    with zipfile.ZipFile(A / 'package_v1.zip') as z:
        z.extractall(PKG)
man = pd.read_csv(PKG / 'manifest_v1.csv', dtype={'frame': str, 'person': str})
dec = cp.load_review(A / 'review_pass1.csv')
fixed = {}
for zp in sorted((A / 'reviewed').glob('*.zip')):
    with zipfile.ZipFile(zp) as z:
        names = [n for n in z.namelist() if n.endswith('.txt') and Path(n).name != 'labels.txt']
        for n in names:
            fixed[Path(n).stem] = z.read(n).decode()
    print(zp.name, len(names), 'label files')
final, rep = cp.merge_reviewed(man, dec, PKG / 'labels', fixed)
print(json.dumps({k: (v if isinstance(v, int) else len(v)) for k, v in rep.items()}, indent=1))
for k in ('unit_without_export', 'not_reviewed', 'extra_in_export'):
    if rep[k]:
        print(f'PROBLEM - {k}:', rep[k][:10])
if rep['fix_now_empty']:
    print('Fix frames that now have NO boxes (check this is intended):', rep['fix_now_empty'])
'''),
    code(r'''
# Write the final labels and a summary table
assert not rep['unit_without_export'] and not rep['not_reviewed'], 'fix the problems above first'
# write locally first (Drive is very slow with hundreds of small files), then copy one zip to Drive
OUTF = Path('/content/final_v1')
if OUTF.exists():
    shutil.rmtree(OUTF)
(OUTF / 'labels').mkdir(parents=True)
shutil.copy(PKG / 'labels.txt', OUTF / 'labels.txt')
rows = []
for r in man.to_dict('records'):
    stem = Path(r['image']).stem
    (OUTF / 'labels' / f'{stem}.txt').write_text(final[stem])
    b, c = cp.from_yolo(final[stem], 800, 600)
    faces_h = b[c == 0, 3] - b[c == 0, 1]
    rows.append({'image': r['image'], 'unit': r['unit'], 'split': r['split'], 'kind': r['kind'],
                 'person': r['person'], 'pass': r['pass'], 'decision': dec[r['image']],
                 'n_face': int((c == 0).sum()), 'n_ignore': int((c == 1).sum()),
                 'min_face_h': float(faces_h.min()) if len(faces_h) else None})
gt = pd.DataFrame(rows)
gt.to_csv(OUTF / 'gt_final_v1.csv', index=False)
(OUTF / 'merge_report.json').write_text(json.dumps(rep, indent=1))
DRV = A / 'final_v1'; DRV.mkdir(exist_ok=True)
shutil.make_archive(str(DRV / 'labels_final_v1'), 'zip', OUTF / 'labels')
for f in ('gt_final_v1.csv', 'merge_report.json', 'labels.txt'):
    shutil.copy(OUTF / f, DRV / f)
print(gt.groupby(['split', 'unit']).agg(frames=('image', 'size'), faces=('n_face', 'sum'), ignore=('n_ignore', 'sum'),
                                        empty_frames=('n_face', lambda x: int((x == 0).sum()))))
print('saved to', DRV, '(labels in labels_final_v1.zip)')
'''),
    code(r'''
# Look at 8 frames that were fixed (pink = face, orange = ignore)
import matplotlib.pyplot as plt
show = [r.image for r in man.itertuples() if dec[r.image] == 'fix'][:8]
tiles = []
for n in show:
    img = cv2.imread(str(PKG / 'images' / n))
    b, c = cp.from_yolo(final[Path(n).stem], 800, 600)
    for bb, cc in zip(b.astype(int), c):
        cv2.rectangle(img, tuple(bb[:2]), tuple(bb[2:]), (180, 105, 255) if cc == 0 else (0, 165, 255), 2)
    tiles.append(cv2.resize(img, (400, 300)))
while len(tiles) % 4:
    tiles.append(np.zeros((300, 400, 3), np.uint8))
grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
plt.figure(figsize=(20, 5 * len(tiles) // 4)); plt.imshow(grid[..., ::-1]); plt.axis('off'); plt.show()
'''),
]

# --------------------------------------------------------------------------- 10
NB["10_chokepoint_agreement.ipynb"] = [
    md("""
# 10 — ChokePoint: second annotation pass on 10% of the frames (agreement check)

Reviewers will ask how reliable our hand-made ChokePoint boxes are. We answer it by
labelling about 10% of the frames **a second time, from scratch**, and comparing the two
passes. CPU is enough; no GPU needed.

1. Run cells 1–3. Cell 3 writes `agreement/pass2_package.zip` to Drive: **images only,
   no boxes** (so you are not copying your first pass).
2. Label them in makesense.ai exactly as before (same guide:
   `docs/data/chokepoint_annotation_guide.md`, labels `face` then `ignore`), but this
   time there is nothing to import — draw every box yourself.
3. Export YOLO, upload the zip to Drive `outputs/chokepoint_annot/agreement/` named
   `pass2_export.zip`.
4. Run cell 4. It prints the agreement numbers.

Rules for honesty: do not open your first-pass labels while doing this, and do not
"fix" the first pass afterwards based on what you see here — we report the numbers as
they come out.
"""),
    BOOT,
    code(r'''
# 1. Load the final ground truth and the manifest
import json, zipfile, shutil, numpy as np, pandas as pd
from pathlib import Path
from frcd import colab, chokepoint as cp

dirs = colab.drive_dirs()
A = dirs['outputs'] / 'chokepoint_annot'
AG = A / 'agreement'; AG.mkdir(exist_ok=True)
PKG = Path('/content/review_pkg')
if not (PKG / 'manifest_v1.csv').exists():
    with zipfile.ZipFile(A / 'package_v1.zip') as z:
        z.extractall(PKG)
FIN = Path('/content/final_v1_labels')
if not FIN.exists():
    with zipfile.ZipFile(A / 'final_v1' / 'labels_final_v1.zip') as z:
        z.extractall(FIN)
man = pd.read_csv(PKG / 'manifest_v1.csv', dtype={'frame': str, 'person': str})
print(len(man), 'frames in the manifest |', len(list(FIN.glob('*.txt'))), 'final label files')
'''),
    code(r'''
# 2. Draw the 10% sample (fixed seed, every sequence, frames with and without a person)
SAMPLE = cp.agreement_sample(man, frac=0.10, seed=2026)
pd.DataFrame({'image': SAMPLE}).to_csv(AG / 'sample.csv', index=False)
print(len(SAMPLE), 'frames')
print(man[man.image.isin(SAMPLE)].groupby(['unit', 'kind']).size())
'''),
    code(r'''
# 3. Package: images only (no boxes) + labels.txt for makesense.ai
zp = AG / 'pass2_package.zip'
with zipfile.ZipFile(zp, 'w') as z:
    z.write(PKG / 'labels.txt', 'labels.txt')
    for n in SAMPLE:
        z.write(PKG / 'images' / n, f'images/{n}')
print('saved', zp, '-> download it, unzip, label in makesense.ai, export YOLO,')
print('then upload the export to', AG, 'as pass2_export.zip')
'''),
    code(r'''
# 4. Compare pass 2 with the final ground truth (run after uploading pass2_export.zip)
SAMPLE = pd.read_csv(AG / 'sample.csv').image.tolist()
stems = [Path(n).stem for n in SAMPLE]
first = {s: (FIN / f'{s}.txt').read_text() if (FIN / f'{s}.txt').exists() else '' for s in stems}
second = {s: '' for s in stems}            # makesense writes no file for a frame with no boxes
with zipfile.ZipFile(AG / 'pass2_export.zip') as z:
    for n in z.namelist():
        st = Path(n).stem
        if n.endswith('.txt') and st in second:
            second[st] = z.read(n).decode()
got = sum(bool(v.strip()) for v in second.values())
print(got, 'of', len(stems), 'frames have boxes in pass 2')
per_frame, summ = cp.box_agreement(first, second)
per_frame.to_csv(AG / 'agreement_per_frame.csv', index=False)
(AG / 'agreement_summary.json').write_text(json.dumps(summ, indent=1))
print(json.dumps(summ, indent=1))
diff = per_frame[(per_frame.n_first != per_frame.n_second) | (per_frame.matched != per_frame.n_first)]
print(len(diff), 'frames differ:'); print(diff[['image_id', 'n_first', 'n_second', 'matched', 'same_class']].to_string(index=False))
'''),
    code(r'''
# 5. Box size, pass 2 vs final (matched boxes), and the frames that differ
# green = final ground truth, pink = pass 2
import cv2, matplotlib.pyplot as plt
NAME = {Path(n).stem: n for n in SAMPLE}
rat = []
for s in stems:
    b1, _ = cp.from_yolo(first[s], 800, 600); b2, _ = cp.from_yolo(second[s], 800, 600)
    for i, j, v in cp._greedy_match(b1, b2, 0.5):
        rat.append({'image_id': s, 'iou': v, 'h_final': b1[i, 3] - b1[i, 1],
                    'w2/w1': (b2[j, 2] - b2[j, 0]) / (b1[i, 2] - b1[i, 0]),
                    'h2/h1': (b2[j, 3] - b2[j, 1]) / (b1[i, 3] - b1[i, 1])})
rat = pd.DataFrame(rat); rat.to_csv(AG / 'box_size_ratio.csv', index=False)
print(rat[['iou', 'h_final', 'w2/w1', 'h2/h1']].describe().round(3))
tiles = []
for s in diff.image_id:
    img = cv2.imread(str(PKG / 'images' / NAME[s]))
    for t, col in ((first[s], (0, 200, 0)), (second[s], (255, 0, 255))):
        for bb in cp.from_yolo(t, 800, 600)[0].astype(int):
            cv2.rectangle(img, tuple(bb[:2]), tuple(bb[2:]), col, 2)
    tiles.append(img)
if tiles:
    plt.figure(figsize=(6 * len(tiles), 5)); plt.imshow(np.hstack(tiles)[..., ::-1]); plt.axis('off'); plt.show()
'''),
]

# --------------------------------------------------------------------------- 11
NB["11_checks_before_main_runs.ipynb"] = [
    md("""
# 11 — Checks before the main runs (GPU; an L4 on Colab Pro is best)

Nothing here touches the 600 WIDER test images. Every part saves to Drive and can be
re-run after a disconnect (finished images are skipped).

| Part | What it checks | Pass rule (fixed before running) |
| --- | --- | --- |
| A | Sanity gate: P3 with an identity "restorer", and P3 restoring only real-face or only background candidates (48 pilot val images, s2_none and s4_blur) | identity within 1 AP50 point of P1 for both detectors |
| B | Visual check of aligned, restored and pasted faces (ChokePoint) | faces sit where they belong |
| C | Third detector YOLO5Face: official WIDER check at 640 px (all 3,226 val images), then our protocol | within 0.5 AP points of the published Easy/Medium/Hard |
| D | Real data: DARK FACE subset (600 images, 150 val / 450 test) and ChokePoint manifest; GPU memory with the 2048-px cap | no out-of-memory error |

Run all cells in order (about 1.5–2.5 h on a T4, roughly half on an L4). At the end,
check every table and the summary cell.
"""),
    BOOT, INSTALL,
    code(r'''
!pip install -q thop seaborn
import json, time, zipfile, cv2, numpy as np, pandas as pd, torch
from pathlib import Path
from tqdm.auto import tqdm
from frcd import colab, datasets, degrade, detectors, diagnostics, evaluate, pipeline, restore, runlog, wider_official

assert torch.cuda.is_available(), 'This notebook needs a GPU runtime.'
print(torch.cuda.get_device_name(0))
dirs = colab.drive_dirs()
W = colab.wider_local()
recs = datasets.load_wider_annotations(W['gt_txt'])
gt_off = wider_official.load_gt(wider_official.download_gt(dirs['datasets'] / 'wider_face' / 'eval_gt'))
print(datasets.apply_wider_keep(recs, gt_off, 'hard'))
GT = {r['image_id']: r for r in recs}
pick = pd.read_csv(dirs['outputs'] / 'pilot' / 'pilot_images.csv')
OUT = dirs['outputs'] / 'checks_v1'; OUT.mkdir(parents=True, exist_ok=True)
sync = torch.cuda.synchronize
DET = {n: detectors.build_detector(n, dirs['weights'], use_gpu=True) for n in ('retinaface_r50', 'scrfd_10g')}
REST = {'identity': restore.IdentityRestorer(),
        'gfpgan': restore.FaceRestorer('gfpgan', dirs['weights']),
        'codeformer': restore.FaceRestorer('codeformer', dirs['weights'])}
SUMMARY = {}
print(len(pick), 'pilot validation images')
'''),
    md("## A. Sanity gate (identity control; real faces vs background) — v2, after the paste fix of 10 Dec"),
    code(r'''
CONDS = ['s2_none', 's4_blur']
for det_name, det in DET.items():
    for rname in ('identity', 'gfpgan', 'codeformer'):
        for cond in CONDS:
            log = OUT / 'gate_v2' / f'{det_name}_{rname}_{cond}.jsonl'
            done = runlog.done_ids(log)
            for r in tqdm([r for r in pick.itertuples() if r.image_id not in done], desc=f'{det_name} {rname} {cond}'):
                img = cv2.imread(str(W['images'] / r.file))
                g = GT[r.image_id]
                o = diagnostics.p3_split(img, cond, r.image_id, det, REST[rname], g['boxes'], g['ignore'], w=0.5)
                runlog.append(log, {'image_id': r.image_id, **{k: v for k, v in o.items()}})
'''),
    code(r'''
gts = [GT[i] for i in pick.image_id]
rows = []
for det_name in DET:
    for rname in ('identity', 'gfpgan', 'codeformer'):
        for cond in CONDS:
            R = runlog.read(OUT / 'gate_v2' / f'{det_name}_{rname}_{cond}.jsonl')
            s = int(cond[1])
            row = {'detector': det_name, 'restorer': rname, 'cond': cond,
                   'cands/img': np.mean([x['n']['all'] for x in R]),
                   'face cands/img': np.mean([x['n']['face'] for x in R]),
                   'bg cands/img': np.mean([x['n']['bg'] for x in R])}
            for k in ('P1', 'P3_all', 'P3_face_only', 'P3_bg_only'):
                D = {x['image_id']: np.asarray(x[k], float).reshape(-1, 5) for x in R}
                row[k] = evaluate.evaluate(D, gts, 0.5, size_scale=s, bins=None)['all']['ap']
            rows.append(row)
gate = pd.DataFrame(rows); gate.to_csv(OUT / 'gate_A_v2.csv', index=False)
display(gate.round(3))
idt = gate[gate.restorer == 'identity']
worst = float((idt.P3_all - idt.P1).abs().max())
SUMMARY['A_identity_max_abs_diff'] = worst
SUMMARY['A_passed'] = bool(worst <= 0.01)
print(f'identity control: largest |P3 - P1| = {worst:.4f} ->', 'PASSED' if worst <= 0.01 else 'FAILED (check this table)')
'''),
    md("## B. Visual check (ChokePoint validation frames, condition s4_blur, RetinaFace candidates, GFPGAN)"),
    code(r'''
import matplotlib.pyplot as plt
A = dirs['outputs'] / 'chokepoint_annot'
PKG = Path('/content/review_pkg')
if not (PKG / 'manifest_v1.csv').exists():
    with zipfile.ZipFile(A / 'package_v1.zip') as z:
        z.extractall(PKG)
man = pd.read_csv(PKG / 'manifest_v1.csv', dtype={'frame': str, 'person': str})
frames = man[(man.split == 'val') & (man.kind != 'empty')].image.iloc[[5, 40, 80]].tolist()
rows_img = []
for n in frames:
    img = cv2.imread(str(PKG / 'images' / n))
    lr, _ = degrade.degrade(img, 's4_blur', Path(n).stem)
    p1 = cv2.resize(lr, (lr.shape[1] * 4, lr.shape[0] * 4), interpolation=cv2.INTER_CUBIC)
    d, k = DET['retinaface_r50'].detect(p1, 0.02)
    d, k = pipeline.merge_candidates([(d, k)], 0.5, 1)          # the most confident face only
    if not len(d):
        continue
    crops, mats = restore.align_faces(p1, k)
    out = restore.paste_faces(p1, REST['gfpgan'](crops, w=0.5), mats)
    x1, y1, x2, y2 = d[0, :4].astype(int); m = int(0.4 * (x2 - x1))
    sl = (slice(max(y1 - m, 0), y2 + m), slice(max(x1 - m, 0), x2 + m))
    a = p1[sl].copy()
    for (px, py) in k[0]:
        cv2.circle(a, (int(px) - max(x1 - m, 0), int(py) - max(y1 - m, 0)), 2, (0, 0, 255), -1)
    tiles = [cv2.resize(t, (256, 256)) for t in (a, crops[0], REST['gfpgan'](crops, w=0.5)[0], out[sl])]
    rows_img.append(np.hstack(tiles))
grid = np.vstack(rows_img)
cv2.imwrite(str(OUT / 'visual_check.png'), grid)
plt.figure(figsize=(14, 3.6 * len(rows_img))); plt.imshow(grid[..., ::-1]); plt.axis('off')
plt.title('bicubic + landmarks | aligned crop | GFPGAN output | pasted back', fontsize=11); plt.show()
'''),
    md("## C. Third detector: YOLO5Face (YOLOv5m-Face)"),
    code(r'''
import traceback
FULL = dirs['outputs'] / 'wider_val_full'
try:
    Y = colab.get_yolo5face()
    print(Y)
    FULL = dirs['outputs'] / 'wider_val_full'
    for tag, size in (('yolo5face_m_640', 640), ('yolo5face_m', None)):
        det = detectors.build_detector('yolo5face_m', dirs['weights'], use_gpu=True, input_size=size)
        log = FULL / f'{tag}.jsonl'
        done = runlog.done_ids(log)
        for r in tqdm([r for r in recs if r['image_id'] not in done], desc=tag):
            img = cv2.imread(str(W['images'] / r['file']))
            d, k, ms = detectors.timed_detect(det, img, 0.02)
            runlog.append(log, {'image_id': r['image_id'], 'hw': img.shape[:2], 'dets': d, 'kps': k, 'ms': ms})
        del det; torch.cuda.empty_cache()
    rows = []
    for tag in ('yolo5face_m_640', 'yolo5face_m'):
        D = runlog.dets_by_id(FULL / f'{tag}.jsonl')
        ap = wider_official.evaluate_official({k: wider_official.to_official_format(v) for k, v in D.items()}, gt_off)
        for i, s in enumerate(wider_official.SETTINGS):
            rows.append({'run': tag, 'setting': s, 'AP (ours, %)': 100 * ap[s],
                         'published 640 (%)': detectors.YOLO5FACE_PUBLISHED_640[i]})
    yc = pd.DataFrame(rows); yc['diff'] = yc['AP (ours, %)'] - yc['published 640 (%)']
    yc.to_csv(OUT / 'yolo5face_official_check.csv', index=False)
    display(yc.round(2))
    worst = float(yc[yc.run == 'yolo5face_m_640']['diff'].abs().max())
    SUMMARY['C_yolo5face_max_abs_diff'] = worst
    SUMMARY['C_passed'] = bool(worst <= 0.5)
    print(f'YOLO5Face at 640 px vs published: largest difference {worst:.2f} points ->',
          'PASSED' if worst <= 0.5 else 'NOT REPRODUCED (check this table)')
except Exception:
    traceback.print_exc()
    SUMMARY['C_passed'] = False
    print('Part C failed - see the error above. Part D runs anyway.')
'''),
    code(r'''
if SUMMARY.get('C_passed'):
    # YOLO5Face on our protocol: the 200 validation images of the subset, clean (own resolution)
    sub = pd.read_csv(dirs['outputs'] / 'manifests' / 'wider_subset_v2.csv')
    val_ids = sub[sub.split == 'val'].image_id.tolist()
    g = [GT[i] for i in val_ids]
    rows = []
    for tag in ('retinaface_r50', 'scrfd_10g', 'yolo5face_m'):
        allD = runlog.dets_by_id(FULL / f'{tag}.jsonl')
        D = {i: allD[i] for i in val_ids}
        r50 = evaluate.evaluate(D, g, 0.5)
        row = {'detector': tag, 'AP50': r50['all']['ap'], 'AP75': evaluate.evaluate(D, g, 0.75, bins=None)['all']['ap']}
        row |= {f'AP50 {b}': r50[b]['ap'] for b in evaluate.SIZE_BINS}
        row['median ms'] = float(np.median([x['ms'] for x in runlog.read(FULL / f'{tag}.jsonl')]))
        rows.append(row)
    cb = pd.DataFrame(rows); cb.to_csv(OUT / 'clean_val_three_detectors.csv', index=False)
    display(cb.round(3))
else:
    print('skipped: YOLO5Face did not pass Part C')
'''),
    code(r'''
# C2 + C3 (added 11 Dec, rules written before running; DECISIONS 10.2)
# C2 (information only): our 640-px detections re-scored with the repo's rounding.
# C3 (decides): run the repo's OWN test script (same weights, 640 px) and score its output with the
#     same official evaluation. Same model, so any difference comes from our pre/post-processing.
#     YOLO5Face is adopted if our wrapper is within 0.1 AP points of the repo script in all settings.
#     Note: the repo script loads the checkpoint with weights_only=False; the file was checked by
#     SHA-256 and a static scan of its pickle found only model, torch and numpy classes.
import subprocess, glob
FULL = dirs['outputs'] / 'wider_val_full'
Y640 = {x['image_id']: x for x in runlog.read(FULL / 'yolo5face_m_640.jsonl')}
R = {}
for k, x in Y640.items():
    d = np.asarray(x['dets'], float).reshape(-1, 5).copy()
    h, w = x['hw']
    d[:, [0, 2]] = d[:, [0, 2]].clip(0, w); d[:, [1, 3]] = d[:, [1, 3]].clip(0, h)
    d[:, :4] = np.round(d[:, :4]); d[:, 4] = np.minimum(np.round(d[:, 4], 3), 1.0)
    R[k] = d
ap_round = wider_official.evaluate_official({k: wider_official.to_official_format(v) for k, v in R.items()}, gt_off)
ap_ours = wider_official.evaluate_official({k: wider_official.to_official_format(np.asarray(x['dets'], float).reshape(-1, 5))
                                            for k, x in Y640.items()}, gt_off)

TXT = Path('/content/y5f_repo_txt')
if not TXT.exists() or len(list(TXT.glob('*/*.txt'))) < 3226:
    Y = colab.get_yolo5face()
    cmd = ['python', 'test_widerface.py', '--weights', str(Y['weights']), '--img-size', '640',
           '--dataset_folder', str(W['images']) + '/', '--folder_pict', 'data/widerface/val/wider_val.txt',
           '--save_folder', str(TXT) + '/', '--device', '0']
    r = subprocess.run(cmd, cwd=str(Y['code']), capture_output=True, text=True)
    print(r.stdout[-500:], r.stderr[-1500:])
preds = {}
for f in TXT.glob('*/*.txt'):
    lines = f.read_text().strip().split('\n')
    rows = [list(map(float, l.split())) for l in lines[2:] if l.strip()]
    preds[f.stem] = np.array(rows, float).reshape(-1, 5)
print(len(preds), 'images written by the repo script')
ap_repo = wider_official.evaluate_official(preds, gt_off)
c3 = pd.DataFrame([{'setting': s_, 'ours (%)': 100 * ap_ours[s_], 'ours, repo rounding (%)': 100 * ap_round[s_],
                    'repo script (%)': 100 * ap_repo[s_], 'published (%)': detectors.YOLO5FACE_PUBLISHED_640[i]}
                   for i, s_ in enumerate(wider_official.SETTINGS)])
c3['ours - repo'] = c3['ours (%)'] - c3['repo script (%)']
c3.to_csv(OUT / 'yolo5face_repo_check.csv', index=False)
display(c3.round(2))
worst = float(c3['ours - repo'].abs().max())
SUMMARY['C3_ours_vs_repo_max_abs_diff'] = worst
SUMMARY['C_passed'] = bool(worst <= 0.1 and len(preds) == 3226)
print(f'our wrapper vs the repo script: largest difference {worst:.2f} ->',
      'PASSED: YOLO5Face adopted' if SUMMARY['C_passed'] else 'FAILED: YOLO5Face not used (check this table)')
if SUMMARY['C_passed']:
    sub = pd.read_csv(dirs['outputs'] / 'manifests' / 'wider_subset_v2.csv')
    val_ids = sub[sub.split == 'val'].image_id.tolist(); g = [GT[i] for i in val_ids]
    rows = []
    for tag in ('retinaface_r50', 'scrfd_10g', 'yolo5face_m'):
        allD = runlog.dets_by_id(FULL / f'{tag}.jsonl'); D = {i: allD[i] for i in val_ids}
        r50 = evaluate.evaluate(D, g, 0.5)
        row = {'detector': tag, 'AP50': r50['all']['ap'], 'AP75': evaluate.evaluate(D, g, 0.75, bins=None)['all']['ap']}
        row |= {f'AP50 {b}': r50[b]['ap'] for b in evaluate.SIZE_BINS}
        row['median ms'] = float(np.median([x['ms'] for x in runlog.read(FULL / f'{tag}.jsonl')]))
        rows.append(row)
    cb = pd.DataFrame(rows); cb.to_csv(OUT / 'clean_val_three_detectors.csv', index=False); display(cb.round(3))
'''),
    code(r'''
# C4 (added 11 Dec; rule written before running, DECISIONS 10.2): emulate the repo's coordinate mapping
# (padding removed as (padded - scaled)/2 with the unrounded scaled size) and its rounding on OUR detections.
# If this matches the repo script within 0.1 AP points everywhere, the model outputs are identical.
E = {}
for k, x in Y640.items():
    d = np.asarray(x['dets'], float).reshape(-1, 5).copy()
    h, w = x['hw']
    g = 640 / max(h, w); nh, nw = int(round(h * g)), int(round(w * g))
    top, bottom, left, right = detectors.yolo5face_pad(nh, nw)
    Hp, Wp = nh + top + bottom, nw + left + right
    dx = (left - (Wp - w * g) / 2) / g; dy = (top - (Hp - h * g) / 2) / g
    d[:, [0, 2]] += dx; d[:, [1, 3]] += dy
    d[:, [0, 2]] = d[:, [0, 2]].clip(0, w); d[:, [1, 3]] = d[:, [1, 3]].clip(0, h)
    d[:, :4] = np.round(d[:, :4]); d[:, 4] = np.minimum(np.round(d[:, 4], 3), 1.0)
    E[k] = d
ap_emu = wider_official.evaluate_official({k: wider_official.to_official_format(v) for k, v in E.items()}, gt_off)
c4 = pd.DataFrame([{'setting': s_, 'ours, repo mapping (%)': 100 * ap_emu[s_], 'repo script (%)': 100 * ap_repo[s_]}
                   for s_ in wider_official.SETTINGS])
c4['diff'] = c4['ours, repo mapping (%)'] - c4['repo script (%)']
c4.to_csv(OUT / 'yolo5face_mapping_check.csv', index=False)
display(c4.round(2))
worst = float(c4['diff'].abs().max())
SUMMARY['C4_mapping_max_abs_diff'] = worst
SUMMARY['C_passed'] = bool(worst <= 0.1)
print(f'repo mapping applied to our detections vs repo script: largest difference {worst:.2f} ->',
      'PASSED: same model outputs, YOLO5Face adopted' if worst <= 0.1 else 'FAILED: YOLO5Face not used')
(OUT / 'summary.json').write_text(json.dumps(SUMMARY, indent=1, default=str))
'''),
    md("## D. Real data: DARK FACE subset, ChokePoint manifest, GPU memory with the 2048-px cap"),
    code(r'''
DF = colab.darkface_local()
drecs = datasets.load_darkface(DF['images'], DF['labels'])
print(len(drecs), 'labelled DARK FACE images')
dman = dirs['outputs'] / 'manifests' / 'darkface_subset_v1.csv'
if dman.exists():
    dsub = pd.read_csv(dman)
else:
    dsub = datasets.select_wider_subset(drecs, n_total=600, n_val=150, max_faces=60, seed=2026)
    dsub.to_csv(dman, index=False)
print(dsub.groupby('split').agg(images=('image_id', 'size'), faces=('n_faces', 'sum'), median_h=('median_h', 'median')))
SUMMARY['D_darkface'] = dsub.groupby('split').agg(images=('image_id', 'size'), faces=('n_faces', 'sum')).to_dict()

gtc = pd.read_csv(A / 'final_v1' / 'gt_final_v1.csv')
cman = gtc.rename(columns={'image': 'file'}).assign(image_id=lambda d: d.file.str[:-4])
cman.to_csv(dirs['outputs'] / 'manifests' / 'chokepoint_v1.csv', index=False)
print(cman.groupby('split').agg(frames=('file', 'size'), faces=('n_face', 'sum'), ignore=('n_ignore', 'sum')))
'''),
    code(r'''
# GPU memory and time on real data (all arms incl. the low-light factorial), 2048-px cap
MODELS = {'esr2': restore.RealESRGAN(2, dirs['weights']), 'gfpgan': REST['gfpgan'],
          'codeformer': REST['codeformer'], 'zerodce': restore.ZeroDCE(dirs['weights'])}
for d in DET.values():
    d.max_side = detectors.MAX_SIDE_REAL
ARMS = ('P0', 'P1', 'P2', 'P3_gfpgan', 'P3_codeformer_0.5')
tests = [('darkface', DF['images'] / f, 'real_lowlight_s2') for f in dsub[dsub.split == 'val'].file.iloc[:4]]
tests += [('chokepoint', PKG / 'images' / f, 'real_s2') for f in cman[cman.split == 'val'].file.iloc[[3, 50, 90, 110]]]
rows = []
torch.cuda.reset_peak_memory_stats()
for kind, path, cond in tests:
    img = cv2.imread(str(path))
    arms = ARMS + tuple('LL_' + a for a in ARMS) if 'lowlight' in cond else ARMS
    t0 = time.time()
    try:
        o = pipeline.run_image(img, cond, path.stem, DET, MODELS, arms=arms, sync=sync)
        ok = 'ok'
    except torch.cuda.OutOfMemoryError as e:
        ok = 'OUT OF MEMORY'; torch.cuda.empty_cache()
    rows.append({'data': kind, 'image': path.name, 'hw': img.shape[:2], 'status': ok, 's': round(time.time() - t0, 1),
                 'peak GB so far': round(torch.cuda.max_memory_allocated() / 2**30, 2)})
for d in DET.values():
    d.max_side = detectors.MAX_SIDE
mem = pd.DataFrame(rows); mem.to_csv(OUT / 'real_data_memory.csv', index=False)
display(mem)
SUMMARY['D_memory_ok'] = bool((mem.status == 'ok').all())
SUMMARY['D_peak_GB'] = float(mem['peak GB so far'].max())
SUMMARY['gpu'] = torch.cuda.get_device_name(0)
'''),
    code(r'''
# Summary
(OUT / 'summary.json').write_text(json.dumps(SUMMARY, indent=1, default=str))
print(json.dumps(SUMMARY, indent=1, default=str))
'''),
]

# --------------------------------------------------------------------------- 12
NB["12_main_wider.ipynb"] = [
    md("""
# 12 — Main WIDER FACE runs (protocol v1.0)

Runs every pipeline on the WIDER FACE subset under all 14 degradation conditions with the
three frozen detectors (RetinaFace-R50, SCRFD-10GF, YOLO5Face-m):
P0, P1, P2 (Real-ESRGAN), P3 GFPGAN and CodeFormer (w 0.5) on each detector's own candidates,
the oracle versions P3o (only true-face candidates restored; upper bound for H7), and on the
two low-light conditions the same set again after Zero-DCE (LL_*). Since v1.1 also P3g: only the
candidates selected by the frozen H7 rule (fitted on validation) are restored.

**How to run**
1. Runtime type **L4** (T4 also works, about half the speed).
2. Settings cell: `SPLIT = 'test'` (600 images). Validation (200 images) was run on 11-12 Dec.
3. `HOURS` = the most this session may run; it stops cleanly after the current image.
4. **Run all.** Every finished image is saved to Drive at once; running again continues where it stopped.
5. When the run ends (finished, time limit or error) the last cell saves the progress table and,
   with `AUTO_DISCONNECT = True`, disconnects the runtime so no units are wasted. Outputs stay visible.
6. Two sessions at the same time: `NUM_SHARDS = 2`, `SHARD = 0` in one and `SHARD = 1` in the other.

No accuracy is computed here. Test results are scored only in the analysis notebook, after
the H7 rule is fitted on validation and committed (DECISIONS 10.1).
Check: the speed-check line and the final summary (progress table).
"""),
    BOOT, INSTALL,
    code(r'''
# Settings
SPLIT = 'test'           # validation is done (12 Dec); test now
SHARD, NUM_SHARDS = 0, 1
HOURS = 20               # most this session may run (Colab allows up to 24 h)
AUTO_DISCONNECT = True   # disconnect the runtime when the run ends, to save units
'''),
    code(r'''
# Load data, detectors and restorers (about 5 minutes)
!pip install -q thop seaborn
import json, subprocess, time, traceback, cv2, numpy as np, pandas as pd, torch
from tqdm.auto import tqdm
from frcd import colab, datasets, degrade, detectors, restore, runlog, study, wider_official
from frcd.pipeline import run_image

assert torch.cuda.is_available(), 'needs a GPU runtime: Runtime -> Change runtime type -> L4'
assert SPLIT in ('val', 'test') and 0 <= SHARD < NUM_SHARDS
print(torch.cuda.get_device_name(0))
dirs = colab.drive_dirs()
W = colab.wider_local()
recs = datasets.load_wider_annotations(W['gt_txt'])
gt_off = wider_official.load_gt(wider_official.download_gt(dirs['datasets'] / 'wider_face' / 'eval_gt'))
print(datasets.apply_wider_keep(recs, gt_off, 'hard'))
GT = {r['image_id']: (r['boxes'], r['ignore']) for r in recs}
FILES = {r['image_id']: r['file'] for r in recs}
sub = pd.read_csv(dirs['outputs'] / 'manifests' / 'wider_subset_v2.csv')
ids = sub[sub.split == SPLIT].image_id.tolist()
assert len(ids) == {'val': 200, 'test': 600}[SPLIT], len(ids)
missing = [i for i in ids if not (W['images'] / FILES[i]).exists()]
assert not missing, f'{len(missing)} images missing, e.g. {missing[:3]}'
man = pd.DataFrame({'image_id': ids, 'file': [FILES[i] for i in ids]})
print(SPLIT, len(man), 'images; shard', SHARD, 'of', NUM_SHARDS)

colab.get_yolo5face()
DET = {n: detectors.build_detector(n, dirs['weights'], use_gpu=True)
       for n in ('retinaface_r50', 'scrfd_10g', 'yolo5face_m')}
MODELS = {'esr2': restore.RealESRGAN(2, dirs['weights']), 'esr4': restore.RealESRGAN(4, dirs['weights']),
          'gfpgan': restore.FaceRestorer('gfpgan', dirs['weights']),
          'codeformer': restore.FaceRestorer('codeformer', dirs['weights']),
          'zerodce': restore.ZeroDCE(dirs['weights'])}
import hashlib
RULES_FILE = 'configs/frozen/h7_rules_v1.json'     # H7 rules fitted on validation and frozen (DECISIONS 10.6)
assert hashlib.sha256(open(RULES_FILE, 'rb').read()).hexdigest() == 'f253225533b3da1a5a63cf9990e22cbed5ed74800c9b3469518fc9ac7c6e7bc6', 'H7 rules file changed'
MODELS['h7_rules'] = json.load(open(RULES_FILE))
ARMS = ('P0', 'P1', 'P2', 'P3_gfpgan', 'P3_codeformer_0.5', 'P3o_gfpgan', 'P3o_codeformer_0.5',
        'P3g_gfpgan', 'P3g_codeformer_0.5')
OUTD = dirs['outputs'] / 'study_v1'
TAG = f'wider_{SPLIT}'
META = {'commit': subprocess.run(['git', 'log', '-1', '--format=%H'], capture_output=True, text=True).stdout.strip(),
        'protocol': 'v1.1', 'split': SPLIT, 'h7_rules_sha256': 'f253225533b3da1a5a63cf9990e22cbed5ed74800c9b3469518fc9ac7c6e7bc6', 'realesrgan_fp16': MODELS['esr2'].half, 'face_restorers_fp16': False,
        'detector_weights': {n: getattr(d, 'weights', None) for n, d in DET.items()},
        'gpu': torch.cuda.get_device_name(0)}
print('ready:', len(DET), 'detectors,', len(MODELS), 'models; Real-ESRGAN fp16 =', META['realesrgan_fp16'])
'''),
    code(r'''
# Speed check (about 2 minutes; nothing is saved)
i0 = man.image_id.iloc[0]
img = cv2.imread(str(W['images'] / man.file.iloc[0]))
_ = run_image(img, 's2_none', i0, DET, MODELS, arms=ARMS, gt=GT[i0])      # warm-up, not timed
torch.cuda.reset_peak_memory_stats()
sec = {}
for cond, arms in (('s4_blur', ARMS), ('s4_lowlight', ARMS + tuple('LL_' + a for a in ARMS))):
    t0 = time.time()
    _ = run_image(img, cond, i0, DET, MODELS, arms=arms, sync=torch.cuda.synchronize, gt=GT[i0])
    sec[cond] = time.time() - t0
per = (12 * sec['s4_blur'] + 2 * sec['s4_lowlight']) / 14
MINE = study.shard_ids(ids, SHARD, NUM_SHARDS)
mine = len(MINE)
n_left = sum(mine - study.count_done(OUTD, TAG, c, MINE) for c in degrade.CONDITIONS)
print(f"speed check: {sec['s4_blur']:.1f} s (normal), {sec['s4_lowlight']:.1f} s (low light) per image; "
      f"{n_left} image-conditions left -> about {n_left * per / 3600:.1f} h for this shard (rough); "
      f"GPU memory peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
'''),
    code(r'''
# The real run. When it ends it prints a summary, saves the progress table and disconnects.
t_run = time.time()
status, counts = 'finished', {}
try:
    MINE = study.shard_ids(ids, SHARD, NUM_SHARDS)
    mine = len(MINE)
    for attempt in (1, 2):     # pass 2 only redoes images whose saved line was lost (rare, Drive hiccups)
        counts = study.run_shard(man, W['images'], OUTD, TAG, degrade.CONDITIONS, DET, MODELS, ARMS,
                                 SHARD, NUM_SHARDS, 'own', False, torch.cuda.synchronize, tqdm,
                                 HOURS * 3600 - (time.time() - t_run), gt=GT, meta=META)
        if counts.get('stopped_early'):
            status = 'STOPPED at the time limit: run all again to continue'
            break
        missing = sum(mine - study.count_done(OUTD, TAG, c, MINE) for c in degrade.CONDITIONS)
        if not missing:
            break
        print(f'pass {attempt}: {missing} image-conditions not saved; redoing them')
except Exception:
    status = 'ERROR: see the text below'
    traceback.print_exc()
prog = study.progress_table(OUTD, TAG, degrade.CONDITIONS, len(man))
prog.to_csv(OUTD / TAG / f'progress_shard{SHARD}of{NUM_SHARDS}.csv', index=False)
print('=' * 70)
print('STATUS:', status)
print(f'this session: {(time.time() - t_run) / 3600:.1f} h; images skipped because of an error: {counts.get("errors", 0)}')
display(prog)
print('done:', int(prog.done.sum()), 'of', int(prog.of.sum()), 'image-conditions')
print('=' * 70)
if AUTO_DISCONNECT:
    from google.colab import drive, runtime
    drive.flush_and_unmount()   # finish writing every file to Drive before the runtime goes away
    runtime.unassign()
'''),
]

# --------------------------------------------------------------------------- 13
NB["13_main_real.ipynb"] = [
    md("""
# 13 — Main runs on real data (protocol v1.0)

Same pipelines and detectors as notebook 12, on real (not synthetic) damage:
- **ChokePoint** (real CCTV portal frames, our hand-checked boxes): condition `real_s2`,
  623 frames (120 val / 503 test). About 1 hour.
- **DARK FACE** (real night-time images): condition `real_lowlight_s2`, 600 images
  (148 val / 452 test), with every arm also after Zero-DCE (LL_*). About 12-14 hours.

No synthetic damage; P1/P2/P3 upscale by 2; detectors see at most 2048 px (long side) on these
larger images (DECISIONS 10.2), the same for every arm.

**How to run**
1. Runtime type **L4**. Run this in a different session from notebook 12, or after it.
2. Settings: `SPLITS = ('test',)` (validation was run on 12 Dec). ChokePoint first because it is short, then DARK FACE.
3. **Run all.** Every finished image is saved to Drive at once; running again continues where it stopped.
4. At the end the last cell prints STATUS and a progress table, then disconnects the runtime.

No accuracy is computed here (analysis notebook only).
Check: the speed-check line and the final STATUS block.
"""),
    BOOT, INSTALL,
    code(r'''
# Settings
DATASETS = ('chokepoint', 'darkface')   # run in this order
SPLITS = ('test',)       # validation is done (12 Dec); test now
SHARD, NUM_SHARDS = 0, 1
HOURS = 20               # most this session may run (Colab allows up to 24 h)
AUTO_DISCONNECT = True   # disconnect the runtime when the run ends, to save units
'''),
    code(r'''
# Load data, detectors and restorers (about 5-10 minutes)
!pip install -q thop seaborn
import json, subprocess, time, traceback, zipfile, cv2, numpy as np, pandas as pd, torch
from pathlib import Path
from tqdm.auto import tqdm
from frcd import colab, datasets, detectors, restore, runlog, study, chokepoint as cp
from frcd.pipeline import run_image

assert torch.cuda.is_available(), 'needs a GPU runtime: Runtime -> Change runtime type -> L4'
assert set(DATASETS) <= {'chokepoint', 'darkface'} and set(SPLITS) <= {'val', 'test'}
print(torch.cuda.get_device_name(0))
dirs = colab.drive_dirs()
OUTD = dirs['outputs'] / 'study_v1'
EXPECT = {('chokepoint', 'val'): 120, ('chokepoint', 'test'): 503, ('darkface', 'val'): 148, ('darkface', 'test'): 452}
JOBS = []   # (tag, manifest, image folder, ground truth, condition)

if 'chokepoint' in DATASETS:
    A = dirs['outputs'] / 'chokepoint_annot'
    PKG = Path('/content/review_pkg')
    if not (PKG / 'manifest_v1.csv').exists():
        with zipfile.ZipFile(A / 'package_v1.zip') as z:
            z.extractall(PKG)
    FIN = Path('/content/final_v1_labels')
    if not FIN.exists():
        with zipfile.ZipFile(A / 'final_v1' / 'labels_final_v1.zip') as z:
            z.extractall(FIN)
    gtc = pd.read_csv(A / 'final_v1' / 'gt_final_v1.csv')
    crec = cp.load_reviewed(FIN, gtc)
    assert len(crec) == 623, len(crec)
    CGT = {r['image_id']: (r['boxes'], r['ignore']) for r in crec}
    for sp in SPLITS:
        g = gtc[gtc.split == sp]
        man = pd.DataFrame({'image_id': g.image.str[:-4].tolist(), 'file': g.image.tolist()})
        JOBS.append((f'chokepoint_{sp}', man, PKG / 'images', CGT, 'real_s2'))

if 'darkface' in DATASETS:
    DF = colab.darkface_local()
    drecs = datasets.load_darkface(DF['images'], DF['labels'])
    DGT = {r['image_id']: (r['boxes'], r['ignore']) for r in drecs}
    dsub = pd.read_csv(dirs['outputs'] / 'manifests' / 'darkface_subset_v1.csv')
    for sp in SPLITS:
        man = dsub[dsub.split == sp][['image_id', 'file']].reset_index(drop=True)
        JOBS.append((f'darkface_{sp}', man, DF['images'], DGT, 'real_lowlight_s2'))

for tag, man, root, gt, cond in JOBS:
    data, sp = tag.split('_')
    assert len(man) == EXPECT[(data, sp)], (tag, len(man))
    miss = [f for f in man.file if not (Path(root) / f).exists()]
    assert not miss, f'{tag}: {len(miss)} images missing, e.g. {miss[:3]}'
    assert all(i in gt for i in man.image_id), f'{tag}: ground truth missing for some images'
    print(f'{tag}: {len(man)} images, {sum(int((~gt[i][1]).sum()) for i in man.image_id)} scored faces, condition {cond}')

colab.get_yolo5face()
DET = {n: detectors.build_detector(n, dirs['weights'], use_gpu=True)
       for n in ('retinaface_r50', 'scrfd_10g', 'yolo5face_m')}
for d in DET.values():
    d.max_side = detectors.MAX_SIDE_REAL          # 2048 px on real data, every arm
MODELS = {'esr2': restore.RealESRGAN(2, dirs['weights']),
          'gfpgan': restore.FaceRestorer('gfpgan', dirs['weights']),
          'codeformer': restore.FaceRestorer('codeformer', dirs['weights']),
          'zerodce': restore.ZeroDCE(dirs['weights'])}
import hashlib
RULES_FILE = 'configs/frozen/h7_rules_v1.json'     # H7 rules fitted on WIDER validation and frozen (DECISIONS 10.6)
assert hashlib.sha256(open(RULES_FILE, 'rb').read()).hexdigest() == 'f253225533b3da1a5a63cf9990e22cbed5ed74800c9b3469518fc9ac7c6e7bc6', 'H7 rules file changed'
MODELS['h7_rules'] = json.load(open(RULES_FILE))
ARMS = ('P0', 'P1', 'P2', 'P3_gfpgan', 'P3_codeformer_0.5', 'P3o_gfpgan', 'P3o_codeformer_0.5',
        'P3g_gfpgan', 'P3g_codeformer_0.5')
META = {'commit': subprocess.run(['git', 'log', '-1', '--format=%H'], capture_output=True, text=True).stdout.strip(),
        'protocol': 'v1.1', 'h7_rules_sha256': 'f253225533b3da1a5a63cf9990e22cbed5ed74800c9b3469518fc9ac7c6e7bc6', 'max_side': detectors.MAX_SIDE_REAL, 'realesrgan_fp16': MODELS['esr2'].half,
        'face_restorers_fp16': False, 'detector_weights': {n: getattr(d, 'weights', None) for n, d in DET.items()},
        'gpu': torch.cuda.get_device_name(0)}
print('ready:', len(JOBS), 'jobs;', len(DET), 'detectors at', detectors.MAX_SIDE_REAL, 'px')
'''),
    code(r'''
# Speed and memory check on one image of each dataset (about 3 minutes; nothing is saved)
def arms_for(cond):
    return ARMS + tuple('LL_' + a for a in ARMS) if 'lowlight' in cond else ARMS
first = {}
for tag, man, root, gt, cond in JOBS:
    first.setdefault(cond, (man.image_id.iloc[0], Path(root) / man.file.iloc[0], gt))
torch.cuda.reset_peak_memory_stats()
sec = {}
for k, (cond, (iid, path, gt)) in enumerate(first.items()):
    img = cv2.imread(str(path))
    if k == 0:
        _ = run_image(img, cond, iid, DET, MODELS, arms=ARMS, gt=gt[iid])    # warm-up, not timed
    t0 = time.time()
    _ = run_image(img, cond, iid, DET, MODELS, arms=arms_for(cond), sync=torch.cuda.synchronize, gt=gt[iid])
    sec[cond] = time.time() - t0
left_h = 0.0
for tag, man, root, gt, cond in JOBS:
    MINE = study.shard_ids(man.image_id.tolist(), SHARD, NUM_SHARDS)
    left_h += (len(MINE) - study.count_done(OUTD, tag, cond, MINE)) * sec[cond] / 3600
print('speed check: ' + ', '.join(f'{c} {s:.1f} s/image' for c, s in sec.items()) +
      f'; about {left_h:.1f} h left for this shard (rough); '
      f'GPU memory peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
'''),
    code(r'''
# The real run: every job in order. When it ends it prints a summary, saves progress and disconnects.
t_run = time.time()
status, errors, tables = 'finished', 0, []
try:
    for tag, man, root, gt, cond in JOBS:
        budget = HOURS * 3600 - (time.time() - t_run)
        if budget <= 0:
            status = 'STOPPED at the time limit: run all again to continue'
            break
        MINE = study.shard_ids(man.image_id.tolist(), SHARD, NUM_SHARDS)
        mine = len(MINE)
        for attempt in (1, 2):  # pass 2 only redoes images whose saved line was lost (rare, Drive hiccups)
            counts = study.run_shard(man, root, OUTD, tag, [cond], DET, MODELS, ARMS, SHARD, NUM_SHARDS,
                                     'own', False, torch.cuda.synchronize, tqdm,
                                     HOURS * 3600 - (time.time() - t_run), gt=gt, meta=META)
            errors += counts.get('errors', 0)
            if counts.get('stopped_early') or study.count_done(OUTD, tag, cond, MINE) >= mine:
                break
            print(f'{tag} pass {attempt}: {mine - study.count_done(OUTD, tag, cond, MINE)} images not saved; redoing them')
        if counts.get('stopped_early'):
            status = 'STOPPED at the time limit: run all again to continue'
            break
except Exception:
    status = 'ERROR: see the text below'
    traceback.print_exc()
for tag, man, root, gt, cond in JOBS:
    t = study.progress_table(OUTD, tag, [cond], len(man)).assign(job=tag)
    t.to_csv(OUTD / tag / f'progress_shard{SHARD}of{NUM_SHARDS}.csv', index=False) if (OUTD / tag).exists() else None
    tables.append(t)
prog = pd.concat(tables)[['job', 'cond', 'done', 'of', 'percent']]
print('=' * 70)
print('STATUS:', status)
print(f'this session: {(time.time() - t_run) / 3600:.1f} h; images skipped because of an error: {errors}')
display(prog)
print('done:', int(prog.done.sum()), 'of', int(prog.of.sum()), 'images')
print('=' * 70)
if AUTO_DISCONNECT:
    from google.colab import drive, runtime
    drive.flush_and_unmount()   # finish writing every file to Drive before the runtime goes away
    runtime.unassign()
'''),
]

# --------------------------------------------------------------------------- 14
NB["14_extra_restorers.ipynb"] = [
    md('''
# 14 — Extra restorers on WIDER test (protocol v1.1, DECISIONS 10.4)

Two parts, chosen in the Settings cell:
- **`PART = 'wsweep'`**: CodeFormer with fidelity weight **w = 0.2 and 0.8** (w = 0.5 is in notebook 12)
  on the 7 x4 conditions of the 600 WIDER test images, 3 detectors (for H5: do face priors invent
  more faces as w falls?). About 6-8 h on L4.
- **`PART = 'difface'`**: the diffusion restorer **DifFace** on 150 WIDER test images, condition s4_blur,
  own candidates (P3) and true faces only (P3o; it pastes the very crops P3 restored, DECISIONS 10.7a).
  Official code and weights (pinned), run in a separate process. Before any image, a check compares our
  wrapper with the official script on one of DifFace's own example faces. DifFace is slow (about 100
  diffusion steps per face): the speed check prints an estimate from the real candidate counts and
  **stops the notebook if it is above MAX_HOURS**, so no units are spent without an explicit OK.

Same safety as notebooks 12-13 (saved after every image, resumable, second pass for lost lines,
summary and auto-disconnect). No accuracy is computed here.
Check: (difface) the check line, the speed-check line and the final STATUS block.
'''),
    BOOT, INSTALL,
    code(r'''
# Settings
PART = 'wsweep'          # 'wsweep' first, then 'difface'
SHARD, NUM_SHARDS = 0, 1
HOURS = 20
AUTO_DISCONNECT = True
MAX_HOURS = 16           # difface: stop after the speed check if the estimate is longer
ALLOW_LONG = False       # set True only after checking the time estimate
'''),
    code(r'''
# Load data, detectors and the restorer(s) for this part (about 5-10 minutes)
!pip install -q thop seaborn
import json, subprocess, sys, time, traceback, shutil, cv2, numpy as np, pandas as pd, torch
from pathlib import Path
from tqdm.auto import tqdm
from frcd import colab, datasets, degrade, detectors, restore, runlog, study, wider_official
from frcd.pipeline import run_image

assert torch.cuda.is_available(), 'needs a GPU runtime: Runtime -> Change runtime type -> L4'
assert PART in ('wsweep', 'difface') and 0 <= SHARD < NUM_SHARDS
print(torch.cuda.get_device_name(0))
dirs = colab.drive_dirs()
W = colab.wider_local()
recs = datasets.load_wider_annotations(W['gt_txt'])
gt_off = wider_official.load_gt(wider_official.download_gt(dirs['datasets'] / 'wider_face' / 'eval_gt'))
print(datasets.apply_wider_keep(recs, gt_off, 'hard'))
GT = {r['image_id']: (r['boxes'], r['ignore']) for r in recs}
FILES = {r['image_id']: r['file'] for r in recs}
sub = pd.read_csv(dirs['outputs'] / 'manifests' / 'wider_subset_v2.csv')
test_ids = sorted(sub[sub.split == 'test'].image_id)
assert len(test_ids) == 600
if PART == 'wsweep':
    ids = test_ids
    CONDS = [c for c in degrade.CONDITIONS if c.startswith('s4_')]
    ARMS = ('P3_codeformer_0.2', 'P3_codeformer_0.8')
    TAG = 'wider_test_wsweep'
else:
    ids = sorted(sorted(test_ids, key=lambda i: datasets.stable_seed('difface_subset_v1', i))[:150])
    CONDS = ['s4_blur']
    ARMS = ('P3_difface', 'P3o_difface')
    TAG = 'wider_test_difface'
missing = [i for i in ids if not (W['images'] / FILES[i]).exists()]
assert not missing, f'{len(missing)} images missing, e.g. {missing[:3]}'
man = pd.DataFrame({'image_id': ids, 'file': [FILES[i] for i in ids]})
OUTD = dirs['outputs'] / 'study_v1'
if PART == 'difface' and (OUTD / TAG / 's4_blur').exists():
    # lines saved before DECISIONS 10.7a (no 'reused' field) are moved aside, never mixed in
    old = [json.loads(l) for f in (OUTD / TAG / 's4_blur').glob('*.jsonl')
           for l in open(f) if l.strip().endswith('}')]
    if any('reused' not in r for r in old):
        aside = OUTD / f'{TAG}_before_10.7a_{time.strftime("%Y%m%d_%H%M")}'
        shutil.move(str(OUTD / TAG), str(aside))
        print(f'moved {len(old)} old DifFace lines aside to {aside.name} (not used)')
(OUTD / TAG).mkdir(parents=True, exist_ok=True)
man.to_csv(OUTD / TAG / 'images.csv', index=False)
print(PART, len(man), 'images x', len(CONDS), 'conditions; shard', SHARD, 'of', NUM_SHARDS)

colab.get_yolo5face()
DET = {n: detectors.build_detector(n, dirs['weights'], use_gpu=True)
       for n in ('retinaface_r50', 'scrfd_10g', 'yolo5face_m')}
if PART == 'wsweep':
    MODELS = {'codeformer': restore.FaceRestorer('codeformer', dirs['weights']),
              'zerodce': restore.ZeroDCE(dirs['weights'])}
else:
    from frcd.difface import DifFaceRestorer, DIFFACE_COMMIT
    REPO_DF = colab.get_difface()
    MODELS = {'difface': DifFaceRestorer(REPO_DF, dirs['weights'])}
META = {'commit': subprocess.run(['git', 'log', '-1', '--format=%H'], capture_output=True, text=True).stdout.strip(),
        'protocol': 'v1.1', 'part': PART, 'face_restorers_fp16': False,
        'detector_weights': {n: getattr(d, 'weights', None) for n, d in DET.items()},
        'gpu': torch.cuda.get_device_name(0)}
if PART == 'difface':
    META['difface_commit'] = DIFFACE_COMMIT
print('ready:', ARMS)
'''),
    code(r'''
# DifFace only: our wrapper must reproduce the official script on one of DifFace's own example faces
if PART == 'difface':
    wd = MODELS['difface'].weights
    for sub_dir, name in (('diffusion', 'iddpm_ffhq512_ema500000.pth'), ('estimator', 'swinir_restoration512_L1.pth')):
        dst = REPO_DF / 'weights' / sub_dir / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            dst.symlink_to(wd[name])
    face = sorted((REPO_DF / 'testdata' / 'cropped_faces').glob('*.png'))[0]
    chk_in, chk_out = Path('/content/difface_check_in'), Path('/content/difface_check_out')
    shutil.rmtree(chk_in, ignore_errors=True); shutil.rmtree(chk_out, ignore_errors=True)
    chk_in.mkdir(); shutil.copy(face, chk_in / face.name)
    r = subprocess.run([sys.executable, 'inference_difface.py', '-i', str(chk_in), '-o', str(chk_out),
                        '--task', 'restoration', '--eta', '0.5', '--aligned'], cwd=REPO_DF, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    official = cv2.imread(str(chk_out / 'restored_faces' / face.name))
    ours = MODELS['difface']([cv2.imread(str(face))], seed=None)[0]     # first call: same random state as the script
    psnr = cv2.PSNR(official, ours)
    print(f'DifFace check: wrapper vs official script PSNR = {psnr:.1f} dB (needs > 35)')
    assert psnr > 35, 'DifFace wrapper does not match the official script'
else:
    print('no check needed for this part')
'''),
    code(r'''
# Speed check (nothing is saved). wsweep: about 2 minutes. difface: one image, 5-20 minutes.
MINE = study.shard_ids(ids, SHARD, NUM_SHARDS)
mine = len(MINE)
n_left = sum(mine - study.count_done(OUTD, TAG, c, MINE) for c in CONDS)
cond0 = CONDS[0]
if PART == 'difface':
    # time = (number of candidate crops) x (seconds per crop). The candidates are the same as in
    # notebook 12 (same seeded degradation and detectors), so their counts come from its logs.
    L12 = study.read_condition(OUTD, 'wider_test', cond0)
    done = set(study.read_condition(OUTD, TAG, cond0))
    left = [i for i in MINE if i not in done]
    crops_of = {i: sum(L12[i]['n_cands'][d] for d in DET) for i in MINE}
    i0 = min(MINE, key=lambda i: abs(crops_of[i] - np.median(list(crops_of.values()))))   # a typical image
    img = cv2.imread(str(W['images'] / FILES[i0]))
    MODELS['difface']([np.zeros((512, 512, 3), np.uint8)])                              # warm-up: one crop
    t0 = time.time()
    o = run_image(img, cond0, i0, DET, MODELS, arms=ARMS, sync=torch.cuda.synchronize, gt=GT[i0])
    per = time.time() - t0
    n_crops = sum(len(v) for v in o['cands'].values())
    assert n_crops == crops_of[i0], 'candidates differ from notebook 12'
    rest_s = sum(v for k, v in o['ms'].items() if '|restore|' in k) / 1e3
    s_crop = rest_s / max(n_crops, 1)
    est_h = (sum(crops_of[i] for i in left) * s_crop + len(left) * (per - rest_s)) / 3600
    print(f'speed check: {s_crop:.2f} s per face crop; {len(left)} images left with '
          f'{sum(crops_of[i] for i in left)} crops (median {int(np.median([crops_of[i] for i in left]) if left else 0)} per image) '
          f'-> about {est_h:.1f} h, about {est_h * 2.73:.0f} units on L4')
    if est_h > MAX_HOURS and not ALLOW_LONG:
        raise RuntimeError(f'STOPPED before the real run: {est_h:.1f} h is above MAX_HOURS = {MAX_HOURS}. '
                         'Now use Runtime -> Disconnect and delete runtime.')
else:
    i0 = man.image_id.iloc[0]
    img = cv2.imread(str(W['images'] / man.file.iloc[0]))
    _ = run_image(img, cond0, i0, DET, MODELS, arms=ARMS, gt=GT[i0])      # warm-up, not timed
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    _ = run_image(img, cond0, i0, DET, MODELS, arms=ARMS, sync=torch.cuda.synchronize, gt=GT[i0])
    per = time.time() - t0
    print(f'speed check: {per:.1f} s per image; {n_left} image-conditions left -> about {n_left * per / 3600:.1f} h '
          f'for this shard (rough); GPU memory peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
'''),
    code(r'''
# The real run. When it ends it prints a summary, saves the progress table and disconnects.
t_run = time.time()
status, counts = 'finished', {}
try:
    for attempt in (1, 2):     # pass 2 only redoes images whose saved line was lost (rare, Drive hiccups)
        counts = study.run_shard(man, W['images'], OUTD, TAG, CONDS, DET, MODELS, ARMS,
                                 SHARD, NUM_SHARDS, 'own', False, torch.cuda.synchronize, tqdm,
                                 HOURS * 3600 - (time.time() - t_run), gt=GT, meta=META)
        if counts.get('stopped_early'):
            status = 'STOPPED at the time limit: run all again to continue'
            break
        missing = sum(mine - study.count_done(OUTD, TAG, c, MINE) for c in CONDS)
        if not missing:
            break
        print(f'pass {attempt}: {missing} image-conditions not saved; redoing them')
except Exception:
    status = 'ERROR: see the text below'
    traceback.print_exc()
prog = study.progress_table(OUTD, TAG, CONDS, len(man))
prog.to_csv(OUTD / TAG / f'progress_shard{SHARD}of{NUM_SHARDS}.csv', index=False)
print('=' * 70)
print('STATUS:', status, '| part:', PART)
print(f'this session: {(time.time() - t_run) / 3600:.1f} h; images skipped because of an error: {counts.get("errors", 0)}')
display(prog)
print('done:', int(prog.done.sum()), 'of', int(prog.of.sum()), 'image-conditions')
print('=' * 70)
if PART == 'difface':
    MODELS['difface'].close()
if AUTO_DISCONNECT:
    from google.colab import drive, runtime
    drive.flush_and_unmount()   # finish writing every file to Drive before the runtime goes away
    runtime.unassign()
'''),
]

# --------------------------------------------------------------------------- 16
NB["16_analysis_val.ipynb"] = [
    md('''
# 16 — Analysis of the WIDER validation runs (no GPU needed)

Reads the notebook 12 logs of the **200 WIDER validation images** only (never test) and:
1. checks the logs are complete (14 conditions x 200 images, every arm and detector);
2. computes AP50 (overall and by face size), AP75, recall and false positives at the fixed
   operating threshold (DECISIONS 10.5), and the hallucination rate;
3. fixes the operating threshold of each detector (1.0 false positive per image for P1);
4. fits the H7 restore-or-not rules (DECISIONS 10.1) and shows how they do on validation
   (in-sample, so only a sanity check; the real H7 test is on the test images later).

**How to run:** Runtime type **CPU** is enough (no GPU units used). If Colab says
"too many sessions", run it after notebook 13 has finished. **Run all.** About 20-40 minutes.
Check: the last two cells.
'''),
    BOOT,
    code(r'''
# Packages: only this repository (Colab already has numpy, pandas, OpenCV, scikit-learn)
!pip install -q -e . --no-deps
'''),
    code(r'''
import json, time, numpy as np, pandas as pd
from pathlib import Path
from frcd import analysis as A, colab, datasets, degrade, study, wider_official
from frcd import evaluate as E

TAG = 'wider_val'                      # validation only
assert TAG.endswith('_val')
dirs = colab.drive_dirs()
OUTD = dirs['outputs'] / 'study_v1'
OUTA = dirs['outputs'] / 'analysis_v1' / 'val'
OUTA.mkdir(parents=True, exist_ok=True)

base = colab.extract_local(dirs['datasets'] / 'wider_face' / 'wider_face_split.zip', 'wider_val')
recs_gt = datasets.load_wider_annotations(base / 'wider_face_split' / 'wider_face_val_bbx_gt.txt')
gt_off = wider_official.load_gt(wider_official.download_gt(dirs['datasets'] / 'wider_face' / 'eval_gt'))
print(datasets.apply_wider_keep(recs_gt, gt_off, 'hard'))
GT = {r['image_id']: (r['boxes'], r['ignore']) for r in recs_gt}
sub = pd.read_csv(dirs['outputs'] / 'manifests' / 'wider_subset_v2.csv')
IDS = sorted(sub[sub.split == 'val'].image_id)
assert len(IDS) == 200
print('validation images:', len(IDS), '| scored faces:', sum(int((~GT[i][1]).sum()) for i in IDS))
'''),
    code(r'''
# 1-2. Completeness check and AP tables, condition by condition (about 1-2 min per condition)
t0 = time.time()
tables, keep_all, cand_all, problems = [], {}, [], []
p1_pool = {}
for cond in degrade.CONDITIONS:
    recs = study.read_condition(OUTD, TAG, cond)
    missing = sorted(set(IDS) - set(recs))
    extra = sorted(set(recs) - set(IDS))
    keys = A.keys_of(recs)
    short = [i for i in IDS if i in recs and set(recs[i]['dets']) != set(keys)]
    if missing or extra or short:
        problems.append((cond, len(missing), len(extra), len(short)))
    recs = {i: recs[i] for i in IDS if i in recs}
    t, keep = A.condition_table(recs, GT, cond)
    tables.append(t)
    keep_all[cond] = keep
    for k, r in keep.items():
        arm, det = A.split_key(k)
        if arm == 'P1':
            p1_pool.setdefault(det, []).extend(r)
    cand_all.append(A.candidate_table(recs, GT, cond))
    print(f'{cond:12s} images {len(recs)}  keys {len(keys)}  candidates {len(cand_all[-1])}  ({time.time() - t0:.0f} s)')
    del recs
assert not problems, f'INCOMPLETE LOGS (cond, missing, extra, incomplete): {problems}'
AP = pd.concat(tables, ignore_index=True)
CAND = pd.concat(cand_all, ignore_index=True)
print('logs complete: 14 conditions x 200 images, every record has all', len(keys), 'or more keys')
'''),
    code(r'''
# 3. Operating threshold per detector (DECISIONS 10.5) and operating points, hallucination rate
TAUS = A.operating_thresholds(p1_pool)
print('operating thresholds (1.0 FP/image for P1 on val):', {k: round(v, 4) for k, v in TAUS.items()})
OP = pd.concat([A.operating_table(keep_all[c], c, TAUS) for c in degrade.CONDITIONS], ignore_index=True)
HAL = A.hallucination_table(CAND, TAUS)
A.save_json({'fppi_budget': A.FPPI_BUDGET, 'taus': TAUS, 'from': 'WIDER val P1, 14 conditions'}, OUTA / 'operating_thresholds_v1.json')
AP.merge(OP, on=['cond', 'arm', 'det']).to_csv(OUTA / 'metrics_val.csv', index=False)
HAL.to_csv(OUTA / 'hallucination_val.csv', index=False)
CAND.to_csv(OUTA / 'h7_candidates_val.csv.gz', index=False)
print('saved metrics_val.csv, hallucination_val.csv, h7_candidates_val.csv.gz')
'''),
    code(r'''
# 4. Fit the H7 rules (DECISIONS 10.1) on validation and save them
RULES = A.fit_rules(CAND)
A.save_json(RULES, OUTA / 'h7_rules_v1.json')
for k, e in RULES['rules'].items():
    if 'constant' in e:
        print(f'{k:28s} n={e["n"]:6d}  constant rule: restore={e["constant"]}')
    else:
        print(f'{k:28s} n={e["n"]:6d}  helped={e["n_pos"] / e["n"]:.2f}  logistic coef (log h, s_U, blur) =',
              np.round(e['logistic']['coef'], 2))
'''),
    code(r'''
# 5. H7 on validation (in-sample): AP50, recall at tau and hallucination rate of the rules vs P1, P3, P3o
rows = []
t0 = time.time()
for cond in degrade.CONDITIONS:
    recs = {i: r for i, r in study.read_condition(OUTD, TAG, cond).items() if i in GT}
    ids = sorted(recs)
    for det in TAUS:
        for p3, name in A.RESTORERS.items():
            row = {'cond': cond, 'det': det, 'restorer': name}
            for arm in ('P1', p3, p3.replace('P3_', 'P3o_')):
                r = keep_all[cond][f'{arm}|{det}']
                op = E.operating_point(r, TAUS[det])
                tag = {'P1': 'never', p3: 'always'}.get(arm, 'oracle')
                row[f'ap50_{tag}'], row[f'recall_{tag}'], row[f'fppi_{tag}'] = E.average_precision(r), op['recall'], op['fp_per_image']
            for kind in ('logistic', 'tree', 'all', 'oracle'):     # 'all'/'oracle': checks of the fusion step
                fused = A.gated_dets(recs, cond, RULES, p3, det, kind, gts=GT)
                r = A.image_records(recs, GT, ids, None, dets_override=fused)
                op = E.operating_point(r, TAUS[det])
                kn = 'fusedoracle' if kind == 'oracle' else kind
                row[f'ap50_{kn}'], row[f'recall_{kn}'], row[f'fppi_{kn}'] = E.average_precision(r), op['recall'], op['fp_per_image']
            rows.append(row)
    print(f'{cond:12s} done ({time.time() - t0:.0f} s)')
    del recs
H7V = pd.DataFrame(rows)
H7V.to_csv(OUTA / 'h7_val_insample.csv', index=False)
'''),
    code(r'''
# SUMMARY
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
arms = ['P0', 'P1', 'P2', 'P3_gfpgan', 'P3_codeformer_0.5', 'P3o_gfpgan', 'P3o_codeformer_0.5']
for det in TAUS:
    t = AP[(AP.det == det) & AP.arm.isin(arms)].pivot(index='cond', columns='arm', values='ap50')[arms]
    print(f'\nAP50 on WIDER val, {det}'); display(t.loc[degrade.CONDITIONS].round(3))
s = H7V.groupby(['det', 'restorer'])[[c for c in H7V.columns if c.startswith(('recall_', 'ap50_'))]].mean()
print('\nH7 on validation (in-sample; mean over the 14 conditions)'); display(s.round(3))
chk = pd.DataFrame({'P3 vs fusion with g=1 (AP50)': (H7V.ap50_always - H7V.ap50_all).abs().describe()[['mean', 'max']],
                    'P3o vs fusion with true faces (AP50)': (H7V.ap50_oracle - H7V.ap50_fusedoracle).abs().describe()[['mean', 'max']]})
print('\nFusion check: how close detection-level fusion is to really restoring (small = good)'); display(chk.round(4))
h = HAL[HAL.pre == ''].groupby(['arm', 'det']).H.mean().unstack()
print('\nHallucination rate H (mean over conditions)'); display(h.round(3))
print('\nfiles in', OUTA, ':', sorted(p.name for p in OUTA.iterdir()))
'''),
]

# --------------------------------------------------------------------------- 16b
NB["16b_analysis_test.ipynb"] = [
    md('''
# 16b — Analysis of the test runs (no GPU needed): the results for the paper

Follows the plan fixed in DECISIONS 10.8 (written before any test metric was computed), with the
operating thresholds and H7 rules frozen from validation (10.6). Reads the logs of notebooks 12
(WIDER test), 13 (DARK FACE and ChokePoint test) and, if present, 14 (CodeFormer w sweep, DifFace)
and 20 (off-the-shelf P4 and ChokePoint x4: robustness checks added after the main analysis, 10.9 A/B).

Computes: AP50 (overall and by face size), AP75, recall / precision / false positives at the
operating thresholds, the hallucination rate, timing, and paired bootstrap comparisons
(1,000 resamples, 95% CIs, Holm within each family) for H1-H5 and H7.

**How to run:** Runtime type **CPU + High-RAM** (no GPU units). **Run all.** About 30-60 minutes.
Sections whose logs do not exist yet are skipped and say so; run the notebook again later to fill them.
Check the SUMMARY cell. All tables are saved in Drive `outputs/analysis_v1/test`.
'''),
    BOOT,
    code(r'''
!pip install -q -e . --no-deps
'''),
    code(r'''
import json, hashlib, time, zipfile, numpy as np, pandas as pd
from pathlib import Path
from frcd import analysis as A, colab, datasets, degrade, evaluate as E, stats as S, study, wider_official
from frcd import testanalysis as T, chokepoint as cp

N_BOOT = 1000
dirs = colab.drive_dirs()
OUTD = dirs['outputs'] / 'study_v1'
OUTT = dirs['outputs'] / 'analysis_v1' / 'test'
OUTT.mkdir(parents=True, exist_ok=True)
TAU_FILE = 'configs/frozen/operating_thresholds_v1.json'
assert hashlib.sha256(open(TAU_FILE, 'rb').read()).hexdigest() == '8db566671545f8c526e221f8f9d9a1953d9b721634a0292d0de744bb480d3bac'
TAUS = json.load(open(TAU_FILE))['taus']
print('frozen operating thresholds:', TAUS)

base = colab.extract_local(dirs['datasets'] / 'wider_face' / 'wider_face_split.zip', 'wider_val')
recs_gt = datasets.load_wider_annotations(base / 'wider_face_split' / 'wider_face_val_bbx_gt.txt')
gt_off = wider_official.load_gt(wider_official.download_gt(dirs['datasets'] / 'wider_face' / 'eval_gt'))
print(datasets.apply_wider_keep(recs_gt, gt_off, 'hard'))
GT = {r['image_id']: (r['boxes'], r['ignore']) for r in recs_gt}
sub = pd.read_csv(dirs['outputs'] / 'manifests' / 'wider_subset_v2.csv')
IDS = sorted(sub[sub.split == 'test'].image_id)
assert len(IDS) == 600
W = S.resample_weights(len(IDS), N_BOOT)
print('WIDER test images:', len(IDS), '| scored faces:', sum(int((~GT[i][1]).sum()) for i in IDS))
'''),
    code(r'''
# 1. WIDER test: completeness, records, point metrics, bootstrap caches, candidates, timing (about 20-40 min)
t0 = time.time()
need = [f'{a}|{d}' for a in T.CORE for d in T.DETS]
POINT, CACHE, RECS_ALL, CAND, TIMING = [], {}, {}, [], []
for cond in degrade.CONDITIONS:
    recs = study.read_condition(OUTD, 'wider_test', cond)
    miss = [i for i in IDS if i not in recs]
    assert not miss, f'{cond}: {len(miss)} test images missing in the logs'
    recs = {i: recs[i] for i in IDS}
    bad = [i for i in IDS if not set(need) <= set(recs[i]['dets'])]
    assert not bad, f'{cond}: {len(bad)} records miss some pipelines'
    keys = A.keys_of(recs)
    R = T.condition_records(recs, GT, IDS, cond, keys)
    POINT.append(T.point_table(R, cond, TAUS))
    CACHE[cond] = T.boot_cache({k: v for k, v in R.items() if k[0] in need}, W)
    RECS_ALL[cond] = {k: v for k, v in R.items() if k[1] == 'all'}
    CAND.append(A.candidate_table(recs, GT, cond))
    TIMING.append(T.timing_table(recs, cond))
    print(f'{cond:12s} keys {len(keys)}  ({time.time() - t0:.0f} s)')
    del recs, R
POINT = pd.concat(POINT, ignore_index=True); CAND = pd.concat(CAND, ignore_index=True); TIMING = pd.concat(TIMING, ignore_index=True)
POINT.to_csv(OUTT / 'wider_test_metrics.csv', index=False)
TIMING.to_csv(OUTT / 'timing_ms.csv', index=False)
print('logs complete: 14 conditions x 600 images, all 9 pipelines x 3 detectors')
'''),
    code(r'''
# 2. Comparisons with CIs and Holm: H1 (vs P0), size vs detail (vs P1), size alone (P1 vs P0), H3 (by face size)
rows = []
for cond in degrade.CONDITIONS:
    c = CACHE[cond]
    rows += T.comparisons(c, cond, [('P0', a) for a in T.R_ARMS], family='H1')
    rows += T.comparisons(c, cond, [('P1', a) for a in T.R_ARMS + ('P3o_gfpgan', 'P3o_codeformer_0.5', 'P3g_gfpgan', 'P3g_codeformer_0.5')], family='D')
    rows += T.comparisons(c, cond, [('P0', 'P1')], family='size')
    rows += T.comparisons(c, cond, [('P0', a) for a in T.R_ARMS] + [('P1', a) for a in T.R_ARMS], parts=T.BINS, family='H3')
CMP = T.add_holm(pd.DataFrame(rows))
CMP.to_csv(OUTT / 'wider_test_comparisons.csv', index=False)
H1 = T.h1_verdict(CMP[(CMP.family == 'H1') & (CMP.part == 'all')])
H2 = T.h2_table(CACHE); H4 = T.h4_table(CACHE)
HAL = T.per_image_hallucination(CAND, IDS, TAUS)
H5 = T.h5_table(HAL, W, RECS_ALL, TAUS); H7 = T.h7_table(RECS_ALL, HAL, W, TAUS)
for name, df in (('h1', H1), ('h2', H2), ('h4', H4), ('h5', H5), ('h7', H7)):
    df.to_csv(OUTT / f'{name}.csv', index=False)
print('saved comparisons, h1, h2, h4, h5, h7')
'''),
    code(r'''
# 3. Notebook 14 parts, if their logs exist: CodeFormer w sweep (H5 trend) and DifFace
WS = None
if (OUTD / 'wider_test_wsweep').exists():
    cw, rows, pts = [], [], []
    for cond in [c for c in degrade.CONDITIONS if c.startswith('s4_')]:
        recs = study.read_condition(OUTD, 'wider_test_wsweep', cond)
        if set(IDS) - set(recs):
            print(f'w sweep {cond}: incomplete ({len(recs)} of 600), skipped'); continue
        recs = {i: recs[i] for i in IDS}
        R = T.condition_records(recs, GT, IDS, cond, A.keys_of(recs), bins=())
        pts.append(T.point_table(R, cond, TAUS))
        c = T.boot_cache(R, W)
        rows += T.comparisons(c, cond, [('P1', 'P3_codeformer_0.2'), ('P1', 'P3_codeformer_0.8')], family='wsweep')
        cw.append(A.candidate_table(recs, GT, cond))
    if cw:
        HALW = {**HAL, **T.per_image_hallucination(pd.concat(cw, ignore_index=True), IDS, TAUS)}
        WS = T.h5_trend(HALW, W)
        WS.to_csv(OUTT / 'h5_wsweep_trend.csv', index=False)
        pd.concat(pts).to_csv(OUTT / 'wsweep_metrics.csv', index=False)
        pd.DataFrame(rows).to_csv(OUTT / 'wsweep_comparisons.csv', index=False)
        print('w sweep done')
else:
    print('w sweep logs not found yet (notebook 14, PART = wsweep): skipped')
DFC = DFH = None
if (OUTD / 'wider_test_difface').exists():
    ids150 = sorted(pd.read_csv(OUTD / 'wider_test_difface' / 'images.csv').image_id)
    recs = study.read_condition(OUTD, 'wider_test_difface', 's4_blur')
    if len(set(ids150) & set(recs)) == 150:
        main = study.read_condition(OUTD, 'wider_test', 's4_blur')
        merged = {i: {**main[i], 'dets': {**main[i]['dets'], **recs[i]['dets']}} for i in ids150}
        W150 = S.resample_weights(150, N_BOOT)
        R = T.condition_records(merged, GT, ids150, 's4_blur', A.keys_of(merged), bins=())
        c = T.boot_cache(R, W150)
        DFC = pd.DataFrame(T.comparisons(c, 's4_blur', [('P1', a) for a in ('P3_difface', 'P3o_difface', 'P3_gfpgan', 'P3_codeformer_0.5', 'P2')], family='difface'))
        T.point_table(R, 's4_blur', TAUS).to_csv(OUTT / 'difface_metrics.csv', index=False)
        DFC.to_csv(OUTT / 'difface_comparisons.csv', index=False)
        # invented faces on the same 150 images: share of background candidates turned into 'faces'
        hal150 = T.per_image_hallucination(A.candidate_table(merged, GT, 's4_blur', arms=('P3_difface', 'P3_gfpgan', 'P3_codeformer_0.5')), ids150, TAUS)
        DFH = pd.DataFrame([{'arm': k[2], 'det': k[3], 'H': h.sum() / max(n.sum(), 1), 'bg_cands': int(n.sum())}
                            for k, (h, n) in hal150.items() if k[1] == ''])
        DFH.to_csv(OUTT / 'difface_hallucination.csv', index=False)
        print('DifFace done (150 images)')
    else:
        print('DifFace logs incomplete: skipped')
else:
    print('DifFace logs not found yet (notebook 14, PART = difface): skipped')
'''),
    code(r'''
# 4. Real data (notebook 13 test logs): DARK FACE and ChokePoint, descriptive with CIs
REAL = []
A_ = dirs['outputs'] / 'chokepoint_annot'
jobs = []
if (OUTD / 'chokepoint_test').exists():
    FIN = Path('/content/final_v1_labels')
    if not FIN.exists():
        with zipfile.ZipFile(A_ / 'final_v1' / 'labels_final_v1.zip') as z:
            z.extractall(FIN)
    gtc = pd.read_csv(A_ / 'final_v1' / 'gt_final_v1.csv')
    CGT = {r['image_id']: (r['boxes'], r['ignore']) for r in cp.load_reviewed(FIN, gtc)}
    jobs.append(('chokepoint_test', 'real_s2', sorted(gtc[gtc.split == 'test'].image.str[:-4]), CGT, ()))
if (OUTD / 'darkface_test').exists():
    DF = colab.darkface_local()
    DGT = {r['image_id']: (r['boxes'], r['ignore']) for r in datasets.load_darkface(DF['images'], DF['labels'])}
    dsub = pd.read_csv(dirs['outputs'] / 'manifests' / 'darkface_subset_v1.csv')
    jobs.append(('darkface_test', 'real_lowlight_s2', sorted(dsub[dsub.split == 'test'].image_id), DGT, T.BINS))
RPOINT, RCMP = [], []
for tag, cond, ids, gt, bins in jobs:
    recs = study.read_condition(OUTD, tag, cond)
    if set(ids) - set(recs):
        print(f'{tag}: incomplete ({len(set(ids) & set(recs))} of {len(ids)}), skipped'); continue
    recs = {i: recs[i] for i in ids}
    Wr = S.resample_weights(len(ids), N_BOOT)
    R = T.condition_records(recs, gt, ids, cond, A.keys_of(recs), bins=bins)
    RPOINT.append(T.point_table(R, cond, TAUS).assign(data=tag))
    c = T.boot_cache(R, Wr, parts=('all',) + bins)
    pairs = [('P0', a) for a in ('P1',) + T.R_ARMS] + [('P1', a) for a in T.R_ARMS + ('P3o_gfpgan', 'P3o_codeformer_0.5', 'P3g_gfpgan', 'P3g_codeformer_0.5')]
    if 'lowlight' in cond:
        pairs += [(a, 'LL_' + a) for a in T.CORE] + [('P1', 'LL_' + a) for a in ('P1',) + T.R_ARMS]
    RCMP += [dict(r, data=tag) for r in T.comparisons(c, cond, pairs, parts=('all',) + bins, family='real')]
    print(f'{tag}: {len(ids)} images done')
if RPOINT:
    pd.concat(RPOINT).to_csv(OUTT / 'real_test_metrics.csv', index=False)
    pd.DataFrame(RCMP).to_csv(OUTT / 'real_test_comparisons.csv', index=False)
else:
    print('no real-data test logs yet (notebook 13)')
'''),
    code(r'''
# 5. Notebook 20 (robustness checks added after the main analysis, DECISIONS 10.9 A/B), if its logs exist:
#    off-the-shelf whole-image restoration (P4) on WIDER and real data, and ChokePoint shrunk x4
P4A = ('P4_gfpgan', 'P4_codeformer')
P4PT, P4CMP, P4F, RP4PT, RP4CMP, X4PT, X4CMP = [], [], [], [], [], [], []
def merge_p4(main, extra, ids):
    return {i: {**main[i], 'dets': {**main[i]['dets'], **{k: v for k, v in extra[i]['dets'].items()
                                                          if k.split('|')[0].replace('LL_', '') in P4A}}} for i in ids}
def p4_pairs(cond):
    pr = [('P1', a) for a in P4A] + [('P2', a) for a in P4A]
    return pr + ([('LL_P1', 'LL_' + a) for a in P4A] if 'lowlight' in cond else [])
if (OUTD / 'wider_test_p4').exists():
    for cond in degrade.CONDITIONS:
        rp = study.read_condition(OUTD, 'wider_test_p4', cond)
        if set(IDS) - set(rp):
            print(f'P4 {cond}: incomplete, skipped'); continue
        merged = merge_p4(study.read_condition(OUTD, 'wider_test', cond), rp, IDS)
        keep = {'P1', 'P2', 'LL_P1', 'LL_P2'} | set(P4A) | {'LL_' + a for a in P4A}
        R = T.condition_records(merged, GT, IDS, cond, [k for k in A.keys_of(merged) if k.split('|')[0] in keep], bins=())
        P4PT.append(T.point_table(R, cond, TAUS))
        P4CMP += T.comparisons(T.boot_cache(R, W), cond, p4_pairs(cond), family='P4')
        P4F += [{'cond': cond, 'arm': k, 'faces': v} for i in IDS for k, v in rp[i].get('p4_faces', {}).items()]
        del rp, merged, R
    if P4PT:
        P4PT = pd.concat(P4PT, ignore_index=True); P4PT.to_csv(OUTT / 'p4_wider_metrics.csv', index=False)
        P4CMP = T.add_holm(pd.DataFrame(P4CMP)); P4CMP.to_csv(OUTT / 'p4_wider_comparisons.csv', index=False)
        P4F = pd.DataFrame(P4F); P4F.to_csv(OUTT / 'p4_faces_restored.csv', index=False)
        print('P4 on WIDER done')
else:
    print('notebook 20 logs not found yet: P4 skipped')
for tag, cond, ids, gt, bins in jobs:
    if not (OUTD / f'{tag}_p4').exists():
        continue
    rp = study.read_condition(OUTD, f'{tag}_p4', cond)
    main = study.read_condition(OUTD, tag, cond)
    if set(ids) - set(rp) or set(ids) - set(main):
        print(f'{tag}_p4: incomplete, skipped'); continue
    merged = merge_p4(main, rp, ids)
    Wr = S.resample_weights(len(ids), N_BOOT)
    R = T.condition_records(merged, gt, ids, cond, A.keys_of(merged), bins=())
    RP4PT.append(T.point_table(R, cond, TAUS).assign(data=tag))
    RP4CMP += [dict(r, data=tag) for r in T.comparisons(T.boot_cache(R, Wr), cond, p4_pairs(cond), family='P4_real')]
    print(f'{tag}_p4: done')
if RP4PT:
    RP4PT = pd.concat(RP4PT); RP4PT.to_csv(OUTT / 'p4_real_metrics.csv', index=False)
    RP4CMP = pd.DataFrame(RP4CMP); RP4CMP.to_csv(OUTT / 'p4_real_comparisons.csv', index=False)
if (OUTD / 'chokepoint_test_x4').exists() and jobs and jobs[0][0] == 'chokepoint_test':
    _, _, cids_, cgt_, _ = jobs[0]
    rx = study.read_condition(OUTD, 'chokepoint_test_x4', 'real_down4_s4')
    if set(cids_) - set(rx):
        print('ChokePoint x4: incomplete, skipped')
    else:
        rx = {i: rx[i] for i in cids_}
        Wr = S.resample_weights(len(cids_), N_BOOT)
        R = T.condition_records(rx, cgt_, cids_, 'real_down4_s4', A.keys_of(rx), bins=())
        X4PT = T.point_table(R, 'real_down4_s4', TAUS); X4PT.to_csv(OUTT / 'chokepoint_x4_metrics.csv', index=False)
        pairs = [('P0', 'P1')] + [('P1', a) for a in T.R_ARMS + ('P3o_gfpgan', 'P3o_codeformer_0.5', 'P3g_gfpgan', 'P3g_codeformer_0.5') + P4A]
        X4CMP = T.add_holm(pd.DataFrame(T.comparisons(T.boot_cache(R, Wr), 'real_down4_s4', pairs, family='x4')))
        X4CMP.to_csv(OUTT / 'chokepoint_x4_comparisons.csv', index=False)
        print('ChokePoint x4 done')
'''),
    code(r'''
# SUMMARY
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
arms = list(T.CORE)
for det in T.DETS:
    t = POINT[(POINT.det == det) & POINT.arm.isin(arms)].pivot(index='cond', columns='arm', values='ap50')[arms]
    print(f'\nAP50, WIDER test, {det}'); display(t.loc[degrade.CONDITIONS].round(3))
d = CMP[(CMP.family == 'D') & (CMP.part == 'all') & CMP.arm.isin(T.R_ARMS)]
print('\nWhat the restorer adds beyond bicubic (ΔAP50 vs P1): verdict counts over 14 conditions')
display(d.groupby(['det', 'arm']).verdict.value_counts().unstack(fill_value=0))
print('\nH1: conditions where the arm helps (Holm, beyond ±0.01) vs P0'); display(H1)
print('\nH2: P1 captures most of the learned-SR gain (applicable cells only)')
display(H2.groupby('det').agg(applicable=('applicable', 'sum'), p1_captures_most=('p1_captures_most', 'sum')))
print('\nH4: restoration helps less under compression/low light'); display(H4.round(3))
print('\nH5: hallucination rate H, mean over conditions'); display(H5[H5.pre == 'none'].groupby(['arm', 'det']).H.mean().unstack().round(3))
if WS is not None:
    print('\nH5 trend in CodeFormer w (cells with H(0.2) > H(0.5) > H(0.8), both CIs > 0)'); display(WS.groupby('det').monotonic.agg(['sum', 'size']))
print('\nH7: applicable cells and how many support the gated rule')
display(H7.groupby(['restorer', 'det']).agg(cells=('cond', 'size'), applicable=('applicable', 'sum'),
                                            supported=('supported', lambda x: int(np.nansum(x.astype(float))))))
if RPOINT:
    rp = pd.concat(RPOINT)
    print('\nReal data AP50'); display(rp[rp.arm.isin(arms + ['LL_' + a for a in arms])].pivot_table(index=['data', 'arm'], columns='det', values='ap50').round(3))
if DFC is not None:
    print('\nDifFace (150 images, s4_blur): ΔAP50 vs P1'); display(DFC[['det', 'arm', 'diff', 'lo', 'hi', 'verdict']].round(3))
    print('\nInvented faces H on the same 150 images (s4_blur)'); display(DFH.pivot(index='arm', columns='det', values='H').round(3))
if len(P4PT):
    print('\nP4 off-the-shelf on WIDER: mean AP50 over 14 conditions (with P1, P2)')
    display(P4PT[P4PT.arm.isin(['P1', 'P2', *P4A])].pivot_table(index='arm', columns='det', values='ap50').round(3))
    c = P4CMP[(P4CMP.part == 'all') & (P4CMP.ref == 'P1')]
    print('P4 vs P1: verdict counts over 14 conditions'); display(c.groupby(['det', 'arm']).verdict.value_counts().unstack(fill_value=0))
    print('faces restored by P4 per image (mean):'); display(P4F.groupby('arm').faces.mean().round(2))
if len(RP4PT):
    print('\nP4 on real data AP50'); display(RP4PT.pivot_table(index=['data', 'arm'], columns='det', values='ap50').round(3))
if len(X4PT):
    print('\nChokePoint x4 AP50'); display(X4PT.pivot_table(index='arm', columns='det', values='ap50').round(3))
    print('ChokePoint x4: ΔAP50 vs P1 (P1 vs P0 in the first rows)'); display(X4CMP[['det', 'ref', 'arm', 'diff', 'lo', 'hi', 'verdict']].round(3))
print('\nfiles in', OUTT, ':', sorted(p.name for p in OUTT.iterdir()))
'''),
]

# --------------------------------------------------------------------------- 09
NB["09_pilot.ipynb"] = [
    md("""
# 09 — Pilot: all pipelines on 48 validation images (GPU)

Purpose (DECISIONS v0.4 → v1.0): measure the real cost per image, check every pipeline
end to end, find conditions where all pipelines fail (floor effects), and compare the two
P3 candidate modes before the protocol is frozen. **Validation images only** — the 600
test images are not touched.

- 48 images of the `wider_subset_v2` val split (12 per face-size bin, seed 2026)
- all 14 conditions; arms P0, P1, P2, P3-GFPGAN, P3-CodeFormer (w=0.5); LL (Zero-DCE)
  on the low-light conditions
- P3 candidates: union of both detectors (score ≥ 0.05, max 100); extra comparison with
  "own" candidates on `s4_blur` and `s4_compound`
- fp16 check for the face restorers on 6 images

Resumable: if Colab disconnects, run all again. Expected 40–70 min on a T4.
Outputs on Drive `outputs/pilot/`.
"""),
    BOOT, INSTALL,
    code(r'''
import json, time, cv2, numpy as np, pandas as pd, torch
from tqdm.auto import tqdm
from frcd import colab, datasets, degrade, detectors, evaluate, pipeline, restore, runlog, wider_official

assert torch.cuda.is_available(), 'This notebook needs a GPU runtime (T4).'
dirs = colab.drive_dirs()
W = colab.wider_local()
recs = datasets.load_wider_annotations(W['gt_txt'])
gt_off = wider_official.load_gt(wider_official.download_gt(dirs['datasets'] / 'wider_face' / 'eval_gt'))
print(datasets.apply_wider_keep(recs, gt_off, 'hard'))
GT = {r['image_id']: r for r in recs}
sub = pd.read_csv(dirs['outputs'] / 'manifests' / 'wider_subset_v2.csv')
OUT = dirs['outputs'] / 'pilot'; OUT.mkdir(parents=True, exist_ok=True)
pm = OUT / 'pilot_images.csv'
if pm.exists():
    pick = pd.read_csv(pm)
else:
    pick = (sub[sub.split == 'val'].groupby('bin', group_keys=False)
            .apply(lambda g: g.sample(12, random_state=2026)).reset_index(drop=True))
    pick.to_csv(pm, index=False)
print(pick.groupby('bin').size().to_dict(), 'faces:', int(pick.n_faces.sum()))

sync = torch.cuda.synchronize
DET = {n: detectors.build_detector(n, dirs['weights'], use_gpu=True) for n in ('retinaface_r50', 'scrfd_10g')}
print({n: getattr(d, 'providers', 'torch') for n, d in DET.items()})
MODELS = {'esr2': restore.RealESRGAN(2, dirs['weights']), 'esr4': restore.RealESRGAN(4, dirs['weights']),
          'gfpgan': restore.FaceRestorer('gfpgan', dirs['weights']),
          'codeformer': restore.FaceRestorer('codeformer', dirs['weights']),
          'zerodce': restore.ZeroDCE(dirs['weights'])}
'''),
    code(r'''
# Run the pilot (resumable)
ARMS = ('P0', 'P1', 'P2', 'P3_gfpgan', 'P3_codeformer_0.5')
def run_block(conds, mode, arms, tag):
    for cond in conds:
        log = OUT / tag / f'{cond}.jsonl'
        done = runlog.done_ids(log)
        extra = ('LL_P0', 'LL_P1') if 'lowlight' in cond and mode == 'union' else ()
        for r in tqdm([r for r in pick.itertuples() if r.image_id not in done], desc=f'{tag} {cond}'):
            img = cv2.imread(str(W['images'] / r.file))
            o = pipeline.run_image(img, cond, r.image_id, DET, MODELS, arms=arms + extra,
                                   cand_mode=mode, sync=sync)
            runlog.append(log, {'image_id': r.image_id, 'params': o['params'], 'ms': o['ms'],
                                'n_cands': {k: len(v) for k, v in o['cands'].items()},
                                'cands': {k: v for k, v in o['cands'].items()},
                                'dets': {f'{a}|{d}': v for (a, d), v in o['dets'].items()}})
t0 = time.time()
run_block(degrade.CONDITIONS, 'union', ARMS, 'union')
run_block(['s4_blur', 's4_compound'], 'own', ('P1', 'P3_gfpgan'), 'own')
print(f'done in {(time.time() - t0) / 60:.1f} min; peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB')
'''),
    code(r'''
# fp16 check for the face restorers (speed and output difference) on 6 images, s4_blur
rows = []
for r in list(pick.itertuples())[:6]:
    img = cv2.imread(str(W['images'] / r.file))
    lr, _ = degrade.degrade(img, 's4_blur', r.image_id)
    p1 = cv2.resize(lr, (lr.shape[1] * 4, lr.shape[0] * 4), interpolation=cv2.INTER_CUBIC)
    c = [DET[n].detect(p1, 0.05) for n in DET]
    d, k = pipeline.merge_candidates(c, 0.05)
    for name in ('gfpgan', 'codeformer'):
        res = {}
        for fp16 in (False, True):
            sync(); t = time.perf_counter()
            res[fp16] = restore.restore_candidates(p1, k, MODELS[name], fp16=fp16)
            sync(); rows.append({'image': r.image_id, 'model': name, 'fp16': fp16, 'n': len(k),
                                 'ms': 1e3 * (time.perf_counter() - t)})
        rows[-1]['mean_abs_diff'] = float(np.abs(res[True].astype(int) - res[False]).mean())
fp = pd.DataFrame(rows); fp.to_csv(OUT / 'fp16_check.csv', index=False)
display(fp.groupby(['model', 'fp16']).agg(ms=('ms', 'median'), cands=('n', 'median'), diff=('mean_abs_diff', 'max')))
'''),
    code(r'''
# Results: AP50 per condition x pipeline x detector (48 val images), timing, candidates
gts = [GT[i] for i in pick.image_id]
rows, trows = [], []
for cond in degrade.CONDITIONS:
    s = int(cond[1])
    R = runlog.read(OUT / 'union' / f'{cond}.jsonl')
    keys = sorted({k for r in R for k in r['dets']})
    for k in keys:
        D = {r['image_id']: np.asarray(r['dets'][k], float).reshape(-1, 5) for r in R}
        e = evaluate.evaluate(D, gts, 0.5, size_scale=s)
        arm, det = k.split('|')
        row = {'cond': cond, 'arm': arm, 'det': det, 'AP50': e['all']['ap']}
        row |= {f'AP50 {b}': e[b]['ap'] for b in evaluate.SIZE_BINS}
        rows.append(row)
    for r in R:
        trows.append({'cond': cond, **{f'ms {k}': v for k, v in r['ms'].items()}, 'n_cands': r['n_cands'].get('union', 0)})
res = pd.DataFrame(rows); res.to_csv(OUT / 'pilot_ap50.csv', index=False)
tim = pd.DataFrame(trows); tim.to_csv(OUT / 'pilot_timing.csv', index=False)
for det in DET:
    print(f'\n=== AP50, {det} (48 val images) ===')
    display(res[res.det == det].pivot(index='cond', columns='arm', values='AP50').round(3))
floor = res.groupby('cond').AP50.max()
print('conditions where every pipeline has AP50 < 0.10:', floor[floor < 0.10].to_dict())
'''),
    code(r'''
# Cost per image (median over images, ms) and estimate for the full study
per_img = tim.drop(columns=['cond']).median().round(1)
print(per_img.to_string())
tot = tim.drop(columns=['n_cands']).groupby('cond').sum(numeric_only=True).sum(axis=1) / len(pick)
print('\nmean total seconds per image per condition (all arms, both detectors):')
print((tot / 1000).round(2).to_string())
full_h = (tot / 1000).sum() * 800 / 3600
print(f'\nestimate, WIDER 800 images x 14 conditions: {full_h:.1f} GPU hours (+ CodeFormer w sweep, DARK FACE, ChokePoint)')
print('candidates per image (union):', tim.n_cands.describe().round(1).to_dict())
# own vs union candidates, P3-GFPGAN AP50
for cond in ['s4_blur', 's4_compound']:
    Ro = runlog.read(OUT / 'own' / f'{cond}.jsonl'); Ru = runlog.read(OUT / 'union' / f'{cond}.jsonl')
    for det in DET:
        k = f'P3_gfpgan|{det}'
        ap = {m: evaluate.evaluate({r['image_id']: np.asarray(r['dets'][k], float).reshape(-1, 5) for r in RR},
                                   gts, 0.5, size_scale=4, bins=None)['all']['ap'] for m, RR in (('own', Ro), ('union', Ru))}
        print(cond, det, 'P3-GFPGAN AP50 own %.3f | union %.3f' % (ap['own'], ap['union']))
'''),
]

# --------------------------------------------------------------------------- 18a
NB["18a_e2_train_data.ipynb"] = [
    md('''
# 18a — E2 training data: degraded WIDER FACE *train* images (CPU, no GPU units)

DECISIONS 10.9 E. Each of the 12,880 WIDER FACE **train** images (never our val/test) stays clean
(15%) or gets one of the 14 study conditions, chosen by a fixed seed per image. The degraded image
is stored losslessly (PNG) on Drive in 26 shards; the detector later sees its bicubic upscale,
exactly as in the study (P1 form). Notebook 18b trains on these.

**How to run:** Runtime → Change runtime type → **CPU**, **High-RAM ON** (more CPU cores).
It can run **at the same time** as a GPU notebook in another tab. **Run all**, allow Drive.
About 1-3 hours. If it stops, open it fresh from GitHub and **Run all** again: finished shards are kept.
Check: the **STATUS** cell and the picture at the end.
'''),
    BOOT,
    code(r'''
!pip install -q -e . --no-deps
'''),
    code(r'''
# 1. WIDER FACE train images (about 1.4 GB; saved on Drive once) and the train labels
import os, shutil, time, numpy as np, pandas as pd
from pathlib import Path
from frcd import colab, datasets, e2data

dirs = colab.drive_dirs()
WDIR = dirs['datasets'] / 'wider_face'
ZIP = WDIR / 'WIDER_train.zip'
if not ZIP.exists():
    from huggingface_hub import hf_hub_download, list_repo_files
    files = [f for f in list_repo_files(colab.WIDER_FILES['repo_id'], repo_type='dataset')
             if f.endswith('WIDER_train.zip')]
    assert files, 'WIDER_train.zip not found in the Hugging Face mirror'
    p = hf_hub_download(colab.WIDER_FILES['repo_id'], files[0], repo_type='dataset')
    shutil.copy(p, ZIP.with_suffix('.part')); ZIP.with_suffix('.part').rename(ZIP)
print('WIDER_train.zip on Drive: %.0f MB' % (ZIP.stat().st_size / 1e6))
base = colab.extract_local(ZIP, 'wider_train')
colab.extract_local(WDIR / 'wider_face_split.zip', 'wider_train')
IMG = base / 'WIDER_train' / 'images'
recs = datasets.load_wider_annotations(base / 'wider_face_split' / 'wider_face_train_bbx_gt.txt')
print('train images:', len(recs), '| faces:', sum(len(r['boxes']) for r in recs))
assert len(recs) == 12880, 'expected 12,880 WIDER train images'
'''),
    code(r'''
# 2. Which condition each image gets (fixed by seed; saved so 18b uses exactly this)
OUT = dirs['datasets'] / e2data.TAG
OUT.mkdir(parents=True, exist_ok=True)
A = e2data.assignment(recs)
f = OUT / 'assignment.csv'
if f.exists():
    old = pd.read_csv(f)
    assert old.image_id.tolist() == A.image_id.tolist() and old.cond.tolist() == A.cond.tolist(), 'assignment changed!'
else:
    A.to_csv(f, index=False)
print(A.cond.value_counts().to_string())
NS = e2data.n_shards(len(A))
SH = {k: A.iloc[k * e2data.SHARD_SIZE:(k + 1) * e2data.SHARD_SIZE] for k in range(NS)}
print('shards:', NS)
'''),
    code(r'''
# 3. Build the shards (about 1-3 h; finished shards are skipped)
from multiprocessing import Pool
TMP = Path('/content/e2_tmp'); TMP.mkdir(exist_ok=True)
todo = [k for k in range(NS) if not e2data.shard_ok(OUT / e2data.shard_name(k), SH[k].image_id.tolist())]
print(f'{NS - len(todo)} of {NS} shards already done; {len(todo)} to build with {os.cpu_count()} CPU cores')
t0 = time.time()
with Pool(os.cpu_count()) as pool:
    for n, k in enumerate(todo, 1):
        jobs = [(r.image_id, r.file, r.cond, str(IMG)) for r in SH[k].itertuples()]
        items = pool.map(e2data.process_one, jobs, chunksize=4)
        local = TMP / e2data.shard_name(k)
        e2data.write_shard(items, local)
        dst = OUT / e2data.shard_name(k)
        shutil.copy(local, dst.with_name(dst.name + '.part')); os.replace(dst.with_name(dst.name + '.part'), dst)
        local.unlink()
        el = time.time() - t0
        print(f'shard {k:02d} done ({n}/{len(todo)}) | {el / 60:.1f} min so far | about {el / n * (len(todo) - n) / 60:.0f} min left', flush=True)
'''),
    code(r'''
# 4. STATUS
done = [k for k in range(NS) if e2data.shard_ok(OUT / e2data.shard_name(k), SH[k].image_id.tolist())]
gb = sum((OUT / e2data.shard_name(k)).stat().st_size for k in done) / 1e9
print(f'STATUS: {len(done)} / {NS} shards done ({gb:.1f} GB on Drive)')
if len(done) == NS:
    M = pd.concat([e2data.read_rows(OUT / e2data.shard_name(k)) for k in range(NS)], ignore_index=True)
    assert len(M) == len(A) and set(M.image_id) == set(A.image_id)
    assert (M.set_index('image_id').cond == A.set_index('image_id').cond).all()
    M.to_csv(OUT / 'manifest.csv', index=False)
    print(M.groupby('cond').size().to_string())
    print('E2 TRAINING DATA COMPLETE:', len(M), 'images')
else:
    print('NOT COMPLETE: run the notebook again (Run all); finished shards are kept.')
'''),
    code(r'''
# 5. Picture check (for checking only, not for the paper): 6 random detector inputs with the WIDER boxes
import tarfile, cv2, matplotlib.pyplot as plt
GT = {r['image_id']: r['boxes'] for r in recs}
rows = e2data.read_rows(OUT / e2data.shard_name(done[0])).sample(6, random_state=0)
fig, ax = plt.subplots(2, 3, figsize=(15, 9))
with tarfile.open(OUT / e2data.shard_name(done[0])) as tf:
    for a, (_, r) in zip(ax.ravel(), rows.iterrows()):
        lr = cv2.imdecode(np.frombuffer(tf.extractfile(r.member).read(), np.uint8), cv2.IMREAD_COLOR)
        x = e2data.p1_input(lr, int(r.scale))
        for b in e2data.boxes_to_input(GT[r.image_id], r).astype(int):
            cv2.rectangle(x, tuple(b[:2]), tuple(b[2:]), (0, 255, 0), 2)
        a.imshow(x[..., ::-1]); a.set_title(f'{r.cond}  {x.shape[1]}x{x.shape[0]}'); a.axis('off')
plt.tight_layout(); plt.show()
'''),
]

# --------------------------------------------------------------------------- 18b
NB["18b_e2_train.ipynb"] = [
    md("""
# 18b — E2: fine-tune the detectors on degraded images (DECISIONS 10.9 E, E2)

Fine-tunes one detector per session on the 12,880 degraded WIDER FACE **train** images built by
notebook 18a (never our val/test images), in the form the detector sees in the study (bicubic
upscale, P1). Budget: **4 hours of training on the L4** per detector; the number of epochs is set by
a speed check at the start. Each finished epoch is saved on Drive (`outputs/e2_v1/`).

**How to run (two sessions):**
1. Runtime → Change runtime type → **L4 GPU** → Save.
2. Session 1: leave `PART = 'retinaface'` → **Run all** → allow Drive. About **4.5-5 hours**.
3. Session 2 (after session 1 has finished and disconnected): open the notebook fresh from GitHub,
   set `PART = 'yolo5face'` → **Run all**. About **4.5-5 hours**.

Keep the laptop on with this tab open (as for the long runs before). With `AUTO_DISCONNECT = True`
the runtime disconnects by itself at the end, so no units are wasted; the output stays visible.
Check: the two **speed check** lines (about 15 minutes after the start) and the **STATUS** block.
"""),
    BOOT,
    code(r'''
# Settings
PART = 'retinaface'      # session 1: 'retinaface'   |   session 2: 'yolo5face'
BUDGET_H = 4.0           # training hours on the L4 (DECISIONS 10.9 E2) - do not change
WORKERS = 4              # data-loading processes
AUTO_DISCONNECT = True
'''),
    code(r'''
# Checks and paths (about 2 minutes)
!pip install -q -e . --no-deps
!pip install -q facexlib==0.3.0 thop seaborn
import os, json, time, torch
from pathlib import Path
from frcd import colab, e2data
assert PART in ('retinaface', 'yolo5face'), "PART must be 'retinaface' or 'yolo5face'"
assert torch.cuda.is_available(), 'needs a GPU: Runtime -> Change runtime type -> L4 GPU'
GPU = torch.cuda.get_device_name(0)
print('GPU:', GPU, '| CPU cores:', os.cpu_count())
assert 'L4' in GPU, 'please choose the L4 GPU (the 4-hour budget is defined on the L4)'
dirs = colab.drive_dirs()
SHARDS = dirs['datasets'] / e2data.TAG
assert (SHARDS / 'manifest.csv').exists(), 'notebook 18a output not found on Drive'
base = colab.extract_local(dirs['datasets'] / 'wider_face' / 'wider_face_split.zip', 'wider_train')
LABELS = base / 'wider_face_split' / 'wider_face_train_bbx_gt.txt'
OUT = dirs['outputs'] / 'e2_v1' / f'run_{PART}'
DONE = (OUT / 'STATUS.txt').exists() and (OUT / 'STATUS.txt').read_text().startswith('E2 TRAINING FINISHED')
print('output folder:', OUT)
print('ALREADY FINISHED EARLIER - nothing to run; see STATUS below' if DONE else f'ready to train {PART}')
'''),
    code(r'''
# Training (about 4.5-5 hours). Progress lines every 10 minutes; the speed check after about 15 minutes.
T_RUN = time.time()
if not DONE:
    !python -u tools/kaggle/run_e2.py --budget-h {BUDGET_H} --work /content/e2 --out "{OUT}" --shards "{SHARDS}" --labels "{LABELS}" --single-gpu --only {PART} --workers {WORKERS} --session-cap-h {BUDGET_H + 1.5}
'''),
    code(r'''
# STATUS
st = (OUT / 'STATUS.txt').read_text().strip() if (OUT / 'STATUS.txt').exists() else 'no status file'
print('=' * 70)
print('STATUS:', st)
for f in ('plan.json', 'summary.json'):
    q = OUT / PART / f
    if q.exists():
        d = json.loads(q.read_text()); d.pop('hyp', None)
        print(f'{f}:', d)
w = {'retinaface': OUT / 'retinaface' / 'retinaface_e2_last.pth',
     'yolo5face': OUT / 'yolo5face' / 'train' / 'weights' / 'last.pt'}[PART]
print('weights:', w, f'({w.stat().st_size / 1e6:.0f} MB)' if w.exists() else '(NOT FOUND)')
print(f'this session: {(time.time() - T_RUN) / 3600:.1f} h')
print('=' * 70)
if AUTO_DISCONNECT:
    from google.colab import drive, runtime
    drive.flush_and_unmount()   # finish writing every file to Drive before the runtime goes away
    runtime.unassign()
'''),
]

# --------------------------------------------------------------------------- 20
NB["18c_e2_eval.ipynb"] = [
    md("""
# 18c — Testing the fine-tuned detectors (E2, DECISIONS 10.9 E)

The two detectors fine-tuned in 18b (RetinaFace and YOLO5Face on degraded WIDER *train* images) are run
on the **P1 input** (bicubic x s; Zero-DCE first on low-light conditions, arm LL_P1), exactly as the
pretrained detectors were in notebooks 12, 13 and 20. Nothing else changes: same images, same degradations,
same pipeline code. In the logs the arm is `P1|retinaface_r50_e2` and `P1|yolo5face_m_e2`.

Jobs, in this order: WIDER **val** (200 x 14 conditions; it fixes each fine-tuned detector's operating
threshold by the 10.5 rule: 1 false positive per image), ChokePoint test (`real_s2` and `real_down4_s4`),
DARK FACE test, then WIDER test (600 x 14). Saved after every image, resumable, stops at `HOURS`, prints
STATUS and disconnects. No metric on a test image is computed here (that is notebook 16c).

**How to run:** Runtime type **L4**. **Run all.** Check: the check lines, the speed-check line and
the final STATUS block.
"""),
    BOOT, INSTALL,
    code(r'''
# Settings
JOBS_ON = ('wider_val_e2', 'chokepoint_test_e2', 'darkface_test_e2', 'wider_test_e2')   # in this order
HOURS = 6                # most this session may run
MAX_HOURS = 4            # stop after the speed check if the estimate is longer
ALLOW_LONG = False       # set True only after checking the time estimate
AUTO_DISCONNECT = True
'''),
    code(r'''
# Load data and detectors (about 3-5 minutes)
!pip install -q thop seaborn
import json, subprocess, time, traceback, zipfile, cv2, numpy as np, pandas as pd, torch
from pathlib import Path
from tqdm.auto import tqdm
from frcd import analysis as A, colab, datasets, degrade, detectors, restore, study, wider_official, chokepoint as cp
from frcd.pipeline import run_image

assert torch.cuda.is_available(), 'needs a GPU runtime: Runtime -> Change runtime type -> L4'
print(torch.cuda.get_device_name(0))
dirs = colab.drive_dirs()
OUTD = dirs['outputs'] / 'study_v1'
E2DIR = dirs['outputs'] / 'e2_v1'
ARMS = ('P1',)            # LL_P1 is added on low-light conditions

# ChokePoint (our boxes) and DARK FACE: test split only
A_ = dirs['outputs'] / 'chokepoint_annot'
PKG = Path('/content/review_pkg')
if not (PKG / 'manifest_v1.csv').exists():
    with zipfile.ZipFile(A_ / 'package_v1.zip') as z:
        z.extractall(PKG)
FIN = Path('/content/final_v1_labels')
if not FIN.exists():
    with zipfile.ZipFile(A_ / 'final_v1' / 'labels_final_v1.zip') as z:
        z.extractall(FIN)
gtc = pd.read_csv(A_ / 'final_v1' / 'gt_final_v1.csv')
crec = cp.load_reviewed(FIN, gtc)
assert len(crec) == 623, len(crec)
CGT = {r['image_id']: (r['boxes'], r['ignore']) for r in crec}
g = gtc[gtc.split == 'test']
cman = pd.DataFrame({'image_id': g.image.str[:-4].tolist(), 'file': g.image.tolist()})
assert len(cman) == 503
DF = colab.darkface_local()
drecs = datasets.load_darkface(DF['images'], DF['labels'])
DGT = {r['image_id']: (r['boxes'], r['ignore']) for r in drecs}
dsub = pd.read_csv(dirs['outputs'] / 'manifests' / 'darkface_subset_v1.csv')
dman = dsub[dsub.split == 'test'][['image_id', 'file']].reset_index(drop=True)
assert len(dman) == 452

# WIDER val and test (both are WIDER val images; the 200/600 split of wider_subset_v2)
W = colab.wider_local()
recs = datasets.load_wider_annotations(W['gt_txt'])
gt_off = wider_official.load_gt(wider_official.download_gt(dirs['datasets'] / 'wider_face' / 'eval_gt'))
print(datasets.apply_wider_keep(recs, gt_off, 'hard'))
WGT = {r['image_id']: (r['boxes'], r['ignore']) for r in recs}
FILES = {r['image_id']: r['file'] for r in recs}
sub = pd.read_csv(dirs['outputs'] / 'manifests' / 'wider_subset_v2.csv')
vids, wids = sorted(sub[sub.split == 'val'].image_id), sub[sub.split == 'test'].image_id.tolist()
assert len(vids) == 200 and len(wids) == 600
vman = pd.DataFrame({'image_id': vids, 'file': [FILES[i] for i in vids]})
wman = pd.DataFrame({'image_id': wids, 'file': [FILES[i] for i in wids]})

# (tag, manifest, image folder, ground truth, conditions, detector max side)
ALL_JOBS = {
    'wider_val_e2': ('wider_val_e2', vman, W['images'], WGT, list(degrade.CONDITIONS), detectors.MAX_SIDE),
    'chokepoint_test_e2': ('chokepoint_test_e2', cman, PKG / 'images', CGT, ['real_s2', 'real_down4_s4'], detectors.MAX_SIDE_REAL),
    'darkface_test_e2': ('darkface_test_e2', dman, DF['images'], DGT, ['real_lowlight_s2'], detectors.MAX_SIDE_REAL),
    'wider_test_e2': ('wider_test_e2', wman, W['images'], WGT, list(degrade.CONDITIONS), detectors.MAX_SIDE),
}
JOBS = [ALL_JOBS[k] for k in JOBS_ON]
for tag, man, root, gt, conds, ms in JOBS:
    miss = [f for f in man.file if not (Path(root) / f).exists()]
    assert not miss, f'{tag}: {len(miss)} images missing, e.g. {miss[:3]}'
    assert all(i in gt for i in man.image_id), f'{tag}: ground truth missing'
    print(f'{tag}: {len(man)} images x {len(conds)} conditions')

colab.get_yolo5face()
DET = {n: detectors.build_e2_detector(n, dirs['weights'], E2DIR, use_gpu=True)
       for n in ('retinaface_r50_e2', 'yolo5face_m_e2')}
for n, d in DET.items():
    assert d.name == n, (d.name, n)
    print(f"{n}: {d.weights['epochs']} epochs, weights sha256 {d.weights['sha256'][:12]}...")
MODELS = {'zerodce': restore.ZeroDCE(dirs['weights'])}
META = {'commit': subprocess.run(['git', 'log', '-1', '--format=%H'], capture_output=True, text=True).stdout.strip(),
        'protocol': 'v1.1 + DECISIONS 10.9 E (E2 arm = fine-tuned detector on the P1 input)',
        'detector_weights': {n: d.weights for n, d in DET.items()}, 'gpu': torch.cuda.get_device_name(0)}
print('ready:', len(JOBS), 'jobs')
'''),
    code(r'''
# Checks before any image is saved:
# (1) the pretrained detectors, run here with this notebook's code, give exactly notebook 12's P1 detections
#     (so the only change in the E2 arm is the detector weights);
# (2) the fine-tuned detectors give different detections from the pretrained ones (new weights are in use)
#     and still find the faces of a clear image (a sanity check, not a result).
L12 = study.read_condition(OUTD, 'wider_test', 's4_blur')
i0 = wman.image_id.iloc[0]
img0 = cv2.imread(str(W['images'] / FILES[i0]))
PRE = {n: detectors.build_detector(n, dirs['weights'], use_gpu=True) for n in ('retinaface_r50', 'yolo5face_m')}
o_pre = run_image(img0, 's4_blur', i0, PRE, MODELS, arms=ARMS, gt=WGT[i0])
ok1 = all(np.allclose(np.asarray(L12[i0]['dets'][f'P1|{n}'], float).reshape(-1, 5), o_pre['dets'][('P1', n)], atol=1e-3)
          for n in PRE)
print('check 1: pretrained P1 detections identical to notebook 12:', ok1)
assert ok1, 'pretrained detections differ from notebook 12'
o_e2 = run_image(img0, 's4_blur', i0, DET, MODELS, arms=ARMS, gt=WGT[i0])
pairs = (('retinaface_r50', 'retinaface_r50_e2'), ('yolo5face_m', 'yolo5face_m_e2'))
differ = {e: not (o_pre['dets'][('P1', p)].shape == o_e2['dets'][('P1', e)].shape and
                  np.allclose(o_pre['dets'][('P1', p)], o_e2['dets'][('P1', e)], atol=1e-4)) for p, e in pairs}
def big_face(i):                       # tallest scored face of a WIDER val image
    b, ign = WGT[i]
    return max([b[k, 3] - b[k, 1] for k in range(len(b)) if not ign[k]], default=0)
i1 = max(vids, key=big_face)
o1 = run_image(cv2.imread(str(W['images'] / FILES[i1])), 's2_none', i1, DET, MODELS, arms=ARMS, gt=WGT[i1])
top = {n: float(o1['dets'][('P1', n)][:, 4].max(initial=0)) for n in DET}
print('check 2: E2 detections differ from pretrained:', differ, '| best score on a clear val face:',
      {n: round(v, 3) for n, v in top.items()})
assert all(differ.values()), 'E2 detections equal the pretrained ones'
assert all(v >= 0.5 for v in top.values()), 'an E2 detector misses a clear face'
del PRE
torch.cuda.empty_cache()
'''),
    code(r'''
# Speed check (nothing is saved): one image per job, then an estimate for everything left
sec, left_h = {}, 0.0
for tag, man, root, gt, conds, ms in JOBS:
    for d in DET.values():
        d.max_side = ms
    iid = man.image_id.iloc[len(man) // 2]
    img = cv2.imread(str(Path(root) / man.file[man.image_id == iid].iloc[0]))
    kinds = {}                                              # one timed run per kind: normal / low light
    for c in conds:
        kinds.setdefault('lowlight' in c, c)
    t_kind = {}
    for ll, c in kinds.items():
        _ = run_image(img, c, iid, DET, MODELS, arms=ARMS, gt=gt[iid])          # warm-up, not timed
        t0 = time.time()
        _ = run_image(img, c, iid, DET, MODELS, arms=ARMS + (('LL_P1',) if ll else ()),
                      sync=torch.cuda.synchronize, gt=gt[iid])
        t_kind[ll] = time.time() - t0 + 0.05                # + reading the image and writing the log
    ids_ = man.image_id.tolist()
    left = sum((len(man) - study.count_done(OUTD, tag, cc, ids_)) * t_kind['lowlight' in cc] for cc in conds)
    sec[tag] = np.mean(list(t_kind.values()))
    left_h += left / 3600
print('speed check: ' + ', '.join(f'{t} {s:.2f} s/image' for t, s in sec.items()) +
      f' -> about {left_h:.1f} h, about {left_h * 2.73:.0f} units on L4')
if left_h > MAX_HOURS and not ALLOW_LONG:
    raise RuntimeError(f'STOPPED before the real run: {left_h:.1f} h is above MAX_HOURS = {MAX_HOURS}. '
                       'Now use Runtime -> Disconnect and delete runtime.')
'''),
    code(r'''
# The real run: every job in order. Then the E2 operating thresholds from the val logs (10.5 rule),
# a summary, and the automatic disconnect.
t_run = time.time()
status, errors, tables = 'finished', 0, []
try:
    for tag, man, root, gt, conds, ms in JOBS:
        for d in DET.values():
            d.max_side = ms
        ids = man.image_id.tolist()
        for attempt in (1, 2):   # pass 2 only redoes images whose saved line was lost (rare)
            counts = study.run_shard(man, root, OUTD, tag, conds, DET, MODELS, ARMS, 0, 1, 'own', False,
                                     torch.cuda.synchronize, tqdm, HOURS * 3600 - (time.time() - t_run),
                                     gt=gt, meta=META)
            errors += counts.get('errors', 0)
            missing = sum(len(ids) - study.count_done(OUTD, tag, c, ids) for c in conds)
            if counts.get('stopped_early') or not missing:
                break
            print(f'{tag} pass {attempt}: {missing} image-conditions not saved; redoing them')
        if counts.get('stopped_early'):
            status = 'STOPPED at the time limit: run all again to continue'
            break
except Exception:
    status = 'ERROR: see the text below'
    traceback.print_exc()

taus = None
try:   # operating thresholds of the fine-tuned detectors: WIDER val P1 only, 14 conditions pooled
    pool, complete = {}, True
    for cond in degrade.CONDITIONS:
        rv = study.read_condition(OUTD, 'wider_val_e2', cond)
        if set(rv) != set(vids):
            complete = False
            break
        for n in DET:
            pool.setdefault(n, []).extend(A.image_records(rv, WGT, vids, f'P1|{n}'))
    if complete:
        taus = A.operating_thresholds(pool)
        OUTA = dirs['outputs'] / 'analysis_v1' / 'val'
        OUTA.mkdir(parents=True, exist_ok=True)
        A.save_json({'fppi_budget': A.FPPI_BUDGET, 'taus': taus, 'from': 'WIDER val P1, 14 conditions, E2 detectors',
                     'weights': {n: d.weights['sha256'] for n, d in DET.items()}},
                    OUTA / 'operating_thresholds_e2_v1.json')
except Exception:
    status += ' | threshold step failed: see the text below'
    traceback.print_exc()

for tag, man, root, gt, conds, ms in JOBS:
    t = study.progress_table(OUTD, tag, conds, len(man)).assign(job=tag)
    if (OUTD / tag).exists():
        t.to_csv(OUTD / tag / 'progress_shard0of1.csv', index=False)
    tables.append(t)
prog = pd.concat(tables)[['job', 'cond', 'done', 'of', 'percent']]
print('=' * 70)
print('STATUS:', status)
print(f'this session: {(time.time() - t_run) / 3600:.1f} h; images skipped because of an error: {errors}')
print('E2 operating thresholds (1 FP/image on WIDER val):',
      {k: round(v, 4) for k, v in taus.items()} if taus else 'not yet (val logs incomplete)')
display(prog)
print('done:', int(prog.done.sum()), 'of', int(prog.of.sum()), 'image-conditions')
print('=' * 70)
if AUTO_DISCONNECT:
    from google.colab import drive, runtime
    drive.flush_and_unmount()   # finish writing every file to Drive before the runtime goes away
    runtime.unassign()
'''),
]

NB["19a_e3_gate.ipynb"] = [
    md("""
# 19a — The learned restore-or-not gate (E3, DECISIONS 10.9 F and F1)

For each pretrained detector (RetinaFace, SCRFD, YOLO5Face) a small CNN learns to tell **true faces**
from **background** among the detector's P3 candidates (score >= 0.05, at most 100 per image). It sees the
candidate's image crop plus three numbers (box height, detector score, blur). It is the **Gate** of GRV
and the arm P3e.

1. **Training data:** candidates of each detector on the 12,880 degraded WIDER **train** images of
   notebook 18a (never our val/test images), labelled true face / background from the WIDER train boxes.
2. **Training:** one gate per detector, 10 epochs, seed 0, class-balanced loss, last epoch kept.
3. **Threshold:** on the 200 WIDER **val** images (14 conditions), the highest threshold that still selects
   at least 90% of true-face candidates.
4. **Frozen:** weights + thresholds saved as `outputs/e3_v1/e3_gate_v1.json` (then copied to GitHub).

No test image is used. **How to run:** Runtime type **L4**. **Run all.** About 1-1.5 hours. Check:
the check line, the training-data summary, the training losses and the final STATUS block.
"""),
    BOOT, INSTALL,
    code(r'''
# Settings
AUTO_DISCONNECT = True
'''),
    code(r'''
# Load data and detectors (about 5-10 minutes: copies the 18a images from Drive)
!pip install -q thop seaborn
import json, shutil, subprocess, tarfile, time, traceback, cv2, numpy as np, pandas as pd, torch
from pathlib import Path
from tqdm.auto import tqdm
from frcd import colab, datasets, degrade, detectors, e2data, gate, study, wider_official
from frcd.pipeline import candidate_blur

assert torch.cuda.is_available(), 'needs a GPU runtime: Runtime -> Change runtime type -> L4'
print(torch.cuda.get_device_name(0))
dirs = colab.drive_dirs()
OUTD = dirs['outputs'] / 'study_v1'
OUT = dirs['outputs'] / 'e3_v1'
OUT.mkdir(parents=True, exist_ok=True)
FROZEN = OUT / 'e3_gate_v1.json'
DONE = FROZEN.exists()
print('ALREADY FINISHED EARLIER - nothing to run; see STATUS below' if DONE else 'ready')

# WIDER train boxes (all, incl. invalid-flagged = ignored) and the 18a shards (copied to the local disk)
base = colab.extract_local(dirs['datasets'] / 'wider_face' / 'wider_face_split.zip', 'wider_train')
TR = {r['image_id']: r for r in datasets.load_wider_annotations(base / 'wider_face_split' / 'wider_face_train_bbx_gt.txt')}
SH = dirs['datasets'] / e2data.TAG
man = pd.read_csv(SH / 'manifest.csv')
assert len(man) == len(TR) == 12880, (len(man), len(TR))
LOCAL = Path('/content/e3_shards')
LOCAL.mkdir(exist_ok=True)
SHARDS = []
if not DONE:
    for k in range(e2data.n_shards(len(man))):
        ids = man.image_id.iloc[k * e2data.SHARD_SIZE:(k + 1) * e2data.SHARD_SIZE].tolist()
        dst = LOCAL / e2data.shard_name(k)
        if not e2data.shard_ok(dst, ids):
            shutil.copy(SH / e2data.shard_name(k), dst)
        assert e2data.shard_ok(dst, ids), f'shard {k} incomplete on Drive'
        SHARDS.append(dst)
    print('training shards:', len(SHARDS), '| images:', len(man))

# WIDER val (200 images of wider_subset_v2; Hard-list rule as everywhere)
W = colab.wider_local()
recs = datasets.load_wider_annotations(W['gt_txt'])
gt_off = wider_official.load_gt(wider_official.download_gt(dirs['datasets'] / 'wider_face' / 'eval_gt'))
print(datasets.apply_wider_keep(recs, gt_off, 'hard'))
WGT = {r['image_id']: (r['boxes'], r['ignore']) for r in recs}
FILES = {r['image_id']: r['file'] for r in recs}
sub = pd.read_csv(dirs['outputs'] / 'manifests' / 'wider_subset_v2.csv')
VIDS = sorted(sub[sub.split == 'val'].image_id)
assert len(VIDS) == 200

colab.get_yolo5face()
NAMES = ('retinaface_r50', 'scrfd_10g', 'yolo5face_m')
DET = {n: detectors.build_detector(n, dirs['weights'], use_gpu=True) for n in NAMES}
for d in DET.values():
    d.max_side = detectors.MAX_SIDE
META = {'commit': subprocess.run(['git', 'log', '-1', '--format=%H'], capture_output=True, text=True).stdout.strip(),
        'detector_weights': {n: getattr(d, 'weights', None) for n, d in DET.items()},
        'gpu': torch.cuda.get_device_name(0)}
'''),
    code(r'''
# Check before training: this notebook's candidates and blur values equal the ones notebook 12 logged for P3
# (same detector code, same degradation, same candidate rule). Compared on a WIDER *test* image, because
# notebook 12's test run was on an L4 like this one; its val run was on a T4, whose arithmetic differs
# slightly (no TF32), so val candidates are only compared for information. Nothing is scored here.
if not DONE:
    def p1_of(i, cond='s4_blur'):
        lr, _ = degrade.degrade(cv2.imread(str(W['images'] / FILES[i])), cond, i)
        return cv2.resize(lr, (lr.shape[1] * 4, lr.shape[0] * 4), interpolation=cv2.INTER_CUBIC)
    t0_ = sorted(sub[sub.split == 'test'].image_id)[0]
    LT = study.read_condition(OUTD, 'wider_test', 's4_blur')[t0_]
    p1 = p1_of(t0_)
    ok = {}
    for n, d in DET.items():
        cd, _ = gate.candidates(d, p1)
        logged = np.asarray(LT['cands'][n], float).reshape(-1, 5)
        ok[n] = (cd.shape == logged.shape and np.allclose(cd, logged, atol=1e-3)
                 and np.allclose(candidate_blur(p1, cd), LT['cand_blur'][n], atol=1e-4))
    print('check: candidates and blur identical to notebook 12 (L4 run):', ok)
    LV = study.read_condition(OUTD, 'wider_val', 's4_blur')[VIDS[0]]
    p1 = p1_of(VIDS[0])
    for n, d in DET.items():
        cd, _ = gate.candidates(d, p1)
        lv = np.asarray(LV['cands'][n], float).reshape(-1, 5)
        k = min(len(cd), len(lv))
        print(f"   info, val image vs notebook 12's {LV.get('gpu', 'T4')} run, {n}: {len(cd)} vs {len(lv)} candidates; "
              f"largest score difference among the first {k}: {np.abs(cd[:k, 4] - lv[:k, 4]).max(initial=0):.4f}")
    assert all(ok.values()), 'candidates differ from notebook 12'
    del LT, LV
'''),
    code(r'''
# 1. Training data: candidates of each detector on the 12,880 degraded WIDER train images (about 30-40 min)
t0 = time.time()
if not DONE:
    C = {n: [] for n in NAMES}; F = {n: [] for n in NAMES}; Y = {n: [] for n in NAMES}; T = {n: [] for n in NAMES}
    for sh in tqdm(SHARDS, desc='shards'):
        rows = e2data.read_rows(sh)
        with tarfile.open(sh) as tf:
            for r in rows.to_dict('records'):
                img = cv2.imdecode(np.frombuffer(tf.extractfile(r['member']).read(), np.uint8), cv2.IMREAD_COLOR)
                p1 = e2data.p1_input(img, int(r['scale']))
                rec = TR[r['image_id']]
                gtb = e2data.boxes_to_input(rec['boxes'], r)            # all boxes, P1 pixels
                for n, d in DET.items():
                    cd, cr, ft = gate.image_inputs(d, p1)
                    y = gate.labels(cd, gtb, rec['ignore'])
                    for k in range(len(cd)):
                        T[n].append((r['image_id'], r['cond'], k, *cd[k].tolist(), *ft[k].tolist(), int(y[k])))
                    m = y >= 0
                    C[n].append(cr[m]); F[n].append(ft[m]); Y[n].append(y[m])
    summary = {}
    for n in NAMES:
        C[n] = np.concatenate(C[n]); F[n] = np.concatenate(F[n]).astype(np.float32); Y[n] = np.concatenate(Y[n])
        tab = pd.DataFrame(T[n], columns=['image_id', 'cond', 'cand', 'x1', 'y1', 'x2', 'y2', 'score',
                                          'log_h', 's_u', 'blur', 'label'])
        tab.to_csv(OUT / f'train_candidates_{n}.csv.gz', index=False)
        summary[n] = {'candidates': len(tab), 'face': int((tab.label == 1).sum()), 'background': int((tab.label == 0).sum()),
                      'left_out': int((tab.label == -1).sum())}
        T[n] = None
    print(f'training data ({(time.time() - t0) / 60:.0f} min):')
    for n, s in summary.items():
        print(f'  {n}: {s}')
    for n, s in summary.items():
        assert s['face'] >= 1000 and s['background'] >= 1000, f'{n}: too few labelled candidates'
'''),
    code(r'''
# 2. Train one gate per detector (10 epochs each, about 2-5 min each)
if not DONE:
    CK = {}
    for n in NAMES:
        print(n, f'({len(Y[n])} candidates, {int(Y[n].sum())} faces)')
        CK[n] = gate.train(C[n], F[n], Y[n], epochs=10, batch=512, lr=1e-3, seed=0, device='cuda')
        torch.save(CK[n], OUT / f'gate_{n}.pt')
        p = gate.Gate(CK[n], device='cuda').prob(C[n], F[n])
        CK[n]['train_auc'] = gate.auc(p, Y[n])
        print(f'   train AUC {CK[n]["train_auc"]:.3f} (in-sample, a sanity check only)')
    del C, F, Y
'''),
    code(r'''
# 3. Thresholds on WIDER val (200 images x 14 conditions, non-LL), then freeze (about 10 min)
if not DONE:
    G = {n: gate.Gate(CK[n], device='cuda') for n in NAMES}
    rows = []
    for cond in tqdm(degrade.CONDITIONS, desc='val conditions'):
        s, _ = degrade.parse_condition(cond)
        for i in VIDS:
            img = cv2.imread(str(W['images'] / FILES[i]))
            lr, _ = degrade.degrade(img, cond, i)
            p1 = cv2.resize(lr, (lr.shape[1] * s, lr.shape[0] * s), interpolation=cv2.INTER_CUBIC)
            fx, fy = img.shape[1] / p1.shape[1], img.shape[0] / p1.shape[0]
            for n, d in DET.items():
                cd, cr, ft = gate.image_inputs(d, p1)
                if not len(cd):
                    continue
                co = cd.copy(); co[:, [0, 2]] *= fx; co[:, [1, 3]] *= fy
                y = gate.labels(co, *WGT[i])
                p = G[n].prob(cr, ft)
                for k in range(len(cd)):
                    rows.append((cond, i, n, k, *cd[k].tolist(), *ft[k].tolist(), float(p[k]), int(y[k])))
    V = pd.DataFrame(rows, columns=['cond', 'image_id', 'det', 'cand', 'x1', 'y1', 'x2', 'y2', 'score',
                                    'log_h', 's_u', 'blur', 'p_gate', 'label'])
    V.to_csv(OUT / 'val_candidates.csv.gz', index=False)
    out = {'version': 1, 'select_share': gate.SELECT_SHARE, 'crop': gate.CROP, 'expand': gate.EXPAND,
           'thresholds_from': 'WIDER val, 200 images x 14 conditions, non-LL P1 candidates', 'gates': {}, 'meta': META}
    for n in NAMES:
        v = V[V.det == n]
        thr = gate.threshold_for_share(v.p_gate[v.label == 1].to_numpy())
        lab = v[v.label >= 0]
        out['gates'][n] = {
            'weights': f'gate_{n}.pt', 'sha256': detectors.sha256_file(OUT / f'gate_{n}.pt'), 'threshold': thr,
            'n_train': CK[n]['n'], 'n_train_face': CK[n]['n_face'], 'pos_weight': CK[n]['pos_weight'],
            'loss': CK[n]['loss'], 'train_auc': CK[n]['train_auc'],
            'val_auc': gate.auc(lab.p_gate.to_numpy(), lab.label.to_numpy()),
            'val_face_selected': float((v.p_gate[v.label == 1] >= thr).mean()),
            'val_bg_selected': float((v.p_gate[v.label == 0] >= thr).mean()),
            'val_candidates': int(len(v))}
    FROZEN.write_text(json.dumps(out, indent=1))
'''),
    code(r'''
# STATUS
print('=' * 70)
if FROZEN.exists():
    fz = json.loads(FROZEN.read_text())
    print('STATUS: E3 GATES FROZEN')
    for n, g in fz['gates'].items():
        print(f"{n}: threshold {g['threshold']:.4f} | val: faces selected {g['val_face_selected']:.3f}, "
              f"background selected {g['val_bg_selected']:.3f}, AUC {g['val_auc']:.3f} | "
              f"train {g['n_train']} ({g['n_train_face']} faces), last loss {g['loss'][-1]:.4f} | sha256 {g['sha256'][:12]}")
else:
    print('STATUS: NOT FINISHED - see the output above')
print('=' * 70)
if AUTO_DISCONNECT:
    from google.colab import drive, runtime
    drive.flush_and_unmount()   # finish writing every file to Drive before the runtime goes away
    runtime.unassign()
'''),
]

NB["19b_grv_val.ipynb"] = [
    md("""
# 19b — GRV on the validation images, and fitting the Verify step (DECISIONS 10.10)

1. **GPU part:** on the 200 WIDER **val** images (14 conditions) every detector (3 pretrained + 2 fine-tuned)
   runs P1 and the gated restoration arms **P3e** (GFPGAN, CodeFormer w 0.5): the frozen 19a gate picks
   candidates, only those are restored, the detector runs again. Every candidate's gate probability is logged.
2. **CPU part (same notebook, after the GPU part):** fits every **Verify** model of DECISIONS 10.10
   (GRV, gate-only V-P1, no-gate V-P3, oracle V-P3o, and GRV on the fine-tuned detectors) on these val
   outputs and the notebook-12 val logs, sets each verified arm's operating threshold (1 false face per image),
   and freezes everything as `outputs/grv_v1/grv_v1.json`. No test image is used.

**How to run:** Runtime type **L4**. **Run all.** About 2.5-3.5 hours. Check: the check lines, the
speed-check line and the final STATUS block.
"""),
    BOOT, INSTALL,
    code(r'''
# Settings
HOURS = 6                # most this session may run
MAX_HOURS = 5            # stop after the speed check if the estimate is longer
ALLOW_LONG = False       # set True only after checking the time estimate
AUTO_DISCONNECT = True
'''),
    code(r'''
# Load data, detectors, restorers and the frozen E3 gates (about 5 minutes)
!pip install -q thop seaborn
import hashlib, json, subprocess, time, traceback, cv2, numpy as np, pandas as pd, torch
from pathlib import Path
from tqdm.auto import tqdm
from frcd import analysis as A, colab, datasets, degrade, detectors, gate, grv, restore, study, wider_official
from frcd import evaluate as E
from frcd.pipeline import run_image

assert torch.cuda.is_available(), 'needs a GPU runtime: Runtime -> Change runtime type -> L4'
print(torch.cuda.get_device_name(0))
dirs = colab.drive_dirs()
OUTD = dirs['outputs'] / 'study_v1'
OUTG = dirs['outputs'] / 'grv_v1'
OUTG.mkdir(parents=True, exist_ok=True)
TAG = 'wider_val_grv'
assert TAG.startswith('wider_val')
FROZEN = OUTG / 'grv_v1.json'

# frozen E3 gates: the repository copy and the Drive copy must agree, and every weight file its SHA-256
E3 = dirs['outputs'] / 'e3_v1'
FZ_TXT = Path('configs/frozen/e3_gate_v1.json').read_text()
assert json.loads(FZ_TXT) == json.loads((E3 / 'e3_gate_v1.json').read_text()), 'E3 gate file on Drive differs from GitHub'
FZ = json.loads(FZ_TXT)
PRE = ('retinaface_r50', 'scrfd_10g', 'yolo5face_m')
FT = ('retinaface_r50_e2', 'yolo5face_m_e2')
GATES = {}
for n in PRE:
    g = FZ['gates'][n]
    assert detectors.sha256_file(E3 / g['weights']) == g['sha256'], f'{n}: gate weights changed'
    GATES[n] = gate.Gate(torch.load(E3 / g['weights'], map_location='cpu', weights_only=False), g['threshold'], device='cuda')
GATES['retinaface_r50_e2'], GATES['yolo5face_m_e2'] = GATES['retinaface_r50'], GATES['yolo5face_m']   # 10.10 D
print('gate thresholds:', {n: round(FZ['gates'][n]['threshold'], 4) for n in PRE})

W = colab.wider_local()
recs = datasets.load_wider_annotations(W['gt_txt'])
gt_off = wider_official.load_gt(wider_official.download_gt(dirs['datasets'] / 'wider_face' / 'eval_gt'))
print(datasets.apply_wider_keep(recs, gt_off, 'hard'))
WGT = {r['image_id']: (r['boxes'], r['ignore']) for r in recs}
FILES = {r['image_id']: r['file'] for r in recs}
sub = pd.read_csv(dirs['outputs'] / 'manifests' / 'wider_subset_v2.csv')
VIDS = sorted(sub[sub.split == 'val'].image_id)
assert len(VIDS) == 200
vman = pd.DataFrame({'image_id': VIDS, 'file': [FILES[i] for i in VIDS]})

colab.get_yolo5face()
DET = {n: detectors.build_detector(n, dirs['weights'], use_gpu=True) for n in PRE}
DET.update({n: detectors.build_e2_detector(n, dirs['weights'], dirs['outputs'] / 'e2_v1', use_gpu=True) for n in FT})
for d in DET.values():
    d.max_side = detectors.MAX_SIDE
MODELS = {'gfpgan': restore.FaceRestorer('gfpgan', dirs['weights']),
          'codeformer': restore.FaceRestorer('codeformer', dirs['weights']), 'e3_gates': GATES}
ARMS = ('P1', 'P3e_gfpgan', 'P3e_codeformer_0.5')
RESTORERS = ('gfpgan', 'codeformer_0.5')
META = {'commit': subprocess.run(['git', 'log', '-1', '--format=%H'], capture_output=True, text=True).stdout.strip(),
        'protocol': 'DECISIONS 10.10 (GRV val run)', 'e3_gates': {n: FZ['gates'][n]['sha256'] for n in PRE},
        'detector_weights': {n: getattr(d, 'weights', None) for n, d in DET.items()}, 'gpu': torch.cuda.get_device_name(0)}
DONE = FROZEN.exists()
print('ALREADY FINISHED EARLIER - see STATUS below' if DONE else 'ready')
'''),
    code(r'''
# Checks before any image is saved:
# (1) P1 detections identical to notebook 12 (pretrained) and 18c (fine-tuned), on a WIDER *test* image
#     (both runs were on an L4 like this one; notebook 12's val run was on a T4, whose arithmetic differs slightly);
# (2) gate probabilities on a WIDER val image identical to the 19a val table (same candidates, same gate).
if not DONE:
    t0_ = sorted(sub[sub.split == 'test'].image_id)[0]
    ot = run_image(cv2.imread(str(W['images'] / FILES[t0_])), 's4_blur', t0_, DET, MODELS, arms=('P1',))
    L12 = study.read_condition(OUTD, 'wider_test', 's4_blur')[t0_]
    L18 = study.read_condition(OUTD, 'wider_test_e2', 's4_blur')[t0_]
    same = lambda a, b: a.shape == b.shape and np.allclose(a, b, atol=1e-3)
    ok1 = {n: same(np.asarray((L12 if n in PRE else L18)['dets'][f'P1|{n}'], float).reshape(-1, 5), ot['dets'][('P1', n)])
           for n in DET}
    i0 = VIDS[0]
    o = run_image(cv2.imread(str(W['images'] / FILES[i0])), 's4_blur', i0, DET, MODELS, arms=ARMS, gt=WGT[i0])
    V19 = pd.read_csv(E3 / 'val_candidates.csv.gz')
    ok2 = {}
    for n in PRE:
        v = V19[(V19.cond == 's4_blur') & (V19.image_id == i0) & (V19.det == n)].sort_values('cand')
        ok2[n] = len(v) == len(o['gate_p'][n]) and np.allclose(v.p_gate.to_numpy(), o['gate_p'][n], atol=1e-5)
    print('check 1: P1 detections identical to notebooks 12 / 18c:', ok1)
    print('check 2: gate probabilities identical to 19a:', ok2, '| restored per arm:', o['gated_n'])
    assert all(ok1.values()) and all(ok2.values()), 'a check failed'
    del L12, L18, V19
'''),
    code(r'''
# Speed check (nothing is saved): two val images, then an estimate for everything left
if not DONE:
    _ = run_image(cv2.imread(str(W['images'] / FILES[VIDS[1]])), 's2_none', VIDS[1], DET, MODELS, arms=ARMS)   # warm-up
    t0, k = time.time(), 0
    for i in (VIDS[50], VIDS[150]):
        for c in ('s2_blur', 's4_compound'):
            _ = run_image(cv2.imread(str(W['images'] / FILES[i])), c, i, DET, MODELS, arms=ARMS, sync=torch.cuda.synchronize)
            k += 1
    sec = (time.time() - t0) / k + 0.05
    left = sum(200 - study.count_done(OUTD, TAG, c, VIDS) for c in degrade.CONDITIONS)
    left_h = left * sec / 3600 + 0.4                       # + about 25 min for the fitting part
    print(f'speed check: {sec:.2f} s per image-condition -> about {left_h:.1f} h, about {left_h * 2.73:.0f} units on L4')
    if left_h > MAX_HOURS and not ALLOW_LONG:
        raise RuntimeError(f'STOPPED before the real run: {left_h:.1f} h is above MAX_HOURS = {MAX_HOURS}. '
                           'Now use Runtime -> Disconnect and delete runtime.')
'''),
    code(r'''
# 1. GPU part: P1 + P3e for the 5 detectors on WIDER val (non-LL, DECISIONS 10.10 E)
t_run = time.time()
status, errors = 'finished', 0
if not DONE:
    try:
        for attempt in (1, 2):
            counts = study.run_shard(vman, W['images'], OUTD, TAG, list(degrade.CONDITIONS), DET, MODELS, ARMS, 0, 1,
                                     'own', False, torch.cuda.synchronize, tqdm, HOURS * 3600 - (time.time() - t_run),
                                     gt=WGT, meta=META, add_ll=False)
            errors += counts.get('errors', 0)
            missing = sum(200 - study.count_done(OUTD, TAG, c, VIDS) for c in degrade.CONDITIONS)
            if counts.get('stopped_early') or not missing:
                break
            print(f'pass {attempt}: {missing} image-conditions not saved; redoing them')
        if counts.get('stopped_early'):
            status = 'STOPPED at the time limit: run all again to continue'
    except Exception:
        status = 'ERROR: see the text below'
        traceback.print_exc()
'''),
    code(r'''
# 2. CPU part: fit every Verify model on val (DECISIONS 10.10 A, B, D), operating thresholds, freeze (about 25 min)
if not DONE and status == 'finished':
    try:
        X, Y, DD = {}, {}, {}           # key -> inputs, labels, [(cond, image_id, dets)]
        def add(key, cond, i, feats, dets):
            X.setdefault(key, []).append(feats); Y.setdefault(key, []).append(grv.det_labels(dets, *WGT[i]))
            DD.setdefault(key, []).append((i, dets, feats))
        for cond in tqdm(degrade.CONDITIONS, desc='reading val logs'):
            G = study.read_condition(OUTD, TAG, cond)
            N = study.read_condition(OUTD, 'wider_val', cond)
            assert set(G) == set(VIDS) and set(VIDS) <= set(N), f'{cond}: val logs incomplete'
            for i in VIDS:
                for n in PRE:
                    gp, cd = G[i]['gate_p'][n], G[i]['cands'][n]
                    add(f'V-P1|{n}', cond, i, *grv.record_features(G[i], cond, 'P1', n, gp))
                    for r in RESTORERS:
                        add(f'GRV|{r}|{n}', cond, i, *grv.record_features(G[i], cond, f'P3e_{r}', n, gp))
                        add(f'V-P3|{r}|{n}', cond, i, *grv.record_features(N[i], cond, f'P3_{r}', n, gp, cands_p1=cd))
                        add(f'V-P3o|{r}|{n}', cond, i, *grv.record_features(N[i], cond, f'P3o_{r}', n, gp, cands_p1=cd))
                for n in FT:
                    for r in RESTORERS:
                        add(f'GRV|{r}|{n}', cond, i, *grv.record_features(G[i], cond, f'P3e_{r}', n, G[i]['gate_p'][n]))
            del G, N
        out = {'version': 1, 'fit_on': 'WIDER val, 200 images x 14 conditions, non-LL', 'fppi_budget': A.FPPI_BUDGET,
               'e3_gates': META['e3_gates'], 'commit': META['commit'], 'models': {}}
        for key in sorted(X):
            Xk, Yk = np.concatenate(X[key]), np.concatenate(Y[key])
            m = grv.fit(Xk, Yk, grv.NO_BIC if key.startswith('V-P1') else grv.ALL)
            recs_k = [E.match_image(grv.rescore(m, d, f), *WGT[i]) for i, d, f in DD[key]]
            m['tau'] = E.threshold_at_fppi(recs_k, A.FPPI_BUDGET)
            out['models'][key] = m
        FROZEN.write_text(json.dumps(out, indent=1))
    except Exception:
        status = 'ERROR in the fitting part: see the text below'
        traceback.print_exc()
'''),
    code(r'''
# STATUS
print('=' * 70)
prog = study.progress_table(OUTD, TAG, list(degrade.CONDITIONS), 200)
if FROZEN.exists():
    fz = json.loads(FROZEN.read_text())
    print('STATUS: GRV VERIFY MODELS FROZEN |', len(fz['models']), 'models')
    for k, m in fz['models'].items():
        print(f"  {k:38s} n {m['n']:7d} pos {m['n_pos']:6d} tau {m['tau']:.3f} coef {[round(c, 2) for c in m['coef']]}")
else:
    print('STATUS:', status if not DONE else 'unknown')
    print(f'this session: {(time.time() - t_run) / 3600:.1f} h; images skipped because of an error: {errors}')
print('val images done:', int(prog.done.sum()), 'of', 200 * 14)
print('=' * 70)
if AUTO_DISCONNECT:
    from google.colab import drive, runtime
    drive.flush_and_unmount()   # finish writing every file to Drive before the runtime goes away
    runtime.unassign()
'''),
]

NB["19c_grv_test.ipynb"] = [
    md("""
# 19c — GRV on the test data (DECISIONS 10.10 E)

Runs the gated restoration arms **P3e** (GFPGAN, CodeFormer w 0.5; the frozen 19a gate picks the candidates)
with P1, for the 3 pretrained and the 2 fine-tuned detectors, logging every candidate's gate probability:
WIDER **test** (600 x 14, LL_ arms on low light), ChokePoint (`real_s2`, `real_down4_s4`) and DARK FACE (LL_).
**ChokePoint x8** (`real_down8_s4`, post-hoc label): every arm (P0-P3g, P4, P3e) for the pretrained
detectors, P1 + P3e for the fine-tuned ones. The Verify step (frozen in 19b) is applied later in 16c;
this notebook computes no metric.

Order: ChokePoint x8, ChokePoint, DARK FACE, WIDER test (the longest). Saved after every image, resumable:
if it stops at the time limit, open it again and **Run all**; it continues where it stopped.

**How to run:** Runtime type **L4**. **Run all.** About 12-15 hours. Check: the check lines, the
speed-check line and the final STATUS block.
"""),
    BOOT, INSTALL,
    code(r'''
# Settings
JOBS_ON = ('chokepoint_test_x8', 'chokepoint_test_x8_e2', 'chokepoint_test_grv', 'darkface_test_grv', 'wider_test_grv')
HOURS = 20               # most this session may run (resumable: Run all again to continue)
MAX_HOURS = 20           # stop after the speed check if the estimate is longer
ALLOW_LONG = False       # set True only after checking the time estimate
AUTO_DISCONNECT = True
'''),
    code(r'''
# Load data, detectors, restorers, frozen gates and rules (about 5-10 minutes)
!pip install -q thop seaborn
import hashlib, json, subprocess, time, traceback, zipfile, cv2, numpy as np, pandas as pd, torch
from pathlib import Path
from tqdm.auto import tqdm
from frcd import colab, datasets, degrade, detectors, gate, restore, study, wider_official, chokepoint as cp
from frcd.offtheshelf import WholeImageRestorer
from frcd.pipeline import run_image

assert torch.cuda.is_available(), 'needs a GPU runtime: Runtime -> Change runtime type -> L4'
print(torch.cuda.get_device_name(0))
dirs = colab.drive_dirs()
OUTD = dirs['outputs'] / 'study_v1'

# frozen files: E3 gates (19a) and GRV verify models (19b) must be on GitHub and equal to the Drive copies
E3 = dirs['outputs'] / 'e3_v1'
FZ = json.loads(Path('configs/frozen/e3_gate_v1.json').read_text())
assert FZ == json.loads((E3 / 'e3_gate_v1.json').read_text()), 'E3 gate file on Drive differs from GitHub'
GV = json.loads(Path('configs/frozen/grv_v1.json').read_text())
assert GV == json.loads((dirs['outputs'] / 'grv_v1' / 'grv_v1.json').read_text()), 'GRV file on Drive differs from GitHub'
PRE = ('retinaface_r50', 'scrfd_10g', 'yolo5face_m')
FT = ('retinaface_r50_e2', 'yolo5face_m_e2')
GATES = {}
for n in PRE:
    g = FZ['gates'][n]
    assert detectors.sha256_file(E3 / g['weights']) == g['sha256'], f'{n}: gate weights changed'
    GATES[n] = gate.Gate(torch.load(E3 / g['weights'], map_location='cpu', weights_only=False), g['threshold'], device='cuda')
GATES['retinaface_r50_e2'], GATES['yolo5face_m_e2'] = GATES['retinaface_r50'], GATES['yolo5face_m']
RULES_FILE = 'configs/frozen/h7_rules_v1.json'
assert hashlib.sha256(open(RULES_FILE, 'rb').read()).hexdigest() == 'f253225533b3da1a5a63cf9990e22cbed5ed74800c9b3469518fc9ac7c6e7bc6', 'H7 rules file changed'

# ChokePoint (our boxes) and DARK FACE: test split only
A_ = dirs['outputs'] / 'chokepoint_annot'
PKG = Path('/content/review_pkg')
if not (PKG / 'manifest_v1.csv').exists():
    with zipfile.ZipFile(A_ / 'package_v1.zip') as z:
        z.extractall(PKG)
FIN = Path('/content/final_v1_labels')
if not FIN.exists():
    with zipfile.ZipFile(A_ / 'final_v1' / 'labels_final_v1.zip') as z:
        z.extractall(FIN)
gtc = pd.read_csv(A_ / 'final_v1' / 'gt_final_v1.csv')
crec = cp.load_reviewed(FIN, gtc)
assert len(crec) == 623, len(crec)
CGT = {r['image_id']: (r['boxes'], r['ignore']) for r in crec}
g_ = gtc[gtc.split == 'test']
cman = pd.DataFrame({'image_id': g_.image.str[:-4].tolist(), 'file': g_.image.tolist()})
assert len(cman) == 503
DF = colab.darkface_local()
drecs = datasets.load_darkface(DF['images'], DF['labels'])
DGT = {r['image_id']: (r['boxes'], r['ignore']) for r in drecs}
dsub = pd.read_csv(dirs['outputs'] / 'manifests' / 'darkface_subset_v1.csv')
dman = dsub[dsub.split == 'test'][['image_id', 'file']].reset_index(drop=True)
assert len(dman) == 452

# WIDER val (check only) and test
W = colab.wider_local()
recs = datasets.load_wider_annotations(W['gt_txt'])
gt_off = wider_official.load_gt(wider_official.download_gt(dirs['datasets'] / 'wider_face' / 'eval_gt'))
print(datasets.apply_wider_keep(recs, gt_off, 'hard'))
WGT = {r['image_id']: (r['boxes'], r['ignore']) for r in recs}
FILES = {r['image_id']: r['file'] for r in recs}
sub = pd.read_csv(dirs['outputs'] / 'manifests' / 'wider_subset_v2.csv')
VIDS, wids = sorted(sub[sub.split == 'val'].image_id), sub[sub.split == 'test'].image_id.tolist()
assert len(VIDS) == 200 and len(wids) == 600
wman = pd.DataFrame({'image_id': wids, 'file': [FILES[i] for i in wids]})

colab.get_yolo5face()
DPRE = {n: detectors.build_detector(n, dirs['weights'], use_gpu=True) for n in PRE}
DFT = {n: detectors.build_e2_detector(n, dirs['weights'], dirs['outputs'] / 'e2_v1', use_gpu=True) for n in FT}
DALL = {**DPRE, **DFT}
MODELS = {'esr2': restore.RealESRGAN(2, dirs['weights']), 'esr4': restore.RealESRGAN(4, dirs['weights']),
          'gfpgan': restore.FaceRestorer('gfpgan', dirs['weights']),
          'codeformer': restore.FaceRestorer('codeformer', dirs['weights']),
          'zerodce': restore.ZeroDCE(dirs['weights']), 'e3_gates': GATES,
          'h7_rules': json.load(open(RULES_FILE))}
BG = restore.RealESRGAN(2, dirs['weights'], half=True, tile=400)      # GFPGAN's official background upsampler
MODELS['p4_gfpgan'] = WholeImageRestorer('gfpgan', dirs['weights'], face=MODELS['gfpgan'], bg=BG)
MODELS['p4_codeformer'] = WholeImageRestorer('codeformer', dirs['weights'], w=0.5, face=MODELS['codeformer'], bg=BG)
GRV_ARMS = ('P1', 'P3e_gfpgan', 'P3e_codeformer_0.5')
CORE = ('P0', 'P1', 'P2', 'P3_gfpgan', 'P3_codeformer_0.5', 'P3o_gfpgan', 'P3o_codeformer_0.5',
        'P3g_gfpgan', 'P3g_codeformer_0.5', 'P4_gfpgan', 'P4_codeformer', 'P3e_gfpgan', 'P3e_codeformer_0.5')
R = detectors.MAX_SIDE_REAL
# (tag, manifest, image folder, ground truth, conditions, detectors, arms, detector max side)
ALL_JOBS = {
    'chokepoint_test_x8': ('chokepoint_test_x8', cman, PKG / 'images', CGT, ['real_down8_s4'], DPRE, CORE, R),
    'chokepoint_test_x8_e2': ('chokepoint_test_x8_e2', cman, PKG / 'images', CGT, ['real_down8_s4'], DFT, GRV_ARMS, R),
    'chokepoint_test_grv': ('chokepoint_test_grv', cman, PKG / 'images', CGT, ['real_s2', 'real_down4_s4'], DALL, GRV_ARMS, R),
    'darkface_test_grv': ('darkface_test_grv', dman, DF['images'], DGT, ['real_lowlight_s2'], DALL, GRV_ARMS, R),
    'wider_test_grv': ('wider_test_grv', wman, W['images'], WGT, list(degrade.CONDITIONS), DALL, GRV_ARMS, detectors.MAX_SIDE),
}
JOBS = [ALL_JOBS[k] for k in JOBS_ON]
for tag, man, root, gt, conds, dets, arms, ms in JOBS:
    miss = [f for f in man.file if not (Path(root) / f).exists()]
    assert not miss, f'{tag}: {len(miss)} images missing, e.g. {miss[:3]}'
    assert all(i in gt for i in man.image_id), f'{tag}: ground truth missing'
    print(f'{tag}: {len(man)} images x {len(conds)} conditions; detectors {list(dets)}; {len(arms)} arms')
META = {'commit': subprocess.run(['git', 'log', '-1', '--format=%H'], capture_output=True, text=True).stdout.strip(),
        'protocol': 'DECISIONS 10.10 E (19c)', 'e3_gates': {n: FZ['gates'][n]['sha256'] for n in PRE},
        'detector_weights': {n: getattr(d, 'weights', None) for n, d in DALL.items()}, 'gpu': torch.cuda.get_device_name(0)}
print('ready:', len(JOBS), 'jobs')
'''),
    code(r'''
# Checks before any image is saved:
# (1) a WIDER val image-condition gives exactly 19b's logged P1 / P3e detections and gate probabilities;
# (2) the x8 condition restores faces in P3e and P4 on a ChokePoint frame (picture below).
for d in DALL.values():
    d.max_side = detectors.MAX_SIDE
i0 = VIDS[0]
o = run_image(cv2.imread(str(W['images'] / FILES[i0])), 's4_blur', i0, DALL, MODELS, arms=GRV_ARMS, gt=WGT[i0])
L = study.read_condition(OUTD, 'wider_val_grv', 's4_blur')[i0]
from frcd.checks import similar
# Colab's software can change between sessions (PyTorch / cuDNN builds), so detections are not bit-identical
# to 19b's. The check that must pass: P1 detections match 19b closely (same code, weights and images).
# Gate probabilities and P3e are printed for information: a small change in P1 can flip a candidate near a
# cut-off, which then changes what is restored.
import platform
print('environment:', torch.cuda.get_device_name(0), '| torch', torch.__version__, '| cuDNN', torch.backends.cudnn.version(),
      '| python', platform.python_version())
c_p1 = {n: similar(L['dets'][f'P1|{n}'], o['dets'][('P1', n)], floor=0.3, iou_min=0.8, dscore=0.05) for n in DALL}
print('check 1 (must pass): P1 detections match 19b (boxes >= 0.3: IoU >= 0.8, score within 0.05):')
for n, (ok_, info_) in c_p1.items():
    print(f'   {n}: {ok_} {info_}')
for n in DALL:
    a_, b_ = np.asarray(L['gate_p'][n], float), np.asarray(o['gate_p'][n], float)
    k_ = min(len(a_), len(b_))
    print(f'   info, gate probabilities {n}: {len(a_)} vs {len(b_)} candidates, largest difference among the first {k_}: '
          f'{np.abs(a_[:k_] - b_[:k_]).max(initial=0):.4f}')
print('   info, restored counts 19b vs now:', {k: (L['gated_n'].get(k), v) for k, v in o['gated_n'].items()})
for a in GRV_ARMS[1:]:
    for n in DALL:
        print(f'   info, {a}|{n}:', similar(L['dets'][f'{a}|{n}'], o['dets'][(a, n)])[1])
ok1 = all(v[0] for v in c_p1.values())
print('check 1: P1 matches 19b:', ok1)
assert ok1, 'P1 differs from 19b: see the check 1 lines'
for d in DALL.values():
    d.max_side = R
def face_h(i):
    b, ign = CGT[i]
    return max([b[k, 3] - b[k, 1] for k in range(len(b)) if not ign[k]], default=0)
iid = max(cman.image_id, key=face_h)
img = cv2.imread(str(PKG / 'images' / cman.file[cman.image_id == iid].iloc[0]))
o8 = run_image(img, 'real_down8_s4', iid, DPRE, MODELS, arms=CORE, gt=CGT[iid])
print('check 2: x8 frame', o8['lr_hw'], '| P3e restored:', {k: v for k, v in o8['gated_n'].items() if 'P3e' in k},
      '| P4 faces:', o8['p4_faces'])
import matplotlib.pyplot as plt
lr8 = cv2.resize(img, (round(img.shape[1] / 8), round(img.shape[0] / 8)), interpolation=cv2.INTER_AREA)
plt.figure(figsize=(12, 4)); plt.imshow(np.hstack([img, cv2.resize(lr8, img.shape[1::-1], interpolation=cv2.INTER_CUBIC)])[..., ::-1])
plt.axis('off'); plt.title('ChokePoint frame | shrunk 8x, then bicubic back (what x8 means)'); plt.show()
'''),
    code(r'''
# Speed check (nothing is saved): one image per job, then an estimate for everything left
sec, left_h = {}, 0.0
for tag, man, root, gt, conds, dets, arms, ms in JOBS:
    for d in dets.values():
        d.max_side = ms
    iid = man.image_id.iloc[len(man) // 2]
    img = cv2.imread(str(Path(root) / man.file[man.image_id == iid].iloc[0]))
    kinds = {}
    for c in conds:
        kinds.setdefault('lowlight' in c, c)
    t_kind = {}
    for ll, c in kinds.items():
        extra = tuple('LL_' + a for a in arms) if ll else ()
        t0 = time.time()
        _ = run_image(img, c, iid, dets, MODELS, arms=arms + extra, sync=torch.cuda.synchronize, gt=gt[iid])
        t_kind[ll] = time.time() - t0 + 0.05
    ids_ = man.image_id.tolist()
    left = sum((len(man) - study.count_done(OUTD, tag, cc, ids_)) * t_kind['lowlight' in cc] for cc in conds)
    sec[tag] = np.mean(list(t_kind.values()))
    left_h += left / 3600
print('speed check: ' + ', '.join(f'{t} {s:.1f} s/image' for t, s in sec.items()) +
      f' -> about {left_h:.1f} h, about {left_h * 2.73:.0f} units on L4')
if left_h > MAX_HOURS and not ALLOW_LONG:
    raise RuntimeError(f'STOPPED before the real run: {left_h:.1f} h is above MAX_HOURS = {MAX_HOURS}. '
                       'Now use Runtime -> Disconnect and delete runtime.')
'''),
    code(r'''
# The real run: every job in order. When it ends it prints a summary, saves progress and disconnects.
t_run = time.time()
status, errors, tables = 'finished', 0, []
try:
    for tag, man, root, gt, conds, dets, arms, ms in JOBS:
        for d in dets.values():
            d.max_side = ms
        ids = man.image_id.tolist()
        for attempt in (1, 2):   # pass 2 only redoes images whose saved line was lost (rare)
            counts = study.run_shard(man, root, OUTD, tag, conds, dets, MODELS, arms, 0, 1, 'own', False,
                                     torch.cuda.synchronize, tqdm, HOURS * 3600 - (time.time() - t_run),
                                     gt=gt, meta=META)
            errors += counts.get('errors', 0)
            missing = sum(len(ids) - study.count_done(OUTD, tag, c, ids) for c in conds)
            if counts.get('stopped_early') or not missing:
                break
            print(f'{tag} pass {attempt}: {missing} image-conditions not saved; redoing them')
        if counts.get('stopped_early'):
            status = 'STOPPED at the time limit: run all again to continue'
            break
except Exception:
    status = 'ERROR: see the text below'
    traceback.print_exc()
for tag, man, root, gt, conds, dets, arms, ms in JOBS:
    t = study.progress_table(OUTD, tag, conds, len(man)).assign(job=tag)
    if (OUTD / tag).exists():
        t.to_csv(OUTD / tag / 'progress_shard0of1.csv', index=False)
    tables.append(t)
prog = pd.concat(tables)[['job', 'cond', 'done', 'of', 'percent']]
print('=' * 70)
print('STATUS:', status)
print(f'this session: {(time.time() - t_run) / 3600:.1f} h; images skipped because of an error: {errors}')
display(prog)
print('done:', int(prog.done.sum()), 'of', int(prog.of.sum()), 'image-conditions')
print('=' * 70)
if AUTO_DISCONNECT:
    from google.colab import drive, runtime
    drive.flush_and_unmount()   # finish writing every file to Drive before the runtime goes away
    runtime.unassign()
'''),
]

NB["21_test_b.ipynb"] = [
    md("""
# 21 — Test-B: a second, fresh test set (DECISIONS 10.10 E)

**600 new WIDER val images** that were never used (not among the 800 of `wider_subset_v2`), chosen by the same
face-size-stratified rule with seed `testB_v1`, 14 conditions. Pretrained detectors: P0, P1, P2, P3, P3o, P3e
(GFPGAN and CodeFormer w 0.5; LL_ arms on low light; P3o and P3e paste the crops already restored for P3).
Fine-tuned detectors: P1 (+LL_P1). It is the replication set: results are reported separately from test-A.
Compute rule fixed beforehand: the largest of 600 / 400 / 300 / 200 images whose first speed-check estimate is at most 16 L4-hours.

Saved after every image, resumable: if it stops (time limit or units), open it again and **Run all**.

**How to run:** Runtime type **L4**. **Run all.** About 15-24 hours, probably two sessions. Check: the
check lines, the speed-check lines and the STATUS block of each session.
"""),
    BOOT, INSTALL,
    code(r'''
# Settings
HOURS = 22               # most this session may run (the run continues in the next session)
AUTO_DISCONNECT = True
'''),
    code(r'''
# Load data, detectors, restorers and the frozen gates; choose the test-B images (about 5-10 minutes)
!pip install -q thop seaborn
import hashlib, json, subprocess, time, traceback, cv2, numpy as np, pandas as pd, torch
from pathlib import Path
from tqdm.auto import tqdm
from frcd import colab, datasets, degrade, detectors, gate, restore, study, wider_official
from frcd.pipeline import run_image

assert torch.cuda.is_available(), 'needs a GPU runtime: Runtime -> Change runtime type -> L4'
print(torch.cuda.get_device_name(0))
dirs = colab.drive_dirs()
OUTD = dirs['outputs'] / 'study_v1'
MAN = dirs['outputs'] / 'manifests'

E3 = dirs['outputs'] / 'e3_v1'
FZ = json.loads(Path('configs/frozen/e3_gate_v1.json').read_text())
assert FZ == json.loads((E3 / 'e3_gate_v1.json').read_text()), 'E3 gate file on Drive differs from GitHub'
PRE = ('retinaface_r50', 'scrfd_10g', 'yolo5face_m')
FT = ('retinaface_r50_e2', 'yolo5face_m_e2')
GATES = {}
for n in PRE:
    g = FZ['gates'][n]
    assert detectors.sha256_file(E3 / g['weights']) == g['sha256'], f'{n}: gate weights changed'
    GATES[n] = gate.Gate(torch.load(E3 / g['weights'], map_location='cpu', weights_only=False), g['threshold'], device='cuda')

W = colab.wider_local()
recs = datasets.load_wider_annotations(W['gt_txt'])
gt_off = wider_official.load_gt(wider_official.download_gt(dirs['datasets'] / 'wider_face' / 'eval_gt'))
info = datasets.apply_wider_keep(recs, gt_off, 'hard')
print(info)
WGT = {r['image_id']: (r['boxes'], r['ignore']) for r in recs}
FILES = {r['image_id']: r['file'] for r in recs}
sub = pd.read_csv(MAN / 'wider_subset_v2.csv')
USED = set(sub.image_id)
assert len(USED) == 800
SEED = datasets.stable_seed('testB_v1')
def choose(n):
    pool = [r for r in recs if r['image_id'] not in USED]
    return datasets.select_wider_subset(pool, n_total=n, n_val=0, max_faces=60, seed=SEED)
SIZE = MAN / 'wider_testB_size.json'
N_B = json.loads(SIZE.read_text())['n'] if SIZE.exists() else 600
tb = choose(N_B)
f = MAN / f'wider_testB_v1_n{N_B}.csv'
if f.exists():
    assert pd.read_csv(f).image_id.tolist() == tb.image_id.tolist(), 'test-B manifest on Drive differs'
else:
    tb.to_csv(f, index=False)
assert not (set(tb.image_id) & USED) and len(tb) == N_B
print(f'test-B: {len(tb)} images ({"fixed earlier" if SIZE.exists() else "size not fixed yet"}), '
      f'{int(tb.n_faces.sum())} faces; none of them in wider_subset_v2')
bman = tb[['image_id', 'file']].reset_index(drop=True)
twids = sorted(sub[sub.split == 'test'].image_id)

colab.get_yolo5face()
DPRE = {n: detectors.build_detector(n, dirs['weights'], use_gpu=True) for n in PRE}
DFT = {n: detectors.build_e2_detector(n, dirs['weights'], dirs['outputs'] / 'e2_v1', use_gpu=True) for n in FT}
for d in list(DPRE.values()) + list(DFT.values()):
    d.max_side = detectors.MAX_SIDE
MODELS = {'esr2': restore.RealESRGAN(2, dirs['weights']), 'esr4': restore.RealESRGAN(4, dirs['weights']),
          'gfpgan': restore.FaceRestorer('gfpgan', dirs['weights']),
          'codeformer': restore.FaceRestorer('codeformer', dirs['weights']),
          'zerodce': restore.ZeroDCE(dirs['weights']), 'e3_gates': GATES, 'reuse_p3_crops': True}
ARMS = ('P0', 'P1', 'P2', 'P3_gfpgan', 'P3_codeformer_0.5', 'P3o_gfpgan', 'P3o_codeformer_0.5',
        'P3e_gfpgan', 'P3e_codeformer_0.5')                 # P3 first: P3o / P3e reuse its crops
JOBS = [('wider_testB_e2', DFT, ('P1',)), ('wider_testB', DPRE, ARMS)]
META = {'commit': subprocess.run(['git', 'log', '-1', '--format=%H'], capture_output=True, text=True).stdout.strip(),
        'protocol': 'DECISIONS 10.10 E (test-B)', 'e3_gates': {n: FZ['gates'][n]['sha256'] for n in PRE},
        'manifest': f.name, 'detector_weights': {n: getattr(d, 'weights', None) for n, d in {**DPRE, **DFT}.items()},
        'gpu': torch.cuda.get_device_name(0)}
print('ready')
'''),
    code(r'''
# Checks before any test-B image is saved, on a test-A image (s4_blur; detection logs only, nothing scored):
# (1) P1 identical to notebook 12 (pretrained) and 18c (fine-tuned);
# (2) P3o with reused P3 crops gives notebook 12's P3o detections (up to GPU rounding of the restored images).
t0_ = twids[0]
img0 = cv2.imread(str(W['images'] / FILES[t0_]))
o = run_image(img0, 's4_blur', t0_, DPRE, MODELS, arms=('P1', 'P3_gfpgan', 'P3o_gfpgan'), gt=WGT[t0_])
oe = run_image(img0, 's4_blur', t0_, DFT, MODELS, arms=('P1',))
L12 = study.read_condition(OUTD, 'wider_test', 's4_blur')[t0_]
L18 = study.read_condition(OUTD, 'wider_test_e2', 's4_blur')[t0_]
def same(a, b, floor=0.0, atol=1e-3):
    a, b = np.asarray(a, float).reshape(-1, 5), np.asarray(b, float).reshape(-1, 5)
    a, b = a[a[:, 4] >= floor], b[b[:, 4] >= floor]
    return a.shape == b.shape and np.allclose(a, b, atol=atol)
from frcd.checks import similar
import platform
print('environment:', torch.cuda.get_device_name(0), '| torch', torch.__version__, '| cuDNN', torch.backends.cudnn.version(),
      '| python', platform.python_version())
# Colab's software can change between sessions, so detections are compared closely, not bit for bit.
c1 = {n: similar(L12['dets'][f'P1|{n}'], o['dets'][('P1', n)], floor=0.3, iou_min=0.8, dscore=0.05) for n in PRE}
c1.update({n: similar(L18['dets'][f'P1|{n}'], oe['dets'][('P1', n)], floor=0.3, iou_min=0.8, dscore=0.05) for n in FT})
c2 = {n: similar(L12['dets'][f'P3o_gfpgan|{n}'], o['dets'][('P3o_gfpgan', n)])[1] for n in PRE}
print('check 1 (must pass): P1 matches notebooks 12 / 18c (boxes >= 0.3: IoU >= 0.8, score within 0.05):', c1)
print('   info, P3o with reused crops vs notebook 12:', c2, '| reused:', o.get('reused'))
assert all(v[0] for v in c1.values()), 'P1 differs'
'''),
    code(r'''
# Speed check (nothing is saved). In the first session it also fixes the test-B size (600, or 400 if > 24 h).
sec = {}
iid = bman.image_id.iloc[len(bman) // 2]
img = cv2.imread(str(W['images'] / FILES[iid]))
for tag, dets, arms in JOBS:
    t = {}
    for ll, c in ((False, 's4_blur'), (True, 's2_lowlight')):
        a = arms + (tuple('LL_' + x for x in arms) if ll else ())
        _ = run_image(img, c, iid, dets, MODELS, arms=a, gt=WGT[iid]) if not t else None    # warm-up once
        t0 = time.time()
        _ = run_image(img, c, iid, dets, MODELS, arms=a, sync=torch.cuda.synchronize, gt=WGT[iid])
        t[ll] = time.time() - t0 + 0.05
    sec[tag] = t
def hours_left(ids):
    h = 0.0
    for tag, dets, arms in JOBS:
        for c in degrade.CONDITIONS:
            h += (len(ids) - study.count_done(OUTD, tag, c, ids)) * sec[tag]['lowlight' in c] / 3600
    return h
est = hours_left(bman.image_id.tolist())
print('speed check: ' + ', '.join(f"{t} {v[False]:.1f} s/image ({v[True]:.1f} low light)" for t, v in sec.items()) +
      f' -> about {est:.1f} h left, about {est * 2.73:.0f} units on L4')
if not SIZE.exists():
    # DECISIONS 10.10 G (compute budget): the largest of 600 / 400 / 300 / 200 images whose estimate is <= 16 L4-hours
    fits = [n for n in (600, 400, 300, 200) if est * n / N_B <= 16]
    n_new = fits[0] if fits else 200
    SIZE.write_text(json.dumps({'n': n_new, 'estimate_h_for_600': round(est * 600 / N_B, 2), 'rule': 'DECISIONS 10.10 G',
                                'time': time.strftime('%Y-%m-%d %H:%M:%S')}))
    print(f'test-B size fixed: {n_new} images (largest of 600/400/300/200 with an estimate <= 16 L4-hours)')
    if n_new != N_B:
        raise RuntimeError(f'Test-B size fixed at {n_new}: please Run all again (nothing was saved).')
'''),
    code(r'''
# The real run (resumable). When it ends it prints a summary, saves progress and disconnects.
t_run = time.time()
status, errors, tables = 'finished', 0, []
ids = bman.image_id.tolist()
try:
    for tag, dets, arms in JOBS:
        for attempt in (1, 2):
            counts = study.run_shard(bman, W['images'], OUTD, tag, list(degrade.CONDITIONS), dets, MODELS, arms, 0, 1,
                                     'own', False, torch.cuda.synchronize, tqdm, HOURS * 3600 - (time.time() - t_run),
                                     gt=WGT, meta=META)
            errors += counts.get('errors', 0)
            missing = sum(len(ids) - study.count_done(OUTD, tag, c, ids) for c in degrade.CONDITIONS)
            if counts.get('stopped_early') or not missing:
                break
            print(f'{tag} pass {attempt}: {missing} image-conditions not saved; redoing them')
        if counts.get('stopped_early'):
            status = 'STOPPED at the time limit: run all again to continue'
            break
except Exception:
    status = 'ERROR: see the text below'
    traceback.print_exc()
for tag, dets, arms in JOBS:
    t = study.progress_table(OUTD, tag, list(degrade.CONDITIONS), len(bman)).assign(job=tag)
    if (OUTD / tag).exists():
        t.to_csv(OUTD / tag / 'progress_shard0of1.csv', index=False)
    tables.append(t)
prog = pd.concat(tables)[['job', 'cond', 'done', 'of', 'percent']]
print('=' * 70)
print('STATUS:', status)
print(f'this session: {(time.time() - t_run) / 3600:.1f} h; images skipped because of an error: {errors}')
display(prog)
print('done:', int(prog.done.sum()), 'of', int(prog.of.sum()), 'image-conditions')
print('=' * 70)
if AUTO_DISCONNECT:
    from google.colab import drive, runtime
    drive.flush_and_unmount()   # finish writing every file to Drive before the runtime goes away
    runtime.unassign()
'''),
]

NB["16c_final_analysis.ipynb"] = [
    md('''
# 16c — Final analysis: GRV, G1-G5, fine-tuned detectors, P3e, E1, test-B and real data (no GPU)

Follows DECISIONS 10.9 D/E/F/H and 10.10 A-H, all written before these results. Uses only the frozen files in
`configs/frozen/` and the run logs; nothing is fitted on test images.
- **Check (must pass):** the scoring code re-derives every frozen threshold (3 pretrained, 2 fine-tuned,
  25 verify models) from the validation logs. If one differs, the notebook stops before any test image is scored.
- **E1 floors** are chosen on validation (10.9 D) and saved before any test cell runs.
- **Test-A** (600 WIDER test images x 14 conditions): notebooks 12 (P0-P3g), 20 (P4), 19c (P3e, gate), 18c (E2).
- **Test-B** (400 new images x 14, notebook 21): the same tables, reported separately (never pooled).
- **Real data:** ChokePoint s2 / x4 / x8 and DARK FACE (descriptive, with CIs).
- Every image-condition and every pipeline must be present, or the notebook stops and says what is missing.

**How to run:** Runtime type **CPU**, and **High-RAM** if offered (no GPU needed). **Run all.** About 2-4 hours.
You can close the tab. If Colab disconnects, press Run all again: finished conditions are kept in Drive
(`analysis_v1/final/cache`) and are not computed again.
At the end, the results are in `analysis_v1/final/SUMMARY.txt` on Drive and in the SUMMARY cell.
'''),
    BOOT,
    code(r'''
!pip install -q -e . --no-deps
'''),
    code(r'''
# Setup (about 1 minute)
import json, hashlib, os, pickle, platform, subprocess, time, zipfile, numpy as np, pandas as pd
from pathlib import Path
from frcd import analysis as A, colab, datasets, degrade, evaluate as E, stats as S, study, wider_official
from frcd import testanalysis as T, grvanalysis as G, chokepoint as cp, quality as Q

T_START = time.time()
N_BOOT = 1000
COMMIT = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
# cache key: the last commit that changed the analysis code or the frozen files (a notebook text change keeps the cache)
CODE = subprocess.run(['git', 'log', '-1', '--format=%H', '--', 'src/frcd', 'configs/frozen'], capture_output=True, text=True).stdout.strip()
dirs = colab.drive_dirs()
OUTD = dirs['outputs'] / 'study_v1'
OUTF = dirs['outputs'] / 'analysis_v1' / 'final'
CACHE = OUTF / 'cache'
CACHE.mkdir(parents=True, exist_ok=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
FROZEN = {n: f'configs/frozen/{n}' for n in ('operating_thresholds_v1.json', 'operating_thresholds_e2_v1.json',
                                               'grv_v1.json', 'e3_gate_v1.json', 'h7_rules_v1.json')}
SHAS = {n: sha(p) for n, p in FROZEN.items()}
assert SHAS['operating_thresholds_v1.json'] == '8db566671545f8c526e221f8f9d9a1953d9b721634a0292d0de744bb480d3bac', 'thresholds file changed'
assert SHAS['h7_rules_v1.json'] == 'f253225533b3da1a5a63cf9990e22cbed5ed74800c9b3469518fc9ac7c6e7bc6', 'H7 rules file changed'
TAUS = json.load(open(FROZEN['operating_thresholds_v1.json']))['taus']
TAUS_E2 = json.load(open(FROZEN['operating_thresholds_e2_v1.json']))['taus']
GV = json.load(open(FROZEN['grv_v1.json']))
assert GV == json.loads((dirs['outputs'] / 'grv_v1' / 'grv_v1.json').read_text()), 'GRV file on Drive differs from GitHub'
MODELS = GV['models']
assert len(MODELS) == 25
tau = lambda key: G.tau_of(key, TAUS, TAUS_E2, MODELS)

base = colab.extract_local(dirs['datasets'] / 'wider_face' / 'wider_face_split.zip', 'wider_val')
recs_gt = datasets.load_wider_annotations(base / 'wider_face_split' / 'wider_face_val_bbx_gt.txt')
gt_off = wider_official.load_gt(wider_official.download_gt(dirs['datasets'] / 'wider_face' / 'eval_gt'))
print(datasets.apply_wider_keep(recs_gt, gt_off, 'hard'))
GT = {r['image_id']: (r['boxes'], r['ignore']) for r in recs_gt}
sub = pd.read_csv(dirs['outputs'] / 'manifests' / 'wider_subset_v2.csv')
IDS_V = sorted(sub[sub.split == 'val'].image_id)
IDS_A = sorted(sub[sub.split == 'test'].image_id)
SIZE = json.loads((dirs['outputs'] / 'manifests' / 'wider_testB_size.json').read_text())
IDS_B = sorted(pd.read_csv(dirs['outputs'] / 'manifests' / f"wider_testB_v1_n{SIZE['n']}.csv").image_id)
assert len(IDS_V) == 200 and len(IDS_A) == 600 and len(IDS_B) == SIZE['n'] == 400
assert not set(IDS_B) & (set(IDS_A) | set(IDS_V)), 'test-B overlaps the 800-image subset'

R_ = G.RESTORERS
CORE = ('P0', 'P1', 'P2') + tuple(f'{a}_{r}' for a in ('P3', 'P3o') for r in R_)
GRVK = ('P1s', 'VP1') + tuple(f'{a}_{r}' for a in ('P3e', 'GRV', 'VP3', 'VP3o', 'E1P3', 'E1P3e') for r in R_)
E2GRV = G.keys(('E2s',) + tuple(f'{a}_{r}' for a in ('E2P3e', 'E2GRV') for r in R_), G.FT)
NEED_B = G.keys(CORE + GRVK) + G.keys(('E2',), G.FT)                    # test-B: fine-tuned detectors P1 only (10.10 E)
NEED_A = NEED_B + G.keys(tuple(f'{a}_{r}' for a in ('P3g', 'E1P3g') for r in R_) + G.P4_ARMS + tuple('E1' + a for a in G.P4_ARMS)) + E2GRV
HAL_ARMS = [f'{a}_{r}' for a in ('P3', 'P3o', 'P3g', 'P3e', 'GRV', 'VP3', 'VP3o', 'E1P3', 'E1P3e') for r in R_] + list(G.P4_ARMS)

NO_P4 = {}                    # data sets scored without the P4 arms (DECISIONS 10.10 I), name -> images present

def read_tags(tags, cond, ids, name):
    """Logs of one condition for several tags; stops if any image is missing. Only exception: the DARK FACE
    P4 log (written before the chunk-file fix, Drive lost lines): if incomplete, P4 is left out there."""
    L = {}
    for k, tag in tags.items():
        if tag is None:
            continue
        d = study.read_condition(OUTD, tag, cond)
        miss = [i for i in ids if i not in d]
        if miss and tag == 'darkface_test_p4':
            NO_P4[name] = len(ids) - len(miss)
            print(f'NOTE: {tag} has {NO_P4[name]} of {len(ids)} images: DARK FACE is scored without P4')
            L[k] = {i: {'dets': {}} for i in ids}
            continue
        assert not miss, f'{name} {cond}: {len(miss)} of {len(ids)} images missing in {tag} (e.g. {miss[:3]})'
        L[k] = d
    return L

def log_bytes(tags, cond):
    return {t: sum(p.stat().st_size for p in (OUTD / t / cond).glob('shard*.jsonl')) for t in tags.values() if t}

def cached(name, cond, key, fn):
    """Result of fn() for one condition, kept in Drive; reused only if code, inputs and settings are the same."""
    f = CACHE / f'{name}_{cond}.pkl'
    if f.exists():
        try:
            d = pickle.loads(f.read_bytes())
            if d['key'] == key:
                return d['res'], True
        except Exception:
            pass
    res = fn()
    tmp = f.with_name(f.name + '.tmp')
    tmp.write_bytes(pickle.dumps({'key': key, 'res': res}))
    os.replace(tmp, f)
    return res, False

def need_check(M, ids, need, cond, name):
    if name in NO_P4:
        need = [k for k in need if 'P4_' not in k]
    nd = need + (['LL_' + k for k in need] if 'lowlight' in cond else [])
    bad = [k for k in nd if not all(k in M[i]['dets'] for i in ids)]
    assert not bad, f'{name} {cond}: pipelines missing in some images: {bad[:6]} ({len(bad)} in all)'

def run_set(name, tags, ids, need, gts=None, conds=degrade.CONDITIONS):
    """Per condition: read and merge the logs, check completeness, compute (or reuse) the results."""
    gts = gts or GT
    W = S.resample_weights(len(ids), N_BOOT)
    out, t0 = {}, time.time()
    for k, cond in enumerate(conds):
        key = {'commit': CODE, 'n_boot': N_BOOT, 'e1': E1, 'ids': hashlib.md5(''.join(ids).encode()).hexdigest(),
               'logs': log_bytes(tags, cond), 'shas': SHAS}
        def compute():
            L = read_tags(tags, cond, ids, name)
            grvl = L.get('grv', L['main'])
            M = {i: G.merge(L['main'][i], grvl[i], L['e2'][i], cond, MODELS,
                            p4=L['p4'][i] if 'p4' in L else None, e1=E1) for i in ids}
            del L, grvl
            need_check(M, ids, need, cond, name)
            return G.condition_results(M, gts, ids, cond, W, tau, TAUS, HAL_ARMS, G.SIZE_ARMS)
        out[cond], hit = cached(name, cond, key, compute)
        el = (time.time() - t0) / 60
        print(f'{name} {cond:16s} {len(out[cond]["keys"]):3d} pipelines {"(from cache)" if hit else ""}  '
              f'{el:5.1f} min, about {el / (k + 1) * (len(conds) - k - 1):.0f} min left')
    return W, out

def tables(name, W, res, test_a, write=True):
    PT = pd.concat([r['PT'] for r in res.values()], ignore_index=True)
    C = {c: r['C'] for c, r in res.items()}
    N = {c: r['N'] for c, r in res.items()}
    HC = {c: r['HAL'] for c, r in res.items()}
    HAL = {k: v for h in HC.values() for k, v in h.items()}
    Gt = G.g_tables(C, N, HC, W)
    out = dict(PT=PT, G=Gt, V=G.g_verdicts(Gt), CMP=G.comparisons(C, test_a), H=G.h_table(HAL, W),
               F=G.f_table(N, HC, W, p1='P1s'), TIM=pd.concat([r['TIM'] for r in res.values()], ignore_index=True))
    if write:
        out['PT'].to_csv(OUTF / f'{name}_metrics.csv', index=False)
        for k, v in Gt.items():
            v.to_csv(OUTF / f'{name}_{k}.csv', index=False)
        for k, f in (('V', 'G_verdicts'), ('CMP', 'comparisons'), ('H', 'hallucination'), ('F', 'P3e_h7rule'), ('TIM', 'timing_ms')):
            out[k].to_csv(OUTF / f'{name}_{f}.csv', index=False)
    return out
print('commit', COMMIT[:7], '| val', len(IDS_V), '| test-A', len(IDS_A), '| test-B', len(IDS_B), '| verify models', len(MODELS))
'''),
    code(r'''
# CHECK (must pass), E1 floors, and E3 gate vs logistic: WIDER val / train data only (about 10 minutes)
VALN, MV, EV = {}, {}, {}
for cond in degrade.CONDITIONS:
    L = read_tags({'main': 'wider_val', 'grv': 'wider_val_grv', 'e2': 'wider_val_e2'}, cond, IDS_V, 'val')
    MV[cond] = {i: G.merge(L['main'][i], L['grv'][i], None, cond, MODELS) for i in IDS_V}
    VALN[cond] = {i: L['main'][i] for i in IDS_V}
    EV[cond] = {i: L['e2'][i] for i in IDS_V}
REDO = G.val_thresholds(MV, EV, GT, IDS_V)
want = {**{f'P1|{d}': v for d, v in TAUS.items()}, **{f'P1|{d}': v for d, v in TAUS_E2.items()},
        **{k: m['tau'] for k, m in MODELS.items()}}
CHK = pd.DataFrame([{'threshold': k, 'frozen': want[k], 'recomputed': REDO.get(k, np.nan)} for k in sorted(want)])
CHK['diff'] = (CHK.recomputed - CHK.frozen).abs()
CHK.to_csv(OUTF / 'check_thresholds.csv', index=False)
del MV, EV
if not (len(CHK) == 30 and (CHK['diff'] <= 1e-9).all()):
    print(CHK.to_string())
    raise RuntimeError('CHECK FAILED: the scoring code does not reproduce the frozen thresholds.')
print(f'CHECK PASSED: all {len(CHK)} frozen thresholds re-derived from the val logs (largest difference {CHK["diff"].max():.1e})')

E1F = G.choose_e1(VALN, GT, IDS_V)
del VALN
E1 = E1F['floors']
f = OUTF / 'e1_floors_v1.json'
if f.exists():
    assert json.loads(f.read_text())['floors'] == E1, 'E1 floors differ from the ones saved earlier'
else:
    f.write_text(json.dumps(E1F, indent=1))
print('E1 floors (chosen on val, saved before any test image is scored):', E1)

# E3 gate vs a logistic rule on the three H7 inputs, both trained on WIDER train, scored on val (10.9 F, F1).
# Descriptive: if 19a's tables do not reproduce 19a's frozen numbers, this part is skipped with a warning.
E3D = dirs['outputs'] / 'e3_v1'
FZE3 = json.load(open(FROZEN['e3_gate_v1.json']))
assert FZE3 == json.loads((E3D / 'e3_gate_v1.json').read_text()), 'E3 gate file on Drive differs from GitHub'
GL, GL_NOTE = None, ''
try:
    VC = pd.read_csv(E3D / 'val_candidates.csv.gz')
    TRC = {n: pd.read_csv(E3D / f'train_candidates_{n}.csv.gz') for n in T.DETS}
    GL = G.gate_vs_logistic(TRC, VC)
    del TRC, VC
    bad = [n for n, r in GL.set_index('det').iterrows()
           if abs(r.auc_e3 - FZE3['gates'][n]['val_auc']) > 1e-9 or abs(r.bg_passed_e3 - FZE3['gates'][n]['val_bg_selected']) > 1e-9]
    if bad:
        GL, GL_NOTE = None, f'WARNING: 19a val table does not give the frozen numbers for {bad}; comparison skipped'
except Exception as e:
    GL, GL_NOTE = None, f'WARNING: E3 vs logistic comparison not computed ({type(e).__name__}: {e})'
if GL is not None:
    GL.to_csv(OUTF / 'gate_vs_logistic.csv', index=False)
    print('E3 gate vs logistic on the H7 inputs (val):')
    print(GL[['det', 'auc_e3', 'auc_logistic', 'auc_diff_lo', 'auc_diff_hi', 'bg_passed_e3', 'bg_passed_logistic']].round(3).to_string(index=False))
else:
    print(GL_NOTE)
'''),
    code(r'''
# 1. Test-A (about 1-2 hours the first time)
WA, RA = run_set('testA', {'main': 'wider_test', 'grv': 'wider_test_grv', 'e2': 'wider_test_e2', 'p4': 'wider_test_p4'},
                 IDS_A, NEED_A)
TA = tables('testA', WA, RA, True)
# H6 with P4 added (DECISIONS 10.9 C: P2 and P3 in notebook 15, P4 here), notebook 15's quality rows
QW = pd.read_csv(dirs['outputs'] / 'analysis_v1' / 'quality' / 'quality_wider_rows.csv')
assert {'P4_gfpgan', 'P4_codeformer'} <= set(QW.arm), 'notebook 15 quality rows have no P4'
H6 = Q.h6_table(QW, TA['PT'], ('P2', 'P3_gfpgan', 'P3_codeformer_0.5', 'P4_gfpgan', 'P4_codeformer'))
H6.to_csv(OUTF / 'H6_with_P4.csv', index=False)
print('test-A done')
'''),
    code(r'''
# 2. Test-B (about 40-80 minutes the first time)
WB, RB = run_set('testB', {'main': 'wider_testB', 'e2': 'wider_testB_e2'}, IDS_B, NEED_B)
TB = tables('testB', WB, RB, False)
CONF = TA['V'][['hypothesis', 'supported']].merge(TB['V'][['hypothesis', 'supported']], on='hypothesis',
                                                    suffixes=('_testA', '_testB'))
CONF['confirmed'] = CONF.supported_testA & CONF.supported_testB
CONF.to_csv(OUTF / 'G_confirmed.csv', index=False)
print('test-B done')
'''),
    code(r'''
# 3. Real data (descriptive, with CIs): ChokePoint s2 / x4 / x8, DARK FACE (about 15-30 minutes)
A_ = dirs['outputs'] / 'chokepoint_annot'
FIN = Path('/content/final_v1_labels')
if not FIN.exists():
    with zipfile.ZipFile(A_ / 'final_v1' / 'labels_final_v1.zip') as z:
        z.extractall(FIN)
gtc = pd.read_csv(A_ / 'final_v1' / 'gt_final_v1.csv')
CGT = {r['image_id']: (r['boxes'], r['ignore']) for r in cp.load_reviewed(FIN, gtc)}
CIDS = sorted(gtc[gtc.split == 'test'].image.str[:-4])
DF = colab.darkface_local()
DGT = {r['image_id']: (r['boxes'], r['ignore']) for r in datasets.load_darkface(DF['images'], DF['labels'])}
dsub = pd.read_csv(dirs['outputs'] / 'manifests' / 'darkface_subset_v1.csv')
DIDS = sorted(dsub[dsub.split == 'test'].image_id)
assert len(CIDS) == 503 and len(DIDS) == 452
NEED_R = [k for k in NEED_A if k not in E2GRV]
# name, cond, ids, gt, tags; x8: main = GRV run (19c), fine-tuned P3e in its own E2 job
JOBS = [('ChokePoint s2', 'real_s2', CIDS, CGT, {'main': 'chokepoint_test', 'grv': 'chokepoint_test_grv', 'e2': 'chokepoint_test_e2', 'p4': 'chokepoint_test_p4'}),
        ('ChokePoint x4', 'real_down4_s4', CIDS, CGT, {'main': 'chokepoint_test_x4', 'grv': 'chokepoint_test_grv', 'e2': 'chokepoint_test_e2', 'p4': 'chokepoint_test_x4'}),
        ('ChokePoint x8', 'real_down8_s4', CIDS, CGT, {'main': 'chokepoint_test_x8', 'e2': 'chokepoint_test_x8_e2', 'p4': 'chokepoint_test_x8'}),
        ('DARK FACE', 'real_lowlight_s2', DIDS, DGT, {'main': 'darkface_test', 'grv': 'darkface_test_grv', 'e2': 'darkface_test_e2', 'p4': 'darkface_test_p4'})]
RREAL = {}
for name, cond, ids, gt, tags in JOBS:
    tag = name.replace(' ', '_')
    key = {'commit': CODE, 'n_boot': N_BOOT, 'e1': E1, 'logs': log_bytes(tags, cond), 'shas': SHAS}
    def compute():
        L = read_tags(tags, cond, ids, name)
        grvl = L.get('grv', L['main'])
        M = {}
        for i in ids:
            m = G.merge(L['main'][i], grvl[i], L['e2'][i], cond, MODELS, p4=L['p4'][i], e1=E1)
            if 'grv' not in tags:     # x8: the fine-tuned detectors' P3e and gate probabilities are in the E2 job
                m['dets'].update({k: v for k, v in G.merge(None, L['e2'][i], None, cond, MODELS)['dets'].items()
                                  if G.base(A.split_key(k)[0]).startswith('E2')})
            M[i] = m
        del L, grvl
        need_check(M, ids, NEED_R, cond, name)
        full = [i for i in ids if all(k in M[i]['dets'] for k in E2GRV)]
        out = {'all': G.condition_results(M, gt, ids, cond, S.resample_weights(len(ids), N_BOOT), tau, TAUS, HAL_ARMS, G.SIZE_ARMS)}
        if len(full) < len(ids):  # DARK FACE: 2 images without the fine-tuned P3e (DECISIONS 10.10 G)
            assert name == 'DARK FACE' and len(full) == 450, f'{name}: fine-tuned P3e on {len(full)} of {len(ids)} images'
            Ms = {i: M[i] for i in full}
            out['sub'] = G.condition_results(Ms, gt, full, cond, S.resample_weights(len(full), N_BOOT), tau, TAUS, HAL_ARMS, G.SIZE_ARMS)
        else:
            need_check(M, ids, E2GRV, cond, name)
        return out
    RREAL[name], hit = cached(tag, cond, key, compute)
    print(f'{name}: {len(ids)} images, {len(RREAL[name]["all"]["keys"])} pipelines' + (' (from cache)' if hit else '')
          + (f'; fine-tuned P3e / GRV on {RREAL[name]["sub"]["PT"].n_images.max()} images' if 'sub' in RREAL[name] else ''))
RPT, RCMP, RH, RG = [], [], [], []
for name, cond, ids, gt, tags in JOBS:
    for part, lab in (('all', name), ('sub', f'{name} (450 images)')):
        if part not in RREAL[name]:
            continue
        r = RREAL[name][part]
        W = S.resample_weights(int(r['PT'].n_images.max()), N_BOOT)
        RPT.append(r['PT'].assign(data=lab))
        c = G.comparisons({cond: r['C']}, True)
        extra = T.comparisons(r['C'], cond, [('P0', 'P1'), ('P1', 'E2')] + [('P1', a) for a in T.R_ARMS + G.P4_ARMS], family='real-desc')
        RCMP.append(pd.concat([c, pd.DataFrame(extra)], ignore_index=True).assign(data=lab, p_holm=np.nan))
        RH.append(G.h_table(r['HAL'], W).assign(data=lab))
        g = G.g_tables({cond: r['C']}, {cond: r['N']}, {cond: r['HAL']}, W)
        RG += [v.assign(data=lab, table=k) for k, v in g.items() if len(v)]
RPT = pd.concat(RPT, ignore_index=True); RCMP = pd.concat(RCMP, ignore_index=True)
RH = pd.concat(RH, ignore_index=True); RG = pd.concat(RG, ignore_index=True)
for df_, fn in ((RPT, 'real_metrics'), (RCMP, 'real_comparisons'), (RH, 'real_hallucination'), (RG, 'real_G_descriptive')):
    df_.to_csv(OUTF / f'{fn}.csv', index=False)
print('real data done')
'''),
    code(r'''
# SUMMARY: shown here and saved as analysis_v1/final/SUMMARY.txt
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 30); pd.set_option('display.max_colwidth', 40)
LINES = []
def show(title, obj=None):
    print(title); LINES.append(title)
    if obj is not None:
        s = obj.to_string() if hasattr(obj, 'to_string') else str(obj)
        print(s); LINES.append(s)
    print(); LINES.append('')
r3 = lambda d: d.round(3)
show('=' * 100)
show('HYPOTHESES G1-G5 (DECISIONS 10.10 C). confirmed = supported on test-A and on test-B', CONF)
for nm, Tx in (('test-A', TA), ('test-B', TB)):
    show(f'{nm}: decision details', Tx['V'].drop(columns=['rule']))
AB = ['P1s', 'VP1', 'P3e', 'GRV', 'P3', 'VP3', 'P3o', 'VP3o']
def ablation(PT):
    rows = []
    for det in T.DETS:
        for r in R_:
            row = {'det': det, 'restorer': r}
            for a in AB:
                k = a if a in ('P1s', 'VP1') else f'{a}_{r}'
                row[a] = PT[(PT.det == det) & (PT.arm == k)].ap50.mean()
            rows.append(row)
    return r3(pd.DataFrame(rows).set_index(['det', 'restorer']))
for nm, Tx in (('test-A', TA), ('test-B', TB)):
    show(f'{nm}: mean AP50 over 14 conditions. Restore none (P1s) / gated (P3e) / all (P3) / oracle (P3o); V = with verify', ablation(Tx['PT']))
for nm, Tx in (('test-A', TA), ('test-B', TB)):
    g3 = Tx['G']['G3']
    if len(g3) and g3.applicable.any():
        a3 = g3[g3.applicable]
        t3 = a3.groupby(['det', 'restorer']).agg(applicable=('cond', 'size'), recovers_half=('recovers_half', 'sum'),
                                                 median_share=('share', 'median'), min_share=('share', 'min'))
    else:
        t3 = 'no applicable cell (the oracle never beats P1 by more than 0.01 with confidence)'
    show(f'{nm}: G3 per pair: cells where the oracle gain CI > +0.01, and the share of it GRV recovers (all cells: {nm.replace("-", "")}_G3.csv)',
         r3(t3) if not isinstance(t3, str) else t3)
for fam, title in (('E2', 'fine-tuned detector (E2) minus each pipeline'), ('F', 'P3e (gate, no verify) minus P1s / P3g / P3o'),
                   ('E1', 'E1 filter on P3, minus P1 and minus P3')):
    for nm, Tx in (('test-A', TA), ('test-B', TB)):
        show(f'{nm} family {fam}: {title} (cells = detectors x 14 conditions)', G.verdict_counts(Tx['CMP'], fam))
for nm, Tx in (('test-A', TA), ('test-B', TB)):
    show(f'{nm}: GRV minus P1s by face size (number of cells: help / harm / no practical difference)',
         Tx['CMP'][(Tx['CMP'].family == 'size-desc') & Tx['CMP'].arm.str.startswith('GRV') & (Tx['CMP'].ref == 'P1s')]
         .groupby(['arm', 'part']).verdict.value_counts().unstack(fill_value=0))
    h = Tx['H']
    show(f'{nm}: invented faces H (mean over conditions, no Zero-DCE)', r3(h[h.pre == 'none'].pivot_table(index='arm', columns='det', values='H')))
    Fx = Tx['F'].assign(supported=Tx['F'].get('supported', pd.Series(False, index=Tx['F'].index)).fillna(False).astype(bool))
    show(f'{nm}: F / H7 rule for P3e (cells: applicable, and supported = recall share CI >= 0.8 and fewer invented faces)',
         Fx.groupby(['pre', 'restorer']).agg(cells=('applicable', 'size'), applicable=('applicable', 'sum'), supported=('supported', 'sum')))
show('test-A: same pipeline from two Colab sessions (P1 of notebook 12 vs P1s of 19c; E2 of 18c vs E2s of 19c)',
     r3(pd.concat([G.session_drift(TA['PT']), G.session_drift(TA['PT'], 'E2', 'E2s')], axis=1)))
show('test-A mean AP50: pretrained vs fine-tuned (E2) and GRV on the fine-tuned detectors',
     r3(TA['PT'][TA['PT'].arm.isin(['P1', 'E2', 'E2s', 'E2P3e_gfpgan', 'E2GRV_gfpgan', 'E2GRV_codeformer_0.5'])].pivot_table(index='arm', columns='det', values='ap50')))
show('H6 with P4 (Spearman rho, face quality vs AP50 change; |rho| < 0.5 = weak)', r3(H6.drop(columns=['n_cells'])))
show(f"H6 verdict: weak in {int(H6.weak.sum())} of {len(H6)} cells -> {'supported' if H6.weak.sum() > len(H6) / 2 else 'not supported'}")
SHOW = ['P0', 'P1', 'P2', 'P3_gfpgan', 'P3_codeformer_0.5', 'P3o_gfpgan', 'P4_gfpgan', 'P3e_gfpgan', 'GRV_gfpgan',
        'GRV_codeformer_0.5', 'E2', 'E2GRV_gfpgan', 'LL_P1', 'LL_GRV_gfpgan', 'LL_E2']
show('Real data AP50', r3(RPT[RPT.arm.isin(SHOW)].pivot_table(index=['data', 'arm'], columns='det', values='ap50')))
rh = RH[RH.arm.isin(['P3_gfpgan', 'GRV_gfpgan', 'P3_codeformer_0.5', 'GRV_codeformer_0.5'])]
show('Real data invented faces H', r3(rh.pivot_table(index=['data', 'pre', 'arm'], columns='det', values='H')))
show('Median ms per image on test-A (L4; P3e = GRV without the gate and verify steps)',
     TA['TIM'].groupby(['arm', 'det']).ms.mean().unstack().round(0))
show('E3 gate vs logistic rule on the three H7 inputs (WIDER val; background passed at 90% of faces passed)',
     r3(GL.set_index('det')[['auc_e3', 'auc_logistic', 'auc_diff', 'auc_diff_lo', 'auc_diff_hi', 'bg_passed_e3', 'bg_passed_logistic']]) if GL is not None else GL_NOTE)
show(f'E1 floors (val): {E1}')
show(f'check: {len(CHK)} frozen thresholds re-derived, largest difference {CHK["diff"].max():.1e}')
(OUTF / 'SUMMARY.txt').write_text('\n'.join(LINES))
MAN = {'commit': COMMIT, 'finished': time.strftime('%Y-%m-%d %H:%M:%S'), 'minutes': round((time.time() - T_START) / 60, 1),
       'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'n_boot': N_BOOT,
       'frozen_sha256': SHAS, 'e1_floors': E1, 'check_max_diff': float(CHK['diff'].max()),
       'images': {'val': len(IDS_V), 'testA': len(IDS_A), 'testB': len(IDS_B), 'chokepoint': len(CIDS), 'darkface': len(DIDS)}}
(OUTF / 'run_manifest.json').write_text(json.dumps(MAN, indent=1))
print(f"files in {OUTF}: {len([p for p in OUTF.iterdir() if p.is_file()])} | {MAN['minutes']} min this session")
'''),
]

NB["16d_grv_latency.ipynb"] = [
    md('''
# 16d — GRV latency on the GPU: gate + restore + detect + verify (DECISIONS 10.10 C, H)

The run logs time detection and restoration but not the gate (crop the candidates, blur, a 32 x 32 CNN) or the
verify step (a 4-input logistic regression). This notebook times the whole GRV path on the GPU for
40 WIDER test-A images (fixed seed `latency_v1`) x 14 conditions, non-LL, with the frozen gates and verify
models: P1, P3e and GRV per detector, the gate and verify steps separately, and P3 of the same images from
notebook 12's logs for comparison. It computes no accuracy metric and changes no result.

**How to run:** Runtime type **L4** (the GPU of the main runs). **Run all.** About 10-20 minutes (under 1 unit).
It can run at the same time as 16c (16c uses a separate CPU runtime). Check the STATUS block;
the results are in `analysis_v1/final/LATENCY.txt` on Drive.
'''),
    BOOT, INSTALL,
    code(r'''
# Settings
N_IMAGES = 40
AUTO_DISCONNECT = True
'''),
    code(r'''
# Load detectors, restorers, frozen gates and verify models (about 5 minutes)
!pip install -q thop seaborn
import hashlib, json, subprocess, time, traceback, cv2, numpy as np, pandas as pd, torch
from pathlib import Path
from tqdm.auto import tqdm
from frcd import colab, datasets, degrade, detectors, gate, grv, restore, study, wider_official
from frcd.pipeline import run_image, candidate_blur

assert torch.cuda.is_available(), 'needs a GPU runtime: Runtime -> Change runtime type -> L4'
GPU = torch.cuda.get_device_name(0)
print(GPU, '| torch', torch.__version__)
dirs = colab.drive_dirs()
OUTD = dirs['outputs'] / 'study_v1'
OUTF = dirs['outputs'] / 'analysis_v1' / 'final'
OUTF.mkdir(parents=True, exist_ok=True)
E3 = dirs['outputs'] / 'e3_v1'
FZ = json.loads(Path('configs/frozen/e3_gate_v1.json').read_text())
assert FZ == json.loads((E3 / 'e3_gate_v1.json').read_text()), 'E3 gate file on Drive differs from GitHub'
GV = json.loads(Path('configs/frozen/grv_v1.json').read_text())
assert GV == json.loads((dirs['outputs'] / 'grv_v1' / 'grv_v1.json').read_text()), 'GRV file on Drive differs from GitHub'
PRE = ('retinaface_r50', 'scrfd_10g', 'yolo5face_m')
RESTORERS = ('gfpgan', 'codeformer_0.5')
GATES = {}
for n in PRE:
    g = FZ['gates'][n]
    assert detectors.sha256_file(E3 / g['weights']) == g['sha256'], f'{n}: gate weights changed'
    GATES[n] = gate.Gate(torch.load(E3 / g['weights'], map_location='cpu', weights_only=False), g['threshold'], device='cuda')
W = colab.wider_local()
recs = datasets.load_wider_annotations(W['gt_txt'])
gt_off = wider_official.load_gt(wider_official.download_gt(dirs['datasets'] / 'wider_face' / 'eval_gt'))
print(datasets.apply_wider_keep(recs, gt_off, 'hard'))
WGT = {r['image_id']: (r['boxes'], r['ignore']) for r in recs}
FILES = {r['image_id']: r['file'] for r in recs}
sub = pd.read_csv(dirs['outputs'] / 'manifests' / 'wider_subset_v2.csv')
wids = sub[sub.split == 'test'].image_id.tolist()
LIDS = sorted(wids, key=lambda i: datasets.stable_seed('latency_v1', i))[:N_IMAGES]
colab.get_yolo5face()
DPRE = {n: detectors.build_detector(n, dirs['weights'], use_gpu=True) for n in PRE}
MODELS = {'gfpgan': restore.FaceRestorer('gfpgan', dirs['weights']),
          'codeformer': restore.FaceRestorer('codeformer', dirs['weights']), 'e3_gates': GATES}
ARMS = ('P1', 'P3e_gfpgan', 'P3e_codeformer_0.5')
COMMIT = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
print('ready:', len(LIDS), 'images x', len(degrade.CONDITIONS), 'conditions')
'''),
    code(r'''
# Timing run (about 10-15 minutes)
sync = torch.cuda.synchronize
def tick():
    sync()
    return time.perf_counter()
status = 'finished'
rows = []
try:
    img0 = cv2.imread(str(W['images'] / FILES[LIDS[0]]))
    for _ in range(3):                                   # warm-up: cuDNN algorithm search, memory pools; not timed
        run_image(img0, 's4_blur', LIDS[0], DPRE, MODELS, arms=ARMS, sync=sync, gt=WGT[LIDS[0]], keep_images=True)
    for cond in tqdm(degrade.CONDITIONS, desc='conditions'):
        for iid in LIDS:
            img = cv2.imread(str(W['images'] / FILES[iid]))
            o = run_image(img, cond, iid, DPRE, MODELS, arms=ARMS, sync=sync, gt=WGT[iid], keep_images=True)
            p1 = o['images']['P1']
            rec = study.record(o, iid)
            for n in PRE:
                cd = np.asarray(o['cands'][n], float).reshape(-1, 5)
                t0 = tick(); bl = candidate_blur(p1, cd)
                t1 = tick(); cr = gate.crops(p1, cd)
                t2 = tick(); fe = gate.features(cd, bl)
                t3 = tick(); pr = GATES[n].prob(cr, fe)
                t4 = tick()
                row = {'cond': cond, 'image_id': iid, 'det': n, 'n_cands': len(cd),
                       'n_restored': int((pr >= GATES[n].threshold).sum()),
                       'gate_same_as_run': bool(np.allclose(pr, np.asarray(o['gate_p'][n], float), atol=1e-3)),
                       'bicubic': o['ms']['bicubic'], 'detect_p1': o['ms'][f'P1|{n}'],
                       'gate_blur': 1e3 * (t1 - t0), 'gate_crops': 1e3 * (t2 - t1), 'gate_features': 1e3 * (t3 - t2),
                       'gate_cnn': 1e3 * (t4 - t3), 'gate': 1e3 * (t4 - t0)}
                for r in RESTORERS:
                    row[f'restore_{r}'] = o['ms'][f'P3e_{r}|restore|{n}']
                    row[f'redetect_{r}'] = o['ms'][f'P3e_{r}|{n}']
                    t0 = time.perf_counter()
                    X, d = grv.record_features(rec, cond, f'P3e_{r}', n, rec['gate_p'][n])
                    grv.rescore(GV['models'][f'GRV|{r}|{n}'], d, X)
                    row[f'verify_{r}'] = 1e3 * (time.perf_counter() - t0)
                rows.append(row)
except Exception:
    status = 'ERROR: see the text below'
    traceback.print_exc()
'''),
    code(r'''
# STATUS: summary saved as analysis_v1/final/LATENCY.txt and latency_*.csv
print('=' * 80)
if status == 'finished':
    L = pd.DataFrame(rows).assign(gpu=GPU)
    L['P1'] = L.bicubic + L.detect_p1
    for r in RESTORERS:
        L[f'P3e_{r}'] = L.P1 + L[f'restore_{r}'] + L[f'redetect_{r}']
        L[f'GRV_{r}'] = L[f'P3e_{r}'] + L.gate + L[f'verify_{r}']
    P3 = []                                              # P3 of the same images from notebook 12's logs (L4)
    for cond in degrade.CONDITIONS:
        lg = study.read_condition(OUTD, 'wider_test', cond)
        for iid in LIDS:
            ms = lg[iid]['ms']
            for n in PRE:
                P3.append({'cond': cond, 'image_id': iid, 'det': n, **{f'P3_{r}': ms['bicubic'] + ms[f'P1|{n}'] + ms[f'P3_{r}|restore|{n}'] + ms[f'P3_{r}|{n}'] for r in RESTORERS}})
    L = L.merge(pd.DataFrame(P3), on=['cond', 'image_id', 'det'], how='left')
    L.to_csv(OUTF / 'latency_rows.csv', index=False)
    cols = ['P1'] + [f'{a}_{r}' for r in RESTORERS for a in ('P3', 'P3e', 'GRV')] + ['gate', 'verify_gfpgan', 'n_cands', 'n_restored']
    SUMM = L.groupby('det')[cols].median().round(1)
    SUMM.to_csv(OUTF / 'latency_summary.csv')
    lines = [f'GRV latency (median ms per image), {GPU}, {len(LIDS)} WIDER test images x {L.cond.nunique()} conditions, commit {COMMIT[:7]}',
             'P3 from notebook 12 logs (same images, L4); P3e = bicubic + detect + gated restore + re-detect; GRV = P3e + gate + verify',
             SUMM.to_string(), '',
             'gate parts (median ms): ' + L[['gate_blur', 'gate_crops', 'gate_features', 'gate_cnn']].median().round(2).to_string().replace('\n', ' | '),
             f"gate probabilities equal to the run's own: {L.gate_same_as_run.mean():.3f} of rows",
             f'share of candidates restored by the gate: {L.n_restored.sum() / max(L.n_cands.sum(), 1):.3f}']
    (OUTF / 'LATENCY.txt').write_text('\n'.join(lines))
    print('STATUS: FINISHED')
    print('\n'.join(lines))
else:
    print('STATUS:', status)
print('=' * 80)
if AUTO_DISCONNECT and status == 'finished':
    from google.colab import drive, runtime
    drive.flush_and_unmount()
    runtime.unassign()
'''),
]

NB["18d_e2_seed_train.ipynb"] = [
    md("""
# 18d — Fine-tune YOLO5Face again with another seed (DECISIONS 10.11)

Repeats notebook 18b's YOLO5Face training with **seed 3** (the first run used seed 2). Same images, same settings,
same 9 epochs, no speed check. It answers one question: was the first result only one lucky or unlucky run?

**How to run:** Runtime → Change runtime type → **L4 GPU** → Save → **Run all** → allow Drive.
About **1.5-1.8 hours, about 4.5 compute units**. Keep this tab open and the laptop on; an interrupted run starts again
from the beginning. The runtime disconnects by itself at the end. Check the **STATUS** block.
"""),
    BOOT,
    code(r'''
# Settings
SEED = 3                 # first run: 2
EPOCHS = 9               # as in the first run - do not change
WORKERS = 4
AUTO_DISCONNECT = True
'''),
    code(r'''
# Checks and paths (about 2 minutes)
!pip install -q -e . --no-deps
!pip install -q thop seaborn
import os, json, time, torch
from pathlib import Path
from frcd import colab, e2data
assert SEED in (3, 4) and EPOCHS == 9
assert torch.cuda.is_available(), 'needs a GPU: Runtime -> Change runtime type -> L4 GPU'
GPU = torch.cuda.get_device_name(0)
print('GPU:', GPU, '| CPU cores:', os.cpu_count())
assert 'L4' in GPU, 'please choose the L4 GPU (the first run was on the L4)'
dirs = colab.drive_dirs()
SHARDS = dirs['datasets'] / e2data.TAG
assert (SHARDS / 'manifest.csv').exists(), 'notebook 18a output not found on Drive'
first = json.loads((dirs['outputs'] / 'e2_v1' / 'run_yolo5face' / 'yolo5face' / 'summary.json').read_text())
assert first['epochs_done'] == EPOCHS and first['batch'] == 16 and first['images'] == 12876, first
base = colab.extract_local(dirs['datasets'] / 'wider_face' / 'wider_face_split.zip', 'wider_train')
LABELS = base / 'wider_face_split' / 'wider_face_train_bbx_gt.txt'
OUT = dirs['outputs'] / 'e2_v1' / f'seed{SEED}' / 'run_yolo5face'
def finished():             # all planned epochs, and not cut by the time cap
    q = OUT / 'yolo5face' / 'summary.json'
    if not (q.exists() and (OUT / 'STATUS.txt').exists() and (OUT / 'STATUS.txt').read_text().startswith('E2 TRAINING FINISHED')):
        return False
    d = json.loads(q.read_text())
    return d.get('seed') == SEED and d.get('epochs') is not None and d.get('epochs_done') == d['epochs']
DONE = finished()
print('output folder:', OUT)
print('ALREADY FINISHED EARLIER - nothing to run; see STATUS below' if DONE else f'ready to train with seed {SEED}')
'''),
    code(r'''
# Training (about 1.5 hours). A progress line every 10 minutes; "epochs finished" goes up to 9.
T_RUN = time.time()
if not DONE:
    !python -u tools/kaggle/run_e2.py --budget-h 4.0 --work /content/e2 --out "{OUT}" --shards "{SHARDS}" --labels "{LABELS}" --single-gpu --only yolo5face --workers {WORKERS} --session-cap-h 4 --yolo-epochs {EPOCHS} --yolo-seed {SEED}
'''),
    code(r'''
# STATUS
st = (OUT / 'STATUS.txt').read_text().strip() if (OUT / 'STATUS.txt').exists() else 'no status file'
print('=' * 70)
print('STATUS:', st if finished() else 'NOT FINISHED - see the output above | ' + st)
q = OUT / 'yolo5face' / 'summary.json'
if q.exists():
    d = json.loads(q.read_text()); d.pop('hyp', None)
    print('this run :', d)
    same = all(d.get(k) == first[k] for k in ('images', 'batch', 'img', 'epochs'))
    print('same images, batch, image size and epochs as the first run:', same, '| different weights:', d.get('sha256') != first['sha256'])
    lg = (OUT / 'yolo5face' / 'train.log').read_text(errors='replace')
    print([l for l in lg.splitlines() if 'E2 launcher' in l][:1])
w = OUT / 'yolo5face' / 'train' / 'weights' / 'last.pt'
print('weights:', w, f'({w.stat().st_size / 1e6:.0f} MB)' if w.exists() else '(NOT FOUND)')
print(f'this session: {(time.time() - T_RUN) / 3600:.1f} h')
print('=' * 70)
if AUTO_DISCONNECT:
    from google.colab import drive, runtime
    drive.flush_and_unmount()   # finish writing every file to Drive before the runtime goes away
    runtime.unassign()
'''),
]

NB["18e_e2_seed_eval.ipynb"] = [
    md("""
# 18e — Score the new seed(s) of the fine-tuned YOLO5Face (DECISIONS 10.11)

Runs the YOLO5Face weights of notebook 18d on the P1 input of every test set (WIDER val for its threshold, test-A, test-B,
ChokePoint s2 / x4 / x8, DARK FACE), then compares every seed with the pretrained detector. Before any new number is shown,
the code must reproduce notebook 16c's published numbers for the first seed, or it stops.

**How to run:** any GPU: the **free T4 is enough** (L4 also works). **Run all.** About 1.5-3 hours on a T4.
Everything is saved as it goes: if Colab disconnects, press **Run all** again and it continues.
At the end, the results are in `analysis_v1/final/SEEDS.txt` on Drive.
"""),
    BOOT, INSTALL,
    code(r'''
# Settings
HOURS = 8                # most this session may run
AUTO_DISCONNECT = True
'''),
    code(r'''
# Load data and detectors (about 5-8 minutes)
!pip install -q thop seaborn
import json, subprocess, time, traceback, zipfile, cv2, numpy as np, pandas as pd, torch
from pathlib import Path
from tqdm.auto import tqdm
from frcd import analysis as A, checks, colab, datasets, degrade, detectors, restore, seeds as D, stats as S, study, wider_official, chokepoint as cp
from frcd.pipeline import run_image

assert torch.cuda.is_available(), 'needs a GPU runtime: Runtime -> Change runtime type -> T4 GPU'
print(torch.cuda.get_device_name(0), '| torch', torch.__version__)
dirs = colab.drive_dirs()
OUTD = dirs['outputs'] / 'study_v1'
OUTF = dirs['outputs'] / 'analysis_v1' / 'final'
E2DIR = dirs['outputs'] / 'e2_v1'
SEEDS = [s for s in (3, 4) if (E2DIR / f'seed{s}' / 'run_yolo5face' / 'STATUS.txt').exists()
         and (E2DIR / f'seed{s}' / 'run_yolo5face' / 'STATUS.txt').read_text().startswith('E2 TRAINING FINISHED')]
assert SEEDS, 'no finished new seed found: run notebook 18d first'
for s in SEEDS:
    d = json.loads((E2DIR / f'seed{s}' / 'run_yolo5face' / 'yolo5face' / 'summary.json').read_text())
    assert d.get('seed') == s and d.get('epochs') == d.get('epochs_done') == 9 and d['images'] == 12876 and d['batch'] == 16, d
print('new seeds found:', SEEDS)

A_ = dirs['outputs'] / 'chokepoint_annot'
PKG = Path('/content/review_pkg')
if not (PKG / 'manifest_v1.csv').exists():
    with zipfile.ZipFile(A_ / 'package_v1.zip') as z:
        z.extractall(PKG)
FIN = Path('/content/final_v1_labels')
if not FIN.exists():
    with zipfile.ZipFile(A_ / 'final_v1' / 'labels_final_v1.zip') as z:
        z.extractall(FIN)
gtc = pd.read_csv(A_ / 'final_v1' / 'gt_final_v1.csv')
CGT = {r['image_id']: (r['boxes'], r['ignore']) for r in cp.load_reviewed(FIN, gtc)}
g_ = gtc[gtc.split == 'test']
cman = pd.DataFrame({'image_id': g_.image.str[:-4].tolist(), 'file': g_.image.tolist()})
DF = colab.darkface_local()
DGT = {r['image_id']: (r['boxes'], r['ignore']) for r in datasets.load_darkface(DF['images'], DF['labels'])}
dsub = pd.read_csv(dirs['outputs'] / 'manifests' / 'darkface_subset_v1.csv')
dman = dsub[dsub.split == 'test'][['image_id', 'file']].reset_index(drop=True)
W_ = colab.wider_local()
recs = datasets.load_wider_annotations(W_['gt_txt'])
gt_off = wider_official.load_gt(wider_official.download_gt(dirs['datasets'] / 'wider_face' / 'eval_gt'))
print(datasets.apply_wider_keep(recs, gt_off, 'hard'))
WGT = {r['image_id']: (r['boxes'], r['ignore']) for r in recs}
FILES = {r['image_id']: r['file'] for r in recs}
MANI = dirs['outputs'] / 'manifests'
sub = pd.read_csv(MANI / 'wider_subset_v2.csv')
SIZE = json.loads((MANI / 'wider_testB_size.json').read_text())
def wman(ids):
    ids = sorted(ids)
    return pd.DataFrame({'image_id': ids, 'file': [FILES[i] for i in ids]})
vman, aman = wman(sub[sub.split == 'val'].image_id), wman(sub[sub.split == 'test'].image_id)
bman = wman(pd.read_csv(MANI / f"wider_testB_v1_n{SIZE['n']}.csv").image_id)
assert (len(vman), len(aman), len(bman), len(cman), len(dman)) == (200, 600, 400, 503, 452)

C14, M, R = list(degrade.CONDITIONS), detectors.MAX_SIDE, detectors.MAX_SIDE_REAL
# base tag: (manifest, image folder, ground truth, conditions, detector max side); the small real sets come first
SETS = {'wider_val': (vman, W_['images'], WGT, C14, M),
        'darkface_test': (dman, DF['images'], DGT, ['real_lowlight_s2'], R),
        'chokepoint_test': (cman, PKG / 'images', CGT, ['real_s2', 'real_down4_s4', 'real_down8_s4'], R),
        'wider_test': (aman, W_['images'], WGT, C14, M),
        'wider_testB': (bman, W_['images'], WGT, C14, M)}
for tag, (man, root, gt, conds, ms) in SETS.items():
    miss = [f for f in man.file if not (Path(root) / f).exists()]
    assert not miss, f'{tag}: {len(miss)} images missing, e.g. {miss[:3]}'
    assert all(i in gt for i in man.image_id), f'{tag}: ground truth missing'
colab.get_yolo5face()
DET = {}
for s in SEEDS:
    d = detectors.build_e2_detector('yolo5face_m_e2', dirs['weights'], E2DIR / f'seed{s}', use_gpu=True)
    d.name = D.det_name(s)
    DET[s] = d
    print(f"seed {s}: {d.weights['epochs']} epochs, weights sha256 {d.weights['sha256'][:12]}...")
FIRST = detectors.build_e2_detector('yolo5face_m_e2', dirs['weights'], E2DIR, use_gpu=True)
assert len({d.weights['sha256'] for d in list(DET.values()) + [FIRST]}) == len(SEEDS) + 1, 'two seeds have the same weights'
MODELS = {'zerodce': restore.ZeroDCE(dirs['weights'])}
COMMIT = subprocess.run(['git', 'log', '-1', '--format=%H'], capture_output=True, text=True).stdout.strip()
print('ready')
'''),
    code(r'''
# Checks before anything is saved
# (1) the first fine-tuned YOLO5Face and the pretrained one, run here, agree with their logs (18c, 12);
# (2) the new weights give different detections and still find a clear face.
i0 = sub[sub.split == 'test'].image_id.iloc[0]
img0 = cv2.imread(str(W_['images'] / FILES[i0]))
PRE = detectors.build_detector('yolo5face_m', dirs['weights'], use_gpu=True)
for lab, d, key, tag in (('pretrained', PRE, 'yolo5face_m', 'wider_test'), ('first seed', FIRST, 'yolo5face_m_e2', 'wider_test_e2')):
    o = run_image(img0, 's4_blur', i0, {key: d}, MODELS, arms=('P1',), gt=WGT[i0])
    old = D.read_dets(OUTD, tag, 's4_blur', {f'P1|{key}': 'x'})[i0]['x']
    ok, info = checks.similar(old, o['dets'][('P1', key)], 0.3, 0.8, 0.05)
    print(f'check 1, {lab}: agrees with the log: {ok} {info}')
    assert ok, f'{lab} differs from its log'
def big_face(i):
    b, ign = WGT[i]
    return max([b[k, 3] - b[k, 1] for k in range(len(b)) if not ign[k]], default=0)
i1 = max(vman.image_id, key=big_face)
img1 = cv2.imread(str(W_['images'] / FILES[i1]))
a = run_image(img1, 's2_none', i1, {'first': FIRST}, MODELS, arms=('P1',), gt=WGT[i1])['dets'][('P1', 'first')]
for s, d in DET.items():
    b = run_image(img1, 's2_none', i1, {d.name: d}, MODELS, arms=('P1',), gt=WGT[i1])['dets'][('P1', d.name)]
    diff = a.shape != b.shape or not np.allclose(a, b, atol=1e-4)
    print(f'check 2, seed {s}: different from the first seed: {diff} | best score on a clear face: {b[:, 4].max(initial=0):.3f}')
    assert diff and b[:, 4].max(initial=0) >= 0.5, 'check 2 failed'
del PRE, FIRST
torch.cuda.empty_cache()
'''),
    code(r'''
# Detection runs (saved every 20 images; a rerun continues where it stopped)
t_run = time.time()
status, errors = 'finished', 0
try:
    for s, d in DET.items():
        for base_, (man, root, gt, conds, ms) in SETS.items():
            tag, ids = f'{base_}_e2s{s}', man.image_id.tolist()
            d.max_side = ms
            for attempt in (1, 2):
                c = study.run_shard(man, root, OUTD, tag, conds, {d.name: d}, MODELS, ('P1',), 0, 1, 'own', False,
                                    torch.cuda.synchronize, tqdm, HOURS * 3600 - (time.time() - t_run), gt=gt,
                                    meta={'commit': COMMIT, 'protocol': 'DECISIONS 10.11', 'seed': s,
                                          'detector_weights': d.weights, 'gpu': torch.cuda.get_device_name(0)})
                errors += c.get('errors', 0)
                missing = sum(len(ids) - study.count_done(OUTD, tag, x, ids) for x in conds)
                if c.get('stopped_early') or not missing:
                    break
                print(f'{tag} pass {attempt}: {missing} image-conditions not saved; redoing them')
            print(f'{tag}: {len(ids) * len(conds) - missing} of {len(ids) * len(conds)} saved | {(time.time() - t_run) / 60:.0f} min')
            if c.get('stopped_early') or missing:
                status = 'NOT COMPLETE: press Run all again to continue'
                break
        if status != 'finished':
            break
except Exception:
    status = 'ERROR: see the text below'
    traceback.print_exc()
print('runs:', status, '| errors:', errors)
'''),
    code(r'''
# Scores (about 10-20 minutes, no GPU work). First the check against 16c, then the new seeds.
LINES = []
def show(t, obj=None):
    s_ = t if obj is None else t + '\n' + (obj.to_string() if hasattr(obj, 'to_string') else str(obj))
    print(s_ + '\n'); LINES.append(s_ + '\n')
if status == 'finished':
    try:
        vids = vman.image_id.tolist()
        TAU = {'P1': json.load(open('configs/frozen/operating_thresholds_v1.json'))['taus']['yolo5face_m'],
               'E2 seed 2': json.load(open('configs/frozen/operating_thresholds_e2_v1.json'))['taus']['yolo5face_m_e2']}
        for s in SEEDS:
            pool = []
            for cond in C14:
                rv = {i: {'dets': x} for i, x in D.read_dets(OUTD, f'wider_val_e2s{s}', cond, {f'P1|{D.det_name(s)}': 'x'}).items()}
                pool += A.image_records(rv, WGT, vids, 'x')
            TAU[f'E2 seed {s}'] = A.operating_thresholds({'x': pool})['x']
        T, worst = {}, 0.0
        for lab, base_, first, man in (('testA', 'wider_test', 'wider_test_e2', aman), ('testB', 'wider_testB', 'wider_testB_e2', bman)):
            ids = man.image_id.tolist()
            W = S.resample_weights(len(ids), 1000)
            t = pd.concat([D.compare(D.load(OUTD, c, base_, first, {s: f'{base_}_e2s{s}' for s in SEEDS}, ids), WGT, ids, c, W, TAU)
                           for c in tqdm(C14, desc=lab)], ignore_index=True)
            T[lab] = D.add_holm(t)
            ref = pd.read_csv(OUTF / f'{lab}_comparisons.csv')
            worst = max(worst, D.reference_check(T[lab], ref))
        rr = pd.read_csv(OUTF / 'real_comparisons.csv')
        parts = []
        for lab, (cond, pre, first) in D.REAL.items():
            man, _, gt, _, _ = SETS['darkface_test' if lab == 'DARK FACE' else 'chokepoint_test']
            b_ = 'darkface_test' if lab == 'DARK FACE' else 'chokepoint_test'
            ids = sorted(man.image_id)
            t = D.compare(D.load(OUTD, cond, pre, first, {s: f'{b_}_e2s{s}' for s in SEEDS}, ids), gt, ids, cond,
                          S.resample_weights(len(ids), 1000), TAU)
            worst = max(worst, D.reference_check(t, rr[rr.data == lab]))
            parts.append(t.assign(data=lab))
        T['real'] = pd.concat(parts, ignore_index=True)
        print(f'CHECK PASSED: first-seed rows reproduce 16c (largest difference {worst:.1e})')
        ALL = [D.FIRST_SEED] + SEEDS
        WD = D.wording(T['testA'], T['testB'], T['real'][T['real'].data == 'DARK FACE'], ALL)
        for k, v in T.items():
            v.to_csv(OUTF / f'seeds_{k}.csv', index=False)
        WD.to_csv(OUTF / 'seeds_rule.csv', index=False)
        (OUTF / 'seeds_thresholds.json').write_text(json.dumps({'taus': TAU, 'commit': COMMIT, 'torch': torch.__version__,
            'gpu': torch.cuda.get_device_name(0), 'weights': {s: d.weights['sha256'] for s, d in DET.items()}}, indent=1))
        LINES.clear()
        show('=' * 90)
        show('Fine-tuned YOLO5Face, all seeds, minus the pretrained detector (AP50, P1 input). Seed 2 = first run (18b).')
        show('Rule of DECISIONS 10.11 (new seeds):', WD.round(3).T)
        n = WD[WD.new]
        show(f"SYNTHETIC GAIN HOLDS: {bool(n.synthetic_gain_holds.all())} | REAL LOSS HOLDS (DARK FACE): {bool(n.real_loss_holds.all())}")
        for lab in ('testA', 'testB'):
            t = T[lab][~T[lab].pipeline.str.startswith('LL_')]
            show(f'{lab}: AP50 minus P1 per condition', t[t['diff'].notna()].pivot(index='cond', columns='pipeline', values='diff').round(3))
            show(f'{lab}: mean AP50', t.groupby('pipeline').ap50.mean().round(3))
        show('Real images', T['real'][['data', 'pipeline', 'ap50', 'recall', 'fp_per_image', 'diff', 'lo', 'hi', 'verdict']].round(3))
        show(f'thresholds: {TAU}')
        show(f'check against 16c: largest difference {worst:.1e} | commit {COMMIT[:7]}')
        (OUTF / 'SEEDS.txt').write_text('\n'.join(LINES))
    except Exception:
        status = 'ERROR in the scores: see the text below'
        traceback.print_exc()
'''),
    code(r'''
# STATUS
print('=' * 70)
print('STATUS:', status.upper() if status == 'finished' else status, '| image errors:', errors)
print('=' * 70)
if AUTO_DISCONNECT and status == 'finished':
    from google.colab import drive, runtime
    drive.flush_and_unmount()   # finish writing every file to Drive before the runtime goes away
    runtime.unassign()
'''),
]

NB["20_offtheshelf_and_chokepoint_x4.ipynb"] = [
    md("""
# 20 — Off-the-shelf restoration (P4) and ChokePoint x4 (DECISIONS 10.9 A, B)

Two robustness checks, both decided before running:
- **P4**: GFPGAN and CodeFormer used the usual way, on the **whole image** (their own face finder,
  Real-ESRGAN x2plus background, faces pasted back), exactly as GFPGAN's official `GFPGANer` does.
  Answers "maybe restoration was applied the wrong way". Run on WIDER test (14 conditions),
  ChokePoint and DARK FACE.
- **ChokePoint x4** (`real_down4_s4`): every ChokePoint test frame shrunk 4 times, then all pipelines
  (P0-P3g and P4), because at the original size almost every pipeline scores AP50 about 1.

Order: ChokePoint x4, ChokePoint P4, DARK FACE P4, then WIDER P4 (the longest). Saved after every
image, resumable, stops at `HOURS`, prints STATUS and disconnects. The speed check stops the notebook
before the real run if the estimate is above `MAX_HOURS`.

**How to run:** Runtime type **L4**. **Run all.** Check: the two check lines, the speed-check
line, and the final STATUS block.
"""),
    BOOT, INSTALL,
    code(r'''
# Settings
JOBS_ON = ('chokepoint_x4', 'chokepoint_p4', 'darkface_p4', 'wider_p4')   # in this order
HOURS = 20               # most this session may run
MAX_HOURS = 16           # stop after the speed check if the estimate is longer
ALLOW_LONG = False       # set True only after checking the time estimate
AUTO_DISCONNECT = True
'''),
    code(r'''
# Load data, detectors and restorers (about 5-10 minutes)
!pip install -q thop seaborn
import json, hashlib, subprocess, time, traceback, zipfile, cv2, numpy as np, pandas as pd, torch
from pathlib import Path
from tqdm.auto import tqdm
from frcd import colab, datasets, degrade, detectors, restore, runlog, study, wider_official, chokepoint as cp
from frcd.offtheshelf import WholeImageRestorer
from frcd.pipeline import run_image

assert torch.cuda.is_available(), 'needs a GPU runtime: Runtime -> Change runtime type -> L4'
print(torch.cuda.get_device_name(0))
dirs = colab.drive_dirs()
OUTD = dirs['outputs'] / 'study_v1'
CORE = ('P0', 'P1', 'P2', 'P3_gfpgan', 'P3_codeformer_0.5', 'P3o_gfpgan', 'P3o_codeformer_0.5',
        'P3g_gfpgan', 'P3g_codeformer_0.5')
P4 = ('P4_gfpgan', 'P4_codeformer')

# ChokePoint (our boxes) and DARK FACE: test split only
A = dirs['outputs'] / 'chokepoint_annot'
PKG = Path('/content/review_pkg')
if not (PKG / 'manifest_v1.csv').exists():
    with zipfile.ZipFile(A / 'package_v1.zip') as z:
        z.extractall(PKG)
FIN = Path('/content/final_v1_labels')
if not FIN.exists():
    with zipfile.ZipFile(A / 'final_v1' / 'labels_final_v1.zip') as z:
        z.extractall(FIN)
gtc = pd.read_csv(A / 'final_v1' / 'gt_final_v1.csv')
crec = cp.load_reviewed(FIN, gtc)
assert len(crec) == 623, len(crec)
CGT = {r['image_id']: (r['boxes'], r['ignore']) for r in crec}
g = gtc[gtc.split == 'test']
cman = pd.DataFrame({'image_id': g.image.str[:-4].tolist(), 'file': g.image.tolist()})
assert len(cman) == 503
DF = colab.darkface_local()
drecs = datasets.load_darkface(DF['images'], DF['labels'])
DGT = {r['image_id']: (r['boxes'], r['ignore']) for r in drecs}
dsub = pd.read_csv(dirs['outputs'] / 'manifests' / 'darkface_subset_v1.csv')
dman = dsub[dsub.split == 'test'][['image_id', 'file']].reset_index(drop=True)
assert len(dman) == 452

# WIDER test
W = colab.wider_local()
recs = datasets.load_wider_annotations(W['gt_txt'])
gt_off = wider_official.load_gt(wider_official.download_gt(dirs['datasets'] / 'wider_face' / 'eval_gt'))
print(datasets.apply_wider_keep(recs, gt_off, 'hard'))
WGT = {r['image_id']: (r['boxes'], r['ignore']) for r in recs}
FILES = {r['image_id']: r['file'] for r in recs}
sub = pd.read_csv(dirs['outputs'] / 'manifests' / 'wider_subset_v2.csv')
wids = sub[sub.split == 'test'].image_id.tolist()
assert len(wids) == 600
wman = pd.DataFrame({'image_id': wids, 'file': [FILES[i] for i in wids]})

# (tag, manifest, image folder, ground truth, conditions, arms, detector max side)
ALL_JOBS = {
    'chokepoint_x4': ('chokepoint_test_x4', cman, PKG / 'images', CGT, ['real_down4_s4'], CORE + P4, detectors.MAX_SIDE_REAL),
    'chokepoint_p4': ('chokepoint_test_p4', cman, PKG / 'images', CGT, ['real_s2'], P4, detectors.MAX_SIDE_REAL),
    'darkface_p4': ('darkface_test_p4', dman, DF['images'], DGT, ['real_lowlight_s2'], P4, detectors.MAX_SIDE_REAL),
    'wider_p4': ('wider_test_p4', wman, W['images'], WGT, list(degrade.CONDITIONS), P4, detectors.MAX_SIDE),
}
JOBS = [ALL_JOBS[k] for k in JOBS_ON]
for tag, man, root, gt, conds, arms, ms in JOBS:
    miss = [f for f in man.file if not (Path(root) / f).exists()]
    assert not miss, f'{tag}: {len(miss)} images missing, e.g. {miss[:3]}'
    assert all(i in gt for i in man.image_id), f'{tag}: ground truth missing'
    print(f'{tag}: {len(man)} images x {len(conds)} conditions; arms {arms}')

colab.get_yolo5face()
DET = {n: detectors.build_detector(n, dirs['weights'], use_gpu=True)
       for n in ('retinaface_r50', 'scrfd_10g', 'yolo5face_m')}
MODELS = {'esr2': restore.RealESRGAN(2, dirs['weights']), 'esr4': restore.RealESRGAN(4, dirs['weights']),
          'gfpgan': restore.FaceRestorer('gfpgan', dirs['weights']),
          'codeformer': restore.FaceRestorer('codeformer', dirs['weights']),
          'zerodce': restore.ZeroDCE(dirs['weights'])}
BG = restore.RealESRGAN(2, dirs['weights'], half=True, tile=400)      # GFPGAN's official background upsampler
MODELS['p4_gfpgan'] = WholeImageRestorer('gfpgan', dirs['weights'], face=MODELS['gfpgan'], bg=BG)
MODELS['p4_codeformer'] = WholeImageRestorer('codeformer', dirs['weights'], w=0.5, face=MODELS['codeformer'], bg=BG)
RULES_FILE = 'configs/frozen/h7_rules_v1.json'
assert hashlib.sha256(open(RULES_FILE, 'rb').read()).hexdigest() == 'f253225533b3da1a5a63cf9990e22cbed5ed74800c9b3469518fc9ac7c6e7bc6', 'H7 rules file changed'
MODELS['h7_rules'] = json.load(open(RULES_FILE))
META = {'commit': subprocess.run(['git', 'log', '-1', '--format=%H'], capture_output=True, text=True).stdout.strip(),
        'protocol': 'v1.1 + DECISIONS 10.9 A/B', 'realesrgan_fp16': MODELS['esr2'].half, 'face_restorers_fp16': False,
        'p4': 'GFPGANer steps (facexlib helper, score 0.97, eye dist 5, parse paste, Real-ESRGAN x2plus tile 400)',
        'detector_weights': {n: getattr(d, 'weights', None) for n, d in DET.items()},
        'gpu': torch.cuda.get_device_name(0)}
print('ready:', len(JOBS), 'jobs')
'''),
    code(r'''
# Checks before any image is saved:
# (1) P4 restores faces on a ChokePoint frame (picture below);
# (2) the same image and condition give the same P1 detections as notebook 12 (same data, same code).
def face_h(i):                                    # tallest scored face in a frame (0 if none)
    b, ign = CGT[i]
    return max([b[k, 3] - b[k, 1] for k in range(len(b)) if not ign[k]], default=0)
iid = max(cman.image_id, key=face_h)                # a frame with a clear face
f = cman.file[cman.image_id == iid].iloc[0]
img = cv2.imread(str(PKG / 'images' / f))
o = run_image(img, 'real_s2', iid, DET, MODELS, arms=P4, gt=CGT[iid])
print('check 1: P4 faces restored on a ChokePoint frame:', o['p4_faces'])
assert o['p4_faces']['P4_gfpgan'] > 0 and o['p4_faces']['P4_codeformer'] > 0, 'P4 found no face'
import matplotlib.pyplot as plt
out4 = MODELS['p4_gfpgan'](img, 2)
plt.figure(figsize=(12, 5)); plt.imshow(np.hstack([cv2.resize(img, out4.shape[1::-1], interpolation=cv2.INTER_CUBIC), out4])[..., ::-1])
plt.axis('off'); plt.title('ChokePoint frame: bicubic x2 | P4 GFPGAN (whole image)'); plt.show()

L12 = study.read_condition(OUTD, 'wider_test', 's4_blur')
i0 = wman.image_id.iloc[0]
for d in DET.values():
    d.max_side = detectors.MAX_SIDE
o = run_image(cv2.imread(str(W['images'] / FILES[i0])), 's4_blur', i0, DET, MODELS, arms=P4, gt=WGT[i0])
ok = all(np.allclose(np.asarray(L12[i0]['dets'][f'P1|{n}'], float).reshape(-1, 5), o['dets'][('P1', n)], atol=1e-3)
         for n in DET)
print('check 2: P1 detections identical to notebook 12:', ok)
assert ok, 'P1 detections differ from notebook 12'
'''),
    code(r'''
# Speed check (nothing is saved): one image per job, then an estimate for everything left
sec, left_h = {}, 0.0
for tag, man, root, gt, conds, arms, ms in JOBS:
    for d in DET.values():
        d.max_side = ms
    iid = man.image_id.iloc[len(man) // 2]
    img = cv2.imread(str(Path(root) / man.file[man.image_id == iid].iloc[0]))
    kinds = {}                                              # one timed run per kind: normal / low light
    for c in conds:
        kinds.setdefault('lowlight' in c, c)
    t_kind = {}
    for ll, c in kinds.items():
        extra = tuple('LL_' + a for a in arms) if ll else ()
        t0 = time.time()
        _ = run_image(img, c, iid, DET, MODELS, arms=arms + extra, sync=torch.cuda.synchronize, gt=gt[iid])
        t_kind[ll] = time.time() - t0
    ids_ = man.image_id.tolist()
    left = sum((len(man) - study.count_done(OUTD, tag, cc, ids_)) * t_kind['lowlight' in cc] for cc in conds)
    sec[tag] = np.mean(list(t_kind.values()))
    left_h += left / 3600
print('speed check: ' + ', '.join(f'{t} {s:.1f} s/image' for t, s in sec.items()) +
      f' -> about {left_h:.1f} h, about {left_h * 2.73:.0f} units on L4')
if left_h > MAX_HOURS and not ALLOW_LONG:
    raise RuntimeError(f'STOPPED before the real run: {left_h:.1f} h is above MAX_HOURS = {MAX_HOURS}. '
                       'Now use Runtime -> Disconnect and delete runtime.')
'''),
    code(r'''
# The real run: every job in order. When it ends it prints a summary, saves progress and disconnects.
t_run = time.time()
status, errors, tables = 'finished', 0, []
try:
    for tag, man, root, gt, conds, arms, ms in JOBS:
        for d in DET.values():
            d.max_side = ms
        ids = man.image_id.tolist()
        for attempt in (1, 2):   # pass 2 only redoes images whose saved line was lost (rare)
            counts = study.run_shard(man, root, OUTD, tag, conds, DET, MODELS, arms, 0, 1, 'own', False,
                                     torch.cuda.synchronize, tqdm, HOURS * 3600 - (time.time() - t_run),
                                     gt=gt, meta=META)
            errors += counts.get('errors', 0)
            missing = sum(len(ids) - study.count_done(OUTD, tag, c, ids) for c in conds)
            if counts.get('stopped_early') or not missing:
                break
            print(f'{tag} pass {attempt}: {missing} image-conditions not saved; redoing them')
        if counts.get('stopped_early'):
            status = 'STOPPED at the time limit: run all again to continue'
            break
except Exception:
    status = 'ERROR: see the text below'
    traceback.print_exc()
for tag, man, root, gt, conds, arms, ms in JOBS:
    t = study.progress_table(OUTD, tag, conds, len(man)).assign(job=tag)
    if (OUTD / tag).exists():
        t.to_csv(OUTD / tag / 'progress_shard0of1.csv', index=False)
    tables.append(t)
prog = pd.concat(tables)[['job', 'cond', 'done', 'of', 'percent']]
print('=' * 70)
print('STATUS:', status)
print(f'this session: {(time.time() - t_run) / 3600:.1f} h; images skipped because of an error: {errors}')
display(prog)
print('done:', int(prog.done.sum()), 'of', int(prog.of.sum()), 'image-conditions')
print('=' * 70)
if AUTO_DISCONNECT:
    from google.colab import drive, runtime
    drive.flush_and_unmount()   # finish writing every file to Drive before the runtime goes away
    runtime.unassign()
'''),
]

# --------------------------------------------------------------------------- 15
NB["15_quality_negative_control.ipynb"] = [
    md("""
# 15 — Image quality vs detection (H6), negative control, low-light realism (DECISIONS 10.9 C)

- **Quality (H6):** 100 WIDER test images x 14 conditions. For bicubic (P1), Real-ESRGAN (P2), face
  restoration (P3, per detector) and off-the-shelf restoration (P4): PSNR, SSIM and LPIPS against the
  original image, on the face regions and on the whole image. Then: does better image quality go with
  better detection? (Spearman correlation with the AP50 change from the test results.)
- **Negative control:** random background boxes (no face) are pushed through GFPGAN/CodeFormer with a
  standard face layout; how often does a detector then see a face there?
- **Low-light realism:** brightness and noise of our synthetic low light vs real DARK FACE images.
- **No-reference quality (BRISQUE)** of every pipeline on 100 DARK FACE and 100 ChokePoint test images.

Saved after every image, resumable, prints STATUS and disconnects. About 2-3 hours on L4.
**How to run:** Runtime type **L4**. **Run all.** Check the speed-check line and the final
STATUS and SUMMARY blocks.
"""),
    BOOT, INSTALL,
    code(r'''
# Settings
HOURS = 10
MAX_HOURS = 6            # stop after the speed check if the estimate is longer
ALLOW_LONG = False
AUTO_DISCONNECT = True
'''),
    code(r'''
# Load data, detectors, restorers and quality metrics (about 5-10 minutes)
!pip install -q thop seaborn lpips piq PyWavelets
import json, hashlib, subprocess, time, traceback, zipfile, cv2, numpy as np, pandas as pd, torch
from pathlib import Path
from tqdm.auto import tqdm
from frcd import colab, datasets, degrade, detectors, restore, runlog, study, wider_official, quality as Q, chokepoint as cp
from frcd.offtheshelf import WholeImageRestorer
from frcd.pipeline import run_image
from frcd.degrade import parse_condition

assert torch.cuda.is_available(), 'needs a GPU runtime: Runtime -> Change runtime type -> L4'
print(torch.cuda.get_device_name(0))
dirs = colab.drive_dirs()
QD = dirs['outputs'] / 'quality_v1'
QD.mkdir(parents=True, exist_ok=True)
AD = dirs['outputs'] / 'analysis_v1' / 'quality'
AD.mkdir(parents=True, exist_ok=True)
ARMS = ('P1', 'P2', 'P3_gfpgan', 'P3_codeformer_0.5', 'P4_gfpgan', 'P4_codeformer')

# WIDER test: the 100-image quality subset (fixed seed, DECISIONS 10.9 C)
W = colab.wider_local()
recs = datasets.load_wider_annotations(W['gt_txt'])
gt_off = wider_official.load_gt(wider_official.download_gt(dirs['datasets'] / 'wider_face' / 'eval_gt'))
print(datasets.apply_wider_keep(recs, gt_off, 'hard'))
WGT = {r['image_id']: (r['boxes'], r['ignore']) for r in recs}
FILES = {r['image_id']: r['file'] for r in recs}
sub = pd.read_csv(dirs['outputs'] / 'manifests' / 'wider_subset_v2.csv')
test_ids = sub[sub.split == 'test'].image_id.tolist()
QIDS = sorted(test_ids, key=lambda i: datasets.stable_seed('quality_subset_v1', i))[:100]
S4 = [c for c in degrade.CONDITIONS if c.startswith('s4_')]

# Real data (test splits): 100 DARK FACE and 100 ChokePoint images (fixed seed)
DF = colab.darkface_local()
dsub = pd.read_csv(dirs['outputs'] / 'manifests' / 'darkface_subset_v1.csv')
dtest = dsub[dsub.split == 'test']
DIDS = sorted(dtest.image_id, key=lambda i: datasets.stable_seed('quality_real_v1', i))[:100]
DFILE = dict(zip(dtest.image_id, dtest.file))
A = dirs['outputs'] / 'chokepoint_annot'
PKG = Path('/content/review_pkg')
if not (PKG / 'manifest_v1.csv').exists():
    with zipfile.ZipFile(A / 'package_v1.zip') as z:
        z.extractall(PKG)
gtc = pd.read_csv(A / 'final_v1' / 'gt_final_v1.csv')
ctest = gtc[gtc.split == 'test']
CIDS = sorted(ctest.image.str[:-4], key=lambda i: datasets.stable_seed('quality_real_v1', i))[:100]

TAU_FILE = 'configs/frozen/operating_thresholds_v1.json'
assert hashlib.sha256(open(TAU_FILE, 'rb').read()).hexdigest() == '8db566671545f8c526e221f8f9d9a1953d9b721634a0292d0de744bb480d3bac', 'thresholds file changed'
TAU = json.load(open(TAU_FILE))['taus']

colab.get_yolo5face()
DET = {n: detectors.build_detector(n, dirs['weights'], use_gpu=True)
       for n in ('retinaface_r50', 'scrfd_10g', 'yolo5face_m')}
MODELS = {'esr2': restore.RealESRGAN(2, dirs['weights']), 'esr4': restore.RealESRGAN(4, dirs['weights']),
          'gfpgan': restore.FaceRestorer('gfpgan', dirs['weights']),
          'codeformer': restore.FaceRestorer('codeformer', dirs['weights']),
          'zerodce': restore.ZeroDCE(dirs['weights'])}
BG = restore.RealESRGAN(2, dirs['weights'], half=True, tile=400)
MODELS['p4_gfpgan'] = WholeImageRestorer('gfpgan', dirs['weights'], face=MODELS['gfpgan'], bg=BG)
MODELS['p4_codeformer'] = WholeImageRestorer('codeformer', dirs['weights'], w=0.5, face=MODELS['codeformer'], bg=BG)
LP = Q.LPIPS('cuda')
import piq
def brisque(img):    # no-reference quality (lower = more natural), image resized to a 1024 px long side
    x = torch.from_numpy(Q.long_side(img, 1024)[..., ::-1].astype(np.float32) / 255).permute(2, 0, 1)[None].cuda()
    with torch.no_grad():
        return float(piq.brisque(x, data_range=1.0).item())
print('ready: WIDER', len(QIDS), '| DARK FACE', len(DIDS), '| ChokePoint', len(CIDS))
'''),
    code(r'''
# One unit of work each; every function returns one saved record
def wider_record(iid, cond):
    img = cv2.imread(str(W['images'] / FILES[iid]))
    s, _ = parse_condition(cond)
    for d in DET.values():
        d.max_side = detectors.MAX_SIDE
    o = run_image(img, cond, iid, DET, MODELS, arms=ARMS, gt=WGT[iid], keep_images=True)
    boxes = Q.face_boxes(*WGT[iid], s, img.shape[1], img.shape[0])
    rows = []
    for k, out in o['images'].items():
        if k == 'LR':
            continue
        arm, _, det = k.partition('|')
        rows.append({'arm': arm, 'det': det or 'all', **Q.score_image(img, out, boxes, LP)})
    return {'image_id': f'{iid}|{cond}', 'iid': iid, 'cond': cond, 'rows': rows}

def negctrl_record(iid, cond):
    img = cv2.imread(str(W['images'] / FILES[iid]))
    lr, p = degrade.degrade(img, cond, iid)
    s = p['scale']
    p1 = cv2.resize(lr, (lr.shape[1] * s, lr.shape[0] * s), interpolation=cv2.INTER_CUBIC)
    sx, sy = p1.shape[1] / img.shape[1], p1.shape[0] / img.shape[0]
    allb = np.asarray(WGT[iid][0], float).reshape(-1, 4) * [sx, sy, sx, sy]
    box = Q.background_box(allb, p1.shape[1], p1.shape[0], np.random.default_rng(datasets.stable_seed('negctrl_v1', iid, cond)))
    rec = {'image_id': f'{iid}|{cond}', 'iid': iid, 'cond': cond, 'box': None if box is None else box.tolist(), 'hits': {}}
    if box is None:
        return rec
    imgs = {'none': p1}
    for r in ('gfpgan', 'codeformer'):
        imgs[r] = restore.restore_candidates(p1, Q.template_kps(box), MODELS[r], w=0.5)
    for name, det in DET.items():
        det.max_side = detectors.MAX_SIDE
        for r, im in imgs.items():
            d, _ = det.detect(im, 0.02)
            rec['hits'][f'{r}|{name}'] = Q.hit(d, box, TAU[name])
    return rec

def real_record(ds, iid):
    if ds == 'darkface':
        img, cond = cv2.imread(str(DF['images'] / DFILE[iid])), 'real_lowlight_s2'
        arms = ARMS + tuple('LL_' + a for a in ARMS)
    else:
        img, cond = cv2.imread(str(PKG / 'images' / f'{iid}.jpg')), 'real_s2'
        arms = ARMS
    for d in DET.values():
        d.max_side = detectors.MAX_SIDE_REAL
    o = run_image(img, cond, iid, DET, MODELS, arms=arms, keep_images=True)
    rows = [{'arm': 'P0', 'det': 'all', 'brisque': brisque(img)}]
    for k, out in o['images'].items():
        if k == 'LR':
            continue
        arm, _, det = k.partition('|')
        rows.append({'arm': arm, 'det': det or 'all', 'brisque': brisque(out)})
    return {'image_id': f'{ds}|{iid}', 'ds': ds, 'iid': iid, 'rows': rows}

def lowlight_rows():
    rows = []
    for iid in QIDS:
        img = cv2.imread(str(W['images'] / FILES[iid]))
        for c in ('s2_lowlight', 's4_lowlight'):
            rows.append({'source': c, 'iid': iid, **Q.lowlight_stats(degrade.degrade(img, c, iid)[0])})
    for iid in DIDS:
        rows.append({'source': 'darkface_real', 'iid': iid, **Q.lowlight_stats(cv2.imread(str(DF['images'] / DFILE[iid])))})
    return pd.DataFrame(rows)

JOBS = [('wider', QD / 'wider.jsonl', [(i, c) for i in QIDS for c in degrade.CONDITIONS], wider_record),
        ('negctrl', QD / 'negctrl.jsonl', [(i, c) for i in QIDS for c in S4], negctrl_record),
        ('real', QD / 'real.jsonl', [('darkface', i) for i in DIDS] + [('chokepoint', i) for i in CIDS],
         lambda a, b: real_record(a, b))]
def key(job, a, b):
    return f'{a}|{b}'
print({j: len(items) for j, _, items, _ in JOBS})
'''),
    code(r'''
# Checks and speed check (nothing is saved)
t0 = time.time(); r = wider_record(QIDS[0], 's4_blur'); tw = time.time() - t0
arms_seen = sorted({(x['arm'], x['det']) for x in r['rows']})
print('check: arms scored on one WIDER image:', len(arms_seen), arms_seen[:4], '...')
assert len(arms_seen) == 2 + 2 * 3 + 2, 'expected P1, P2, P4 x2 and P3 x2 restorers x 3 detectors'
assert all(np.isfinite(x['img_psnr']) for x in r['rows'])
p1 = [x for x in r['rows'] if x['arm'] == 'P1'][0]
print(f"P1 on s4_blur: face PSNR {p1['face_psnr']:.1f} dB, SSIM {p1['face_ssim']:.2f}, LPIPS {p1['face_lpips']:.2f} ({p1['n_faces']} faces)")
t0 = time.time(); _ = negctrl_record(QIDS[0], 's4_blur'); tn = time.time() - t0
t0 = time.time(); _ = real_record('darkface', DIDS[0]); tr = time.time() - t0
t0 = time.time(); llr = Q.lowlight_stats(cv2.imread(str(DF['images'] / DFILE[DIDS[0]]))); tl = time.time() - t0
left = {j: len(items) - len(runlog.done_ids(path)) for j, path, items, _ in JOBS}
est_h = (left['wider'] * tw + left['negctrl'] * tn + left['real'] * tr + 300 * tl) / 3600
print(f'speed check: WIDER {tw:.1f} s, negative control {tn:.1f} s, real {tr:.1f} s per item; left {left} '
      f'-> about {est_h:.1f} h, about {est_h * 2.73:.0f} units on L4')
if est_h > MAX_HOURS and not ALLOW_LONG:
    raise RuntimeError(f'STOPPED before the real run: {est_h:.1f} h is above MAX_HOURS = {MAX_HOURS}. '
                       'Now use Runtime -> Disconnect and delete runtime.')
'''),
    code(r'''
# The real run (saved after every item; run all again to continue after a stop)
t_run = time.time(); status, errors = 'finished', 0
try:
    if not (AD / 'lowlight_realism.csv').exists():
        lowlight_rows().to_csv(AD / 'lowlight_realism.csv', index=False)
    for job, path, items, fn in JOBS:
        done = runlog.done_ids(path)
        todo = [it for it in items if key(job, *it) not in done]
        for a, b in tqdm(todo, desc=job):
            if time.time() - t_run > HOURS * 3600:
                status = 'STOPPED at the time limit: run all again to continue'
                break
            try:
                runlog.append(path, fn(a, b))
            except Exception:
                errors += 1
                runlog.append(QD / 'errors.jsonl', {'image_id': key(job, a, b), 'error': traceback.format_exc()[-2000:]})
                if errors >= 10:
                    raise
        if status != 'finished':
            break
except Exception:
    status = 'ERROR: see the text below'
    traceback.print_exc()
print('=' * 70)
print('STATUS:', status)
for job, path, items, _ in JOBS:
    print(f'{job}: {len(runlog.done_ids(path))} of {len(items)} done')
print(f'this session: {(time.time() - t_run) / 3600:.1f} h; items skipped because of an error: {errors}')
print('=' * 70)
'''),
    code(r'''
# SUMMARY (only when everything is done): tables saved to outputs/analysis_v1/quality/
complete = all(len(runlog.done_ids(path)) == len(items) for _, path, items, _ in JOBS)
if complete:
    qw = pd.DataFrame([{'iid': r['iid'], 'cond': r['cond'], **x} for r in runlog.read(QD / 'wider.jsonl') for x in r['rows']])
    qw.to_csv(AD / 'quality_wider_rows.csv', index=False)
    qmean = qw.groupby(['arm', 'det'])[['face_psnr', 'face_ssim', 'face_lpips', 'img_psnr', 'img_ssim', 'img_lpips']].mean()
    qmean.to_csv(AD / 'quality_wider_means.csv')
    M = pd.read_csv(dirs['outputs'] / 'analysis_v1' / 'test' / 'wider_test_metrics.csv')
    h6 = Q.h6_table(qw, M, ('P2', 'P3_gfpgan', 'P3_codeformer_0.5'))
    h6.to_csv(AD / 'h6_spearman.csv', index=False)
    neg = pd.DataFrame([{'iid': r['iid'], 'cond': r['cond'], 'pair': k, 'hit': v}
                        for r in runlog.read(QD / 'negctrl.jsonl') for k, v in r['hits'].items()])
    neg[['restorer', 'det']] = neg.pair.str.split('|', expand=True)
    negt = neg.groupby(['restorer', 'det']).hit.agg(['mean', 'size']).rename(columns={'mean': 'hit_rate', 'size': 'n'})
    negt.to_csv(AD / 'negative_control.csv')
    qr = pd.DataFrame([{'ds': r['ds'], 'iid': r['iid'], **x} for r in runlog.read(QD / 'real.jsonl') for x in r['rows']])
    qr.to_csv(AD / 'brisque_real_rows.csv', index=False)
    ll = pd.read_csv(AD / 'lowlight_realism.csv')
    print('SUMMARY'); print('-' * 70)
    print('Mean quality on WIDER (face regions; LPIPS lower = closer to the original):')
    display(qmean.round(3))
    print('H6: Spearman rho between face quality and AP50 change vs bicubic (|rho| < 0.5 = weak):')
    display(h6.round(3))
    print('Negative control: share of face-free boxes that a detector calls a face after restoration:')
    display(negt.round(3))
    print('BRISQUE on real data (no-reference; lower = more natural-looking):')
    display(qr.groupby(['ds', 'arm']).brisque.mean().round(2).unstack(0))
    print('Low-light realism (mean brightness 0-1, noise sigma):')
    display(ll.groupby('source')[['mean_luma', 'noise_sigma']].median().round(4))
else:
    print('not complete yet: run all again to continue')
if AUTO_DISCONNECT:
    from google.colab import drive, runtime
    drive.flush_and_unmount()   # finish writing every file to Drive before the runtime goes away
    runtime.unassign()
'''),
]


NB["17a_paper_figures.ipynb"] = [
    md("""
# 17a — The paper set: figures, flowcharts, tables, equations, algorithm, numbers (DECISIONS 10.12 - 10.14)

Makes everything the paper shows except the example pictures (those are in 17b), from the finished results on your Drive.
- **No new experiment and no GPU.** It stops if a published number differs from the checked one.
- It also corrects one thing in our statistics: the ChokePoint intervals are computed again by resampling whole **person walks** (DECISIONS 10.13).

**How to run:** Runtime → Change runtime type → **CPU** (**0 GPU units**) → **Run all** → allow Drive. About **10-20 minutes**; you can leave the
tab open and do something else. If it stops, press **Run all** again. At the end take a screenshot of the **STATUS** block.
"""),
    BOOT,
    code(r'''
# 1. Read the result tables and check them (about 1 minute)
!pip install -q -e . --no-deps
import json, shutil, subprocess, time, traceback, warnings, zipfile
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import numpy as np, pandas as pd
from IPython.display import Image, Markdown, display
from frcd import analysis as A, chokepoint as cp, colab, datasets, grvanalysis as G, paperfigs as P, paperlogs as L, paperset as PS, seeds, wider_official
warnings.filterwarnings('ignore', category=FutureWarning)
T0 = time.time()
dirs = colab.drive_dirs()
COMMIT = subprocess.run(['git', 'log', '-1', '--format=%h'], capture_output=True, text=True).stdout.strip()
CTX, SRC = PS.context(dirs['outputs'], 'configs/frozen')
D = CTX['D']
print(f'{len(SRC)} result files read, matplotlib {matplotlib.__version__}, pandas {pd.__version__}')
for c in P.checks(D):
    print('check passed:', c)
N = PS.numbers(CTX)
REF = json.loads(Path('configs/paper_numbers_v1.json').read_text())
worst = P.compare_numbers(N, REF['numbers'])
changed = [r.file for r in SRC.itertuples() if REF['sources'].get(r.table) != r.sha256]
print(f'check passed: all {len(N.rows)} quoted numbers equal the checked values (largest difference {worst:.1e})')
print('source files identical to the tested ones:', 'yes, all' if not changed else f'no: {changed} (numbers are equal, so this is only a note)')
'''),
    code(r'''
# 2. Read the detection logs (about 5-15 minutes, mostly reading from Drive). A part that fails does not stop the others.
OUTD = dirs['outputs'] / 'study_v1'
TAUS = json.load(open('configs/frozen/operating_thresholds_v1.json'))['taus']
TAUS_E2 = json.load(open('configs/frozen/operating_thresholds_e2_v1.json'))['taus']
MODELS = json.load(open('configs/frozen/grv_v1.json'))['models']
tau = lambda key: G.tau_of(key, TAUS, TAUS_E2, MODELS)
FAILED, CHANGED, GTS = {}, [], {}

def part(name, fn):
    t = time.time()
    try:
        fn(); print(f'--- {name}: done in {(time.time() - t) / 60:.1f} min')
    except Exception as e:
        FAILED[name] = f'{type(e).__name__}: {e}'
        traceback.print_exc(); print(f'--- {name}: FAILED, the rest goes on')

def chokepoint():
    fin = Path('/content/final_v1_labels')
    with zipfile.ZipFile(dirs['outputs'] / 'chokepoint_annot' / 'final_v1' / 'labels_final_v1.zip') as z:
        z.extractall(fin)
    gt = pd.read_csv(dirs['outputs'] / 'chokepoint_annot' / 'final_v1' / 'gt_final_v1.csv')
    GT = {r['image_id']: (r['boxes'], r['ignore']) for r in cp.load_reviewed(fin, gt)}
    ids = sorted(gt[gt.split == 'test'].image.str[:-4]); assert len(ids) == 503
    GTS['choke'] = (GT, ids)
    lab = L.clusters(gt, ids); W = L.cluster_weights(lab)
    print(f'{len(ids)} frames in {lab.max() + 1} groups ({gt[gt.split == "test"]["pass"].nunique()} person walks, the rest without a person)')
    walk, tools, runs = {}, [], []
    tau_runs = json.loads((dirs['outputs'] / 'analysis_v1' / 'final' / 'seeds_thresholds.json').read_text())['taus']
    for name, cond, tags in L.CHOKE:
        c, h = L.walk_tables(L.merged(OUTD, tags, cond, ids, MODELS), GT, ids, cond, W, tau, TAUS)
        m, n, w = L.against_16c(c, h, *L.reference(D, name))
        assert len(m) == 91 and len(n) == 24, (len(m), len(n))
        CHANGED.extend(f'{name}: {r.arm} - {r.ref}, {r.det}: {r.verdict_frame} -> {r.verdict}' for r in m[m.changed].itertuples())
        walk[name] = (c, h)
        k = set(map(tuple, L.TOOLS)); tools.append(c[[(a, b) in k for a, b in zip(c.ref, c.arm)]].assign(where=name))
        pre, first = seeds.REAL[name][1:]
        s = seeds.compare(seeds.load(OUTD, cond, pre, first, {3: 'chokepoint_test_e2s3'}, ids), GT, ids, cond, W, tau_runs)
        q = s.merge(D['seeds_real'][D['seeds_real'].data == name], on='pipeline', suffixes=('', '_frame'), validate='1:1')
        assert len(q) == 3 and (q.ap50 - q.ap50_frame).abs().max() < 1e-9, 'training runs: point values differ from 18e'
        q = q[q['diff'].notna()]
        CHANGED.extend(f'{name}: {r.pipeline}: {r.verdict_frame} -> {r.verdict}' for r in q[q.verdict != q.verdict_frame].itertuples())
        runs.append(s.assign(data=name))
        print(f'{name}: {len(m)} differences and {len(n)} rates, point values equal 16c (largest difference {w:.1e}), verdicts that change: {int(m.changed.sum())}')
    CTX.update(walk=walk, walk_seeds=pd.concat(runs, ignore_index=True)); CTX['real_tools'] += tools

def labels():
    base = colab.extract_local(dirs['datasets'] / 'wider_face' / 'wider_face_split.zip', 'wider_val')
    r = datasets.load_wider_annotations(base / 'wider_face_split' / 'wider_face_val_bbx_gt.txt')
    datasets.apply_wider_keep(r, wider_official.load_gt(wider_official.download_gt(dirs['datasets'] / 'wider_face' / 'eval_gt')), 'hard')
    sub = pd.read_csv(dirs['outputs'] / 'manifests' / 'wider_subset_v2.csv'); ids = sorted(sub[sub.split == 'test'].image_id)
    GTS['A'] = ({x['image_id']: (x['boxes'], x['ignore']) for x in r}, ids)
    sub = pd.read_csv(dirs['outputs'] / 'manifests' / 'darkface_subset_v1.csv'); ids = sorted(sub[sub.split == 'test'].image_id)
    GTS['dark'] = (L.darkface_gt(dirs['datasets'] / 'dark_face' / 'DarkFace_Train.zip', ids), ids)
    n = {k: int(sum((~np.asarray(GTS[k][0][i][1], bool)).sum() for i in GTS[k][1])) for k in ('A', 'dark')}
    assert (n, len(GTS['A'][1]), len(GTS['dark'][1])) == ({'A': 3919, 'dark': 3901}, 600, 452), n
    print('labels:', n, 'scored faces')

def curves():
    t = {(a, d): (MODELS[f'GRV|gfpgan|{d}']['tau'] if a.startswith('GRV') else TAUS[d]) for a in L.CURVES for d in P.DETS}
    a_, r_ = D['testA_metrics'], D['real_metrics']
    out = {}
    for name, k, m, g, cond, tab in (('Test-A, 4$\\times$ combined', 'A', 'wider_test', 'wider_test_grv', 's4_compound', a_[a_.cond == 's4_compound']),
                                     ('DARK FACE', 'dark', 'darkface_test', 'darkface_test_grv', 'real_lowlight_s2', r_[r_.data == 'DARK FACE'])):
        out[name], w = L.curves(L.curve_records(OUTD, m, g, cond, GTS[k][1], GTS[k][0], MODELS), tab, t)
        print(f'{cond}: curves equal the table of 16c (largest difference {w:.1e})')
    CTX['pr'] = out

def face_heights():
    x = '$\\times$'
    CTX['heights'] = {f'Test-A, 2{x}': L.heights_of(*GTS['A'], 2), f'Test-A, 4{x}': L.heights_of(*GTS['A'], 4), 'DARK FACE': L.heights_of(*GTS['dark']),
                      'ChokePoint, original': L.heights_of(*GTS['choke']), f'ChokePoint, 4{x}': L.heights_of(*GTS['choke'], 4), f'ChokePoint, 8{x}': L.heights_of(*GTS['choke'], 8)}

part('ChokePoint intervals over person walks', chokepoint)
part('labels of test-A and DARK FACE', labels)
part('precision-recall curves', curves)
part('face heights', face_heights)
if 'walk' in CTX:
    PS.walk_numbers(N, CTX)
    print('\nVerdicts that change with walk-level intervals:', CHANGED or 'none')
'''),
    code(r'''
# 3. Make everything and save it on Drive (about 2 minutes)
LOCAL = Path('/content/paper_17a'); shutil.rmtree(LOCAL, ignore_errors=True)
PNG, LEFT_OUT = PS.write_all(CTX, SRC, N, LOCAL, COMMIT)
(LOCAL / 'values' / 'walk_level_verdict_changes.txt').write_text('\n'.join(CHANGED) if CHANGED else ('none' if 'walk' in CTX else 'not computed'))
OUT = dirs['outputs'] / 'paper_v1' / '17a'
shutil.copytree(LOCAL, OUT, dirs_exist_ok=True)
shutil.make_archive('/content/paper_17a', 'zip', LOCAL)
shutil.copy('/content/paper_17a.zip', OUT.parent / 'paper_17a.zip')
files = [p for p in LOCAL.rglob('*') if p.is_file()]
bad = [p.name for p in files if not (OUT / p.relative_to(LOCAL)).exists() or (OUT / p.relative_to(LOCAL)).stat().st_size != p.stat().st_size]
assert not bad, f'not copied to Drive correctly: {bad}'
print(f'{len(files)} files saved in {OUT}')
'''),
    code(r'''
# 4. Look at the figures
for n in PNG:
    _, kind, width, cap, _ = PS.FIGURES[n]
    display(Markdown(f'**{n}** ({"main paper" if kind == "main" else "longer version / appendix"}): {cap}'))
    display(Image(str(PNG[n]), width=1000 if width == 'wide' else 560))
'''),
    code(r'''
# 5. Look at the tables (the .tex files hold the same numbers)
for f in sorted((LOCAL / 'tables').glob('*.tex')):
    display(Markdown(f'**{f.stem}** ({"main paper" if PS.TABLES[f.stem][1] == "main" else "longer version / appendix"}): {PS.TABLES[f.stem][3]}'))
    display(P.preview(f.read_text()))
'''),
    code(r'''
# STATUS
print('=' * 78)
print(f'STATUS: 17a {"FINISHED" if not FAILED else "NOT COMPLETE"} | {len(PNG)} of {len(PS.FIGURES)} figures, {len(list((LOCAL / "tables").glob("*.tex")))} of {len(PS.TABLES)} tables, '
      f'equations, algorithm, {len(N.rows)} numbers | {(time.time() - T0) / 60:.0f} min | code {COMMIT}')
print('checks: G1-G5 recounted, 16c = 18e, all quoted numbers equal the checked values')
for k, v in FAILED.items():
    print(f'FAILED PART: {k}: {v}')
if LEFT_OUT:
    print('left out:', LEFT_OUT)
if 'walk' in CTX:
    print('ChokePoint, person-walk intervals: point values equal 16c; verdicts that change:', len(CHANGED))
    for c in CHANGED:
        print('   ', c)
    for n, (c, h) in CTX['walk'].items():
        q = [P.one(c, det='scrfd_10g', ref=r, arm=a) for r, a in (('P1', 'P3_gfpgan'), ('P1s', 'GRV_gfpgan'))]
        print(f'    {n}, SCRFD + GFPGAN against bicubic (AP50 points): ' + ', '.join(f'{w} {100 * x["diff"]:+.1f} [{100 * x.lo:.1f}, {100 * x.hi:.1f}]' for w, x in zip(('restore all', 'GRV'), q)))
print('Drive folder: outputs/paper_v1/17a  |  zip for Overleaf: outputs/paper_v1/paper_17a.zip')
print('=' * 78)
from google.colab import drive
drive.flush_and_unmount()   # finish writing every file to Drive
'''),
]

NB["17c_repaired_spots.ipynb"] = [
    md("""
# 17c — Which spots does each rule repair, and is the gate needed? (DECISIONS 10.15)

Counts, from the saved logs, how many of the repaired spots are real faces: when everything is repaired, with GRV's gate, and with simpler rules.
- **No new experiment and no GPU.** GRV and all published numbers stay as they are; the notebook stops if it does not reproduce them.

**How to run:** Runtime → Change runtime type → **CPU** (**0 GPU units**) → **Run all** → allow Drive. About **20-60 minutes**, mostly reading from
Drive. If it stops or disconnects, press **Run all** again: finished parts are kept. At the end take a screenshot of the **STATUS** block.
"""),
    BOOT,
    code(r'''
# 1. Frozen rules, labels and checks (about 2 minutes)
!pip install -q -e . --no-deps
import hashlib, json, subprocess, time, zipfile
from pathlib import Path
import pandas as pd
from frcd import chokepoint as cp, colab, datasets, degrade, grvanalysis as G, paperlogs as L, repairspots as R, stats as S, wider_official
T0 = time.time()
dirs = colab.drive_dirs(); O = dirs['outputs']; OUTD = O / 'study_v1'; FIN = O / 'analysis_v1' / 'final'
OUT = O / 'analysis_v1' / 'repaired_spots'; (OUT / 'rows').mkdir(parents=True, exist_ok=True)
COMMIT = subprocess.run(['git', 'log', '-1', '--format=%h'], capture_output=True, text=True).stdout.strip()
J = lambda f: json.loads(Path('configs/frozen', f).read_text())
TAUS, TAUS_E2, MODELS = J('operating_thresholds_v1.json')['taus'], J('operating_thresholds_e2_v1.json')['taus'], J('grv_v1.json')['models']
tau = lambda key: G.tau_of(key, TAUS, TAUS_E2, MODELS)
CUTS = R.frozen()
f = O / 'e3_v1' / 'val_candidates.csv.gz'
new, worst = R.cutoffs(pd.read_csv(f), J('e3_gate_v1.json')['gates'], TAUS)
assert worst < 1e-9 and all(abs(new[k][d] - CUTS[k][d]) < 1e-9 for k in new for d in new[k]), 'cut-offs are not re-derived'
print('check passed: all cut-offs re-derived from the validation candidates')
KEY = hashlib.sha256(b''.join(Path(p).read_bytes() for p in ('src/frcd/repairspots.py', 'configs/frozen/repair_rules_v1.json', 'configs/frozen/grv_v1.json'))).hexdigest()[:10]

base = colab.extract_local(dirs['datasets'] / 'wider_face' / 'wider_face_split.zip', 'wider_val')
r = datasets.load_wider_annotations(base / 'wider_face_split' / 'wider_face_val_bbx_gt.txt')
datasets.apply_wider_keep(r, wider_official.load_gt(wider_official.download_gt(dirs['datasets'] / 'wider_face' / 'eval_gt')), 'hard')
GW = {x['image_id']: (x['boxes'], x['ignore']) for x in r}
sub = pd.read_csv(O / 'manifests' / 'wider_subset_v2.csv'); IA = sorted(sub[sub.split == 'test'].image_id)
IB = sorted(pd.read_csv(O / 'manifests' / 'wider_testB_v1_n400.csv').image_id)
sub = pd.read_csv(O / 'manifests' / 'darkface_subset_v1.csv'); ID = sorted(sub[sub.split == 'test'].image_id)
GD = L.darkface_gt(dirs['datasets'] / 'dark_face' / 'DarkFace_Train.zip', ID)
with zipfile.ZipFile(O / 'chokepoint_annot' / 'final_v1' / 'labels_final_v1.zip') as z:
    z.extractall('/content/final_v1_labels')
gt = pd.read_csv(O / 'chokepoint_annot' / 'final_v1' / 'gt_final_v1.csv')
GC = {x['image_id']: (x['boxes'], x['ignore']) for x in cp.load_reviewed(Path('/content/final_v1_labels'), gt)}
IC = sorted(gt[gt.split == 'test'].image.str[:-4])
assert (len(IA), len(IB), len(ID), len(IC)) == (600, 400, 452, 503) and not set(IA) & set(IB), 'image lists changed'
print('images: test-A 600, test-B 400, DARK FACE 452, ChokePoint 503')
'''),
    code(r'''
# 2. Read the logs (about 20-50 minutes; finished conditions are kept on Drive)
C14 = list(degrade.CONDITIONS)
walks = L.cluster_weights(L.clusters(gt, IC))
SETS = [('ChokePoint s2', 'chokepoint_test_grv', ['real_s2'], IC, GC, walks, 'real'), ('ChokePoint x4', 'chokepoint_test_grv', ['real_down4_s4'], IC, GC, walks, 'real'),
        ('ChokePoint x8', 'chokepoint_test_x8', ['real_down8_s4'], IC, GC, walks, 'real'),
        ('DARK FACE', 'darkface_test_grv', ['real_lowlight_s2'], ID, GD, S.resample_weights(len(ID)), 'real'),
        ('test-A', 'wider_test_grv', C14, IA, GW, S.resample_weights(len(IA)), 'testA'), ('test-B', 'wider_testB', C14, IB, GW, S.resample_weights(len(IB)), 'testB')]
SUM, ROWS = [], {}
for name, tag, conds, ids, g, W, tab in SETS:
    hal, met = pd.read_csv(FIN / f'{tab}_hallucination.csv'), pd.read_csv(FIN / f'{tab}_metrics.csv')
    if tab == 'real':
        hal, met = hal[hal.data == name], met[met.data == name]
    parts = []
    for c in conds:
        t, q = time.time(), OUT / 'rows' / f"{name.replace(' ', '_')}_{c}_{KEY}.csv.gz"
        d = pd.read_csv(q) if q.exists() else R.condition_table(OUTD, tag, c, ids, g, CUTS, MODELS, tau)
        w = R.check_16c(d, hal, met)                       # stops if a published number is not reproduced
        if not q.exists():
            d.to_csv(q, index=False)
        parts.append(d)
        print(f'{name} {c}: {d.image_id.nunique()} images, equal to 16c (largest difference {w:.0e}), {(time.time() - t) / 60:.1f} min')
    ROWS[name] = pd.concat(parts, ignore_index=True)
    for pre in ['none'] + (['LL_'] if name == 'DARK FACE' else []):
        SUM.append(R.summary(ROWS[name], ids, W, name, pre))
SUM = pd.concat(SUM, ignore_index=True)
SUM.to_csv(OUT / 'summary.csv', index=False)
pd.concat([R.summary(x, ids, W[:200], name).assign(cond=c) for name, _, _, ids, _, W, tab in SETS if tab != 'real' for c, x in ROWS[name].groupby('cond')],
          ignore_index=True).drop(columns=['same90', 'same_reported']).to_csv(OUT / 'per_condition.csv', index=False)
'''),
    code(r'''
# STATUS
p1 = lambda x: f'{100 * x:5.1f}'
ci = lambda r, k: f'{100 * r[k]:+.1f} [{100 * r[k + "_lo"]:.1f}, {100 * r[k + "_hi"]:.1f}]'
NAME = {'retinaface_r50': 'RetinaFace', 'scrfd_10g': 'SCRFD', 'yolo5face_m': 'YOLO5Face'}
W_, N_ = R.verdict(SUM)
T_ = ['=' * 100, f'STATUS: 17c FINISHED | {(time.time() - T0) / 60:.0f} min | code {COMMIT} | every published number reproduced', '=' * 100,
      'A. Real faces among the repaired spots (%) / labelled faces that get repaired (%)',
      f'{"":33s}' + ''.join(f'{x:>16s}' for x in ('everything', 'GRV gate', 'score cut', 'only reported', 'gate, same'))]
for _, r in SUM.iterrows():
    T_.append(f"{r.data + (' brightened' if r.pre != 'none' else ''):22s}{NAME[r.det]:11s}" + ''.join(f"{p1(r['share_' + k])} /{p1(r['cov_' + k])}   " for k in ('all', 'gate', 'score', 'reported', 'gate_m')))
T_ += ['', 'B. Decisive comparisons, points (cleaner / faces kept; yes = the rule of 10.15 holds)']
for _, r in SUM[SUM.data.isin(['test-A', 'test-B'])].iterrows():
    T_.append(f"{r.data:8s}{NAME[r.det]:11s} gate - score cut: {ci(r, 'dshare_gate_score')} / {ci(r, 'dcov_gate_score')} {'YES' if r.same90 else 'no'}"
              f" | gate, same - only reported: {ci(r, 'dshare_gate_m_reported')} / {ci(r, 'dcov_gate_m_reported')} {'YES' if r.same_reported else 'no'}")
T_ += ['', 'C. Real runs: labelled faces newly reported / lost against bicubic (%), and false alarms per image (bicubic -> pipeline)']
for _, r in SUM.iterrows():
    T_.append(f"{r.data + (' brightened' if r.pre != 'none' else ''):22s}{NAME[r.det]:11s}" + ' | '.join(
        f"{n}: +{100 * r['new_' + a]:.1f} / -{100 * r['lost_' + a]:.1f}, {r['fp_P1s']:.2f} -> {r['fp_' + a]:.2f}" for n, a in (('GRV GFPGAN', 'GRV_gfpgan'), ('GRV CodeFormer', 'GRV_codeformer_0.5'), ('gate + verify', 'VP1'))))
T_ += ['', f'Detectors where it holds: {N_}', f'RESULT: {W_}', '=' * 100]
print('\n'.join(T_)); (OUT / 'SUMMARY.txt').write_text('\n'.join(T_))
print('Drive folder: outputs/analysis_v1/repaired_spots')
from google.colab import drive
drive.flush_and_unmount()   # finish writing every file to Drive
'''),
]

NB["17b_example_pictures.ipynb"] = [
    md("""
# 17b — Example pictures: real and invented faces (DECISIONS 10.12, 10.14)

Makes the example pictures of the paper from **ChokePoint** frames: spots that GFPGAN turned into a "face", the same spots after every
enlarging method, whole frames with all three pipelines, GRV step by step, the 14 damage types, one real face enlarged in different
ways, and the cases where GRV still fails. The examples are chosen by fixed rules from the logs, not by hand.

**How to run:** Runtime → Change runtime type → **T4 GPU** (free) → **Run all** → allow Drive. About **20-25 minutes**, most of it
set-up. If it stops, press **Run all** again. Take screenshots of the pictures and the **STATUS** block.
"""),
    BOOT, INSTALL,
    code(r'''
# Load frames, logs, detector, restorers and the frozen GRV files (about 5-8 minutes)
import json, shutil, subprocess, zipfile, cv2, numpy as np, pandas as pd, torch
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display
from frcd import checks, chokepoint as cp, colab, detectors, examples as X, gate, grvanalysis as G, restore, study
assert torch.cuda.is_available(), 'needs a GPU: Runtime -> Change runtime type -> T4 GPU'
print(torch.cuda.get_device_name(0), '| torch', torch.__version__)
dirs = colab.drive_dirs()
OUTD = dirs['outputs'] / 'study_v1'
COMMIT = subprocess.run(['git', 'log', '-1', '--format=%h'], capture_output=True, text=True).stdout.strip()
DET, RS = X.DET, X.RESTORER

A_ = dirs['outputs'] / 'chokepoint_annot'
PKG, FIN = Path('/content/review_pkg'), Path('/content/final_v1_labels')
if not (PKG / 'manifest_v1.csv').exists():
    with zipfile.ZipFile(A_ / 'package_v1.zip') as z:
        z.extractall(PKG)
if not FIN.exists():
    with zipfile.ZipFile(A_ / 'final_v1' / 'labels_final_v1.zip') as z:
        z.extractall(FIN)
gtc = pd.read_csv(A_ / 'final_v1' / 'gt_final_v1.csv')
GT = {r['image_id']: (r['boxes'], r['ignore']) for r in cp.load_reviewed(FIN, gtc)}
g_ = gtc[gtc.split == 'test']
FILE = dict(zip(g_.image.str[:-4], g_.image))
IDS = sorted(FILE)
assert len(IDS) == 503 and all((PKG / 'images' / f).exists() for f in FILE.values())

TAUS = json.load(open('configs/frozen/operating_thresholds_v1.json'))['taus']
GV = json.load(open('configs/frozen/grv_v1.json'))['models']
TAU, TAU_G = TAUS[DET], GV[f'GRV|{RS}|{DET}']['tau']
FZ = json.load(open('configs/frozen/e3_gate_v1.json'))['gates'][DET]
E3 = dirs['outputs'] / 'e3_v1'
assert detectors.sha256_file(E3 / FZ['weights']) == FZ['sha256'], 'gate weights changed'
GATE = gate.Gate(torch.load(E3 / FZ['weights'], map_location='cpu', weights_only=False), FZ['threshold'], device='cuda')
det = detectors.build_detector(DET, dirs['weights'], use_gpu=True)
det.max_side = detectors.MAX_SIDE_REAL
MODELS = {'esr2': restore.RealESRGAN(2, dirs['weights']), 'esr4': restore.RealESRGAN(4, dirs['weights']), 'gfpgan': restore.FaceRestorer('gfpgan', dirs['weights']),
          'codeformer': restore.FaceRestorer('codeformer', dirs['weights']), 'e3_gates': {DET: GATE}}
print(f'ready: {len(IDS)} test frames, detector {DET}, threshold {TAU:.4f}, GRV threshold {TAU_G:.4f}')
'''),
    code(r'''
# Choose the examples from the logs (rules of DECISIONS 10.12). First: the invented-face rate must equal notebook 16c's.
COND = 'real_s2'                                   # frames at their original size
L_main, L_grv = study.read_condition(OUTD, 'chokepoint_test', COND), study.read_condition(OUTD, 'chokepoint_test_grv', COND)
assert not [i for i in IDS if i not in L_main or i not in L_grv], 'log incomplete'
MERGED = {i: G.merge(L_main[i], L_grv[i], None, COND, GV) for i in IDS}
SPOTS = X.spots(MERGED, L_grv, GT, COND, TAU, TAU_G)
ref = pd.read_csv(dirs['outputs'] / 'analysis_v1' / 'final' / 'real_hallucination.csv')
ref = ref[(ref.data == 'ChokePoint s2') & (ref.det == DET) & (ref.pre == 'none')].set_index('arm')
n_bg, n_inv, n_grv = len(SPOTS), int(SPOTS.invented.sum()), int(SPOTS.invented_grv.sum())
assert n_bg == ref.n_bg[f'P3_{RS}'], (n_bg, ref.n_bg[f'P3_{RS}'])
assert abs(n_inv / n_bg - ref.H[f'P3_{RS}']) < 1e-9 and abs(n_grv / n_bg - ref.H[f'GRV_{RS}']) < 1e-9, 'rates differ from 16c'
print(f'check 1 passed: same rates as 16c. {n_bg} background spots in {len(IDS)} frames: restore-all invents a face in {n_inv} '
      f'({100 * n_inv / n_bg:.1f}%), GRV in {n_grv} ({100 * n_grv / n_bg:.1f}%)')
EX = X.order_examples(SPOTS)
FR = X.order_frames(MERGED, SPOTS, GT, TAU, TAU_G)
FA = X.order_faces(GT, IDS)
print('invented-face examples to try:', len(EX), '| whole frames to try:', len(FR), '| one-face frames:', len(FA))
display(EX[EX.frame_rank == 0].groupby('camera').head(3)[['camera', 'spot_rank', 'frames', 'image_id', 'score_before', 'score_after', 'gate_p', 'score_grv']].round(3))
'''),
    code(r'''
# Make the pictures again on the GPU (about 3-6 minutes). An example is kept only if the new run agrees with the log.
ARMS = ('P1', f'P3_{RS}', f'P3e_{RS}')
CACHE, LOGROWS = {}, []
def again(iid):
    if iid not in CACHE:
        img = cv2.imread(str(PKG / 'images' / FILE[iid]))
        o, rec = X.rerun(img, COND, iid, det, MODELS, GT[iid], ARMS)
        CACHE[iid] = (img, o, rec, X.rerun_merged(rec, COND, GV))
    return CACHE[iid]

ITEMS = []
for cam, g in EX.groupby('camera'):
    got = 0
    for sr, s in g.groupby('spot_rank'):
        if got == 2:
            break
        for r in s.head(5).itertuples():
            if got and not X.separate(ITEMS[-1]['box'], (r.x1, r.y1, r.x2, r.y2), ITEMS[-1]['frame_hw']):
                continue                           # the same object again
            img, o, rec, m = again(r.image_id)
            ok, info = X.same_decision(r, m, rec, COND, TAU, TAU_G)
            LOGROWS.append({'figure': 'fig_examples', 'camera': cam, 'spot_rank': sr, 'frame_rank': r.frame_rank, 'image_id': r.image_id, 'used': ok,
                            'frames_with_spot': r.frames, 'log_before': r.score_before, 'log_after': r.score_after, 'log_gate_p': r.gate_p, 'log_grv': r.score_grv, **info})
            if ok:
                ITEMS.append({'frame_hw': img.shape[:2], 'box': (r.x1, r.y1, r.x2, r.y2), 'region': X.square_region((r.x1, r.y1, r.x2, r.y2), img.shape[:2], 2.0),
                              'before': o['images']['P1'], 'after': o['images'][f'P3_{RS}|{DET}'], 'image_id': r.image_id, **info})
                got += 1
                break
assert len(ITEMS) == 4, f'only {len(ITEMS)} of 4 examples: take a screenshot'

FRAMES = {}
for cam, g in FR.groupby('camera'):
    for r in g.head(6).itertuples():
        img, o, rec, m = again(r.image_id)
        c1 = checks.similar(L_main[r.image_id]['dets'][f'P1|{DET}'], rec['dets'][f'P1|{DET}'], 0.3, 0.8, 0.05)
        fig, n = X.fig_frame(img, o, m, GT[r.image_id], TAU, TAU_G)
        ok = bool(c1[0]) and n[f'P3_{RS}'][1] >= 1 and n[f'GRV_{RS}'][1] == 0 and n[f'P3_{RS}'][0] >= r.faces and n[f'GRV_{RS}'][0] >= r.faces
        LOGROWS.append({'figure': f'fig_frame_{cam}', 'camera': cam, 'frame_rank': r.frame_rank, 'image_id': r.image_id, 'used': ok, 'log_invented': r.invented, 'new_counts': str(n), 'p1_agrees': str(c1),
                        'inset': 'gate accepted it, verify rejected it' if n.get('inset_restored_by_grv') else 'gate rejected it'})
        if ok:
            FRAMES[cam] = fig
            break
        plt.close(fig)
assert set(FRAMES) == set(FR.camera), f'whole-frame pictures missing: {set(FR.camera) - set(FRAMES)}: take a screenshot'
print('check 2 passed: the new pictures show the same decisions as the logs')

r = FA.iloc[0]
img8 = cv2.imread(str(PKG / 'images' / FILE[r.image_id]))
o8, rec8 = X.rerun(img8, 'real_down8_s4', r.image_id, det, MODELS, GT[r.image_id], ('P1', 'P2', 'P3_gfpgan', 'P3_codeformer_0.5'))
FACE, sc8 = X.fig_face(img8, o8, rec8, GT[r.image_id], TAU)
LOGROWS.append({'figure': 'fig_face', 'image_id': r.image_id, 'used': True, 'new_counts': str({k: round(v, 3) for k, v in sc8.items()})})
del o8
'''),
    code(r'''
# More pictures (rules iv - vii of DECISIONS 10.14; about 2-4 minutes)
MORE, CAP2 = {}, {}
# (iv) the 14 damage types on the frame of fig_face
MORE['fig_damage_examples'] = X.fig_damage_grid(img8, r.image_id, GT[r.image_id])
CAP2['fig_damage_examples'] = 'The 14 synthetic conditions on one frame, as the pipelines receive them (enlarged without smoothing). Same person as fig_face. OPTIONAL: shows a person, use only if Sir agrees. '
LOGROWS.append({'figure': 'fig_damage_examples', 'image_id': r.image_id, 'used': True})

# (v) GRV step by step on the whole-frame example of camera C1
w = [x for x in LOGROWS if x['figure'] == 'fig_frame_C1' and x['used']][0]['image_id']
img, o, rec, m = again(w)
MORE['fig_walkthrough'], n = X.fig_walkthrough(img, o, rec, m, GT[w], COND, FZ['threshold'], TAU, TAU_G)
CAP2['fig_walkthrough'] = (f'GRV on one real CCTV frame (SCRFD, GFPGAN). (a) All {n["candidates"]} candidates; blue: accepted by the gate (probability from {FZ["threshold"]:.2f}), dashed: rejected. (b) Only the accepted ones are restored. '
                           f'(c) Detections after restoring that at least one score would report; green: reported (new score from {TAU_G:.2f}), dashed: removed by the verify step. Same frame as fig_frame_C1. ')
LOGROWS.append({'figure': 'fig_walkthrough', 'image_id': w, 'used': True, 'new_counts': str(n)})

# (vi) the spots of fig_examples after every enlarging method
METH = []
for it in ITEMS:
    img = cv2.imread(str(PKG / 'images' / FILE[it['image_id']]))
    o, rec = X.rerun(img, COND, it['image_id'], det, MODELS, GT[it['image_id']], ('P1', 'P2', 'P3_gfpgan', 'P3_codeformer_0.5', f'P3e_{RS}'))
    dd = X.rerun_merged(rec, COND, GV)['dets']
    sc = {a: float(X.A.best_score(np.array([it['box']]), X.A.arr(dd[f'{a}|{DET}']))[0]) for a, _ in X.METHODS}
    key = {'P1': 'P1', 'P2': 'P2', 'P3_gfpgan': f'P3_gfpgan|{DET}', 'P3_codeformer_0.5': f'P3_codeformer_0.5|{DET}', f'GRV_{RS}': f'P3e_{RS}|{DET}'}
    METH.append({'patches': {a: X.patch(o['images'][key[a]], it['frame_hw'], it['region']) for a, _ in X.METHODS}, 'scores': sc,
                 'taus': {a: TAU_G if a.startswith('GRV') else TAU for a, _ in X.METHODS}})
    LOGROWS.append({'figure': 'fig_methods', 'camera': X.camera(it['image_id']), 'image_id': it['image_id'], 'used': True, 'new_counts': str({k: round(v, 3) for k, v in sc.items()})})
MORE['fig_methods'] = X.fig_methods(METH)
CAP2['fig_methods'] = f'The four background spots of fig_examples after every enlarging method, with the SCRFD score at that place. Orange frame: reported as a face (score from {TAU:.2f}; GRV: from {TAU_G:.2f}). The spots were chosen because GFPGAN invents a face there, so this figure does not compare how often each method does it. '

# (vii) where GRV still invents a face: 8x smaller frames. First: the rate must equal 16c's again.
COND8 = 'real_down8_s4'
L8 = study.read_condition(OUTD, 'chokepoint_test_x8', COND8)
assert not [i for i in IDS if i not in L8], 'x8 log incomplete'
M8 = {i: G.merge(L8[i], L8[i], None, COND8, GV) for i in IDS}
S8 = X.spots(M8, L8, GT, COND8, TAU, TAU_G)
ref8 = pd.read_csv(dirs['outputs'] / 'analysis_v1' / 'final' / 'real_hallucination.csv')
ref8 = ref8[(ref8.data == 'ChokePoint x8') & (ref8.det == DET) & (ref8.pre == 'none')].set_index('arm')
assert len(S8) == ref8.n_bg[f'GRV_{RS}'] and abs(S8.invented_grv.mean() - ref8.H[f'GRV_{RS}']) < 1e-9, '8x rates differ from 16c'
FAILS = []
for q in X.order_failures(S8).itertuples():
    img = cv2.imread(str(PKG / 'images' / FILE[q.image_id]))
    o, rec = X.rerun(img, COND8, q.image_id, det, MODELS, GT[q.image_id], ('P1', f'P3e_{RS}'))
    sg, bx = X.grv_score(q, X.rerun_merged(rec, COND8, GV))
    ok = sg >= TAU_G
    LOGROWS.append({'figure': 'fig_failures', 'camera': q.camera, 'image_id': q.image_id, 'used': ok, 'log_before': q.score_before, 'log_gate_p': q.gate_p, 'log_grv': q.score_grv, 'new_grv': sg})
    if ok:
        rg = X.square_region((q.x1, q.y1, q.x2, q.y2), img.shape[:2], 2.4)
        FAILS.append({'region': rg, 'before': X.patch(o['images']['P1'], img.shape[:2], rg), 'after': X.patch(o['images'][f'P3e_{RS}|{DET}'], img.shape[:2], rg),
                      'box': bx, 'before_score': q.score_before, 'score': sg, 'gate_p': q.gate_p})
if FAILS:
    MORE['fig_failures'] = X.fig_failures(FAILS)
    CAP2['fig_failures'] = (f'Failures of GRV at 8x lower resolution: background spots that it reports as a face ({int(S8.invented_grv.sum())} of {len(S8)} spots in {len(IDS)} frames; shown: {len(FAILS)}). '
                            f'Gate probabilities below {FZ["threshold"]:.2f} mean that this spot itself was not restored. ')
LOST = {'original size': X.lost_faces(MERGED, {i: GT[i] for i in IDS}, TAU, TAU_G), '8x smaller': X.lost_faces(M8, {i: GT[i] for i in IDS}, TAU, TAU_G)}
print('check 3 passed: 8x rates equal 16c')
for k, v in LOST.items():
    print(f'real faces, {k}: {v["faces"]} labelled, bicubic reports {v["bicubic"]}, GRV {v["grv"]} (only bicubic: {v["only_bicubic"]}, only GRV: {v["only_grv"]})')
'''),
    code(r'''
# Save and show
LOCAL = Path('/content/paper_17b'); shutil.rmtree(LOCAL, ignore_errors=True); LOCAL.mkdir()
FIGS = {'fig_examples': X.fig_invented_examples(ITEMS), **{f'fig_frame_{c}': f for c, f in FRAMES.items()}, 'fig_face': FACE, **MORE}
CAP = {'fig_examples': f'Background spots in real CCTV frames before and after restoring every candidate (SCRFD, GFPGAN). Numbers: detector score, a face is reported from {TAU:.2f}; gate = probability of a real face, below {FZ["threshold"]:.2f} '
                       f'GRV does not restore. The two most frequent spots of each camera, median-score frame. Over all {len(IDS)} frames restoring everything turned {n_inv} of {n_bg} such spots into a detected face, GRV {n_grv}. ',
       'fig_face': 'One real face at 8x lower resolution, enlarged in different ways, with the SCRFD score (frame with the median face height). OPTIONAL: shows a person, use only if Sir agrees. '}
for c in FRAMES:
    how = [x['inset'] for x in LOGROWS if x['figure'] == f'fig_frame_{c}' and x['used']][0]
    CAP[f'fig_frame_{c}'] = f'One real CCTV frame, all detections above the operating threshold (SCRFD, GFPGAN). GRV on the enlarged spot: {how}. The inset enlarges the same place in all three. Chosen as the frame with the most invented faces for this camera. '
CAP.update(CAP2)
for n, f in FIGS.items():
    f.savefig(LOCAL / f'{n}.pdf', dpi=400, metadata={'CreationDate': None}); f.savefig(LOCAL / f'{n}.png', dpi=300); plt.close(f)
(LOCAL / 'CAPTIONS.json').write_text(json.dumps({'commit': COMMIT, 'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'captions': {k: v + X.CREDIT for k, v in CAP.items()}}, indent=1))
pd.DataFrame(LOGROWS).to_csv(LOCAL / 'examples.csv', index=False)
(LOCAL / 'real_faces_missed.json').write_text(json.dumps(LOST, indent=1))
OUT = dirs['outputs'] / 'paper_v1' / '17b'
shutil.copytree(LOCAL, OUT, dirs_exist_ok=True)
shutil.make_archive('/content/paper_17b', 'zip', LOCAL); shutil.copy('/content/paper_17b.zip', OUT.parent / 'paper_17b.zip')
assert all((OUT / p.name).stat().st_size == p.stat().st_size for p in LOCAL.iterdir()), 'not copied to Drive correctly'
for n in FIGS:
    display(Markdown(f'**{n}**: {CAP[n]}{X.CREDIT}')); display(Image(str(LOCAL / f'{n}.png'), width=560 if n in ('fig_examples', 'fig_methods', 'fig_failures') else 1000))
display(pd.DataFrame(LOGROWS)[['figure', 'camera', 'image_id', 'used']])
'''),
    code(r'''
# STATUS
u = pd.DataFrame(LOGROWS)
print('=' * 70)
print(f'STATUS: 17b FINISHED | {len(FIGS)} pictures | examples skipped because the new run differed: {int((~u.used).sum())} | code {COMMIT}')
print(f'invented faces over all frames: restore-all {n_inv}/{n_bg}, GRV {n_grv}/{n_bg} (equal to 16c)')
print('real faces reported (bicubic / GRV / labelled):', '; '.join(f'{k} {v["bicubic"]} / {v["grv"]} / {v["faces"]}' for k, v in LOST.items()))
if 'fig_failures' not in FIGS:
    print('NOTE: fig_failures was left out: the new run did not repeat any of the logged failures')
print('Drive folder: outputs/paper_v1/17b  |  zip for Overleaf: outputs/paper_v1/paper_17b.zip')
print('=' * 70)
from google.colab import drive, runtime
drive.flush_and_unmount()   # finish writing every file to Drive before the runtime goes away
runtime.unassign()
'''),
]


CPU_NOTEBOOKS = {"17a_paper_figures.ipynb", "16_analysis_val.ipynb", "16b_analysis_test.ipynb", "16c_final_analysis.ipynb", "18a_e2_train_data.ipynb"}


def main():
    out = ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    for name, cells in NB.items():
        meta = ({"colab": {"provenance": []}} if name in CPU_NOTEBOOKS else
                {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}})
        nb = {"cells": cells,
              "metadata": {**meta,
                           "kernelspec": {"name": "python3", "display_name": "Python 3"},
                           "language_info": {"name": "python"}},
              "nbformat": 4, "nbformat_minor": 5}
        (out / name).write_text(json.dumps(nb, indent=1))
        print("wrote", name)


if __name__ == "__main__":
    main()
