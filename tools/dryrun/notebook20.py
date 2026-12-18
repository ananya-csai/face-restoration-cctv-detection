"""Dry run of notebook 20 (from the notebook 13 dry run). Execute notebook 13's code cells with stand-ins for Colab, Drive, GPU and the models;
real loaders for ChokePoint (zips, YOLO labels) and DARK FACE (label files)."""
import json, sys, types, shutil, zipfile
from pathlib import Path
import numpy as np, pandas as pd, cv2
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'src'), str(REPO)]
from tests.test_pipeline import StubDet, StubRestorer
import torch
from frcd import colab, detectors, restore

ROOT = Path('/tmp/dryrun20/drive'); shutil.rmtree(ROOT, ignore_errors=True)
for d in ('/content/review_pkg', '/content/final_v1_labels'):
    shutil.rmtree(d, ignore_errors=True)
rng = np.random.default_rng(0)
def im(): return (rng.random((150, 200, 3)) * 255).astype(np.uint8)
# ChokePoint: package zip (manifest + images), final labels zip, gt csv
A = ROOT / 'outputs/chokepoint_annot'; (A / 'final_v1').mkdir(parents=True)
tmp = Path('/tmp/dryrun20/build'); shutil.rmtree(tmp, ignore_errors=True); (tmp / 'images').mkdir(parents=True); (tmp / 'labels').mkdir()
rows = []
for k in range(623):
    name = f'P1E_S1_C1_{k:05d}.jpg'; cv2.imwrite(str(tmp / 'images' / name), im())
    sp = 'val' if k < 120 else 'test'
    lab = '' if k % 7 == 0 else '0 0.5 0.4 0.1 0.15\n' + ('1 0.2 0.2 0.05 0.05\n' if k % 11 == 0 else '')
    (tmp / 'labels' / f'{name[:-4]}.txt').write_text(lab)
    rows.append({'image': name, 'split': sp, 'unit': 'P1E', 'kind': 'person'})
pd.DataFrame(rows).to_csv(tmp / 'manifest_v1.csv', index=False)
with zipfile.ZipFile(A / 'package_v1.zip', 'w') as z:
    z.write(tmp / 'manifest_v1.csv', 'manifest_v1.csv')
    for f in (tmp / 'images').iterdir(): z.write(f, f'images/{f.name}')
with zipfile.ZipFile(A / 'final_v1/labels_final_v1.zip', 'w') as z:
    for f in (tmp / 'labels').iterdir(): z.write(f, f.name)
pd.DataFrame(rows).to_csv(A / 'final_v1/gt_final_v1.csv', index=False)
# DARK FACE: images + label files + subset manifest
DFI = ROOT / 'darkface/images'; DFL = ROOT / 'darkface/labels'; DFI.mkdir(parents=True); DFL.mkdir(parents=True)
drows = []
for k in range(1, 701):
    cv2.imwrite(str(DFI / f'{k}.png'), (im() * 0.2).astype(np.uint8))
    (DFL / f'{k}.txt').write_text('2\n20 20 40 45\n100 60 115 80\n')
    if k <= 600:
        drows.append({'image_id': f'darkface_{k}', 'file': f'{k}.png', 'split': 'val' if k <= 148 else 'test'})
(ROOT / 'outputs/manifests').mkdir(parents=True)
pd.DataFrame(drows).to_csv(ROOT / 'outputs/manifests/darkface_subset_v1.csv', index=False)

colab.drive_dirs = lambda: {'datasets': ROOT / 'datasets', 'outputs': ROOT / 'outputs', 'weights': ROOT / 'weights'}
colab.darkface_local = lambda: {'images': DFI, 'labels': DFL}
colab.get_yolo5face = lambda: {}
SIDES = []
class SD(StubDet):
    max_side = 1024
    def detect(self, img, thr):
        SIDES.append(self.max_side); return super().detect(img, thr)
detectors.build_detector = lambda n, w, use_gpu=True: SD({'retinaface_r50': .9, 'scrfd_10g': .8, 'yolo5face_m': .7}[n])
class ESR:
    def __init__(self, s, w, half=True, tile=0): self.s, self.half = s, True
    def __call__(self, lr): return np.repeat(np.repeat(lr, self.s, 0), self.s, 1)
restore.RealESRGAN = ESR
restore.FaceRestorer = lambda n, w: StubRestorer()
restore.ZeroDCE = lambda w: (lambda x: x)
torch.cuda.is_available = lambda: True
torch.cuda.get_device_name = lambda i=0: 'FAKE-L4'
torch.cuda.synchronize = lambda: None
torch.cuda.reset_peak_memory_stats = lambda: None
torch.cuda.max_memory_allocated = lambda: 6e9
torch.cuda.empty_cache = lambda: None
gc = types.ModuleType('google.colab'); rt = types.ModuleType('google.colab.runtime')
gc.drive = types.SimpleNamespace(flush_and_unmount=lambda: print('[drive.flush_and_unmount called]'))
UN = []; rt.unassign = lambda: UN.append(1); gc.runtime = rt
sys.modules.setdefault('google', types.ModuleType('google')); sys.modules['google.colab'] = gc; sys.modules['google.colab.runtime'] = rt


# --- WIDER stand-ins (as in the notebook 14 dry run)
from frcd import datasets, wider_official, pipeline, runlog, study, degrade
import frcd.offtheshelf as OT
IMG = ROOT / 'wider_images'
wids = [f'img{k:03d}' for k in range(800)]
wrecs = []
for k, i in enumerate(wids):
    rel = f'0--x/{i}.jpg'; (IMG / '0--x').mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(IMG / rel), (rng.random((96, 128, 3)) * 255).astype(np.uint8))
    wrecs.append({'image_id': i, 'file': rel, 'boxes': np.array([[20., 20, 50, 50]]), 'ignore': np.array([False])})
pd.DataFrame({'image_id': wids, 'split': ['val'] * 200 + ['test'] * 600}).to_csv(ROOT / 'outputs/manifests/wider_subset_v2.csv', index=False)
colab.wider_local = lambda: {'images': IMG, 'gt_txt': 'x'}
datasets.load_wider_annotations = lambda p: wrecs
datasets.apply_wider_keep = lambda r, g, s: {'kept_faces_matched': 1}
wider_official.download_gt = lambda d: d
wider_official.load_gt = lambda d: []
class FakeP4:
    made = []
    def __init__(self, name, wdir, w=0.5, face=None, bg=None):
        self.name, self.last_n_faces, self.calls = name, 2, 0; FakeP4.made.append(self)
    def __call__(self, img, s):
        self.calls += 1; return np.repeat(np.repeat(img, s, 0), s, 1)
OT.WholeImageRestorer = FakeP4
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.show = lambda: None
# notebook 12 log line for the P1 check (made by the same pipeline code)
dets12 = {n: SD(v) for n, v in {'retinaface_r50': .9, 'scrfd_10g': .8, 'yolo5face_m': .7}.items()}
i0 = sorted(wids[200:])[0] if False else wids[200]
o = pipeline.run_image(cv2.imread(str(IMG / f'0--x/{i0}.jpg')), 's4_blur', i0, dets12, {}, arms=('P1',))
runlog.append(ROOT / 'outputs/study_v1/wider_test/s4_blur/shard0of2.jsonl', study.record(o, i0))

nb = json.load(open(REPO / 'notebooks/20_offtheshelf_and_chokepoint_x4.ipynb'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'][2:]
import os; os.chdir(REPO)
def run(extra=''):
    g = {'display': lambda d: print(d.to_string())}
    for k, src in enumerate(cells):
        src = '\n'.join(l for l in src.splitlines() if not l.strip().startswith('!'))
        exec(compile(src + ('\n' + extra if k == 0 else ''), f'cell{k}', 'exec'), g)
    return g
OUT = ROOT / 'outputs/study_v1'
# guard: estimate above MAX_HOURS stops before any image is saved
try:
    run("MAX_HOURS = -1"); raise AssertionError('guard did not stop')
except RuntimeError as e:
    assert 'STOPPED before the real run' in str(e); print('guard ok')
assert not (OUT / 'chokepoint_test_x4').exists()
SIDES.clear()
g = run()
assert g['status'] == 'finished', g['status']
want = 503 + 503 + 452 + 600 * 14
assert int(g['prog'].done.sum()) == want, (int(g['prog'].done.sum()), want)
x4 = json.loads(open(OUT / 'chokepoint_test_x4/real_down4_s4/shard0of1.jsonl').readline())
assert x4['params']['down'] == 4 and {'P0|scrfd_10g', 'P3o_gfpgan|retinaface_r50', 'P3g_codeformer_0.5|yolo5face_m', 'P4_codeformer|scrfd_10g'} <= set(x4['dets'])
dfr = json.loads(open(OUT / 'darkface_test_p4/real_lowlight_s2/shard0of1.jsonl').readline())
assert {'P4_gfpgan|retinaface_r50', 'LL_P4_codeformer|yolo5face_m'} <= set(dfr['dets']) and dfr['p4_faces']['LL_P4_gfpgan'] == 2
wl = json.loads(open(OUT / 'wider_test_p4/s2_lowlight/shard0of1.jsonl').readline())
wn = json.loads(open(OUT / 'wider_test_p4/s2_none/shard0of1.jsonl').readline())
assert 'LL_P4_gfpgan|scrfd_10g' in wl['dets'] and not any(k.startswith('LL_') for k in wn['dets'])
assert {1024, 2048} == set(SIDES), set(SIDES)        # WIDER at 1024 px, real data at 2048 px
g = run(); assert g['status'] == 'finished' and int(g['prog'].done.sum()) == want      # resume: nothing left
print('records ok; P4 calls:', [m.calls for m in FakeP4.made[-2:]], '| unassign calls:', len(UN))
print('DRY RUN 20 OK')
