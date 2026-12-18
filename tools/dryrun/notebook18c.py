"""Dry run of notebook 18c (from the notebook 20 dry run): the notebook's own code cells with stand-ins for
Colab, Drive, GPU and the detectors; real loaders for ChokePoint (zips, YOLO labels) and DARK FACE (label files).
Runs: the MAX_HOURS guard, a run stopped by the time limit (val incomplete: no thresholds), the full run
(thresholds written), and a rerun with nothing left. The real E2 loaders are tested separately on the
18b dry-run checkpoints (tests/test_e2eval.py and the end of this script)."""
import json, sys, types, shutil, zipfile
from pathlib import Path
import numpy as np, pandas as pd, cv2
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'src'), str(REPO)]
from tests.test_pipeline import StubDet
import torch
from frcd import colab, detectors, restore

ROOT = Path('/tmp/dryrun18c/drive'); shutil.rmtree(ROOT, ignore_errors=True)
for d in ('/content/review_pkg', '/content/final_v1_labels'):
    shutil.rmtree(d, ignore_errors=True)
rng = np.random.default_rng(0)
def im(): return (rng.random((150, 200, 3)) * 255).astype(np.uint8)
A = ROOT / 'outputs/chokepoint_annot'; (A / 'final_v1').mkdir(parents=True)
tmp = Path('/tmp/dryrun18c/build'); shutil.rmtree(tmp, ignore_errors=True); (tmp / 'images').mkdir(parents=True); (tmp / 'labels').mkdir()
rows = []
for k in range(623):
    name = f'P1E_S1_C1_{k:05d}.jpg'; cv2.imwrite(str(tmp / 'images' / name), im())
    sp = 'val' if k < 120 else 'test'
    lab = '' if k % 7 == 0 else '0 0.5 0.4 0.1 0.15\n'
    (tmp / 'labels' / f'{name[:-4]}.txt').write_text(lab)
    rows.append({'image': name, 'split': sp, 'unit': 'P1E', 'kind': 'person'})
pd.DataFrame(rows).to_csv(tmp / 'manifest_v1.csv', index=False)
with zipfile.ZipFile(A / 'package_v1.zip', 'w') as z:
    z.write(tmp / 'manifest_v1.csv', 'manifest_v1.csv')
    for f in (tmp / 'images').iterdir(): z.write(f, f'images/{f.name}')
with zipfile.ZipFile(A / 'final_v1/labels_final_v1.zip', 'w') as z:
    for f in (tmp / 'labels').iterdir(): z.write(f, f.name)
pd.DataFrame(rows).to_csv(A / 'final_v1/gt_final_v1.csv', index=False)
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
    def __init__(self, score, name):
        super().__init__(score); self.name = name
        self.weights = {'sha256': f'{name}-sha', 'epochs': 9}
    def detect(self, img, thr):
        SIDES.append(self.max_side); return super().detect(img, thr)
PRETRAINED = {'retinaface_r50': .9, 'scrfd_10g': .8, 'yolo5face_m': .7}
detectors.build_detector = lambda n, w, use_gpu=True: SD(PRETRAINED[n], n)
E2_CALLS = []
def fake_e2(n, w, e2dir, use_gpu=True):
    E2_CALLS.append((n, Path(e2dir)))
    return SD({'retinaface_r50_e2': .95, 'yolo5face_m_e2': .85}[n], n)
detectors.build_e2_detector = fake_e2
restore.ZeroDCE = lambda w: (lambda x: x)
torch.cuda.is_available = lambda: True
torch.cuda.get_device_name = lambda i=0: 'FAKE-L4'
torch.cuda.synchronize = lambda: None
torch.cuda.empty_cache = lambda: None
gc = types.ModuleType('google.colab'); rt = types.ModuleType('google.colab.runtime')
gc.drive = types.SimpleNamespace(flush_and_unmount=lambda: print('[drive.flush_and_unmount called]'))
UN = []; rt.unassign = lambda: UN.append(1); gc.runtime = rt
sys.modules.setdefault('google', types.ModuleType('google')); sys.modules['google.colab'] = gc; sys.modules['google.colab.runtime'] = rt

from frcd import datasets, wider_official, pipeline, runlog, study
IMG = ROOT / 'wider_images'
wids = [f'img{k:03d}' for k in range(800)]
wrecs = []
for k, i in enumerate(wids):
    rel = f'0--x/{i}.jpg'; (IMG / '0--x').mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(IMG / rel), (rng.random((96, 128, 3)) * 255).astype(np.uint8))
    wrecs.append({'image_id': i, 'file': rel, 'boxes': np.array([[25., 20, 50, 38]]), 'ignore': np.array([False])})
pd.DataFrame({'image_id': wids, 'split': ['val'] * 200 + ['test'] * 600}).to_csv(ROOT / 'outputs/manifests/wider_subset_v2.csv', index=False)
colab.wider_local = lambda: {'images': IMG, 'gt_txt': 'x'}
datasets.load_wider_annotations = lambda p: wrecs
datasets.apply_wider_keep = lambda r, g, s: {'kept_faces_matched': 1}
wider_official.download_gt = lambda d: d
wider_official.load_gt = lambda d: []
# notebook 12 log line for check 1 (made by the same pipeline code with the pretrained stand-ins)
dets12 = {n: SD(v, n) for n, v in PRETRAINED.items()}
i0 = wids[200]
o = pipeline.run_image(cv2.imread(str(IMG / f'0--x/{i0}.jpg')), 's4_blur', i0, dets12, {}, arms=('P1',))
runlog.append(ROOT / 'outputs/study_v1/wider_test/s4_blur/shard0of2.jsonl', study.record(o, i0))

nb = json.load(open(REPO / 'notebooks/18c_e2_eval.ipynb'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'][2:]
import os; os.chdir(REPO)
def run(extra=''):
    g = {'display': lambda d: print(d.to_string())}
    for k, src in enumerate(cells):
        src = '\n'.join(l for l in src.splitlines() if not l.strip().startswith('!'))
        exec(compile(src + ('\n' + extra if k == 0 else ''), f'cell{k}', 'exec'), g)
    return g
OUT = ROOT / 'outputs/study_v1'
TAU = ROOT / 'outputs/analysis_v1/val/operating_thresholds_e2_v1.json'
try:
    run('MAX_HOURS = -1'); raise AssertionError('guard did not stop')
except RuntimeError as e:
    assert 'STOPPED before the real run' in str(e); print('guard ok')
assert not (OUT / 'wider_val_e2').exists()
assert E2_CALLS[0] == ('retinaface_r50_e2', ROOT / 'outputs/e2_v1'), E2_CALLS[0]
g = run('HOURS = 2 / 3600')                                  # stops after about 2 seconds
assert g['status'].startswith('STOPPED at the time limit'), g['status']
assert g['taus'] is None and not TAU.exists()
SIDES.clear()
g = run()
assert g['status'] == 'finished', g['status']
want = 200 * 14 + 503 * 2 + 452 + 600 * 14
assert int(g['prog'].done.sum()) == want, (int(g['prog'].done.sum()), want)
t = json.loads(TAU.read_text())
assert set(t['taus']) == {'retinaface_r50_e2', 'yolo5face_m_e2'} and t['fppi_budget'] == 1.0, t
x4 = json.loads(open(OUT / 'chokepoint_test_e2/real_down4_s4/shard0of1.jsonl').readline())
assert x4['params']['down'] == 4 and set(x4['dets']) == {'P1|retinaface_r50_e2', 'P1|yolo5face_m_e2'}, x4['dets'].keys()
dfr = json.loads(open(OUT / 'darkface_test_e2/real_lowlight_s2/shard0of1.jsonl').readline())
assert set(dfr['dets']) == {'P1|retinaface_r50_e2', 'P1|yolo5face_m_e2', 'LL_P1|retinaface_r50_e2', 'LL_P1|yolo5face_m_e2'}
wl = json.loads(open(OUT / 'wider_test_e2/s4_lowlight/shard0of1.jsonl').readline())
wn = json.loads(open(OUT / 'wider_val_e2/s2_none/shard0of1.jsonl').readline())
assert 'LL_P1|yolo5face_m_e2' in wl['dets'] and set(wn['dets']) == {'P1|retinaface_r50_e2', 'P1|yolo5face_m_e2'}
info = [json.loads(l) for l in open(OUT / 'wider_test_e2/run_info.jsonl')]
assert info[-1]['meta']['detector_weights']['yolo5face_m_e2']['epochs'] == 9
assert {1024, 2048} == set(SIDES), set(SIDES)                 # WIDER at 1024 px, real data at 2048 px
g = run(); assert g['status'] == 'finished' and int(g['prog'].done.sum()) == want      # rerun: nothing left
print('records ok; thresholds', {k: round(v, 3) for k, v in t['taus'].items()}, '| unassign calls:', len(UN))

# The real E2 loaders on the notebook 18b dry-run checkpoints (same file formats as the Colab run).
import importlib; importlib.reload(detectors)
E2 = Path('/tmp/dryrun18b/drive/outputs/e2_v1')
if E2.exists():
    rep = next(p for p in ('/tmp/e2c/yolov5-face', '/tmp/e2dry/yolov5-face', '/tmp/probe/yolov5-face') if Path(p).exists())
    sky = cv2.cvtColor(__import__('skimage.data', fromlist=['x']).astronaut(), cv2.COLOR_RGB2BGR)
    for n in ('retinaface_r50_e2', 'yolo5face_m_e2'):
        d = detectors.build_e2_detector(n, '/tmp/wd', E2, use_gpu=False, yolo5face_repo=rep)
        o = pipeline.run_image(sky, 's2_none', 'astro', {n: d}, {}, arms=('P1',))
        print(n, 'loaded; detections on a real face image:', len(o['dets'][('P1', n)]))
print('DRY RUN 18c OK')
