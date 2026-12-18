"""Dry run of notebook 15 (stand-ins as in notebook 20). Dry run of notebook 20 (from the notebook 13 dry run). Execute notebook 13's code cells with stand-ins for Colab, Drive, GPU and the models;
real loaders for ChokePoint (zips, YOLO labels) and DARK FACE (label files)."""
import json, sys, types, shutil, zipfile
from pathlib import Path
import numpy as np, pandas as pd, cv2
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'src'), str(REPO)]
from tests.test_pipeline import StubDet, StubRestorer
import torch
from frcd import colab, detectors, restore

ROOT = Path('/tmp/dryrun15/drive'); shutil.rmtree(ROOT, ignore_errors=True)
for d in ('/content/review_pkg', '/content/final_v1_labels'):
    shutil.rmtree(d, ignore_errors=True)
rng = np.random.default_rng(0)
def im(): return (rng.random((150, 200, 3)) * 255).astype(np.uint8)
# ChokePoint: package zip (manifest + images), final labels zip, gt csv
A = ROOT / 'outputs/chokepoint_annot'; (A / 'final_v1').mkdir(parents=True)
tmp = Path('/tmp/dryrun15/build'); shutil.rmtree(tmp, ignore_errors=True); (tmp / 'images').mkdir(parents=True); (tmp / 'labels').mkdir()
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

# quality stand-ins: LPIPS (no AlexNet download), piq
from frcd import quality as Q
class FakeLPIPS:
    def __init__(self, device='cuda'): pass
    def __call__(self, a, b, size=None):
        if size: a, b = cv2.resize(a, (size, size)), cv2.resize(b, (size, size))
        assert a.shape == b.shape
        return float(np.abs(a.astype(float) - b).mean() / 255)
Q.LPIPS = FakeLPIPS
piq = types.ModuleType('piq'); piq.brisque = lambda x, data_range=1.0: torch.tensor(float(x.mean()) * 100)
sys.modules['piq'] = piq
_cuda = torch.Tensor.cuda; torch.Tensor.cuda = lambda self, *a, **k: self
# test metrics from 16b for H6 (P1, P2, P3 per condition and detector)
rows = []
for c in degrade.CONDITIONS:
    for det in ('retinaface_r50', 'scrfd_10g', 'yolo5face_m'):
        for arm, ap in (('P1', .5), ('P2', .5 + rng.normal(0, .02)), ('P3_gfpgan', .45 + rng.normal(0, .02)), ('P3_codeformer_0.5', .47)):
            rows.append({'cond': c, 'arm': arm, 'det': det, 'ap50': ap})
(ROOT / 'outputs/analysis_v1/test').mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(ROOT / 'outputs/analysis_v1/test/wider_test_metrics.csv', index=False)

nb = json.load(open(REPO / 'notebooks/15_quality_negative_control.ipynb'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'][2:]
import os; os.chdir(REPO)
def run(extra=''):
    g = {'display': lambda d: print(d.to_string())}
    for k, src in enumerate(cells):
        src = '\n'.join(l for l in src.splitlines() if not l.strip().startswith('!'))
        exec(compile(src + ('\n' + extra if k == 0 else ''), f'cell{k}', 'exec'), g)
    return g
QD = ROOT / 'outputs/quality_v1'; AD = ROOT / 'outputs/analysis_v1/quality'
try:
    run("MAX_HOURS = -1"); raise AssertionError('guard did not stop')
except RuntimeError as e:
    assert 'STOPPED before the real run' in str(e); print('guard ok')
assert not (QD / 'wider.jsonl').exists()
g = run("HOURS = 0.0003")                  # stops early at the time limit ...
print('first session:', g['status'])
assert g['status'].startswith('STOPPED')
UN.clear(); g = run()                      # ... and continues
assert g['status'] == 'finished' and g['complete'], g['status']
from frcd import runlog
W_ = runlog.read(QD / 'wider.jsonl'); assert len({r['image_id'] for r in W_}) == 1400
r0 = W_[0]; assert len(r0['rows']) == 10 and {x['det'] for x in r0['rows']} == {'all', 'retinaface_r50', 'scrfd_10g', 'yolo5face_m'}
N_ = runlog.read(QD / 'negctrl.jsonl'); assert len(N_) == 700 and len(N_[0]['hits']) == 9
R_ = runlog.read(QD / 'real.jsonl'); assert len(R_) == 200
dfr = [r for r in R_ if r['ds'] == 'darkface'][0]; assert any(x['arm'].startswith('LL_') for x in dfr['rows'])
for f in ('quality_wider_rows.csv', 'quality_wider_means.csv', 'h6_spearman.csv', 'negative_control.csv', 'brisque_real_rows.csv', 'lowlight_realism.csv'):
    assert (AD / f).exists(), f
h6 = pd.read_csv(AD / 'h6_spearman.csv'); assert len(h6) == 9 and (h6.n_cells == 21).all(), h6   # stand-in faces are 30 px: too small (< 8 px) at x4, so only the 7 s2 conditions x 3 arms count
ll = pd.read_csv(AD / 'lowlight_realism.csv'); assert set(ll.source) == {'s2_lowlight', 's4_lowlight', 'darkface_real'} and len(ll) == 300
assert len(UN) == 1
print('DRY RUN 15 OK')
