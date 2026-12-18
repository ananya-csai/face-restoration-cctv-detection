"""Execute notebook 13's code cells with stand-ins for Colab, Drive, GPU and the models;
real loaders for ChokePoint (zips, YOLO labels) and DARK FACE (label files)."""
import json, sys, types, shutil, zipfile
from pathlib import Path
import numpy as np, pandas as pd, cv2
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'src'), str(REPO)]
from tests.test_pipeline import StubDet, StubRestorer
import torch
from frcd import colab, detectors, restore

ROOT = Path('/tmp/dryrun13/drive'); shutil.rmtree(ROOT, ignore_errors=True)
for d in ('/content/review_pkg', '/content/final_v1_labels'):
    shutil.rmtree(d, ignore_errors=True)
rng = np.random.default_rng(0)
def im(): return (rng.random((150, 200, 3)) * 255).astype(np.uint8)
# ChokePoint: package zip (manifest + images), final labels zip, gt csv
A = ROOT / 'outputs/chokepoint_annot'; (A / 'final_v1').mkdir(parents=True)
tmp = Path('/tmp/dryrun13/build'); shutil.rmtree(tmp, ignore_errors=True); (tmp / 'images').mkdir(parents=True); (tmp / 'labels').mkdir()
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
    def __init__(self, s, w): self.s, self.half = s, True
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

nb = json.load(open(REPO / 'notebooks/13_main_real.ipynb'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'][2:]
import os; os.chdir(REPO)
def run(extra=''):
    g = {'display': lambda d: print(d.to_string())}
    for k, src in enumerate(cells):
        src = '\n'.join(l for l in src.splitlines() if not l.strip().startswith('!'))
        exec(compile(src + ('\n' + extra if k == 0 else ''), f'cell{k}', 'exec'), g)
    return g
g = run("SPLITS = ('val', 'test')")
assert g['status'] == 'finished', g['status']
assert int(g['prog'].done.sum()) == 1223, g['prog']
assert set(SIDES) == {2048}, set(SIDES)
OUT = ROOT / 'outputs/study_v1'
r = json.loads(open(OUT / 'darkface_test/real_lowlight_s2/shard0of1.jsonl').readline())
assert 'LL_P3o_gfpgan|yolo5face_m' in r['dets'] and 'LL_P3g_gfpgan|yolo5face_m' in r['dets'] and r['oracle_n'], r['oracle_n']
c = json.loads(open(OUT / 'chokepoint_val/real_s2/shard0of1.jsonl').readline())
assert not any(k.startswith('LL_') for k in c['dets'])
print('darkface record arms:', len(r['dets']), '| chokepoint record arms:', len(c['dets']), '| oracle_n', list(r['oracle_n'].items())[:1])
g = run("SPLITS = ('val', 'test')"); assert int(g['prog'].done.sum()) == 1223 and g['status'] == 'finished'      # resume: nothing left
shutil.rmtree(OUT); g = run("SPLITS = ('val', 'test')\nHOURS = 0.00001"); print('time-limit status:', g['status'])
print('unassign calls:', len(UN))
print('SIMULATION 13 OK')
