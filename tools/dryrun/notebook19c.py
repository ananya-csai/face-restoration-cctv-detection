"""Dry run of notebook 19c. Runs the 19b dry run first (which runs the 19a dry run), adds fake ChokePoint and
DARK FACE data (real loaders), stub Real-ESRGAN / Zero-DCE / P4, then executes 19c's own code cells on CPU.
Checks: both checks, the MAX_HOURS guard, a run stopped by the time limit and resumed, all five jobs complete
with the right arms per detector (x8: every arm for pretrained, P1 + P3e for fine-tuned; LL_ only on low
light), gate probabilities logged, and a rerun with nothing left."""
import json, runpy, shutil, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd, cv2
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'src'), str(REPO)]
G = runpy.run_path(str(REPO / 'tools/dryrun/notebook19b.py'))
import torch
from frcd import colab, restore
import frcd.offtheshelf as OT

DRV, UN, BIAS, E2B = G['DRV'], G['UN'], G['BIAS'], G['E2B']
rng = np.random.default_rng(1)
def im():
    img = (rng.random((150, 200, 3)) * 90).astype(np.uint8); img[40:100, 80:130] = 235; return img
for d in ('/content/review_pkg', '/content/final_v1_labels'):
    shutil.rmtree(d, ignore_errors=True)
A = DRV / 'outputs/chokepoint_annot'; (A / 'final_v1').mkdir(parents=True, exist_ok=True)
tmp = Path('/tmp/dryrun19c/build'); shutil.rmtree(tmp, ignore_errors=True); (tmp / 'images').mkdir(parents=True); (tmp / 'labels').mkdir()
rows = []
for k in range(623):
    name = f'P1E_S1_C1_{k:05d}.jpg'; cv2.imwrite(str(tmp / 'images' / name), im())
    (tmp / 'labels' / f'{name[:-4]}.txt').write_text('' if k % 7 == 0 else '0 0.525 0.467 0.25 0.4\n')
    rows.append({'image': name, 'split': 'val' if k < 120 else 'test', 'unit': 'P1E', 'kind': 'person'})
pd.DataFrame(rows).to_csv(tmp / 'manifest_v1.csv', index=False)
with zipfile.ZipFile(A / 'package_v1.zip', 'w') as z:
    z.write(tmp / 'manifest_v1.csv', 'manifest_v1.csv')
    for f in (tmp / 'images').iterdir(): z.write(f, f'images/{f.name}')
with zipfile.ZipFile(A / 'final_v1/labels_final_v1.zip', 'w') as z:
    for f in (tmp / 'labels').iterdir(): z.write(f, f.name)
pd.DataFrame(rows).to_csv(A / 'final_v1/gt_final_v1.csv', index=False)
DFI = DRV / 'darkface/images'; DFL = DRV / 'darkface/labels'; DFI.mkdir(parents=True, exist_ok=True); DFL.mkdir(parents=True, exist_ok=True)
drows = []
for k in range(1, 701):
    cv2.imwrite(str(DFI / f'{k}.png'), (im() * 0.6).astype(np.uint8))
    (DFL / f'{k}.txt').write_text('1\n80 40 130 100\n')
    if k <= 600:
        drows.append({'image_id': f'darkface_{k}', 'file': f'{k}.png', 'split': 'val' if k <= 148 else 'test'})
pd.DataFrame(drows).to_csv(DRV / 'outputs/manifests/darkface_subset_v1.csv', index=False)
colab.darkface_local = lambda: {'images': DFI, 'labels': DFL}
class ESR:
    def __init__(self, s, w, half=True, tile=0): self.s, self.half = s, True
    def __call__(self, lr): return np.repeat(np.repeat(lr, self.s, 0), self.s, 1)
restore.RealESRGAN = ESR
restore.ZeroDCE = lambda w: (lambda x: x)
class FakeP4:
    def __init__(self, name, wdir, w=0.5, face=None, bg=None): self.last_n_faces = 1
    def __call__(self, img, s): return np.repeat(np.repeat(img, s, 0), s, 1)
OT.WholeImageRestorer = FakeP4
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.show = lambda: None


def _first(root, tc):
    from frcd import study as _st
    t, c = tc.split('/')
    recs = _st.read_condition(root, t, c)
    return recs[sorted(recs)[0]]
nb = json.load(open(REPO / 'notebooks/19c_grv_test.ipynb'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'][2:]
E3J = DRV / 'outputs/e3_v1/e3_gate_v1.json'; GVJ = DRV / 'outputs/grv_v1/grv_v1.json'
import os; os.chdir(REPO)
_REAL = G['_REAL']
def run(extra=''):
    g = {'display': lambda d: print(d.to_string())}
    for k, src in enumerate(cells):
        src = '\n'.join(l for l in src.splitlines() if not l.strip().startswith('!'))
        src = (src.replace("Path('configs/frozen/e3_gate_v1.json')", f"Path({str(E3J)!r})")
                  .replace("Path('configs/frozen/grv_v1.json')", f"Path({str(GVJ)!r})").replace("device='cuda'", "device='cpu'"))
        torch.cuda.is_available = (lambda: True) if k <= 1 else _REAL
        torch.cuda.synchronize = lambda: None
        exec(compile(src + ('\n' + extra if k == 0 else ''), f'cell{k}', 'exec'), g)
    return g
OUT = DRV / 'outputs/study_v1'
try:
    run('MAX_HOURS = -1'); raise AssertionError('guard did not stop')
except RuntimeError as e:
    assert 'STOPPED before the real run' in str(e); print('guard ok')
assert not (OUT / 'chokepoint_test_x8').exists()
g = run('HOURS = 3 / 3600')
assert g['status'].startswith('STOPPED at the time limit'), g['status']
g = run()
assert g['status'] == 'finished', g['status']
want = 503 + 503 + 503 * 2 + 452 + 600 * 14
assert int(g['prog'].done.sum()) == want, (int(g['prog'].done.sum()), want)
x8 = _first(OUT, 'chokepoint_test_x8/real_down8_s4')
assert x8['params']['down'] == 8 and {'P0|scrfd_10g', 'P3g_codeformer_0.5|yolo5face_m', 'P4_gfpgan|retinaface_r50',
                                      'P3e_gfpgan|scrfd_10g', 'P3o_gfpgan|yolo5face_m'} <= set(x8['dets'])
assert not any('_e2' in k for k in x8['dets'])
x8e = _first(OUT, 'chokepoint_test_x8_e2/real_down8_s4')
assert set(x8e['dets']) == {f'{a}|{n}' for a in ('P1', 'P3e_gfpgan', 'P3e_codeformer_0.5') for n in E2B}
dfr = _first(OUT, 'darkface_test_grv/real_lowlight_s2')
assert {'LL_P3e_gfpgan|yolo5face_m', 'P3e_codeformer_0.5|retinaface_r50'} <= set(dfr['dets']) and 'LL_scrfd_10g' in dfr['gate_p']
assert not any('_e2' in k for k in dfr['dets'])
wn = _first(OUT, 'wider_test_grv/s2_none')
assert len(wn['dets']) == 9 and set(wn['gate_p']) == set(BIAS)
cg = _first(OUT, 'chokepoint_test_grv/real_s2')
assert set(cg['gate_p']) == set(BIAS) | set(E2B)
g = run(); assert g['status'] == 'finished' and int(g['prog'].done.sum()) == want
print('records ok | unassign calls:', len(UN))
print('DRY RUN 19c OK')
