"""Dry run of notebook 21 (test-B). Runs the 19a dry run (fake Drive, gates), adds 1,200 extra fake WIDER val
images (the test-B pool), notebook-12 / 18c test-A log lines for the checks, stub restorers / Real-ESRGAN /
Zero-DCE / fine-tuned detectors, then executes 21's own cells on CPU:
  run 1: size rule keeps 600 (stopped early by the time limit);
  run 2 (fresh): size rule forced to 400 -> asks for a rerun, nothing saved;
  run 3: the full 400-image run, every arm, crop reuse; run 4: nothing left."""
import json, runpy, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd, cv2
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'src'), str(REPO)]
G = runpy.run_path(str(REPO / 'tools/dryrun/notebook19a.py'))
import torch
from tests.test_pipeline import StubRestorer
from frcd import datasets, detectors, pipeline, restore, runlog, study

DRV, WT, SquareDet, BIAS, UN = G['DRV'], G['WT'], G['SquareDet'], G['BIAS'], G['UN']
rng = np.random.default_rng(5)
gt_txt = WT / 'wider_face_split/wider_face_val_bbx_gt.txt'
lines = gt_txt.read_text().splitlines()
for k in range(1200):                                   # extra val images: the test-B pool
    rel = f'0--x/x{k:04d}.jpg'
    img = (rng.random((160, 200, 3)) * 90).astype(np.uint8); boxes = []
    for _ in range(int(rng.integers(1, 4))):
        s = int(rng.integers(16, 40)); x = int(rng.integers(0, 200 - s)); y = int(rng.integers(0, 160 - s))
        img[y:y + s, x:x + s] = 235; boxes.append((x, y, s))
    cv2.imwrite(str(WT / 'WIDER_val/images' / rel), img, [cv2.IMWRITE_JPEG_QUALITY, 98])
    lines += [rel, str(len(boxes))] + [f'{x} {y} {s} {s} 0 0 0 0 0 0' for x, y, s in boxes]
gt_txt.write_text('\n'.join(lines) + '\n')
vrecs = datasets.load_wider_annotations(gt_txt)
FILES = {r['image_id']: r['file'] for r in vrecs}; GT = {r['image_id']: (r['boxes'], r['ignore']) for r in vrecs}
restore.FaceRestorer = lambda n, w: StubRestorer()
class ESR:
    def __init__(self, s, w, half=True, tile=0): self.s, self.half = s, True
    def __call__(self, lr): return np.repeat(np.repeat(lr, self.s, 0), self.s, 1)
restore.RealESRGAN = ESR
restore.ZeroDCE = lambda w: (lambda x: x)
E2B = {'retinaface_r50_e2': 0.15, 'yolo5face_m_e2': 0.12}
detectors.build_e2_detector = lambda n, w, e2, use_gpu=True: SquareDet(n, E2B[n])
OUTD = DRV / 'outputs/study_v1'
T0 = G['T0']
shutil.rmtree(OUTD / 'wider_test', ignore_errors=True)
o = pipeline.run_image(cv2.imread(str(WT / 'WIDER_val/images' / FILES[T0])), 's4_blur', T0,
                       {n: SquareDet(n, b) for n, b in BIAS.items()}, {'gfpgan': StubRestorer()},
                       arms=('P1', 'P3_gfpgan', 'P3o_gfpgan'), gt=GT[T0])
runlog.append(OUTD / 'wider_test/s4_blur/shard0of1.jsonl', study.record(o, T0))
o = pipeline.run_image(cv2.imread(str(WT / 'WIDER_val/images' / FILES[T0])), 's4_blur', T0,
                       {n: SquareDet(n, b) for n, b in E2B.items()}, {}, arms=('P1',))
runlog.append(OUTD / 'wider_test_e2/s4_blur/shard0of1.jsonl', study.record(o, T0))


def _first(root, tc):
    from frcd import study as _st
    t, c = tc.split('/')
    recs = _st.read_condition(root, t, c)
    return recs[sorted(recs)[0]]
nb = json.load(open(REPO / 'notebooks/21_test_b.ipynb'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'][2:]
E3J = DRV / 'outputs/e3_v1/e3_gate_v1.json'
import os; os.chdir(REPO)
_REAL = G['_REAL_AVAIL']
def run(extra='', patch=None):
    g = {'display': lambda d: print(d.to_string())}
    for k, src in enumerate(cells):
        src = '\n'.join(l for l in src.splitlines() if not l.strip().startswith('!'))
        src = src.replace("Path('configs/frozen/e3_gate_v1.json')", f"Path({str(E3J)!r})").replace("device='cuda'", "device='cpu'")
        if patch:
            src = src.replace(*patch)
        torch.cuda.is_available = (lambda: True) if k <= 1 else _REAL
        torch.cuda.synchronize = lambda: None
        exec(compile(src + ('\n' + extra if k == 0 else ''), f'cell{k}', 'exec'), g)
    return g
MAN = DRV / 'outputs/manifests'; SIZE = MAN / 'wider_testB_size.json'
g = run('HOURS = 2 / 3600')                                     # run 1: rule keeps 600 (stub speed), stops early
assert json.loads(SIZE.read_text())['n'] == 600 and (MAN / 'wider_testB_v1_n600.csv').exists()
assert g['status'].startswith('STOPPED'), g['status']
b600 = pd.read_csv(MAN / 'wider_testB_v1_n600.csv')
assert len(b600) == 600 and not set(b600.image_id) & set(pd.read_csv(MAN / 'wider_subset_v2.csv').image_id)
SIZE.unlink(); shutil.rmtree(OUTD / 'wider_testB', ignore_errors=True); shutil.rmtree(OUTD / 'wider_testB_e2', ignore_errors=True)
try:                                                             # run 2: rule forced to 400
    run(patch=('if est * n / N_B <= 16]', 'if est * n / N_B <= 16 and n <= 400]'))
    raise AssertionError('size change did not stop')
except RuntimeError as e:
    assert 'Run all again' in str(e)
assert json.loads(SIZE.read_text())['n'] == 400 and not (OUTD / 'wider_testB').exists()
g = run()                                                        # run 3: full 400-image run
assert g['status'] == 'finished', g['status']
assert int(g['prog'].done.sum()) == 400 * 14 * 2, int(g['prog'].done.sum())
r = _first(OUTD, 'wider_testB/s4_lowlight')
assert {'P0|scrfd_10g', 'P2|retinaface_r50', 'P3o_codeformer_0.5|yolo5face_m', 'P3e_gfpgan|scrfd_10g',
        'LL_P3e_codeformer_0.5|retinaface_r50', 'LL_P3_gfpgan|yolo5face_m'} <= set(r['dets'])
assert r['reused'] and all(v >= 0 for v in r['reused'].values()) and set(r['gate_p']) >= set(BIAS)
re = _first(OUTD, 'wider_testB_e2/s2_lowlight')
assert set(re['dets']) == {f'{a}|{n}' for a in ('P1', 'LL_P1') for n in E2B}
g = run(); assert g['status'] == 'finished' and int(g['prog'].done.sum()) == 400 * 14 * 2   # run 4
print('records ok | unassign calls:', len(UN))
print('DRY RUN 21 OK')
