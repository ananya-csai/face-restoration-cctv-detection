"""Dry run of notebook 19b. First runs the 19a dry run (fake Drive with fake WIDER, the 18a shards and three
trained stub-data gates), then writes fake notebook-12 val logs (P1, P3, P3o for 3 stub detectors, all 14
conditions) and an 18c val line, and executes 19b's own code cells (CPU, stub restorers, stub fine-tuned
detectors). Checks: both checks, the guard, the GPU part (P3e logs with gate probabilities), the fitting part
(25 verify models with thresholds), and the 'already finished' rerun."""
import json, runpy, sys
from pathlib import Path
import numpy as np, cv2
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'src'), str(REPO)]
G19 = runpy.run_path(str(REPO / 'tools/dryrun/notebook19a.py'))          # leaves the fake Drive + patches in place
import torch
from tests.test_pipeline import StubRestorer
from frcd import detectors, pipeline, restore, runlog, study, degrade, grv

DRV, WT, vrecs, SquareDet, BIAS, UN = G19['DRV'], G19['WT'], G19['vrecs'], G19['SquareDet'], G19['BIAS'], G19['UN']
FILES = {r['image_id']: r['file'] for r in vrecs}
GT = {r['image_id']: (r['boxes'], r['ignore']) for r in vrecs}
VIDS = sorted(G19['vids_all'][:200])
restore.FaceRestorer = lambda n, w: StubRestorer()
E2B = {'retinaface_r50_e2': 0.15, 'yolo5face_m_e2': 0.12}
detectors.build_e2_detector = lambda n, w, e2, use_gpu=True: SquareDet(n, E2B[n])

# notebook 12 val logs (P1, P3, P3o) for all 14 conditions, and one 18c line
OUTD = DRV / 'outputs/study_v1'
shutil = __import__('shutil'); shutil.rmtree(OUTD / 'wider_val', ignore_errors=True)
pre = {n: SquareDet(n, b) for n, b in BIAS.items()}
M12 = {'gfpgan': StubRestorer(), 'codeformer': StubRestorer()}
for cond in degrade.CONDITIONS:
    for i in VIDS:
        img = cv2.imread(str(WT / 'WIDER_val/images' / FILES[i]))
        o = pipeline.run_image(img, cond, i, pre, M12, arms=('P1', 'P3_gfpgan', 'P3_codeformer_0.5', 'P3o_gfpgan',
                                                             'P3o_codeformer_0.5'), gt=GT[i])
        runlog.append(OUTD / f'wider_val/{cond}/shard0of1.jsonl', study.record(o, i))
o = pipeline.run_image(cv2.imread(str(WT / 'WIDER_val/images' / FILES[VIDS[0]])), 's4_blur', VIDS[0],
                       {n: SquareDet(n, b) for n, b in E2B.items()}, {}, arms=('P1',))
runlog.append(OUTD / 'wider_val_e2/s4_blur/shard0of1.jsonl', study.record(o, VIDS[0]))
T0 = G19['T0']
o = pipeline.run_image(cv2.imread(str(WT / 'WIDER_val/images' / FILES[T0])), 's4_blur', T0,
                       {n: SquareDet(n, b) for n, b in E2B.items()}, {}, arms=('P1',))
runlog.append(OUTD / 'wider_test_e2/s4_blur/shard0of1.jsonl', study.record(o, T0))
print('fake notebook 12 / 18c val logs written')


def _first(root, tc):
    from frcd import study as _st
    t, c = tc.split('/')
    recs = _st.read_condition(root, t, c)
    return recs[sorted(recs)[0]]
nb = json.load(open(REPO / 'notebooks/19b_grv_val.ipynb'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'][2:]
E3J = DRV / 'outputs/e3_v1/e3_gate_v1.json'
import os; os.chdir(REPO)
_REAL = G19['_REAL_AVAIL']
def run(extra=''):
    g = {'display': lambda d: print(d.to_string())}
    for k, src in enumerate(cells):
        src = '\n'.join(l for l in src.splitlines() if not l.strip().startswith('!'))
        src = src.replace("Path('configs/frozen/e3_gate_v1.json')", f"Path({str(E3J)!r})").replace("device='cuda'", "device='cpu'")
        torch.cuda.is_available = (lambda: True) if k <= 1 else _REAL
        torch.cuda.synchronize = lambda: None
        exec(compile(src + ('\n' + extra if k == 0 else ''), f'cell{k}', 'exec'), g)
    return g
try:
    run('MAX_HOURS = -1'); raise AssertionError('guard did not stop')
except RuntimeError as e:
    assert 'STOPPED before the real run' in str(e); print('guard ok')
assert not (OUTD / 'wider_val_grv').exists()
g = run()
assert g['status'] == 'finished', g['status']
fz = json.loads((DRV / 'outputs/grv_v1/grv_v1.json').read_text())
want = {f'V-P1|{n}' for n in BIAS} | {f'{a}|{r}|{n}' for a in ('GRV', 'V-P3', 'V-P3o') for r in ('gfpgan', 'codeformer_0.5') for n in BIAS} \
       | {f'GRV|{r}|{n}' for r in ('gfpgan', 'codeformer_0.5') for n in E2B}
assert set(fz['models']) == want, set(fz['models']) ^ want
for k, m in fz['models'].items():
    assert 0 <= m['tau'] <= 1 and len(m['coef']) == (3 if k.startswith('V-P1') else 4) and m['n_pos'] > 0, (k, m)
r = _first(OUTD, 'wider_val_grv/s4_lowlight')
assert set(r['gate_p']) == set(BIAS) | set(E2B) and not any(k.startswith('LL_') for k in r['dets'])
assert {'P3e_gfpgan|scrfd_10g', 'P3e_codeformer_0.5|yolo5face_m_e2'} <= set(r['dets'])
assert study.count_done(OUTD, 'wider_val_grv', 's2_none') == 200
print({k: round(m['tau'], 3) for k, m in list(fz['models'].items())[:4]})
n_un = len(UN)
g2 = run(); assert g2['DONE'] and len(UN) == n_un + 1
print('DRY RUN 19b OK')
