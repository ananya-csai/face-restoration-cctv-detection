"""Dry run of notebook 17b on REAL ChokePoint pictures with the REAL SCRFD, Real-ESRGAN, GFPGAN, CodeFormer, gate and
GRV files, on the CPU. The full image package cannot be downloaded here, so frames are made from the 8 frames of our own
draft_examples.jpg (their drawn boxes painted out, back to 800 x 600, small brightness / noise changes) and their logs
by the real pipeline. Usage: notebook17b.py <draft_examples.jpg> <weights folder> <gate_scrfd_10g.pt>
Checked: all pictures are made; a wrong 16c rate stops it; an example whose log does not match the new run is skipped."""
import json, shutil, sys, types, zipfile
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(REPO / 'src')]
import cv2, numpy as np, pandas as pd, torch
from frcd import analysis as A, colab, detectors, examples as X, gate, grvanalysis as G, restore, runlog, stats as S, study
JPG, WD, GP = map(Path, sys.argv[1:4])
ROOT = Path('/tmp/dryrun17b/drive'); shutil.rmtree(ROOT.parent, ignore_errors=True)
for d in ('/content/review_pkg', '/content/final_v1_labels', '/content/paper_17b'):
    shutil.rmtree(d, ignore_errors=True)
B = ROOT.parent / 'build'; (B / 'images').mkdir(parents=True); (B / 'labels').mkdir()
(ROOT / 'outputs/e3_v1').mkdir(parents=True); shutil.copy(GP, ROOT / 'outputs/e3_v1/gate_scrfd_10g.pt')
colab.drive_dirs = lambda: {'datasets': ROOT / 'datasets', 'outputs': ROOT / 'outputs', 'weights': WD, 'logs': ROOT / 'logs'}
_t2, _sm = torch.cuda.is_available, torch.nn.Module.to
_build = detectors.build_detector
detectors.build_detector = lambda n, w, use_gpu=True: _build(n, w, use_gpu=False)
_R, _F, _G = restore.RealESRGAN, restore.FaceRestorer, gate.Gate
import inspect
def cpu(cls):
    kw = {'device': 'cpu'} if cls is Tiled or 'device' in inspect.signature(cls).parameters else {}
    return lambda *a, **k: cls(*a, **{**k, **kw})
class OneByOne(_F):             # 8 faces at once need too much memory on the CPU; the result does not depend on the batch
    def __call__(self, faces, w=0.5, batch=1, **k):
        return super().__call__(faces, w=w, batch=1, **k)
class Tiled(_R):                # the same network on smaller pieces, for the small memory here
    def __init__(self, *a, **k):
        super().__init__(*a, **{**k, 'tile': 160})
restore.RealESRGAN, restore.FaceRestorer, gate.Gate = cpu(Tiled), cpu(OneByOne), cpu(_G)

big = cv2.imread(str(JPG)); rng = np.random.default_rng(0)
det = detectors.build_detector('scrfd_10g', WD); det.max_side = detectors.MAX_SIDE_REAL
rows, GT = [], {}
for k in range(8):
    t = big[300 * (k // 4):300 * (k // 4) + 300, 400 * (k % 4):400 * (k % 4) + 400].copy()
    b, g, r = (t[..., i].astype(int) for i in range(3))
    m = ((g > 150) & (b < 110) & (g - b > 90)).astype(np.uint8)
    t = cv2.inpaint(t, cv2.dilate(m, np.ones((3, 3), np.uint8)), 3, cv2.INPAINT_TELEA)
    t = cv2.resize(t, (800, 600), interpolation=cv2.INTER_CUBIC)
    d, _ = det.detect(t, 0.5)
    for v in range(3):
        cam = 'P2E_S1_C3.1' if k >= 4 else 'P1E_S1_C1'
        name = f'{cam}_{1000 * k + v:08d}'
        im = np.clip(t.astype(float) * (1 - .04 * v) + rng.normal(0, .8 * v + .01, t.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(str(B / 'images' / f'{name}.jpg'), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (B / 'labels' / f'{name}.txt').write_text(''.join(f'0 {(x1 + x2) / 1600:.6f} {(y1 + y2) / 1200:.6f} {(x2 - x1) / 800:.6f} {(y2 - y1) / 600:.6f}\n' for x1, y1, x2, y2, _ in d))
        rows.append({'image': f'{name}.jpg', 'unit': cam, 'split': 'test', 'kind': 'person'})
gt = pd.DataFrame(rows)
AN = ROOT / 'outputs/chokepoint_annot'; (AN / 'final_v1').mkdir(parents=True)
gt.to_csv(AN / 'final_v1/gt_final_v1.csv', index=False); gt.to_csv(B / 'manifest_v1.csv', index=False)
with zipfile.ZipFile(AN / 'package_v1.zip', 'w') as z:
    z.write(B / 'manifest_v1.csv', 'manifest_v1.csv'); [z.write(p, f'images/{p.name}') for p in (B / 'images').iterdir()]
with zipfile.ZipFile(AN / 'final_v1/labels_final_v1.zip', 'w') as z:
    [z.write(p, p.name) for p in (B / 'labels').iterdir()]
from frcd import chokepoint as cp
GT = {r['image_id']: (r['boxes'], r['ignore']) for r in cp.load_reviewed(B / 'labels', gt)}
FZ = json.load(open(REPO / 'configs/frozen/e3_gate_v1.json'))['gates']['scrfd_10g']
GV = json.load(open(REPO / 'configs/frozen/grv_v1.json'))['models']; T1 = json.load(open(REPO / 'configs/frozen/operating_thresholds_v1.json'))['taus']
M = {'gfpgan': restore.FaceRestorer('gfpgan', WD), 'e3_gates': {'scrfd_10g': gate.Gate(torch.load(GP, map_location='cpu', weights_only=False), FZ['threshold'])}}
OUTD = ROOT / 'outputs/study_v1'
man = pd.DataFrame({'image_id': gt.image.str[:-4], 'file': gt.image})
import os
LOGS = os.environ.get('LOGS17B')            # reuse logs of an earlier dry run
if LOGS and Path(LOGS).exists():
    shutil.copytree(LOGS, OUTD)
else:
    c = study.run_shard(man, B / 'images', OUTD, 'chokepoint_test', ['real_s2'], {'scrfd_10g': det}, M, ('P1', 'P3_gfpgan', 'P3e_gfpgan'), gt=GT); assert not c['errors'], c
    shutil.copytree(OUTD / 'chokepoint_test', OUTD / 'chokepoint_test_grv')
    c = study.run_shard(man, B / 'images', OUTD, 'chokepoint_test_x8', ['real_down8_s4'], {'scrfd_10g': det}, M, ('P1', 'P3_gfpgan', 'P3e_gfpgan'), gt=GT); assert not c['errors'], c
    if LOGS: shutil.copytree(OUTD, LOGS)
M.clear(); __import__('gc').collect()
L = study.read_condition(OUTD, 'chokepoint_test', 'real_s2'); ids = sorted(L); print('logs made for', len(ids), 'frames')
mg = {i: G.merge(L[i], L[i], None, 'real_s2', GV) for i in ids}
hal = G.hallucination(mg | {i: {**mg[i], 'cands_grv': L[i]['cands']} for i in ids}, GT, ids, 'real_s2', ('P3_gfpgan', 'GRV_gfpgan'), lambda k: G.tau_of(k, T1, {}, GV), T1)
h = G.h_table({k: v for k, v in hal.items() if k[3] == 'scrfd_10g'}, S.resample_weights(len(ids), 20)).assign(data='ChokePoint s2')
L8 = study.read_condition(OUTD, 'chokepoint_test_x8', 'real_down8_s4'); m8 = {i: G.merge(L8[i], L8[i], None, 'real_down8_s4', GV) for i in ids}
T8 = X.spots(m8, L8, GT, 'real_down8_s4', T1['scrfd_10g'], GV['GRV|gfpgan|scrfd_10g']['tau'])
hal = G.hallucination(m8 | {i: {**m8[i], 'cands_grv': L8[i]['cands']} for i in ids}, GT, ids, 'real_down8_s4', ('P3_gfpgan', 'GRV_gfpgan'), lambda k: G.tau_of(k, T1, {}, GV), T1)
h = pd.concat([h, G.h_table({k: v for k, v in hal.items() if k[3] == 'scrfd_10g'}, S.resample_weights(len(ids), 20)).assign(data='ChokePoint x8')], ignore_index=True)
print(h[['data', 'arm', 'H', 'n_bg']], '| failures of GRV at 8x in these frames:', int(T8.invented_grv.sum()))
HF = ROOT / 'outputs/analysis_v1/final/real_hallucination.csv'; HF.parent.mkdir(parents=True); h.to_csv(HF, index=False)

torch.cuda.is_available = lambda: True
torch.cuda.get_device_name = lambda i=0: 'Tesla T4 (dry run: CPU)'
UN = []
gc, rt = types.ModuleType('google.colab'), types.SimpleNamespace(unassign=lambda: UN.append(1))
gc.drive = types.SimpleNamespace(flush_and_unmount=lambda: None); gc.runtime = rt
sys.modules.setdefault('google', types.ModuleType('google')); sys.modules['google.colab'] = gc
import IPython.display as ID
ID.display = lambda x: print(x.to_string()) if hasattr(x, 'to_string') else None
nb = json.load(open(REPO / 'notebooks/17b_example_pictures.ipynb'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'][2:]
os.chdir(REPO)
LAST = {}
def run(only=None):
    g = LAST; g.clear(); g['__name__'] = '__main__'
    for k, s in enumerate(cells[:only]):
        s = s.replace('len(IDS) == 503', f'len(IDS) == {len(ids)}').replace('assert len(ITEMS) == 4', 'print("items", len(ITEMS)); assert len(ITEMS) >= 2')
        exec(compile('\n'.join(l for l in s.splitlines() if not l.startswith('!')), f'cell{k}', 'exec'), g)
    return g
keep = HF.read_text(); HF.write_text(h.assign(H=h.H + .01).to_csv(index=False))
try:
    run(2); raise RuntimeError('wrong rate accepted')
except AssertionError as e:
    assert 'rates differ' in str(e), e
HF.write_text(keep)
run()
out = ROOT / 'outputs/paper_v1/17b'
assert UN == [1] and {p.name for p in out.glob('*.pdf')} >= {'fig_examples.pdf', 'fig_face.pdf', 'fig_methods.pdf', 'fig_damage_examples.pdf', 'fig_walkthrough.pdf'} and not (out / 'fig_failures.pdf').exists() and list(out.glob('fig_frame_*.pdf')), list(out.iterdir())
print(pd.read_csv(out / 'examples.csv').iloc[:, :12].to_string())
# an example that the new run does not confirm is skipped and listed
_sd, first = X.same_decision, []
def sd(r, *a):
    ok, info = _sd(r, *a)
    if not first:
        first.append(r.image_id); ok = False
    return ok, info
X.same_decision = sd
# GRV makes no error at 8x in these few frames, so the failure picture is tested with two planted rows: one that the "new run" confirms and one it does not
assert not T8.invented_grv.any()
_of, _gs, seen = X.order_failures, X.grv_score, []
X.order_failures = lambda t, k=4: t.sort_values('score_after', ascending=False).drop_duplicates('image_id').head(2).reset_index(drop=True)
def gs(row, m):
    seen.append(row.image_id)
    return (0.77, [row.x1, row.y1, row.x2, row.y2]) if len(seen) == 1 else _gs(row, m)
X.grv_score = gs
run(5)
f = pd.DataFrame(LAST['LOGROWS']); f = f[f.figure == 'fig_failures']
assert f.used.tolist() == [True, False] and (ROOT / 'outputs/paper_v1/17b/fig_failures.pdf').exists()
e = pd.DataFrame(LAST['LOGROWS']); e = e[e.figure == 'fig_examples']
assert not e.used.iloc[0] and e.image_id.iloc[0] == first[0] and e.used.iloc[1:].any(), e
print('DRY RUN 17b OK')
