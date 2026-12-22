"""Dry run of notebook 18e: its own code cells with stand-ins for Colab, Drive, GPU and the detectors; real loaders for
ChokePoint and DARK FACE; logs of the pretrained and first fine-tuned detector made by the real pipeline code; 16c's
reference tables made with 16c's own functions (testanalysis). Runs: stop at the time limit, resume to the end, a rerun with a
second new seed (only that seed is run), a tampered 16c table (must stop with no new numbers), a missing image, and
the real loader on the 18d dry-run checkpoints."""
import json, sys, types, shutil, zipfile
from pathlib import Path
import numpy as np, pandas as pd, cv2
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'src'), str(REPO)]
import torch
from frcd import colab, detectors, restore

ROOT = Path('/tmp/dryrun18e/drive'); shutil.rmtree(ROOT, ignore_errors=True)
for d in ('/content/review_pkg', '/content/final_v1_labels'):
    shutil.rmtree(d, ignore_errors=True)
rng = np.random.default_rng(0)
def im(): return (rng.random((150, 200, 3)) * 255).astype(np.uint8)
A = ROOT / 'outputs/chokepoint_annot'; (A / 'final_v1').mkdir(parents=True)
tmp = Path('/tmp/dryrun18e/build'); shutil.rmtree(tmp, ignore_errors=True); (tmp / 'images').mkdir(parents=True); (tmp / 'labels').mkdir()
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


import hashlib, shutil as _sh
from frcd import datasets, wider_official, pipeline, runlog, study, degrade, testanalysis as T, analysis as AN, stats as S, seeds as D
OUT = ROOT / 'outputs/study_v1'; E2 = ROOT / 'outputs/e2_v1'; OUTF = ROOT / 'outputs/analysis_v1/final'; OUTF.mkdir(parents=True)
colab.drive_dirs = lambda: {'datasets': ROOT / 'datasets', 'outputs': ROOT / 'outputs', 'weights': ROOT / 'weights'}
colab.darkface_local = lambda: {'images': DFI, 'labels': DFL}
colab.get_yolo5face = lambda: {}


class SD:
    """Finds the planted face (relative box REL) with probability p, plus random wrong boxes; fixed by the image content."""
    def __init__(self, name, p, sha):
        self.name, self.p, self.max_side = name, p, 1024
        self.salt, self.weights = sha, {'sha256': sha, 'epochs': 9}
        self.calls = 0
    def detect(self, img, thr):
        self.calls += 1
        h, w = img.shape[:2]
        r = np.random.default_rng(int(hashlib.md5(img[::7, ::7].tobytes() + self.salt.encode()).hexdigest()[:12], 16))
        o = []
        if r.random() < self.p:
            o.append([.2 * w, .2 * h, .4 * w, .4 * h, r.uniform(.4, .95)])
        for _ in range(r.integers(0, 3)):
            x, y = r.uniform(.5, .8, 2); o.append([x * w, y * h, (x + .1) * w, (y + .1) * h, r.uniform(.05, .6)])
        return np.array(o, float).reshape(-1, 5), np.zeros((len(o), 5, 2))


MADE = []
def fake_e2(n, w, e2dir, use_gpu=True):
    assert n == 'yolo5face_m_e2'
    s = Path(e2dir).name
    d = SD(n, .9, {'e2_v1': 'first', 'seed3': 'three', 'seed4': 'four'}[s]); MADE.append((s, d)); return d
real_e2 = detectors.build_e2_detector
_deg, _mem = pipeline.degrade, {}         # the same degraded image is used by several detectors: made once here
def _cached(img, cond, iid):
    if (cond, iid) not in _mem:
        _mem[(cond, iid)] = _deg(img, cond, iid)
    return _mem[(cond, iid)]
pipeline.degrade = _cached
detectors.build_e2_detector = fake_e2
detectors.build_detector = lambda n, w, use_gpu=True: SD(n, .6, 'pre')
restore.ZeroDCE = lambda w: (lambda x: x)
torch.cuda.is_available = lambda: True
torch.cuda.get_device_name = lambda i=0: 'Tesla T4'
torch.cuda.synchronize = lambda: None
torch.cuda.empty_cache = lambda: None
gc = types.ModuleType('google.colab'); rt = types.ModuleType('google.colab.runtime')
gc.drive = types.SimpleNamespace(flush_and_unmount=lambda: None)
UN = []; rt.unassign = lambda: UN.append(1); gc.runtime = rt
sys.modules.setdefault('google', types.ModuleType('google')); sys.modules['google.colab'] = gc; sys.modules['google.colab.runtime'] = rt

IMG = ROOT / 'wider_images'; (IMG / '0--x').mkdir(parents=True)
wids = [f'img{k:04d}' for k in range(1200)]; wrecs = []
for k, i in enumerate(wids):
    rel = f'0--x/{i}.jpg'; cv2.imwrite(str(IMG / rel), (rng.random((100, 120, 3)) * 255).astype(np.uint8))
    wrecs.append({'image_id': i, 'file': rel, 'boxes': np.array([[24., 20, 48, 40]]), 'ignore': np.array([False])})
MAN = ROOT / 'outputs/manifests'
pd.DataFrame({'image_id': wids[:800], 'split': ['val'] * 200 + ['test'] * 600}).sample(frac=1, random_state=0).to_csv(MAN / 'wider_subset_v2.csv', index=False)
pd.DataFrame({'image_id': wids[800:]}).to_csv(MAN / 'wider_testB_v1_n400.csv', index=False)
(MAN / 'wider_testB_size.json').write_text('{"n": 400}')
colab.wider_local = lambda: {'images': IMG, 'gt_txt': 'x'}
datasets.load_wider_annotations = lambda p: wrecs
datasets.apply_wider_keep = lambda r, g, s: {'kept_faces_matched': 1}
wider_official.download_gt = lambda d: d
wider_official.load_gt = lambda d: []

# Logs of the pretrained and first-seed detectors (notebooks 12, 13, 18c, 19c, 20, 21), made by the real pipeline.
PRE, ONE, DCE = SD('yolo5face_m', .6, 'pre'), SD('yolo5face_m_e2', .9, 'first'), {'zerodce': lambda x: x}
C14 = list(degrade.CONDITIONS)
cg = pd.DataFrame(rows); cg = cg[cg.split == 'test']
cm = pd.DataFrame({'image_id': cg.image.str[:-4], 'file': cg.image}); dm = pd.DataFrame(drows); dm = dm[dm.split == 'test']
wm = lambda ids: pd.DataFrame({'image_id': ids, 'file': [f'0--x/{i}.jpg' for i in ids]})
WG = {r['image_id']: (r['boxes'], r['ignore']) for r in wrecs}
from frcd import chokepoint as cp
CG = {r['image_id']: (r['boxes'], r['ignore']) for r in cp.load_reviewed(tmp / 'labels', pd.DataFrame(rows))}
DG = {r['image_id']: (r['boxes'], r['ignore']) for r in datasets.load_darkface(DFI, DFL)}
REF = {}
for lab, man, root, gt, conds, tp, t1 in (
        ('testA', wm(wids[200:800]), IMG, WG, C14, 'wider_test', 'wider_test_e2'), ('testB', wm(wids[800:]), IMG, WG, C14, 'wider_testB', 'wider_testB_e2'),
        ('ChokePoint s2', cm, tmp / 'images', CG, ['real_s2'], 'chokepoint_test', 'chokepoint_test_e2'),
        ('ChokePoint x4', cm, tmp / 'images', CG, ['real_down4_s4'], 'chokepoint_test_x4', 'chokepoint_test_e2'),
        ('ChokePoint x8', cm, tmp / 'images', CG, ['real_down8_s4'], 'chokepoint_test_x8', 'chokepoint_test_x8_e2'),
        ('DARK FACE', dm, DFI, DG, ['real_lowlight_s2'], 'darkface_test', 'darkface_test_e2')):
    for tag, d in ((tp, PRE), (t1, ONE)):
        c = study.run_shard(man, root, OUT, tag, conds, {d.name: d}, DCE, ('P1',), 0, 1, gt=gt); assert not c['errors'], c
    ids = sorted(man.image_id); W = S.resample_weights(len(ids), 1000)
    for cond in conds:                        # 16c's own route: merged records -> boot_cache -> comparisons
        a, b = study.read_condition(OUT, tp, cond), study.read_condition(OUT, t1, cond)
        m = {}
        for i in ids:
            m[i] = {'dets': {k: v for k, v in a[i]['dets'].items()}}
            m[i]['dets'].update({k.replace('P1|yolo5face_m_e2', 'E2|yolo5face_m'): v for k, v in b[i]['dets'].items()})
        cache = {k + ('all',): S.point_and_boot(AN.image_records(m, gt, ids, k[0]), W) for k in [(x,) for x in next(iter(m.values()))['dets']]}
        r = T.comparisons(cache, cond, [('P1', 'E2')] + ([('LL_P1', 'LL_E2')] if 'lowlight' in cond else []), family='E2')
        REF.setdefault(lab if lab.startswith('test') else 'real', []).extend(dict(x, data=lab) for x in r)
for k, v in REF.items():
    pd.concat([pd.DataFrame(v), pd.DataFrame(v).assign(family='x-desc')]).to_csv(OUTF / f'{k}_comparisons.csv', index=False)
print('logs and 16c reference made')

nb = json.load(open(REPO / 'notebooks/18e_e2_seed_eval.ipynb'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'][2:]
import os; os.chdir(REPO)
def run(extra=''):
    g = {'__name__': '__main__'}
    for k, src in enumerate(cells):
        src = '\n'.join(l for l in src.splitlines() if not l.strip().startswith('!'))
        exec(compile(src + ('\n' + extra if k == 0 else ''), f'cell{k}', 'exec'), g)
    return g
def finish(s, ok=True, cut=0):
    p = E2 / f'seed{s}/run_yolo5face'; p.mkdir(parents=True, exist_ok=True)
    (p / 'STATUS.txt').write_text('E2 TRAINING FINISHED' if ok else 'STOPPED')
    (p / 'yolo5face').mkdir(exist_ok=True)
    (p / 'yolo5face/summary.json').write_text(json.dumps(dict(seed=s, epochs=9, epochs_done=9 - cut, images=12876, batch=16)))
finish(4, False)
try:
    run(); raise RuntimeError('ran without a finished seed')
except AssertionError as e:
    assert 'no finished new seed' in str(e)
finish(3, cut=2)                              # a training run cut by the time cap is refused
try:
    run(); raise RuntimeError('ran on an unfinished training')
except AssertionError as e:
    assert 'epochs_done' in str(e)
finish(3)
g = run('HOURS = 20 / 3600')
assert g['status'].startswith('NOT COMPLETE') and not (OUTF / 'SEEDS.txt').exists() and not UN, g['status']
g = run(); assert g['status'] == 'finished' and g['SEEDS'] == [3] and len(UN) == 1, g['status']
want = 200 * 14 + 600 * 14 + 400 * 14 + 503 * 3 + 452
n = sum(study.count_done(OUT, f'{b}_e2s3', c) for b, (_, _, _, cs, _) in g['SETS'].items() for c in cs); assert n == want, (n, want)
txt = (OUTF / 'SEEDS.txt').read_text(); r = pd.read_csv(OUTF / 'seeds_rule.csv')
assert list(r.seed) == [2, 3] and list(r.new) == [False, True] and g['worst'] < 1e-9
assert r.testA_help.min() >= 7 and r.synthetic_gain_holds.all() and not r.real_loss_holds.any(), r     # planted: E2 better everywhere
assert 'SYNTHETIC GAIN HOLDS: True | REAL LOSS HOLDS (DARK FACE): False' in txt
tau = json.loads((OUTF / 'seeds_thresholds.json').read_text())['taus']; assert set(tau) == {'P1', 'E2 seed 2', 'E2 seed 3'}
one = json.loads(open(next((OUT / 'darkface_test_e2s3/real_lowlight_s2').glob('*.jsonl'))).readline())
assert set(one['dets']) == {'P1|yolo5face_m_e2s3', 'LL_P1|yolo5face_m_e2s3'}
# the frozen thresholds and the first-run logs were not touched; second new seed: only that one is run
finish(4); MADE.clear(); before = {s: g['T']['testA'].query("pipeline == 'E2 seed 3'")['diff'].tolist() for s in (3,)}
g = run(); assert g['status'] == 'finished' and g['SEEDS'] == [3, 4]
c = {s: d.calls for s, d in MADE}; assert c['seed4'] >= want and c['seed3'] <= 2, c
assert g['T']['testA'].query("pipeline == 'E2 seed 3'")['diff'].tolist() == before[3] and len(pd.read_csv(OUTF / 'seeds_rule.csv')) == 3
# a 16c table that does not match: stop, no result file
(OUTF / 'SEEDS.txt').unlink(); f = OUTF / 'testB_comparisons.csv'; keep = f.read_text()
x = pd.read_csv(f); x.loc[3, ['diff']] += .001; x.to_csv(f, index=False)
u = len(UN); g = run(); assert g['status'].startswith('ERROR in the scores') and not (OUTF / 'SEEDS.txt').exists() and len(UN) == u
f.write_text(keep)
print(txt[:3500])
D18 = Path('/tmp/dryrun18d/drive/outputs/e2_v1')
if (D18 / 'seed3').exists():
    rep = next(p for p in ('/tmp/e2c/yolov5-face', '/tmp/e2dry/yolov5-face') if Path(p).exists())
    sky = cv2.cvtColor(__import__('skimage.data', fromlist=['x']).astronaut(), cv2.COLOR_RGB2BGR)
    for s in (3, 4):
        d = real_e2('yolo5face_m_e2', '/tmp/wd', D18 / f'seed{s}', use_gpu=False, yolo5face_repo=rep); d.name = D.det_name(s)
        o = pipeline.run_image(sky, 's2_none', 'astro', {d.name: d}, {}, arms=('P1',))
        print('seed', s, 'real checkpoint loaded; detections on a real face image:', len(o['dets'][('P1', d.name)]))
print('DRY RUN 18e OK')
