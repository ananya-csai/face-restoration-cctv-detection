"""Dry run of notebook 17c with its own code cells. First argument: folder with a copy of the real outputs/ (ChokePoint logs, result tables,
val candidates, manifests). ChokePoint is the REAL data and must equal 16c. The WIDER and DARK FACE logs are made up in the real format, and their
16c tables are made by 16c's own functions (an independent path). Also checked: a rerun uses the saved rows; a changed published number stops the notebook."""
import json, os, shutil, sys, types
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(REPO / 'src')]
import numpy as np, pandas as pd
from frcd import colab, datasets, degrade, grvanalysis as G, paperlogs as L, stats as S, study, testanalysis as T, wider_official
SRC = Path(sys.argv[1]) / 'outputs'; ROOT = Path('/tmp/dryrun17c/drive'); shutil.rmtree(ROOT.parent, ignore_errors=True); OUT_ = ROOT / 'outputs'
for d in ('analysis_v1/final', 'manifests', 'e3_v1', 'chokepoint_annot', 'study_v1/chokepoint_test_grv', 'study_v1/chokepoint_test_x8'):
    shutil.copytree(SRC / d, OUT_ / d)
colab.drive_dirs = lambda: {k: ROOT / k for k in ('datasets', 'outputs', 'weights', 'logs')}
gc = types.ModuleType('google.colab'); gc.drive = types.SimpleNamespace(flush_and_unmount=lambda: None)
sys.modules.setdefault('google', types.ModuleType('google')); sys.modules['google.colab'] = gc
os.chdir(REPO)
cells = [''.join(c['source']) for c in json.load(open('notebooks/17c_repaired_spots.ipynb'))['cells'] if c['cell_type'] == 'code'][1:]
J = lambda f: json.load(open(f'configs/frozen/{f}'))
TAUS, TE2, MODELS, GATE = J('operating_thresholds_v1.json')['taus'], J('operating_thresholds_e2_v1.json')['taus'], J('grv_v1.json')['models'], J('e3_gate_v1.json')['gates']
rng = np.random.default_rng(1)
man = pd.read_csv(OUT_ / 'manifests/wider_subset_v2.csv')
IA = sorted(man[man.split == 'test'].image_id); IB = sorted(pd.read_csv(OUT_ / 'manifests/wider_testB_v1_n400.csv').image_id)
q = pd.read_csv(OUT_ / 'manifests/darkface_subset_v1.csv'); ID = sorted(q[q.split == 'test'].image_id)
def boxes(n):
    h = 40 * np.exp(rng.normal(0, .5, n)); x, y = rng.uniform(0, 900, n), rng.uniform(0, 600, n)
    return np.c_[x, y, x + .8 * h, y + h]
def gt():
    n = int(rng.integers(0, 9)); return boxes(n), rng.random(n) < .2
GW, GD = {i: gt() for i in IA + IB}, {i: gt() for i in ID}
def record(i, g, cond):
    s = degrade.parse(cond)[0] if hasattr(degrade, 'parse') else int(cond[1]) if cond[0] == 's' else 2
    real = cond.startswith('real')
    k = 1 / 2 if real else None
    par = {'cond': cond} if real else {'cond': cond, 'lr_size': [1024 // s, 768 // s], 'hr_size': [1024, 768]}
    f = 2.0 if real else 1.0                                       # orig -> P1 pixels
    r = {'image_id': i, 'params': par, 'ms': {}, 'cands': {}, 'gate_p': {}, 'gated_n': {}, 'dets': {}}
    for pre in (('', 'LL_') if 'lowlight' in cond else ('',)):
        for d in T.DETS:
            b = g[0]; real_ = b + rng.normal(0, 1.5, b.shape) if len(b) else b
            bg = boxes(int(rng.integers(0, 12)))
            al = np.r_[real_, bg]; sc = np.r_[rng.beta(4, 2, len(real_)), rng.beta(1, 5, len(bg))].clip(.05, .99)
            gp = np.r_[rng.beta(6, 2, len(real_)), rng.beta(1, 6, len(bg))].round(6)
            o = np.argsort(-sc); al, sc, gp = al[o], sc[o], gp[o]
            c = np.c_[al * f, sc]
            r['cands'][pre + d], r['gate_p'][pre + d] = c.tolist(), gp.tolist()
            r['dets'][f'{pre}P1|{d}'] = np.c_[al, sc].tolist()
            for a in G.RESTORERS:
                m = gp >= GATE[d]['threshold']
                r['gated_n'][f'{pre}P3e_{a}|{d}'] = int(m.sum())
                r['dets'][f'{pre}P3e_{a}|{d}'] = np.c_[al, np.where(m, (sc + rng.normal(.05, .1, len(sc))).clip(.02, .99), sc)].tolist()
    return r
tau = lambda k: G.tau_of(k, TAUS, TE2, MODELS)
def make(tag, conds, ids, g, tab, data=None):
    H, M = [], []
    for c in conds:
        recs = [record(i, g[i], c) for i in ids]
        p = OUT_ / 'study_v1' / tag / c; p.mkdir(parents=True)
        for j in range(3):
            (p / f'shard0of1_c{j}.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in recs[j::3]))
        mg = {x['image_id']: G.merge(None, x, None, c, MODELS) for x in recs}
        x = G.condition_results(mg, g, ids, c, S.resample_weights(len(ids), 20), tau, TAUS, ('GRV_gfpgan',), ())
        H.append(G.h_table(x['HAL'], S.resample_weights(len(ids), 20))); M.append(x['PT'])
    F = OUT_ / 'analysis_v1/final'
    for n, t in (('hallucination', pd.concat(H)), ('metrics', pd.concat(M))):
        if data:
            o = pd.read_csv(F / f'{tab}_{n}.csv'); t = pd.concat([o[o.data != data], t.assign(data=data)])
        t.to_csv(F / f'{tab}_{n}.csv', index=False)
C14 = list(degrade.CONDITIONS)
make('wider_test_grv', C14, IA, GW, 'testA'); make('wider_testB', C14, IB, GW, 'testB'); make('darkface_test_grv', ['real_lowlight_s2'], ID, GD, 'real', 'DARK FACE')
colab.extract_local = lambda *a, **k: Path('/tmp'); wider_official.download_gt = wider_official.load_gt = lambda *a, **k: None; datasets.apply_wider_keep = lambda *a, **k: None
datasets.load_wider_annotations = lambda *a, **k: [{'image_id': i, 'boxes': b, 'ignore': g} for i, (b, g) in GW.items()]
L.darkface_gt = lambda *a, **k: GD
def run():
    ns = {}
    for c in cells:
        exec('\n'.join(x for x in c.split('\n') if not x.startswith('!')), ns)
    return ns
a = run(); s1 = a['SUM']
print('--- rerun'); import time; t = time.time(); b = run(); assert b['SUM'].equals(pd.read_csv(OUT_ / 'analysis_v1/repaired_spots/summary.csv')) or np.allclose(b['SUM'].select_dtypes('number'), s1.select_dtypes('number'), equal_nan=True); print(f'rerun ok, {time.time() - t:.0f} s')
c = s1[(s1.data == 'ChokePoint s2') & (s1.det == 'scrfd_10g')].iloc[0]
assert [round(100 * c[f'share_{k}'], 1) for k in ('all', 'gate', 'score', 'reported')] == [42.6, 94.5, 88.3, 99.0]
f = OUT_ / 'analysis_v1/final/testB_metrics.csv'; m = pd.read_csv(f); m.loc[m.arm == 'GRV_gfpgan', 'recall'] += 1e-4; m.to_csv(f, index=False)
try:
    run()
except AssertionError as e:
    print('stops on a changed number:', e)
else:
    raise SystemExit('did not stop')
print('DRY RUN OK')
