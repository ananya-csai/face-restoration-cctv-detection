"""Dry run of notebook 16b on synthetic logs with planted effects: P2 always helps, P3 helps
faces but invents background faces, P3o helps without inventing, P3g sits in between. Checks
the glue code, that every output file is written and that the planted effects come out."""
import json, sys, types, shutil
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'src'), str(REPO)]
from frcd import colab, datasets, wider_official, runlog, degrade, chokepoint as cp

ROOT = Path('/tmp/dryrun16b/drive'); shutil.rmtree(ROOT, ignore_errors=True)
OUT = ROOT / 'outputs' / 'study_v1'; (ROOT / 'outputs' / 'manifests').mkdir(parents=True)
rng = np.random.default_rng(0)
DETS = ('retinaface_r50', 'scrfd_10g', 'yolo5face_m')
CORE = ('P0', 'P1', 'P2', 'P3_gfpgan', 'P3_codeformer_0.5', 'P3o_gfpgan', 'P3o_codeformer_0.5', 'P3g_gfpgan', 'P3g_codeformer_0.5')
SCORE = {'P0': .35, 'P1': .5, 'P2': .8, 'P3_gfpgan': .7, 'P3_codeformer_0.5': .65, 'P3o_gfpgan': .75,
         'P3o_codeformer_0.5': .7, 'P3g_gfpgan': .6, 'P3g_codeformer_0.5': .58,
         'P3_codeformer_0.2': .66, 'P3_codeformer_0.8': .62, 'P3_difface': .7, 'P3o_difface': .74,
         'P4_gfpgan': .45, 'P4_codeformer': .55}
BGPROB = {'P3_gfpgan': .95, 'P3_codeformer_0.5': .5, 'P3g_gfpgan': .3, 'P3g_codeformer_0.5': .2,
          'P3_codeformer_0.2': .9, 'P3_codeformer_0.8': .1, 'P3_difface': .6, 'P4_gfpgan': .95}   # chance a background candidate becomes a 'face'

def faces(n):
    out = []
    for _ in range(n):
        h = rng.uniform(10, 120); x, y = rng.uniform(0, 800), rng.uniform(0, 600)
        out.append([x, y, x + .8 * h, y + h])
    return np.array(out)

def record(iid, gt, arms, cond):
    bg = np.array([[900, 650, 930, 690], [50, 700, 80, 740]], float)
    dets, cands, blur = {}, {}, {}
    pres = ('', 'LL_') if 'lowlight' in cond else ('',)
    for pre in pres:
        for d in DETS:
            c = np.c_[np.r_[gt, bg], np.r_[np.full(len(gt), .3), [.1, .1]]]   # P1 image = s x (1000/s) px = original size
            cands[pre + d] = c.tolist(); blur[pre + d] = rng.uniform(0, 5, len(c)).tolist()
            for a in arms:
                s = SCORE[a] + rng.normal(0, .15, len(gt))
                ok = rng.random(len(gt)) < (0.9 if a != 'P0' else 0.6)
                ds = [np.r_[b + rng.normal(0, 2, 4), np.clip(sc, .02, 1)] for b, sc, o in zip(gt, s, ok) if o]
                if a in BGPROB:
                    ds += [np.r_[b, .6] for b in bg if rng.random() < BGPROB[a]]
                for _ in range(rng.integers(0, 4)):
                    x = rng.uniform(0, 900, 2); ds.append(np.r_[x, x + 20, rng.uniform(.02, .3)])
                dets[f'{pre}{a}|{d}'] = np.array(ds).reshape(-1, 5).round(2).tolist()
    ms = {'bicubic': 2.0, 'realesrgan': 40.0, 'zerodce': 3.0, **{f'{a}|{d}': 10.0 for a in arms for d in DETS},
          **{f'{a}|restore|{d}': 100.0 for a in arms if a.startswith('P3') for d in DETS}}
    sc = 2 if cond.startswith(('s2', 'real')) else 4
    return {'image_id': iid, 'params': {'lr_size': [1000 // sc, 750 // sc], 'hr_size': [1000, 750], 'cond': cond}, 'ms': ms,
            'n_cands': {k: len(v) for k, v in cands.items()}, 'cands': cands, 'cand_blur': blur,
            'oracle_n': {}, 'gated_n': {}, 'dets': dets,
            'p4_faces': {pre + a: 1 for pre in pres for a in arms if a.startswith('P4')}}

ids = [f'img{k:03d}' for k in range(800)]
GT = {i: faces(rng.integers(1, 5)) for i in ids}
recs_gt = [{'image_id': i, 'file': f'{i}.jpg', 'boxes': GT[i], 'ignore': np.zeros(len(GT[i]), bool)} for i in ids]
pd.DataFrame({'image_id': ids, 'split': ['val'] * 200 + ['test'] * 600}).to_csv(ROOT / 'outputs/manifests/wider_subset_v2.csv', index=False)
test = ids[200:]

def write(tag, cond, idlist, arms, gt, shards=2):
    for k, i in enumerate(idlist):
        runlog.append(OUT / tag / cond / f'shard{k % shards}of{shards}.jsonl', record(i, gt[i], arms, cond))

for cond in degrade.CONDITIONS:
    write('wider_test', cond, test, CORE, GT)
for cond in [c for c in degrade.CONDITIONS if c.startswith('s4_')]:
    write('wider_test_wsweep', cond, test, ('P1', 'P3_codeformer_0.2', 'P3_codeformer_0.8'), GT, 1)
d150 = sorted(test[:150])
(OUT / 'wider_test_difface').mkdir(parents=True, exist_ok=True)
pd.DataFrame({'image_id': d150, 'file': d150}).to_csv(OUT / 'wider_test_difface/images.csv', index=False)
write('wider_test_difface', 's4_blur', d150, ('P1', 'P3_difface', 'P3o_difface'), GT, 1)
# real data
cids = [f'P1E_S1_C1_{k:05d}' for k in range(503)]
CG = {i: faces(1) for i in cids}
dids = [f'darkface_{k}' for k in range(452)]
DG = {i: faces(rng.integers(1, 9)) for i in dids}
write('chokepoint_test', 'real_s2', cids, CORE, CG, 1)
write('darkface_test', 'real_lowlight_s2', dids, CORE, DG, 1)
ann = ROOT / 'outputs/chokepoint_annot/final_v1'; ann.mkdir(parents=True)
pd.DataFrame({'image': [i + '.jpg' for i in cids], 'split': 'test'}).to_csv(ann / 'gt_final_v1.csv', index=False)
pd.DataFrame({'image_id': dids, 'file': dids, 'split': 'test'}).to_csv(ROOT / 'outputs/manifests/darkface_subset_v1.csv', index=False)
Path('/content/final_v1_labels').mkdir(parents=True, exist_ok=True)
# notebook 20 logs: P4 (planted: below P1 on WIDER) and ChokePoint x4 (all arms)
P4 = ('P1', 'P4_gfpgan', 'P4_codeformer')
for cond in degrade.CONDITIONS:
    write('wider_test_p4', cond, test, P4, GT, 1)
write('chokepoint_test_p4', 'real_s2', cids, P4, CG, 1)
write('darkface_test_p4', 'real_lowlight_s2', dids, P4, DG, 1)
write('chokepoint_test_x4', 'real_down4_s4', cids, CORE + P4[1:], CG, 1)
print('synthetic logs written')

colab.drive_dirs = lambda: {'datasets': ROOT / 'datasets', 'outputs': ROOT / 'outputs', 'weights': ROOT / 'weights'}
colab.extract_local = lambda a, n: ROOT / 'split'
colab.darkface_local = lambda: {'images': 'x', 'labels': 'y'}
datasets.load_wider_annotations = lambda p: recs_gt
datasets.apply_wider_keep = lambda r, g, s: {'kept_faces_matched': 1}
datasets.load_darkface = lambda a, b: [{'image_id': i, 'boxes': DG[i], 'ignore': np.zeros(len(DG[i]), bool)} for i in dids]
cp.load_reviewed = lambda fin, gtc: [{'image_id': i, 'boxes': CG[i], 'ignore': np.zeros(1, bool)} for i in cids]
wider_official.download_gt = lambda d: d
wider_official.load_gt = lambda d: []
import os; os.chdir(REPO)
nb = json.load(open(REPO / 'notebooks/16b_analysis_test.ipynb'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'][2:]
g = {'display': lambda d: print(d.to_string())}
for k, src in enumerate(cells):
    src = '\n'.join(l for l in src.splitlines() if not l.strip().startswith('!'))
    if k == 0:
        src = src.replace('N_BOOT = 1000', 'N_BOOT = 200')
    exec(compile(src, f'cell{k}', 'exec'), g)
OUTT = ROOT / 'outputs/analysis_v1/test'
files = sorted(p.name for p in OUTT.iterdir())
want = ['chokepoint_x4_comparisons.csv', 'chokepoint_x4_metrics.csv', 'difface_comparisons.csv', 'difface_hallucination.csv', 'difface_metrics.csv', 'h1.csv', 'h2.csv', 'h4.csv', 'h5.csv', 'h5_wsweep_trend.csv', 'h7.csv',
        'p4_faces_restored.csv', 'p4_real_comparisons.csv', 'p4_real_metrics.csv', 'p4_wider_comparisons.csv', 'p4_wider_metrics.csv',
        'real_test_comparisons.csv', 'real_test_metrics.csv', 'timing_ms.csv', 'wider_test_comparisons.csv',
        'wider_test_metrics.csv', 'wsweep_comparisons.csv', 'wsweep_metrics.csv']
assert files == want, files
cmp = pd.read_csv(OUTT / 'wider_test_comparisons.csv')
size = cmp[(cmp.family == 'size') & (cmp.part == 'all')]
assert (size.verdict == 'help').mean() > .8, size.verdict.value_counts()      # planted: P0 misses 40% of faces
p3 = cmp[(cmp.family == 'D') & (cmp.part == 'all') & (cmp.arm == 'P3_gfpgan')]
assert (p3.verdict == 'harm').all(), p3.verdict.value_counts()                 # planted: invented faces score high
ok = cmp.p.notna(); assert cmp.p_holm[ok].notna().all() and (cmp.p_holm[ok] >= cmp.p[ok] - 1e-12).all() and cmp.p_holm[~ok].isna().all()   # empty size bins stay n/a
h5 = pd.read_csv(OUTT / 'h5.csv')
hg = h5[(h5.arm == 'P3_gfpgan') & (h5.pre == 'none')].H.mean(); ho = h5[(h5.arm == 'P3o_gfpgan') & (h5.pre == 'none')].H.mean()
assert hg > .9 and ho < .05, (hg, ho)                                           # planted: GFPGAN invents, oracle not
tr = pd.read_csv(OUTT / 'h5_wsweep_trend.csv'); assert tr.monotonic.mean() > .8, tr.monotonic.mean()
h7 = pd.read_csv(OUTT / 'h7.csv'); assert {'share', 'dH'} <= set(h7.columns) and (h7.dH < 0).mean() > .8
assert len(pd.read_csv(OUTT / 'h1.csv')) == 9 and len(pd.read_csv(OUTT / 'h4.csv')) == 9
t = pd.read_csv(OUTT / 'timing_ms.csv'); assert t[t.arm == 'P3_gfpgan'].ms.iloc[0] == 2 + 10 + 100 + 10
dh = pd.read_csv(OUTT / 'difface_hallucination.csv')
assert set(dh.arm) == {'P3_difface', 'P3_gfpgan', 'P3_codeformer_0.5'} and len(dh) == 9
assert dh[dh.arm == 'P3_gfpgan'].H.min() > dh[dh.arm == 'P3_codeformer_0.5'].H.max()          # planted .95 vs .5
p4 = pd.read_csv(OUTT / 'p4_wider_comparisons.csv')
p4g = p4[(p4.ref == 'P1') & (p4.arm == 'P4_gfpgan') & (p4.part == 'all')]
assert len(p4g) == 14 * 3 and (p4g.verdict == 'harm').mean() > .8, p4g.verdict.value_counts()   # planted: P4 GFPGAN below P1
assert {'LL_P4_gfpgan', 'LL_P4_codeformer'} <= set(p4.arm) and p4.p_holm.notna().all()
rp4 = pd.read_csv(OUTT / 'p4_real_metrics.csv'); assert set(rp4.data) == {'chokepoint_test', 'darkface_test'}
assert {'LL_P4_gfpgan'} <= set(rp4[rp4.data == 'darkface_test'].arm)
x4 = pd.read_csv(OUTT / 'chokepoint_x4_metrics.csv'); assert {'P0', 'P1', 'P3o_gfpgan', 'P4_codeformer'} <= set(x4.arm) and (x4.n_images == 503).all()
x4c = pd.read_csv(OUTT / 'chokepoint_x4_comparisons.csv'); assert len(x4c) == 3 * 10
assert pd.read_csv(OUTT / 'p4_faces_restored.csv').faces.eq(1).all()
print('DRY RUN 16b OK')
