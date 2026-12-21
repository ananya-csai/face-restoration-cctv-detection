"""Dry run of notebook 16c on synthetic logs with planted effects, scored with the real frozen files
(grv_v1.json, thresholds). Planted: P3 invents background faces (GFPGAN more than CodeFormer), P3o and P3e
invent few; gate probabilities are high on faces and low on background, so the frozen verify models should
lower invented faces (G1, G5 supported); E2 scores faces higher than P1. Also checks the completeness
asserts (a missing image and a missing pipeline both stop the notebook), every output file, the
DARK FACE subset rule (2 images without the fine-tuned P3e) and that E1 floors are chosen on val only."""
import json, sys, shutil
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'src'), str(REPO)]
from frcd import colab, datasets, wider_official, degrade, chokepoint as cp, analysis as A

ROOT = Path('/tmp/dryrun16c/drive'); shutil.rmtree(ROOT, ignore_errors=True)
OUT = ROOT / 'outputs' / 'study_v1'; MAN = ROOT / 'outputs' / 'manifests'; MAN.mkdir(parents=True)
(ROOT / 'outputs/grv_v1').mkdir(parents=True)
shutil.copy(REPO / 'configs/frozen/grv_v1.json', ROOT / 'outputs/grv_v1/grv_v1.json')
rng = np.random.default_rng(0)
PRE = ('retinaface_r50', 'scrfd_10g', 'yolo5face_m'); FT = ('retinaface_r50_e2', 'yolo5face_m_e2')
SCORE = {'P0': .35, 'P1': .5, 'P2': .8, 'P3_gfpgan': .7, 'P3_codeformer_0.5': .65, 'P3o_gfpgan': .75,
         'P3o_codeformer_0.5': .7, 'P3g_gfpgan': .6, 'P3g_codeformer_0.5': .58, 'P3e_gfpgan': .7,
         'P3e_codeformer_0.5': .66, 'P4_gfpgan': .45, 'P4_codeformer': .55}
BGPROB = {'P3_gfpgan': .95, 'P3_codeformer_0.5': .5, 'P3g_gfpgan': .3, 'P3g_codeformer_0.5': .2,
          'P3e_gfpgan': .15, 'P3e_codeformer_0.5': .1, 'P4_gfpgan': .95}
CORE = ('P0', 'P1', 'P2', 'P3_gfpgan', 'P3_codeformer_0.5', 'P3o_gfpgan', 'P3o_codeformer_0.5', 'P3g_gfpgan', 'P3g_codeformer_0.5')
P4 = ('P1', 'P4_gfpgan', 'P4_codeformer')
GRVA = ('P1', 'P3e_gfpgan', 'P3e_codeformer_0.5')
BG = np.array([[700, 500, 730, 540], [50, 520, 80, 560]], float)


def faces(n):
    out = []
    for _ in range(n):
        h = rng.uniform(14, 90); x, y = rng.uniform(0, 600), rng.uniform(0, 420)
        out.append([x, y, x + .8 * h, y + h])
    return np.array(out)


def record(iid, gt, arms, cond, dets, gate=False):
    sc = A.scale_of(cond)
    params = {'lr_size': [1000 // sc, 750 // sc], 'hr_size': [1000, 750], 'cond': cond}
    rec = {'image_id': iid, 'params': params, 'ms': {}, 'dets': {}, 'cands': {}, 'cand_blur': {}}
    fx, fy = A.p1_to_orig(rec, cond)
    pres = ('', 'LL_') if 'lowlight' in cond else ('',)
    for pre in pres:
        if gate:
            rec.setdefault('gate_p', {})
        for d in dets:
            co = np.r_[gt, BG]
            c = co.copy(); c[:, [0, 2]] /= fx; c[:, [1, 3]] /= fy
            rec['cands'][pre + d] = np.c_[c, np.r_[np.full(len(gt), .3), [.06, .06]]].round(2).tolist()
            rec['cand_blur'][pre + d] = [1.0] * len(co)
            if gate:
                rec['gate_p'][pre + d] = np.r_[np.full(len(gt), .9), [.1, .1]].tolist()
            for a in arms:
                bump = .15 if d.endswith('_e2') else 0
                s = SCORE[a] + bump + rng.normal(0, .15, len(gt))
                ok = rng.random(len(gt)) < (0.6 if a == 'P0' else 0.99 if d.endswith('_e2') else 0.9)   # planted: E2 finds more faces
                ds = [np.r_[b + rng.normal(0, 1, 4), np.clip(x, .02, .999)] for b, x, o in zip(gt, s, ok) if o]
                ds += [np.r_[b, .6] for b in BG if a in BGPROB and rng.random() < BGPROB[a]]
                for _ in range(rng.integers(0, 3)):
                    x = rng.uniform(0, 900, 2); ds.append(np.r_[x, x + 20, rng.uniform(.02, .3)])
                rec['dets'][f'{pre}{a}|{d}'] = np.array(ds).reshape(-1, 5).round(3).tolist()
                rec['ms'][f'{pre}{a}|{d}'] = 10.0
                if a.startswith(('P3', 'P4')):
                    rec['ms'][f'{pre}{a}|restore|{d}'] = 100.0
        rec['ms'][pre + 'bicubic'] = 2.0
    return rec


def write(tag, cond, idlist, arms, gt, dets, gate=False, drop=()):
    p = OUT / tag / cond; p.mkdir(parents=True, exist_ok=True)
    with open(p / 'shard0of1.jsonl', 'w') as f:
        for i in idlist:
            r = record(i, gt[i], arms, cond, dets, gate)
            for k in [k for k in r['dets'] if any(k.endswith(x) for x in drop)] if i in idlist[:2] else []:
                r['dets'].pop(k)
            f.write(json.dumps(r) + '\n')


ids = [f'img{k:03d}' for k in range(800)]
bids = [f'imgB{k:03d}' for k in range(400)]
GT = {i: faces(rng.integers(1, 4)) for i in ids + bids}
recs_gt = [{'image_id': i, 'file': f'{i}.jpg', 'boxes': GT[i], 'ignore': np.zeros(len(GT[i]), bool)} for i in GT]
pd.DataFrame({'image_id': ids, 'split': ['val'] * 200 + ['test'] * 600}).to_csv(MAN / 'wider_subset_v2.csv', index=False)
(MAN / 'wider_testB_size.json').write_text(json.dumps({'n': 400}))
pd.DataFrame({'image_id': bids}).to_csv(MAN / 'wider_testB_v1_n400.csv', index=False)
val, test = ids[:200], ids[200:]
for cond in degrade.CONDITIONS:
    write('wider_val', cond, val, CORE, GT, PRE)
    write('wider_test', cond, test, CORE, GT, PRE)
    write('wider_test_p4', cond, test, P4, GT, PRE)
    write('wider_test_grv', cond, test, GRVA, GT, PRE + FT, gate=True)
    write('wider_test_e2', cond, test, ('P1',), GT, FT)
    write('wider_testB', cond, bids, CORE[:7] + GRVA[1:], GT, PRE, gate=True)
    write('wider_testB_e2', cond, bids, ('P1',), GT, FT)
cids = [f'P1E_S1_C1_{k:05d}' for k in range(503)]
CG = {i: faces(1) for i in cids}
dids = [f'darkface_{k}' for k in range(452)]
DG = {i: faces(rng.integers(1, 6)) for i in dids}
write('chokepoint_test', 'real_s2', cids, CORE, CG, PRE)
write('chokepoint_test_p4', 'real_s2', cids, P4, CG, PRE)
write('chokepoint_test_x4', 'real_down4_s4', cids, CORE + P4[1:], CG, PRE)
write('chokepoint_test_x8', 'real_down8_s4', cids, CORE + P4[1:] + GRVA[1:], CG, PRE, gate=True)
write('chokepoint_test_x8_e2', 'real_down8_s4', cids, GRVA, CG, FT, gate=True)
for c in ('real_s2', 'real_down4_s4'):
    write('chokepoint_test_grv', c, cids, GRVA, CG, PRE + FT, gate=True)
    write('chokepoint_test_e2', c, cids, ('P1',), CG, FT)
write('darkface_test', 'real_lowlight_s2', dids, CORE, DG, PRE)
write('darkface_test_p4', 'real_lowlight_s2', dids, P4, DG, PRE)
write('darkface_test_grv', 'real_lowlight_s2', sorted(dids), GRVA, DG, PRE + FT, gate=True, drop=('_e2',))   # 2 images: no E2 arms
write('darkface_test_e2', 'real_lowlight_s2', dids, ('P1',), DG, FT)
ann = ROOT / 'outputs/chokepoint_annot/final_v1'; ann.mkdir(parents=True)
pd.DataFrame({'image': [i + '.jpg' for i in cids], 'split': 'test'}).to_csv(ann / 'gt_final_v1.csv', index=False)
pd.DataFrame({'image_id': dids, 'file': dids, 'split': 'test'}).to_csv(MAN / 'darkface_subset_v1.csv', index=False)
Path('/content/final_v1_labels').mkdir(parents=True, exist_ok=True)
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
nb = json.load(open(REPO / 'notebooks/16c_final_analysis.ipynb'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'][2:]
cells = ['\n'.join(l for l in s.splitlines() if not l.strip().startswith('!')) for s in cells]
cells[0] = cells[0].replace('N_BOOT = 1000', 'N_BOOT = 100')


def run(upto=None):
    g = {'display': lambda d: print(d.to_string())}
    for k, src in enumerate(cells[:upto]):
        exec(compile(src, f'cell{k}', 'exec'), g)
    return g


# completeness asserts: a missing test-A image, then a missing pipeline, must stop the notebook
f = OUT / f'wider_test_grv/{degrade.CONDITIONS[0]}/shard0of1.jsonl'; keep = f.read_text()
lines = keep.splitlines(); f.write_text('\n'.join(lines[1:]) + '\n')
try:
    run(4); raise AssertionError('missing image not caught')
except AssertionError as e:
    assert 'images missing' in str(e), e
r0 = json.loads(lines[0]); r0['dets'].pop('P3e_gfpgan|scrfd_10g'); f.write_text('\n'.join([json.dumps(r0)] + lines[1:]) + '\n')
try:
    run(4); raise AssertionError('missing pipeline not caught')
except AssertionError as e:
    assert 'pipelines missing' in str(e), e
f.write_text(keep)
shutil.rmtree(ROOT / 'outputs/analysis_v1', ignore_errors=True)

g = run()
OUTF = ROOT / 'outputs/analysis_v1/final'
files = sorted(p.name for p in OUTF.iterdir())
want = sorted(['e1_floors_v1.json', 'G_confirmed.csv', 'real_comparisons.csv', 'real_hallucination.csv', 'real_metrics.csv', 'testA_timing_ms.csv']
              + [f'{t}_{k}.csv' for t in ('testA', 'testB') for k in ('metrics', 'G1', 'G2', 'G3', 'G4', 'G4_applicable', 'G5', 'G_verdicts',
                                                                      'comparisons', 'hallucination', 'P3e_h7rule')])
assert files == want, set(files) ^ set(want)
e1 = json.loads((OUTF / 'e1_floors_v1.json').read_text())
assert e1['fit_on'].startswith('WIDER val') and len(e1['floors']) == 6 and len(e1['table']) == 36
for t in ('testA', 'testB'):
    g1 = pd.read_csv(OUTF / f'{t}_G1.csv'); assert len(g1) == 84 and g1.p_holm.notna().all()
    assert (g1.verdict == 'help').mean() > .7, g1.verdict.value_counts()            # planted: verify removes invented faces
    g5 = pd.read_csv(OUTF / f'{t}_G5.csv'); assert len(g5) == 84 and g5.fewer.mean() > .7, g5.fewer.mean()
    for k in ('G2', 'G4'):
        assert len(pd.read_csv(OUTF / f'{t}_{k}.csv')) == 84
    assert len(pd.read_csv(OUTF / f'{t}_G3.csv')) == 84
    v = pd.read_csv(OUTF / f'{t}_G_verdicts.csv'); assert len(v) == 5, v
    cmp = pd.read_csv(OUTF / f'{t}_comparisons.csv')
    fams = set(cmp.family); assert {'E2', 'F', 'E1', 'E1-desc', 'ablation-desc', 'LL-desc'} | ({'E2-GRV-desc'} if t == 'testA' else set()) <= fams, fams
    assert t == 'testA' or 'E2-GRV-desc' not in fams
    assert cmp[cmp.family.str.endswith('-desc')].p_holm.isna().all() and cmp[~cmp.family.str.endswith('-desc')].p_holm.notna().all()
    e2 = cmp[(cmp.family == 'E2') & (cmp.ref == 'P1')]
    assert set(e2.det) == {'retinaface_r50', 'yolo5face_m'} and len(e2) == 28 and (e2.verdict == 'help').mean() > .7   # planted
    m = pd.read_csv(OUTF / f'{t}_metrics.csv'); assert (m.groupby('arm').n_images.first() == (600 if t == 'testA' else 400)).all()
    assert {'tau'} <= set(m.columns) and m[m.arm == 'GRV_gfpgan'].tau.nunique() == 3
    h = pd.read_csv(OUTF / f'{t}_hallucination.csv'); hn = h[h.pre == 'none'].groupby('arm').H.mean()
    assert hn['P3_gfpgan'] > .8 and hn['GRV_gfpgan'] < hn['P3_gfpgan'] and hn['E1P3_gfpgan'] < .05, hn   # E1: bg has no P1 match
    f7 = pd.read_csv(OUTF / f'{t}_P3e_h7rule.csv'); assert len(f7) >= 84 and 'dH' in f7
cA = pd.read_csv(OUTF / 'testA_comparisons.csv'); assert ((cA.family == 'F') & (cA.ref.str.startswith('P3g'))).any()
cB = pd.read_csv(OUTF / 'testB_comparisons.csv'); assert not cB.ref.str.startswith('P3g').any()
conf = pd.read_csv(OUTF / 'G_confirmed.csv'); assert len(conf) == 5 and conf.confirmed.dtype == bool
rm = pd.read_csv(OUTF / 'real_metrics.csv')
assert set(rm.data) == {'ChokePoint s2', 'ChokePoint x4', 'ChokePoint x8', 'DARK FACE', 'DARK FACE (450 images)'}, set(rm.data)
x8 = rm[rm.data == 'ChokePoint x8']; assert {'E2GRV_gfpgan', 'E2s', 'GRV_gfpgan', 'P4_gfpgan', 'E1P4_gfpgan', 'P3g_gfpgan'} <= set(x8.arm)
df = rm[rm.data == 'DARK FACE']; assert {'LL_GRV_gfpgan', 'LL_E2', 'LL_VP1'} <= set(df.arm) and 'E2P3e_gfpgan' not in set(df.arm)
d450 = rm[rm.data == 'DARK FACE (450 images)']; assert {'E2P3e_gfpgan', 'LL_E2GRV_gfpgan'} <= set(d450.arm) and (d450.n_images == 450).all()
assert pd.read_csv(OUTF / 'testA_timing_ms.csv').query("arm == 'P3_gfpgan'").ms.iloc[0] == 2 + 10 + 100 + 10
# rerun: same E1 floors accepted, nothing breaks
g2 = run(2)
print('DRY RUN 16c OK')
