"""Dry run of notebook 16c on synthetic logs in the real record format, with planted effects.

The frozen thresholds of the dry run are computed from the synthetic val logs exactly as notebooks 16
(pretrained P1), 18c (E2 P1) and 19b (25 verify models, real 19b coefficients) computed them; 16c's check
must re-derive all 30 through its own merge path (an independent code path), and must stop when one is
tampered with. Planted: P3 invents background faces (GFPGAN more than CodeFormer), P3o / P3e invent few,
gate probabilities are high on faces and low on background (so verify lowers invented faces: G1, G5),
E2 finds more faces than P1. Also checked: missing image / missing pipeline stop the notebook, every
output file, DARK FACE subset (2 images without fine-tuned P3e), H6 with P4, and a second run that
reuses every cached condition and gives the same tables."""
import copy, hashlib, json, sys, shutil
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'src'), str(REPO)]
from frcd import colab, datasets, wider_official, degrade, chokepoint as cp, analysis as A, evaluate as E, grv, study

ROOT = Path('/tmp/dryrun16c/drive'); shutil.rmtree(ROOT.parent, ignore_errors=True)
OUT = ROOT / 'outputs' / 'study_v1'; MAN = ROOT / 'outputs' / 'manifests'; MAN.mkdir(parents=True)
FZ = ROOT.parent / 'frozen'; FZ.mkdir()
rng = np.random.default_rng(0)
PRE = ('retinaface_r50', 'scrfd_10g', 'yolo5face_m'); FT = ('retinaface_r50_e2', 'yolo5face_m_e2')
SCORE = {'P0': .35, 'P1': .5, 'P2': .8, 'P3_gfpgan': .7, 'P3_codeformer_0.5': .65, 'P3o_gfpgan': .75,
         'P3o_codeformer_0.5': .7, 'P3g_gfpgan': .6, 'P3g_codeformer_0.5': .58, 'P3e_gfpgan': .7,
         'P3e_codeformer_0.5': .66, 'P4_gfpgan': .45, 'P4_codeformer': .55}
BGPROB = {'P3_gfpgan': .95, 'P3_codeformer_0.5': .5, 'P3g_gfpgan': .3, 'P3g_codeformer_0.5': .2,
          'P3e_gfpgan': .15, 'P3e_codeformer_0.5': .1, 'P4_gfpgan': .95}
CORE = ('P0', 'P1', 'P2', 'P3_gfpgan', 'P3_codeformer_0.5', 'P3o_gfpgan', 'P3o_codeformer_0.5', 'P3g_gfpgan', 'P3g_codeformer_0.5')
P4 = ('P4_gfpgan', 'P4_codeformer')
GRVA = ('P1', 'P3e_gfpgan', 'P3e_codeformer_0.5')
BG = np.array([[700, 500, 730, 540], [50, 520, 80, 560]], float)
RS = ('gfpgan', 'codeformer_0.5')


def faces(n):
    out = []
    for _ in range(n):
        h = rng.uniform(14, 90); x, y = rng.uniform(0, 600), rng.uniform(0, 420)
        out.append([x, y, x + .8 * h, y + h])
    return np.array(out)


def record(iid, gt, arms, cond, dets, gate=False, ll=True):
    sc = A.scale_of(cond)
    params = {'lr_size': [1000 // sc, 750 // sc], 'hr_size': [1000, 750], 'cond': cond}
    rec = {'image_id': iid, 'params': params, 'ms': {}, 'n_cands': {}, 'cands': {}, 'cand_blur': {}, 'oracle_n': {},
           'gated_n': {}, 'reused': {}, 'p4_faces': {}, 'gate_p': {}, 'dets': {}}
    fx, fy = A.p1_to_orig(rec, cond)
    pres = ('', 'LL_') if 'lowlight' in cond and ll else ('',)
    for pre in pres:
        for d in dets:
            co = np.r_[gt, BG]
            c = co.copy(); c[:, [0, 2]] /= fx; c[:, [1, 3]] /= fy
            rec['cands'][pre + d] = np.c_[c, np.r_[np.full(len(gt), .3), [.06, .06]]].round(2).tolist()
            rec['cand_blur'][pre + d] = [1.0] * len(co)
            if gate:
                rec['gate_p'][pre + d] = np.r_[np.full(len(gt), .9), [.1, .1]].tolist()
            for a in arms:
                s = SCORE[a] + (.15 if d.endswith('_e2') else 0) + rng.normal(0, .15, len(gt))
                ok = rng.random(len(gt)) < (0.6 if a == 'P0' else 0.99 if d.endswith('_e2') else 0.9)   # planted: E2 finds more faces
                ds = [np.r_[b + rng.normal(0, 1, 4), np.clip(x, .02, .999)] for b, x, o in zip(gt, s, ok) if o]
                ds += [np.r_[b, .6] for b in BG if a in BGPROB and rng.random() < BGPROB[a]]
                for _ in range(rng.integers(2, 6)):      # random false positives: 1 FP/image lands near 0.3
                    x = rng.uniform(0, 900, 2); ds.append(np.r_[x, x + 20, rng.uniform(.02, .45)])
                rec['dets'][f'{pre}{a}|{d}'] = np.array(ds).reshape(-1, 5).round(3).tolist()
                rec['ms'][f'{pre}{a}|{d}'] = 10.0
                if a.startswith(('P3', 'P4')):
                    rec['ms'][f'{pre}{a}|restore|{d}'] = 100.0
        rec['ms'][pre + 'bicubic'] = 2.0
    rec['n_cands'] = {k: len(v) for k, v in rec['cands'].items()}
    return rec


def write(tag, cond, idlist, arms, gt, dets, gate=False, drop=(), ll=True):
    """Main file + chunk files, as study.run_shard writes them (last record wins)."""
    p = OUT / tag / cond; p.mkdir(parents=True, exist_ok=True)
    recs = []
    for i in idlist:
        r = record(i, gt[i], arms, cond, dets, gate, ll)
        if i in idlist[:2]:
            for k in [k for k in r['dets'] if any(k.endswith(x) for x in drop)]:
                r['dets'].pop(k)
        recs.append(json.dumps(r))
    h = len(recs) // 2
    (p / 'shard0of1.jsonl').write_text('\n'.join(recs[:h]) + '\n')
    for k in range(h, len(recs), 20):
        (p / f'shard0of1_c1234_{k}.jsonl').write_text('\n'.join(recs[k:k + 20]) + '\n')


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
    write('wider_val_grv', cond, val, GRVA, GT, PRE + FT, gate=True, ll=False)     # 19b: non-LL only
    write('wider_val_e2', cond, val, ('P1',), GT, FT)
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
write('chokepoint_test_x4', 'real_down4_s4', cids, CORE + P4, CG, PRE)
write('chokepoint_test_x8', 'real_down8_s4', cids, CORE + P4 + GRVA[1:], CG, PRE, gate=True)
write('chokepoint_test_x8_e2', 'real_down8_s4', cids, GRVA, CG, FT, gate=True)
for c in ('real_s2', 'real_down4_s4'):
    write('chokepoint_test_grv', c, cids, GRVA, CG, PRE + FT, gate=True)
    write('chokepoint_test_e2', c, cids, ('P1',), CG, FT)
write('darkface_test', 'real_lowlight_s2', dids, CORE, DG, PRE)
write('darkface_test_p4', 'real_lowlight_s2', dids[:37], P4, DG, PRE)      # as on Drive: lost lines, 37 of 452
write('darkface_test_grv', 'real_lowlight_s2', sorted(dids), GRVA, DG, PRE + FT, gate=True, drop=('_e2',))   # 2 images: no E2 arms
write('darkface_test_e2', 'real_lowlight_s2', dids, ('P1',), DG, FT)
ann = ROOT / 'outputs/chokepoint_annot/final_v1'; ann.mkdir(parents=True)
pd.DataFrame({'image': [i + '.jpg' for i in cids], 'split': 'test'}).to_csv(ann / 'gt_final_v1.csv', index=False)
pd.DataFrame({'image_id': dids, 'file': dids, 'split': 'test'}).to_csv(MAN / 'darkface_subset_v1.csv', index=False)
Path('/content/final_v1_labels').mkdir(parents=True, exist_ok=True)
qd = ROOT / 'outputs/analysis_v1/quality'; qd.mkdir(parents=True)
qrows = [{'iid': i, 'cond': c, 'arm': a, 'det': d, 'face_psnr': rng.normal(20, 2), 'face_ssim': rng.uniform(.4, .8),
          'face_lpips': rng.uniform(.1, .4)} for i in test[:100] for c in degrade.CONDITIONS
         for a, d in [('P1', 'all'), ('P2', 'all'), ('P4_gfpgan', 'all'), ('P4_codeformer', 'all')] + [(f'P3_{r}', x) for r in RS for x in PRE]]
pd.DataFrame(qrows).to_csv(qd / 'quality_wider_rows.csv', index=False)
print('synthetic logs written')

# ---- frozen files of the dry run, computed the way notebooks 16, 18c and 19b computed them
WGT = {i: (GT[i], np.zeros(len(GT[i]), bool)) for i in GT}
pool, pool_e2 = {}, {}
for cond in degrade.CONDITIONS:
    rv = study.read_condition(OUT, 'wider_val', cond)
    re2 = study.read_condition(OUT, 'wider_val_e2', cond)
    for n in PRE:
        pool.setdefault(n, []).extend(A.image_records(rv, WGT, sorted(rv), f'P1|{n}'))
    for n in FT:
        pool_e2.setdefault(n, []).extend(A.image_records(re2, WGT, val, f'P1|{n}'))
TAUS0 = A.operating_thresholds(pool); TAUS_E20 = A.operating_thresholds(pool_e2)
GV0 = json.load(open(REPO / 'configs/frozen/grv_v1.json'))
DD = {}
for cond in degrade.CONDITIONS:                      # 19b's fitting loop, with the frozen coefficients
    Gl = study.read_condition(OUT, 'wider_val_grv', cond); N = study.read_condition(OUT, 'wider_val', cond)
    for i in val:
        for n in PRE:
            gp, cd = Gl[i]['gate_p'][n], Gl[i]['cands'][n]
            DD.setdefault(f'V-P1|{n}', []).append((i, *grv.record_features(Gl[i], cond, 'P1', n, gp)[::-1]))
            for r in RS:
                DD.setdefault(f'GRV|{r}|{n}', []).append((i, *grv.record_features(Gl[i], cond, f'P3e_{r}', n, gp)[::-1]))
                DD.setdefault(f'V-P3|{r}|{n}', []).append((i, *grv.record_features(N[i], cond, f'P3_{r}', n, gp, cands_p1=cd)[::-1]))
                DD.setdefault(f'V-P3o|{r}|{n}', []).append((i, *grv.record_features(N[i], cond, f'P3o_{r}', n, gp, cands_p1=cd)[::-1]))
        for n in FT:
            for r in RS:
                DD.setdefault(f'GRV|{r}|{n}', []).append((i, *grv.record_features(Gl[i], cond, f'P3e_{r}', n, Gl[i]['gate_p'][n])[::-1]))
for key, m in GV0['models'].items():
    m['tau'] = E.threshold_at_fppi([E.match_image(grv.rescore(m, d, f), *WGT[i]) for i, d, f in DD[key]], A.FPPI_BUDGET)
for name, obj in (('operating_thresholds_v1.json', {'taus': TAUS0}), ('operating_thresholds_e2_v1.json', {'taus': TAUS_E20}),
                  ('grv_v1.json', GV0)):
    (FZ / name).write_text(json.dumps(obj, indent=1))
shutil.copy(REPO / 'configs/frozen/h7_rules_v1.json', FZ / 'h7_rules_v1.json')
# 19a's candidate tables (train + val) and a gate file whose val numbers come from the val table
from frcd import gate as GTE
E3D = ROOT / 'outputs/e3_v1'; E3D.mkdir(parents=True)
def cand_table(n_img, prefix, with_p):
    rows = []
    for k in range(n_img):
        for j in range(int(rng.integers(3, 12))):
            y = int(rng.choice([1, 0, -1], p=[.3, .6, .1]))
            lh, su, bl = rng.normal(3 + .5 * y, 1), float(np.clip(rng.normal(.2 + .3 * y, .2), .05, 1)), rng.normal(1 - .3 * y, 1)
            r = {'image_id': f'{prefix}{k}', 'cond': 's2_none', 'cand': j, 'x1': 0, 'y1': 0, 'x2': 10, 'y2': 10, 'score': su,
                 'log_h': lh, 's_u': su, 'blur': bl, 'label': y}
            if with_p:
                r['p_gate'] = float(1 / (1 + np.exp(-(1.5 * y - .5 + rng.normal(0, .8)))))   # the gate also sees the crop: a bit sharper
            rows.append(r)
    return pd.DataFrame(rows)
VAL19 = []
for n in PRE:
    cand_table(300, f't{n}', False).to_csv(E3D / f'train_candidates_{n}.csv.gz', index=False)
    VAL19.append(cand_table(200, 'img', True).assign(det=n))
VAL19 = pd.concat(VAL19, ignore_index=True); VAL19.to_csv(E3D / 'val_candidates.csv.gz', index=False)
e3 = json.load(open(REPO / 'configs/frozen/e3_gate_v1.json'))
for n in PRE:
    v = VAL19[VAL19.det == n]; lab = v[v.label >= 0]
    thr = GTE.threshold_for_share(v.p_gate[v.label == 1].to_numpy())
    e3['gates'][n].update(val_auc=GTE.auc(lab.p_gate.to_numpy(), lab.label.to_numpy()), threshold=thr,
                          val_bg_selected=float((v.p_gate[v.label == 0] >= thr).mean()))
(FZ / 'e3_gate_v1.json').write_text(json.dumps(e3, indent=1)); shutil.copy(FZ / 'e3_gate_v1.json', E3D / 'e3_gate_v1.json')
(ROOT / 'outputs/grv_v1').mkdir(parents=True)
shutil.copy(FZ / 'grv_v1.json', ROOT / 'outputs/grv_v1/grv_v1.json')
SHA_T = hashlib.sha256((FZ / 'operating_thresholds_v1.json').read_bytes()).hexdigest()
print('dry-run frozen files written:', TAUS0, TAUS_E20)

colab.drive_dirs = lambda: {'datasets': ROOT / 'datasets', 'outputs': ROOT / 'outputs', 'weights': ROOT / 'weights'}
colab.extract_local = lambda a, n: ROOT / 'split'
colab.darkface_local = lambda: {'images': 'x', 'labels': 'y'}
datasets.load_wider_annotations = lambda p: copy.deepcopy(recs_gt)
datasets.apply_wider_keep = lambda r, g, s: {'kept_faces_matched': 1}
datasets.load_darkface = lambda a, b: [{'image_id': i, 'boxes': DG[i], 'ignore': np.zeros(len(DG[i]), bool)} for i in dids]
cp.load_reviewed = lambda fin, gtc: [{'image_id': i, 'boxes': CG[i], 'ignore': np.zeros(1, bool)} for i in cids]
wider_official.download_gt = lambda d: d
wider_official.load_gt = lambda d: []
import os; os.chdir(REPO)
nb = json.load(open(REPO / 'notebooks/16c_final_analysis.ipynb'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'][2:]
cells = ['\n'.join(l for l in s.splitlines() if not l.strip().startswith('!')) for s in cells]
cells[0] = (cells[0].replace('N_BOOT = 1000', 'N_BOOT = 100').replace("f'configs/frozen/{n}'", f"f'{FZ}/{{n}}'")
            .replace('8db566671545f8c526e221f8f9d9a1953d9b721634a0292d0de744bb480d3bac', SHA_T))
assert str(FZ) in cells[0] and SHA_T in cells[0]
OUTF = ROOT / 'outputs/analysis_v1/final'


def run(upto=None):
    g = {'display': lambda d: print(d.to_string())}
    for k, src in enumerate(cells[:upto]):
        exec(compile(src, f'cell{k}', 'exec'), g)
    return g


# 1) the check must stop on a tampered threshold
gv = json.loads((FZ / 'grv_v1.json').read_text()); keep_gv = (FZ / 'grv_v1.json').read_text()
gv['models']['GRV|gfpgan|scrfd_10g']['tau'] += 0.01
(FZ / 'grv_v1.json').write_text(json.dumps(gv, indent=1)); shutil.copy(FZ / 'grv_v1.json', ROOT / 'outputs/grv_v1/grv_v1.json')
try:
    run(2); raise AssertionError('tampered threshold not caught')
except RuntimeError as e:
    assert 'CHECK FAILED' in str(e), e
(FZ / 'grv_v1.json').write_text(keep_gv); shutil.copy(FZ / 'grv_v1.json', ROOT / 'outputs/grv_v1/grv_v1.json')
chk = pd.read_csv(OUTF / 'check_thresholds.csv'); assert (chk['diff'] > 1e-3).sum() == 1
# 2) missing image, then missing pipeline, must stop the notebook (first condition, nothing cached)
c0 = degrade.CONDITIONS[0]
f = OUT / f'wider_test_grv/{c0}/shard0of1.jsonl'; keep = f.read_text()
lines = keep.splitlines(); f.write_text('\n'.join(lines[1:]) + '\n')
try:
    run(3); raise AssertionError('missing image not caught')
except AssertionError as e:
    assert 'images missing' in str(e), e
r0 = json.loads(lines[0]); r0['dets'].pop('P3e_gfpgan|scrfd_10g'); f.write_text('\n'.join([json.dumps(r0)] + lines[1:]) + '\n')
try:
    run(3); raise AssertionError('missing pipeline not caught')
except AssertionError as e:
    assert 'pipelines missing' in str(e), e
f.write_text(keep)
assert not any((OUTF / 'cache').glob('testA_*.pkl'))
# 3) the full run
g = run()
files = sorted(p.name for p in OUTF.iterdir() if p.is_file())
want = sorted(['e1_floors_v1.json', 'check_thresholds.csv', 'gate_vs_logistic.csv', 'G_confirmed.csv', 'H6_with_P4.csv', 'SUMMARY.txt', 'run_manifest.json',
               'real_comparisons.csv', 'real_hallucination.csv', 'real_metrics.csv', 'real_G_descriptive.csv']
              + [f'{t}_{k}.csv' for t in ('testA', 'testB') for k in ('metrics', 'G1', 'G2', 'G3', 'G4', 'G4_applicable', 'G5', 'G_verdicts',
                                                                      'comparisons', 'hallucination', 'P3e_h7rule', 'timing_ms')])
assert files == want, set(files) ^ set(want)
chk = pd.read_csv(OUTF / 'check_thresholds.csv'); assert len(chk) == 30 and chk['diff'].max() <= 1e-9
gl = pd.read_csv(OUTF / 'gate_vs_logistic.csv'); assert len(gl) == 3 and (gl.auc_e3 > gl.auc_logistic).all() and (gl.auc_diff_lo <= gl.auc_diff).all(), gl
e1 = json.loads((OUTF / 'e1_floors_v1.json').read_text())
assert e1['fit_on'].startswith('WIDER val') and len(e1['floors']) == 6 and len(e1['table']) == 36
for t in ('testA', 'testB'):
    g1 = pd.read_csv(OUTF / f'{t}_G1.csv'); assert len(g1) == 84 and g1.p_holm.notna().all()
    assert (g1.verdict == 'help').mean() > .7, g1.verdict.value_counts()            # planted: verify removes invented faces
    g5 = pd.read_csv(OUTF / f'{t}_G5.csv'); assert len(g5) == 84 and g5.fewer.mean() > .7, g5.fewer.mean()
    for k in ('G2', 'G3', 'G4'):
        assert len(pd.read_csv(OUTF / f'{t}_{k}.csv')) == 84
    v = pd.read_csv(OUTF / f'{t}_G_verdicts.csv'); assert len(v) == 5, v
    cmp = pd.read_csv(OUTF / f'{t}_comparisons.csv')
    fams = set(cmp.family)
    assert {'E2', 'F', 'E1', 'E1-desc', 'ablation-desc', 'LL-desc', 'size-desc'} <= fams, fams
    assert ('P4-desc' in fams) == (t == 'testA') and ('E2-GRV-desc' in fams) == (t == 'testA')   # test-B: no fine-tuned P3e
    assert cmp[cmp.family.str.endswith('-desc')].p_holm.isna().all() and cmp[~cmp.family.str.endswith('-desc')].p_holm.notna().all()
    e2 = cmp[(cmp.family == 'E2') & (cmp.ref == 'P1')]
    assert set(e2.det) == {'retinaface_r50', 'yolo5face_m'} and len(e2) == 28 and (e2.verdict == 'help').mean() > .7   # planted
    sz = cmp[cmp.family == 'size-desc']; assert set(sz.part) <= {'<8', '8-16', '16-32', '>=32'} and len(sz) > 0
    m = pd.read_csv(OUTF / f'{t}_metrics.csv'); assert (m.n_images == (600 if t == 'testA' else 400)).all()
    assert m[m.arm == 'GRV_gfpgan'].tau.nunique() == 3 and 'ap50_16-32' in m
    h = pd.read_csv(OUTF / f'{t}_hallucination.csv'); hn = h[h.pre == 'none'].groupby('arm').H.mean()
    assert hn['P3_gfpgan'] > .8 and hn['GRV_gfpgan'] < hn['P3_gfpgan'] and hn['E1P3_gfpgan'] < .05 and hn['P3o_gfpgan'] < .05, hn
    f7 = pd.read_csv(OUTF / f'{t}_P3e_h7rule.csv'); assert len(f7) == 96 and 'dH' in f7
    tm = pd.read_csv(OUTF / f'{t}_timing_ms.csv'); assert tm.query("arm == 'P3e_gfpgan'").ms.iloc[0] == 2 + 10 + 100 + 10
cA = pd.read_csv(OUTF / 'testA_comparisons.csv'); assert ((cA.family == 'F') & (cA.ref.str.startswith('P3g'))).any()
cB = pd.read_csv(OUTF / 'testB_comparisons.csv'); assert not cB.ref.str.startswith('P3g').any()
conf = pd.read_csv(OUTF / 'G_confirmed.csv'); assert len(conf) == 5 and conf.confirmed.dtype == bool
rm = pd.read_csv(OUTF / 'real_metrics.csv')
assert set(rm.data) == {'ChokePoint s2', 'ChokePoint x4', 'ChokePoint x8', 'DARK FACE', 'DARK FACE (450 images)'}, set(rm.data)
x8 = rm[rm.data == 'ChokePoint x8']; assert {'E2GRV_gfpgan', 'E2s', 'GRV_gfpgan', 'P4_gfpgan', 'E1P4_gfpgan', 'P3g_gfpgan'} <= set(x8.arm)
df = rm[rm.data == 'DARK FACE']; assert {'LL_GRV_gfpgan', 'LL_E2', 'LL_VP1'} <= set(df.arm) and not df.arm.str.contains('P4_').any() and 'E2P3e_gfpgan' not in set(df.arm)
d450 = rm[rm.data == 'DARK FACE (450 images)']; assert {'E2P3e_gfpgan', 'LL_E2GRV_gfpgan'} <= set(d450.arm) and (d450.n_images == 450).all()
rc = pd.read_csv(OUTF / 'real_comparisons.csv'); assert rc.p_holm.isna().all() and 'real-desc' in set(rc.family)
rg = pd.read_csv(OUTF / 'real_G_descriptive.csv'); assert {'G1', 'G5'} <= set(rg.table)
h6 = pd.read_csv(OUTF / 'H6_with_P4.csv'); assert len(h6) == 9 and (h6.n_cells == 14 * 5).all(), h6
s = (OUTF / 'SUMMARY.txt').read_text(); assert 'HYPOTHESES G1-G5' in s and 'H6 verdict' in s and 'Real data AP50' in s
man = json.loads((OUTF / 'run_manifest.json').read_text()); assert man['check_max_diff'] <= 1e-9 and man['n_boot'] == 100
before = {p.name: p.read_bytes() for p in OUTF.iterdir() if p.suffix == '.csv'}
# 4) second run: every condition from the cache, identical tables
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    run()
log = buf.getvalue()
assert log.count('(from cache)') == 14 * 2 + 4, log.count('(from cache)')
after = {p.name: p.read_bytes() for p in OUTF.iterdir() if p.suffix == '.csv'}
assert before == after, [k for k in before if before[k] != after.get(k)]
print('DRY RUN 16c OK')
