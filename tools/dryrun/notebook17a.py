"""Dry run of notebook 17a: its own code cells on a local copy of the REAL result files (folder with outputs/, first argument).

Logs: only the ChokePoint x8 logs are small enough to be copied here. They stand in for the two other sizes, split into the same
tags as the real logs of those sizes (main without gate, gate run, fine-tuned run, off-the-shelf run), so all three merge paths must
give exactly 16c's x8 rows. The curve code reads the x8 logs in place of the test-A and DARK FACE logs. Labels: files in the real formats with
the real number of faces per image. The reference rows of the two other sizes and of the second training run are set to match.
Also checked: a changed number and a missing file stop the notebook before anything is written; a broken log makes only its own part fail and
the STATUS says so; a rerun works."""
import contextlib, io, json, os, shutil, sys, types, zipfile
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(REPO / 'src')]
import numpy as np, pandas as pd
from frcd import colab, datasets, paperfigs as P, paperlogs as L, seeds, study, wider_official
SRC_ = Path(sys.argv[1]) / 'outputs'; ROOT = Path('/tmp/dryrun17a/drive'); shutil.rmtree(ROOT.parent, ignore_errors=True)
OUT_ = ROOT / 'outputs'
for d in ('analysis_v1', 'manifests', 'e3_v1', 'e2_v1', 'chokepoint_annot'):
    shutil.copytree(SRC_ / d, OUT_ / d)
colab.drive_dirs = lambda: {k: ROOT / k for k in ('datasets', 'outputs', 'weights', 'logs')}
FL = []
gc = types.ModuleType('google.colab'); gc.drive = types.SimpleNamespace(flush_and_unmount=lambda: FL.append(1))
sys.modules.setdefault('google', types.ModuleType('google')); sys.modules['google.colab'] = gc
import IPython.display as ID
ID.display = lambda x: x.to_html() if hasattr(x, 'to_html') else None
nb = json.load(open(REPO / 'notebooks/17a_paper_figures.ipynb'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'][1:]
os.chdir(REPO)

# ---- logs of the three sizes, all from the real x8 logs
X8 = 'real_down8_s4'; OUTD = OUT_ / 'study_v1'
main = list(study.read_condition(SRC_ / 'study_v1', 'chokepoint_test_x8', X8).values()); e2 = study.read_condition(SRC_ / 'study_v1', 'chokepoint_test_x8_e2', X8)
assert len(main) == len(e2) == 503
def save(tag, recs, chunks=2):
    p = OUTD / tag / X8; p.mkdir(parents=True, exist_ok=True)
    k = len(recs) // chunks + 1
    for j in range(chunks):
        with open(p / f'shard0of1_c{j}.jsonl', 'w') as f:
            f.writelines(json.dumps(r) + '\n' for r in recs[j * k:(j + 1) * k])
arm = lambda k: k.split('|')[0]
def sub(r, keep, gate=True):
    q = {**r, 'dets': {k: v for k, v in r['dets'].items() if keep(arm(k))}}
    return q if gate else {**q, 'gate_p': {}}
is_e, is_4 = (lambda a: a.startswith('P3e')), (lambda a: a.startswith('P4'))
save('chokepoint_test_x8', main); save('chokepoint_test_x8_e2', list(e2.values()))
save('chokepoint_test', [sub(r, lambda a: not is_e(a) and not is_4(a), False) for r in main])
save('chokepoint_test_x4', [sub(r, lambda a: not is_e(a), False) for r in main])
save('chokepoint_test_p4', [sub(r, is_4, False) for r in main])
save('chokepoint_test_e2', [sub(r, lambda a: a == 'P1', False) for r in e2.values()])
both = []
for r in main:
    q, z = sub(r, lambda a: a == 'P1' or is_e(a)), e2[r['image_id']]
    both.append({**q, **{k: {**q[k], **z[k]} for k in ('dets', 'cands', 'gate_p', 'cand_blur')}})
save('chokepoint_test_grv', both)
save('chokepoint_test_e2s3', [{**r, 'dets': {'P1|yolo5face_m_e2s3': r['dets']['P1|yolo5face_m_e2']}} for r in e2.values()])
REAL_CHOKE, REAL_TAGS = L.CHOKE, dict(seeds.REAL)
L.CHOKE = tuple((n, X8, t) for n, _, t in REAL_CHOKE)
F = OUT_ / 'analysis_v1' / 'final'
for f in ('real_comparisons', 'real_hallucination', 'real_G_descriptive', 'seeds_real'):
    t = pd.read_csv(F / f'{f}.csv')
    if f == 'seeds_real':                                      # run 2 := run 1
        t = pd.concat([t[~((t.pipeline == 'E2 seed 3') & (t.data == 'ChokePoint x8'))], t[(t.pipeline == 'E2 seed 2') & (t.data == 'ChokePoint x8')].assign(pipeline='E2 seed 3')])
    x = t[t.data == 'ChokePoint x8']
    pd.concat([t[~t.data.isin(['ChokePoint s2', 'ChokePoint x4'])], x.assign(data='ChokePoint s2'), x.assign(data='ChokePoint x4')], ignore_index=True).to_csv(F / f'{f}.csv', index=False)
th = json.loads((F / 'seeds_thresholds.json').read_text()); th['taus']['E2 seed 3'] = th['taus']['E2 seed 2']; (F / 'seeds_thresholds.json').write_text(json.dumps(th))

# ---- labels in the real formats, real number of faces per image
sub_w = pd.read_csv(OUT_ / 'manifests/wider_subset_v2.csv'); sub_d = pd.read_csv(OUT_ / 'manifests/darkface_subset_v1.csv')
rng = np.random.default_rng(0)
def boxes(n, med):
    h = med * np.exp(rng.normal(0, .5, n)); x, y = rng.uniform(0, 500, n), rng.uniform(0, 500, n)
    return np.c_[x, y, x + .8 * h, y + h]
RECS = [{'image_id': r.image_id, 'boxes': np.r_[boxes(r.n_faces, r.median_h), boxes(2, 5)], 'ignore': np.r_[np.zeros(r.n_faces, bool), [True, True]]} for r in sub_w.itertuples()]
datasets.load_wider_annotations = lambda p: RECS
datasets.apply_wider_keep = lambda recs, gt, level: 'keep applied'
wider_official.load_gt = lambda p: None; wider_official.download_gt = lambda p: p
colab.extract_local = lambda archive, name, local_root=None: Path('/tmp')
z_ = ROOT / 'datasets/dark_face'; z_.mkdir(parents=True)
with zipfile.ZipFile(z_ / 'DarkFace_Train.zip', 'w') as z:
    for r in sub_d.itertuples():
        b = boxes(r.n_faces, r.median_h).round().astype(int)
        z.writestr(f'DarkFace_Train/label/{r.image_id.split("_", 1)[1]}.txt', '\n'.join([str(len(b))] + [' '.join(map(str, x)) for x in b]) + '\n')
        z.writestr(f'DarkFace_Train/image/{r.image_id.split("_", 1)[1]}.png', b'x')
curves_, records_ = L.curves, L.curve_records
def records(outd, m, g, cond, ids, gts, models):
    assert (m, g, cond, len(ids)) in (('wider_test', 'wider_test_grv', 's4_compound', 600), ('darkface_test', 'darkface_test_grv', 'real_lowlight_s2', 452))
    assert all(i in gts for i in ids)
    G_ = GLOB['GTS']['choke']
    return records_(outd, 'chokepoint_test', 'chokepoint_test_grv', X8, G_[1], G_[0], models)
def curves(rec, tab, taus):
    assert len(tab[tab.arm == 'P1']) == 3
    t = pd.read_csv(F / 'real_metrics.csv')
    return curves_(rec, t[t.data == 'ChokePoint x8'], taus)
L.curve_records, L.curves = records, curves

# ---- expected numbers of this copy (the ChokePoint rows were changed above)
real_compare = P.compare_numbers
CHOKE_NUM = lambda k: k.startswith('Cp')
P.compare_numbers = lambda N, exp: real_compare(types.SimpleNamespace(rows={k: v for k, v in N.rows.items() if not CHOKE_NUM(k)}), {k: v for k, v in exp.items() if not CHOKE_NUM(k)})
GLOB = {}
def run():
    global GLOB
    GLOB = g = {'__name__': '__main__'}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for k, s in enumerate(cells):
            exec(compile('\n'.join(l for l in s.splitlines() if not l.startswith('!')), f'cell{k}', 'exec'), g)
    g['PRINTED'] = buf.getvalue()
    return g

f = F / 'testA_metrics.csv'; keep = f.read_text()
x = pd.read_csv(f); x.loc[(x.arm == 'VP1') & (x.det == 'scrfd_10g') & (x.cond == 's4_blur'), 'ap50'] += 1e-4; x.to_csv(f, index=False)
try:
    run(); raise RuntimeError('changed number accepted')
except AssertionError as e:
    assert 'the AP50 table' in str(e) or 'differ from the checked values' in str(e), e
f.write_text(keep)
for h in (F / 'seeds_rule.csv', OUT_ / 'e3_v1/val_candidates.csv.gz', F / 'cache/testA_s4_noise.pkl'):
    h.rename(str(h) + '.x')
    try:
        run(); raise RuntimeError('missing file accepted')
    except FileNotFoundError as e:
        assert h.name in str(e), e
    Path(str(h) + '.x').rename(h)
assert not (OUT_ / 'paper_v1').exists()

g = run(); PS = g['PS']; print(g['PRINTED'])
assert not g['FAILED'] and not g['LEFT_OUT'] and not g['CHANGED'] and len(FL) == 1 and 'STATUS: 17a FINISHED' in g['PRINTED']
w = g['CTX']['walk']
for n in ('ChokePoint s2', 'ChokePoint x4'):                  # three merge paths, one result
    for i in (0, 1):
        a, b = w[n][i], w['ChokePoint x8'][i]
        num = a.select_dtypes('number').columns
        assert len(a) == len(b) and np.allclose(a[num].to_numpy(float), b[num].to_numpy(float), atol=1e-12, equal_nan=True), n
assert len(w['ChokePoint x8'][0]) == 103 and len(g['CTX']['walk_seeds']) == 9
out = OUT_ / 'paper_v1/17a'
assert len(list((out / 'figures').glob('*.pdf'))) == len(PS.FIGURES) and len(list((out / 'tables').glob('*.tex'))) == len(PS.TABLES)
assert all(p.stat().st_size > 5000 for p in (out / 'figures').iterdir()) and (out.parent / 'paper_17a.zip').stat().st_size > 1e6

# a log that lost an image: only that part fails, and it is said
b = sorted((OUTD / 'chokepoint_test_grv' / X8).glob('*.jsonl'))[0]; t = b.read_text(); b.write_text('\n'.join(t.splitlines()[1:]) + '\n')
shutil.rmtree(out.parent)
with contextlib.redirect_stderr(io.StringIO()):
    g = run()
assert 'ChokePoint intervals over person walks' in g['FAILED'] and '1 of 503 images missing' in g['PRINTED'] and 'NOT COMPLETE' in g['PRINTED'] and 'tab_walk' in g['LEFT_OUT']
assert not (out / 'tables/tab_walk.tex').exists() and 'values' in [p.name for p in out.iterdir()] and (out / 'figures/fig_overview.pdf').exists()
s = (out / 'tables/tabx_invented.tex').read_text(); assert '54.3 &' in s and '54.3 [' not in s        # no frame-level interval is printed
b.write_text(t)
g = run(); assert not g['FAILED'] and len(FL) == 3
print('DRY RUN 17a OK')
