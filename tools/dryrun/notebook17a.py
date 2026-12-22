"""Dry run of notebook 17a: its own code cells on a local copy of the REAL result tables
(folder with outputs/analysis_v1/..., given as the first argument). Also checked: a changed number and a missing
file stop it before anything is written; a rerun over existing output works."""
import json, shutil, sys, types
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(REPO / 'src')]
import pandas as pd
from frcd import colab
SRC_ = Path(sys.argv[1]); ROOT = Path('/tmp/dryrun17a/drive'); shutil.rmtree(ROOT.parent, ignore_errors=True)
shutil.copytree(SRC_ / 'outputs' / 'analysis_v1', ROOT / 'outputs' / 'analysis_v1')
colab.drive_dirs = lambda: {k: ROOT / k for k in ('datasets', 'outputs', 'weights', 'logs')}
FL = []
gc = types.ModuleType('google.colab'); gc.drive = types.SimpleNamespace(flush_and_unmount=lambda: FL.append(1))
sys.modules.setdefault('google', types.ModuleType('google')); sys.modules['google.colab'] = gc
import IPython.display as ID
SHOWN = []
ID.display = lambda x: (SHOWN.append(x), x.to_html() if hasattr(x, 'to_html') else None)
nb = json.load(open(REPO / 'notebooks/17a_paper_figures.ipynb'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'][1:]
import os; os.chdir(REPO)
def run():
    g = {'__name__': '__main__'}
    for k, s in enumerate(cells):
        exec(compile('\n'.join(l for l in s.splitlines() if not l.startswith('!')), f'cell{k}', 'exec'), g)
    return g
f = ROOT / 'outputs/analysis_v1/final/testA_metrics.csv'; keep = f.read_text()
x = pd.read_csv(f); x.loc[(x.arm == 'VP1') & (x.det == 'scrfd_10g') & (x.cond == 's4_blur'), 'ap50'] += 1e-4; x.to_csv(f, index=False)
try:
    run(); raise RuntimeError('changed number accepted')
except AssertionError as e:
    assert 'differ from the checked values' in str(e), e
f.write_text(keep)
h = ROOT / 'outputs/analysis_v1/final/seeds_rule.csv'; h.rename(h.with_suffix('.x'))
try:
    run(); raise RuntimeError('missing file accepted')
except FileNotFoundError as e:
    assert 'seeds_rule.csv' in str(e)
h.with_suffix('.x').rename(h)
assert not (ROOT / 'outputs/paper_v1').exists()
g = run(); assert not g['changed'] and g['worst'] == 0 and len(FL) == 1
out = ROOT / 'outputs/paper_v1/17a'
assert len(list((out / 'figures').glob('*.pdf'))) == len(g['P'].FIGURES) == 9 and len(list((out / 'tables').glob('*.tex'))) == len(g['P'].TABLES) == 11
assert all(p.stat().st_size > 5000 for p in (out / 'figures').iterdir()) and (out.parent / 'paper_17a.zip').stat().st_size > 1e5
run(); assert len(FL) == 2
print('DRY RUN 17a OK')
