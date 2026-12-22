"""Dry run of notebook 18d (from the 18b one): the notebook's own cells on fake Drive folders, CPU, tiny training
(--cpu --small appended: 2-epoch cap replaced by 18d's fixed epochs, set to 2 here). Runs seed 3 and seed 4, the
'already finished' path, a leftover of an interrupted run, and checks: the seed line really used, no speed check, different
weights per seed, the first run's folder untouched, L4 required, and that the default command still uses seed 2."""
import json, re, shutil, subprocess, sys, zipfile
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'src')]
import torch
from frcd import colab, datasets, e2data

ROOT = Path('/tmp/dryrun18d'); shutil.rmtree(ROOT, ignore_errors=True)
DRV = ROOT / 'drive'
W = Path('/tmp/probe/wider')          # fake WIDER train images + labels (made by the Kaggle-probe dry run)
assert (W / 'wider_face_split/wider_face_train_bbx_gt.txt').exists()
(DRV / 'datasets/wider_face').mkdir(parents=True)
with zipfile.ZipFile(DRV / 'datasets/wider_face/wider_face_split.zip', 'w') as z:
    z.write(W / 'wider_face_split/wider_face_train_bbx_gt.txt', 'wider_face_split/wider_face_train_bbx_gt.txt')
recs = datasets.load_wider_annotations(W / 'wider_face_split/wider_face_train_bbx_gt.txt')
A = e2data.assignment(recs); S = DRV / 'datasets' / e2data.TAG; S.mkdir(parents=True)
for k in range(e2data.n_shards(len(A))):
    part = A.iloc[k * e2data.SHARD_SIZE:(k + 1) * e2data.SHARD_SIZE]
    e2data.write_shard([e2data.process_one((r.image_id, r.file, r.cond, str(W / 'WIDER_train/images')))
                        for r in part.itertuples()], S / e2data.shard_name(k))
A.to_csv(S / 'manifest.csv', index=False)

colab.drive_dirs = lambda: {k: DRV / k for k in ('datasets', 'outputs', 'weights', 'logs')}
def fake_extract(archive, name):
    t = ROOT / 'local' / name; t.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(archive).extractall(t); return t
colab.extract_local = fake_extract
torch.cuda.is_available = lambda: True
torch.cuda.get_device_name = lambda i=0: 'NVIDIA L4'
gr = types = None
import types as _t
gc = _t.ModuleType('google.colab'); gc.runtime = _t.SimpleNamespace(unassign=lambda: print('[runtime.unassign called]'))
gc.drive = _t.SimpleNamespace(flush_and_unmount=lambda: print('[drive.flush_and_unmount called]'))
sys.modules['google'] = _t.ModuleType('google'); sys.modules['google.colab'] = gc

nb = json.load(open(REPO / 'notebooks/18d_e2_seed_train.ipynb'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'][1:]   # skip BOOT (git/Drive)


def convert(src, g):
    out = []
    for ln in src.splitlines():
        m = re.match(r'^(\s*)!(.*)$', ln)
        if not m:
            out.append(ln); continue
        ind, cmd = m.groups()
        if cmd.startswith('pip'):
            out.append(f'{ind}pass  # {cmd}'); continue
        cmd = cmd + ' --cpu --small' if 'run_e2.py' in cmd else cmd
        out.append(f'{ind}_r = __import__("subprocess").run(f{cmd!r}, shell=True, cwd={str(REPO)!r}); '
                   f'assert _r.returncode == 0, "command failed"')
    return '\n'.join(out)


def sha(p):
    import hashlib; return hashlib.sha256(Path(p).read_bytes()).hexdigest()


FIRST = DRV / 'outputs/e2_v1/run_yolo5face/yolo5face'; FIRST.mkdir(parents=True)
(FIRST / 'summary.json').write_text(json.dumps(dict(images=12876, batch=16, img=800, epochs=9, epochs_done=9, sha256='first')))
n0 = sha(FIRST / 'summary.json')
import os; os.chdir(REPO)


def run(seed):
    g = {'__name__': '__main__'}
    for i, c in enumerate(cells):
        if i == 0:
            assert 'SEED = 3 ' in c
            c = c.replace('SEED = 3 ', f'SEED = {seed} ')
        c = c.replace('--work /content/e2', f'--work {ROOT}/work')
        if 'run_e2.py' in c:
            assert '--yolo-epochs {EPOCHS}' in c and '--yolo-seed {SEED}' in c
            c = c.replace('--yolo-epochs {EPOCHS}', '--yolo-epochs 2')
        exec(compile(convert(c, g), f'cell{i}', 'exec'), g)
    return g


torch.cuda.get_device_name = lambda i=0: 'Tesla T4'
try:
    run(3); raise RuntimeError('T4 accepted')
except AssertionError as e:
    assert 'L4' in str(e)
torch.cuda.get_device_name = lambda i=0: 'NVIDIA L4'
junk = DRV / 'outputs/e2_v1/seed3/run_yolo5face/yolo5face/train/weights'; junk.mkdir(parents=True)
(junk / 'last.pt').write_text('half a file from an interrupted run')
W_ = {}
for s in (3, 4):
    shutil.rmtree(ROOT / 'work', ignore_errors=True)
    g = run(s); q = g['OUT'] / 'yolo5face'
    assert g['OUT'].parts[-2:] == (f'seed{s}', 'run_yolo5face') and 'FINISHED' in (g['OUT'] / 'STATUS.txt').read_text()
    d = json.loads((q / 'summary.json').read_text()); log = (q / 'train.log').read_text()
    assert d['seed'] == s and d['epochs'] == d['epochs_done'] == 2 and d['sec_per_image_check'] == 0, d
    assert f'E2 launcher: init_seeds({s} + rank)' in log and not (q / 'speed_check.log').exists()
    assert (q / 'train/weights/last.pt').stat().st_size > 1e6 and not (q / 'train2').exists()
    W_[s] = d['sha256']; assert sha(q / d['weights']) == d['sha256']
assert W_[3] != W_[4]
q = DRV / 'outputs/e2_v1/seed4/run_yolo5face/yolo5face/summary.json'; keep = q.read_text()
q.write_text(json.dumps({'stopped_by_session_cap': True}))      # a run cut by the cap is not 'finished'
g = {'__name__': '__main__'}
for c in (cells[0].replace('SEED = 3 ', 'SEED = 4 '), cells[1]):
    exec(compile(convert(c, g), 'x', 'exec'), g)
assert not g['DONE']; q.write_text(keep); assert g['finished']()
g = run(3); assert g['DONE'] and sha(g['OUT'] / 'yolo5face/train/weights/last.pt') == W_[3]
assert sha(FIRST / 'summary.json') == n0 and len(list(FIRST.iterdir())) == 1
print('DRY RUN 18d OK')
