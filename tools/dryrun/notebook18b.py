"""Dry run of notebook 18b: the notebook's own cells with fake Drive folders (fake 18a shard from
fake WIDER images), CPU instead of the L4, and tiny training (--cpu --small appended to the command).
Runs PART='retinaface' then PART='yolo5face', then reruns retinaface to check the 'already finished' path."""
import json, re, shutil, subprocess, sys, zipfile
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'src')]
import torch
from frcd import colab, datasets, e2data

ROOT = Path('/tmp/dryrun18b'); shutil.rmtree(ROOT, ignore_errors=True)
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

nb = json.load(open(REPO / 'notebooks/18b_e2_train.ipynb'))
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


def run(part):
    g = {'__name__': '__main__'}
    import os; os.chdir(REPO)
    for i, c in enumerate(cells):
        if i == 0:
            c = c.replace("PART = 'retinaface'", f"PART = {part!r}").replace('BUDGET_H = 4.0', 'BUDGET_H = 0.01')
        c = c.replace('--work /content/e2', f'--work {ROOT}/work')
        exec(compile(convert(c, g), f'cell{i}', 'exec'), g)
    return g


g = run('retinaface'); assert 'FINISHED' in (g['OUT'] / 'STATUS.txt').read_text()
g = run('yolo5face');  assert 'FINISHED' in (g['OUT'] / 'STATUS.txt').read_text()
assert (DRV / 'outputs/e2_v1/run_retinaface/retinaface/retinaface_e2_last.pth').exists()
assert (DRV / 'outputs/e2_v1/run_yolo5face/yolo5face/train/weights/last.pt').exists()
g = run('retinaface'); assert g['DONE']
print('DRY RUN 18b OK')
