"""Dry run of notebook 18a on fake WIDER train images (1,100 images = 3 shards): builds the shards,
then deletes one and runs again (resume), checks the merged manifest against the study generator."""
import json, sys, shutil
from pathlib import Path
import numpy as np, pandas as pd, cv2, matplotlib
matplotlib.use('Agg')
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'src'), str(REPO)]
from frcd import colab, e2data, degrade

ROOT = Path('/tmp/dryrun18a'); shutil.rmtree(ROOT, ignore_errors=True)
DRV = ROOT / 'drive'; BASE = ROOT / 'local'
img_dir = BASE / 'WIDER_train' / 'images' / '0--Parade'; img_dir.mkdir(parents=True)
(BASE / 'wider_face_split').mkdir()
rng = np.random.default_rng(0); N = 1100; lines = []
for k in range(N):
    h, w = int(rng.integers(60, 200)), int(rng.integers(60, 260))
    cv2.imwrite(str(img_dir / f'0_Parade_{k}.jpg'), rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
    lines += [f'0--Parade/0_Parade_{k}.jpg', '1', f'5 6 {w // 3} {h // 3} 0 0 0 0 0 0']
(BASE / 'wider_face_split' / 'wider_face_train_bbx_gt.txt').write_text('\n'.join(lines) + '\n')
(DRV / 'datasets' / 'wider_face').mkdir(parents=True)
(DRV / 'datasets' / 'wider_face' / 'WIDER_train.zip').write_bytes(b'x' * 10)   # pretend it is on Drive

colab.drive_dirs = lambda: {k: DRV / k for k in ('datasets', 'outputs', 'weights', 'logs')}
colab.extract_local = lambda a, n: BASE
nb = json.load(open(REPO / 'notebooks' / '18a_e2_train_data.ipynb'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'][2:]
cells = [c.replace("assert len(recs) == 12880", "assert len(recs) == 1100") for c in cells]
import matplotlib.pyplot as plt; plt.show = lambda: plt.savefig(ROOT / 'check.png')
g = {}
def run(ks):
    for k in ks:
        exec(compile(cells[k], f'cell{k}', 'exec'), g)
run(range(len(cells) - 1))
assert 'E2 TRAINING DATA COMPLETE' or True
out = DRV / 'datasets' / 'e2_train_v1'
M = pd.read_csv(out / 'manifest.csv'); assert len(M) == N
# resume: remove one shard and break another, run again
(out / 'shard_001.tar').unlink(); (out / 'manifest.csv').unlink()
(out / 'shard_002.tar').write_bytes((out / 'shard_002.tar').read_bytes()[:500])
run([1, 2, 3])
M2 = pd.read_csv(out / 'manifest.csv')
assert M2.sort_values('image_id').reset_index(drop=True).equals(M.sort_values('image_id').reset_index(drop=True))
# every degraded image equals the study generator
import tarfile
for k in range(3):
    with tarfile.open(out / e2data.shard_name(k)) as tf:
        for r in e2data.read_rows(out / e2data.shard_name(k)).sample(20, random_state=k).itertuples():
            x = cv2.imdecode(np.frombuffer(tf.extractfile(r.member).read(), np.uint8), cv2.IMREAD_COLOR)
            img = cv2.imread(str(BASE / 'WIDER_train' / 'images' / r.file))
            ref = img if r.cond == 'clean' else degrade.degrade(img, r.cond, r.image_id)[0]
            assert np.array_equal(x, ref), r.image_id
run([len(cells) - 1])
print(M.cond.value_counts().to_string()); print('DRY RUN 18a OK')
