"""Dry run of notebook 19a: the notebook's own code cells with fake Drive folders, CPU instead of the L4,
fake WIDER train/val images (white squares = faces on noise) and stub detectors that find bright squares
(plus fixed weak background boxes). The 18a shards are built with the real e2data code. Checks: the
check against a notebook-12 log line, training data, three trained gates, val thresholds (>= 90% of faces
selected), the frozen file, and the 'already finished' rerun path."""
import json, re, shutil, sys, types, zipfile
from pathlib import Path
import numpy as np, pandas as pd, cv2
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'src'), str(REPO)]
import torch
from tests.test_pipeline import StubRestorer
from frcd import colab, datasets, detectors, e2data, pipeline, runlog, study, wider_official
from frcd.restore import FFHQ_TEMPLATE_512

ROOT = Path('/tmp/dryrun19a'); shutil.rmtree(ROOT, ignore_errors=True)
DRV = ROOT / 'drive'
rng = np.random.default_rng(0)


def fake_image(h, w, n_faces):
    img = (rng.random((h, w, 3)) * 90).astype(np.uint8)
    boxes = []
    for _ in range(n_faces):
        s = int(rng.integers(16, 40)); x = int(rng.integers(0, w - s)); y = int(rng.integers(0, h - s))
        img[y:y + s, x:x + s] = 235
        boxes.append((x, y, s, s))
    return img, boxes


def write_wider(root, split, n, prefix):
    lines, recs = [], []
    for k in range(n):
        rel = f'0--x/{prefix}{k:04d}.jpg'
        img, boxes = fake_image(160, 200, int(rng.integers(0, 4)))
        (root / f'WIDER_{split}/images/0--x').mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / f'WIDER_{split}/images' / rel), img, [cv2.IMWRITE_JPEG_QUALITY, 98])
        lines += [rel, str(len(boxes))] + [f'{x} {y} {s} {s} 0 0 0 0 0 0' for x, y, s, _ in boxes]
        if not boxes:
            lines.append('0 0 0 0 0 0 0 0 0 0')
    (root / 'wider_face_split').mkdir(parents=True, exist_ok=True)
    (root / f'wider_face_split/wider_face_{split}_bbx_gt.txt').write_text('\n'.join(lines) + '\n')


N_TRAIN = 300
WT = ROOT / 'wider'; write_wider(WT, 'train', N_TRAIN, 't'); write_wider(WT, 'val', 800, 'v')
(DRV / 'datasets/wider_face').mkdir(parents=True)
with zipfile.ZipFile(DRV / 'datasets/wider_face/wider_face_split.zip', 'w') as z:
    z.write(WT / 'wider_face_split/wider_face_train_bbx_gt.txt', 'wider_face_split/wider_face_train_bbx_gt.txt')
trecs = datasets.load_wider_annotations(WT / 'wider_face_split/wider_face_train_bbx_gt.txt')
A = e2data.assignment(trecs); S = DRV / 'datasets' / e2data.TAG; S.mkdir(parents=True)
for k in range(e2data.n_shards(len(A))):
    part = A.iloc[k * e2data.SHARD_SIZE:(k + 1) * e2data.SHARD_SIZE]
    e2data.write_shard([e2data.process_one((r.image_id, r.file, r.cond, str(WT / 'WIDER_train/images')))
                        for r in part.itertuples()], S / e2data.shard_name(k))
A.to_csv(S / 'manifest.csv', index=False)
vrecs = datasets.load_wider_annotations(WT / 'wider_face_split/wider_face_val_bbx_gt.txt')
vids_all = [r['image_id'] for r in vrecs]
(DRV / 'outputs/manifests').mkdir(parents=True)
pd.DataFrame({'image_id': vids_all, 'split': ['val'] * 200 + ['test'] * 600}).to_csv(
    DRV / 'outputs/manifests/wider_subset_v2.csv', index=False)

colab.drive_dirs = lambda: {k: DRV / k for k in ('datasets', 'outputs', 'weights', 'logs')}
def fake_extract(archive, name):
    t = ROOT / 'local' / name; t.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(archive).extractall(t); return t
colab.extract_local = fake_extract
colab.wider_local = lambda: {'images': WT / 'WIDER_val/images', 'gt_txt': WT / 'wider_face_split/wider_face_val_bbx_gt.txt'}
colab.get_yolo5face = lambda: {}
datasets.apply_wider_keep = lambda r, g, s: {'kept_faces_matched': 1}
wider_official.download_gt = lambda d: d
wider_official.load_gt = lambda d: []


class SquareDet:
    """Finds bright squares (true faces in the fake images) + three fixed weak background boxes."""
    max_side = 1024
    def __init__(self, name, bias):
        self.name, self.bias, self.weights = name, bias, {'sha256': name}
    def detect(self, img, thr):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        n, lab, st, _ = cv2.connectedComponentsWithStats((g > 150).astype(np.uint8))
        H, W = g.shape
        boxes = [[x, y, x + w, y + h, min(0.99, 0.5 + self.bias)] for x, y, w, h, a in st[1:] if a >= 30]
        boxes += [[0.1 * W, 0.6 * H, 0.25 * W, 0.8 * H, 0.08 + self.bias / 3],
                  [0.6 * W, 0.1 * H, 0.75 * W, 0.3 * H, 0.2], [0.4 * W, 0.4 * H, 0.5 * W, 0.55 * H, 0.04]]
        d = np.array(boxes, float).reshape(-1, 5); d = d[d[:, 4] >= thr]
        k = np.stack([(FFHQ_TEMPLATE_512 / 512.0) * [b[2] - b[0], b[3] - b[1]] + [b[0], b[1]] for b in d]) if len(d) else np.zeros((0, 5, 2))
        return d, k
BIAS = {'retinaface_r50': 0.1, 'scrfd_10g': 0.05, 'yolo5face_m': 0.0}
detectors.build_detector = lambda n, w, use_gpu=True: SquareDet(n, BIAS[n])
_REAL_AVAIL = torch.cuda.is_available
torch.cuda.is_available = lambda: True
torch.cuda.get_device_name = lambda i=0: 'FAKE-L4'
gc = types.ModuleType('google.colab'); rt = types.ModuleType('google.colab.runtime')
gc.drive = types.SimpleNamespace(flush_and_unmount=lambda: print('[drive.flush_and_unmount called]'))
UN = []; rt.unassign = lambda: UN.append(1); gc.runtime = rt
sys.modules.setdefault('google', types.ModuleType('google')); sys.modules['google.colab'] = gc; sys.modules['google.colab.runtime'] = rt

# notebook 12 log line (P3 arm, so candidates + blur are logged) for the check
dets12 = {n: SquareDet(n, b) for n, b in BIAS.items()}
VIDS = sorted(vids_all[:200]); i0 = VIDS[0]
f0 = next(r['file'] for r in vrecs if r['image_id'] == i0)
o = pipeline.run_image(cv2.imread(str(WT / 'WIDER_val/images' / f0)), 's4_blur', i0, dets12,
                       {'gfpgan': StubRestorer()}, arms=('P1', 'P3_gfpgan'))
runlog.append(DRV / 'outputs/study_v1/wider_val/s4_blur/shard0of1.jsonl', study.record(o, i0))
T0 = sorted(vids_all[200:])[0]                       # the check now uses a test image (notebook 12's L4 run)
fT = next(r['file'] for r in vrecs if r['image_id'] == T0)
o = pipeline.run_image(cv2.imread(str(WT / 'WIDER_val/images' / fT)), 's4_blur', T0, dets12,
                       {'gfpgan': StubRestorer()}, arms=('P1', 'P3_gfpgan'))
runlog.append(DRV / 'outputs/study_v1/wider_test/s4_blur/shard0of1.jsonl', study.record(o, T0))

nb = json.load(open(REPO / 'notebooks/19a_e3_gate.ipynb'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'][2:]
import os; os.chdir(REPO)
def run():
    g = {'display': lambda d: print(d.to_string())}
    for k, src in enumerate(cells):
        src = '\n'.join(l for l in src.splitlines() if not l.strip().startswith('!'))
        src = (src.replace('== 12880', f'== {N_TRAIN}').replace("device='cuda'", "device='cpu'")
                  .replace(">= 1000 and s['background'] >= 1000", ">= 20 and s['background'] >= 20"))
        torch.cuda.is_available = (lambda: True) if k <= 1 else _REAL_AVAIL   # only the GPU assert sees a GPU
        exec(compile(src, f'cell{k}', 'exec'), g)
    return g
g = run()
OUT = DRV / 'outputs/e3_v1'
fz = json.loads((OUT / 'e3_gate_v1.json').read_text())
assert set(fz['gates']) == {'retinaface_r50', 'scrfd_10g', 'yolo5face_m'}
for n, x in fz['gates'].items():
    assert x['val_face_selected'] >= 0.9 and 0 <= x['threshold'] <= 1 and len(x['loss']) == 10, (n, x)
    assert (OUT / x['weights']).exists() and detectors.sha256_file(OUT / x['weights']) == x['sha256']
    print(n, {k: x[k] for k in ('threshold', 'val_face_selected', 'val_bg_selected', 'val_auc', 'n_train', 'n_train_face')})
tr = pd.read_csv(OUT / 'train_candidates_scrfd_10g.csv.gz'); va = pd.read_csv(OUT / 'val_candidates.csv.gz')
assert set(tr.label) <= {-1, 0, 1} and (tr.label == 1).sum() > 0 and tr.image_id.nunique() <= N_TRAIN
assert set(va.cond) == set(__import__('frcd.degrade', fromlist=['x']).CONDITIONS) and va.image_id.nunique() <= 200
# the frozen gate reloads and gives the logged val probabilities
from frcd import gate
ck = torch.load(OUT / 'gate_retinaface_r50.pt', weights_only=False)
G = gate.Gate(ck, fz['gates']['retinaface_r50']['threshold'])
v = va[(va.det == 'retinaface_r50') & (va.cond == 's2_none')].head(20)
for i, grp in v.groupby('image_id'):
    img = cv2.imread(str(WT / 'WIDER_val/images' / next(r['file'] for r in vrecs if r['image_id'] == i)))
    from frcd import degrade as D
    lr, _ = D.degrade(img, 's2_none', i); p1 = cv2.resize(lr, (lr.shape[1] * 2, lr.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
    cd, cr, ft = gate.image_inputs(SquareDet('retinaface_r50', 0.1), p1)
    assert np.allclose(G.prob(cr, ft)[grp.cand.to_numpy()], grp.p_gate.to_numpy(), atol=1e-5)
g2 = run()                                          # rerun: already frozen, nothing recomputed
assert g2['DONE'] and len(UN) == 2
print('DRY RUN 19a OK')
