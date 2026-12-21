"""Dry run of notebook 16d (GRV latency) on CPU: fake WIDER images (bright squares = faces), stub detectors and
restorers, a randomly initialised gate saved like 19a's, the real frozen verify models, fake notebook-12 logs
for the P3 timings. Checks: the cells run, the gate timed outside the run gives the run's own probabilities,
every output file, and GRV = P3e + gate + verify per row."""
import hashlib, json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd, cv2
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'src'), str(REPO)]
import torch
from tests.test_pipeline import StubRestorer
from frcd import colab, datasets, degrade, detectors, gate, restore, wider_official, runlog
from frcd.restore import FFHQ_TEMPLATE_512

ROOT = Path('/tmp/dryrun16d'); shutil.rmtree(ROOT, ignore_errors=True)
DRV = ROOT / 'drive'; IM = ROOT / 'images'; IM.mkdir(parents=True)
rng = np.random.default_rng(0)
lines = []
for k in range(800):
    img = (rng.random((300, 400, 3)) * 90).astype(np.uint8)
    boxes = []
    for _ in range(int(rng.integers(1, 4))):
        s = int(rng.integers(30, 70)); x = int(rng.integers(0, 400 - s)); y = int(rng.integers(0, 300 - s))
        img[y:y + s, x:x + s] = 235; boxes.append((x, y, s))
    rel = f'0--x/v{k:04d}.jpg'; (IM / '0--x').mkdir(exist_ok=True); cv2.imwrite(str(IM / rel), img)
    lines += [rel, str(len(boxes))] + [f'{x} {y} {s} {s} 0 0 0 0 0 0' for x, y, s in boxes]
(ROOT / 'gt.txt').write_text('\n'.join(lines) + '\n')
recs = datasets.load_wider_annotations(ROOT / 'gt.txt')
ids = [r['image_id'] for r in recs]
(DRV / 'outputs/manifests').mkdir(parents=True)
pd.DataFrame({'image_id': ids, 'split': ['val'] * 200 + ['test'] * 600}).to_csv(DRV / 'outputs/manifests/wider_subset_v2.csv', index=False)
# gate files like 19a's
E3 = DRV / 'outputs/e3_v1'; E3.mkdir(parents=True)
torch.manual_seed(0)
fz = {'version': 1, 'gates': {}}
for n in ('retinaface_r50', 'scrfd_10g', 'yolo5face_m'):
    ck = {'state_dict': gate.make_net().state_dict(), 'mean': [3.0, 0.3, 1.0], 'std': [1.0, 0.2, 1.0]}
    torch.save(ck, E3 / f'gate_{n}.pt')
    fz['gates'][n] = {'weights': f'gate_{n}.pt', 'sha256': detectors.sha256_file(E3 / f'gate_{n}.pt'), 'threshold': 0.5}
(E3 / 'e3_gate_v1.json').write_text(json.dumps(fz)); FZF = ROOT / 'e3_gate_v1.json'; FZF.write_text(json.dumps(fz))
(DRV / 'outputs/grv_v1').mkdir(parents=True); shutil.copy(REPO / 'configs/frozen/grv_v1.json', DRV / 'outputs/grv_v1/grv_v1.json')


class SquareDet:
    max_side = 1024
    def __init__(self, bias): self.bias, self.weights = bias, {'sha256': 'stub'}
    def detect(self, img, thr):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        n, lab, st, _ = cv2.connectedComponentsWithStats((g > 150).astype(np.uint8))
        H, W = g.shape
        boxes = [[x, y, x + w, y + h, min(0.99, 0.5 + self.bias)] for x, y, w, h, a in st[1:] if a >= 30]
        boxes += [[0.1 * W, 0.6 * H, 0.25 * W, 0.8 * H, 0.08], [0.6 * W, 0.1 * H, 0.75 * W, 0.3 * H, 0.2]]
        d = np.array(boxes, float).reshape(-1, 5); d = d[d[:, 4] >= thr]
        k = np.stack([(FFHQ_TEMPLATE_512 / 512.0) * [b[2] - b[0], b[3] - b[1]] + [b[0], b[1]] for b in d]) if len(d) else np.zeros((0, 5, 2))
        return d, k
BIAS = {'retinaface_r50': 0.1, 'scrfd_10g': 0.05, 'yolo5face_m': 0.0}
colab.drive_dirs = lambda: {k: DRV / k for k in ('datasets', 'outputs', 'weights', 'logs')}
colab.wider_local = lambda: {'images': IM, 'gt_txt': ROOT / 'gt.txt'}
colab.get_yolo5face = lambda: {}
datasets.apply_wider_keep = lambda r, g, s: {'kept_faces_matched': 1}
wider_official.download_gt = lambda d: d
wider_official.load_gt = lambda d: []
detectors.build_detector = lambda n, w, use_gpu=True: SquareDet(BIAS[n])
restore.FaceRestorer = lambda name, w: StubRestorer()
_REAL = torch.cuda.is_available
torch.cuda.get_device_name = lambda i=0: 'stub GPU'
torch.cuda.synchronize = lambda: None
# notebook 12 logs (P3 timings) for the latency images
test = ids[200:]
for cond in degrade.CONDITIONS:
    p = DRV / 'outputs/study_v1/wider_test' / cond / 'shard0of1.jsonl'
    for i in test:
        ms = {'bicubic': 2.0, **{f'P1|{n}': 10.0 for n in BIAS}, **{f'P3_{r}|restore|{n}': 300.0 for r in ('gfpgan', 'codeformer_0.5') for n in BIAS},
              **{f'P3_{r}|{n}': 10.0 for r in ('gfpgan', 'codeformer_0.5') for n in BIAS}}
        runlog.append(p, {'image_id': i, 'ms': ms, 'dets': {}})
import os; os.chdir(REPO)
nb = json.load(open(REPO / 'notebooks/16d_grv_latency.ipynb'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'][2:]
g = {'display': print}
for k, src in enumerate(cells):
    src = '\n'.join(l for l in src.splitlines() if not l.strip().startswith('!'))
    src = (src.replace("Path('configs/frozen/e3_gate_v1.json')", f"Path({str(FZF)!r})").replace("device='cuda'", "device='cpu'")
              .replace('N_IMAGES = 40', 'N_IMAGES = 6').replace('AUTO_DISCONNECT = True', 'AUTO_DISCONNECT = False'))
    torch.cuda.is_available = (lambda: True) if k == 1 else _REAL
    exec(compile(src, f'cell{k}', 'exec'), g)
OUTF = DRV / 'outputs/analysis_v1/final'
assert g['status'] == 'finished'
L = pd.read_csv(OUTF / 'latency_rows.csv')
assert len(L) == 6 * 14 * 3 and L.gate_same_as_run.all() and L.P3_gfpgan.notna().all()
assert np.allclose(L.GRV_gfpgan, L.P1 + L.restore_gfpgan + L.redetect_gfpgan + L.gate + L.verify_gfpgan)
assert (L.n_restored <= L.n_cands).all() and (L.gate > 0).all() and (L['verify_codeformer_0.5'] > 0).all()
s = pd.read_csv(OUTF / 'latency_summary.csv'); assert {'P1', 'P3_gfpgan', 'GRV_gfpgan', 'gate'} <= set(s.columns) and len(s) == 3
assert 'GRV latency' in (OUTF / 'LATENCY.txt').read_text()
print('DRY RUN 16d OK')
