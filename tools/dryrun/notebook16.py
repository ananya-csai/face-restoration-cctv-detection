"""Dry run of notebook 16 (validation analysis): first notebook 12's cells make validation
logs with varied stand-in detectors/restorers (so H7 has real variation), then notebook 16's
cells run on them. Checks the glue code and that every output file is written."""
import json, sys, types, shutil, hashlib
from pathlib import Path
import numpy as np, pandas as pd, cv2
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'src'), str(REPO)]
import torch
from frcd import colab, detectors, restore, datasets, wider_official
from tests.test_pipeline import FFHQ_TEMPLATE_512

ROOT = Path('/tmp/dryrun16/drive'); shutil.rmtree(ROOT, ignore_errors=True)
IMG = ROOT / 'images'; (ROOT / 'outputs' / 'manifests').mkdir(parents=True)
rng = np.random.default_rng(0)
ids = [f'img{k:03d}' for k in range(800)]
recs = []
for k, i in enumerate(ids):
    rel = f'0--x/{i}.jpg'
    if k < 200:
        (IMG / '0--x').mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(IMG / rel), (rng.random((96, 128, 3)) * 255).astype(np.uint8))
    recs.append({'image_id': i, 'file': rel, 'boxes': np.array([[20., 20, 50, 50], [80, 10, 96, 30]]),
                 'ignore': np.array([False, k % 5 == 0])})
pd.DataFrame({'image_id': ids, 'split': ['val'] * 200 + ['test'] * 600}).to_csv(
    ROOT / 'outputs' / 'manifests' / 'wider_subset_v2.csv', index=False)

class VarDet:
    """Deterministic in the image content: one box near the true face, a few random ones."""
    max_side = 1024
    def __init__(self, k): self.k = k
    def detect(self, img, thr):
        h, w = img.shape[:2]
        r = np.random.default_rng(int(hashlib.md5(img.tobytes()).hexdigest()[:8], 16) + self.k)
        fx, fy = w / 128, h / 96
        face = np.array([20 * fx, 20 * fy, 50 * fx, 50 * fy]) + r.normal(0, 1.5 * fx, 4)
        boxes = [np.r_[face, r.uniform(.1, 1)]]
        for _ in range(r.integers(1, 5)):
            x, y = r.uniform(0, w * .8), r.uniform(0, h * .8); s = r.uniform(4, 20) * fx
            boxes.append([x, y, x + s, y + s, r.uniform(.02, .9)])
        b = np.array(boxes)
        k = np.stack([(FFHQ_TEMPLATE_512 / 512.0) * [bb[2] - bb[0], bb[3] - bb[1]] + bb[:2] for bb in b])
        keep = b[:, 4] >= thr
        return b[keep], k[keep]

class NoisyRestorer:
    def __call__(self, faces, w=0.5, **kw):
        out = []
        for f in faces:
            r = np.random.default_rng(int(f.sum()) % 2**31)
            out.append(np.clip(f.astype(int) + r.integers(-30, 30, f.shape), 0, 255).astype(np.uint8))
        return out

colab.drive_dirs = lambda: {'datasets': ROOT / 'datasets', 'outputs': ROOT / 'outputs', 'weights': ROOT / 'weights'}
colab.wider_local = lambda: {'images': IMG, 'gt_txt': 'x'}
colab.extract_local = lambda a, n: ROOT / 'split'
colab.get_yolo5face = lambda: {}
datasets.load_wider_annotations = lambda p: recs
datasets.apply_wider_keep = lambda r, g, s: {'kept_faces_matched': 1}
wider_official.download_gt = lambda d: d
wider_official.load_gt = lambda d: []
detectors.build_detector = lambda n, w, use_gpu=True: VarDet({'retinaface_r50': 1, 'scrfd_10g': 2, 'yolo5face_m': 3}[n])
class ESR:
    def __init__(self, s, w): self.s, self.half = s, True
    def __call__(self, lr): return cv2.resize(lr, (lr.shape[1] * self.s, lr.shape[0] * self.s))
restore.RealESRGAN = ESR
restore.FaceRestorer = lambda n, w: NoisyRestorer()
restore.ZeroDCE = lambda w: (lambda im: cv2.add(im, 20))
for f, v in dict(is_available=lambda: True, get_device_name=lambda i=0: 'FAKE', synchronize=lambda: None,
                 reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 1e9, empty_cache=lambda: None).items():
    setattr(torch.cuda, f, v)
gc = types.ModuleType('google.colab'); rt = types.ModuleType('google.colab.runtime')
gc.drive = types.SimpleNamespace(flush_and_unmount=lambda: print('[drive.flush_and_unmount called]'))
rt.unassign = lambda: None; gc.runtime = rt
sys.modules.setdefault('google', types.ModuleType('google')); sys.modules['google.colab'] = gc; sys.modules['google.colab.runtime'] = rt
import os; os.chdir(REPO)

def cells(nb, skip):
    nbj = json.load(open(REPO / 'notebooks' / nb))
    return [''.join(c['source']) for c in nbj['cells'] if c['cell_type'] == 'code'][skip:]
def run(srcs, g):
    for k, src in enumerate(srcs):
        src = '\n'.join(l for l in src.splitlines() if not l.strip().startswith('!'))
        exec(compile(src, f'cell{k}', 'exec'), g)
    return g

c12 = cells('12_main_wider.ipynb', 2); c12[0] += "\nSPLIT = 'val'"
g12 = run(c12, {'display': lambda d: None})
assert g12['status'] == 'finished'
print('validation logs made')
g = run(cells('16_analysis_val.ipynb', 2), {'display': lambda d: print(d.to_string())})
OUTA = ROOT / 'outputs/analysis_v1/val'
files = sorted(p.name for p in OUTA.iterdir())
assert files == ['h7_candidates_val.csv.gz', 'h7_rules_v1.json', 'h7_val_insample.csv', 'hallucination_val.csv',
                 'metrics_val.csv', 'operating_thresholds_v1.json'], files
m = pd.read_csv(OUTA / 'metrics_val.csv')
assert len(m) == 14 * 27 + 2 * 27, len(m)          # 9 arms x 3 detectors, plus LL_ arms on 2 low-light conditions
rules = json.load(open(OUTA / 'h7_rules_v1.json'))
assert len(rules['rules']) == 6 and all('logistic' in e for e in rules['rules'].values()), rules['rules'].keys()
h7 = pd.read_csv(OUTA / 'h7_val_insample.csv')
assert len(h7) == 14 * 3 * 2 and h7.filter(like='ap50_').notna().all().all()
print('DRY RUN 16 OK')
