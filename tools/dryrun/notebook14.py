"""Dry run of notebook 14 (both parts) with stand-ins for Colab, Drive, GPU, models and the
DifFace repository (a fake official script that returns its input). Checks the glue code."""
import json, sys, types, shutil
from pathlib import Path
import numpy as np, pandas as pd, cv2
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'src'), str(REPO)]
from tests.test_pipeline import StubDet, StubRestorer
import torch
from frcd import colab, detectors, restore, datasets, wider_official
import frcd.difface as DF

ROOT = Path('/tmp/dryrun14/drive'); shutil.rmtree(ROOT, ignore_errors=True)
IMG = ROOT / 'images'; (ROOT / 'outputs' / 'manifests').mkdir(parents=True)
rng = np.random.default_rng(0)
ids = [f'img{k:03d}' for k in range(800)]
recs = []
for k, i in enumerate(ids):
    rel = f'0--x/{i}.jpg'
    (IMG / '0--x').mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(IMG / rel), (rng.random((96, 128, 3)) * 255).astype(np.uint8))
    recs.append({'image_id': i, 'file': rel, 'boxes': np.array([[20., 20, 50, 50]]), 'ignore': np.array([False])})
pd.DataFrame({'image_id': ids, 'split': ['val'] * 200 + ['test'] * 600}).to_csv(
    ROOT / 'outputs' / 'manifests' / 'wider_subset_v2.csv', index=False)

FAKE = Path('/tmp/dryrun14/DifFace'); shutil.rmtree(FAKE, ignore_errors=True)
(FAKE / 'testdata' / 'cropped_faces').mkdir(parents=True)
cv2.imwrite(str(FAKE / 'testdata' / 'cropped_faces' / '0001.png'), (rng.random((512, 512, 3)) * 255).astype(np.uint8))
(FAKE / 'inference_difface.py').write_text(
    "import sys, shutil, pathlib\n"
    "a = sys.argv; i, o = a[a.index('-i') + 1], a[a.index('-o') + 1]\n"
    "d = pathlib.Path(o) / 'restored_faces'; d.mkdir(parents=True)\n"
    "[shutil.copy(p, d / p.name) for p in pathlib.Path(i).glob('*.png')]\n")
(ROOT / 'weights').mkdir(parents=True)
for n in DF.DIFFACE_WEIGHTS:
    (ROOT / 'weights' / n).write_bytes(b'x')

class FakeDifFace:
    oracle_reuses_p3 = True
    def __init__(self, repo, wdir):
        self.weights = {n: str(ROOT / 'weights' / n) for n in DF.DIFFACE_WEIGHTS}; self.calls = 0
    def __call__(self, faces, w=0.5, seed='crops', **kw):
        self.calls += 1; self.crops = getattr(self, 'crops', 0) + len(faces)
        return [f.copy() for f in faces]
    def close(self): self.closed = True

colab.drive_dirs = lambda: {'datasets': ROOT / 'datasets', 'outputs': ROOT / 'outputs', 'weights': ROOT / 'weights'}
colab.wider_local = lambda: {'images': IMG, 'gt_txt': 'x'}
colab.get_yolo5face = lambda: {}
colab.get_difface = lambda: FAKE
DF.DifFaceRestorer = FakeDifFace
datasets.load_wider_annotations = lambda p: recs
datasets.apply_wider_keep = lambda r, g, s: {'kept_faces_matched': 1}
wider_official.download_gt = lambda d: d
wider_official.load_gt = lambda d: []
detectors.build_detector = lambda n, w, use_gpu=True: StubDet({'retinaface_r50': .9, 'scrfd_10g': .8, 'yolo5face_m': .7}[n])
restore.FaceRestorer = lambda n, w: StubRestorer()
restore.ZeroDCE = lambda w: (lambda im: im)
for f, v in dict(is_available=lambda: True, get_device_name=lambda i=0: 'FAKE', synchronize=lambda: None,
                 reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 1e9, empty_cache=lambda: None).items():
    setattr(torch.cuda, f, v)
gc = types.ModuleType('google.colab'); rt = types.ModuleType('google.colab.runtime')
gc.drive = types.SimpleNamespace(flush_and_unmount=lambda: print('[drive.flush_and_unmount called]'))
rt.unassign = lambda: None; gc.runtime = rt
sys.modules.setdefault('google', types.ModuleType('google')); sys.modules['google.colab'] = gc; sys.modules['google.colab.runtime'] = rt
import os; os.chdir(REPO)

nb = json.load(open(REPO / 'notebooks/14_extra_restorers.ipynb'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'][2:]
def run(extra):
    g = {'display': lambda d: print(d.to_string())}
    for k, src in enumerate(cells):
        src = '\n'.join(l for l in src.splitlines() if not l.strip().startswith('!'))
        exec(compile(src + ('\n' + extra if k == 0 else ''), f'cell{k}', 'exec'), g)
    return g
OUT = ROOT / 'outputs/study_v1'
g = run("PART = 'wsweep'")
assert g['status'] == 'finished' and int(g['prog'].done.sum()) == 600 * 7, g['prog']
r = json.loads(open(OUT / 'wider_test_wsweep/s4_lowlight/shard0of1.jsonl').readline())
assert {'P3_codeformer_0.2|scrfd_10g', 'LL_P3_codeformer_0.8|yolo5face_m', 'P1|retinaface_r50'} <= set(r['dets']), sorted(r['dets'])
print('wsweep ok:', len(r['dets']), 'keys per low-light record')
# notebook-12 logs for s4_blur (the speed check reads the candidate counts from them)
from frcd import runlog
L12 = OUT / 'wider_test' / 's4_blur'; L12.mkdir(parents=True)
for i in ids[200:]:
    runlog.append(L12 / 'shard0of2.jsonl', {'image_id': i, 'n_cands': {'retinaface_r50': 1, 'scrfd_10g': 1, 'yolo5face_m': 1}})
# an old line (before 10.7a) must be moved aside, not mixed in
old = OUT / 'wider_test_difface' / 's4_blur'; old.mkdir(parents=True)
runlog.append(old / 'shard0of1.jsonl', {'image_id': 'old', 'dets': {}})
# the guard: an estimate above MAX_HOURS stops before the real run
try:
    run("PART = 'difface'; MAX_HOURS = -1")
    raise AssertionError('guard did not stop')
except RuntimeError as e:
    assert 'STOPPED before the real run' in str(e), e
    print('guard ok:', str(e)[:60])
assert not (OUT / 'wider_test_difface' / 's4_blur' / 'shard0of1.jsonl').exists()
assert list(OUT.glob('wider_test_difface_before_10.7a_*'))
g = run("PART = 'difface'")
assert g['status'] == 'finished' and int(g['prog'].done.sum()) == 150, g['prog']
r = json.loads(open(OUT / 'wider_test_difface/s4_blur/shard0of1.jsonl').readline())
assert {'P3_difface|scrfd_10g', 'P3o_difface|retinaface_r50'} <= set(r['dets'])
sel = pd.read_csv(OUT / 'wider_test_difface/images.csv')
assert len(sel) == 150 and set(sel.image_id) <= set(ids[200:])
assert set(r['reused']) == {f'P3o_difface|{d}' for d in ('retinaface_r50', 'scrfd_10g', 'yolo5face_m')}
assert r['reused'] == r['oracle_n'], (r['reused'], r['oracle_n'])
assert g['MODELS']['difface'].crops == 1 + 1 + 3 + 3 * 150, g['MODELS']['difface'].crops   # check + warm-up + speed check + run (oracle reuses, no extra crops)
print('difface ok; restorer calls:', g['MODELS']['difface'].calls, '| closed:', getattr(g['MODELS']['difface'], 'closed', False))
print('DRY RUN 14 OK')
