"""Execute notebook 12's code cells (settings, load, speed check, run) with stand-ins for
Colab, Drive, GPU and the real models. Checks the glue code, not the models."""
import json, sys, types, shutil
from pathlib import Path
import numpy as np, pandas as pd, cv2
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'src'), str(REPO)]
from tests.test_pipeline import StubDet, StubRestorer
import torch
from frcd import colab, detectors, restore, datasets, wider_official

ROOT = Path('/tmp/dryrun12/drive'); shutil.rmtree(ROOT, ignore_errors=True)
IMG = ROOT / 'images'; (ROOT / 'outputs' / 'manifests').mkdir(parents=True)
rng = np.random.default_rng(0)
ids = [f'img{k:03d}' for k in range(800)]
recs = []
for k, i in enumerate(ids):
    rel = f'0--x/{i}.jpg'
    if k < 200 or k in (200, 201):       # val images + 2 test images on disk
        (IMG / '0--x').mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(IMG / rel), (rng.random((96, 128, 3)) * 255).astype(np.uint8))
    recs.append({'image_id': i, 'file': rel, 'boxes': np.array([[20., 20, 50, 50]]), 'ignore': np.array([False])})
pd.DataFrame({'image_id': ids, 'split': ['val'] * 200 + ['test'] * 600}).to_csv(
    ROOT / 'outputs' / 'manifests' / 'wider_subset_v2.csv', index=False)

colab.drive_dirs = lambda: {'datasets': ROOT / 'datasets', 'outputs': ROOT / 'outputs', 'weights': ROOT / 'weights'}
colab.wider_local = lambda: {'images': IMG, 'gt_txt': 'x'}
colab.get_yolo5face = lambda: {}
datasets.load_wider_annotations = lambda p: recs
datasets.apply_wider_keep = lambda r, g, s: {'kept_faces_matched': 1}
wider_official.download_gt = lambda d: d
wider_official.load_gt = lambda d: []
detectors.build_detector = lambda n, w, use_gpu=True: StubDet({'retinaface_r50': .9, 'scrfd_10g': .8, 'yolo5face_m': .7}[n])
class ESR:
    def __init__(self, s, w): self.s, self.half = s, True
    def __call__(self, lr): return np.repeat(np.repeat(lr, self.s, 0), self.s, 1)
restore.RealESRGAN = ESR
restore.FaceRestorer = lambda n, w: StubRestorer()
restore.ZeroDCE = lambda w: (lambda im: im)
torch.cuda.is_available = lambda: True
torch.cuda.get_device_name = lambda i=0: 'FAKE-L4'
torch.cuda.synchronize = lambda: None
torch.cuda.reset_peak_memory_stats = lambda: None
torch.cuda.max_memory_allocated = lambda: 5e9
torch.cuda.empty_cache = lambda: None
gc = types.ModuleType('google.colab'); rt = types.ModuleType('google.colab.runtime')
gc.drive = types.SimpleNamespace(flush_and_unmount=lambda: print('[drive.flush_and_unmount called]'))
UNASSIGNED = []
rt.unassign = lambda: UNASSIGNED.append(1); gc.runtime = rt
sys.modules.setdefault('google', types.ModuleType('google')); sys.modules['google.colab'] = gc
sys.modules['google.colab.runtime'] = rt

nb = json.load(open(REPO / 'notebooks/12_main_wider.ipynb'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'][2:]   # skip BOOT, INSTALL
import os; os.chdir(REPO)
def run(overrides, label):
    g = {'display': lambda d: print(d.to_string())}
    for k, src in enumerate(cells):
        src = '\n'.join(l for l in src.splitlines() if not l.strip().startswith('!'))
        if k == 0:
            src += '\n' + overrides
        exec(compile(src, f'cell{k}', 'exec'), g)
    print(f'--- {label}: unassign called {len(UNASSIGNED)}x')
    return g

g = run("SPLIT = 'val'", 'val run')
assert int(g['prog'].done.sum()) == 200 * 14, g['prog']
assert g['status'] == 'finished'
r = json.loads(open(ROOT / 'outputs/study_v1/wider_val/s4_lowlight/shard0of1.jsonl').readline())
keys = set(r['dets'])
assert 'LL_P3g_codeformer_0.5|yolo5face_m' in keys and 'LL_P3o_codeformer_0.5|yolo5face_m' in keys and 'P3o_gfpgan|scrfd_10g' in keys, sorted(keys)[:5]
print('arms x detectors per low-light record:', len(keys), '| oracle counts:', list(r['oracle_n'].items())[:2])
info = json.loads(open(ROOT / 'outputs/study_v1/wider_val/run_info.jsonl').readline())
print('meta saved:', info['meta']['protocol'], info['meta']['realesrgan_fp16'], info['meta']['split'])
g = run("SPLIT = 'val'", 'val again (resume, nothing left)')
assert g['counts']['s2_none'] == 0
# test split with missing images must stop in the load cell with a clear message
try:
    run("SPLIT = 'test'", 'test with missing images')
except AssertionError as e:
    print('test split check stops as expected:', str(e)[:60])
# time limit
shutil.rmtree(ROOT / 'outputs/study_v1/wider_val')
g = run("SPLIT = 'val'\nHOURS = 0.00001", 'time limit')
print('status:', g['status'])
print('SIMULATION OK')
