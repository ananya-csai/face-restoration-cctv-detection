"""The spawned DifFace worker must import DifFace's own `models` (a namespace folder) even when a
YOLO5Face-like repository with a regular `models` package is on sys.path (bug seen on Colab, 16 Dec)."""
import multiprocessing as mp
import sys
from pathlib import Path

import pytest

from frcd import difface


def _child(q, repo, extra):
    sys.path.insert(0, extra)
    try:
        difface.pin_repo_imports(repo)
        import models.unet as u
        import utils.util_common as c
        q.put((str(Path(u.__file__).parent), str(Path(c.__file__).parent)))
    except Exception as e:  # noqa: BLE001
        q.put(repr(e))


def _fake(tmp_path):
    repo = tmp_path / "DifFace"; (repo / "models").mkdir(parents=True); (repo / "utils").mkdir()
    (repo / "models" / "unet.py").write_text("X = 1\n")
    (repo / "utils" / "__init__.py").write_text(""); (repo / "utils" / "util_common.py").write_text("")
    yolo = tmp_path / "yolov5-face"; (yolo / "models").mkdir(parents=True); (yolo / "utils").mkdir()
    (yolo / "models" / "__init__.py").write_text(""); (yolo / "utils" / "__init__.py").write_text("")
    return repo, yolo


def test_without_pinning_the_bug_appears(tmp_path):
    repo, yolo = _fake(tmp_path)
    code = (f"import sys; sys.path[:0]=[{str(repo)!r}, {str(yolo)!r}]\n"
            "try:\n import models.unet; print('ok')\nexcept ModuleNotFoundError as e: print('bug', e)")
    import subprocess
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout
    assert out.startswith("bug")       # the Colab error, reproduced


def test_spawned_worker_imports_difface_models(tmp_path):
    repo, yolo = _fake(tmp_path)
    ctx = mp.get_context("spawn"); q = ctx.Queue()
    p = ctx.Process(target=_child, args=(q, str(repo), str(yolo))); p.start(); res = q.get(timeout=60); p.join()
    assert res == (str((repo / "models").resolve()), str((repo / "utils").resolve())), res


@pytest.mark.skipif(not Path("/tmp/DifFace/sampler.py").exists(), reason="DifFace clone not present")
def test_real_difface_sampler_imports_with_yolo_on_path(tmp_path):
    _, yolo = _fake(tmp_path)
    ctx = mp.get_context("spawn"); q = ctx.Queue()
    p = ctx.Process(target=_child_real, args=(q, "/tmp/DifFace", str(yolo))); p.start(); res = q.get(timeout=300); p.join()
    assert res == "ok", res


def _child_real(q, repo, extra):
    import os
    sys.path.insert(0, extra)
    try:
        difface.pin_repo_imports(repo); os.chdir(repo)
        from sampler import DifFaceSampler  # noqa: F401
        import models.unet, models.swinir, models.script_util  # noqa: F401
        assert Path(models.unet.__file__).parent == Path(repo).resolve() / "models"
        q.put("ok")
    except Exception:
        import traceback
        q.put(traceback.format_exc())
