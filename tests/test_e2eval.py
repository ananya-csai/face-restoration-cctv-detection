"""E2 detector loading (notebook 18c): the run summary must show every planned epoch finished and the
weights file must have the SHA-256 written in it; otherwise nothing is loaded."""
import json

import pytest

from frcd import detectors


def _run(tmp_path, part, info, payload=b"weights"):
    run = tmp_path / "e2_v1" / f"run_{part}" / part
    w = run / info["weights"]
    w.parent.mkdir(parents=True, exist_ok=True)
    w.write_bytes(payload)
    info.setdefault("sha256", detectors.sha256_file(w))
    (run / "summary.json").write_text(json.dumps(info))
    return tmp_path / "e2_v1"


def test_unfinished_run_is_refused(tmp_path):
    e2 = _run(tmp_path, "retinaface", {"epochs": 12, "epochs_done": 11, "weights": "retinaface_e2_last.pth"})
    with pytest.raises(ValueError, match="11 of 12 epochs"):
        detectors.build_e2_detector("retinaface_r50_e2", tmp_path / "weights", e2, use_gpu=False)


def test_changed_retinaface_weights_are_refused(tmp_path):
    e2 = _run(tmp_path, "retinaface", {"epochs": 12, "epochs_done": 12, "weights": "retinaface_e2_last.pth",
                                       "sha256": "0" * 64})
    with pytest.raises(ValueError, match="SHA-256"):
        detectors.build_e2_detector("retinaface_r50_e2", tmp_path / "weights", e2, use_gpu=False)


def test_changed_yolo5face_weights_are_refused(tmp_path):
    e2 = _run(tmp_path, "yolo5face", {"epochs": 9, "epochs_done": 9, "weights": "train/weights/last.pt",
                                      "sha256": "0" * 64})
    with pytest.raises(ValueError, match="SHA-256"):
        detectors.build_e2_detector("yolo5face_m_e2", tmp_path / "weights", e2, use_gpu=False,
                                    yolo5face_repo=tmp_path)


def test_unknown_name_is_refused(tmp_path):
    with pytest.raises(KeyError):
        detectors.build_e2_detector("scrfd_10g_e2", tmp_path, tmp_path, use_gpu=False)
