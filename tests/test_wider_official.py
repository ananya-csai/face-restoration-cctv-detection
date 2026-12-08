"""Tests for the official-protocol WIDER FACE evaluator (wider_official.py).

The port was also checked against the original Pytorch_Retinaface
evaluation.py (Cython box overlaps compiled) on the real validation ground
truth with synthetic predictions: Easy/Medium/Hard AP matched to every printed
digit for two random seeds (see docs/evaluation_protocol.md). That check needs
the original code and the .mat files, so it is not part of this test suite; the
optional test at the bottom runs only when FRCD_WIDER_GT_DIR points to the .mat
files.
"""

import os

import numpy as np
import pytest

from frcd import evaluate, wider_official as wo


def _img(boxes_xywh, keep):
    return {"event": "0--Test", "name": "img", "boxes": np.array(boxes_xywh, float),
            "keep": {s: np.array(keep, dtype=np.int64) for s in wo.SETTINGS}}


def test_plus_one_iou_convention():
    # x1,y1,x2,y2 with +1 areas: identical boxes -> 1; half-shifted 10x10 boxes -> 1/3
    a = np.array([[0, 0, 9, 9]])
    b = np.array([[0, 0, 9, 9], [5, 0, 14, 9], [50, 50, 60, 60]])
    np.testing.assert_allclose(wo.bbox_overlaps(a, b), [[1.0, 50 / 150, 0.0]])


def test_duplicate_counts_as_false_positive():
    gt = [_img([[0, 0, 10, 10], [100, 100, 10, 10]], [0, 1])]
    preds = {"img": np.array([[0, 0, 10, 10, 0.9],      # face 1
                              [0, 0, 10, 10, 0.8],      # duplicate on face 1
                              [100, 100, 10, 10, 0.7]])}  # face 2
    ap = wo.evaluate_official(preds, gt, normalise=False)
    # recall 0.5 at precision 1, recall 1.0 at precision 2/3
    assert ap["hard"] == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)


def test_prediction_on_non_kept_face_is_dropped():
    gt = [_img([[0, 0, 10, 10], [100, 100, 10, 10]], [0])]   # only face 1 kept
    preds = {"img": np.array([[100, 100, 10, 10, 0.9],   # on face 2 -> dropped
                              [0, 0, 10, 10, 0.5]])}
    assert wo.evaluate_official(preds, gt, normalise=False)["easy"] == pytest.approx(1.0)


def test_unsorted_predictions_rejected():
    gt = [_img([[0, 0, 10, 10]], [0])]
    with pytest.raises(ValueError):
        wo.evaluate_official({"img": np.array([[0, 0, 10, 10, 0.2], [0, 0, 10, 10, 0.9]])}, gt)


def test_missing_image_counts_its_faces():
    gt = [_img([[0, 0, 10, 10]], [0]), dict(_img([[0, 0, 10, 10]], [0]), name="other")]
    preds = {"img": np.array([[0, 0, 10, 10, 0.9]])}
    # one of two kept faces can ever be found -> AP 0.5
    assert wo.evaluate_official(preds, gt, normalise=False)["medium"] == pytest.approx(0.5)


def test_to_official_format_truncates_and_sorts():
    d = np.array([[1.7, 2.2, 11.9, 12.5, 0.3], [0, 0, 5, 5, 0.9]])
    out = wo.to_official_format(d)
    np.testing.assert_allclose(out, [[0, 0, 5, 5, 0.9], [1, 2, 10, 10, 0.3]])


def test_no_fallback_differs_from_our_protocol():
    """Documents a known difference: the official code matches a prediction to its
    best face only; ours falls back to the best *unmatched* face."""
    a, b = [0, 0, 10, 10], [2, 0, 10, 10]                       # xywh, overlapping faces
    p1, p2 = [0, 0, 10, 10, 0.9], [0.5, 0, 10, 10, 0.8]
    official = wo.evaluate_official({"img": np.array([p1, p2])}, [_img([a, b], [0, 1])],
                                    normalise=False)["hard"]
    assert official == pytest.approx(0.5)                       # p2 is a false positive
    xyxy = lambda r: [r[0], r[1], r[0] + r[2], r[1] + r[3]]
    dets = np.array([xyxy(p1) + [0.9], xyxy(p2) + [0.8]])
    ours = evaluate.evaluate({"img": dets}, [{"image_id": "img", "boxes": [xyxy(a), xyxy(b)],
                                              "ignore": [False, False]}], bins=None)
    assert ours["all"]["ap"] == pytest.approx(1.0)              # p2 matches face b


GT_DIR = os.environ.get("FRCD_WIDER_GT_DIR")


@pytest.mark.skipif(not GT_DIR, reason="set FRCD_WIDER_GT_DIR to the .mat folder")
def test_real_ground_truth_counts():
    gt = wo.load_gt(GT_DIR)
    assert len(gt) == 3226
    assert sum(len(g["boxes"]) for g in gt) == 39708
    assert [sum(len(g["keep"][s]) for g in gt) for s in wo.SETTINGS] == [7211, 13319, 31958]
    perfect = {g["name"]: np.c_[g["boxes"], np.ones(len(g["boxes"]))] for g in gt}
    ap = wo.evaluate_official(perfect, gt)
    assert all(v > 0.99 for v in ap.values())
