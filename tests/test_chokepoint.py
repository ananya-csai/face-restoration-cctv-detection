import numpy as np
import pandas as pd

from frcd import chokepoint as cp

XML = """<!DOCTYPE GroundTruth>
<dataset name="P1E_S1_C1">
 <frame number="00000000"/>
 <frame number="00000001">
  <person id="0003">
   <leftEye x="100" y="200"/>
   <rightEye x="120" y="200"/>
  </person>
 </frame>
 <frame number="00000002">
  <person id="0003">
   <rightEye y="201" x="122"/>
   <leftEye x="102" y="201"/>
  </person>
 </frame>
 <frame number="00000003"/>
</dataset>
"""


def test_parse_gt_any_attribute_order(tmp_path):
    p = tmp_path / "g.xml"
    p.write_text(XML)
    gt = cp.parse_gt(p)
    assert sorted(gt) == ["00000001", "00000002"]
    assert gt["00000002"][0] == {"person": "0003", "le": (102.0, 201.0), "re": (122.0, 201.0)}
    assert cp.all_frame_numbers(p) == ["00000000", "00000001", "00000002", "00000003"]


def test_eyes_to_box_and_fit_rule_roundtrip():
    rule = {"W": 2.0, "H": 2.5, "DX": 0.1, "DY": 0.4}
    pairs = [((100, 200), (120, 200)), ((50, 60), (90, 64))]
    boxes = np.array([cp.eyes_to_box(le, re_, rule) for le, re_ in pairs])
    np.testing.assert_allclose(boxes[0], [110 + 2 - 20, 208 - 25, 110 + 2 + 20, 208 + 25])
    fitted = cp.fit_rule(pairs, boxes)
    for k in rule:
        assert abs(fitted[k] - rule[k]) < 1e-9


def test_passes_and_sampling():
    gt = {str(f).zfill(8): [{"person": "a", "le": (0, 0), "re": (1, 0)}] for f in range(100, 160)}
    gt |= {str(f).zfill(8): [{"person": "b", "le": (0, 0), "re": (1, 0)}] for f in range(300, 303)}
    ps = cp.passes(gt)
    assert [p["person"] for p in ps] == ["a", "b"]
    picks = cp.sample_frames(gt, per_pass=10)
    assert len(picks) == 10                      # pass b is too short (3 < 5 frames)
    assert picks[0][0] == "00000100" and picks[-1][0] == "00000159"


def test_empty_frames_keep_distance():
    gt = {"00000500": [{"person": "a", "le": (0, 0), "re": (1, 0)}]}
    nums = [str(i).zfill(8) for i in range(1000)]
    e = cp.empty_frames(nums, gt, n=20, margin=60)
    assert len(e) == 20 and all(abs(int(f) - 500) >= 60 for f in e)


def test_yolo_roundtrip_and_reviewed(tmp_path):
    boxes = np.array([[10, 20, 50, 80], [700, 500, 900, 700]], float)   # 2nd is clipped
    txt = cp.to_yolo(boxes, [0, 1], 800, 600)
    b, c = cp.from_yolo(txt, 800, 600)
    np.testing.assert_allclose(b[0], boxes[0], atol=1e-3)
    np.testing.assert_allclose(b[1], [700, 500, 800, 600], atol=1e-3)
    assert c.tolist() == [0, 1]
    (tmp_path / "x_1.txt").write_text(txt)
    man = pd.DataFrame({"image": ["x_1.jpg", "x_2.jpg"]})
    recs = cp.load_reviewed(tmp_path, man)
    assert recs[0]["ignore"].tolist() == [False, True] and len(recs[1]["boxes"]) == 0
