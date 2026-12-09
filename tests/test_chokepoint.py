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


def test_review_flags_order_and_save(tmp_path):
    from types import SimpleNamespace as NS

    r = NS(kind="person", n_from_eyes=1, n_suggested=1)
    assert cp.review_flags(r, np.array([[0, 100, 40, 160], [300, 300, 310, 315]])) == ["suggestion", "edge", "small"]
    assert cp.review_flags(NS(kind="empty", n_from_eyes=0, n_suggested=0), np.zeros((0, 4))) == []
    man = pd.DataFrame({"image": ["t_a.jpg", "t_b.jpg", "v_a.jpg", "v_b.jpg"],
                        "split": ["test", "test", "val", "val"], "unit": ["t", "t", "v", "v"]})
    order = cp.review_order(man, {"v_b.jpg": ["edge"], "t_b.jpg": ["small"]})
    assert order == ["v_b.jpg", "v_a.jpg", "t_b.jpg", "t_a.jpg"]
    p = tmp_path / "rev.csv"
    cp.save_review(p, {"v_a.jpg": "ok", "v_b.jpg": "fix", "t_a.jpg": ""})
    assert cp.load_review(p) == {"v_a.jpg": "ok", "v_b.jpg": "fix"}


def test_merge_reviewed(tmp_path):
    (tmp_path / "U1_0001.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    (tmp_path / "U1_0002.txt").write_text("0 0.2 0.2 0.1 0.1\n")
    man = pd.DataFrame({"image": ["U1_0001.jpg", "U1_0002.jpg", "U1_0003.jpg", "U2_0001.jpg"],
                        "unit": ["U1", "U1", "U1", "U2"]})
    dec = {"U1_0001.jpg": "ok", "U1_0002.jpg": "fix", "U1_0003.jpg": "fix", "U2_0001.jpg": "fix"}
    final, rep = cp.merge_reviewed(man, dec, tmp_path, {"U1_0002": "1 0.2 0.2 0.1 0.1\n"})
    assert final["U1_0001"].startswith("0 0.5") and final["U1_0002"].startswith("1 ")
    assert final["U1_0003"] == "" and rep["fix_now_empty"] == ["U1_0003"]
    assert rep["unit_without_export"] == ["U2_0001"] and rep["ok"] == 1


def test_agreement_sample_is_stratified_and_fixed():
    import pandas as pd
    man = pd.DataFrame({"image": [f"U{u}_{k}_{i:03d}.jpg" for u in range(2) for k in ("p", "e") for i in range(50 if k == "p" else 10)],
                        "unit": [f"U{u}" for u in range(2) for k in ("p", "e") for i in range(50 if k == "p" else 10)],
                        "kind": [("person" if k == "p" else "empty") for u in range(2) for k in ("p", "e") for i in range(50 if k == "p" else 10)]})
    s1, s2 = cp.agreement_sample(man), cp.agreement_sample(man)
    assert s1 == s2 and len(s1) == 12  # 5 person + 1 empty per unit
    assert sum(n.startswith("U0_e") for n in s1) == 1


def test_box_agreement_counts():
    w, h = 800, 600
    a = cp.to_yolo(np.array([[100, 100, 200, 220], [400, 100, 440, 150]]), [0, 1], w, h)
    b = cp.to_yolo(np.array([[105, 102, 203, 224], [600, 300, 650, 360]]), [0, 0], w, h)
    d, s = cp.box_agreement({"f1": a, "f2": ""}, {"f1": b}, w, h)
    assert s["frames"] == 2 and s["matched"] == 1 and s["boxes_first"] == 2 and s["boxes_second"] == 2
    assert abs(s["box_f1"] - 0.5) < 1e-9 and s["class_agreement_matched"] == 1.0
    assert abs(s["face_f1"] - 2 * 1 / (1 + 2)) < 1e-9
    assert s["mean_iou_matched"] > 0.85
