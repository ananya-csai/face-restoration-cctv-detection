import numpy as np
import pandas as pd

from frcd import examples as X


def _t(rows):
    return pd.DataFrame([dict(image_id=i, camera=X.camera(i), x1=x, y1=0., x2=x + 10, y2=10., score_before=.1, score_after=s, gate_p=.01, score_grv=.0,
                              invented=s >= .2, invented_grv=g) for i, x, s, g in rows])


def test_camera_joins_the_two_walks():
    assert X.camera("P2E_S1_C3.1_00004383") == X.camera("P2E_S1_C3.2_00000001") == "C3" and X.camera("P1E_S1_C1_00000001") == "C1"


def test_order_most_frequent_spot_then_median_frame():
    a = "P1E_S1_C1_%08d"
    t = _t([(a % 1, 100., .9, False), (a % 2, 0., .3, False), (a % 3, 1., .5, False), (a % 4, 2., .9, False), (a % 5, 200., .1, False), (a % 6, 0., .5, True)])
    o = X.order_examples(t)
    assert o.iloc[0].image_id == a % 3 and o.iloc[0].spot_rank == 0 and o.iloc[0].frames == 4        # spot at x=0 fools 4 frames, median .5
    assert a % 5 not in set(o.image_id) and a % 6 not in set(o.image_id)                              # not invented / GRV fooled too
    assert o[o.spot_rank == 1].image_id.tolist() == [a % 1]


def test_square_region_stays_inside():
    r = X.square_region((0, 0, 20, 30), (600, 800), 2.0)
    assert r == (0, 0, 60, 60)
    r = X.square_region((780, 580, 800, 600), (600, 800), 3.0)
    assert r[2] == 800 and r[3] == 600 and abs((r[2] - r[0]) - 60) < 1e-9
    im = np.zeros((1200, 1600, 3), np.uint8); im[1080:1200, 1480:1600] = 255
    assert X.patch(im, (600, 800), r, 50).min() == 255


def test_face_order_ties_by_name():
    gt = {"b": (np.array([[0, 0, 5, 10.]]), [False]), "a": (np.array([[0, 0.1, 5, 10.1]]), [False]), "c": (np.array([[0, 0, 5, 30.]]), [False]),
          "d": (np.array([[0, 0, 5, 10.], [0, 0, 5, 9.]]), [False, False])}
    assert X.order_faces(gt, list(gt)).image_id.tolist() == ["a", "b", "c"]


def test_separate_and_corner():
    assert not X.separate((100, 100, 140, 150), (120, 120, 150, 160), (600, 800)) and X.separate((100, 100, 140, 150), (400, 100, 440, 150), (600, 800))
    assert X._corner(np.array([[0, 400, 100, 600.]]), (600, 800), 240)[0] > 400


def test_failures_and_lost_faces():
    t = pd.DataFrame({"image_id": list("abcde"), "score_grv": [.5, .9, .9, .4, .1], "invented_grv": [True, True, True, True, False]})
    assert X.order_failures(t, 3).image_id.tolist() == ["b", "c", "a"]
    f = [[0, 0, 10, 10], [50, 50, 60, 60], [80, 80, 90, 90]]
    m = {"i": {"dets": {f"P1s|{X.DET}": [[0, 0, 10, 10, .9], [50, 50, 60, 60, .2]], f"GRV_{X.RESTORER}|{X.DET}": [[0, 0, 10, 10, .2], [50, 50, 60, 60, .9]]}}}
    assert X.lost_faces(m, {"i": (np.array(f, float), np.array([False, False, True]))}, .5, .5) == {"faces": 2, "bicubic": 1, "grv": 1, "only_bicubic": 1, "only_grv": 1}
