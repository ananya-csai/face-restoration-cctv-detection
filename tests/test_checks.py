import numpy as np
from frcd.checks import similar


def test_small_shifts_pass_and_real_changes_fail():
    a = np.array([[10, 10, 50, 50, 0.9], [60, 60, 70, 70, 0.05]])
    ok, info = similar(a, a + [0.3, -0.2, 0.1, 0.4, -0.005])
    assert ok and info["unmatched"] == 0
    ok, _ = similar(a, np.array([[10, 10, 50, 50, 0.7]]))            # score changed a lot
    assert not ok
    ok, _ = similar(a, np.array([[30, 30, 70, 70, 0.9]]))            # box moved
    assert not ok
    ok, _ = similar(a, np.zeros((0, 5)))                             # box vanished
    assert not ok
    ok, _ = similar(np.array([[0, 0, 9, 9, 0.31]]), np.array([[0, 0, 9, 9, 0.295]]))   # around the floor
    assert ok
