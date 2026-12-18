import numpy as np
import pytest

from gesturecatcher.pose import P, Pose, classify_pose


def make_pose(left_wrist=(0.43, 0.6), right_wrist=(0.57, 0.6), visible=True) -> Pose:
    pts = np.zeros((33, 3))
    pts[P.NOSE] = (0.5, 0.2, 0)
    pts[P.LEFT_SHOULDER] = (0.45, 0.35, 0)
    pts[P.RIGHT_SHOULDER] = (0.55, 0.35, 0)
    pts[P.LEFT_WRIST] = (*left_wrist, 0)
    pts[P.RIGHT_WRIST] = (*right_wrist, 0)
    return Pose(pts, np.full(33, 1.0 if visible else 0.0))


def test_rest_pose_is_none():
    assert classify_pose(make_pose()) is None


def test_arms_up():
    assert classify_pose(make_pose((0.4, 0.1), (0.6, 0.1))) == "ArmsUp"


def test_one_hand_raised():
    assert classify_pose(make_pose(left_wrist=(0.4, 0.1))) == "HandRaised"
    assert classify_pose(make_pose(right_wrist=(0.6, 0.1))) == "HandRaised"


def test_t_pose():
    assert classify_pose(make_pose((0.2, 0.35), (0.8, 0.35))) == "TPose"


def test_arms_wide_but_low_is_not_t_pose():
    assert classify_pose(make_pose((0.2, 0.6), (0.8, 0.6))) is None


def test_invisible_points_give_none():
    assert classify_pose(make_pose((0.4, 0.1), (0.6, 0.1), visible=False)) is None


def test_pose_rejects_wrong_shape():
    with pytest.raises(ValueError):
        Pose(np.zeros((21, 3)), np.zeros(21))
