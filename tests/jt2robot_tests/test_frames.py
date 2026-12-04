"""Zero pose and link frames (jt2robot.frames)."""

from __future__ import annotations

import numpy as np
import pytest

from jt2robot.frames import (closest_point_on_line, compute_frames, find_base,
                             forward_kinematics, rot_about_axis)


def test_rot_about_axis_moves_points_correctly():
    T = rot_about_axis(np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), np.pi / 2)
    p = T @ np.array([2.0, 0, 0, 1])
    assert np.allclose(p[:3], [1, 1, 0])
    assert np.allclose(T @ np.array([1.0, 0, 5, 1]), [1, 0, 5, 1])   # points on the axis stay


def test_closest_point_on_line():
    assert np.allclose(closest_point_on_line(np.zeros(3), np.array([0, 0, 2.0]),
                                             np.array([1.0, 1, 3])), [0, 0, 3])


def test_base_and_order(two_joint_detection):
    fr = compute_frames(two_joint_detection)
    assert find_base(two_joint_detection) == "ground" == fr.base
    assert fr.order == ["j1", "j2"]
    assert fr.unattached == ["loose"]


def test_zero_pose_rotates_back_by_home(two_joint_detection):
    fr = compute_frames(two_joint_detection)
    # Forearm tip stored straight up above the j2 axis: (0.3, 0, 1.0) at home.
    M = fr.links["fore"].motion
    tip = M @ np.array([0.3, 0, 1.0, 1])
    # j2 = 0 means rotating +pi/2 about -Y: up (+Z) becomes -X.
    assert np.allclose(tip[:3], [0.3 - 0.5, 0, 0.5])
    # Frames are world aligned; joint origin is on the axis, closest to the parent origin.
    jf = fr.joints["j2"]
    assert np.allclose(jf.xyz, [0.3, 0, 0.5]) and np.allclose(jf.rpy, 0)
    assert np.allclose(jf.axis, [0, -1, 0])


def test_fk_at_home_reproduces_stored_geometry(two_joint_detection):
    """URDF chain at q = home must put every link exactly where the JT stores it."""
    fr = compute_frames(two_joint_detection)
    q = {j.name: j.home for j in two_joint_detection.joints}
    fk = forward_kinematics(two_joint_detection, fr, q)
    for name, lf in fr.links.items():
        stored = np.linalg.inv(lf.motion) @ lf.frame
        assert np.allclose(fk[name], stored), name


def test_fk_at_zero_is_frames(two_joint_detection):
    fr = compute_frames(two_joint_detection)
    fk = forward_kinematics(two_joint_detection, fr, {})
    for name, lf in fr.links.items():
        assert np.allclose(fk[name], lf.frame)


def test_several_roots_rejected(two_joint_detection):
    det = two_joint_detection
    det.joints[1].parent = "other"
    det.links = []
    with pytest.raises(ValueError, match="several roots"):
        compute_frames(det)
