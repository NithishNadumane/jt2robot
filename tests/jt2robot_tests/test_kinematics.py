"""Forward kinematics from robot.yaml (jt2robot.kinematics)."""

from __future__ import annotations

import math

import numpy as np

from jt2robot.kinematics import interface_pose, link_poses, rpy_from_matrix, rpy_matrix
from jt2robot.schema import (Interface, Joint, JointSource, Link, Mimic, Origin, Robot,
                             RobotDescription, SourceInfo)


def _arm() -> RobotDescription:
    src = JointSource(method="manual")
    return RobotDescription(
        robot=Robot(name="r", base_link="a", source=SourceInfo(file="x")),
        links=[Link(name=n) for n in "abc"],
        joints=[Joint(name="j1", type="revolute", parent="a", child="b", axis=(0, 0, 1),
                      origin=Origin(xyz=(0, 0, 1)), source=src, confidence=1),
                Joint(name="j2", type="prismatic", parent="b", child="c", axis=(1, 0, 0),
                      origin=Origin(xyz=(1, 0, 0)), source=src, confidence=1)],
        interfaces=[Interface(name="tool", link="c", origin=Origin(xyz=(0.5, 0, 0)))])


def test_link_poses():
    d = _arm()
    P = link_poses(d, {"j1": math.pi / 2, "j2": 0.25})
    assert np.allclose(P["b"][:3, 3], [0, 0, 1])
    assert np.allclose(P["c"][:3, 3], [0, 1.25, 1])         # rotated by j1, slid by j2
    assert np.allclose(interface_pose(d, "tool", {"j1": math.pi / 2})[:3, 3], [0, 1.5, 1])


def test_mimic_follows_leader():
    d = _arm()
    d.joints[1].mimic = Mimic(joint="j1", multiplier=2.0, offset=0.1)
    P = link_poses(d, {"j1": 0.2})
    assert np.allclose(P["c"][:3, 3], [math.cos(0.2) * 1.5, math.sin(0.2) * 1.5, 1])


def test_rpy_round_trip():
    for rpy in [(0.3, -0.2, 1.0), (math.pi / 2, 0, 0), (0, 0, -2.5)]:
        assert np.allclose(rpy_from_matrix(rpy_matrix(rpy)), rpy)
