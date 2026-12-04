"""JTModel -> robot.yaml content, checked against the published UR5 DH parameters."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from jt2robot.build import NoKinematicsError, build_description, safe_name, snap_axis
from jt2robot.kinematics import rpy_from_matrix, rpy_matrix as _rpy_matrix
from jt2robot.hints import Hints, JointHint, load_hints

from .conftest import UR5_HINTS

# UR DH page, UR5: d1, a2, a3, d4, d5, d6 (metres)
D1, A2, A3, D4, D5, D6 = 0.089159, 0.425, 0.39225, 0.10915, 0.09465, 0.0823
UR_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint",
             "wrist_2_joint", "wrist_3_joint"]


@pytest.fixture(scope="module")
def ur5_desc(request):
    model = request.getfixturevalue("ur5_model")
    return build_description(model, load_hints(UR5_HINTS))


def test_ur5_structure(ur5_desc):
    d = ur5_desc
    assert d.check() == []
    assert d.robot.name == "ur5" and d.robot.base_link == "base_link"
    assert [l.name for l in d.links] == ["base_link", "shoulder_link", "upper_arm_link",
                                         "forearm_link", "wrist_1_link", "wrist_2_link",
                                         "wrist_3_link"]
    assert [j.name for j in d.joints] == UR_JOINTS
    assert all(j.type == "revolute" and j.confidence == 1.0 and not j.confirmed for j in d.joints)
    assert [j.source.controller_name for j in d.joints] == [f"j{i}" for i in range(1, 7)]


def test_ur5_zero_pose_matches_dh(ur5_desc):
    """Joint origins at the zero pose reproduce UR's DH lengths (to 2 um)."""
    xyz = {j.name: np.array(j.origin.xyz) for j in ur5_desc.joints}
    tol = 2e-6
    assert np.allclose(xyz["shoulder_pan_joint"], 0, atol=tol)
    assert np.allclose(xyz["shoulder_lift_joint"], [0, 0, D1], atol=tol)
    assert np.allclose(xyz["elbow_joint"], [-A2, 0, 0], atol=tol)
    assert np.allclose(xyz["wrist_1_joint"], [-A3, 0, 0], atol=tol)
    assert np.allclose(xyz["wrist_2_joint"], [0, -D4, 0], atol=tol)
    assert np.allclose(xyz["wrist_3_joint"], [0, 0, -D5], atol=tol)
    tool = next(i for i in ur5_desc.interfaces if i.name == "tool0")
    assert np.allclose(tool.origin.xyz, [0, -D6, 0], atol=tol)


def test_ur5_hints_marked(ur5_desc):
    sh = ur5_desc.joint("shoulder_lift_joint")
    assert sh.limits.effort == 150 and sh.limits.source["effort"].startswith("hint")
    assert ur5_desc.joint("wrist_3_joint").limits.effort == 28
    masses = [l.inertial.mass for l in ur5_desc.links]
    assert masses == [4.0, 3.7, 8.393, 2.33, 1.219, 1.219, 0.1879]
    assert all(l.inertial.source["mass"].startswith("hint") for l in ur5_desc.links)


def test_ur5_overrides_recorded(ur5_desc):
    """velocity (all) and elbow limits are overridden by hints; JT values kept in notes."""
    for j in ur5_desc.joints:
        assert j.limits.velocity == 3.1416
        assert "overrides JT value 1.5708" in j.limits.source["velocity"]
    el = ur5_desc.joint("elbow_joint")
    assert (el.limits.lower, el.limits.upper) == (-3.14159265, 3.14159265)
    assert "overrides JT value 6.28319" in el.limits.source["upper"]
    assert ur5_desc.joint("wrist_1_joint").limits.upper == pytest.approx(2 * math.pi)
    notes = " ".join(ur5_desc.notes)
    assert "velocity JT=1.5708 overridden by hint=3.1416" in notes
    assert "artificially limit" in notes


def test_jt_wins_without_override(ur5_model):
    d = build_description(ur5_model, Hints(joints={"Base": JointHint(velocity=3.0)}))
    assert d.joint("base_joint").limits.velocity == pytest.approx(math.pi / 2)
    assert any("kept the JT value" in n for n in d.notes)


def test_bad_override_field_rejected():
    with pytest.raises(ValueError, match="cannot override"):
        JointHint(override=["axis"])


def test_ur5_all_parts_assigned(ur5_desc, ur5_model):
    ids = [p for l in ur5_desc.links for p in l.source_ids]
    assert len(ids) == len(set(ids)) == len(ur5_model.parts)


def test_no_hints_leaves_effort_empty(ur5_model):
    d = build_description(ur5_model)
    assert all(j.limits.effort is None for j in d.joints)
    assert all(l.inertial.mass is None for l in d.links)


def test_hint_lookup_by_controller_name(ur5_model):
    d = build_description(ur5_model, Hints(joints={"j3": JointHint(effort=99.0)}))
    assert d.joint("elbow_joint").limits.effort == 99.0


def test_no_kinematics_raises(ur5_model):
    m = copy.copy(ur5_model)
    m.kinematics = None
    with pytest.raises(NoKinematicsError, match="no kinematics found"):
        build_description(m)


def test_synthetic_unattached_link_becomes_fixed(two_joint_detection, ur5_model):
    m = copy.copy(ur5_model)
    m.parts = []
    d = build_description(m, detection=two_joint_detection)
    fixed = d.joint("loose_fixed")
    assert fixed.type == "fixed" and fixed.parent == "fore"


@pytest.mark.parametrize("raw,expected", [("UR5.asm", "ur5"), ("Size 3_House", "size_3_house"),
                                          ("1abc", "_1abc"), ("Wrist1", "wrist1")])
def test_safe_name(raw, expected):
    assert safe_name(raw) == expected


@pytest.mark.parametrize("rpy", [(0.1, -0.4, 2.0), (1.5708, 0, 0), (0, 0, -3.0)])
def test_rpy_round_trip(rpy):
    assert np.allclose(rpy_from_matrix(_rpy_matrix(rpy)), rpy, atol=1e-9)


def test_snap_axis():
    assert np.allclose(snap_axis([2e-6, -1, 3e-6]), [0, -1, 0])
