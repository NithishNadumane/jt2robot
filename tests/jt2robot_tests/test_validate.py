"""Step D: URDF forward kinematics and comparison against a reference URDF."""

from __future__ import annotations

import io
import math
import re

import numpy as np
import pytest

from jt2robot.cli import main
from jt2robot.hints import Hints, InterfaceHint
from jt2robot.build import build_description
from jt2robot.kinematics import interface_pose
from jt2robot.urdf_fk import URDF, rotation_angle_deg
from jt2robot.validate import compare, describe_transform

from .conftest import ROOT

REF_DIR = ROOT / "validation" / "reference"
OFFICIAL = REF_DIR / "ur5_official.urdf"
GENERATED = REF_DIR / "ur5_jt_from_xacro.urdf"


@pytest.fixture
def urdf_path(ros2_package):
    return ros2_package[1] / "urdf" / "ur5.urdf"


def _variant(src, tmp_path, name, fn):
    p = tmp_path / name
    p.write_text(fn(src.read_text(encoding="utf-8")), encoding="utf-8")
    return p


def test_urdf_fk_matches_robot_yaml_fk(ros2_package, urdf_path):
    desc, _ = ros2_package
    u = URDF(urdf_path)
    rng = np.random.default_rng(3)
    for _ in range(10):
        q = {j.name: float(rng.uniform(-3, 3)) for j in desc.joints}
        assert np.allclose(u.pose(q, "base_link", "tool0"), interface_pose(desc, "tool0", q), atol=1e-9)


def test_pose_between_sibling_frames(urdf_path):
    u = URDF(urdf_path)
    T = u.pose({}, "base_mount", "tool0")         # base_mount is not an ancestor of tool0
    assert np.allclose(T, u.pose({}, "base_link", "tool0"))
    assert u.root() == "base_link"


def test_rotation_angle():
    from jt2robot.kinematics import rpy_matrix
    assert rotation_angle_deg(np.eye(3)) == pytest.approx(0)
    assert rotation_angle_deg(rpy_matrix((0, 0, math.pi))) == pytest.approx(180)
    assert rotation_angle_deg(rpy_matrix((0.001, 0, 0))) == pytest.approx(math.degrees(0.001))


def test_compare_with_itself_is_exact(urdf_path):
    c = compare(URDF(urdf_path), URDF(urdf_path), n=10)
    assert c.max_pos_mm < 1e-9 and c.max_rot_deg < 1e-6
    assert all(a.sign == 1 and a.line_dist_mm < 1e-9 for a in c.axes)
    assert describe_transform(c.base_transform) == "identical (identity transform)"


def test_compare_detects_rotated_base(urdf_path, tmp_path):
    """Reference with an extra root rotated 180 deg: found as a constant base transform."""
    ref = _variant(urdf_path, tmp_path, "rot.urdf", lambda s: s.replace(
        "<!-- links -->", '<link name="ref_base"/><joint name="rb" type="fixed"><parent link="ref_base"/>'
        '<child link="base_link"/><origin xyz="0 0 0" rpy="0 0 3.14159265358979"/></joint>', 1))
    c = compare(URDF(urdf_path), URDF(ref), ref_base="ref_base", n=10)
    assert "rotation 180.0000 deg" in describe_transform(c.base_transform)
    assert c.max_pos_mm < 1e-6 and c.max_rot_deg < 1e-6        # after the base transform


def test_compare_detects_flipped_joint(urdf_path, tmp_path):
    """A joint whose axis is reversed: sign -1 and large tool errors."""
    def flip(s):
        return re.sub(r'(<joint name="wrist_2_joint".*?<axis xyz=")0 0 -1', r"\g<1>0 0 1", s,
                      count=1, flags=re.S)
    ref = _variant(urdf_path, tmp_path, "flip.urdf", flip)
    c = compare(URDF(urdf_path), URDF(ref), n=10)
    assert {a.joint: a.sign for a in c.axes}["wrist_2_joint"] == -1
    assert c.max_pos_mm > 1 or c.max_rot_deg > 0.1


def test_x_ref_hint_controls_tool_orientation(ur5_model):
    def tool_R(x_ref):
        h = Hints(interfaces=[InterfaceHint(name="t", type="tool_flange", link="FLANGE",
                                            axis_distance_from_previous_axis=0.0823,
                                            z_along_axis=True, x_ref=x_ref)])
        return interface_pose(build_description(ur5_model, h), "t")[:3, :3]
    R1, R2 = tool_R((1, 0, 0)), tool_R((0, 0, 1))
    assert np.allclose(R1[:, 0], [1, 0, 0]) and np.allclose(R2[:, 0], [0, 0, 1])
    assert np.allclose(R1[:, 2], R2[:, 2])                 # z stays on the joint axis
    with pytest.raises(ValueError, match="parallel"):
        tool_R((0, -1, 0))                                 # j6 axis at zero pose is -Y


@pytest.mark.skipif(not (OFFICIAL.exists() and GENERATED.exists()),
                    reason="run validation/make_reference.sh in WSL first")
def test_matches_official_ur_description():
    """The acceptance criterion of step D, on the files in validation/reference/."""
    ours, ref = URDF(GENERATED), URDF(OFFICIAL)
    c = compare(ours, ref, "base_link", "base", "tool0", n=50, seed=11)
    assert describe_transform(c.base_transform) == "identical (identity transform)"
    assert c.max_pos_mm < 1.0 and c.max_rot_deg < 0.1
    assert all(a.sign == 1 for a in c.axes) and not c.missing_joints
    c2 = compare(ours, ref, "base_link", "base_link", "tool0", n=5)
    assert rotation_angle_deg(c2.base_transform[:3, :3]) == pytest.approx(180, abs=1e-6)


def test_validate_cli_writes_report(urdf_path, tmp_path):
    out = io.StringIO()
    notes = tmp_path / "notes.md"
    notes.write_text("- **Custom:** something specific\nnot a bullet\n", encoding="utf-8")
    rc = main(["validate", "--urdf", str(urdf_path), "--reference", str(urdf_path), "-n", "12",
               "--notes", str(notes), "-o", str(tmp_path / "r.md")], out=out)
    assert rc == 0 and "PASS" in out.getvalue()
    text = (tmp_path / "r.md").read_text(encoding="utf-8")
    assert "**Result: PASS.**" in text and text.count("\n| ") >= 12
    assert "**Custom:** something specific" in text and "not a bullet" not in text
