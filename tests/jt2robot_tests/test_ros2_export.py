"""Step C: robot.yaml -> ROS 2 package (checked without ROS; the WSL build is manual)."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml

from jt2robot.build import build_description
from jt2robot.hints import load_hints
from jt2robot.kinematics import interface_pose, rpy_matrix
from jt2robot.links import export_links
from jt2robot.robot_yaml import load, save
from jt2robot.ros2_export import ExportError, export_ros2

from .conftest import UR5_HINTS

PKG = "ur5_jt_description"


@pytest.fixture
def package(ros2_package):
    return ros2_package


def _urdf(root):
    return ET.parse(root / "urdf" / "ur5.urdf").getroot()


def test_package_layout(package):
    _, root = package
    assert root.name == PKG
    for rel in ("package.xml", "CMakeLists.txt", "urdf/ur5.urdf.xacro", "urdf/ur5_macro.xacro",
                "urdf/ur5.ros2_control.xacro", "config/ros2_controllers.yaml",
                "config/joint_limits.yaml", "config/ur5.srdf", "config/kinematics.yaml",
                "launch/display.launch.py", "launch/control.launch.py", "rviz/display.rviz"):
        assert (root / rel).exists(), rel
    assert ET.parse(root / "package.xml").getroot().findtext("name") == PKG
    for f in (root / "urdf").glob("*.xacro"):
        ET.parse(f)                                                   # well-formed XML


def test_urdf_tree_matches_robot_yaml(package):
    desc, root = package
    u = _urdf(root)
    links = {l.get("name") for l in u.iter("link")}
    joints = {j.get("name"): j for j in u.iter("joint")}
    assert links == {l.name for l in desc.links} | {"base_link_inertia", "tool0", "base_mount"}
    for j in desc.joints:
        e = joints[j.name]
        assert e.get("type") == j.type
        assert np.allclose([float(x) for x in e.find("origin").get("xyz").split()], j.origin.xyz)
        assert np.allclose([float(x) for x in e.find("axis").get("xyz").split()], j.axis)
        lim = e.find("limit")
        assert float(lim.get("velocity")) == pytest.approx(j.limits.velocity)
        assert float(lim.get("effort")) == pytest.approx(j.limits.effort)
        assert float(lim.get("upper")) == pytest.approx(j.limits.upper)
    # one parent per link, single root = base_link
    children = [j.find("child").get("link") for j in joints.values()]
    assert len(children) == len(set(children))
    assert links - set(children) == {"base_link"}


def test_root_link_has_no_inertia(package):
    """KDL ignores root inertia: the base body lives in base_link_inertia."""
    _, root = package
    u = _urdf(root)
    base = next(l for l in u.iter("link") if l.get("name") == "base_link")
    assert base.find("inertial") is None and base.find("visual") is None
    body = next(l for l in u.iter("link") if l.get("name") == "base_link_inertia")
    assert float(body.find("inertial/mass").get("value")) == 4.0


def test_meshes_copied_and_package_urls(package):
    _, root = package
    for m in _urdf(root).iter("mesh"):
        url = m.get("filename")
        assert url.startswith(f"package://{PKG}/")
        assert (root / url[len(f"package://{PKG}/"):]).exists()


def test_tool0_matches_robot_yaml(package):
    desc, root = package
    j = next(j for j in _urdf(root).iter("joint") if j.get("name") == "wrist_3_link-tool0_fixed_joint")
    rpy = [float(x) for x in j.find("origin").get("rpy").split()]
    xyz = [float(x) for x in j.find("origin").get("xyz").split()]
    i = next(i for i in desc.interfaces if i.name == "tool0")
    assert np.allclose(xyz, i.origin.xyz) and np.allclose(rpy_matrix(rpy), rpy_matrix(i.origin.rpy))
    assert interface_pose(desc, "tool0") is not None


def test_ros2_control_and_controllers(package):
    desc, root = package
    x = (root / "urdf" / "ur5.ros2_control.xacro").read_text(encoding="utf-8")
    assert "mock_components/GenericSystem" in x
    names = [j.name for j in desc.joints]
    for n in names:
        assert f'name="${{prefix}}{n}"' in x
    c = yaml.safe_load((root / "config" / "ros2_controllers.yaml").read_text(encoding="utf-8"))
    jtc = c["joint_trajectory_controller"]["ros__parameters"]
    assert jtc["joints"] == names and jtc["command_interfaces"] == ["position"]
    launch = (root / "launch" / "control.launch.py").read_text(encoding="utf-8")
    assert '("~/robot_description", "/robot_description")' in launch


def test_moveit_config(package):
    desc, root = package
    s = ET.parse(root / "config" / "ur5.srdf").getroot()
    chain = s.find("group/chain")
    assert (chain.get("base_link"), chain.get("tip_link")) == ("base_link", "tool0")
    states = {g.get("name"): {j.get("name"): float(j.get("value")) for j in g}
              for g in s.iter("group_state")}
    assert states["home"]["shoulder_lift_joint"] == pytest.approx(-math.pi / 2, abs=1e-6)
    assert all(v == 0 for v in states["zero"].values())
    pairs = {(d.get("link1"), d.get("link2")) for d in s.iter("disable_collisions")}
    assert ("base_link_inertia", "shoulder_link") in pairs and len(pairs) == 6
    jl = yaml.safe_load((root / "config" / "joint_limits.yaml").read_text(encoding="utf-8"))
    el = jl["joint_limits"]["elbow_joint"]
    assert el["max_position"] == pytest.approx(math.pi) and el["max_velocity"] == 3.1416


def test_missing_effort_is_an_error(package, tmp_path):
    desc, _ = package
    d = desc.model_copy(deep=True)
    d.joints[0].limits.effort = None
    for l in d.links:
        l.visual = l.collision = None
    save(d, tmp_path / "robot.yaml")
    with pytest.raises(ExportError, match="effort"):
        export_ros2(tmp_path / "robot.yaml", tmp_path / "out")
