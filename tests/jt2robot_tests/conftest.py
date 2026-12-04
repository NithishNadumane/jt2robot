"""Fixtures for jt2robot tests: the UR5 model (read once) and a synthetic detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jt2robot.detect import Detection, DetectedJoint, DetectedLink

ROOT = Path(__file__).resolve().parents[2]
UR5 = ROOT / "samples" / "ur5" / "UR5.cojt"
UR5_HINTS = ROOT / "hints" / "ur5.hints.yaml"


@pytest.fixture(scope="session")
def ur5_model():
    if not (UR5 / "UR5.jt").exists():
        pytest.skip("UR5 sample not present")
    from jtreader import read_jt
    return read_jt(UR5, meshes=False)


@pytest.fixture
def two_joint_detection() -> Detection:
    """Planar 2R arm stored at home pose j1 = 0, j2 = -pi/2 (forearm pointing up).

    At zero pose (j2 = 0) the forearm points along -X, like the UR5 upper arm.
    """
    return Detection(method="tecnomatix", links=[
        DetectedLink("ground"), DetectedLink("arm", parent="ground"),
        DetectedLink("fore", parent="arm"), DetectedLink("loose", parent="fore")],
        joints=[
            DetectedJoint("j1", "revolute", "ground", "arm", np.array([0.0, 0, 0]),
                          np.array([0.0, 0, 1]), -3.0, 3.0, 1.0, 2.0, home=0.0, detail="Tx"),
            DetectedJoint("j2", "revolute", "arm", "fore", np.array([0.3, 0.0, 0.5]),
                          np.array([0.0, -1, 0]), -3.0, 3.0, 1.0, 2.0, home=-np.pi / 2,
                          detail="Tx"),
        ])


@pytest.fixture(scope="session")
def ur5_model_meshes():
    if not (UR5 / "UR5.jt").exists():
        pytest.skip("UR5 sample not present")
    from jtreader import read_jt
    return read_jt(UR5)


def box_mesh(lo=(0.0, 0.0, 0.0), hi=(1.0, 2.0, 3.0)):
    """Closed, outward-wound box (12 triangles)."""
    from jt2robot.geometry import TriMesh

    x0, y0, z0 = lo
    x1, y1, z1 = hi
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float)
    t = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    return TriMesh(v, t)


@pytest.fixture(scope="session")
def ros2_package(ur5_model_meshes, tmp_path_factory):
    """(robot.yaml description, path of the generated ROS 2 package) for the UR5."""
    from jt2robot.build import build_description
    from jt2robot.hints import load_hints
    from jt2robot.links import export_links
    from jt2robot.robot_yaml import load, save
    from jt2robot.ros2_export import export_ros2

    out = tmp_path_factory.mktemp("conv")
    desc = build_description(ur5_model_meshes, load_hints(UR5_HINTS))
    export_links(desc, ur5_model_meshes, out)
    save(desc, out / "robot.yaml")
    root = export_ros2(out / "robot.yaml", tmp_path_factory.mktemp("ros"))
    return load(out / "robot.yaml"), root
