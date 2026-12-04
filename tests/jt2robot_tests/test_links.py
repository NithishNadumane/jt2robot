"""Step B on the UR5: link meshes, collision hulls, inertials, zero pose."""

from __future__ import annotations

import numpy as np
import pytest

from jt2robot.build import build_description
from jt2robot.geometry import is_valid_inertia, mass_props
from jt2robot.hints import load_hints
from jt2robot.kinematics import home_config, interface_pose, link_poses
from jt2robot.links import export_links, home_pose_error
from jt2robot.mesh_io import read_dae, read_stl

from .conftest import UR5_HINTS


@pytest.fixture(scope="module")
def exported(ur5_model_meshes, tmp_path_factory):
    out = tmp_path_factory.mktemp("robot")
    desc = build_description(ur5_model_meshes, load_hints(UR5_HINTS))
    geo = export_links(desc, ur5_model_meshes, out)
    return desc, geo, out


def test_files_written_and_referenced(exported):
    desc, geo, out = exported
    for l in desc.links:
        assert (out / l.visual.mesh).exists() and (out / l.collision.mesh).exists()
        assert sum(len(m.triangles) for m in read_dae(out / l.visual.mesh)) == \
            len(geo[l.name].visual.triangles)
    assert (out / "preview" / "zero_pose.glb").exists()
    assert (out / "preview" / "home_pose.glb").exists()


def test_fk_at_home_reproduces_jt_geometry(exported, ur5_model_meshes):
    desc, geo, _ = exported
    assert home_pose_error(desc, ur5_model_meshes, geo) < 1e-7


def test_collision_hull_is_closed_and_contains_visual(exported):
    desc, geo, out = exported
    for l in desc.links:
        hull = geo[l.name].collision
        assert mass_props(hull).volume > 0
        lo, hi = geo[l.name].visual.bbox
        hlo, hhi = hull.bbox
        assert np.allclose(lo, hlo, atol=1e-6) and np.allclose(hi, hhi, atol=1e-6)
        assert len(read_stl(out / l.collision.mesh).triangles) == len(hull.triangles)


def test_inertials_valid_and_keep_hint_mass(exported):
    desc, _, _ = exported
    for l in desc.links:
        I = l.inertial
        M = np.array([[I.inertia["ixx"], I.inertia["ixy"], I.inertia["ixz"]],
                      [I.inertia["ixy"], I.inertia["iyy"], I.inertia["iyz"]],
                      [I.inertia["ixz"], I.inertia["iyz"], I.inertia["izz"]]])
        assert is_valid_inertia(M), l.name
        assert I.source["mass"].startswith("hint") and I.source["com"].startswith("computed")


def test_upper_arm_com_halfway_like_ur_dh(exported):
    """UR DH table: upper arm CoM at a2/2 = 0.2125 m along the arm."""
    desc, _, _ = exported
    assert desc.link("upper_arm_link").inertial.com[0] == pytest.approx(-0.2125, abs=1e-3)


def test_zero_pose_is_ur_zero_pose(exported):
    """q = 0: arm stretched along -X, flange 0.817 m out, ~(-0.817, -0.191, -0.005) m."""
    desc, _, _ = exported
    p = interface_pose(desc, "tool0")[:3, 3]
    assert np.allclose(p, [-0.425 - 0.39225, -0.10915 - 0.0823, 0.089159 - 0.09465], atol=2e-6)


def test_home_pose_upright(exported):
    desc, _, _ = exported
    P = link_poses(desc, home_config(desc))
    assert P["wrist_1_link"][2, 3] == pytest.approx(0.089159 + 0.425 + 0.39225, abs=2e-6)
