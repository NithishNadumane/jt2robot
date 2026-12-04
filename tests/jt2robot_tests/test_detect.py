"""detect_joints: Tecnomatix > hint joints > geometry."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from jt2robot.build import NoKinematicsError, build_description
from jt2robot.detect import (detect_joints, from_geometry, from_tecnomatix, group_links,
                             part_ids, part_matches)
from jt2robot.detect_compare import compare_detections
from jt2robot.hints import Hints, JointHint, LinkHint, load_hints
from jt2robot.kinematics import link_poses

from .conftest import ROOT, UR5_HINTS
from .geo_shapes import box, cylinder

UR5_STRUCT = ROOT / "hints" / "ur5_structure.hints.yaml"
CHAIN = [("Gound", "BASE"), ("BASE", "SHOULDER"), ("SHOULDER", "ELBOW"), ("ELBOW", "WRIST1"),
         ("WRIST1", "WRIST2"), ("WRIST2", "FLANGE")]


# ---------------------------------------------------------------- Tecnomatix
def test_ur5_uses_tecnomatix(ur5_model):
    det = detect_joints(ur5_model)
    assert det.method == "tecnomatix"
    assert [j.name for j in det.joints] == ["Base", "Shoulder", "Elbow", "Wrist1", "Wrist2",
                                            "Wrist3"]
    assert [j.controller_name for j in det.joints] == [f"j{i}" for i in range(1, 7)]
    assert [round(j.home, 4) for j in det.joints] == [0, -1.5708, 0, -1.5708, 0, 0]
    assert all(abs(np.linalg.norm(j.axis_dir) - 1) < 1e-9 for j in det.joints)
    # every part ends up in exactly one link, ids are unique
    ids = [p for l in det.links for p in l.part_paths]
    assert len(ids) == len(set(ids)) == len(ur5_model.parts)


def test_tecnomatix_beats_hint_joints(ur5_model):
    det = detect_joints(ur5_model, load_hints(UR5_STRUCT))
    assert det.method == "tecnomatix"
    assert any("Tecnomatix kinematics take priority" in m for m in det.messages)


def test_no_meshes_no_kinematics(ur5_model):
    m = copy.copy(ur5_model)          # loaded with meshes=False
    m.kinematics = None
    det = detect_joints(m)
    assert det.method == "none" and not det.found
    assert any("no kinematics found" in s for s in det.messages)
    with pytest.raises(NoKinematicsError):
        build_description(m, detection=det)


def test_geometry_without_parts_message():
    det = from_geometry(SimpleNamespace(parts=[]))
    assert det.joints == [] and "no kinematics found" in det.messages[0]


# ---------------------------------------------------------------- links
def test_part_ids_disambiguate_duplicates():
    model = SimpleNamespace(parts=[SimpleNamespace(path="/a"), SimpleNamespace(path="/b"),
                                   SimpleNamespace(path="/a")])
    assert part_ids(model) == ["/a", "/b", "/a#2"]


def test_group_links_from_assembly_tree(ur5_model):
    links = group_links(ur5_model)
    assert [l.name for l in links] == ["Gound", "BASE", "SHOULDER", "ELBOW", "WRIST1", "WRIST2",
                                       "FLANGE"]
    assert [len(l.part_paths) for l in links] == [1, 2, 5, 4, 2, 3, 1]


def test_group_links_flat_assembly_and_duplicates():
    parts = [SimpleNamespace(path=p) for p in ("/top.asm/a.part", "/top.asm/b.part",
                                               "/top.asm/a.part", "/top.asm/sub.asm/c.part")]
    links = group_links(SimpleNamespace(parts=parts))
    assert [(l.name, l.part_paths) for l in links] == [
        ("a", ["/top.asm/a.part"]), ("b", ["/top.asm/b.part"]), ("a#2", ["/top.asm/a.part#2"]),
        ("sub", ["/top.asm/sub.asm/c.part"])]


def test_part_matches():
    pid = "/UR5.asm/Robot/SHOULDER.asm/Size 3_House.part#2"
    assert part_matches("SHOULDER.asm", pid) and part_matches("shoulder", pid)
    assert part_matches("*/SHOULDER.asm/*", pid) and not part_matches("ELBOW", pid)


# ---------------------------------------------------------------- UR5 without kinematics
@pytest.fixture(scope="module")
def ur5_geo(ur5_model_meshes):
    return detect_joints(ur5_model_meshes, ignore_kinematics=True)


@pytest.fixture(scope="module")
def ur5_hint(ur5_model_meshes):
    return detect_joints(ur5_model_meshes, load_hints(UR5_STRUCT), ignore_kinematics=True)


def _check_against_tecnomatix(model, det):
    c = compare_detections(from_tecnomatix(model), det)
    assert all(l.ref == l.name and l.shared == l.parts == l.ref_parts for l in c.links)
    assert all(j.test is not None and j.type_ok and not j.reversed for j in c.joints)
    # (a) vs the CAD surfaces the joints turn on: the requirement (0.1 deg / 0.1 mm)
    assert all(j.cad_n >= 1 for j in c.joints)
    assert c.max_cad_angle < 0.01 and c.max_cad_pos < 0.1 and c.passed(0.1, 0.1)
    # (b) vs Tecnomatix: informational. The simplified CAD's wrist surfaces are
    # 0.2-0.4 mm off the Tecnomatix (= UR DH) axes.
    assert c.max_angle < 0.01
    pos = {j.ref.name: j.pos_mm for j in c.joints}
    assert max(pos[n] for n in ("Base", "Shoulder", "Elbow")) < 0.1
    assert max(pos.values()) < 0.5
    return c


def test_ur5_geometry_finds_all_six_joints(ur5_model_meshes, ur5_geo):
    assert ur5_geo.method == "geometry"
    assert [(j.parent, j.child) for j in ur5_geo.joints] == CHAIN
    assert all(j.type == "revolute" and j.method == "geometry" and 0.5 < j.confidence < 1
               for j in ur5_geo.joints)
    assert any("Tecnomatix kinematics present but ignored" in m for m in ur5_geo.messages)
    assert any("B-rep data present" in m for m in ur5_geo.messages)
    _check_against_tecnomatix(ur5_model_meshes, ur5_geo)


def test_ur5_hint_joints_axes_from_geometry(ur5_model_meshes, ur5_hint):
    assert ur5_hint.method == "hint"
    assert [j.name for j in ur5_hint.joints] == ["Base", "Shoulder", "Elbow", "Wrist1", "Wrist2",
                                                 "Wrist3"]
    assert all(j.method == "hint" and "axis from geometry" in j.detail for j in ur5_hint.joints)
    assert any("links from hints file: 7" in m for m in ur5_hint.messages)
    _check_against_tecnomatix(ur5_model_meshes, ur5_hint)


def test_ur5_geometry_robot_yaml(ur5_model_meshes, ur5_geo):
    desc = build_description(ur5_model_meshes, load_hints(UR5_HINTS), detection=ur5_geo)
    assert desc.robot.source.kinematics == "geometry"
    assert [l.name for l in desc.links][:2] == ["base_link", "shoulder_link"]   # hint renames
    assert all(j.type == "continuous" and j.source.method == "geometry" and not j.confirmed
               for j in desc.joints)
    assert any("matched no joint" in n for n in desc.notes)       # Tecnomatix-keyed hints


def test_ur5_hints_only_robot_yaml(ur5_model_meshes, ur5_hint):
    desc = build_description(ur5_model_meshes, load_hints(UR5_STRUCT), detection=ur5_hint)
    assert [j.name for j in desc.joints] == ["shoulder_pan_joint", "shoulder_lift_joint",
                                             "elbow_joint", "wrist_1_joint", "wrist_2_joint",
                                             "wrist_3_joint"]
    elbow = desc.joint("elbow_joint")
    assert elbow.type == "revolute" and elbow.limits.upper == pytest.approx(np.pi)
    assert all(j.limits.effort is not None and j.source.method == "hint" for j in desc.joints)


def test_hint_axis_sign_and_explicit_axis(ur5_model_meshes):
    h = load_hints(UR5_STRUCT)
    h.joints["Elbow"].axis = (0.0, -1.0, 0.0)                     # sign only (geometry: +y)
    h.joints["Base"].axis = (0.0, 0.0, 1.0)
    h.joints["Base"].axis_point = (0.0, 0.0, 0.05)                # used as is
    det = detect_joints(ur5_model_meshes, h, ignore_kinematics=True)
    j = {x.name: x for x in det.joints}
    assert j["Elbow"].axis_dir[1] < -0.999 and "geometry" in j["Elbow"].detail
    assert np.allclose(j["Base"].axis_point, [0, 0, 0.05]) and j["Base"].confidence == 1.0


def test_hint_problems_are_reported(ur5_model_meshes):
    h = load_hints(UR5_STRUCT)
    h.joints["Wrist3"].child = "NO_SUCH_LINK"
    h.joints["Wrist2"] = JointHint(type="revolute", parent="Gound", child="FLANGE")  # no contact
    det = detect_joints(ur5_model_meshes, h, ignore_kinematics=True)
    msgs = " | ".join(det.messages)
    assert "hint joint Wrist3: unknown link 'NO_SUCH_LINK'" in msgs
    assert "hint joint Wrist2: links Gound and FLANGE do not touch" in msgs
    # geometry still joins the links the hints left out
    assert {(j.parent, j.child) for j in det.joints} == set(CHAIN)


def test_base_link_hint(ur5_model_meshes):
    det = detect_joints(ur5_model_meshes, Hints(base_link="FLANGE"), ignore_kinematics=True)
    assert det.links[0].name == "FLANGE" and det.joints[0].parent == "FLANGE"
    assert [(j.parent, j.child) for j in det.joints] == [(c, p) for p, c in reversed(CHAIN)]


# ---------------------------------------------------------------- synthetic robot
def _part(path, surfaces):
    shapes = [SimpleNamespace(mesh=SimpleNamespace(vertices=V, triangles=T, normals=N),
                              world_transform=np.eye(4)) for V, T, N in surfaces]
    return SimpleNamespace(path=path, shapes=shapes)


def synthetic_robot():
    """base (housing + foot) -revolute-> turret -fixed-> rail -prismatic-> slider."""
    parts = [
        _part("/r.asm/base.asm/housing.part", cylinder((0, 0, 0), (0, 0, 1), 0.05, 0.0, 0.1)),
        _part("/r.asm/base.asm/foot.part", box((-0.2, -0.2, -0.02), (0.2, 0.2, 0))),
        _part("/r.asm/turret.asm/t.part", cylinder((0, 0, 0), (0, 0, 1), 0.05, 0.1, 0.2)),
        _part("/r.asm/rail.asm/plate.part", box((-0.15, -0.12, 0.2), (0.15, 0.12, 0.22))
              + box((-0.15, -0.12, 0.22), (0.15, -0.1, 0.27))
              + box((-0.15, 0.1, 0.22), (0.15, 0.12, 0.27))),
        _part("/r.asm/slider.asm/s.part", box((-0.05, -0.1, 0.22), (0.05, 0.1, 0.26))),
    ]
    return SimpleNamespace(parts=parts, kinematics=None, segments=[], source="synthetic.jt",
                           version="test", units="m")


def test_synthetic_revolute_fixed_prismatic():
    m = synthetic_robot()
    det = detect_joints(m)
    assert det.method == "geometry" and det.links[0].name == "base"
    got = [(j.parent, j.child, j.type) for j in det.joints]
    assert got == [("base", "turret", "revolute"), ("turret", "rail", "fixed"),
                   ("rail", "slider", "prismatic")]
    j = det.joints
    assert np.allclose(j[0].axis_dir, [0, 0, 1]) and np.allclose(j[0].axis_point[:2], 0)
    assert np.allclose(np.abs(j[2].axis_dir), [1, 0, 0])
    desc = build_description(m, detection=det)
    assert [x.type for x in desc.joints] == ["continuous", "fixed", "prismatic"]
    # zero pose = stored pose (no home values): every link frame sits where the parts are
    poses = link_poses(desc)
    assert np.allclose(poses["rail"][:3, 3], j[1].axis_point)


def test_synthetic_hint_links_and_fixed_hint():
    m = synthetic_robot()
    h = Hints(links={"ground": LinkHint(parts=["base.asm", "turret.asm"]),
                     "rest": LinkHint(parts=["rail.asm"])},
              joints={"glue": JointHint(type="fixed", parent="ground", child="rest")})
    det = detect_joints(m, h)
    assert [l.name for l in det.links] == ["ground", "rest"]
    # slider.asm is in no hint link: it goes to the closest one (rest, which it touches)
    assert any("not listed in any hint link" in s for s in det.messages)
    assert len(det.links[1].part_paths) == 2
    assert det.method == "none"                     # only a fixed joint: nothing movable
