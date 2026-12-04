"""Fallback detection: DH / axis hints, rigid-part merging, CAD-surface metric,
flattened assembly tree."""

from __future__ import annotations

import io
import math
from types import SimpleNamespace

import numpy as np
import pytest

from jt2robot.cli import main
from jt2robot.detect import (DetectedJoint, Detection, DetectedLink, detect_joints,
                             from_tecnomatix, part_ids)
from jt2robot.detect_compare import compare_detections, flatten_assembly, remap_parts
from jt2robot.dh import dh_axes, dh_chain_order
from jt2robot.geodetect import GeoParams, enclosing_circle_center
from jt2robot.hints import DHHint, DHSettings, Hints, JointHint, load_hints

from .conftest import ROOT, UR5
from .geo_shapes import box, cylinder

UR5_STRUCT = ROOT / "hints" / "ur5_structure.hints.yaml"
UR5_DH = ROOT / "hints" / "ur5_dh.hints.yaml"


def _line_dist(p, a, q) -> float:
    d = np.asarray(q) - p
    return float(np.linalg.norm(d - np.dot(d, a) * a))


# ---------------------------------------------------------------- DH
def test_ur5_dh_matches_tecnomatix(ur5_model):
    """UR's published DH table, at the stored pose, gives the Tecnomatix axes to ~1 um."""
    msgs: list[str] = []
    axes = dh_axes(load_hints(UR5_DH), msgs)
    assert msgs == [] and list(axes) == ["Base", "Shoulder", "Elbow", "Wrist1", "Wrist2", "Wrist3"]
    ref = {j.name: j for j in from_tecnomatix(ur5_model).joints}
    for k, (p, a) in axes.items():
        r = ref[k]
        assert np.dot(a, r.axis_dir) > math.cos(math.radians(0.001))      # same sign too
        assert _line_dist(r.axis_point, r.axis_dir, p) < 2e-6


def test_dh_modified_convention_and_order():
    # planar 2R, modified DH: joint 2 axis 0.5 m along x1 (= world y at j1 = home = 90 deg)
    h = Hints(dh=DHSettings(convention="modified"), joints={
        "j2": JointHint(type="revolute", parent="l1", child="l2", dh=DHHint(a=0.5)),
        "j1": JointHint(type="revolute", parent="l0", child="l1", dh=DHHint(), home=math.pi / 2)})
    msgs: list[str] = []
    assert dh_chain_order(h.joints, msgs) == ["j1", "j2"] and msgs == []
    ax = dh_axes(h, msgs)
    assert np.allclose(ax["j1"][0], 0) and np.allclose(ax["j2"][0], [0, 0.5, 0])
    assert np.allclose(ax["j2"][1], [0, 0, 1])
    # broken chain: file order, with a message
    h.joints["j2"].parent = "elsewhere"
    assert dh_chain_order(h.joints, msgs) == ["j2", "j1"] and "file" in msgs[0]


# ---------------------------------------------------------------- hint precedence (UR5)
@pytest.fixture(scope="module")
def ur5_dh_det(ur5_model_meshes):
    return detect_joints(ur5_model_meshes, load_hints(UR5_DH), ignore_kinematics=True)


def test_dh_hint_beats_geometry(ur5_model_meshes, ur5_dh_det):
    det = ur5_dh_det
    assert all(j.axis_source == "hint: DH" and j.confidence == 1.0 for j in det.joints)
    c = compare_detections(from_tecnomatix(ur5_model_meshes), det)
    assert c.max_angle < 0.001 and c.max_pos < 0.002              # (b): DH = Tecnomatix
    # (a): the simplified CAD's wrist seats are 0.2-0.4 mm off the real (DH) axes
    cad = {j.ref.name: j.cad_mm for j in c.joints}
    assert max(cad[n] for n in ("Base", "Shoulder", "Elbow")) < 0.1
    assert 0.15 < cad["Wrist1"] < 0.25 and cad["Wrist3"] > 0.3 and not c.passed(0.1, 0.1)
    # the DH frame origin is kept as the axis point (not moved to the contact)
    shoulder = next(j for j in det.joints if j.name == "Shoulder")
    assert np.allclose(shoulder.axis_point, [0, 0, 0.089159], atol=1e-9)


def test_axis_point_and_axis_only_hints(ur5_model_meshes):
    h = load_hints(UR5_STRUCT)
    h.joints["Wrist1"].axis_point = (0.0, 0.0, 0.906409)          # position only
    h.joints["Elbow"].axis = (0.0, -1.0, 0.01)                    # direction only (tilted)
    det = detect_joints(ur5_model_meshes, h, ignore_kinematics=True)
    j = {x.name: x for x in det.joints}
    w1 = j["Wrist1"]
    assert w1.axis_source == "hint: axis_point, direction from geometry"
    assert np.allclose(w1.axis_point, [0, 0, 0.906409]) and abs(w1.axis_dir[1]) > 0.99999
    el = j["Elbow"]
    assert el.axis_source == "hint: axis, position from geometry"
    assert np.allclose(el.axis_dir, np.array([0, -1, 0.01]) / np.linalg.norm([0, -1, 0.01]))
    assert abs(el.axis_point[2] - 0.51416) < 1e-4                  # geometry position
    assert {j["Base"].axis_source, j["Shoulder"].axis_source} == {"geometry"}


# ---------------------------------------------------------------- rigid-part merging
def _part(path, surfaces, name=None):
    shapes = [SimpleNamespace(mesh=SimpleNamespace(vertices=V, triangles=T, normals=N),
                              world_transform=np.eye(4)) for V, T, N in surfaces]
    return SimpleNamespace(path=path, name=name or path.rsplit("/", 1)[-1], shapes=shapes,
                           link=None)


def _model(parts):
    return SimpleNamespace(parts=parts, kinematics=None, segments=[], source="synthetic.jt")


def test_spacer_merged_one_joint_left():
    """base | spacer ring | rotor, all coaxial and loose: the ring is an idle DOF."""
    parts = [_part("/r/base.part", cylinder((0, 0, 0), (0, 0, 1), 0.05, 0.0, 0.1)
                   + box((-0.2, -0.2, -0.02), (0.2, 0.2, 0))),
             _part("/r/ring.part", cylinder((0, 0, 0), (0, 0, 1), 0.05, 0.1, 0.11)),
             _part("/r/rotor.part", cylinder((0, 0, 0), (0, 0, 1), 0.05, 0.11, 0.3))]
    det = detect_joints(_model(parts))
    assert any("spacer" in m for m in det.messages)
    assert len(det.links) == 2 and len(det.joints) == 1
    j = det.joints[0]
    assert j.type == "revolute" and np.allclose(np.abs(j.axis_dir), [0, 0, 1])
    assert sum(len(l.part_paths) for l in det.links) == 3


def test_parts_in_sub_assemblies_are_not_merged():
    parts = [_part("/r/a.asm/base.part", cylinder((0, 0, 0), (0, 0, 1), 0.05, 0.0, 0.1)
                   + box((-0.2, -0.2, -0.02), (0.2, 0.2, 0))),
             _part("/r/b.asm/ring.part", cylinder((0, 0, 0), (0, 0, 1), 0.05, 0.1, 0.11)),
             _part("/r/c.asm/rotor.part", cylinder((0, 0, 0), (0, 0, 1), 0.05, 0.11, 0.3))]
    det = detect_joints(_model(parts))
    assert not any("merg" in m for m in det.messages)
    assert [l.name for l in det.links] == ["a", "b", "c"] and len(det.joints) == 2


def test_locked_contact_is_rigid():
    """With the consistency gate at 101 %, any coaxial contact counts as locked."""
    parts = [_part("/r/base.part", cylinder((0, 0, 0), (0, 0, 1), 0.05, 0.0, 0.1)
                   + box((-0.2, -0.2, -0.02), (0.2, 0.2, 0))),
             _part("/r/cap.part", cylinder((0, 0, 0), (0, 0, 1), 0.05, 0.1, 0.2))]
    det = detect_joints(_model(parts), params=GeoParams(min_contact_consistency=1.01))
    assert any("merged" in m and "rigid" in m for m in det.messages)
    assert len(det.links) == 1 and det.method == "none"


# ---------------------------------------------------------------- seats -> axis, CAD metric
def test_enclosing_circle_center():
    a = np.array([0, 0, 1.0])
    assert np.allclose(enclosing_circle_center(np.array([[1.0, 2, 3]]), a), [1, 2, 3])
    two = np.array([[0, 0, 0], [0.2, 0, 5]])          # offset along the axis is ignored
    c = enclosing_circle_center(two, a)
    assert np.allclose(c[:2], [0.1, 0])
    tri = np.array([[1, 0, 0], [-0.5, math.sqrt(3) / 2, 0], [-0.5, -math.sqrt(3) / 2, 0],
                    [0.1, 0.1, 0]])                   # interior point does not matter
    assert np.allclose(enclosing_circle_center(tri, a)[:2], 0, atol=1e-12)


def test_cad_metric_from_surfaces():
    z = np.array([0, 0, 1.0])
    ref = Detection("tecnomatix", [DetectedLink("a", part_paths=["p"]),
                                   DetectedLink("b", part_paths=["q"])],
                    [DetectedJoint("j", "revolute", "a", "b", np.zeros(3), z)])
    surf = [("a", np.array([5e-5, 0, 0]), z), ("b", np.array([-5e-5, 0, 0]), z)]
    test = Detection("geometry", [DetectedLink("A", part_paths=["p"]),
                                  DetectedLink("B", part_paths=["q"])],
                     [DetectedJoint("J", "revolute", "A", "B", np.array([0, 2e-4, 0]), z,
                                    location=np.zeros(3), surfaces=surf)])
    c = compare_detections(ref, test)
    j = c.joints[0]
    assert j.cad_n == 2 and j.cad_deg == pytest.approx(0)
    assert j.cad_mm == pytest.approx(math.hypot(0.05, 0.2), rel=1e-9)
    assert j.pos_mm == pytest.approx(0.2)
    assert not c.passed(0.1, 0.1) and c.passed(0.1, 0.25)


# ---------------------------------------------------------------- flattened UR5
@pytest.fixture(scope="module")
def ur5_flat(ur5_model_meshes):
    flat, id_map = flatten_assembly(ur5_model_meshes)
    ref = remap_parts(from_tecnomatix(ur5_model_meshes), id_map)
    return flat, ref, detect_joints(flat)


def test_flatten_assembly(ur5_model_meshes, ur5_flat):
    flat, ref, _ = ur5_flat
    assert flat.kinematics is None and flat.properties == {}
    assert all(p.link is None and p.path.count("/") == 2 for p in flat.parts)
    assert len(flat.root.children) == len(ur5_model_meshes.parts) == 18
    # the Tecnomatix reference, remapped, refers to exactly the flattened part ids
    assert sorted(p for l in ref.links for p in l.part_paths) == sorted(part_ids(flat))


def test_flattened_ur5_geometry_only(ur5_flat):
    """No link nodes, no Tx data: 18 parts -> 9 links; the 6 real joints are found with
    the same axes as with the assembly tree; 2 extra revolutes about the two arm tubes'
    axes (geometrically a tube seated in a round socket turns freely)."""
    _, ref, det = ur5_flat
    assert det.method == "geometry" and len(det.links) == 9 and len(det.joints) == 8
    assert sum(m.startswith("merged") and "rigid: coaxial" in m for m in det.messages) == 6        # the 6 joint lids
    assert sum(m.startswith("merged") and "spacer" in m for m in det.messages) == 3                # 2 tubes, 1 disc
    c = compare_detections(ref, det)
    assert all(j.test is not None and j.type_ok for j in c.joints)
    assert c.passed(0.1, 0.1) and c.max_cad_pos < 0.081
    assert len(c.extra) == 2 and all(abs(j.axis_dir[2]) > 0.9999 for j in c.extra)
    # every detected link holds parts of one Tecnomatix link, except the 2 mm disc
    # (cylinder1), which went to the WRIST1 side of the Wrist2 joint
    ref_of = {p: l.name for l in ref.links for p in l.part_paths}
    mixed = [sorted({ref_of[p] for p in l.part_paths}) for l in det.links
             if len({ref_of[p] for p in l.part_paths}) > 1]
    assert mixed == [["WRIST1", "WRIST2"]]


@pytest.mark.skipif(not (UR5 / "UR5.jt").exists(), reason="UR5 sample not present")
def test_cli_flatten_tree(tmp_path):
    out = io.StringIO()
    rc = main(["detect", str(UR5), "--flatten-tree", "--compare", "-o", str(tmp_path / "f.md")],
              out=out)
    text = out.getvalue()
    assert rc == 0, text
    assert "Assembly tree flattened: 18 parts" in text and "6/6 joints found, 2 extra" in text
    assert "assembly tree flattened" in (tmp_path / "f.md").read_text(encoding="utf-8")
