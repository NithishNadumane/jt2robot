"""Review step (FR-5): confidence flags, review edits, replay on convert (FR-10)."""

from __future__ import annotations

import io
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from jt2robot.build import build_description
from jt2robot.cli import main
from jt2robot.detect import _link_mesh, detect_joints
from jt2robot.detect_compare import flatten_assembly
from jt2robot.flags import FlagParams, flag_joints
from jt2robot.geodetect import GeometryAnalysis
from jt2robot.hints import Hints, InterfaceHint, JointHint, LinkHint, lookup
from jt2robot.review import apply_edit, apply_review, find_part, make_edit, part_hashes
from jt2robot.robot_yaml import load

from .conftest import UR5
from .geo_shapes import box, cylinder

needs_ur5 = pytest.mark.skipif(not (UR5 / "UR5.jt").exists(), reason="UR5 sample not present")


# ---------------------------------------------------------------- synthetic robot
def _part(path, surfaces):
    shapes = [SimpleNamespace(mesh=SimpleNamespace(vertices=V, triangles=T, normals=N),
                              world_transform=np.eye(4)) for V, T, N in surfaces]
    return SimpleNamespace(path=path, name=path.rsplit("/", 1)[-1], shapes=shapes, link=None,
                           world_transform=np.eye(4))


def synthetic():
    """base -revolute(z)-> turret -revolute(x, hinge)-> arm; plus a loose cover part."""
    parts = [
        _part("/r/base.asm/foot.part", cylinder((0, 0, 0), (0, 0, 1), 0.05, 0.0, 0.1)
              + box((-0.2, -0.2, -0.02), (0.2, 0.2, 0))),
        _part("/r/turret.asm/t.part", cylinder((0, 0, 0), (0, 0, 1), 0.05, 0.1, 0.2)),
        _part("/r/turret.asm/cap.part", box((-0.03, -0.03, 0.2), (0.03, 0.03, 0.22))),
        _part("/r/arm.asm/a.part", cylinder((0, 0, 0.25), (1, 0, 0), 0.03, 0.05, 0.15)),
        _part("/r/arm.asm/b.part", cylinder((0, 0, 0.25), (1, 0, 0), 0.03, 0.15, 0.3)),
    ]
    # hinge: turret block between x = -0.05 .. 0.05 holding the arm's axle
    parts[1].shapes += _part("/x", cylinder((0, 0, 0.25), (1, 0, 0), 0.03, -0.05, 0.05)).shapes
    return SimpleNamespace(parts=parts, kinematics=None, segments=[], source="synthetic.jt",
                           version="test", units="m")


@pytest.fixture
def syn():
    m = synthetic()
    det = detect_joints(m)
    assert [(j.parent, j.child, j.type) for j in det.joints] == [
        ("base", "turret", "revolute"), ("turret", "arm", "revolute")]
    return m, det, part_hashes(m)


def test_part_hashes_change_with_geometry():
    m = synthetic()
    h1 = part_hashes(m)
    assert len(set(h1.values())) == len(h1) == 5
    m.parts[3].shapes[0].mesh.vertices = m.parts[3].shapes[0].mesh.vertices + [0, 0, 1e-5]
    h2 = part_hashes(m)
    assert [k for k in h1 if h1[k] != h2[k]] == ["/r/arm.asm/a.part"]


def test_review_edits_and_replay(syn):
    m, det, hashes = syn
    desc = build_description(m, detection=det)
    edits = []

    def do(op, target, value=None):
        nonlocal desc
        e = make_edit(desc, det, hashes, op, target, value, f"{op} {target}")
        assert apply_edit(det, e) is None
        edits.append(e)
        desc = build_description(m, detection=det)

    do("rename_link", "turret", "body")
    do("rename_joint", "turret_arm_joint", "hinge")
    do("set_limits", "hinge", {"lower": -1.0, "upper": 1.5, "effort": 7.0})
    do("set_home", "hinge", 0.25)
    do("set_axis", "hinge", (-1.0, 0.0, 0.0))
    do("confirm", "base_turret_joint")
    h = desc.joint("hinge")
    assert h.type == "revolute" and (h.limits.lower, h.limits.upper, h.limits.effort) == (-1, 1.5, 7)
    assert h.limits.source["effort"] == "review" and h.home == 0.25 and h.confirmed
    assert h.source.method == "review" and "renamed to hinge" in h.source.detail
    assert np.allclose(h.axis, [-1, 0, 0])
    assert desc.joint("base_turret_joint").confirmed and desc.link("body") is not None
    do("move_part", "body", "a.part")                 # arm part a -> turret link
    assert len(desc.link("body").source_ids) == 3
    do("set_type", "base_turret_joint", "fixed")      # merges turret into base
    assert [l.name for l in desc.links] == ["base", "arm"] and len(desc.joints) == 1
    assert desc.joint("hinge").parent == "base"
    assert any("set to fixed" in x for x in desc.link("base").review)

    # replay the log on a fresh detection: same result (FR-10)
    det2 = detect_joints(m)
    notes = apply_review(det2, edits, part_hashes(m))
    assert all(n.endswith("applied") for n in notes), notes
    d2 = build_description(m, detection=det2)
    assert [(l.name, sorted(l.source_ids)) for l in d2.links] == [
        (l.name, sorted(l.source_ids)) for l in desc.links]
    assert d2.joint("hinge").model_dump() == desc.joint("hinge").model_dump()


def test_replay_skips_edits_on_changed_parts(syn):
    m, det, hashes = syn
    desc = build_description(m, detection=det)
    e = make_edit(desc, det, hashes, "set_type", "turret_arm_joint", "fixed", "fix hinge")
    m2 = synthetic()
    m2.parts[4].shapes[0].mesh.vertices = m2.parts[4].shapes[0].mesh.vertices * 1.01
    det2 = detect_joints(m2)
    notes = apply_review(det2, [e], part_hashes(m2))
    assert "skipped" in notes[0] and "b.part" in notes[0] and len(det2.joints) == 2


def test_edit_errors(syn):
    m, det, hashes = syn
    desc = build_description(m, detection=det)
    with pytest.raises(KeyError, match="no joint"):
        make_edit(desc, det, hashes, "confirm", "nope")
    with pytest.raises(ValueError, match="unknown limit"):
        make_edit(desc, det, hashes, "set_limits", "turret_arm_joint", {"stiffness": 1})
    with pytest.raises(KeyError, match="ambiguous|not found"):
        find_part(det, "zzz.part")


# ---------------------------------------------------------------- flags
def test_weak_evidence_flags(syn):
    m, det, _ = syn
    j = det.joints[0]
    j.confidence, j.flags = 0.95, []
    j.contact_consistency, j.coverage, j.evidence = 0.5, (120.0, 360.0), []
    ga = GeometryAnalysis({l.name: _link_mesh(m, l) for l in det.links})
    flag_joints(m, SimpleNamespace(joints=[j], links=det.links), ga, FlagParams())
    assert j.confidence == 0.6 and len(j.flags) == 3
    assert any("50%" in f for f in j.flags) and any("120 deg" in f for f in j.flags)


def test_roll_flag_long_axle_only(syn):
    """The arm (a.part, length/diameter 1.7, seated coaxially in b.part) turns about
    its own length axis: flagged as a possible press-fit roll, which a reviewer
    confirms if it is a real roll joint. The turret (length/diameter 1.0) is not."""
    _, det, _ = syn
    base, hinge = det.joints
    assert not base.flags and base.confidence > 0.9
    assert hinge.confidence == 0.3 and "'a.part' is a long round part" in hinge.flags[0]
    assert "seated coaxially in 'b.part'" in hinge.flags[0]


# ---------------------------------------------------------------- hints by name
def test_lookup_by_hint_name_and_interface_note(syn):
    table = {"Gound": LinkHint(name="base_link", mass=4.0)}
    assert lookup(table, "base_link").mass == 4.0 and lookup(table, "x") is None
    m, det, _ = syn
    h = Hints(interfaces=[InterfaceHint(name="tool0", link="NOPE")],
              joints={"j": JointHint(name="hinge", effort=3.0)})
    desc = build_description(m, h, detection=det)
    assert desc.interfaces == [] and any("interface not written" in n for n in desc.notes)


# ---------------------------------------------------------------- UR5
@pytest.fixture(scope="module")
def flat_det(ur5_model_meshes):
    return detect_joints(flatten_assembly(ur5_model_meshes)[0])


@needs_ur5
def test_ur5_flags_only_the_tube_rolls(flat_det):
    low = [j for j in flat_det.joints if j.confidence < 0.5]
    assert len(low) == 2 and all(j.confidence == 0.3 for j in low)
    assert all("possible press-fit roll" in j.flags[0] for j in low)
    assert {("Over arm" in j.flags[0]) or ("rør" in j.flags[0]) for j in low} == {True}
    assert all(not j.flags for j in flat_det.joints if j not in low)


@needs_ur5
def test_ur5_tree_run_has_no_flags(ur5_model_meshes):
    det = detect_joints(ur5_model_meshes, ignore_kinematics=True)
    assert all(not j.flags and j.confidence > 0.9 for j in det.joints)


@needs_ur5
def test_cli_review_flattened_ur5(tmp_path):
    out = io.StringIO()
    assert main(["convert", str(UR5), "--flatten-tree", "-o", str(tmp_path)], out=out) == 0
    y = yaml.safe_load((tmp_path / "robot.yaml").read_text(encoding="utf-8"))
    low = sorted(y["joints"], key=lambda j: j["confidence"])[:2]
    assert all(j["confidence"] == 0.3 and j["confidence_notes"] for j in low)
    out = io.StringIO()
    assert main(["review", str(tmp_path / "robot.yaml")], out=out) == 0
    listing = out.getvalue()
    assert listing.index(low[0]["name"]) < listing.index("Links:")
    assert "possible press-fit roll" in listing
    out = io.StringIO()
    rc = main(["review", str(tmp_path / "robot.yaml"), "--type", low[0]["name"], "fixed",
               "--type", low[1]["name"], "fixed", "--confirm", "all"], out=out)
    assert rc == 0, out.getvalue()
    d = load(tmp_path / "robot.yaml")
    assert len(d.links) == 7 and len(d.joints) == 6 and all(j.confirmed for j in d.joints)
    assert [e.op for e in d.review][:2] == ["set_type", "set_type"]
    meshes = sorted(p.name for p in (tmp_path / "meshes" / "visual").iterdir())
    assert meshes == sorted(f"{l.name}.dae" for l in d.links)      # stale meshes removed
    # FR-10: convert again into the same folder keeps the edits
    out = io.StringIO()
    assert main(["convert", str(UR5), "--flatten-tree", "-o", str(tmp_path)], out=out) == 0
    assert f"{len(d.review)}/{len(d.review)} applied" in out.getvalue()
    d2 = load(tmp_path / "robot.yaml")
    assert [j.model_dump() for j in d2.joints] == [j.model_dump() for j in d.joints]
    # --discard-review starts over
    out = io.StringIO()
    assert main(["convert", str(UR5), "--flatten-tree", "--discard-review", "-o",
                 str(tmp_path)], out=out) == 0
    assert len(load(tmp_path / "robot.yaml").joints) == 8
