"""Hint-file structure options, prismatic/fixed frames, detection comparison, CLI."""

from __future__ import annotations

import io

import numpy as np
import pytest
from pydantic import ValidationError

from jt2robot.cli import main
from jt2robot.detect import Detection, DetectedJoint, DetectedLink, from_tecnomatix
from jt2robot.detect_compare import compare_detections, joint_rows, markdown_table
from jt2robot.frames import compute_frames, forward_kinematics
from jt2robot.hints import JointHint, load_hints

from .conftest import ROOT, UR5

UR5_STRUCT = ROOT / "hints" / "ur5_structure.hints.yaml"


# ---------------------------------------------------------------- hints
def test_extends_merges_mappings(tmp_path):
    (tmp_path / "base.yaml").write_text(
        "source: base\njoints:\n  J1: {name: a, effort: 5}\nlinks:\n  L: {mass: 2}\n"
        "interfaces: [{name: t, link: L}]\n", encoding="utf-8")
    (tmp_path / "top.yaml").write_text(
        "extends: base.yaml\njoints:\n  J1: {parent: P, child: L}\n  J2: {parent: L, child: M}\n"
        "links:\n  L: {parts: [x.asm]}\n", encoding="utf-8")
    h = load_hints(tmp_path / "top.yaml")
    assert h.source == "base" and h.joints["J1"].name == "a" and h.joints["J1"].effort == 5
    assert h.joints["J1"].parent == "P" and set(h.structural_joints()) == {"J1", "J2"}
    assert h.links["L"].mass == 2 and h.links["L"].parts == ["x.asm"]
    assert [i.name for i in h.interfaces] == ["t"]


def test_extends_cycle_is_an_error(tmp_path):
    (tmp_path / "a.yaml").write_text("extends: b.yaml\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="circular"):
        load_hints(tmp_path / "a.yaml")


def test_ur5_structure_hints_file():
    h = load_hints(UR5_STRUCT)
    assert list(h.structural_joints()) == ["Base", "Shoulder", "Elbow", "Wrist1", "Wrist2", "Wrist3"]
    assert h.joints["Elbow"].name == "elbow_joint" and h.joints["Elbow"].effort == 150
    assert h.links["Gound"].parts == ["Gound.asm"] and h.links["Gound"].name == "base_link"


def test_joint_hint_type_validated():
    with pytest.raises(ValidationError):
        JointHint(type="ball")


# ---------------------------------------------------------------- frames
def test_frames_prismatic_and_fixed():
    det = Detection(method="geometry", links=[DetectedLink("a"), DetectedLink("b"), DetectedLink("c")],
                    joints=[
        DetectedJoint("slide", "prismatic", "a", "b", np.array([0.0, 0, 0.5]), np.array([1.0, 0, 0]),
                      home=0.2, method="geometry"),
        DetectedJoint("glue", "fixed", "b", "c", np.array([0.3, 0.1, 0.6]), np.array([0, 0, 1.0]),
                      method="geometry")])
    fr = compute_frames(det)
    # zero pose = stored pose moved back by the home value along the axis
    assert np.allclose(fr.links["b"].motion[:3, 3], [-0.2, 0, 0])
    assert np.allclose(fr.links["c"].motion, fr.links["b"].motion)        # rigidly attached
    # fixed child frame sits at its attachment point (carried to the zero pose)
    assert np.allclose(fr.links["c"].frame[:3, 3], [0.1, 0.1, 0.6])
    fk = forward_kinematics(det, fr, {"slide": 0.2})
    for n in ("b", "c"):        # q = home reproduces the stored geometry
        assert np.allclose(fk[n], np.linalg.inv(fr.links[n].motion) @ fr.links[n].frame)


# ---------------------------------------------------------------- comparison
def test_compare_with_itself_and_sign(ur5_model):
    ref = from_tecnomatix(ur5_model)
    c = compare_detections(ref, ref)
    assert c.max_angle == 0 and c.max_pos < 1e-9
    # Tecnomatix joints carry no CAD surfaces: metric (a) cannot be measured -> no pass
    assert all(j.cad_n == 0 and j.cad_mm is None for j in c.joints) and not c.passed(1, 1)
    flipped = from_tecnomatix(ur5_model)
    flipped.joints[2].axis_dir = -flipped.joints[2].axis_dir
    flipped.joints[3].parent, flipped.joints[3].child = flipped.joints[3].child, flipped.joints[3].parent
    c = compare_detections(ref, flipped)
    assert [j.sign for j in c.joints] == [1, 1, -1, 1, 1, 1] and c.joints[3].reversed
    assert c.max_angle < 1e-6 and c.max_pos < 1e-6                # signs are not errors


def test_compare_missing_joint(ur5_model):
    ref = from_tecnomatix(ur5_model)
    test = from_tecnomatix(ur5_model)
    del test.joints[1]
    c = compare_detections(ref, test)
    assert c.joints[1].test is None and not c.passed(1, 1)
    rows = joint_rows(c)
    assert rows[2][1] == "NOT FOUND"
    md = markdown_table(rows, {4})
    assert md.splitlines()[1].startswith("|---|---|") and "---:" in md


# ---------------------------------------------------------------- CLI
needs_ur5 = pytest.mark.skipif(not (UR5 / "UR5.jt").exists(), reason="UR5 sample not present")


@needs_ur5
def test_cli_detect_compare(tmp_path):
    out = io.StringIO()
    rc = main(["detect", str(UR5), "--ignore-kinematics", "--compare", "--pos-tol", "0.5",
               "-o", str(tmp_path / "cmp.md")], out=out)
    text = out.getvalue()
    assert rc == 0, text
    assert "Detection method: geometry" in text and "6/6 joints found" in text and "PASS" in text
    md = (tmp_path / "cmp.md").read_text(encoding="utf-8")
    assert md.count("| revolute/revolute |") == 6
    out = io.StringIO()
    # (a) vs CAD is at most 0.08 mm (half the spread of the Wrist2 CAD seats)
    assert main(["detect", str(UR5), "--ignore-kinematics", "--compare"], out=out) == 0
    out = io.StringIO()
    assert main(["detect", str(UR5), "--ignore-kinematics", "--compare", "--pos-tol", "0.05"],
                out=out) == 1
    assert "FAIL" in out.getvalue()


@needs_ur5
def test_cli_convert_ignore_kinematics(tmp_path):
    out = io.StringIO()
    rc = main(["convert", str(UR5), "--hints", str(UR5_STRUCT), "--ignore-kinematics",
               "-o", str(tmp_path)], out=out)
    text = out.getvalue()
    assert rc == 0, text
    assert "kinematics from hint" in text and "max deviation 0.0000 mm" in text
    assert (tmp_path / "robot.yaml").exists() and (tmp_path / "meshes" / "visual").is_dir()
