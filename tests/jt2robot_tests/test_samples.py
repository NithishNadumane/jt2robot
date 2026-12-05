"""All sample robots end to end (samples/<key>/, see samples/README.md), plus the
robot-agnostic fixes they led to: hinted stored pose for Tecnomatix joints, base link
from the mounting face, "no visible effect" flag, stale check_urdf logs.

The sample runs build every robot twice (normal and --flatten-tree), a few minutes
in all; deselect them with ``-m "not samples"``.
"""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

from jt2robot.benchmark import Sample, check_urdf_status, discover, natural_key, run
from jt2robot.detect import DetectedJoint, Detection, apply_home_hints, mounting_face_area
from jt2robot.flags import turn_symmetry
from jt2robot.geodetect import LinkMesh
from jt2robot.hints import Hints, JointHint

from .conftest import ROOT
from .geo_shapes import box, cylinder

SAMPLES = discover(ROOT / "samples", ROOT / "hints", ROOT / "validation" / "samples")


# ---------------------------------------------------------------- every sample
@pytest.fixture(scope="module", params=SAMPLES or [None], ids=lambda s: s.key if s else "none")
def sample_runs(request, tmp_path_factory):
    s: Sample | None = request.param
    if s is None:
        pytest.skip("no samples in samples/")
    out = tmp_path_factory.mktemp(s.key)
    return s, run(s, out / "normal"), run(s, out / "flat", flatten=True)


@pytest.mark.samples
def test_sample_builds_and_passes(sample_runs):
    s, r, _ = sample_runs
    assert r.error is None, r.error
    assert r.checks["FAIL"] == 0, r.failed_checks
    assert r.joints >= 1 and r.links == r.joints + 1      # a tree
    if r.source == "tecnomatix":
        assert r.needs_review == 0                          # explicit kinematics: confidence 1


@pytest.mark.samples
def test_sample_tool0_matches_reference(sample_runs):
    s, r, _ = sample_runs
    if s.reference is None:
        pytest.skip(s.reference_note or "no reference URDF")
    if s.hints is None:
        pytest.skip("no hints: joint names / tool0 frame not defined")
    assert r.tool0_mm is not None, r.tool0_note
    assert r.tool0_ok(1.0, 0.1), (r.tool0_mm, r.tool0_deg, r.missing_joints)


@pytest.mark.samples
def test_sample_flattened_tree(sample_runs):
    """Geometry only: still every file, at least the real joints, no failed check."""
    s, r, f = sample_runs
    assert f.error is None, f.error
    assert f.checks["FAIL"] == 0, f.failed_checks
    assert f.source == "geometry"
    assert f.movable >= r.movable


# ---------------------------------------------------------------- stored pose (home) hints
def _tx_det(homes):
    return Detection("tecnomatix", joints=[
        DetectedJoint(f"J{i}", "revolute", "a", "b", np.zeros(3), np.array([0, 0, 1.0]),
                      home=h, controller_name=f"j{i}") for i, h in enumerate(homes, 1)])


def test_home_hint_overrides_only_with_override():
    det = _tx_det([0.0, -1.5708])
    h = Hints(joints={"j1": JointHint(home=0.5),                         # no override: kept
                      "j2": JointHint(home=0.0, override=["home"])})     # override: used
    apply_home_hints(det, h)
    assert [j.home for j in det.joints] == [0.0, 0.0]
    assert any("kept the homePose" in m for m in det.messages)
    assert any("stored pose from hints" in m and "j2 -1.5708 -> +0.0000" in m
               for m in det.messages)


def test_home_hint_reaches_the_frames(tmp_path):
    """build_description uses the hinted home: zero pose = stored pose turned back."""
    from jt2robot.build import build_description
    from jt2robot.detect import DetectedLink
    det = Detection("tecnomatix", links=[DetectedLink("a"), DetectedLink("b", parent="a")],
                    joints=[DetectedJoint("J1", "revolute", "a", "b", np.zeros(3),
                                          np.array([0, 0, 1.0]), -3.0, 3.0, 1.0, 1.0,
                                          home=-1.0, controller_name="j1")])
    model = SimpleNamespace(parts=[], source="x.jt", version="10.0", units="m")
    apply_home_hints(det, Hints(joints={"j1": JointHint(home=0.25, override=["home"])}))
    desc = build_description(model, None, detection=det)
    assert desc.joints[0].home == 0.25


def test_tecnomatix_note_states_the_assumption():
    from jtreader.cojt_kinematics import Joint, Kinematics, Link
    from jt2robot.detect import from_tecnomatix
    kin = Kinematics(links=[Link(name="a"), Link(name="b", parent="a")],
                     joints=[Joint(name="J", parent="a", child="b", home=-1.5)])
    kin.joints[0].axis, kin.joints[0].origin = np.array([0, 0, 1.0]), np.zeros(3)
    det = from_tecnomatix(SimpleNamespace(kinematics=kin, parts=[]))
    assert any("stored pose assumed = the Tecnomatix homePose" in m for m in det.messages)


# ---------------------------------------------------------------- base link (mounting face)
def _mesh(name, surfaces):
    return LinkMesh.from_surfaces(name, surfaces)


def test_mounting_face_area():
    plate = _mesh("plate", box((-0.1, -0.1, 0.0), (0.1, 0.1, 0.02)))
    assert mounting_face_area(plate) == pytest.approx(0.04, rel=1e-6)
    # a tube lying on its side: only the thin bottom strip of its tessellation faces down
    tube = _mesh("tube", cylinder((0, 0, 0.5), (1, 0, 0), 0.03, 0.0, 0.3))
    assert mounting_face_area(tube) < 0.1 * mounting_face_area(plate)


def test_base_is_mounting_face_not_lowest_link():
    """A link hanging below the base (stretched arm) must not become the base."""
    from jt2robot.detect import _choose_root
    meshes = {"base": _mesh("base", box((-0.1, -0.1, 0.0), (0.1, 0.1, 0.1))),
              "wrist": _mesh("wrist", cylinder((1.0, 0, -0.05), (1, 0, 0), 0.04, 0.0, 0.1))}
    msgs: list[str] = []
    assert _choose_root(["wrist", "base"], meshes, None, [], lambda r: r, msgs) == "base"
    assert "flat face pointing down" in msgs[0]


# ---------------------------------------------------------------- no visible effect
def test_turn_symmetry():
    pin = _mesh("pin", cylinder((0, 0, 0), (0, 0, 1), 0.004, 0.0, 0.02))
    assert turn_symmetry(pin, np.zeros(3), np.array([0, 0, 1.0]), 2e-4) == 3
    lever = _mesh("lever", box((0.0, -0.01, 0.0), (0.2, 0.01, 0.02)))   # off-axis arm
    assert turn_symmetry(lever, np.zeros(3), np.array([0, 0, 1.0]), 2e-4) is None
    # same pin, but turning about a line beside it: not symmetric
    assert turn_symmetry(pin, np.array([0.05, 0, 0]), np.array([0, 0, 1.0]), 2e-4) is None


# ---------------------------------------------------------------- benchmark helpers
def test_natural_order():
    assert sorted(["ur20", "ur5e", "ur10", "ur5"], key=natural_key) == ["ur5", "ur5e", "ur10",
                                                                         "ur20"]


def test_check_urdf_status(tmp_path):
    log, urdf = tmp_path / "check.log", tmp_path / "r.urdf"
    s = Sample("x", tmp_path / "x.jt", check_urdf_log=log)
    assert check_urdf_status(Sample("x", tmp_path / "x.jt")) == "-"
    urdf.write_text("<robot/>")
    log.write_text("robot name is: x\n---------- Successfully Parsed XML ---------------\n")
    t = time.time()
    os.utime(urdf, (t - 100, t - 100))
    assert check_urdf_status(s, urdf) == "pass"
    os.utime(urdf, (t + 100, t + 100))                 # URDF newer than the log
    assert check_urdf_status(s, urdf) == "stale"
    log.write_text("Error: no root link\n")
    assert check_urdf_status(s) == "FAIL"


def test_discover_conventions(tmp_path):
    (tmp_path / "samples" / "bot2" / "Bot.cojt").mkdir(parents=True)
    (tmp_path / "samples" / "bot10").mkdir(parents=True)
    (tmp_path / "samples" / "bot10" / "b.jt").write_bytes(b"x")
    (tmp_path / "samples" / "empty").mkdir()
    (tmp_path / "hints").mkdir()
    (tmp_path / "hints" / "bot2.hints.yaml").write_text("{}")
    (tmp_path / "refs" / "bot10").mkdir(parents=True)
    (tmp_path / "refs" / "bot10" / "MISSING").write_text("bot10: not in this version")
    found = discover(tmp_path / "samples", tmp_path / "hints", tmp_path / "refs")
    assert [s.key for s in found] == ["bot2", "bot10"]
    assert found[0].hints is not None and found[0].reference is None
    assert found[1].reference_note == "bot10: not in this version"
