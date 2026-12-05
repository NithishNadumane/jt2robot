"""One-shot pipeline (``python -m jt2robot build`` / ``jt2robot.oneshot.build``)."""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

from jt2robot import oneshot
from jt2robot.cli import main
from jt2robot.oneshot import (DEFAULT_TAG, BuildError, build, build_session, fill_defaults,
                              needs_review, peek_version, read_model)
from jt2robot.pipeline import open_session
from jt2robot.robot_yaml import load
from jt2robot.schema import (Joint, JointSource, Limits, Link, Robot, RobotDescription,
                             SourceInfo)

from .conftest import UR5, UR5_HINTS
from .test_review import synthetic

needs_ur5 = pytest.mark.skipif(not (UR5 / "UR5.jt").exists(), reason="UR5 sample not present")


def _syn_model():
    m = synthetic()
    for p in m.parts:
        p.material = None
    return m


def _jt_header(major: int, minor: int = 0) -> bytes:
    """80-byte JT version string (spec 4.1.1) + byte order + junk."""
    v = f"Version {major}.{minor} JT".ljust(75).encode("ascii") + b" \n\r\n "
    assert len(v) == 80
    return v + b"\x00" + b"\x00" * 40


# ---------------------------------------------------------------- UR5 end to end
@pytest.fixture(scope="module")
def ur5_build(tmp_path_factory):
    if not (UR5 / "UR5.jt").exists():
        pytest.skip("UR5 sample not present")
    return build(UR5, hints=UR5_HINTS, out=tmp_path_factory.mktemp("build"))


@needs_ur5
def test_ur5_outputs(ur5_build):
    r = ur5_build
    assert r.robot_yaml == r.out / "robot.yaml" and r.robot_yaml.is_file()
    assert r.package == r.out / "ur5_description"
    assert r.urdf == r.package / "urdf" / "ur5.urdf" and r.urdf.is_file()
    for rel in ("package.xml", "CMakeLists.txt", "launch/display.launch.py",
                "config/ros2_controllers.yaml", "config/ur5.srdf", "urdf/ur5.urdf.xacro"):
        assert (r.package / rel).is_file(), rel
    assert r.report.is_file() and r.zip == r.out / "ur5.zip"
    names = zipfile.ZipFile(r.zip).namelist()
    for want in ("robot.yaml", "report.md", "ur5_description/urdf/ur5.urdf",
                 "ur5_description/package.xml"):
        assert want in names
    # every package:// mesh is in the zip too
    urdf = ET.parse(r.urdf).getroot()
    for m in urdf.iter("mesh"):
        assert m.get("filename").replace("package://", "") in names
    assert not any(n.endswith(".zip") for n in names)


@needs_ur5
def test_ur5_checks_pass(ur5_build):
    r = ur5_build
    status = {c.name: c.status for c in r.checks}
    assert set(status.values()) == {"PASS"}, r.checks
    assert r.ok and r.needs_review == [] and r.defaults == []
    assert r.desc.robot.source.kinematics == "tecnomatix"
    assert len(r.desc.joints) >= 6
    text = r.report.read_text(encoding="utf-8")
    assert text.index("## Needs review") < text.index("## Summary") < text.index("## Checks")
    assert "None: every joint" in text


@needs_ur5
def test_ur5_size_plausible(ur5_build):
    size = next(c for c in ur5_build.checks if c.name == "Size").detail
    reach = float(size.split("reach from the base axis ")[1].split(" m")[0])
    assert 0.8 < reach < 1.0                      # UR5: 0.85 m reach + wrist


@needs_ur5
def test_cli_build(tmp_path):
    out = io.StringIO()
    rc = main(["build", str(UR5), "--hints", str(UR5_HINTS), "-o", str(tmp_path)], out)
    text = out.getvalue()
    assert rc == 0, text
    assert "Needs review (confidence < 0.8, not confirmed): none" in text
    assert "PASS  URDF FK = robot.yaml FK" in text
    assert (tmp_path / "ur5.zip").is_file()


@needs_ur5
def test_build_replays_review_and_rebuild(tmp_path):
    """A second build into the same folder keeps the review edits (as convert does)."""
    r1 = build(UR5, hints=UR5_HINTS, out=tmp_path)
    from jt2robot.review import apply_edit, make_edit
    s = r1.session
    j = r1.desc.joints[0].name
    e = make_edit(r1.desc, s.det, s.hashes, "rename_joint", j, "renamed_joint", text="t")
    assert apply_edit(s.det, e) is None
    s.edits.append(e)
    r2 = build_session(s, tmp_path)
    assert r2.desc.joints[0].name == "renamed_joint"
    r3 = build(UR5, hints=UR5_HINTS, out=tmp_path)
    assert r3.desc.joints[0].name == "renamed_joint" and len(r3.desc.review) == 1
    r4 = build(UR5, hints=UR5_HINTS, out=tmp_path, keep_review=False)
    assert r4.desc.joints[0].name == j and r4.desc.review == []


# ---------------------------------------------------------------- synthetic (geometry)
def test_geometry_robot_without_hints(tmp_path):
    m = _syn_model()
    s = open_session(m.source, model=m)
    r = build_session(s, tmp_path)
    assert r.desc.robot.source.kinematics == "geometry"
    assert r.urdf.is_file() and r.zip.is_file()
    status = {c.name: c.status for c in r.checks}
    assert status["URDF structure"] == "PASS"
    assert status["URDF FK = robot.yaml FK"] == "PASS"
    assert status["Joint limits"] == "WARN"          # placeholders
    assert status["Inertials"] == "WARN"             # no masses
    # placeholders are tagged in robot.yaml and URDF has effort/velocity
    d = load(r.robot_yaml)
    for j in d.joints:
        if j.type != "fixed":
            assert j.limits.source["effort"] == DEFAULT_TAG
    for lim in ET.parse(r.urdf).getroot().iter("limit"):
        assert lim.get("effort") and lim.get("velocity")


def test_no_joints(tmp_path):
    m = _syn_model()
    m.parts = m.parts[:1]                           # one rigid body
    s = open_session(m.source, model=m)
    with pytest.raises(BuildError) as ei:
        build_session(s, tmp_path)
    assert ei.value.kind == "no_joints"
    assert "hints file" in str(ei.value)
    assert not (tmp_path / "robot.yaml").exists()


# ---------------------------------------------------------------- pieces
def _desc(joints: list[Joint]) -> RobotDescription:
    links = [Link(name="a")] + [Link(name=j.child) for j in joints]
    return RobotDescription(robot=Robot(name="r", base_link="a", source=SourceInfo(file="x.jt")),
                            links=links, joints=joints)


def _j(name, conf, typ="revolute", confirmed=False, **lim) -> Joint:
    return Joint(name=name, type=typ, parent="a", child=f"{name}_l", confidence=conf,
                 confirmed=confirmed, limits=Limits(**lim), source=JointSource(method="geometry"))


def test_fill_defaults():
    d = _desc([_j("r", 0.9, lower=-1, upper=1, velocity=2.0), _j("p", 0.9, "prismatic"),
               _j("f", 0.9, "fixed")])
    filled = fill_defaults(d)
    assert filled == ["r.effort", "p.velocity", "p.effort", "p.lower", "p.upper"]
    assert d.joints[0].limits.velocity == 2.0       # kept
    assert d.joints[1].limits.velocity == oneshot.DEFAULTS["prismatic"]["velocity"]
    assert d.joints[2].limits.effort is None        # fixed: nothing
    assert d.joints[1].limits.source["effort"] == DEFAULT_TAG
    assert any("placeholder" in n for n in d.notes)


def test_fill_defaults_prismatic_range_only_when_both_missing():
    d = _desc([_j("p1", 0.9, "prismatic"), _j("p2", 0.9, "prismatic", upper=0.3)])
    fill_defaults(d)
    p1, p2 = d.joints
    assert (p1.limits.lower, p1.limits.upper) == (-0.1, 0.1)
    assert p1.limits.source["lower"] == DEFAULT_TAG
    assert (p2.limits.lower, p2.limits.upper) == (None, 0.3)      # never only one side


def test_needs_review_threshold_and_confirmed():
    d = _desc([_j("a1", 0.95), _j("a2", 0.3), _j("a3", 0.79), _j("a4", 0.1, confirmed=True),
               _j("a5", 0.8)])
    assert [j.name for j in needs_review(d)] == ["a2", "a3"]
    assert [j.name for j in needs_review(d, 0.5)] == ["a2"]


def test_fk_check_catches_a_wrong_urdf(tmp_path):
    m = _syn_model()
    r = build_session(open_session(m.source, model=m), tmp_path)
    text = r.urdf.read_text(encoding="utf-8")
    j = next(x for x in r.desc.joints if x.type != "fixed")
    root = ET.parse(r.urdf).getroot()
    for el in root.findall("joint"):
        if el.get("name") == j.name:
            el.find("origin").set("xyz", "0.5 0 0")
    ET.ElementTree(root).write(r.urdf)
    assert oneshot._check_fk(r).status == "FAIL"
    r.urdf.write_text(text, encoding="utf-8")
    assert oneshot._check_fk(r).status == "PASS"


def test_mesh_check_catches_missing_file(tmp_path):
    m = _syn_model()
    r = build_session(open_session(m.source, model=m), tmp_path)
    next((r.package / "meshes" / "visual").glob("*.dae")).unlink()
    assert oneshot._check_meshes(r).status == "FAIL"


# ---------------------------------------------------------------- errors
def test_error_not_found(tmp_path):
    with pytest.raises(BuildError) as ei:
        build(tmp_path / "missing.jt", out=tmp_path / "o")
    assert ei.value.kind == "not_found"


def test_error_unsupported_version(tmp_path):
    f = tmp_path / "old.jt"
    f.write_bytes(_jt_header(7, 0))
    assert peek_version(f)[:2] == (7, 0)
    with pytest.raises(BuildError) as ei:
        read_model(f)
    assert ei.value.kind == "unsupported_version"
    assert "7.0" in str(ei.value) and "8, 9, 10" in str(ei.value)


def test_error_not_a_jt_file(tmp_path):
    f = tmp_path / "junk.jt"
    f.write_bytes(b"hello" * 40)
    with pytest.raises(BuildError) as ei:
        read_model(f)
    assert ei.value.kind == "unreadable" and "not a JT file" in str(ei.value)


def test_error_zip_without_jt(tmp_path):
    z = tmp_path / "x.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("readme.txt", "no jt here")
    with pytest.raises(BuildError) as ei:
        read_model(z)
    assert ei.value.kind == "no_jt"


def test_error_brep_only(tmp_path, monkeypatch):
    from jtreader import NoTessellationError
    f = tmp_path / "b.jt"
    f.write_bytes(_jt_header(10))

    def boom(*a, **k):
        raise NoTessellationError("b.jt contains no triangle (tessellated) geometry ... "
                                  "Re-export the JT file with tessellation turned on.")
    monkeypatch.setattr(oneshot, "read_jt", boom)
    with pytest.raises(BuildError) as ei:
        read_model(f)
    assert ei.value.kind == "brep_only" and "tessellation" in str(ei.value)


def test_cli_error_exit_codes(tmp_path):
    out = io.StringIO()
    assert main(["build", str(tmp_path / "nope.jt"), "-o", str(tmp_path / "o")], out) == 2
    assert "error (not_found)" in out.getvalue()
