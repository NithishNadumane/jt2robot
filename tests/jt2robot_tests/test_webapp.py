"""Upload page: logic (jt2robot.webapp) and the Streamlit page (app.py, via AppTest)."""

from __future__ import annotations

import io
import typing
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

from jt2robot import webapp
from jt2robot.oneshot import BuildError, ErrorKind, build_session
from jt2robot.pipeline import open_session
from jt2robot.robot_yaml import load

from .conftest import ROOT, UR5, UR5_HINTS
from .test_oneshot import _jt_header, _syn_model

needs_ur5 = pytest.mark.skipif(not (UR5 / "UR5.jt").exists(), reason="UR5 sample not present")


def _cojt_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for f in UR5.iterdir():
            z.write(f, f"UR5.cojt/{f.name}")
    return buf.getvalue()


@pytest.fixture
def syn_state(tmp_path) -> webapp.AppState:
    """A geometry-detected synthetic robot (base -> turret -> arm), as after an upload."""
    m = _syn_model()
    res = build_session(open_session(m.source, model=m), tmp_path / "out")
    return webapp.AppState(work=tmp_path, result=res)


def _urdf_joints(state) -> dict[str, str]:
    root = ET.parse(state.result.urdf).getroot()
    return {j.get("name"): j.get("type") for j in root.findall("joint")}


# ---------------------------------------------------------------- upload
@needs_ur5
def test_start_with_cojt_zip_and_hints(tmp_path):
    st = webapp.start("UR5_cojt.zip", _cojt_zip(), "ur5.hints.yaml", UR5_HINTS.read_bytes(),
                      work=tmp_path / "w")
    try:
        assert st.desc.robot.name == "ur5"                 # "_cojt" dropped
        info = webapp.model_info(st)
        assert info["JT version"] == "10.0" and info["Kinematics from"] == "tecnomatix"
        assert info["Hints"] == "ur5.hints.yaml"
        assert info["Links"] == "7" and info["Parts"] == "18"
        assert st.result.ok and webapp.low_confidence(st) == []
        for k in ("robot.yaml", "urdf", "zip", "report"):
            assert st.file_bytes(k)
        assert b"package://ur5_description/" in st.file_bytes("urdf")
        rows = webapp.joint_rows(st.desc)
        assert len(rows) == 6 and not any(r["needs review"] for r in rows)
        assert {r["limits from"] for r in rows} <= {"JT, hint", "hint"}   # no placeholders
    finally:
        st.close()
    assert not (tmp_path / "w").exists()


def test_start_rejects_other_file_types(tmp_path):
    with pytest.raises(BuildError) as ei:
        webapp.start("robot.step", b"ISO-10303-21;", work=tmp_path / "w")
    assert ei.value.kind == "no_jt"


def test_start_unsupported_version_cleans_up(tmp_path):
    with pytest.raises(BuildError) as ei:
        webapp.start("old.jt", _jt_header(7, 2), work=tmp_path / "w")
    assert ei.value.kind == "unsupported_version"
    title, detail, todo = webapp.explain(ei.value)
    assert title == "Unsupported JT version" and "7.2" in detail and "JT 10" in todo
    assert not (tmp_path / "w").exists()


def test_start_bad_hints(tmp_path):
    with pytest.raises(BuildError) as ei:
        webapp.start("r.jt", _jt_header(10), "h.yaml", b"joints: [unclosed", work=tmp_path / "w")
    assert ei.value.kind == "hints" and "h.yaml" in str(ei.value)


def test_every_error_kind_is_explained():
    for kind in typing.get_args(ErrorKind):
        title, _, todo = webapp.explain(BuildError(kind, "x"))
        assert title and todo and title != "Build failed", kind


def test_save_upload_strips_folders(tmp_path):
    p = webapp.save_upload("../../evil/robot.jt", b"x", tmp_path / "u")
    assert p == tmp_path / "u" / "robot.jt" and p.read_bytes() == b"x"


# ---------------------------------------------------------------- tables
def test_joint_rows_flags_low_confidence(syn_state):
    rows = webapp.joint_rows(syn_state.desc, threshold=1.01)
    assert rows and all(r["needs review"] for r in rows)
    assert all(r["source"] == "geometry" for r in rows)
    assert all(r["limits from"] == "default" for r in rows)
    assert not any(r["needs review"] for r in webapp.joint_rows(syn_state.desc, threshold=0.0))
    links = webapp.link_rows(syn_state)
    assert [l["name"] for l in links] == [l.name for l in syn_state.desc.links]
    assert all(l["triangles"] > 0 for l in links)


# ---------------------------------------------------------------- edits
def test_set_type_fixed_merges_and_regenerates(syn_state):
    j0, j1 = [j.name for j in syn_state.desc.joints]
    n_links = len(syn_state.desc.links)
    msg = webapp.edit(syn_state, "set_type", j1, "fixed")
    assert "fixed" in msg
    assert [j.name for j in syn_state.desc.joints] == [j0]
    assert len(syn_state.desc.links) == n_links - 1
    assert j1 not in _urdf_joints(syn_state)              # files re-generated
    saved = load(syn_state.result.robot_yaml)
    assert len(saved.review) == 1 and saved.review[0].op == "set_type"
    with pytest.raises(ValueError, match="last movable joint"):
        webapp.edit(syn_state, "set_type", j0, "fixed")


def test_confirm_and_confirm_all(syn_state):
    j0, j1 = [j.name for j in syn_state.desc.joints]
    webapp.edit(syn_state, "confirm", j0)
    assert syn_state.desc.joint(j0).confirmed and not syn_state.desc.joint(j1).confirmed
    assert "1 joint" in webapp.edit(syn_state, "confirm_all", "")
    assert all(j.confirmed for j in syn_state.desc.joints)
    assert webapp.edit(syn_state, "confirm_all", "") == "every joint is already confirmed"
    assert webapp.low_confidence(syn_state) == []
    assert all(j.confirmed for j in load(syn_state.result.robot_yaml).joints)


def test_renames(syn_state):
    j0 = syn_state.desc.joints[0].name
    l1 = syn_state.desc.links[1].name
    webapp.edit(syn_state, "rename_joint", j0, "  turret_joint ")
    webapp.edit(syn_state, "rename_link", l1, "turret_body")
    assert syn_state.desc.joints[0].name == "turret_joint"
    assert syn_state.desc.links[1].name == "turret_body"
    assert "turret_joint" in _urdf_joints(syn_state)
    assert (syn_state.result.package / "meshes" / "visual" / "turret_body.dae").is_file()
    with pytest.raises(ValueError, match="already used"):
        webapp.edit(syn_state, "rename_link", "turret_body", syn_state.desc.links[0].name)
    with pytest.raises(ValueError, match="empty"):
        webapp.edit(syn_state, "rename_joint", "turret_joint", " ")
    with pytest.raises(ValueError, match="no joint"):
        webapp.edit(syn_state, "confirm", "nope")
    assert len(syn_state.log) == 2


def test_limits_then_revolute(syn_state):
    j = syn_state.desc.joints[0].name
    assert syn_state.desc.joint(j).type == "continuous"   # geometry: no limits
    msg = webapp.edit(syn_state, "set_type", j, "revolute")
    assert "written as continuous" in msg
    with pytest.raises(ValueError, match="below upper"):
        webapp.edit(syn_state, "set_limits", j, {"lower": 1.0, "upper": -1.0})
    webapp.edit(syn_state, "set_limits", j, {"lower": -2.0, "upper": 2.0, "effort": 50.0})
    jj = syn_state.desc.joint(j)
    assert jj.type == "revolute" and (jj.limits.lower, jj.limits.upper) == (-2.0, 2.0)
    assert jj.limits.effort == 50.0 and jj.limits.source["effort"] == "review"
    assert _urdf_joints(syn_state)[j] == "revolute"


# ---------------------------------------------------------------- the page
APP = str(ROOT / "app.py")


def _app_test():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(APP, default_timeout=120)


def test_page_empty():
    at = _app_test().run()
    assert not at.exception
    assert at.title[0].value == "JT to robot.yaml + URDF"
    assert any("Upload a JT file" in m.value for m in at.markdown)


def test_page_shows_error():
    at = _app_test()
    at.session_state["error"] = webapp.explain(BuildError("brep_only", "no triangles"))
    at.run()
    assert not at.exception
    assert "Only B-rep geometry" in at.error[0].value
    assert "tessellation" in at.info[0].value


def test_page_with_model_and_edit(syn_state):
    at = _app_test()
    syn_state.threshold = 1.01                     # every joint "needs review"
    at.session_state["app"] = syn_state
    at.run()
    assert not at.exception
    assert any("need review" in w.value for w in at.warning)
    assert len(at.dataframe) >= 2                  # joints + checks
    labels = [b.label for b in at.button]
    for want in ("Set type", "Rename", "Confirm joint", "Confirm all"):
        assert want in labels
    next(b for b in at.button if b.label == "Confirm all").click().run()
    assert not at.exception
    assert any("confirmed 2 joint(s)" in s.value for s in at.success)
    assert all(j.confirmed for j in syn_state.desc.joints)
    assert any("No joint needs review" in s.value for s in at.success)
