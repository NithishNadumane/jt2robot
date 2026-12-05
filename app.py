"""Local upload page: JT file -> robot.yaml + URDF (ROS 2 package).

    streamlit run app.py          then open http://localhost:8501

Runs offline on localhost (.streamlit/config.toml). The logic lives in
jt2robot.webapp (tested without Streamlit); this file is only the page.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    from jt2robot import webapp
except ImportError:                                 # not installed: use the source tree
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from jt2robot import webapp

from jt2robot.oneshot import REVIEW_THRESHOLD, BuildError
from jt2robot.review import JOINT_TYPES

# Full-width widgets: Streamlit >= 1.46 uses width="stretch", older versions
# (e.g. Anaconda's 1.45) use_container_width=True.
WIDE = ({"width": "stretch"} if "width" in inspect.signature(st.button).parameters
        else {"use_container_width": True})

st.set_page_config(page_title="JT to robot.yaml + URDF", page_icon=":robot_face:", layout="wide")
ss = st.session_state
ss.setdefault("app", None)       # webapp.AppState of the current file
ss.setdefault("error", None)     # (title, detail, todo) of the last failure
ss.setdefault("msg", None)       # message of the last edit


# ---------------------------------------------------------------- sidebar: upload
with st.sidebar:
    st.header("1. Upload")
    up = st.file_uploader("JT file (.jt, or a .zip of a .cojt folder)",
                          type=list(webapp.UPLOAD_TYPES))
    hint_up = st.file_uploader("Hints (optional, .yaml)", type=list(webapp.HINT_TYPES))
    with st.expander("Options"):
        ignore = st.checkbox("Ignore the file's Tecnomatix kinematics",
                             help="Detect joints from the geometry even if the file carries "
                                  "kinematics.")
        threshold = st.slider("'Needs review' below confidence", 0.0, 1.0, REVIEW_THRESHOLD, 0.05)
    go = st.button("Build", type="primary", disabled=up is None, **WIDE)

if go and up is not None:
    if ss.app is not None:
        ss.app.close()
    ss.app, ss.error, ss.msg = None, None, None
    with st.spinner(f"Reading {up.name}, detecting joints, writing robot.yaml and URDF..."):
        try:
            ss.app = webapp.start(up.name, up.getvalue(),
                                  hint_up.name if hint_up else None,
                                  hint_up.getvalue() if hint_up else None,
                                  ignore_kinematics=ignore, threshold=threshold)
        except BuildError as exc:
            ss.error = webapp.explain(exc)
        except Exception as exc:                    # noqa: BLE001 - show, do not crash
            ss.error = ("Unexpected error", f"{type(exc).__name__}: {exc}",
                        "Please report this together with the file.")

st.title("JT to robot.yaml + URDF")

if ss.error:
    title, detail, todo = ss.error
    st.error(f"**{title}**\n\n{detail}")
    if todo:
        st.info(todo)

app: webapp.AppState | None = ss.app
if app is None:
    if not ss.error:
        st.markdown("Upload a JT file in the sidebar and press **Build**. You get `robot.yaml`, "
                    "a ROS 2 description package with a plain `.urdf`, and a validation report. "
                    "Joints come from the file's Tecnomatix kinematics if present, otherwise from "
                    "the geometry; review low-confidence joints here before using the URDF.")
    st.stop()

# ---------------------------------------------------------------- model info
info = webapp.model_info(app)
cols = st.columns(len(info))
for c, (k, v) in zip(cols, info.items()):
    c.metric(k, v)
for w in app.result.warnings:
    st.warning(w)
res = app.result
fails = [c for c in res.checks if c.status == "FAIL"]
warns = [c for c in res.checks if c.status == "WARN"]

low = webapp.low_confidence(app)
if low:
    st.warning(f"**{len(low)} joint(s) need review** (confidence < {app.threshold:g}, not "
               "confirmed): " + ", ".join(f"`{j.name}` ({j.confidence:.2f})" for j in low)
               + ". They are highlighted below.")
else:
    st.success("No joint needs review.")

# ---------------------------------------------------------------- joint table
st.header("2. Joints")
df = pd.DataFrame(webapp.joint_rows(app.desc, app.threshold))
HL = "background-color: rgba(255, 140, 0, 0.30)"
styled = df.style.apply(lambda r: [HL if r["needs review"] else ""] * len(r), axis=1) \
    .format({"lower": "{:+.4f}", "upper": "{:+.4f}", "velocity": "{:.3f}", "effort": "{:g}",
             "confidence": "{:.2f}"}, na_rep="-")
st.dataframe(styled, hide_index=True, **WIDE)
st.caption("'limits from': JT = the file, hint = hints file, default = placeholder (set it in "
           "a hints file), review = edited here.")

# ---------------------------------------------------------------- review edits
st.header("3. Review")
if ss.msg:
    st.success(ss.msg)
    ss.msg = None


def run_edit(op: str, target: str, value=None) -> None:
    with st.spinner("Applying the edit and re-generating every file..."):
        try:
            ss.msg = webapp.edit(app, op, target, value) + " (files re-generated)"
            ss.error = None
        except ValueError as exc:
            st.error(f"Edit not applied: {exc}")
            return
        except BuildError as exc:
            ss.error = webapp.explain(exc)
    st.rerun()


joints = [j.name for j in app.desc.joints if j.source.source_name]
low_names = {j.name for j in low}
left, right = st.columns(2)
with left:
    st.subheader("Joint")
    if joints:
        jn = st.selectbox("Joint", joints, format_func=lambda n: f"{n}  (needs review)"
                          if n in low_names else n)
        j = app.desc.joint(jn)
        st.caption(f"{j.type}, {j.parent} -> {j.child}, confidence {j.confidence:.2f}"
                   + (", confirmed" if j.confirmed else "")
                   + ("\n\n" + "\n\n".join(f"- {x}" for x in j.confidence_notes)
                      if j.confidence_notes else ""))
        a, b = st.columns([2, 1])
        new_type = a.selectbox("Type", JOINT_TYPES, index=JOINT_TYPES.index(j.type)
                               if j.type in JOINT_TYPES else 0,
                               help="'fixed' merges the child link into the parent link.",
                               key=f"type_{jn}")
        b.write("")
        if b.button("Set type", disabled=new_type == j.type, **WIDE):
            run_edit("set_type", jn, new_type)
        a, b = st.columns([2, 1])
        new_name = a.text_input("New joint name", value="", key=f"jname_{jn}")
        b.write("")
        if b.button("Rename", key="rename_joint", **WIDE):
            run_edit("rename_joint", jn, new_name)
        if j.type != "fixed":
            with st.expander("Limits (rad, rad/s, N m; m, m/s, N for prismatic)"):
                L = j.limits
                lc = st.columns(4)
                vals = {k: lc[i].number_input(k, value=getattr(L, k), format="%.4f",
                                              key=f"lim_{k}_{jn}")
                        for i, k in enumerate(("lower", "upper", "velocity", "effort"))}
                changed = {k: v for k, v in vals.items()
                           if v is not None and v != getattr(L, k)}
                if st.button("Set limits", disabled=not changed, **WIDE):
                    run_edit("set_limits", jn, changed)
        a, b = st.columns(2)
        if a.button("Confirm joint", disabled=j.confirmed, **WIDE):
            run_edit("confirm", jn)
        if b.button("Confirm all", **WIDE):
            run_edit("confirm_all", "")
    else:
        st.info("No editable joints.")
with right:
    st.subheader("Link")
    ln = st.selectbox("Link", [l.name for l in app.desc.links])
    a, b = st.columns([2, 1])
    new_link = a.text_input("New link name", value="", key=f"lname_{ln}")
    b.write("")
    if b.button("Rename", key="rename_link", **WIDE):
        run_edit("rename_link", ln, new_link)
    with st.expander("Links"):
        st.dataframe(pd.DataFrame(webapp.link_rows(app)), hide_index=True,
                     **WIDE)
if app.log:
    st.caption("Edits on this page: " + "; ".join(app.log)
               + ". They are stored in robot.yaml (`review:`), so `python -m jt2robot build` "
                 "into the same folder replays them.")

# ---------------------------------------------------------------- checks + downloads
st.header("4. Download")
verdict = "FAIL" if fails else "PASS with warnings" if warns else "PASS"
(st.error if fails else st.warning if warns else st.success)(
    f"Validation: **{verdict}** ({len(res.checks) - len(fails) - len(warns)} pass, "
    f"{len(warns)} warn, {len(fails)} fail)")
name = app.desc.robot.name
c1, c2, c3, c4 = st.columns(4)
c1.download_button("robot.yaml", app.file_bytes("robot.yaml"), "robot.yaml", "text/yaml",
                   **WIDE)
c2.download_button(f"{name}.urdf", app.file_bytes("urdf"), f"{name}.urdf", "application/xml",
                   **WIDE,
                   help="Meshes are referenced via package://; download the zip for them.")
c3.download_button(f"{res.zip.name} (everything)", app.file_bytes("zip"), res.zip.name,
                   "application/zip", type="primary", **WIDE,
                   help=f"robot.yaml, the ROS 2 package {res.package.name}/ (URDF, meshes, "
                        "launch, config), report.md")
c4.download_button("report.md", app.file_bytes("report"), "report.md", "text/markdown",
                   **WIDE)
st.dataframe(pd.DataFrame([{"check": c.name, "result": c.status, "detail": c.detail}
                           for c in res.checks]), hide_index=True, **WIDE)
with st.expander("report.md"):
    st.markdown(app.file_bytes("report").decode("utf-8"))
