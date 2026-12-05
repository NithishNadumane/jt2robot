"""Logic of the local upload page (``streamlit run app.py``), kept free of Streamlit
so it can be tested.

Flow: upload -> :func:`start` (one-shot build into a private work folder) ->
:func:`edit` (review edits: change type, confirm, rename, via the same
:mod:`jt2robot.review` functions as ``python -m jt2robot review``; each edit
re-generates every file) -> downloads from :class:`AppState`.
"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .hints import load_hints
from .oneshot import REVIEW_THRESHOLD, BuildError, BuildResult, build, build_session, needs_review
from .review import JOINT_TYPES, apply_edit, make_edit
from .schema import RobotDescription

UPLOAD_TYPES = ("jt", "zip")
HINT_TYPES = ("yaml", "yml")

# BuildError.kind -> (title, what to do)
ERRORS: dict[str, tuple[str, str]] = {
    "not_found": ("File not found", "Upload the file again."),
    "no_jt": ("No JT file in the upload",
              "Upload a .jt file, or a .zip holding a .jt file or a whole .cojt folder."),
    "unsupported_version": ("Unsupported JT version",
                            "jtreader reads JT 8, 9 and 10. Re-export the file from your CAD "
                            "system as JT 10 (or 9)."),
    "unreadable": ("The file could not be read",
                   "Check that it is a JT file and was not damaged (e.g. by a text-mode "
                   "transfer); try re-exporting it."),
    "brep_only": ("Only B-rep geometry, no triangles",
                  "The JT file holds precise B-rep data only. Re-export it with tessellation "
                  "(LODs / triangle meshes) turned on."),
    "no_joints": ("No kinematics and no joints detected",
                  "The file has no Tecnomatix kinematics and no joints were found in the "
                  "geometry. Upload a hints file that lists the joints (parent/child links, "
                  "optionally the axis), or check that the moving parts are separate parts."),
    "export": ("ROS 2 export failed", "See the message; a hints file can supply missing values."),
    "hints": ("Hints file not valid", "Fix the hints YAML (see hints/*.hints.yaml for examples) "
                                      "or build without it."),
}


def explain(exc: BuildError) -> tuple[str, str, str]:
    """(title, detail, what to do) for an error box."""
    title, todo = ERRORS.get(exc.kind, ("Build failed", ""))
    return title, str(exc), todo


@dataclass
class AppState:
    """One uploaded file and its current build."""
    work: Path                                    # private folder: upload/ and out/
    result: BuildResult
    log: list[str] = field(default_factory=list)  # edits done in this page, for people
    threshold: float = REVIEW_THRESHOLD

    @property
    def desc(self) -> RobotDescription:
        return self.result.desc

    def file_bytes(self, which: str) -> bytes:
        p = {"robot.yaml": self.result.robot_yaml, "urdf": self.result.urdf,
             "zip": self.result.zip, "report": self.result.report}[which]
        return p.read_bytes()

    def close(self) -> None:
        shutil.rmtree(self.work, ignore_errors=True)


def save_upload(name: str, data: bytes, folder: Path) -> Path:
    """Write an uploaded file under ``folder`` with its own (sanitised) name."""
    safe = Path(name).name.replace("\x00", "") or "upload"
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / safe
    p.write_bytes(data)
    return p


def start(jt_name: str, jt_data: bytes, hints_name: str | None = None,
          hints_data: bytes | None = None, *, ignore_kinematics: bool = False,
          threshold: float = REVIEW_THRESHOLD, work: Path | None = None) -> AppState:
    """Save the upload(s) in a new work folder and run the one-shot build there.
    Raises :class:`BuildError` (the work folder is removed then)."""
    ext = Path(jt_name).suffix.lower().lstrip(".")
    if ext not in UPLOAD_TYPES:
        raise BuildError("no_jt", f"{jt_name}: unsupported file type .{ext}")
    work = Path(work or tempfile.mkdtemp(prefix="jt2robot_"))
    try:
        jt = save_upload(jt_name, jt_data, work / "upload")
        hints = None
        if hints_data is not None:
            hp = save_upload(hints_name or "hints.yaml", hints_data, work / "upload")
            try:
                hints = load_hints(hp)
            except Exception as exc:              # noqa: BLE001 - any YAML / model error
                raise BuildError("hints", f"{hp.name}: {exc}") from exc
        res = build(jt, hints, work / "out", ignore_kinematics=ignore_kinematics,
                    keep_review=False, review_threshold=threshold)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return AppState(work=work, result=res, threshold=threshold)


# ---------------------------------------------------------------- tables
def joint_rows(desc: RobotDescription, threshold: float = REVIEW_THRESHOLD) -> list[dict]:
    """One row per joint for the joint table."""
    rows = []
    for j in desc.joints:
        L = j.limits
        mov = j.type != "fixed"
        rows.append({
            "name": j.name, "type": j.type, "parent -> child": f"{j.parent} -> {j.child}",
            "axis": "(" + ", ".join(f"{a:+.3f}" for a in j.axis) + ")" if mov else "",
            "lower": L.lower, "upper": L.upper, "velocity": L.velocity, "effort": L.effort,
            "limits from": ", ".join(sorted({_src(v) for v in L.source.values()})) or "",
            "source": j.source.method, "confidence": round(j.confidence, 2),
            "confirmed": j.confirmed,
            "needs review": (not j.confirmed) and j.confidence < threshold,
            "why": "; ".join(j.confidence_notes),
        })
    return rows


def _src(tag: str) -> str:
    for k in ("default", "hint", "review"):
        if tag.startswith(k):
            return k
    return "JT"


def link_rows(state: AppState) -> list[dict]:
    rows = []
    for l in state.desc.links:
        g = state.result.geometry.get(l.name)
        rows.append({"name": l.name, "parts": len(l.source_ids),
                     "mass kg": l.inertial.mass,
                     "triangles": len(g.visual.triangles) if g is not None and g.visual is not None
                     else 0,
                     "source": l.source_name or ""})
    return rows


def model_info(state: AppState) -> dict[str, str]:
    r = state.result
    src = r.desc.robot.source
    mov = sum(j.type != "fixed" for j in r.desc.joints)
    return {"Robot": r.desc.robot.name, "JT version": str(src.jt_version),
            "Units in file": str(src.jt_units), "Parts": str(len(r.session.model.parts)),
            "Links": str(len(r.desc.links)),
            "Joints": f"{len(r.desc.joints)} ({mov} movable)",
            "Kinematics from": str(src.kinematics),
            "Hints": Path(src.hints_file).name if src.hints_file else "none"}


# ---------------------------------------------------------------- edits
def edit(state: AppState, op: str, target: str, value=None) -> str:
    """Apply one review edit and re-generate every file. Returns a message.

    ``op``: set_type (value = type), confirm, confirm_all, rename_joint, rename_link
    (value = new name). Raises ValueError with a message for people; then nothing changed.
    """
    s = state.result.session
    cur = s.build()                                # names of the current state
    if op == "confirm_all":
        todo = [j.name for j in cur.joints if not j.confirmed and j.source.source_name]
        if not todo:
            return "every joint is already confirmed"
        for name in todo:
            _apply(state, cur, "confirm", name, None)
            cur = s.build()
        _regenerate(state)
        state.log.append(f"confirmed {len(todo)} joint(s)")
        return state.log[-1]
    if op == "set_type":
        if value not in JOINT_TYPES:
            raise ValueError(f"type must be one of {', '.join(JOINT_TYPES)}")
        movable = [j for j in cur.joints if j.type != "fixed" and j.source.source_name]
        if value == "fixed" and len(movable) == 1 and movable[0].name == target:
            raise ValueError("this is the last movable joint; a robot needs at least one")
    if op in ("rename_joint", "rename_link"):
        value = str(value or "").strip()
        if not value:
            raise ValueError("the new name is empty")
        names = [x.name for x in (cur.joints if op == "rename_joint" else cur.links)]
        if value in names:
            raise ValueError(f"{value!r} is already used")
    if op == "set_limits":
        value = {k: float(v) for k, v in (value or {}).items() if v is not None}
        if not value:
            raise ValueError("no limit given")
        j = cur.joint(target)
        lo = value.get("lower", j.limits.lower if j else None)
        hi = value.get("upper", j.limits.upper if j else None)
        if lo is not None and hi is not None and lo >= hi:
            raise ValueError(f"lower ({lo:g}) must be below upper ({hi:g})")
        if any(value.get(k, 0) < 0 for k in ("velocity", "effort")):
            raise ValueError("velocity and effort must not be negative")
    _apply(state, cur, op, target, value)
    _regenerate(state)
    text = {"set_type": f"{target}: type -> {value}", "confirm": f"{target}: confirmed",
            "rename_joint": f"joint {target} -> {value}",
            "rename_link": f"link {target} -> {value}"}.get(op, f"{op} {target}")
    if op == "set_limits":
        text = f"{target}: limits " + ", ".join(f"{k}={v:g}" for k, v in value.items())
    if op == "set_type" and value != "fixed":
        j = state.desc.joint(target)
        if j is not None and j.type != value:
            text += (f" (written as {j.type}: a {value} joint needs lower and upper limits; "
                     "set them, then set the type again)")
    state.log.append(text)
    return text


def _apply(state: AppState, cur: RobotDescription, op: str, target: str, value) -> None:
    s = state.result.session
    try:
        e = make_edit(cur, s.det, s.hashes, op, target, value,
                      text=f"{op} {target}" + (f" {value}" if value is not None else "")
                      + " (upload page)")
    except (KeyError, ValueError) as exc:
        raise ValueError(exc.args[0] if exc.args else str(exc)) from exc
    err = apply_edit(s.det, e)
    if err is not None:
        raise ValueError(err)
    s.edits.append(e)


def _regenerate(state: AppState) -> None:
    r = state.result
    state.result = build_session(r.session, r.out, warnings=r.warnings,
                                 review_threshold=state.threshold)


def low_confidence(state: AppState):
    return needs_review(state.desc, state.threshold)
