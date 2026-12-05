"""One-shot pipeline: JT file -> robot.yaml -> ROS 2 package -> validation report.

    python -m jt2robot build <file.jt|.cojt|.zip> [--hints h.yaml] -o out/

    >>> from jt2robot.oneshot import build
    >>> result = build("samples/ur5/UR5.cojt", hints="hints/ur5.hints.yaml", out="out_build")

Writes into ``out``::

    robot.yaml                      single source of truth (review edits kept, FR-10)
    meshes/visual/*.dae, meshes/collision/*.stl, preview/*.glb    (referenced by robot.yaml)
    <name>_description/             ROS 2 package (urdf/<name>.urdf plain URDF, xacro,
                                    meshes, launch, config, rviz)
    report.md                       "needs review" list first, then the checks
    <name>.zip                      everything above

Robot-agnostic. Missing values that a URDF requires (joint effort and velocity)
get placeholder defaults, tagged ``default: ...`` in robot.yaml and listed in
report.md, so a file without hints still yields a loadable package.

The checks need no ROS: the URDF is parsed with :mod:`jt2robot.urdf_fk` and its
forward kinematics is compared with robot.yaml's, and the link meshes placed at
the home pose are compared with the JT geometry.
"""

from __future__ import annotations

import logging
import math
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from jtreader import ContainerError, JTFormatError, NoTessellationError, read_jt
from jtreader.containers import open_source
from jtreader.file import SUPPORTED_MAJOR, parse_header
from jtreader.model import JTModel

from .build import NoKinematicsError
from .hints import Hints, load_hints
from .kinematics import home_config, link_poses
from .links import LinkGeometry, home_pose_error
from .pipeline import Session, open_session, previous_review, write
from .robot_yaml import load
from .ros2_export import ExportError, export_ros2, movable_joints
from .schema import ReviewEdit, RobotDescription
from .urdf_fk import URDF, rotation_angle_deg

log = logging.getLogger(__name__)

REVIEW_THRESHOLD = 0.8          # joints below this confidence are listed as "needs review"
DEFAULT_TAG = "default: placeholder (not in the JT file or hints); set it in a hints file"
# URDF needs effort and velocity on every movable joint, and position limits on a
# prismatic one (a revolute joint without them is written as continuous). Placeholders.
DEFAULTS = {"revolute": {"velocity": 1.0, "effort": 100.0},       # rad/s, N m
            "continuous": {"velocity": 1.0, "effort": 100.0},
            "prismatic": {"velocity": 0.1, "effort": 1000.0,      # m/s, N
                          "lower": -0.1, "upper": 0.1}}           # m: URDF needs travel limits
FK_TOL_M = 1e-6                 # URDF FK vs robot.yaml FK
FK_TOL_DEG = 1e-4
HOME_TOL_M = 1e-5               # link meshes placed at home vs JT geometry (0.01 mm)
N_RANDOM = 10


# ---------------------------------------------------------------- errors
ErrorKind = Literal["not_found", "no_jt", "unsupported_version", "unreadable", "brep_only",
                    "no_joints", "export", "hints"]


class BuildError(Exception):
    """The pipeline cannot produce a robot description. ``kind`` says why, ``str()``
    is a message for people."""

    def __init__(self, kind: ErrorKind, message: str):
        super().__init__(message)
        self.kind = kind


# ---------------------------------------------------------------- result
@dataclass
class Check:
    name: str
    status: Literal["PASS", "WARN", "FAIL"]
    detail: str


@dataclass
class BuildResult:
    out: Path
    robot_yaml: Path
    package: Path
    urdf: Path
    report: Path
    zip: Path
    desc: RobotDescription
    session: Session
    geometry: dict[str, LinkGeometry]
    checks: list[Check] = field(default_factory=list)
    defaults: list[str] = field(default_factory=list)       # "joint.key" filled with placeholders
    warnings: list[str] = field(default_factory=list)
    review_threshold: float = REVIEW_THRESHOLD

    @property
    def needs_review(self):
        """Unconfirmed joints below the confidence threshold, lowest first."""
        return needs_review(self.desc, self.review_threshold)

    @property
    def ok(self) -> bool:
        return all(c.status != "FAIL" for c in self.checks)


def needs_review(desc: RobotDescription, threshold: float = REVIEW_THRESHOLD):
    return sorted((j for j in desc.joints if not j.confirmed and j.confidence < threshold),
                  key=lambda j: j.confidence)


# ---------------------------------------------------------------- reading
def peek_version(path: str | Path) -> tuple[int, int, str] | None:
    """(major, minor, version string) from the JT header, or None if unreadable."""
    try:
        h = parse_header(open_source(path).jt_bytes)
        return h.major, h.minor, h.version_string
    except Exception:                              # noqa: BLE001 - only a diagnosis
        return None


def read_model(path: str | Path) -> tuple[JTModel, list[str]]:
    """read_jt with meshes, every failure turned into a :class:`BuildError`.
    Returns the model and warnings."""
    p = Path(path)
    if not p.exists():
        raise BuildError("not_found", f"{p}: no such file or folder")
    ver = peek_version(p)
    supported = ", ".join(str(v) for v in SUPPORTED_MAJOR)
    try:
        model = read_jt(p, meshes=True)
    except NoTessellationError as exc:
        raise BuildError("brep_only", str(exc)) from exc
    except ContainerError as exc:
        raise BuildError("no_jt", f"{p.name}: {exc}. Upload a .jt file, or a .zip holding a "
                                  ".jt file or a .cojt folder.") from exc
    except Exception as exc:                       # noqa: BLE001 - any parse failure
        if ver is not None and ver[0] not in SUPPORTED_MAJOR:
            raise BuildError("unsupported_version",
                             f"{p.name} is JT version {ver[0]}.{ver[1]} ({ver[2]!r}); supported "
                             f"versions are {supported}. Reading failed: {exc}. Re-export the "
                             f"file as JT {SUPPORTED_MAJOR[-1]}.x.") from exc
        what = "not a JT file" if ver is None else f"JT {ver[0]}.{ver[1]} file"
        raise BuildError("unreadable", f"{p.name}: cannot read this {what}: "
                                       f"{type(exc).__name__}: {exc}") from exc
    warnings = []
    if ver is not None and ver[0] not in SUPPORTED_MAJOR:
        warnings.append(f"JT version {ver[0]}.{ver[1]} is outside the tested versions "
                        f"({supported}); the file was read, but check the result carefully")
    n_tris = sum(len(m.triangles) for pt in model.parts for m in pt.meshes)
    if n_tris == 0:
        warnings.append("the file contains no triangle geometry: links have no meshes")
    return model, warnings


# ---------------------------------------------------------------- pipeline
def build(path: str | Path, hints: str | Path | Hints | None = None, out: str | Path = "out",
          *, ignore_kinematics: bool = False, flatten_tree: bool = False,
          edits: list[ReviewEdit] | None = None, keep_review: bool = True,
          package: str | None = None, group: str = "manipulator",
          review_threshold: float = REVIEW_THRESHOLD) -> BuildResult:
    """Read ``path`` (.jt, .cojt folder or .zip), detect joints, write robot.yaml, the
    ROS 2 package, report.md and a zip into ``out``.

    ``edits`` are review edits to replay; by default (``keep_review``) the edits of an
    earlier robot.yaml in ``out`` are replayed, as ``convert`` does. Raises
    :class:`BuildError` when no description can be made.
    """
    model, warnings = read_model(path)
    h = hints if isinstance(hints, Hints) or hints is None else load_hints(hints)
    if edits is None:
        edits = []
        if keep_review:
            edits, problem = previous_review(out)
            if problem:
                warnings.append(problem)
    s = open_session(path, None, ignore_kinematics, flatten_tree, edits, model=model, hints=h)
    return build_session(s, out, package=package, group=group,
                         review_threshold=review_threshold, warnings=warnings)


def build_session(s: Session, out: str | Path, *, package: str | None = None,
                  group: str = "manipulator", review_threshold: float = REVIEW_THRESHOLD,
                  warnings: list[str] | None = None) -> BuildResult:
    """Write every output of an open session (also after review edits were applied
    to it, e.g. by the upload page)."""
    out = Path(out)
    warnings = list(warnings or [])
    warnings += [n for n in s.review_notes if not n.endswith("applied")]
    warnings = list(dict.fromkeys(warnings))       # re-generation passes them back in
    if not s.det.found:
        raise BuildError("no_joints", _no_joints_message(s))
    try:
        desc = s.build()
    except NoKinematicsError as exc:
        raise BuildError("no_joints", _no_joints_message(s)) from exc
    filled = fill_defaults(desc)
    desc, geo, yaml_path = write(s, out, desc)
    name = desc.robot.name
    pkg = package or f"{name}_description"
    try:
        root = export_ros2(yaml_path, out, package=pkg, group=group)
    except ExportError as exc:
        raise BuildError("export", f"ROS 2 export failed: {exc}") from exc
    desc = load(yaml_path)
    res = BuildResult(out=out, robot_yaml=yaml_path, package=root,
                      urdf=root / "urdf" / f"{name}.urdf", report=out / "report.md",
                      zip=out / f"{name}.zip", desc=desc, session=s, geometry=geo,
                      defaults=filled, warnings=warnings, review_threshold=review_threshold)
    res.checks = run_checks(res)
    res.report.write_text(report_markdown(res), encoding="utf-8")
    make_zip(res)
    return res


def _no_joints_message(s: Session) -> str:
    why = "; ".join(s.det.messages) or "no kinematics found"
    return ("No joints: the file carries no kinematics (Tecnomatix data) and no joints were "
            f"detected from the geometry ({why}). The robot would be one rigid body, so nothing "
            "was written. Give the joints in a hints file (joints: parent/child, optionally "
            "axis), or check that the moving parts are separate parts in the JT file.")


def fill_defaults(desc: RobotDescription) -> list[str]:
    """Put placeholder effort/velocity on movable joints that lack them (in place).
    Returns ``joint.key`` for every value filled."""
    filled = []
    for j in movable_joints(desc):
        has_range = j.limits.lower is not None or j.limits.upper is not None
        for key, v in DEFAULTS.get(j.type, {}).items():
            if key in ("lower", "upper") and has_range:
                continue                            # only both, never one of them
            if getattr(j.limits, key) is None:
                setattr(j.limits, key, v)
                j.limits.source[key] = DEFAULT_TAG
                filled.append(f"{j.name}.{key}")
    if filled:
        keys = sorted({f.rsplit(".", 1)[1] for f in filled})
        n = len({f.rsplit(".", 1)[0] for f in filled})
        desc.notes.append(f"placeholder {' and '.join(keys)} on {n} joint(s), tagged "
                          f"'{DEFAULT_TAG}' in limits.source")
    return filled


def make_zip(res: BuildResult) -> Path:
    """Zip every output file under ``res.out`` (paths relative to it)."""
    res.zip.unlink(missing_ok=True)
    keep = [res.robot_yaml, res.report, *(res.out / d for d in ("meshes", "preview")),
            res.package]
    with zipfile.ZipFile(res.zip, "w", zipfile.ZIP_DEFLATED) as z:
        for p in keep:
            files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
            for f in files:
                z.write(f, f.relative_to(res.out).as_posix())
    return res.zip


# ---------------------------------------------------------------- checks
def run_checks(res: BuildResult) -> list[Check]:
    """Validation without ROS (each check is robust to the others failing)."""
    checks: list[Check] = []
    desc = res.desc

    def add(name, fn):
        try:
            checks.append(fn())
        except Exception as exc:                   # noqa: BLE001 - a check must not crash
            checks.append(Check(name, "FAIL", f"{type(exc).__name__}: {exc}"))

    add("robot.yaml valid", lambda: _check_yaml(res))
    add("URDF structure", lambda: _check_urdf_tree(res))
    add("URDF mesh files", lambda: _check_meshes(res))
    add("URDF FK = robot.yaml FK", lambda: _check_fk(res))
    add("Meshes at home pose = JT geometry", lambda: _check_home(res))
    add("Joint limits", lambda: _check_limits(res))
    add("Inertials", lambda: _check_inertials(desc))
    add("Size", lambda: _check_size(res))
    return checks


def _check_yaml(res: BuildResult) -> Check:
    d = load(res.robot_yaml)        # pydantic schema + tree check, raises on error
    return Check("robot.yaml valid", "PASS",
                 f"schema and tree OK: {len(d.links)} links, {len(d.joints)} joints")


def _check_urdf_tree(res: BuildResult) -> Check:
    root = ET.parse(res.urdf).getroot()
    links = [l.get("name") for l in root.findall("link")]
    problems = []
    if len(set(links)) != len(links):
        problems.append("duplicate link names")
    children: dict[str, int] = {}
    for j in root.findall("joint"):
        c = j.find("child").get("link")
        children[c] = children.get(c, 0) + 1
        for end in ("parent", "child"):
            if j.find(end).get("link") not in links:
                problems.append(f"joint {j.get('name')}: unknown {end} link")
    problems += [f"link {c} has {n} parent joints" for c, n in children.items() if n > 1]
    u = URDF(res.urdf)
    base = u.root()                                # raises unless exactly one root
    for l in links:
        u.chain(base, l)                           # raises if not reachable (cycle)
    missing = [l.name for l in res.desc.links if l.name not in links]
    if missing:
        problems.append(f"robot.yaml links missing in the URDF: {', '.join(missing)}")
    if problems:
        return Check("URDF structure", "FAIL", "; ".join(problems))
    return Check("URDF structure", "PASS",
                 f"well-formed tree rooted at {base}: {len(links)} links, "
                 f"{len(root.findall('joint'))} joints, {len(u.movable)} movable")


def _check_meshes(res: BuildResult) -> Check:
    root = ET.parse(res.urdf).getroot()
    refs = [m.get("filename") for m in root.iter("mesh")]
    prefix = f"package://{res.package.name}/"
    bad = [r for r in refs if not r.startswith(prefix)
           or not (res.package / r[len(prefix):]).is_file()]
    if bad:
        return Check("URDF mesh files", "FAIL", f"{len(bad)} missing: {', '.join(bad[:5])}")
    if not refs:
        return Check("URDF mesh files", "WARN", "the URDF references no meshes")
    return Check("URDF mesh files", "PASS",
                 f"all {len(refs)} package:// meshes exist in {res.package.name}/")


def _random_configs(desc: RobotDescription, n: int, seed: int = 2026) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        q = {}
        for j in movable_joints(desc):
            lo, hi = j.limits.lower, j.limits.upper
            if j.type == "continuous" or lo is None or hi is None:
                lo, hi = -math.pi, math.pi
            q[j.name] = float(rng.uniform(lo, hi))
        out.append(q)
    return out


def _check_fk(res: BuildResult) -> Check:
    desc = res.desc
    u = URDF(res.urdf)
    base = u.root()
    configs = [{}, home_config(desc)] + _random_configs(desc, N_RANDOM)
    worst_m = worst_deg = 0.0
    for q in configs:
        ours = link_poses(desc, q)
        for name, T in ours.items():
            Tu = u.pose(q, base, name)
            worst_m = max(worst_m, float(np.linalg.norm(Tu[:3, 3] - T[:3, 3])))
            worst_deg = max(worst_deg, rotation_angle_deg(Tu[:3, :3].T @ T[:3, :3]))
    ok = worst_m <= FK_TOL_M and worst_deg <= FK_TOL_DEG
    return Check("URDF FK = robot.yaml FK", "PASS" if ok else "FAIL",
                 f"{len(configs)} configurations (zero, home, {N_RANDOM} random within limits), "
                 f"every link: max {worst_m * 1e3:.2e} mm / {worst_deg:.2e} deg")


def _check_home(res: BuildResult) -> Check:
    err = home_pose_error(res.desc, res.session.model, res.geometry)
    ok = err <= HOME_TOL_M
    return Check("Meshes at home pose = JT geometry", "PASS" if ok else "FAIL",
                 f"link meshes placed by FK at q = home deviate at most {err * 1e3:.4f} mm from "
                 f"the parts as stored in the JT file (limit {HOME_TOL_M * 1e3:g} mm)")


def _check_limits(res: BuildResult) -> Check:
    issues = []
    for j in movable_joints(res.desc):
        L = j.limits
        if L.lower is not None and L.upper is not None:
            if L.lower >= L.upper:
                issues.append(f"{j.name}: lower >= upper")
            elif not (L.lower - 1e-9 <= j.home <= L.upper + 1e-9):
                issues.append(f"{j.name}: home {j.home:g} outside [{L.lower:g}, {L.upper:g}]")
    if any("lower >=" in i for i in issues):
        return Check("Joint limits", "FAIL", "; ".join(issues))
    if res.defaults or issues:
        keys: dict[str, int] = {}
        for f in res.defaults:
            k = f.rsplit(".", 1)[1]
            keys[k] = keys.get(k, 0) + 1
        txt = issues + ([("placeholder " + ", ".join(f"{k} on {n} joint(s)" for k, n in keys.items())
                          + " (tagged 'default' in robot.yaml; give them in a hints file)")]
                        if res.defaults else [])
        return Check("Joint limits", "WARN", "; ".join(txt))
    return Check("Joint limits", "PASS", "every movable joint has limits from the JT file or "
                                         "hints, and its home value lies within them")


def _check_inertials(desc: RobotDescription) -> Check:
    bad, none = [], []
    for l in desc.links:
        I = l.inertial
        if I.mass is None or I.mass <= 0:
            if l.visual is not None:
                none.append(l.name)
            continue
        if I.inertia is None:
            bad.append(f"{l.name}: mass without inertia tensor")
            continue
        t = I.inertia
        M = np.array([[t["ixx"], t["ixy"], t["ixz"]], [t["ixy"], t["iyy"], t["iyz"]],
                      [t["ixz"], t["iyz"], t["izz"]]])
        ev = np.linalg.eigvalsh(M)
        if ev.min() <= 0 or ev[2] > ev[0] + ev[1] + 1e-12 * ev.sum():
            bad.append(f"{l.name}: inertia not physical (principal moments {ev})")
    if bad:
        return Check("Inertials", "FAIL", "; ".join(bad))
    if none:
        return Check("Inertials", "WARN", f"no mass for {', '.join(none)} (no <inertial> in the "
                                          "URDF; give link masses in a hints file)")
    return Check("Inertials", "PASS", "every link with geometry has a mass and a physical "
                                      "inertia tensor")


def _check_size(res: BuildResult) -> Check:
    """Overall size at the zero pose, for a plausibility look (always PASS/WARN)."""
    poses = link_poses(res.desc)
    pts = [g.visual.transformed(poses[n]).vertices for n, g in res.geometry.items()
           if g.visual is not None and n in poses]
    if not pts:
        return Check("Size", "WARN", "no geometry")
    V = np.vstack(pts)
    lo, hi = V.min(0), V.max(0)
    reach = float(np.linalg.norm(V[:, :2], axis=1).max())
    return Check("Size", "PASS",
                 f"zero pose, base frame: x {lo[0]:+.3f}..{hi[0]:+.3f}, y {lo[1]:+.3f}..{hi[1]:+.3f}, "
                 f"z {lo[2]:+.3f}..{hi[2]:+.3f} m; horizontal reach from the base axis "
                 f"{reach:.3f} m (for a plausibility look only)")


# ---------------------------------------------------------------- report
def _md(rows: list[list[str]]) -> str:
    esc = [[c.replace("|", "\\|") for c in r] for r in rows]
    return "\n".join(["| " + " | ".join(esc[0]) + " |", "|" + "---|" * len(esc[0])]
                     + ["| " + " | ".join(r) + " |" for r in esc[1:]])


def _num(v: float | None, fmt: str = "+.4f") -> str:
    return "-" if v is None else format(v, fmt)


def _tag(src: dict[str, str], key: str) -> str:
    s = src.get(key, "")
    return " (default)" if s.startswith("default") else " (hint)" if s.startswith("hint") else ""


def report_markdown(res: BuildResult) -> str:
    d, r = res.desc, res.desc.robot
    model = res.session.model
    nr = res.needs_review
    L: list[str] = [f"# {r.name}: build report", ""]

    L += ["## Needs review", ""]
    if nr:
        L.append(f"**{len(nr)} joint(s) with confidence < {res.review_threshold:g}, not confirmed.** "
                 "Check each in the upload page or with `python -m jt2robot review "
                 f"{res.robot_yaml.as_posix()}` (confirm, change type, set axis/limits, rename).")
        L.append("")
        for j in nr:
            L.append(f"- **`{j.name}`** {j.type}, {j.parent} -> {j.child}, axis "
                     f"({', '.join(f'{a:+.4f}' for a in j.axis)}), confidence "
                     f"**{j.confidence:.2f}**, from {j.source.method}")
            for why in j.confidence_notes:
                L.append(f"  - {why}")
    else:
        conf = sum(j.confirmed for j in d.joints)
        L.append(f"None: every joint has confidence >= {res.review_threshold:g}"
                 + (f" or was confirmed ({conf} confirmed)" if conf else "") + ".")
    L.append("")

    fails = [c for c in res.checks if c.status == "FAIL"]
    warns = [c for c in res.checks if c.status == "WARN"]
    verdict = ("FAIL" if fails else "PASS with warnings" if warns else "PASS")
    L += ["## Summary", "",
          f"- Result: **{verdict}** ({len(res.checks) - len(fails) - len(warns)} pass, "
          f"{len(warns)} warn, {len(fails)} fail)",
          f"- Source: `{Path(r.source.file).name}`, JT {r.source.jt_version}, units "
          f"{r.source.jt_units}, {len(model.parts)} parts",
          f"- Kinematics from: **{r.source.kinematics}**"
          + (", Tecnomatix data ignored" if r.source.ignore_kinematics else ""),
          f"- Hints: {('`' + Path(r.source.hints_file).name + '`') if r.source.hints_file else 'none'}",
          f"- {len(d.links)} links, {len(d.joints)} joints "
          f"({len(movable_joints(d))} movable), {len(d.interfaces)} interface frame(s), "
          f"{len(d.review)} review edit(s)",
          f"- Outputs: `robot.yaml`, `{res.package.name}/` (URDF `urdf/{res.urdf.name}`), "
          f"`report.md`, `{res.zip.name}`", ""]
    for w in res.warnings:
        L.append(f"> Warning: {w}")
    if res.warnings:
        L.append("")

    L += ["## Checks", "", "No ROS needed: the generated URDF is parsed and compared with "
          "robot.yaml in Python.", "",
          _md([["check", "result", "detail"]] + [[c.name, c.status, c.detail] for c in res.checks]),
          ""]

    rows = [["joint", "type", "parent -> child", "axis", "lower", "upper", "velocity", "effort",
             "home", "source", "conf", "ok"]]
    for j in d.joints:
        Lm = j.limits
        mov = j.type != "fixed"
        rows.append([j.name, j.type, f"{j.parent} -> {j.child}",
                     "(" + ", ".join(f"{a:+.3f}" for a in j.axis) + ")" if mov else "-",
                     _num(Lm.lower) + _tag(Lm.source, "lower"),
                     _num(Lm.upper) + _tag(Lm.source, "upper"),
                     _num(Lm.velocity, ".3f") + _tag(Lm.source, "velocity"),
                     _num(Lm.effort, "g") + _tag(Lm.source, "effort"),
                     f"{j.home:+.4f}", j.source.method, f"{j.confidence:.2f}",
                     "yes" if j.confirmed else "-"])
    L += ["## Joints", "", "At the zero pose; `home` is the joint value of the pose the JT "
          "geometry is stored in. (hint) = from the hints file, (default) = placeholder.", "",
          _md(rows), ""]

    rows = [["link", "parts", "mass kg", "triangles", "source"]]
    for l in d.links:
        g = res.geometry.get(l.name)
        rows.append([l.name, str(len(l.source_ids)),
                     _num(l.inertial.mass, ".3f") + _tag(l.inertial.source, "mass"),
                     str(len(g.visual.triangles)) if g is not None and g.visual is not None else "0",
                     l.source_name or "-"])
    L += ["## Links", "", _md(rows), ""]

    if d.notes:
        L += ["## Notes", ""] + [f"- {n}" for n in d.notes] + [""]

    pkg = res.package.name
    L += ["## Using the package", "",
          "Plain URDF (no ROS needed): `" + f"{pkg}/urdf/{res.urdf.name}" + "`. Its meshes are "
          f"referenced as `package://{pkg}/...`, so keep the whole package folder together.", "",
          "ROS 2 (from a colcon workspace with this folder in `src/`):", "", "```bash",
          f"colcon build --packages-select {pkg}", "source install/setup.bash",
          f"ros2 launch {pkg} display.launch.py", "```", ""]
    return "\n".join(L)
