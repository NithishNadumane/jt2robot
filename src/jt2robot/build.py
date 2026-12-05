"""JTModel (+ hints) -> RobotDescription (robot.yaml)."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from jtreader.model import JTModel

from .detect import Detection, DetectedJoint, detect_joints, part_ids
from .frames import Frames, compute_frames
from .hints import Hints, InterfaceHint, lookup
from .kinematics import rpy_from_matrix, rpy_matrix
from .schema import (Drive, Dynamics, Inertial, Interface, Joint, JointSource, Limits, Link,
                     Origin, Robot, RobotDescription, SourceInfo)

JT_KIN = "jt: TxKinModelingBuffer"

# JT data is float32: axes carry ~1e-6 noise and positions ~1e-7 m. Axis components
# below AXIS_SNAP are set to 0 (angle change < 1e-5 rad); lengths are rounded to 1 um.
AXIS_SNAP = 1e-5
LENGTH_DECIMALS = 6


class NoKinematicsError(RuntimeError):
    """No joints could be detected; robot.yaml would be a single rigid body."""


class UnknownLinkError(ValueError):
    """A hint refers to a link that is not (yet) in the description."""


def safe_name(s: str) -> str:
    """URDF/ROS-friendly name: lower case, [a-z0-9_], not starting with a digit."""
    s = re.sub(r"\.(asm|part|prt)$", "", s.strip(), flags=re.IGNORECASE)
    s = re.sub(r"[^0-9A-Za-z_]+", "_", s).strip("_").lower() or "unnamed"
    return f"_{s}" if s[0].isdigit() else s


def _r(x: float, nd: int = 9) -> float:
    v = round(float(x), nd)
    return 0.0 if v == 0 else v


def _vec(v, nd: int = 9) -> tuple[float, float, float]:
    return (_r(v[0], nd), _r(v[1], nd), _r(v[2], nd))


def snap_axis(a) -> np.ndarray:
    """Zero components below AXIS_SNAP and renormalise (removes float32 noise)."""
    a = np.where(np.abs(np.asarray(a, float)) < AXIS_SNAP, 0.0, a)
    return a / np.linalg.norm(a)


def robot_name(model: JTModel) -> str:
    """From the file name: 'UR5.cojt' / 'UR5_cojt.zip' / 'UR5.jt' -> 'ur5'."""
    stem = Path(model.source.rstrip("/\\")).stem or "robot"
    stem = re.sub(r"[_.]cojt$", "", stem, flags=re.IGNORECASE) or stem
    return safe_name(stem)


def build_description(model: JTModel, hints: Hints | None = None,
                      detection: Detection | None = None) -> RobotDescription:
    """Build robot.yaml content from a JT model; raises NoKinematicsError without joints."""
    det = detection or detect_joints(model, hints)
    if not det.found:
        raise NoKinematicsError("; ".join(det.messages) or "no kinematics found")
    fr = compute_frames(det)
    notes = list(det.messages) + fr.notes
    notes.append(f"float32 noise removed: axis components < {AXIS_SNAP:g} set to 0, "
                 f"lengths rounded to 1e-{LENGTH_DECIMALS} m")

    srcs = list(dict.fromkeys([l.name for l in det.links]
                              + [e for j in det.joints for e in (j.parent, j.child)]))
    det_links = {l.name: l for l in det.links}
    lname: dict[str, str] = {}
    for src in srcs:   # robot.yaml link name: review rename > hint rename > safe source name
        dl = det_links.get(src)
        lh = lookup(hints.links, src) if hints else None
        lname[src] = (dl.rename if dl is not None and dl.rename else
                      lh.name if lh is not None and lh.name else safe_name(src))

    # ---- links: base first, then in joint order, then the rest
    order = [fr.base] + [next(j.child for j in det.joints if j.name == n) for n in fr.order]
    order += [n for n in lname if n not in order]
    links: list[Link] = []
    for src in order:
        dl = det_links.get(src)
        link = Link(name=lname[src], source_name=src, source_ids=list(dl.part_paths) if dl else [],
                    review=list(dl.review) if dl else [])
        lh = lookup(hints.links, src, lname[src]) if hints else None
        if lh is not None and lh.mass is not None:
            link.inertial = Inertial(mass=lh.mass, source={"mass": _hint_tag(hints)})
        links.append(link)

    # Parts that belong to no link go to the base link.
    assigned = {p for l in links for p in l.source_ids}
    orphans = [pid for pid in part_ids(model) if pid not in assigned]
    if orphans:
        links[0].source_ids += orphans
        notes.append(f"{len(orphans)} part(s) not in any kinematic link were added to "
                     f"{links[0].name}")

    # ---- joints
    joints: list[Joint] = []
    det_joints = {j.name: j for j in det.joints}
    used: set[int] = set()
    for n in fr.order:
        joints.append(_joint(det_joints[n], fr, lname, hints, notes, used))
    if hints is not None:
        unused = [k for k, jh in hints.joints.items() if id(jh) not in used]
        if unused:
            notes.append(f"hint joint(s) {', '.join(unused)} matched no joint (keys must be the "
                         f"source joint name, the robot.yaml name or the controller name)")
    for src in fr.unattached:   # links with no joint: fix them to their attachment parent
        parent = det_links[src].parent if src in det_links else None
        parent = parent if parent in fr.links else fr.base
        joints.append(Joint(
            name=f"{lname[src]}_fixed", type="fixed", parent=lname[parent], child=lname[src],
            source=JointSource(method=det.method if det.method != "none" else "geometry",
                               detail="attachment parent (no joint)", source_name=None),
            confidence=0.5))
        notes.append(f"link {src} has no joint; fixed to {parent}")

    # ---- interfaces
    interfaces = []
    for ih in (hints.interfaces if hints else []):
        try:
            interfaces.append(_interface(ih, det, fr, lname, hints))
        except UnknownLinkError as exc:             # e.g. link not (yet) named as in the hints
            notes.append(f"{exc}; interface not written")

    desc = RobotDescription(
        robot=Robot(name=robot_name(model), base_link=lname[fr.base], source=SourceInfo(
            file=model.source.replace("\\", "/"), jt_version=model.version, jt_units=model.units,
            kinematics=det.method, hints_file=hints.path.replace("\\", "/") if hints and hints.path else None)),
        links=links, joints=joints, interfaces=interfaces, notes=notes)
    errs = desc.check()
    if errs:
        raise ValueError("invalid robot description: " + "; ".join(errs))
    return desc


def _hint_tag(hints: Hints | None) -> str:
    return "hint" + (f": {hints.source}" if hints and hints.source else "")


def _joint(dj: DetectedJoint, fr: Frames, lname: dict[str, str], hints: Hints | None,
           notes: list[str], used: set[int] | None = None) -> Joint:
    jf = fr.joints[dj.name]
    default = f"{safe_name(dj.name)}_joint"
    jh = lookup(hints.joints, dj.rename, dj.name, default, dj.controller_name) if hints else None
    if jh is not None and used is not None:
        used.add(id(jh))
    name = dj.rename or (jh.name if jh is not None and jh.name else default)
    tag = _hint_tag(hints)

    lim = Limits(lower=dj.lower, upper=dj.upper, velocity=dj.max_velocity)
    lim.source = {k: JT_KIN for k in ("lower", "upper", "velocity") if getattr(lim, k) is not None}
    drive = Drive(max_acceleration=dj.max_acceleration)
    if dj.max_acceleration is not None:
        drive.source["max_acceleration"] = JT_KIN
    dyn = Dynamics()
    if jh is not None:
        for key, target in (("lower", lim), ("upper", lim), ("velocity", lim), ("effort", lim),
                            ("max_acceleration", drive), ("damping", dyn), ("friction", dyn)):
            hv = getattr(jh, key)
            if hv is None:
                continue
            cur = getattr(target, key)
            if cur is None:
                setattr(target, key, hv)
                target.source[key] = tag
            elif math.isclose(cur, hv, rel_tol=1e-3, abs_tol=1e-6):
                continue
            elif key in jh.override:
                setattr(target, key, hv)
                target.source[key] = f"{tag} (overrides JT value {cur:g})"
                notes.append(f"joint {name}: {key} JT={cur:g} overridden by hint={hv:g}")
            else:
                notes.append(f"joint {name}: {key} JT={cur:g} differs from hint={hv:g}; "
                             f"kept the JT value")
        if jh.note:
            notes.append(f"joint {name}: {jh.note}")
    for key, v in dj.limits.items():                # review edits win over JT and hints
        setattr(lim, key, v)
        lim.source[key] = "review"

    jtype = dj.type
    if jtype == "revolute" and (lim.lower is None or lim.upper is None):
        jtype = "continuous"
    if jtype not in ("revolute", "continuous", "prismatic", "fixed"):
        notes.append(f"joint {dj.name}: unknown type {dj.type!r}, written as revolute")
        jtype = "revolute"
    if jtype == "fixed":
        lim, dyn, drive = Limits(), Dynamics(), Drive()
    return Joint(
        name=name, type=jtype, parent=lname[dj.parent], child=lname[dj.child],
        origin=Origin(xyz=_vec(jf.xyz, LENGTH_DECIMALS), rpy=_vec(jf.rpy)),
        axis=_vec(snap_axis(jf.axis)) if jtype != "fixed" else (0.0, 0.0, 1.0),
        limits=lim, dynamics=dyn, drive=drive, home=_r(dj.home),
        source=JointSource(method="review" if dj.review else
                           _SOURCE_METHOD.get(dj.method, "geometry"),
                           detail=(f"review: {'; '.join(dj.review)}; detected by {dj.method}: "
                                   f"{dj.detail}") if dj.review else dj.detail,
                           source_name=dj.name, controller_name=dj.controller_name),
        confidence=dj.confidence, confidence_notes=list(dj.flags), confirmed=dj.confirmed,
        review=list(dj.review))


_SOURCE_METHOD = {"tecnomatix": "tecnomatix", "hint": "hint", "geometry": "geometry"}


def _interface(ih: InterfaceHint, det: Detection, fr: Frames, lname: dict[str, str],
               hints: Hints | None) -> Interface:
    """Place a hinted mount point in its link frame (link frames are world-aligned at zero)."""
    src = next((s for s, n in lname.items() if ih.link in (s, n)), None)
    lh = lookup(hints.links, ih.link) if hints is not None and src is None else None
    if lh is not None and lh.name:                  # hint link key -> its robot.yaml name
        src = next((s for s, n in lname.items() if n == lh.name), None)
    if src is None or src not in fr.links:
        raise UnknownLinkError(f"hint interface {ih.name}: unknown link {ih.link!r}")
    lf = fr.links[src]
    o = lf.frame[:3, 3]
    xyz = np.zeros(3)
    R = np.eye(3)
    axis = snap_axis(fr.joints[lf.parent_joint].axis) if lf.parent_joint else None
    if ih.axis_distance_from_previous_axis is not None:
        if axis is None:
            raise ValueError(f"hint interface {ih.name}: link {ih.link} has no joint axis")
        foot = o
        pj = next(j for j in det.joints if j.name == lf.parent_joint)
        prev = fr.links[pj.parent]
        if prev.parent_joint:  # common perpendicular foot on this axis
            pa = snap_axis(fr.joints[prev.parent_joint].axis)
            foot = _foot_on_line(o, axis, prev.frame[:3, 3], pa)
        xyz = foot - o + ih.axis_distance_from_previous_axis * axis
    if ih.z_along_axis:
        if axis is None:
            raise ValueError(f"hint interface {ih.name}: link {ih.link} has no joint axis")
        z = axis / np.linalg.norm(axis)
        ref = np.asarray(ih.x_ref, float)
        x = ref - np.dot(ref, z) * z
        if np.linalg.norm(x) < 1e-6:
            raise ValueError(f"hint interface {ih.name}: x_ref {ih.x_ref} is parallel to the axis")
        x /= np.linalg.norm(x)
        R = np.column_stack([x, np.cross(z, x), z])
    xyz = xyz + np.asarray(ih.xyz)
    R = R @ rpy_matrix(ih.rpy)
    return Interface(name=ih.name, type=ih.type, link=lname[src],  # type: ignore[arg-type]
                     origin=Origin(xyz=_vec(xyz, LENGTH_DECIMALS), rpy=_vec(rpy_from_matrix(R))),
                     source=_hint_tag(hints))


def _foot_on_line(p1: np.ndarray, a1: np.ndarray, p2: np.ndarray, a2: np.ndarray) -> np.ndarray:
    """Point on line 1 closest to line 2 (p1 itself if the lines are parallel)."""
    a1 = a1 / np.linalg.norm(a1)
    a2 = a2 / np.linalg.norm(a2)
    b = np.dot(a1, a2)
    den = 1 - b * b
    if den < 1e-12:
        return p1
    w = p1 - p2
    t = (b * np.dot(a2, w) - np.dot(a1, w)) / den
    return p1 + t * a1
