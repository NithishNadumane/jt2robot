"""Review step (FR-5) and keeping reviewed edits across conversions (FR-10).

A reviewer fixes what detection got wrong (``python -m jt2robot review
robot.yaml ...``): confirm a joint, change its type (``fixed`` merges the two
links), set its axis, home value or limits, rename links and joints, or move a
part to another link. Every edit is

- applied to the detection (links/joints in the JT world frame), after which
  robot.yaml and the meshes are rebuilt as in ``convert``; the edited joints get
  ``confirmed: true`` and ``source.method: review``;
- appended to robot.yaml's ``review`` list as a :class:`ReviewEdit`, which every
  later ``convert`` into the same folder replays in order.

Edits name their target by the JT parts it holds (a joint by the parts of its
parent and child links), not by name: names change (renames, re-detection), the
parts do not. Each edit stores a geometry hash of those parts; if a part changed
or vanished in the new JT file, the edit is skipped with a note, so the
reviewer looks at that joint again.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from jtreader.model import JTModel

from .detect import Detection, DetectedJoint, DetectedLink, part_ids
from .kinematics import home_config, link_poses
from .schema import JointType, ReviewEdit, RobotDescription

LIMIT_KEYS = ("lower", "upper", "velocity", "effort")


# ---------------------------------------------------------------- part identity
def part_hashes(model: JTModel) -> dict[str, str]:
    """Geometry fingerprint per part id: SHA-1 of its world-space triangles
    (vertices rounded to 1 um), 16 hex digits. Parts without meshes hash their
    transform only."""
    out: dict[str, str] = {}
    for pid, p in zip(part_ids(model), model.parts):
        h = hashlib.sha1()
        h.update(np.round(np.asarray(p.world_transform, float), 6).tobytes())
        for s in p.shapes:
            if s.mesh is None:
                continue
            T = np.asarray(s.world_transform, float)
            V = s.mesh.vertices @ T[:3, :3].T + T[:3, 3]
            h.update(np.round(V * 1e6).astype(np.int64).tobytes())
            h.update(np.asarray(s.mesh.triangles, np.int64).tobytes())
        out[pid] = h.hexdigest()[:16]
    return out


def _link_by_parts(det: Detection, parts: list[str]) -> DetectedLink | None:
    """The link holding exactly ``parts`` (ignoring parts no link holds, e.g. orphans
    that build added to the base link)."""
    known = {p for l in det.links for p in l.part_paths}
    want = set(parts) & known
    return next((l for l in det.links if want and set(l.part_paths) == want), None)


def _joint_by_parts(det: Detection, pp: list[str], cp: list[str]) -> DetectedJoint | None:
    P, C = _link_by_parts(det, pp), _link_by_parts(det, cp)
    if P is None or C is None:
        return None
    return next((j for j in det.joints if {j.parent, j.child} == {P.name, C.name}), None)


# ---------------------------------------------------------------- replay
def apply_review(det: Detection, edits: list[ReviewEdit], hashes: dict[str, str]) -> list[str]:
    """Apply ``edits`` to ``det`` in order (in place). Returns one note per edit."""
    notes: list[str] = []
    for k, e in enumerate(edits, 1):
        changed = sorted(p for p, h in e.part_hashes.items() if hashes.get(p) != h)
        if changed:
            notes.append(f"review edit {k} [{e.text}] skipped: {len(changed)} part(s) changed or "
                         f"missing since the review ({', '.join(changed[:3])}"
                         f"{', ...' if len(changed) > 3 else ''}); review this again")
            continue
        err = apply_edit(det, e)
        notes.append(f"review edit {k} [{e.text}] " + ("applied" if err is None else
                                                      f"skipped: {err}"))
    return notes


def apply_edit(det: Detection, e: ReviewEdit) -> str | None:
    """Apply one edit; None on success, else why it could not be applied."""
    if e.op in ("rename_link", "move_part"):
        target = _link_by_parts(det, e.link_parts)
        if target is None:
            return "link not found (its parts are now split over several links)"
        if e.op == "rename_link":
            target.rename = e.name
            target.review.append(f"renamed to {e.name} (review)")
            return None
        src = next((l for l in det.links if e.part in l.part_paths), None)
        if src is None:
            return f"part {e.part} is in no link"
        if src is target:
            return None
        if len(src.part_paths) == 1:
            return f"part {e.part} is the only part of its link; set its joint to fixed instead"
        src.part_paths.remove(e.part)
        target.part_paths.append(e.part)
        target.review.append(f"part {e.part.rsplit('/', 1)[-1]} moved here (review)")
        return None
    j = _joint_by_parts(det, e.parent_parts, e.child_parts)
    if j is None:
        return "joint not found (no joint between the links holding those parts)"
    j.confirmed = True
    if e.op == "confirm":
        j.review.append("confirmed")
    elif e.op == "set_type":
        old = j.type
        if e.type == "fixed":
            _merge(det, j)
            return None
        j.type = e.type                                         # type: ignore[assignment]
        j.review.append(f"type {old} -> {e.type}")
    elif e.op == "set_axis":
        j.axis_dir = np.asarray(e.axis_world, float) / np.linalg.norm(e.axis_world)
        j.axis_source = "review"
        j.review.append("axis set")
    elif e.op == "set_home":
        j.home = float(e.home)                                  # type: ignore[arg-type]
        j.review.append(f"home = {e.home:g}")
    elif e.op == "set_limits":
        j.limits.update(e.limits)
        j.review.append("limits " + ", ".join(f"{k}={v:g}" for k, v in e.limits.items()))
    elif e.op == "rename_joint":
        j.rename = e.name
        j.review.append(f"renamed to {e.name}")
    return None


def _merge(det: Detection, j: DetectedJoint) -> None:
    """Joint set to fixed: the child link's parts join the parent link."""
    P = next(l for l in det.links if l.name == j.parent)
    C = next(l for l in det.links if l.name == j.child)
    P.part_paths += C.part_paths
    P.review += C.review + [f"merged with link {C.rename or C.name}: joint "
                            f"{j.rename or j.name} set to fixed (review)"]
    for x in det.joints:
        if x.parent == C.name:
            x.parent = P.name
    for l in det.links:
        if l.parent == C.name:
            l.parent = P.name
    det.joints.remove(j)
    det.links.remove(C)


# ---------------------------------------------------------------- new edits
@dataclass
class Target:
    """What a robot.yaml name refers to in the detection."""
    joint: DetectedJoint | None = None
    link: DetectedLink | None = None


def resolve(desc: RobotDescription, det: Detection, name: str, kind: str) -> Target:
    """robot.yaml joint/link name -> detection object (via source names)."""
    if kind == "joint":
        j = desc.joint(name)
        if j is None:
            raise KeyError(f"no joint {name!r} (joints: {', '.join(x.name for x in desc.joints)})")
        dj = next((x for x in det.joints if x.name == j.source.source_name), None)
        if dj is None:
            raise KeyError(f"joint {name!r} was not detected (added by convert); it cannot be "
                           "edited")
        return Target(joint=dj)
    l = desc.link(name)
    if l is None:
        raise KeyError(f"no link {name!r} (links: {', '.join(x.name for x in desc.links)})")
    dl = next((x for x in det.links if x.name == l.source_name), None)
    if dl is None:
        raise KeyError(f"link {name!r} is not in the detection")
    return Target(link=dl)


def _parts_of(det: Detection, link: str) -> list[str]:
    return list(next(l for l in det.links if l.name == link).part_paths)


def make_edit(desc: RobotDescription, det: Detection, hashes: dict[str, str], op: str,
              target: str, value=None, text: str = "") -> ReviewEdit:
    """A ReviewEdit for robot.yaml name ``target`` (joint, or link for rename_link /
    move_part), keyed by parts, from the current state ``desc`` / ``det``.

    ``value``: set_type -> type; set_axis -> (x, y, z) in the joint frame (as in
    robot.yaml: world axes at the zero pose); set_home -> float; set_limits -> dict;
    rename_* -> new name; move_part -> part id or unique part name."""
    if op in ("rename_link", "move_part"):
        if op == "move_part":
            pid = find_part(det, str(value))
            dl = resolve(desc, det, target, "link").link
            assert dl is not None
            return ReviewEdit(op=op, link_parts=list(dl.part_paths), part=pid,
                              part_hashes={p: hashes[p] for p in dl.part_paths + [pid]},
                              text=text)
        dl = resolve(desc, det, target, "link").link
        assert dl is not None
        return ReviewEdit(op=op, link_parts=list(dl.part_paths), name=str(value),
                          part_hashes={p: hashes[p] for p in dl.part_paths}, text=text)
    dj = resolve(desc, det, target, "joint").joint
    assert dj is not None
    pp, cp = _parts_of(det, dj.parent), _parts_of(det, dj.child)
    e = ReviewEdit(op=op, parent_parts=pp, child_parts=cp,  # type: ignore[arg-type]
                   part_hashes={p: hashes[p] for p in pp + cp}, text=text)
    if op == "set_type":
        e.type = value
    elif op == "set_axis":
        a = np.asarray(value, float)
        if np.linalg.norm(a) < 1e-12:
            raise ValueError("axis must not be zero")
        # joint frame at the zero pose = world axes; the stored pose differs by the
        # parent link's rotation at q = home
        j = desc.joint(target)
        R = link_poses(desc, home_config(desc))[j.parent][:3, :3]      # type: ignore[union-attr]
        w = R @ (a / np.linalg.norm(a))
        e.axis_world = (float(w[0]), float(w[1]), float(w[2]))
    elif op == "set_home":
        e.home = float(value)
    elif op == "set_limits":
        bad = [k for k in value if k not in LIMIT_KEYS]
        if bad:
            raise ValueError(f"unknown limit(s) {bad}; use {', '.join(LIMIT_KEYS)}")
        e.limits = {k: float(v) for k, v in value.items()}
    elif op == "rename_joint":
        e.name = str(value)
    elif op != "confirm":
        raise ValueError(f"unknown review op {op!r}")
    return e


def find_part(det: Detection, ref: str) -> str:
    """Part id from a part id, or a unique part file name (with or without '#k')."""
    ids = [p for l in det.links for p in l.part_paths]
    if ref in ids:
        return ref
    hits = [p for p in ids if p.rsplit("/", 1)[-1] == ref or p.rsplit("/", 1)[-1].split(".")[0]
            == ref]
    if len(hits) == 1:
        return hits[0]
    raise KeyError(f"part {ref!r}: {'ambiguous' if hits else 'not found'}"
                   + (f" ({', '.join(h.rsplit('/', 1)[-1] for h in hits)})" if hits else ""))


JOINT_TYPES: tuple[JointType, ...] = ("revolute", "continuous", "prismatic", "fixed")
