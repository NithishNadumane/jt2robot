"""Compare a detection (geometry / hints) with the CAD model and with a reference
detection (Tecnomatix).

Everything is in the JT world frame at the stored pose, so axes compare directly.
Links are matched by shared parts (most parts in common); a joint matches the
reference joint between the same two links. Two measurements per joint:

(a) **vs CAD** (the pass/fail metric): the CAD surfaces of revolution of both
    links near the joint that are within ``surface_angle_deg`` (1 deg) and
    ``surface_dist`` (1 mm) of the detected axis, i.e. the bearing seats, bores
    and housings the joint turns on. Reported: their number, the largest angle
    between the detected axis and any of them, and the largest distance between
    the detected axis and any of them at the joint's contact.
(b) **vs reference** (informational): angle between the axis *lines* and the
    distance from the reference axis of the point on the detected axis closest
    to the joint's contact centroid. The direction sign is reported separately:
    sign conventions are a choice, not an error.

The window in (a) is about 4x wider than the inlier tolerance detection uses,
so surfaces that disagree with the detected axis are counted, not filtered out.

:func:`flatten_assembly` builds the hard test case: every part directly under
one root node, no link nodes, no Tecnomatix data.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np

from jtreader.model import JTModel, Node

from .detect import Detection, DetectedJoint, part_ids
from .geodetect import _angle_deg, closest_point


@dataclass
class LinkMatch:
    name: str
    ref: str | None
    parts: int
    shared: int                         # parts also in the matched reference link
    ref_parts: int


@dataclass
class JointMatch:
    ref: DetectedJoint
    test: DetectedJoint | None
    reversed: bool = False              # parent/child swapped relative to the reference
    angle_deg: float | None = None
    pos_mm: float | None = None
    sign: int | None = None             # +1 same direction, -1 opposite
    # (a) detected axis vs the CAD surfaces near the joint
    cad_n: int = 0                      # number of CAD surfaces of revolution
    cad_deg: float | None = None        # max angle to them
    cad_mm: float | None = None         # max distance to them at the contact

    @property
    def type_ok(self) -> bool:
        return self.test is not None and _kind(self.test.type) == _kind(self.ref.type)


@dataclass
class DetectionComparison:
    links: list[LinkMatch]
    joints: list[JointMatch]
    extra: list[DetectedJoint] = field(default_factory=list)   # detected, not in the reference

    def passed(self, angle_tol: float, pos_tol: float) -> bool:
        """Every reference joint found with the right type, and its axis within the
        tolerances of the CAD surfaces it turns on (metric a)."""
        return all(j.test is not None and j.type_ok and j.cad_n > 0
                   and j.cad_deg is not None and j.cad_deg <= angle_tol
                   and j.cad_mm is not None and j.cad_mm <= pos_tol for j in self.joints)

    @staticmethod
    def _max(vals) -> float:
        vals = [v for v in vals if v is not None]
        return max(vals) if vals else math.nan

    @property
    def max_cad_angle(self) -> float:
        return self._max(j.cad_deg for j in self.joints)

    @property
    def max_cad_pos(self) -> float:
        return self._max(j.cad_mm for j in self.joints)

    @property
    def max_angle(self) -> float:
        return self._max(j.angle_deg for j in self.joints)

    @property
    def max_pos(self) -> float:
        return self._max(j.pos_mm for j in self.joints)


def _kind(t: str) -> str:
    return "revolute" if t in ("revolute", "continuous") else t


def _line_dist(c: np.ndarray, a: np.ndarray, x: np.ndarray) -> float:
    d = x - c
    return float(np.linalg.norm(d - np.dot(d, a) * a))


def compare_detections(ref: Detection, test: Detection) -> DetectionComparison:
    ref_of: dict[str, str | None] = {}
    links: list[LinkMatch] = []
    ref_parts = {l.name: set(l.part_paths) for l in ref.links}
    for l in test.links:
        mine = set(l.part_paths)
        best = max(ref_parts, key=lambda r: len(mine & ref_parts[r]), default=None)
        shared = len(mine & ref_parts[best]) if best is not None else 0
        ref_of[l.name] = best if shared else None
        links.append(LinkMatch(l.name, ref_of[l.name], len(mine), shared,
                               len(ref_parts[best]) if best is not None and shared else 0))

    joints: list[JointMatch] = []
    matched: set[int] = set()
    for rj in ref.joints:
        jm = JointMatch(rj, None)
        for tj in test.joints:
            pair = (ref_of.get(tj.parent), ref_of.get(tj.child))
            if pair == (rj.parent, rj.child) or pair == (rj.child, rj.parent):
                jm.test, jm.reversed = tj, pair != (rj.parent, rj.child)
                matched.add(id(tj))
                break
        if jm.test is not None and jm.test.type != "fixed":
            ra = rj.axis_dir / np.linalg.norm(rj.axis_dir)
            ta = jm.test.axis_dir / np.linalg.norm(jm.test.axis_dir)
            dot = float(np.dot(ra, ta))
            jm.angle_deg = math.degrees(math.acos(min(1.0, abs(dot))))
            jm.sign = 1 if dot >= 0 else -1
            where = jm.test.location if jm.test.location is not None else jm.test.axis_point
            q = closest_point(jm.test.axis_point, ta, where)
            jm.pos_mm = _line_dist(rj.axis_point, ra, q) * 1e3
            surf = jm.test.surfaces
            if surf:
                jm.cad_n = len(surf)
                jm.cad_deg = max(_angle_deg(ta, a) for _, _, a in surf)
                jm.cad_mm = max(_line_dist(p, a / np.linalg.norm(a), q) for _, p, a in surf) * 1e3
        joints.append(jm)
    extra = [j for j in test.joints if id(j) not in matched]
    return DetectionComparison(links, joints, extra)


def joint_rows(c: DetectionComparison) -> list[list[str]]:
    """Table rows (header first) for printing or Markdown."""
    f = lambda v, fmt=".4f": "-" if v is None else format(v, fmt)  # noqa: E731
    rows = [["reference joint", "detected joint", "axis source", "type ref/det",
             "(a) CAD surf.", "(a) angle (deg)", "(a) pos (mm)",
             "(b) angle (deg)", "(b) pos (mm)", "sign", "conf"]]
    for j in c.joints:
        t = j.test
        if t is None:
            rows.append([j.ref.name, "NOT FOUND", "-", f"{j.ref.type}/-"] + ["-"] * 7)
            continue
        name = t.name + (" (reversed)" if j.reversed else "")
        rows.append([j.ref.name, name, t.axis_source, f"{_kind(j.ref.type)}/{t.type}",
                     str(j.cad_n), f(j.cad_deg), f(j.cad_mm), f(j.angle_deg), f(j.pos_mm),
                     "-" if j.sign is None else f"{j.sign:+d}", f"{t.confidence:.2f}"])
    return rows


NUMERIC_COLS = {4, 5, 6, 7, 8, 10}


def flatten_assembly(model: JTModel, root: str = "root") -> tuple[JTModel, dict[str, str]]:
    """Copy of ``model`` with every part directly under one root node: no link or
    sub-assembly nodes, no kinematics, no root (Tecnomatix) properties, no part
    ``link`` tags. Part names and geometry are kept. Returns the copy and a map
    old part id -> new part id (see :func:`jt2robot.detect.part_ids`)."""
    flat = copy.copy(model)
    flat.parts = []
    for p in model.parts:
        q = copy.copy(p)
        q.path = f"/{root}/{p.name}"
        q.link = None
        flat.parts.append(q)
    flat.kinematics = None
    flat.properties = {}
    flat.root = Node(name=root, kind="Partition", path=f"/{root}",
                     children=[Node(name=q.name, kind="Part", path=q.path,
                                    world_transform=q.world_transform) for q in flat.parts])
    return flat, dict(zip(part_ids(model), part_ids(flat)))


def remap_parts(det: Detection, id_map: dict[str, str]) -> Detection:
    """``det`` with its links' part ids translated through ``id_map``."""
    out = copy.copy(det)
    out.links = []
    for l in det.links:
        l2 = copy.copy(l)
        l2.part_paths = [id_map.get(p, p) for p in l.part_paths]
        out.links.append(l2)
    return out


def link_rows(c: DetectionComparison) -> list[list[str]]:
    rows = [["detected link", "parts", "reference link", "shared parts"]]
    for l in c.links:
        rows.append([l.name, str(l.parts), l.ref or "-",
                     f"{l.shared}/{l.ref_parts}" if l.ref else "-"])
    return rows


def markdown_table(rows: list[list[str]], right: set[int] = frozenset()) -> str:
    out = ["| " + " | ".join(rows[0]) + " |",
           "|" + "|".join("---:" if i in right else "---" for i in range(len(rows[0]))) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)
