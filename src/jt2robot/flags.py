"""Confidence flags for geometry-detected revolute joints (review step, FR-5).

Geometry shows where two bodies *could* turn. Two situations make that weak
evidence, and each lowers the joint's confidence with a stated reason (written
to robot.yaml as ``confidence_notes``), so a reviewer looks at those joints
first:

1. **Possible press-fit roll.** A part at the contact is a long round part (a
   shaft, tube or pin): its length along the candidate axis is at least
   ``long_ratio`` times its diameter, most of its surface is round about that
   axis, and it is also seated coaxially at its *other* end. A tube held in round
   sockets at both ends can geometrically spin about its own length axis, but in
   a machine it is usually pressed, glued or bolted: the "joint" may be rigid.
2. **Weak turning-contact evidence.** Little of the contact lies on faces that
   allow turning, the supporting surfaces cover only part of a circle, or no
   exact CAD surface of revolution was found (axis fitted to raw vertices).

Nothing here is specific to one robot: the tests are ratios and tolerances of
the meshes themselves.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from jtreader.model import JTModel

from .detect import Detection, DetectedJoint, DetectedLink, _link_mesh, part_ids
from .geodetect import (GeometryAnalysis, LinkMesh, azimuth_coverage, normal_line_dist, radial,
                        surface_distance)


@dataclass
class FlagParams:
    long_ratio: float = 1.5          # length / diameter along the axis: "long"
    round_share: float = 0.7         # share of the part's vertices round about the axis
    far_end: float = 0.5             # other end: at least this share of the length away
    seat_coverage: float = 90.0      # deg: other-end contact must go this far round the axis
    seat_consistency: float = 0.8    # share of the other-end contact compatible with turning
    roll_cap: float = 0.3            # confidence cap for a possible press-fit roll
    consistency_ok: float = 0.95     # below: weak turning contact
    consistency_cap: float = 0.6
    coverage_ok: float = 180.0       # deg, below on either link: partial seats
    coverage_cap: float = 0.7
    no_seat_cap: float = 0.6         # axis from raw vertices, no exact surface of revolution


def flag_joints(model: JTModel, det: Detection, ga: GeometryAnalysis,
                prm: FlagParams | None = None) -> None:
    """Lower ``confidence`` of weakly supported geometry revolute joints (in place)
    and record the reasons in ``DetectedJoint.flags``."""
    prm = prm or FlagParams()
    todo = [j for j in det.joints if j.type == "revolute" and j.axis_source == "geometry"]
    if not todo:
        return
    names = {pid: pid.rsplit("/", 1)[-1] for pid in part_ids(model)}   # unique (#k)
    links = {l.name: l for l in det.links}
    cache: dict[str, LinkMesh] = {}

    def mesh(pid: str) -> LinkMesh:
        if pid not in cache:
            cache[pid] = _link_mesh(model, DetectedLink(pid, part_paths=[pid]))
        return cache[pid]

    for j in todo:
        caps: list[tuple[float, str]] = []
        if j.contact_consistency is not None and j.contact_consistency < prm.consistency_ok:
            caps.append((prm.consistency_cap, f"weak turning contact: only "
                         f"{j.contact_consistency:.0%} of the contact lies on faces that allow "
                         f"turning about the axis"))
        if j.coverage is not None and min(j.coverage) < prm.coverage_ok:
            caps.append((prm.coverage_cap, f"partial seats: the turning surfaces cover only "
                         f"{min(j.coverage):.0f} deg of the circle on one link"))
        if not j.evidence:
            caps.append((prm.no_seat_cap, "no exact CAD surface of revolution: axis fitted to "
                         "mesh vertices"))
        roll = _press_fit_roll(j, links, ga, mesh, names, prm)
        if roll:
            caps.append((prm.roll_cap, roll))
        for cap, why in caps:
            j.confidence = round(min(j.confidence, cap), 3)
            j.flags.append(why)


def _press_fit_roll(j: DetectedJoint, links: dict[str, DetectedLink], ga: GeometryAnalysis,
                    mesh, names: dict[str, str], prm: FlagParams) -> str | None:
    """Reason text if a part at this joint's contact is a long round part turning
    about its own length axis and seated coaxially at its other end."""
    c, a = np.asarray(j.axis_point, float), np.asarray(j.axis_dir, float)
    a = a / np.linalg.norm(a)
    tol, inl = ga.tol.contact, ga.tol.inlier
    sides = ((j.parent, j.child), (j.child, j.parent))
    every = [p for l in links.values() for p in l.part_paths]
    for mine, other in sides:
        O = ga.meshes[other]
        for pid in links[mine].part_paths:
            P = mesh(pid)
            if P.empty:
                continue
            d, _ = surface_distance(P.V, O, tol)
            touch = np.isfinite(d)
            if not touch.any():
                continue                                  # not at this joint's contact
            t = (P.V - c) @ a
            rad = np.linalg.norm((P.V - c) - np.outer(t, a), axis=1)
            length, diam = float(t.max() - t.min()), 2 * float(rad.max())
            if diam <= 0 or length / diam < prm.long_ratio:
                continue
            ok = (radial(P.N, a) & (normal_line_dist(P.V, P.N, c, a) < inl)) | (np.abs(P.N @ a) > 0.95)
            if ok.mean() < prm.round_share:
                continue
            t_joint = float(np.mean(t[touch]))
            far = np.abs(t - t_joint) >= prm.far_end * length
            if not far.any():
                continue
            for qid in every:
                if qid == pid:
                    continue
                Q = mesh(qid)
                dq, _ = surface_distance(P.V[far], Q, tol)
                hit = np.flatnonzero(far)[np.isfinite(dq)]
                if len(hit) == 0:
                    continue
                cons = float(ok[hit].mean())
                cov = azimuth_coverage(P.V[hit], c, a)
                if cons >= prm.seat_consistency and cov >= prm.seat_coverage:
                    return (f"possible press-fit roll: part '{names.get(pid, pid)}' is a long "
                            f"round part (length/diameter {length / diam:.1f}, "
                            f"{ok.mean():.0%} round about the axis) that would turn about its "
                            f"own length axis, and its other end is seated coaxially in "
                            f"'{names.get(qid, qid)}'")
    return None
