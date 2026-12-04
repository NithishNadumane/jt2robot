"""Link frames and the zero pose.

The JT geometry is stored at the robot's *home* pose (UR5: j2 = j4 = -pi/2).
We want URDF joint value == Tecnomatix joint value, so the URDF zero pose is
the JT pose with every joint rotated back by its home value.

Method (all in the JT world frame, which for the UR5 is Z-up with the base
plate on z = 0):

1. Walk the joint tree from the base link. For each link L keep ``M_L``, the
   rigid motion that carries L's stored (home) geometry to its zero-pose place.
   ``M_base = I``. For joint j (parent P, child C, axis through p with
   direction a, both at home pose):

       M_C = M_P · Rot(p, a, 0 - home_j)

   The axis is fixed in the parent, so it is rotated about first and then
   carried along by the parent's own motion.
2. At the zero pose, every link frame is **aligned with the world axes**, and
   its origin is the point on its parent joint's (zero-pose) axis closest to the
   parent frame's origin. The base link's frame is the world frame.
3. Hence every joint has ``rpy = 0``, ``xyz = o_C - o_P`` and ``axis`` = the
   zero-pose axis direction (the same in world and link axes).

Geometry stored at home, point ``v`` of link L, in the link frame:
``F_L^-1 · M_L · v`` (used in step B for meshes).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .detect import Detection, DetectedJoint


def rot_about_axis(point: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """4x4 rotation by ``angle`` (right hand) about the line (point, axis)."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = point - R @ point
    return T


def joint_motion_about(jtype: str, point: np.ndarray, axis: np.ndarray, q: float) -> np.ndarray:
    """4x4 motion of joint value ``q``: rotation about / translation along the axis
    line (point, axis); identity for fixed joints."""
    if jtype == "fixed":
        return np.eye(4)
    if jtype == "prismatic":
        T = np.eye(4)
        T[:3, 3] = q * np.asarray(axis, float) / np.linalg.norm(axis)
        return T
    return rot_about_axis(point, axis, q)


def closest_point_on_line(point: np.ndarray, axis: np.ndarray, target: np.ndarray) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    return point + np.dot(target - point, a) * a


@dataclass
class LinkFrame:
    name: str                                   # source link name
    motion: np.ndarray                          # M_L: home geometry -> zero pose (world)
    frame: np.ndarray                           # F_L: link frame at zero pose (world)
    parent_joint: str | None = None


@dataclass
class JointFrame:
    name: str                                   # source joint name
    xyz: np.ndarray                             # child origin in parent frame
    rpy: np.ndarray                             # always 0 with world-aligned frames
    axis: np.ndarray                            # unit, child frame


@dataclass
class Frames:
    base: str
    links: dict[str, LinkFrame] = field(default_factory=dict)
    joints: dict[str, JointFrame] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)      # joints, base outwards
    unattached: list[str] = field(default_factory=list)  # links not reachable by joints
    notes: list[str] = field(default_factory=list)


def find_base(det: Detection) -> str:
    """The root link: a joint parent that is never a joint child.

    With several candidates, prefer one with no attachment parent.
    """
    children = {j.child for j in det.joints}
    roots = list(dict.fromkeys(j.parent for j in det.joints if j.parent not in children))
    if not roots:
        raise ValueError("joint graph has no root (cycle?)")
    if len(roots) > 1:
        parents = {l.name: l.parent for l in det.links}
        top = [r for r in roots if not parents.get(r)]
        if len(top) == 1:
            return top[0]
        raise ValueError(f"joint graph has several roots: {roots}")
    return roots[0]


def compute_frames(det: Detection, base: str | None = None) -> Frames:
    """Zero-pose motions and link frames for every link reachable from the base."""
    base = base or find_base(det)
    fr = Frames(base=base)
    fr.links[base] = LinkFrame(base, np.eye(4), np.eye(4))
    by_parent: dict[str, list[DetectedJoint]] = {}
    for j in det.joints:
        by_parent.setdefault(j.parent, []).append(j)

    queue = [base]
    while queue:
        pname = queue.pop(0)
        P = fr.links[pname]
        for j in by_parent.get(pname, []):
            if j.child in fr.links:
                fr.notes.append(f"joint {j.name}: link {j.child} already placed (loop), skipped")
                continue
            # Step 1: zero-pose motion of the child.
            M = P.motion @ joint_motion_about(j.type, j.axis_point, j.axis_dir, 0.0 - j.home)
            # Axis at zero pose (carried by the parent's motion).
            p0 = P.motion[:3, :3] @ j.axis_point + P.motion[:3, 3]
            a0 = P.motion[:3, :3] @ j.axis_dir
            a0 = a0 / np.linalg.norm(a0)
            # Step 2: world-aligned frame on the axis, closest to the parent origin
            # (fixed joints: at the attachment point itself).
            o = p0 if j.type == "fixed" else closest_point_on_line(p0, a0, P.frame[:3, 3])
            F = np.eye(4)
            F[:3, 3] = o
            fr.links[j.child] = LinkFrame(j.child, M, F, parent_joint=j.name)
            # Step 3: URDF joint origin and axis.
            fr.joints[j.name] = JointFrame(j.name, xyz=o - P.frame[:3, 3], rpy=np.zeros(3),
                                           axis=_clean(a0))
            fr.order.append(j.name)
            queue.append(j.child)
    for l in det.links:
        if l.name not in fr.links:
            fr.unattached.append(l.name)
    return fr


def _clean(v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Round away float noise (e.g. -0.0, 6e-17) without changing real values."""
    v = np.where(np.abs(v) < eps, 0.0, v)
    return v + 0.0


def forward_kinematics(det: Detection, fr: Frames, q: dict[str, float]) -> dict[str, np.ndarray]:
    """World pose of every link frame for joint values ``q`` (source joint names).

    Built only from ``Frames`` (URDF-style chain), so it checks the frames
    against the stored geometry: at q = home it must reproduce M_L^-1 · F_L.
    """
    out = {fr.base: fr.links[fr.base].frame.copy()}
    joints = {j.name: j for j in det.joints}
    for name in fr.order:
        j, jf = joints[name], fr.joints[name]
        T = np.eye(4)
        T[:3, 3] = jf.xyz
        T = out[j.parent] @ T @ joint_motion_about(j.type, np.zeros(3), jf.axis, q.get(name, 0.0))
        out[j.child] = T
    return out
