"""Forward kinematics computed from robot.yaml alone (URDF semantics).

Used to place link meshes (step B) and to validate against reference URDFs (step D).
"""

from __future__ import annotations

import math

import numpy as np

from .schema import Joint, Origin, RobotDescription


def rpy_matrix(rpy) -> np.ndarray:
    """URDF fixed-axis roll/pitch/yaw: R = Rz(y)·Ry(p)·Rx(r)."""
    r, p, y = rpy
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def rpy_from_matrix(R: np.ndarray) -> np.ndarray:
    """Inverse of :func:`rpy_matrix` (gimbal lock: everything in yaw)."""
    p = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(p)) > 1e-9:
        r = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(R[1, 0], R[0, 0])
    else:
        r, y = 0.0, math.atan2(-R[0, 1], R[1, 1])
    return np.array([r, p, y])


def origin_matrix(o: Origin) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rpy_matrix(o.rpy)
    T[:3, 3] = o.xyz
    return T


def joint_motion(j: Joint, q: float) -> np.ndarray:
    """Motion of the child frame caused by joint value ``q`` (in the joint frame)."""
    T = np.eye(4)
    if j.type in ("revolute", "continuous"):
        a = np.asarray(j.axis, float)
        a = a / np.linalg.norm(a)
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        T[:3, :3] = np.eye(3) + math.sin(q) * K + (1 - math.cos(q)) * (K @ K)
    elif j.type == "prismatic":
        T[:3, 3] = q * np.asarray(j.axis, float)
    return T


def link_poses(desc: RobotDescription, q: dict[str, float] | None = None) -> dict[str, np.ndarray]:
    """World pose (base_link = world) of every link for joint values ``q`` (default 0).

    Mimic joints follow their leader: q = multiplier * q_leader + offset.
    """
    q = dict(q or {})
    for j in desc.joints:
        if j.mimic is not None:
            q[j.name] = j.mimic.multiplier * q.get(j.mimic.joint, 0.0) + j.mimic.offset
    out = {desc.robot.base_link: np.eye(4)}
    pending = list(desc.joints)
    while pending:
        progressed = False
        for j in list(pending):
            if j.parent in out:
                out[j.child] = out[j.parent] @ origin_matrix(j.origin) @ joint_motion(j, q.get(j.name, 0.0))
                pending.remove(j)
                progressed = True
        if not progressed:
            raise ValueError(f"joints not connected to {desc.robot.base_link}: "
                             f"{[j.name for j in pending]}")
    return out


def home_config(desc: RobotDescription) -> dict[str, float]:
    """Joint values of the pose the source geometry is stored in."""
    return {j.name: j.home for j in desc.joints}


def interface_pose(desc: RobotDescription, name: str, q: dict[str, float] | None = None) -> np.ndarray:
    i = next(x for x in desc.interfaces if x.name == name)
    return link_poses(desc, q)[i.link] @ origin_matrix(i.origin)
