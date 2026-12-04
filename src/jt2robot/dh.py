"""Joint axes from Denavit-Hartenberg rows given in a hints file.

A DH table fixes every joint axis relative to frame 0. ``hints.dh.base`` places
frame 0 in the JT world frame; each joint's ``home`` value (its joint variable at
the pose the JT geometry is stored in) is added to theta (revolute) or d
(prismatic), so the axes come out in the same frame and pose as the geometry.

Conventions (Spong, Hutchinson & Vidyasagar, "Robot Modeling and Control", 3.2;
Craig, "Introduction to Robotics", 3.4):

- standard:  T_i = T_{i-1} Rz(theta_i) Tz(d_i) Tx(a_i) Rx(alpha_i); joint i turns
  about z_{i-1}, through the origin of frame i-1.
- modified:  T_i = T_{i-1} Rx(alpha_{i-1}) Tx(a_{i-1}) Rz(theta_i) Tz(d_i); joint i
  turns about z_i. (Each row holds alpha/a of the *previous* link, as in Craig.)
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .kinematics import rpy_matrix

if TYPE_CHECKING:
    from .hints import Hints, JointHint


def _rz(t: float) -> np.ndarray:
    T = np.eye(4)
    T[:2, :2] = [[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]
    return T


def _rx(t: float) -> np.ndarray:
    T = np.eye(4)
    T[1:3, 1:3] = [[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]
    return T


def _tr(x: float = 0.0, z: float = 0.0) -> np.ndarray:
    T = np.eye(4)
    T[0, 3], T[2, 3] = x, z
    return T


def dh_chain_order(joints: dict[str, "JointHint"], messages: list[str]) -> list[str]:
    """Keys of the joints with a ``dh`` row, base first.

    Follows parent/child links from the joint whose parent is no other DH joint's
    child. Falls back to the order in the hints file when that is not one chain.
    """
    keys = [k for k, j in joints.items() if j.dh is not None]
    if len(keys) < 2:
        return keys
    by_parent: dict[str, str] = {}
    children = set()
    for k in keys:
        j = joints[k]
        if j.parent is None or j.child is None or j.parent.lower() in by_parent:
            messages.append("DH joints do not form one parent/child chain; using their order in "
                            "the hints file")
            return keys
        by_parent[j.parent.lower()] = k
        children.add(j.child.lower())
    roots = [k for k in keys if joints[k].parent.lower() not in children]   # type: ignore[union-attr]
    if len(roots) != 1:
        messages.append("DH joints do not form one parent/child chain; using their order in "
                        "the hints file")
        return keys
    order = [roots[0]]
    while len(order) < len(keys):
        nxt = by_parent.get(joints[order[-1]].child.lower())           # type: ignore[union-attr]
        if nxt is None or nxt in order:
            messages.append("DH joints do not form one parent/child chain; using their order "
                            "in the hints file")
            return keys
        order.append(nxt)
    return order


def dh_axes(hints: "Hints", messages: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Joint key -> (point on the axis, unit direction), JT world frame, stored pose."""
    order = dh_chain_order(hints.joints, messages)
    if not order:
        return {}
    settings = hints.dh
    conv = settings.convention if settings is not None else "standard"
    T = np.eye(4)
    if settings is not None:
        T[:3, :3] = rpy_matrix(settings.base.rpy)
        T[:3, 3] = settings.base.xyz
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for k in order:
        j = hints.joints[k]
        row = j.dh
        assert row is not None
        q = j.home or 0.0
        prismatic = j.type == "prismatic"
        theta = row.theta + (0.0 if prismatic else q)
        d = row.d + (q if prismatic else 0.0)
        if conv == "standard":
            out[k] = (T[:3, 3].copy(), T[:3, 2].copy())
            T = T @ _rz(theta) @ _tr(z=d) @ _tr(x=row.a) @ _rx(row.alpha)
        else:
            T = T @ _rx(row.alpha) @ _tr(x=row.a)
            out[k] = (T[:3, 3].copy(), T[:3, 2].copy())
            T = T @ _rz(theta) @ _tr(z=d)
    return out
