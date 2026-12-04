"""Minimal URDF reader + forward kinematics (numpy only), for validation.

Reads any URDF (e.g. the output of ``xacro``): joint origins, axes, types and
mimic tags. ``pose(q, base, tip)`` gives the 4x4 pose of ``tip`` in ``base``.
Used to compare a generated URDF with a reference URDF on equal terms.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .kinematics import rpy_matrix


@dataclass
class UJoint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray            # 4x4
    axis: np.ndarray              # unit, joint frame
    lower: float | None = None
    upper: float | None = None
    mimic: tuple[str, float, float] | None = None   # (joint, multiplier, offset)


def _floats(s: str | None, n: int = 3) -> np.ndarray:
    return np.zeros(n) if not s else np.array([float(x) for x in s.split()])


class URDF:
    def __init__(self, path: str | Path):
        root = ET.parse(path).getroot()
        self.name = root.get("name", "")
        self.links = [l.get("name") for l in root.findall("link")]
        self.joints: dict[str, UJoint] = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            T = np.eye(4)
            if o is not None:
                T[:3, :3] = rpy_matrix(_floats(o.get("rpy")))
                T[:3, 3] = _floats(o.get("xyz"))
            ax = j.find("axis")
            a = _floats(ax.get("xyz")) if ax is not None else np.array([1.0, 0, 0])
            lim = j.find("limit")
            m = j.find("mimic")
            self.joints[j.get("name")] = UJoint(
                name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"),
                child=j.find("child").get("link"), origin=T, axis=a / np.linalg.norm(a),
                lower=float(lim.get("lower")) if lim is not None and lim.get("lower") else None,
                upper=float(lim.get("upper")) if lim is not None and lim.get("upper") else None,
                mimic=(m.get("joint"), float(m.get("multiplier", 1)), float(m.get("offset", 0)))
                if m is not None else None)
        self._by_child = {j.child: j for j in self.joints.values()}

    @property
    def movable(self) -> list[UJoint]:
        return [j for j in self.joints.values()
                if j.type in ("revolute", "continuous", "prismatic") and j.mimic is None]

    def chain(self, base: str, tip: str) -> list[UJoint]:
        """Joints from ``base`` down to ``tip`` (tip must be a descendant of base)."""
        out: list[UJoint] = []
        cur = tip
        while cur != base:
            j = self._by_child.get(cur)
            if j is None:
                raise ValueError(f"{tip} is not below {base}")
            out.append(j)
            cur = j.parent
        return out[::-1]

    def _motion(self, j: UJoint, q: dict[str, float]) -> np.ndarray:
        v = q.get(j.name, 0.0)
        if j.mimic is not None:
            v = j.mimic[1] * q.get(j.mimic[0], 0.0) + j.mimic[2]
        T = np.eye(4)
        if j.type in ("revolute", "continuous"):
            a = j.axis
            K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
            T[:3, :3] = np.eye(3) + math.sin(v) * K + (1 - math.cos(v)) * (K @ K)
        elif j.type == "prismatic":
            T[:3, 3] = v * j.axis
        return T

    def root(self) -> str:
        roots = [l for l in self.links if l not in self._by_child]
        if len(roots) != 1:
            raise ValueError(f"URDF has {len(roots)} root links")
        return roots[0]

    def _from_root(self, q: dict[str, float], link: str) -> np.ndarray:
        T = np.eye(4)
        for j in self.chain(self.root(), link):
            T = T @ j.origin @ self._motion(j, q)
        return T

    def pose(self, q: dict[str, float], base: str, tip: str) -> np.ndarray:
        """Pose of ``tip`` in ``base``; any two links of the tree (not only ancestor/descendant)."""
        return np.linalg.inv(self._from_root(q, base)) @ self._from_root(q, tip)


def rotation_angle_deg(R: np.ndarray) -> float:
    """Angle of a rotation matrix, degrees (robust near 0)."""
    c = (np.trace(R) - 1) / 2
    s = np.linalg.norm([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    return math.degrees(math.atan2(s, c))
