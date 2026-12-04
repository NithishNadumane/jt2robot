"""Public data model returned by :func:`jtreader.read_jt`.

All transforms are 4x4 float64 matrices in column-vector convention
(``p_world = T @ [x, y, z, 1]``) with translations in metres.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .attributes import Material
    from .cojt_kinematics import Kinematics
    from .file import FileHeader, JTFile
    from .properties import LateLoaded
    from .segments import SegmentInfo


def _eye() -> np.ndarray:
    return np.eye(4)


@dataclass
class Mesh:
    """Triangle mesh in the shape's local frame (units: metres)."""

    vertices: np.ndarray                 # (N, 3) float
    triangles: np.ndarray                # (M, 3) int
    normals: np.ndarray | None = None    # (N, 3) float, per vertex

    @property
    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        return self.vertices.min(axis=0), self.vertices.max(axis=0)


@dataclass
class ShapeRef:
    """A shape node found under a part: where its geometry lives and where it sits."""

    object_id: int
    kind: str                                    # e.g. "TriStripSetShape"
    world_transform: np.ndarray                  # 4x4, metres
    units_scale: float                           # metres per model unit for this shape's data
    bbox: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None  # model units
    late_loaded: list["LateLoaded"] = field(default_factory=list)   # -> Shape LOD segment(s)
    mesh: Mesh | None = None                     # filled in step 3


@dataclass
class Node:
    """A node of the assembly tree (instances are kept as their own nodes)."""

    name: str
    kind: str                                    # "Partition", "MetaData", "Instance", "Part", ...
    object_id: int | None = None
    path: str = ""
    children: list["Node"] = field(default_factory=list)
    local_transform: np.ndarray = field(default_factory=_eye)   # metres
    world_transform: np.ndarray = field(default_factory=_eye)   # metres
    properties: dict[str, object] = field(default_factory=dict)
    material: "Material | None" = None
    lod_alternatives: int = 0                    # >0 for LOD nodes: children not followed

    def walk(self):
        """Yield (depth, node) depth-first."""
        stack: list[tuple[int, Node]] = [(0, self)]
        while stack:
            d, n = stack.pop()
            yield d, n
            stack.extend((d + 1, c) for c in reversed(n.children))


@dataclass
class Part:
    """One placed occurrence of a CAD part (a Part Node reached through the tree)."""

    name: str
    path: str                                    # "/UR5/BASE/..." (instance names)
    object_id: int                               # Part Node object ID (shared by occurrences)
    world_transform: np.ndarray                  # 4x4, metres
    units: str | None = None
    material: "Material | None" = None
    shapes: list[ShapeRef] = field(default_factory=list)
    late_loaded: list["LateLoaded"] = field(default_factory=list)  # B-Rep, PMI, ... on the part
    link: str | None = None                      # kinematic link name (from .cojt), if any

    @property
    def position(self) -> np.ndarray:
        return self.world_transform[:3, 3]

    @property
    def meshes(self) -> list[Mesh]:
        return [s.mesh for s in self.shapes if s.mesh is not None]


@dataclass
class JTModel:
    """Everything read from one JT file."""

    source: str
    file: "JTFile"
    segments: list["SegmentInfo"] = field(default_factory=list)
    root: Node | None = None
    parts: list[Part] = field(default_factory=list)
    units: str | None = None                     # root units as stored in the file
    properties: dict[str, object] = field(default_factory=dict)   # root node properties
    kinematics: "Kinematics | None" = None

    @property
    def header(self) -> "FileHeader":
        return self.file.header

    @property
    def version(self) -> str:
        return self.file.header.version
