"""Mesh helpers: merging, convex hull, mass properties.

Mass properties use the divergence theorem over signed tetrahedra (origin + each
triangle). CAD tessellations from JT are rarely watertight (every CAD face is
tessellated on its own, so neighbouring faces leave hairline cracks), but the
signed-volume integrals are still accurate when the cracks are small. A part is
integrated as-is when its volume is positive and not larger than its convex hull's;
otherwise its convex hull is used as the solid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TriMesh:
    vertices: np.ndarray                 # (N, 3) float64
    triangles: np.ndarray                # (M, 3) int64
    normals: np.ndarray | None = None    # (N, 3) per vertex

    def transformed(self, T: np.ndarray) -> "TriMesh":
        R, t = T[:3, :3], T[:3, 3]
        n = None if self.normals is None else self.normals @ R.T
        return TriMesh(self.vertices @ R.T + t, self.triangles.copy(), n)

    @property
    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        return self.vertices.min(axis=0), self.vertices.max(axis=0)


def merge(meshes: list[TriMesh]) -> TriMesh:
    meshes = [m for m in meshes if len(m.triangles)]
    if not meshes:
        return TriMesh(np.zeros((0, 3)), np.zeros((0, 3), np.int64))
    off = np.cumsum([0] + [len(m.vertices) for m in meshes[:-1]])
    v = np.concatenate([m.vertices for m in meshes])
    t = np.concatenate([m.triangles + o for m, o in zip(meshes, off)])
    n = (np.concatenate([m.normals for m in meshes])
         if all(m.normals is not None for m in meshes) else None)
    return TriMesh(v, t.astype(np.int64), n)


def convex_hull(points: np.ndarray) -> TriMesh:
    """Convex hull with outward-facing triangles (scipy's Qhull)."""
    from scipy.spatial import ConvexHull

    pts = np.unique(np.round(np.asarray(points, float), 9), axis=0)
    hull = ConvexHull(pts)
    tris = hull.simplices.copy()
    # Qhull's facet equations give outward normals; make winding agree with them.
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), hull.equations[:, :3]) < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    used = np.unique(tris)
    remap = np.full(len(pts), -1)
    remap[used] = np.arange(len(used))
    return TriMesh(pts[used], remap[tris])


@dataclass
class MassProps:
    volume: float                        # m^3
    com: np.ndarray                      # (3,)
    second_moment: np.ndarray            # (3,3) ∫ x xᵀ dV about the origin, unit density


def mass_props(m: TriMesh) -> MassProps:
    """Volume, centroid and second moment of the solid bounded by ``m`` (unit density)."""
    a = m.vertices[m.triangles[:, 0]]
    b = m.vertices[m.triangles[:, 1]]
    c = m.vertices[m.triangles[:, 2]]
    vol6 = np.einsum("ij,ij->i", a, np.cross(b, c))          # 6 x signed tet volume
    vol = vol6.sum() / 6.0
    s = a + b + c
    com = (vol6[:, None] * s).sum(axis=0) / 24.0 / vol if vol != 0 else s.mean(axis=0) / 3
    # ∫ x xᵀ over tet (0,a,b,c) = V/20 · (a aᵀ + b bᵀ + c cᵀ + s sᵀ)
    w = vol6 / 6.0 / 20.0
    C = (np.einsum("i,ij,ik->jk", w, a, a) + np.einsum("i,ij,ik->jk", w, b, b)
         + np.einsum("i,ij,ik->jk", w, c, c) + np.einsum("i,ij,ik->jk", w, s, s))
    return MassProps(vol, com, C)


def solid_props(m: TriMesh) -> tuple[MassProps, str]:
    """Mass properties of a part: its own mesh if usable, else its convex hull."""
    hull = mass_props(convex_hull(m.vertices))
    own = mass_props(m)
    if 0 < own.volume <= hull.volume * 1.02:
        return own, "mesh"
    return hull, "convex hull"


def inertia_about_com(props: list[MassProps], mass: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Combine solids of uniform density with total ``mass``.

    Returns (com, inertia tensor about com, density).
    """
    V = sum(p.volume for p in props)
    if V <= 0:
        raise ValueError("total volume is not positive")
    rho = mass / V
    com = sum(p.volume * p.com for p in props) / V
    C = rho * sum(p.second_moment for p in props) - mass * np.outer(com, com)
    I = np.trace(C) * np.eye(3) - C
    return com, (I + I.T) / 2, rho


def is_valid_inertia(I: np.ndarray, tol: float = 1e-12) -> bool:
    """Positive definite and satisfying the triangle inequality."""
    ev = np.linalg.eigvalsh(I)
    return bool(ev.min() > tol and all(ev[i] + ev[j] >= ev[k] - tol
                                       for i, j, k in ((0, 1, 2), (1, 2, 0), (0, 2, 1))))
