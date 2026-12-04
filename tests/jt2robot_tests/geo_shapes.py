"""Synthetic CAD-like meshes for geometry tests: smooth patches with exact vertex
normals, separate vertices at sharp edges (like a CAD tessellator)."""

from __future__ import annotations

import numpy as np

Surface = tuple[np.ndarray, np.ndarray, np.ndarray]


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def basis(axis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = unit(axis)
    e1 = np.cross(a, [1.0, 0, 0])
    if np.linalg.norm(e1) < 0.1:
        e1 = np.cross(a, [0, 1.0, 0])
    e1 = unit(e1)
    return e1, np.cross(a, e1), a


def cylinder(center, axis, r: float, z0: float, z1: float, n: int = 48, rings: int = 4,
             caps: bool = True, normals: bool = True) -> list[Surface]:
    """Side (one smooth patch, radial normals) plus two flat end caps."""
    e1, e2, a = basis(axis)
    c = np.asarray(center, float)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    zs = np.linspace(z0, z1, rings)
    radial = np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2            # (n, 3)
    V = np.array([c + r * radial[i] + z * a for z in zs for i in range(n)])
    N = np.array([radial[i] for _ in zs for i in range(n)])
    T = []
    for k in range(rings - 1):
        for i in range(n):
            p, q = k * n + i, k * n + (i + 1) % n
            T += [[p, q, q + n], [p, q + n, p + n]]
    out: list[Surface] = [(V, np.array(T), N if normals else None)]
    if caps:
        for z, s in ((z0, -1.0), (z1, 1.0)):
            Vc = np.vstack([c + z * a, c + r * radial + z * a])
            Tc = np.array([[0, 1 + i, 1 + (i + 1) % n] for i in range(n)])
            out.append((Vc, Tc, np.tile(s * a, (n + 1, 1)) if normals else None))
    return out


def box(lo, hi) -> list[Surface]:
    """Axis-aligned box: six flat faces, each 4 vertices with its own normal."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    faces = [
        ([[x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0]], [0, 0, -1]),
        ([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], [0, 0, 1]),
        ([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], [0, -1, 0]),
        ([[x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]], [0, 1, 0]),
        ([[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]], [-1, 0, 0]),
        ([[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]], [1, 0, 0]),
    ]
    return [(np.array(v, float), np.array([[0, 1, 2], [0, 2, 3]]), np.tile(n, (4, 1)).astype(float))
            for v, n in faces]
