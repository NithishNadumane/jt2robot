"""Geometry-based joint detection: which links touch, and what motion their shared
surfaces allow.

Used when a JT file carries no kinematics data (most NX / CATIA / Teamcenter
exports). Works on the tessellated meshes only, in the JT world frame, at the pose
the geometry is stored in. jtreader does not decode B-rep segments (XT B-rep is
Parasolid data, outside the JT spec), so B-rep cylinders are not used.

Pipeline (per touching pair of links):

1. **Contact**: two links touch if a vertex of one lies within ``contact_tol`` of a
   vertex of the other.
2. **Rotational features** of each link: every smooth patch (triangles sharing
   vertices; CAD tessellators split vertices at sharp edges) is fitted with a
   surface of revolution. Patches that are not one surface of revolution as a whole
   are sampled locally (seed vertex + nearest neighbours in the patch, RANSAC-style).

   Fit: every surface normal of a surface of revolution meets the axis. With the
   axis in Plücker coordinates (a, m = c x a), the normal line through p with
   direction n meets it iff ``a . (p x n) + m . n = 0``: linear in (a, m), solved
   as the smallest eigenvector of sum r r^T with r = [p x n, n] (Pottmann &
   Randrup, "Rotational and helical surface approximation for reverse
   engineering", Computing 60, 1998). A cylinder has a 2-D null space (normals
   perpendicular to a also satisfy (0, a)); the zero-pitch member (a . m = 0) is
   the axis.
3. **Revolute**: every feature axis near the contact is a hypothesis. It is
   supported on a link by the link's vertices near the contact whose normal lines
   pass within ``inlier_tol`` of the axis; coverage = azimuth range of those
   vertices around the axis. A revolute joint needs ``min_coverage`` on *both*
   links (coaxial surfaces shared by both). The axis is then built from the exact
   CAD patches ("seats") of both links coaxial with the best hypothesis (see
   ``_revolute``). If less than ``min_contact_consistency`` of the contact lies
   on faces that allow turning about it (surface of revolution about the axis,
   or a face perpendicular to it), the touching faces lock the rotation: fixed.
4. **Prismatic** (no revolute found): the planar faces where the links touch have
   normals that all lie in one plane, spanning it (a rail or slot), so the only
   free translation is along that plane's normal direction d.
5. Otherwise **fixed**.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


@dataclass
class GeoParams:
    """Tolerances. ``None`` = derived from the model size (bounding-box diagonal)."""

    contact_tol: float | None = None     # m; default clip(1e-3 * size, 0.2 mm, 5 mm)
    inlier_tol: float | None = None      # m; default clip(2.5e-4 * size, 0.05 mm, 2 mm)
    near: float | None = None            # m; region around a contact; default 0.05 * size
    fit_tol: float = 2e-5                # m; RMS for a patch to count as a surface of revolution
    min_patch_coverage: float = 60.0     # deg; azimuth range a feature patch must span
    min_coverage: float = 90.0           # deg; support needed on each link for a revolute joint
    # Share of contact points that must lie on faces compatible with turning about
    # the axis (surface of revolution about it, or a face perpendicular to it).
    # Below this, the touching faces lock the rotation: the parts are rigidly
    # together (e.g. a cover seated on a non-round housing).
    min_contact_consistency: float = 0.8
    # Window for "CAD surfaces of this axis" (comparison metric, not detection)
    surface_angle_deg: float = 1.0
    surface_dist: float = 1e-3           # m
    min_points: int = 8                  # vertices per fitted patch / seed neighbourhood
    seeds_per_patch: int = 12
    seed_k: int = 24
    plane_tol_deg: float = 1.0           # max normal deviation inside a planar patch
    direction_tol_deg: float = 5.0       # hinted axis direction vs candidate axes
    random_seed: int = 0


@dataclass
class Tolerances:
    size: float
    contact: float
    inlier: float
    near: float


def resolve(prm: GeoParams, size: float) -> Tolerances:
    clip = lambda v, lo, hi: float(min(max(v, lo), hi))  # noqa: E731
    return Tolerances(
        size=size,
        contact=prm.contact_tol if prm.contact_tol is not None else clip(1e-3 * size, 2e-4, 5e-3),
        inlier=prm.inlier_tol if prm.inlier_tol is not None else clip(2.5e-4 * size, 5e-5, 2e-3),
        near=prm.near if prm.near is not None else 0.05 * size)


# ---------------------------------------------------------------- link meshes
@dataclass
class LinkMesh:
    """All triangles of one link in world coordinates, with unit vertex normals.

    ``patch`` labels each vertex with its smooth patch (connected component of
    triangles that share vertex indices, numbered over the whole link).
    """

    name: str
    V: np.ndarray
    N: np.ndarray
    patch: np.ndarray
    T: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.int64))

    @classmethod
    def from_surfaces(cls, name: str,
                      surfaces: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]]) -> "LinkMesh":
        """``surfaces``: (vertices (n,3), triangles (m,3), normals (n,3) or None) in world."""
        Vs, Ns, Ps, Ts = [], [], [], []
        off = voff = 0
        for V, T, Nn in surfaces:
            V = np.asarray(V, float)
            T = np.asarray(T, np.int64).reshape(-1, 3)
            if len(V) == 0:
                continue
            Nn = vertex_normals(V, T) if Nn is None else np.asarray(Nn, float)
            ln = np.linalg.norm(Nn, axis=1, keepdims=True)
            Nn = np.divide(Nn, ln, out=np.zeros_like(Nn), where=ln > 1e-12)
            n_comp, lab = _components(len(V), T)
            Vs.append(V)
            Ns.append(Nn)
            Ps.append(lab + off)
            Ts.append(T + voff)
            off += n_comp
            voff += len(V)
        if not Vs:
            z = np.zeros((0, 3))
            return cls(name, z, z.copy(), np.zeros(0, np.int64))
        return cls(name, np.vstack(Vs), np.vstack(Ns), np.concatenate(Ps), np.vstack(Ts))

    @property
    def empty(self) -> bool:
        return len(self.V) == 0


def vertex_normals(V: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Angle-weighted vertex normals, used when the file stores none (Thürmer &
    Wüthrich 1998: unlike area weighting, independent of how faces are split
    into triangles, so tessellated cylinders get exactly radial normals)."""
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    ln = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.divide(fn, ln, out=np.zeros_like(fn), where=ln > 1e-15)
    N = np.zeros_like(V)
    for k in range(3):
        u = V[T[:, (k + 1) % 3]] - V[T[:, k]]
        w = V[T[:, (k + 2) % 3]] - V[T[:, k]]
        cos = (u * w).sum(axis=1) / np.maximum(np.linalg.norm(u, axis=1)
                                               * np.linalg.norm(w, axis=1), 1e-30)
        np.add.at(N, T[:, k], fn * np.arccos(np.clip(cos, -1, 1))[:, None])
    return N


def _components(n: int, T: np.ndarray) -> tuple[int, np.ndarray]:
    if len(T) == 0:
        return n, np.arange(n)
    e = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    return connected_components(A, directed=False)


# ---------------------------------------------------------------- axis fitting
@dataclass
class AxisFit:
    point: np.ndarray        # point on the axis (closest to the data centroid)
    axis: np.ndarray         # unit direction
    rms: float               # m: RMS distance of the (radial) normal lines to the axis
    coverage: float          # deg: azimuth range of the data around the axis
    n: int                   # radial points used
    idx: np.ndarray | None = None   # vertex indices in the link mesh (features only)


def fit_revolution(P: np.ndarray, N: np.ndarray, min_points: int = 6) -> AxisFit | None:
    """Axis of the surface of revolution through points P with unit normals N.

    None if degenerate (plane, sphere, too few points with radial normals).
    """
    if len(P) < min_points:
        return None
    ctr = P.mean(axis=0)
    s = math.sqrt(float(((P - ctr) ** 2).sum(axis=1).mean())) or 1.0
    Q = (P - ctr) / s                                   # conditioned copy
    R = np.hstack([np.cross(Q, N), N])
    M = R.T @ R / len(P)
    ev, V = np.linalg.eigh(M)
    if ev[2] < 1e-9 * max(ev[-1], 1e-30):
        return None                                     # sphere / plane: any axis fits
    # Cylinders (exactly or nearly: several almost coaxial ones) have two small
    # eigenvalues; the axis is the zero-pitch member of that 2-D space.
    x = _zero_pitch(V[:, 0], V[:, 1], M)
    if x is None:
        return None
    a, m = x[:3], x[3:]
    na = np.linalg.norm(a)
    if na < 1e-6:
        return None
    a, m = a / na, m / na
    m = m - np.dot(a, m) * a                            # remove residual pitch
    c = ctr + s * np.cross(a, m)
    rad = radial(N, a)
    if rad.sum() < min_points:
        return None
    rms = float(np.sqrt(np.mean(normal_line_dist(P[rad], N[rad], c, a) ** 2)))
    c = closest_point(c, a, ctr)
    return AxisFit(c, a, rms, azimuth_coverage(P[rad], c, a), int(rad.sum()))


def _zero_pitch(u: np.ndarray, v: np.ndarray, M: np.ndarray) -> np.ndarray | None:
    """Member x = u + t v (or v) of span{u, v} with pitch a.m = 0 and the smallest
    residual x^T M x / |a|^2 (residual per unit axis direction)."""
    A = np.dot(v[:3], v[3:])
    B = np.dot(u[:3], v[3:]) + np.dot(v[:3], u[3:])
    C = np.dot(u[:3], u[3:])
    ts: list[float] = []
    if abs(A) < 1e-14:
        if abs(B) > 1e-14:
            ts = [-C / B]
    else:
        disc = B * B - 4 * A * C
        if disc >= 0:
            ts = [(-B + math.sqrt(disc)) / (2 * A), (-B - math.sqrt(disc)) / (2 * A)]
    cands = [u + t * v for t in ts] + ([v] if abs(A) < 1e-14 else [])
    best, best_r = None, math.inf
    for x in cands:
        x = x / np.linalg.norm(x)
        na2 = float(np.dot(x[:3], x[:3]))
        if na2 < 1e-8:
            continue
        r = float(x @ M @ x) / na2
        if r < best_r:
            best, best_r = x, r
    return best


def radial(N: np.ndarray, a: np.ndarray, min_sin: float = 0.5) -> np.ndarray:
    """Mask of normals with a component across the axis (they locate the axis)."""
    return np.linalg.norm(np.cross(N, a), axis=1) > min_sin


def normal_line_dist(P: np.ndarray, N: np.ndarray, c: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Distance between each normal line (p, n) and the axis line (c, a)."""
    w = np.cross(N, a)
    return np.abs(((P - c) * w).sum(axis=1)) / np.maximum(np.linalg.norm(w, axis=1), 1e-12)


def closest_point(c: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
    return c + np.dot(x - c, a) * a


def line_distance_at(c1: np.ndarray, a1: np.ndarray, c2: np.ndarray, a2: np.ndarray,
                     near: np.ndarray) -> float:
    """Distance from line 1 of the point on line 2 closest to ``near``."""
    q = closest_point(c2, a2, near)
    d = q - c1
    return float(np.linalg.norm(d - np.dot(d, a1) * a1))


def enclosing_circle_center(P: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Centre of the smallest circle containing points P (k, 3) projected on the
    plane perpendicular to ``a`` (through their mean). Exhaustive over pairs and
    triples of points (Elzinga & Hearn 1972: the circle is fixed by 2 or 3 of
    them); k is a handful of seats here."""
    m = P.mean(axis=0)
    if len(P) == 1:
        return P[0].copy()
    e1 = np.cross(a, [1.0, 0, 0])
    if np.linalg.norm(e1) < 0.1:
        e1 = np.cross(a, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    Q = np.c_[(P - m) @ e1, (P - m) @ e2]
    best_c, best_r = Q.mean(axis=0), math.inf

    def consider(c: np.ndarray) -> None:
        nonlocal best_c, best_r
        r = float(np.linalg.norm(Q - c, axis=1).max())
        if r < best_r - 1e-15:
            best_c, best_r = c, r

    k = len(Q)
    for i in range(k):
        for j in range(i + 1, k):
            consider((Q[i] + Q[j]) / 2)
            for l in range(j + 1, k):
                (ax, ay), (bx, by), (cx, cy) = Q[i], Q[j], Q[l]
                d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
                if abs(d) < 1e-20:
                    continue
                ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay)
                      + (cx * cx + cy * cy) * (ay - by)) / d
                uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx)
                      + (cx * cx + cy * cy) * (bx - ax)) / d
                consider(np.array([ux, uy]))
    return m + best_c[0] * e1 + best_c[1] * e2


def azimuth_coverage(P: np.ndarray, c: np.ndarray, a: np.ndarray, bins: int = 36) -> float:
    """Angular range (deg, in 360/bins steps) that the points occupy around the axis."""
    if len(P) == 0:
        return 0.0
    e1 = np.cross(a, [1.0, 0, 0])
    if np.linalg.norm(e1) < 0.1:
        e1 = np.cross(a, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    d = P - c
    az = np.arctan2(d @ e2, d @ e1)
    h = np.histogram(az, bins=bins, range=(-math.pi, math.pi))[0]
    return float((h > 0).sum() * 360.0 / bins)


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between two lines (direction sign ignored)."""
    return math.degrees(math.acos(min(1.0, abs(float(np.dot(a, b))))))


# ---------------------------------------------------------------- features
def link_features(lm: LinkMesh, prm: GeoParams) -> list[AxisFit]:
    """Surfaces of revolution of one link: whole patches, else local seed fits."""
    feats: list[AxisFit] = []
    if lm.empty:
        return feats
    rng = np.random.default_rng(prm.random_seed)
    order = np.argsort(lm.patch, kind="stable")
    bounds = np.flatnonzero(np.diff(lm.patch[order])) + 1
    for idx in np.split(order, bounds):
        if len(idx) < prm.min_points:
            continue
        f = fit_revolution(lm.V[idx], lm.N[idx], prm.min_points)
        if _good(f, prm):
            f.idx = idx
            feats.append(f)
            continue
        if len(idx) < 3 * prm.seed_k:
            continue
        tree = cKDTree(lm.V[idx])
        for s in rng.choice(len(idx), size=min(prm.seeds_per_patch, len(idx)), replace=False):
            _, nb = tree.query(lm.V[idx[s]], k=prm.seed_k)
            sub = idx[nb]
            f = fit_revolution(lm.V[sub], lm.N[sub], prm.min_points)
            if _good(f, prm):
                f.idx = sub
                feats.append(f)
    return _dedupe(feats, prm)


def _good(f: AxisFit | None, prm: GeoParams) -> bool:
    return f is not None and f.rms < prm.fit_tol and f.coverage >= prm.min_patch_coverage


def _dedupe(feats: list[AxisFit], prm: GeoParams) -> list[AxisFit]:
    out: list[AxisFit] = []
    for f in sorted(feats, key=lambda f: -f.n):
        if not any(_angle_deg(f.axis, g.axis) < 0.05
                   and line_distance_at(g.point, g.axis, f.point, f.axis, f.point) < 5 * prm.fit_tol
                   for g in out):
            out.append(f)
    return out


# ---------------------------------------------------------------- contacts
@dataclass
class Contact:
    a: str
    b: str
    gap: float                       # m, smallest vertex-to-surface distance
    idx_a: np.ndarray                # vertices of a within contact_tol of b's surface
    idx_b: np.ndarray
    patches_a: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))  # touching patches
    patches_b: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))

    @property
    def key(self) -> frozenset[str]:
        return frozenset((self.a, self.b))

    def swapped(self) -> "Contact":
        return Contact(self.b, self.a, self.gap, self.idx_b, self.idx_a, self.patches_b,
                       self.patches_a)


def find_contacts(meshes: dict[str, LinkMesh], tol: float) -> list[Contact]:
    """Every pair of links where a vertex of one is within ``tol`` of the other's surface."""
    names = [n for n, m in meshes.items() if not m.empty]
    lo = {n: meshes[n].V.min(axis=0) - tol for n in names}
    hi = {n: meshes[n].V.max(axis=0) + tol for n in names}
    out: list[Contact] = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if np.any(lo[a] > hi[b]) or np.any(lo[b] > hi[a]):
                continue
            A, B = meshes[a], meshes[b]
            da, ta = surface_distance(A.V, B, tol)
            db, tb = surface_distance(B.V, A, tol)
            ia, ib = np.flatnonzero(np.isfinite(da)), np.flatnonzero(np.isfinite(db))
            if len(ia) == 0 and len(ib) == 0:
                continue
            gap = float(min(da[ia].min() if len(ia) else math.inf,
                            db[ib].min() if len(ib) else math.inf))
            # Touching patches (faces in contact, not just sharing a corner): a patch
            # with a triangle centroid on the other surface, or the patch that such
            # a centroid of the other link lies on.
            if len(A.T) and len(B.T):
                dca, tca = surface_distance(A.V[A.T].mean(axis=1), B, tol)
                dcb, tcb = surface_distance(B.V[B.T].mean(axis=1), A, tol)
                ha, hb = np.flatnonzero(np.isfinite(dca)), np.flatnonzero(np.isfinite(dcb))
                pa = np.union1d(_tri_patch(A, ha), _tri_patch(A, tcb[hb]))
                pb = np.union1d(_tri_patch(B, hb), _tri_patch(B, tca[ha]))
            else:
                pa, pb = np.unique(A.patch[ia]), np.unique(B.patch[ib])
            out.append(Contact(a, b, gap, ia, ib, pa, pb))
    return out


def _tri_patch(M: LinkMesh, tris: np.ndarray) -> np.ndarray:
    tris = tris[tris >= 0]
    if len(M.T) == 0 or len(tris) == 0:
        return np.zeros(0, np.int64)
    return M.patch[M.T[tris, 0]]


def surface_distance(P: np.ndarray, M: LinkMesh, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Distance from each point to the surface of M (inf beyond ``tol``) and the index
    of the nearest triangle (-1 if none). Meshes without triangles: point distance."""
    dist = np.full(len(P), math.inf)
    tri = np.full(len(P), -1, np.int64)
    if len(P) == 0 or M.empty:
        return dist, tri
    sel = np.flatnonzero(np.all((P >= M.V.min(axis=0) - tol) & (P <= M.V.max(axis=0) + tol),
                                axis=1))
    if len(sel) == 0:
        return dist, tri
    if len(M.T) == 0:
        d, _ = cKDTree(M.V).query(P[sel], distance_upper_bound=tol)
        dist[sel] = d
        return dist, tri
    A, B, C = M.V[M.T[:, 0]], M.V[M.T[:, 1]], M.V[M.T[:, 2]]
    cen = (A + B + C) / 3
    rad = np.max([np.linalg.norm(X - cen, axis=1) for X in (A, B, C)], axis=0)
    r0 = max(10 * tol, 1e-9)
    pi_l: list[np.ndarray] = []
    ti_l: list[np.ndarray] = []
    small = np.flatnonzero(rad <= r0)
    if len(small):                      # small triangles: centroid KD-tree
        lists = cKDTree(cen[small]).query_ball_point(P[sel], tol + float(rad[small].max()))
        lens = np.fromiter((len(l) for l in lists), np.int64, len(lists))
        if lens.sum():
            pi_l.append(np.repeat(sel, lens))
            ti_l.append(small[np.concatenate([np.asarray(l, np.int64) for l in lists if l])])
    for t in np.flatnonzero(rad > r0):  # large triangles: points in their box
        lo = np.minimum(np.minimum(A[t], B[t]), C[t]) - tol
        hi = np.maximum(np.maximum(A[t], B[t]), C[t]) + tol
        near = sel[np.all((P[sel] >= lo) & (P[sel] <= hi), axis=1)]
        if len(near):
            pi_l.append(near)
            ti_l.append(np.full(len(near), t, np.int64))
    if not pi_l:
        return dist, tri
    pi, ti = np.concatenate(pi_l), np.concatenate(ti_l)
    d = np.linalg.norm(P[pi] - closest_on_triangles(P[pi], A[ti], B[ti], C[ti]), axis=1)
    order = np.lexsort((d, pi))                         # per point: nearest triangle first
    first = np.ones(len(order), bool)
    first[1:] = pi[order][1:] != pi[order][:-1]
    k = order[first]
    ok = d[k] <= tol
    dist[pi[k][ok]] = d[k][ok]
    tri[pi[k][ok]] = ti[k][ok]
    return dist, tri


def closest_on_triangles(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Closest point on triangle (a, b, c) to p, row by row (Ericson, Real-Time
    Collision Detection, 5.1.5: Voronoi regions of vertices, edges, face)."""
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    dot = lambda u, v: (u * v).sum(axis=1)  # noqa: E731
    d1, d2 = dot(ab, ap), dot(ac, ap)
    d3, d4 = dot(ab, bp), dot(ac, bp)
    d5, d6 = dot(ab, cp), dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    out = np.empty_like(p)
    done = np.zeros(len(p), bool)

    def put(mask, val):
        m = mask & ~done
        out[m] = val[m] if val.ndim == 2 else val
        done[:] |= m

    with np.errstate(divide="ignore", invalid="ignore"):
        put((d1 <= 0) & (d2 <= 0), a)
        put((d3 >= 0) & (d4 <= d3), b)
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + (d1 / (d1 - d3))[:, None] * ab)
        put((d6 >= 0) & (d5 <= d6), c)
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + (d2 / (d2 - d6))[:, None] * ac)
        e = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), b + e[:, None] * (c - b))
        den = va + vb + vc
        v, w = vb / den, vc / den
        face = a + v[:, None] * ab + w[:, None] * ac
        face = np.where(np.isfinite(face), face, a)      # degenerate triangle
        put(np.ones(len(p), bool), face)
    return out


def min_distance(a: LinkMesh, b: LinkMesh) -> float:
    """Smallest vertex-to-surface distance, both ways (vertices on big flat faces
    can be far from every vertex of a face they touch)."""
    if a.empty or b.empty:
        return math.inf
    d, _ = cKDTree(b.V).query(a.V)
    bound = float(d.min())                       # vertex-vertex: an upper bound
    da, _ = surface_distance(a.V, b, bound)
    db, _ = surface_distance(b.V, a, bound)
    return float(min(bound, da.min(), db.min()))


# ---------------------------------------------------------------- pair analysis
@dataclass
class PairJoint:
    """Joint found between two touching links (direction not yet oriented)."""

    a: str
    b: str
    type: str                            # "revolute", "prismatic" or "fixed"
    point: np.ndarray                    # on the axis, near the contact (fixed: contact centroid)
    axis: np.ndarray | None
    confidence: float
    detail: str
    location: np.ndarray                 # contact centroid
    rms: float | None = None
    coverage: tuple[float, float] | None = None   # deg on a, on b
    contact_consistency: float | None = None
    # exact surfaces of revolution the axis was taken from: (link, point, direction)
    evidence: list[tuple[str, np.ndarray, np.ndarray]] = field(default_factory=list)
    # every CAD surface of revolution of either link near the contact and roughly
    # coaxial with the axis (wider window than ``evidence``): (link, point, direction)
    surfaces: list[tuple[str, np.ndarray, np.ndarray]] = field(default_factory=list)
    axis_source: str = "geometry"        # geometry / hint: ... (see detect._hint_edge)


class GeometryAnalysis:
    """Features and contacts of a set of link meshes, computed once and reused."""

    def __init__(self, meshes: dict[str, LinkMesh], prm: GeoParams | None = None):
        self.meshes = meshes
        self.prm = prm or GeoParams()
        pts = [m.V for m in meshes.values() if not m.empty]
        allv = np.vstack(pts) if pts else np.zeros((1, 3))
        self.tol = resolve(self.prm, float(np.linalg.norm(allv.max(axis=0) - allv.min(axis=0))) or 1.0)
        self._feats: dict[str, list[AxisFit]] = {}
        self._contacts: list[Contact] | None = None
        self._locked: dict[frozenset[str], str] = {}   # pair -> why a revolute was rejected

    def features(self, name: str) -> list[AxisFit]:
        if name not in self._feats:
            self._feats[name] = link_features(self.meshes[name], self.prm)
        return self._feats[name]

    def contacts(self) -> list[Contact]:
        if self._contacts is None:
            self._contacts = find_contacts(self.meshes, self.tol.contact)
        return self._contacts

    def contact(self, a: str, b: str) -> Contact | None:
        return next((c for c in self.contacts() if c.key == frozenset((a, b))), None)

    def analyze(self, a: str, b: str, want: str | None = None,
                direction: np.ndarray | None = None) -> PairJoint | None:
        """Joint between links a and b; None if they do not touch.

        ``want`` ("revolute"/"prismatic") restricts the search to that type;
        ``direction`` keeps only axes within ``direction_tol_deg`` of it.
        """
        c = self.contact(a, b)
        if c is None:
            return None
        if c.a != a:
            c = c.swapped()
        A, B = self.meshes[a], self.meshes[b]
        cp = np.vstack([A.V[c.idx_a], B.V[c.idx_b]])
        cn = np.vstack([A.N[c.idx_a], B.N[c.idx_b]])
        loc = cp.mean(axis=0)
        if want in (None, "revolute"):
            r = self._revolute(a, b, A, B, cp, cn, loc, direction, strict=want is None)
            if r is not None:
                return r
        if want in (None, "prismatic"):
            r = self._prismatic(a, b, A, B, c, loc, direction)
            if r is not None:
                return r
        if want is not None:
            return None
        why = self._locked.pop(frozenset((a, b)), None)
        return PairJoint(a, b, "fixed", loc, None, 0.5 if why is None else 0.8,
                         why or "contact, no shared surface of revolution or sliding faces found",
                         loc)

    def coaxial_surfaces(self, a: str, b: str, point: np.ndarray, axis: np.ndarray,
                         loc: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """CAD surfaces of revolution of links a and b that pass near ``loc`` and lie
        within ``surface_angle_deg`` / ``surface_dist`` of the axis (at ``loc``)."""
        c = self.contact(a, b)
        if c is None:
            return []
        R = self._region_radius(c)
        out = []
        for name in (a, b):
            M = self.meshes[name]
            for f in self.features(name):
                if f.idx is None or _angle_deg(f.axis, axis) > self.prm.surface_angle_deg:
                    continue
                if line_distance_at(point, axis, f.point, f.axis, loc) > self.prm.surface_dist:
                    continue
                if np.linalg.norm(M.V[f.idx] - loc, axis=1).min() > R + self.tol.near:
                    continue
                out.append((name, f.point, f.axis))
        return out

    def _region_radius(self, c: Contact) -> float:
        A, B = self.meshes[c.a], self.meshes[c.b]
        cp = np.vstack([A.V[c.idx_a], B.V[c.idx_b]])
        return max(float(np.linalg.norm(cp.max(axis=0) - cp.min(axis=0))), self.tol.near)

    # -- revolute
    def _revolute(self, a, b, A, B, cp, cn, loc, direction, strict: bool = True) -> PairJoint | None:
        t = self.tol
        R = max(float(np.linalg.norm(cp.max(axis=0) - cp.min(axis=0))), t.near)
        ctree = cKDTree(cp)
        reg_a = np.flatnonzero(np.isfinite(ctree.query(A.V, distance_upper_bound=R)[0]))
        reg_b = np.flatnonzero(np.isfinite(ctree.query(B.V, distance_upper_bound=R)[0]))
        cands = []
        for f in self.features(a) + self.features(b):
            if direction is not None and _angle_deg(f.axis, direction) > self.prm.direction_tol_deg:
                continue
            # the feature must pass near the contact region
            if np.linalg.norm(np.cross(loc - f.point, f.axis)) > 2 * R:
                continue
            cands.append(f)
        best = None
        for f in cands:
            sa = self._support(A, reg_a, f.point, f.axis)
            sb = self._support(B, reg_b, f.point, f.axis)
            cov = min(sa[1], sb[1])
            if cov < self.prm.min_coverage:
                continue
            key = (cov, len(sa[0]) + len(sb[0]))
            if best is None or key > best[0]:
                best = (key, f)
        if best is None:
            return None
        c0, a0 = best[1].point, best[1].axis
        # Final axis from the exact feature patches (both links) coaxial with the
        # hypothesis ("seats"), combined as *lines*. (One fit over the union of two
        # parallel cylinders that are offset by a few um tilts the axis; combining
        # the lines does not.) Direction: weighted mean, each link's seats with the
        # same total weight (within a link: vertices x coverage). Position: centre of
        # the smallest circle containing every seat's axis position at the contact,
        # so when the CAD seats are not exactly coaxial, no seat is farther from the
        # joint axis than necessary (half their spread), whichever link a seat is on
        # and however finely it is tessellated.
        lines = []
        for M, name in ((A, a), (B, b)):
            mine = [(f, float(f.n * f.coverage)) for f in self.features(name)
                    if (_angle_deg(f.axis, a0) < 1.0 and f.idx is not None
                        and line_distance_at(c0, a0, f.point, f.axis, loc) < t.inlier
                        and np.isfinite(ctree.query(M.V[f.idx], distance_upper_bound=R)[0]).any())]
            total = sum(wt for _, wt in mine)
            lines += [(f, wt / total) for f, wt in mine]
        if lines:
            w = np.array([wt for _, wt in lines])
            dirs = np.array([f.axis * (1 if np.dot(f.axis, a0) >= 0 else -1) for f, _ in lines])
            a0 = (w[:, None] * dirs).sum(axis=0)
            a0 /= np.linalg.norm(a0)
            pts = np.array([closest_point(f.point, f.axis, loc) for f, _ in lines])
            c0 = enclosing_circle_center(pts, a0)
            spread = max(line_distance_at(c0, a0, f.point, f.axis, loc) for f, _ in lines)
            how = f"axis from {len(lines)} exact patch(es), spread {spread * 1e3:.4f} mm"
            evidence = [(a if any(f is g for g in self.features(a)) else b, f.point, f.axis)
                        for f, _ in lines]
        else:                                    # fall back to the supporting vertices
            ia, _ = self._support(A, reg_a, c0, a0)
            ib, _ = self._support(B, reg_b, c0, a0)
            f2 = fit_revolution(np.vstack([A.V[ia], B.V[ib]]), np.vstack([A.N[ia], B.N[ib]]),
                                self.prm.min_points)
            if f2 is None:
                return None
            c0, a0, spread = f2.point, f2.axis, f2.rms
            how = f"axis fitted to supporting vertices, RMS {spread * 1e3:.4f} mm"
            evidence = []
        fit = AxisFit(c0, a0, spread, 0.0, 0)
        ia, cova = self._support(A, reg_a, c0, a0)
        ib, covb = self._support(B, reg_b, c0, a0)
        # contact points consistent with rotation: on a surface of revolution about the
        # axis (normal line meets it) or on a face perpendicular to it
        dist = normal_line_dist(cp, cn, c0, a0)
        perp = np.abs(cn @ a0) > 0.95
        consist = float(np.mean(perp | (radial(cn, a0) & (dist < t.inlier)))) if len(cp) else 0.0
        if strict and consist < self.prm.min_contact_consistency:
            # Coaxial surfaces, but the touching faces would collide when turning:
            # rigid. (A hint joint that says "revolute" skips this check.)
            self._locked[frozenset((a, b))] = (
                f"rigid: coaxial surfaces of revolution, but only {consist:.0%} of the contact "
                f"is on faces that allow turning about that axis (need "
                f"{self.prm.min_contact_consistency:.0%})")
            return None
        c_cov = min(1.0, min(cova, covb) / 180.0)
        c_fit = 1.0 - min(1.0, fit.rms / t.inlier)
        conf = min(0.95, 0.2 + 0.4 * c_cov + 0.2 * c_fit + 0.2 * consist)
        point = closest_point(c0, a0, loc)
        return PairJoint(a, b, "revolute", point, a0, round(conf, 3),
                         f"coaxial surfaces of revolution on both links: coverage "
                         f"{cova:.0f}/{covb:.0f} deg, {len(ia)}+{len(ib)} vertices, {how}, "
                         f"contact consistency {consist:.2f}",
                         loc, fit.rms, (cova, covb), consist, evidence,
                         self.coaxial_surfaces(a, b, point, a0, loc))

    def _support(self, M: LinkMesh, region: np.ndarray, c: np.ndarray,
                 a: np.ndarray) -> tuple[np.ndarray, float]:
        """Region vertices whose normal lines meet the axis, and their azimuth coverage."""
        P, N = M.V[region], M.N[region]
        ok = radial(N, a) & (normal_line_dist(P, N, c, a) < self.tol.inlier)
        idx = region[ok]
        return idx, azimuth_coverage(M.V[idx], c, a)

    # -- prismatic
    def _prismatic(self, a, b, A, B, c: Contact, loc, direction) -> PairJoint | None:
        na = self._plane_normals(A, c.patches_a)
        nb = self._plane_normals(B, c.patches_b)
        if not na or not nb:
            return None
        Ns = np.array(na + nb)
        M = Ns.T @ Ns / len(Ns)
        ev, V = np.linalg.eigh(M)
        if ev[0] > 1e-4 or ev[1] < 0.05:      # normals not all in one plane, or all parallel
            return None
        d = V[:, 0]
        if direction is not None:
            if _angle_deg(d, direction) > self.prm.direction_tol_deg:
                return None
        d = d * (1 if d[np.argmax(np.abs(d))] > 0 else -1)
        # Planar contact alone shows neither travel nor that the parts are not bolted
        # together: below the review threshold (0.8) even with many faces.
        conf = round(min(0.75, 0.3 + 0.1 * len(Ns)), 3)
        return PairJoint(a, b, "prismatic", loc, d, conf,
                         f"{len(na)}+{len(nb)} touching planar faces, all parallel to one "
                         f"direction (sliding)", loc)

    def _plane_normals(self, M: LinkMesh, patches: np.ndarray) -> list[np.ndarray]:
        """Unit normals of the planar patches among ``patches``."""
        out: list[np.ndarray] = []
        cos_tol = math.cos(math.radians(self.prm.plane_tol_deg))
        for p in np.unique(patches):
            sel = M.patch == p
            if sel.sum() < 3:
                continue
            n = M.N[sel].mean(axis=0)
            if np.linalg.norm(n) < 1e-9:
                continue
            n /= np.linalg.norm(n)
            if np.all(M.N[sel] @ n > cos_tol):
                out.append(n)
        return out
