"""Mass properties, convex hull and inertia (jt2robot.geometry)."""

from __future__ import annotations

import numpy as np
import pytest

from jt2robot.geometry import (TriMesh, convex_hull, inertia_about_com, is_valid_inertia,
                               mass_props, merge, solid_props)

from .conftest import box_mesh


def test_box_mass_props():
    p = mass_props(box_mesh((1, 1, 1), (2, 3, 4)))     # 1 x 2 x 3 box
    assert p.volume == pytest.approx(6.0)
    assert np.allclose(p.com, [1.5, 2, 2.5])


def test_box_inertia_matches_formula():
    a, b, c, m = 1.0, 2.0, 3.0, 12.0
    com, I, rho = inertia_about_com([mass_props(box_mesh((0, 0, 0), (a, b, c)))], m)
    assert rho == pytest.approx(m / 6)
    assert np.allclose(com, [0.5, 1, 1.5])
    assert np.allclose(I, np.diag([m * (b * b + c * c), m * (a * a + c * c),
                                   m * (a * a + b * b)]) / 12)
    assert is_valid_inertia(I)


def test_two_solids_combine_like_one():
    one = inertia_about_com([mass_props(box_mesh((0, 0, 0), (2, 1, 1)))], 4.0)
    two = inertia_about_com([mass_props(box_mesh((0, 0, 0), (1, 1, 1))),
                             mass_props(box_mesh((1, 0, 0), (2, 1, 1)))], 4.0)
    assert np.allclose(one[0], two[0]) and np.allclose(one[1], two[1])


def test_convex_hull_of_box_points_is_outward():
    rng = np.random.default_rng(0)
    pts = np.vstack([box_mesh().vertices, rng.uniform(0.1, 0.9, (50, 3)) * [1, 2, 3]])
    h = convex_hull(pts)
    assert len(h.vertices) == 8 and len(h.triangles) == 12
    assert mass_props(h).volume == pytest.approx(6.0)   # positive = outward winding


def test_solid_props_falls_back_to_hull_for_inverted_mesh():
    m = box_mesh()
    inv = TriMesh(m.vertices, m.triangles[:, [0, 2, 1]])
    p, how = solid_props(inv)
    assert how == "convex hull" and p.volume == pytest.approx(6.0)
    assert solid_props(m)[1] == "mesh"


def test_merge_and_transform():
    T = np.eye(4)
    T[:3, 3] = [10, 0, 0]
    m = merge([box_mesh(), box_mesh().transformed(T)])
    assert len(m.triangles) == 24 and m.triangles.max() == 15
    assert mass_props(m).volume == pytest.approx(12.0)


def test_invalid_inertia_detected():
    assert not is_valid_inertia(np.diag([1.0, 1.0, 3.0]))   # violates triangle inequality
    assert not is_valid_inertia(np.diag([1.0, -1.0, 1.0]))
