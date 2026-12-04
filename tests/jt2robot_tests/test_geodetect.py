"""Geometry-based joint detection core (synthetic meshes with known answers)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from jt2robot.geodetect import (GeometryAnalysis, GeoParams, LinkMesh, azimuth_coverage,
                                closest_on_triangles, find_contacts, fit_revolution,
                                line_distance_at, link_features, surface_distance)

from .geo_shapes import box, cylinder, unit

AXIS = unit([0.3, -0.2, 0.93])
CENTER = np.array([0.1, 0.2, 0.3])


def _angle(a, b) -> float:
    return math.degrees(math.acos(min(1.0, abs(float(np.dot(a, b))))))


def _lm(name, surfaces) -> LinkMesh:
    return LinkMesh.from_surfaces(name, surfaces)


# ---------------------------------------------------------------- fitting
def test_fit_cylinder_exact():
    V, _, N = cylinder(CENTER, AXIS, 0.05, 0.0, 0.1, caps=False)[0]
    f = fit_revolution(V, N)
    assert f is not None
    assert _angle(f.axis, AXIS) < 1e-6
    assert line_distance_at(CENTER, AXIS, f.point, f.axis, f.point) < 1e-9
    assert f.rms < 1e-9 and f.coverage == 360


def test_fit_partial_cylinder_reports_coverage():
    V, _, N = cylinder(CENTER, AXIS, 0.05, 0.0, 0.1, n=72, caps=False)[0]
    e1 = np.cross(AXIS, [1.0, 0, 0])
    keep = (V - CENTER) @ e1 > 0                                   # half the cylinder
    f = fit_revolution(V[keep], N[keep])
    assert _angle(f.axis, AXIS) < 1e-6 and 170 <= f.coverage <= 190


def test_fit_cone_surface_of_revolution():
    """General surface of revolution (not a cylinder): a cone."""
    e1 = np.cross(AXIS, [1.0, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(AXIS, e1)
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    P, N = [], []
    for z in np.linspace(0.01, 0.1, 5):
        for ti in t:
            rad = np.cos(ti) * e1 + np.sin(ti) * e2
            P.append(CENTER + 0.5 * z * rad + z * AXIS)           # r = z / 2
            N.append(unit(rad - 0.5 * AXIS))
    f = fit_revolution(np.array(P), np.array(N))
    assert _angle(f.axis, AXIS) < 1e-6 and f.rms < 1e-9


def test_fit_rejects_plane_and_sphere():
    rng = np.random.default_rng(0)
    P = np.c_[rng.uniform(-1, 1, (50, 2)), np.zeros(50)]
    assert fit_revolution(P, np.tile([0, 0, 1.0], (50, 1))) is None
    d = rng.normal(size=(60, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    assert fit_revolution(0.2 * d + CENTER, d) is None


def test_two_offset_cylinders_do_not_tilt_link_axis():
    """Nearly coaxial cylinders (10 um apart): the fit stays a clean cylinder axis."""
    off = 1e-5 * np.cross(AXIS, [1.0, 0, 0]) / np.linalg.norm(np.cross(AXIS, [1.0, 0, 0]))
    V1, _, N1 = cylinder(CENTER, AXIS, 0.05, 0.0, 0.02, caps=False)[0]
    V2, _, N2 = cylinder(CENTER + off, AXIS, 0.04, 0.05, 0.07, caps=False)[0]
    f = fit_revolution(np.vstack([V1, V2]), np.vstack([N1, N2]))
    assert f is not None and _angle(f.axis, AXIS) < 0.05


def test_azimuth_coverage():
    t = np.linspace(0, np.pi / 2, 20)
    P = np.c_[np.cos(t), np.sin(t), np.zeros_like(t)]
    assert 90 <= azimuth_coverage(P, np.zeros(3), np.array([0, 0, 1.0])) <= 110


# ---------------------------------------------------------------- contacts
def test_closest_on_triangles_regions():
    a, b, c = np.array([0, 0, 0.0]), np.array([1, 0, 0.0]), np.array([0, 1, 0.0])
    P = np.array([[0.2, 0.2, 1], [-1, -1, 0], [2, -0.5, 0], [0.5, -1, 0], [1, 1, 0], [-1, 0.5, 0]])
    exp = np.array([[0.2, 0.2, 0], [0, 0, 0], [1, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0], [0, 0.5, 0]])
    n = len(P)
    got = closest_on_triangles(P, np.tile(a, (n, 1)), np.tile(b, (n, 1)), np.tile(c, (n, 1)))
    assert np.allclose(got, exp)


def test_surface_distance_on_large_face():
    """A vertex in the middle of a big flat face touches it (no vertex nearby)."""
    plate = _lm("plate", box((0, 0, -0.01), (1, 1, 0)))
    d, t = surface_distance(np.array([[0.5, 0.5, 0.0003], [0.5, 0.5, 0.01]]), plate, 1e-3)
    assert d[0] == pytest.approx(0.0003) and t[0] >= 0 and not np.isfinite(d[1])


def test_find_contacts_only_touching_pairs():
    m = {"a": _lm("a", box((0, 0, 0), (1, 1, 1))), "b": _lm("b", box((0.2, 0.2, 1), (0.8, 0.8, 2))),
         "c": _lm("c", box((0, 0, 1.1), (0.1, 0.1, 1.2)))}
    cons = find_contacts(m, 1e-3)
    assert [c.key for c in cons] == [frozenset("ab")]


# ---------------------------------------------------------------- joints
def _revolute_pair(normals: bool = True):
    a = cylinder(CENTER, AXIS, 0.05, 0.0, 0.1, normals=normals)
    # an off-axis bore in link a (a distractor surface of revolution)
    e1 = np.cross(AXIS, [1.0, 0, 0]); e1 /= np.linalg.norm(e1)
    a += cylinder(CENTER + 0.03 * e1, AXIS, 0.005, 0.02, 0.08, normals=normals)
    b = cylinder(CENTER, AXIS, 0.05, 0.1, 0.25, normals=normals)
    return {"a": _lm("a", a), "b": _lm("b", b)}


def test_revolute_between_coaxial_housings():
    ga = GeometryAnalysis(_revolute_pair())
    pj = ga.analyze("a", "b")
    assert pj.type == "revolute"
    assert _angle(pj.axis, AXIS) < 1e-6
    assert line_distance_at(CENTER, AXIS, pj.point, pj.axis, pj.location) < 1e-9
    assert pj.coverage == (360, 360) and pj.confidence > 0.9
    assert {e[0] for e in pj.evidence} == {"a", "b"}                 # surfaces on both links


def test_revolute_without_file_normals():
    """Meshes without normals: area-weighted vertex normals still find the axis."""
    ga = GeometryAnalysis(_revolute_pair(normals=False))
    pj = ga.analyze("a", "b")
    assert pj.type == "revolute" and _angle(pj.axis, AXIS) < 0.01


def test_revolute_direction_filter_and_want():
    ga = GeometryAnalysis(_revolute_pair())
    assert ga.analyze("a", "b", want="revolute", direction=AXIS).type == "revolute"
    assert ga.analyze("a", "b", want="revolute", direction=unit([1, 0, 0])) is None


def _channel():
    plate = box((0, -0.12, -0.02), (1, 0.12, 0))
    walls = box((0, -0.12, 0), (1, -0.1, 0.05)) + box((0, 0.1, 0), (1, 0.12, 0.05))
    block = box((0.3, -0.1, 0), (0.5, 0.1, 0.04))
    return {"rail": _lm("rail", plate + walls), "slider": _lm("slider", block)}


def test_prismatic_block_in_channel():
    ga = GeometryAnalysis(_channel())
    pj = ga.analyze("rail", "slider")
    assert pj.type == "prismatic"
    assert np.allclose(pj.axis, [1, 0, 0], atol=1e-9)


def test_fixed_box_on_box():
    m = {"a": _lm("a", box((0, 0, 0), (1, 1, 0.1))), "b": _lm("b", box((0.2, 0.2, 0.1), (0.6, 0.6, 0.3)))}
    pj = GeometryAnalysis(m).analyze("a", "b")
    assert pj.type == "fixed" and pj.axis is None and pj.confidence <= 0.5


def test_no_contact_returns_none():
    m = {"a": _lm("a", box((0, 0, 0), (1, 1, 1))), "b": _lm("b", box((0, 0, 1.5), (1, 1, 2)))}
    assert GeometryAnalysis(m).analyze("a", "b") is None


def test_link_features_find_only_rotational_patches():
    lm = _lm("x", cylinder(CENTER, AXIS, 0.05, 0, 0.1) + box((1, 1, 1), (2, 2, 2)))
    feats = link_features(lm, GeoParams())
    assert len(feats) == 1 and _angle(feats[0].axis, AXIS) < 1e-6


def test_empty_link_mesh():
    lm = LinkMesh.from_surfaces("e", [])
    assert lm.empty and link_features(lm, GeoParams()) == []
