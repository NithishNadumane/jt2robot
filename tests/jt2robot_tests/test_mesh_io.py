"""STL and COLLADA writers round-trip (jt2robot.mesh_io)."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from jt2robot.mesh_io import read_dae, read_stl, write_dae, write_stl

from .conftest import box_mesh


def test_stl_round_trip(tmp_path):
    m = box_mesh()
    p = write_stl(m, tmp_path / "a" / "box.stl", "box")
    back = read_stl(p)
    assert len(back.triangles) == 12
    assert np.allclose(back.vertices, m.vertices[m.triangles].reshape(-1, 3))
    assert p.stat().st_size == 84 + 50 * 12


def test_dae_round_trip_and_materials(tmp_path):
    a, b = box_mesh(), box_mesh((2, 0, 0), (3, 1, 1))
    p = write_dae([("a", a, (1, 0, 0, 1)), ("b", b, (0, 0, 1, 1)), ("c", a, (1, 0, 0, 1))],
                  tmp_path / "x.dae")
    back = read_dae(p)
    assert len(back) == 3
    assert np.allclose(back[1].vertices, b.vertices, atol=1e-6)
    assert np.array_equal(back[0].triangles, a.triangles)
    root = ET.parse(p).getroot()
    ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
    assert len(root.findall(".//c:material", ns)) == 2           # shared colour reused
    assert root.find(".//c:unit", ns).get("meter") == "1"
    assert root.find(".//c:up_axis", ns).text == "Z_UP"
