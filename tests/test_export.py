import json
import struct

import numpy as np
import pytest

from jtreader import read_jt
from jtreader.export import (Z_UP_TO_Y_UP, assembly_glb, export_model, part_glb, part_stl,
                             safe_name, tree_json)
from jtreader.model import JTModel, Mesh, Part, ShapeRef

from glb_reader import accessor, read_glb, world_triangles


def make_part() -> Part:
    T = np.eye(4)
    T[:3, 3] = [1.0, 2.0, 3.0]
    mesh = Mesh(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]]), np.array([[0, 1, 2]]),
                np.array([[0, 0, 1.0]] * 3))
    return Part("Arm rør", "/A/Arm", 7, T, shapes=[ShapeRef(5, "TriStripSetShape", T, 1.0, mesh=mesh)])


def test_safe_name():
    assert safe_name("Size 1 rør_r01.part") == "Size_1_ror_r01.part"
    assert safe_name("///") == "part"


def test_part_glb_is_valid_and_placed():
    doc, blob = read_glb(part_glb(make_part(), y_up=False))
    tris = world_triangles(doc, blob)
    np.testing.assert_allclose(tris[0][1][0], [[1, 2, 3], [2, 2, 3], [1, 3, 3]])
    prim = doc["meshes"][0]["primitives"][0]
    assert accessor(doc, blob, prim["attributes"]["NORMAL"]).shape == (3, 3)
    assert doc["nodes"][-1]["extras"]["jt_path"] == "/A/Arm"


def test_y_up_rotation():
    doc, blob = read_glb(part_glb(make_part(), y_up=True))
    p = world_triangles(doc, blob)[0][1][0][0]
    np.testing.assert_allclose(p, (Z_UP_TO_Y_UP @ [1, 2, 3, 1])[:3])   # z (3) becomes y
    assert p[1] == 3


def test_stl_world_coordinates():
    data = part_stl(make_part())
    (n,) = struct.unpack_from("<I", data, 80)
    assert n == 1 and len(data) == 84 + 50
    v = np.frombuffer(data, "<f4", 9, 84 + 12).reshape(3, 3)
    np.testing.assert_allclose(v[0], [1, 2, 3])


def test_empty_part_is_skipped(tmp_path, caplog):
    model = JTModel(source="x", file=None, parts=[Part("empty", "/e", 1, np.eye(4)), make_part()])
    summary = export_model(model, tmp_path)
    assert summary["parts_written"] == 1 and summary["parts_skipped"] == ["empty"]
    tree = json.loads((tmp_path / "tree.json").read_text(encoding="utf-8"))
    assert tree["parts"][1]["file"].startswith("parts/1_")


def test_bad_format():
    with pytest.raises(ValueError):
        export_model(JTModel(source="x", file=None), "unused", fmt="obj")


def test_ur5_export(ur5_dir, tmp_path):
    model = read_jt(ur5_dir)
    summary = export_model(model, tmp_path)
    assert summary["parts_written"] == 18 and not summary["parts_skipped"]
    pts = []
    for f in sorted((tmp_path / "parts").glob("*.glb")):
        doc, blob = read_glb(f.read_bytes())
        pts += [t.reshape(-1, 3) for _, t in world_triangles(doc, blob)]
    p = np.concatenate(pts)
    size = p.max(axis=0) - p.min(axis=0)
    assert abs(size[1] - 1.044) < 0.005 and abs(p.min(axis=0)[1]) < 1e-3   # Y-up, standing on y=0
    doc, blob = read_glb((tmp_path / "assembly.glb").read_bytes())
    assert sum(len(t) for _, t in world_triangles(doc, blob)) == 34012
    tree = json.loads((tmp_path / "tree.json").read_text(encoding="utf-8"))
    assert len(tree["kinematics"]["joints"]) == 6 and tree["tree"]["name"] == "UR5.asm"
    assert all(pp["file"] for pp in tree["parts"])
    stl = export_model(model, tmp_path / "stl", fmt="stl")
    assert stl["parts_written"] == 18 and "assembly" not in stl
    _ = (assembly_glb, tree_json)


def test_material_colour_is_converted_to_linear():
    from jtreader.attributes import Material
    from jtreader.export import linear_to_srgb, srgb_to_linear
    p = make_part()
    grey = (0.337, 0.337, 0.337, 1.0)
    p.material = Material(grey, grey, grey, grey, 15, 0, 1, 0)
    doc, _ = read_glb(part_glb(p))
    f = doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"]
    assert abs(f[0] - srgb_to_linear(0.337)) < 1e-9 and abs(f[0] - 0.0927) < 1e-3
    assert f[3] == 1.0
    assert abs(float(linear_to_srgb(srgb_to_linear(0.49))) - 0.49) < 1e-9
