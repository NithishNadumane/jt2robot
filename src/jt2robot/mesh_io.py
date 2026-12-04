"""Mesh writers: binary STL and COLLADA 1.4.1 (.dae, keeps per-part colours).

Both are written in metres, Z-up, exactly in the link frame (no extra
transform), which is what URDF <mesh> expects with scale 1.
"""

from __future__ import annotations

import struct
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from .geometry import TriMesh


def write_stl(mesh: TriMesh, path: str | Path, name: str = "jt2robot") -> Path:
    tri = mesh.vertices[mesh.triangles]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    header = name[:80].encode("ascii", "replace").ljust(80, b" ")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(header + struct.pack("<I", len(tri)) + rec.tobytes())
    return p


def read_stl(path: str | Path) -> TriMesh:
    """Read a binary STL (used by tests and validation)."""
    data = Path(path).read_bytes()
    (count,) = struct.unpack_from("<I", data, 80)
    rec = np.frombuffer(data, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")],
                        count=count, offset=84)
    v = rec["v"].reshape(-1, 3).astype(float)
    return TriMesh(v, np.arange(len(v)).reshape(-1, 3))


def _floats(a: np.ndarray) -> str:
    return " ".join(f"{x:.7g}" for x in np.asarray(a, float).reshape(-1))


def write_dae(groups: list[tuple[str, TriMesh, tuple[float, float, float, float]]],
              path: str | Path) -> Path:
    """COLLADA file with one geometry per (name, mesh, rgba) group."""
    effects, materials, geoms, nodes = [], [], [], []
    colours: dict[tuple, str] = {}
    for gi, (name, m, rgba) in enumerate(groups):
        key = tuple(round(float(c), 4) for c in rgba)
        if key not in colours:
            mid = f"mat{len(colours)}"
            colours[key] = mid
            col = " ".join(f"{c:.4f}" for c in key)
            effects.append(
                f'<effect id="{mid}-fx"><profile_COMMON><technique sid="common"><phong>'
                f'<diffuse><color>{col}</color></diffuse>'
                f'<specular><color>0.2 0.2 0.2 1</color></specular><shininess><float>20</float></shininess>'
                + (f'<transparency><float>{key[3]:.4f}</float></transparency>' if key[3] < 0.999 else "")
                + '</phong></technique></profile_COMMON></effect>')
            materials.append(f'<material id="{mid}" name="{mid}"><instance_effect url="#{mid}-fx"/></material>')
        mid = colours[key]
        gid = f"g{gi}"
        nrm = m.normals
        if nrm is None:
            nrm = np.zeros_like(m.vertices)
            fn = np.cross(m.vertices[m.triangles[:, 1]] - m.vertices[m.triangles[:, 0]],
                          m.vertices[m.triangles[:, 2]] - m.vertices[m.triangles[:, 0]])
            for k in range(3):
                np.add.at(nrm, m.triangles[:, k], fn)
        nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
        nv = len(m.vertices)
        geoms.append(
            f'<geometry id="{gid}" name="{escape(name)}"><mesh>'
            f'<source id="{gid}-pos"><float_array id="{gid}-pos-a" count="{nv * 3}">{_floats(m.vertices)}</float_array>'
            f'<technique_common><accessor source="#{gid}-pos-a" count="{nv}" stride="3">'
            '<param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>'
            '</accessor></technique_common></source>'
            f'<source id="{gid}-nrm"><float_array id="{gid}-nrm-a" count="{nv * 3}">{_floats(nrm)}</float_array>'
            f'<technique_common><accessor source="#{gid}-nrm-a" count="{nv}" stride="3">'
            '<param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>'
            '</accessor></technique_common></source>'
            f'<vertices id="{gid}-v"><input semantic="POSITION" source="#{gid}-pos"/>'
            f'<input semantic="NORMAL" source="#{gid}-nrm"/></vertices>'
            f'<triangles material="{mid}" count="{len(m.triangles)}">'
            f'<input semantic="VERTEX" source="#{gid}-v" offset="0"/>'
            f'<p>{" ".join(map(str, m.triangles.reshape(-1)))}</p></triangles>'
            '</mesh></geometry>')
        nodes.append(
            f'<node id="n{gi}" name="{escape(name)}"><instance_geometry url="#{gid}">'
            f'<bind_material><technique_common><instance_material symbol="{mid}" target="#{mid}"/>'
            '</technique_common></bind_material></instance_geometry></node>')
    doc = ('<?xml version="1.0" encoding="utf-8"?>\n'
           '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">'
           '<asset><contributor><authoring_tool>jt2robot</authoring_tool></contributor>'
           '<unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>'
           f'<library_effects>{"".join(effects)}</library_effects>'
           f'<library_materials>{"".join(materials)}</library_materials>'
           f'<library_geometries>{"".join(geoms)}</library_geometries>'
           f'<library_visual_scenes><visual_scene id="scene">{"".join(nodes)}</visual_scene></library_visual_scenes>'
           '<scene><instance_visual_scene url="#scene"/></scene></COLLADA>\n')
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(doc, encoding="utf-8")
    return p


def read_dae(path: str | Path) -> list[TriMesh]:
    """Read back geometries written by :func:`write_dae` (tests / validation)."""
    import xml.etree.ElementTree as ET

    ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
    root = ET.parse(path).getroot()
    out = []
    for g in root.iterfind(".//c:geometry", ns):
        pos = np.array(g.find(".//c:source[1]/c:float_array", ns).text.split(), float).reshape(-1, 3)
        p = np.array(g.find(".//c:triangles/c:p", ns).text.split(), int).reshape(-1, 3)
        out.append(TriMesh(pos, p))
    return out
