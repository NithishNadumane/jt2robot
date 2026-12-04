"""Export parts as glTF binary (.glb) or STL, plus tree.json.

Output layout (``export_model``)::

    out/
      parts/NN_<part name>.glb   one file per placed part (or .stl)
      assembly.glb               every part in one file (glb only)
      tree.json                  assembly tree, transforms, files, kinematics

Placement: in a .glb the mesh vertices stay in the shape's local frame and
the shape's world matrix (metres) is put on its glTF node, so all part files
line up when opened together. glTF is Y-up (glTF 2.0 spec, 3.4 Coordinate
System and Units) while JT models here are Z-up, so by default every file
has a root node rotating Z-up to Y-up; ``y_up=False`` leaves coordinates
exactly as in the JT file. STL has no node transforms, so STL vertices are
written in world coordinates (metres, Z-up as in the file).

The writer uses only numpy + the standard library (CLAUDE.md rule 2).
"""

from __future__ import annotations

import json
import logging
import re
import struct
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .lsg import SHAPE_KINDS
from .model import JTModel, Mesh, Node, Part

log = logging.getLogger(__name__)

# Rotation taking Z-up coordinates to glTF's Y-up: (x, y, z) -> (x, z, -y)
Z_UP_TO_Y_UP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)

GLB_MAGIC = 0x46546C67      # "glTF"
CHUNK_JSON = 0x4E4F534A     # "JSON"
CHUNK_BIN = 0x004E4942      # "BIN\0"
ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963
FLOAT = 5126
UNSIGNED_INT = 5125


_TRANSLIT = str.maketrans({"ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "å": "a", "Å": "A", "ß": "ss"})


def srgb_to_linear(c: float) -> float:
    """sRGB transfer function inverse (IEC 61966-2-1)."""
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def linear_to_srgb(c):
    """sRGB transfer function (works on floats and numpy arrays)."""
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def safe_name(name: str, max_len: int = 60) -> str:
    """ASCII, file-system safe version of a part name (e.g. "Size 1 rør" -> "Size_1_ror")."""
    s = unicodedata.normalize("NFKD", name.translate(_TRANSLIT)).encode("ascii", "ignore").decode()
    s = re.sub(r"[^A-Za-z0-9.\-]+", "_", s).strip("._")
    return (s or "part")[:max_len]


# --------------------------------------------------------------------------
# glTF builder
# --------------------------------------------------------------------------
@dataclass
class GltfBuilder:
    """Accumulates glTF JSON and a binary buffer; ``to_glb`` packs them."""

    nodes: list[dict] = field(default_factory=list)
    meshes: list[dict] = field(default_factory=list)
    materials: list[dict] = field(default_factory=list)
    accessors: list[dict] = field(default_factory=list)
    buffer_views: list[dict] = field(default_factory=list)
    blob: bytearray = field(default_factory=bytearray)
    _material_index: dict[tuple, int] = field(default_factory=dict)

    def _add_view(self, data: bytes, target: int) -> int:
        while len(self.blob) % 4:
            self.blob.append(0)
        self.buffer_views.append({"buffer": 0, "byteOffset": len(self.blob),
                                  "byteLength": len(data), "target": target})
        self.blob.extend(data)
        return len(self.buffer_views) - 1

    def _add_accessor(self, arr: np.ndarray, kind: str, comp: int, target: int,
                      minmax: bool = False) -> int:
        view = self._add_view(arr.tobytes(), target)
        acc = {"bufferView": view, "componentType": comp, "count": int(len(arr)), "type": kind}
        if minmax:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def material(self, rgba: tuple[float, float, float, float] | None, name: str = "") -> int:
        """Material from a JT diffuse colour (display/sRGB values, as OpenGL-era viewers use them).

        glTF 2.0 defines baseColorFactor as *linear*, so RGB is converted
        sRGB -> linear; writing the JT values unchanged makes every part look
        much lighter (0.337 dark grey renders as ~0.62 light grey).
        """
        rgba = tuple(float(np.clip(c, 0, 1)) for c in (rgba or (0.7, 0.7, 0.72, 1.0)))
        key = tuple(round(c, 4) for c in rgba)
        if key not in self._material_index:
            linear = [srgb_to_linear(c) for c in rgba[:3]] + [rgba[3]]
            mat = {"name": name or f"material_{len(self.materials)}",
                   "pbrMetallicRoughness": {"baseColorFactor": linear,
                                            "metallicFactor": 0.1, "roughnessFactor": 0.6}}
            if rgba[3] < 0.999:
                mat["alphaMode"] = "BLEND"
            self.materials.append(mat)
            self._material_index[key] = len(self.materials) - 1
        return self._material_index[key]

    def mesh(self, mesh: Mesh, name: str, material: int) -> int | None:
        if len(mesh.triangles) == 0:
            return None
        pos = np.ascontiguousarray(mesh.vertices, dtype="<f4")
        attrs = {"POSITION": self._add_accessor(pos, "VEC3", FLOAT, ARRAY_BUFFER, minmax=True)}
        if mesh.normals is not None:
            nrm = np.ascontiguousarray(mesh.normals, dtype="<f4")
            attrs["NORMAL"] = self._add_accessor(nrm, "VEC3", FLOAT, ARRAY_BUFFER)
        idx = np.ascontiguousarray(mesh.triangles.reshape(-1), dtype="<u4")
        ind = self._add_accessor(idx, "SCALAR", UNSIGNED_INT, ELEMENT_ARRAY_BUFFER)
        self.meshes.append({"name": name, "primitives": [
            {"attributes": attrs, "indices": ind, "material": material, "mode": 4}]})
        return len(self.meshes) - 1

    def node(self, name: str, matrix: np.ndarray | None = None, mesh: int | None = None,
             children: list[int] | None = None, extras: dict | None = None) -> int:
        n: dict = {"name": name}
        if matrix is not None and not np.allclose(matrix, np.eye(4)):
            n["matrix"] = [float(x) for x in np.asarray(matrix).T.reshape(-1)]   # column-major
        if mesh is not None:
            n["mesh"] = mesh
        if children:
            n["children"] = children
        if extras:
            n["extras"] = extras
        self.nodes.append(n)
        return len(self.nodes) - 1

    def to_glb(self, root_nodes: list[int], generator: str = "jtreader") -> bytes:
        while len(self.blob) % 4:
            self.blob.append(0)
        doc: dict = {
            "asset": {"version": "2.0", "generator": generator},
            "scene": 0,
            "scenes": [{"nodes": root_nodes}],
            "nodes": self.nodes,
        }
        if self.meshes:
            doc.update(meshes=self.meshes, materials=self.materials, accessors=self.accessors,
                       bufferViews=self.buffer_views, buffers=[{"byteLength": len(self.blob)}])
        js = json.dumps(doc, separators=(",", ":")).encode("utf-8")
        js += b" " * (-len(js) % 4)
        total = 12 + 8 + len(js) + (8 + len(self.blob) if self.meshes else 0)
        out = struct.pack("<III", GLB_MAGIC, 2, total) + struct.pack("<II", len(js), CHUNK_JSON) + js
        if self.meshes:
            out += struct.pack("<II", len(self.blob), CHUNK_BIN) + bytes(self.blob)
        return out


def _part_rgba(part: Part) -> tuple[float, float, float, float] | None:
    return tuple(part.material.diffuse) if part.material is not None else None


def _add_part(b: GltfBuilder, part: Part) -> list[int]:
    """Add one node per decoded shape of ``part`` (world matrix on each node)."""
    mat = b.material(_part_rgba(part), part.name)
    nodes = []
    for i, s in enumerate(part.shapes):
        if s.mesh is None:
            continue
        mi = b.mesh(s.mesh, f"{part.name}#{i}", mat)
        if mi is not None:
            nodes.append(b.node(f"{part.name}#{i}", s.world_transform, mi))
    return nodes


def part_glb(part: Part, y_up: bool = True) -> bytes:
    """A .glb holding just this part, placed at its world position."""
    b = GltfBuilder()
    shape_nodes = _add_part(b, part)
    root = b.node(part.name, Z_UP_TO_Y_UP if y_up else None, children=shape_nodes,
                  extras={"jt_path": part.path, "link": part.link})
    return b.to_glb([root])


def assembly_glb(model: JTModel, y_up: bool = True) -> bytes:
    """One .glb with every part; parts are grouped under their kinematic link if known."""
    b = GltfBuilder()
    groups: dict[str, list[int]] = {}
    for part in model.parts:
        nodes = _add_part(b, part)
        if not nodes:
            continue
        pn = b.node(part.name, children=nodes, extras={"jt_path": part.path})
        groups.setdefault(part.link or "(no link)", []).append(pn)
    link_nodes = [b.node(name, children=kids) for name, kids in groups.items()]
    root = b.node(model.root.name if model.root else "model", Z_UP_TO_Y_UP if y_up else None,
                  children=link_nodes)
    return b.to_glb([root])


# --------------------------------------------------------------------------
# STL
# --------------------------------------------------------------------------
def part_stl(part: Part) -> bytes:
    """Binary STL of a part in world coordinates (metres)."""
    tris = []
    for s in part.shapes:
        if s.mesh is None or len(s.mesh.triangles) == 0:
            continue
        R, t = s.world_transform[:3, :3], s.world_transform[:3, 3]
        v = s.mesh.vertices @ R.T + t
        tris.append(v[s.mesh.triangles])
    tri = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    header = f"jtreader {part.name}"[:80].encode("ascii", "replace").ljust(80, b" ")
    return header + struct.pack("<I", len(tri)) + rec.tobytes()


# --------------------------------------------------------------------------
# tree.json
# --------------------------------------------------------------------------
def _mat(m: np.ndarray | None) -> list[list[float]] | None:
    return None if m is None else [[round(float(x), 9) for x in row] for row in m]


def _jsonable(v: object) -> object:
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return str(v)


def _node_json(n: Node, files_by_path: dict[str, list[str]]) -> dict:
    d: dict = {"name": n.name, "kind": n.kind, "object_id": n.object_id, "path": n.path,
               "local_transform": _mat(n.local_transform), "world_transform": _mat(n.world_transform)}
    if n.kind == "Part" and n.path in files_by_path:
        d["files"] = files_by_path[n.path]
    if n.lod_alternatives:
        d["lod_alternatives"] = n.lod_alternatives
    props = {k: _jsonable(v) for k, v in n.properties.items()
             if not k.startswith("TxKin") and k != "TxGmAttributes"}
    if props:
        d["properties"] = props
    kids = [c for c in n.children if c.kind not in SHAPE_KINDS]
    if kids:
        d["children"] = [_node_json(c, files_by_path) for c in kids]
    return d


def tree_json(model: JTModel, files: dict[int, str], y_up: bool) -> dict:
    """Everything needed to rebuild the scene: tree, parts, files, kinematics."""
    files_by_path: dict[str, list[str]] = {}
    parts = []
    for i, p in enumerate(model.parts):
        f = files.get(i)
        if f:
            files_by_path.setdefault(p.path, []).append(f)
        parts.append({
            "index": i, "name": p.name, "path": p.path, "file": f, "link": p.link,
            "units_in_file": p.units, "world_transform": _mat(p.world_transform),
            "triangles": int(sum(len(m.triangles) for m in p.meshes)),
            "colour": list(p.material.diffuse) if p.material else None,
            "shapes": [{"world_transform": _mat(s.world_transform),
                        "triangles": int(len(s.mesh.triangles)) if s.mesh is not None else 0}
                       for s in p.shapes],
        })
    out: dict = {
        "source": model.source,
        "jt_version": model.version if model.file is not None else None,
        "units_in_file": model.units,
        "export": {"length_unit": "metre",
                   "transform_convention": "4x4 row lists, column vectors: p_world = M @ [x, y, z, 1]",
                   "glb_up_axis": "Y (root node rotates the JT Z-up frame)" if y_up else "Z (as in JT file)"},
        "metadata": {k: _jsonable(v) for k, v in model.properties.items()
                     if not k.startswith("_") and not k.startswith("TxKin") and k != "TxGmAttributes"},
        "parts": parts,
        "tree": _node_json(model.root, files_by_path) if model.root else None,
    }
    kin = model.kinematics
    if kin is not None:
        out["kinematics"] = {
            "links": [{"name": l.name, "guid": l.guid, "parent": l.parent, "parts": l.parts,
                       "frame": _mat(l.world_transform)} for l in kin.links],
            "joints": [{"name": j.name, "controller_name": j.controller_name, "type": j.type,
                        "parent": j.parent, "child": j.child,
                        "origin": _jsonable(j.origin), "axis": _jsonable(j.axis),
                        "lower": j.lower, "upper": j.upper, "max_speed": j.max_speed,
                        "max_acc": j.max_acc, "home": j.home, "source": j.source} for j in kin.joints],
            "notes": kin.notes,
        }
    return out


def export_model(model: JTModel, out_dir: str | Path, fmt: str = "glb", y_up: bool = True) -> dict:
    """Write part files, assembly.glb (glb only) and tree.json. Returns a summary."""
    if fmt not in ("glb", "stl"):
        raise ValueError(f"unknown format {fmt!r} (use 'glb' or 'stl')")
    out = Path(out_dir)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    files: dict[int, str] = {}
    skipped = []
    width = len(str(max(len(model.parts) - 1, 1)))
    for i, part in enumerate(model.parts):
        if not part.meshes:
            skipped.append(part.name)
            continue
        rel = f"parts/{i:0{width}d}_{safe_name(part.name)}.{fmt}"
        data = part_glb(part, y_up) if fmt == "glb" else part_stl(part)
        (out / rel).write_bytes(data)
        files[i] = rel
    if skipped:
        log.warning("%d part(s) without geometry not exported: %s", len(skipped), skipped)
    summary = {"parts_written": len(files), "parts_skipped": skipped, "dir": str(out)}
    if fmt == "glb":
        (out / "assembly.glb").write_bytes(assembly_glb(model, y_up))
        summary["assembly"] = "assembly.glb"
    (out / "tree.json").write_text(json.dumps(tree_json(model, files, y_up), indent=2,
                                              ensure_ascii=False), encoding="utf-8")
    return summary
