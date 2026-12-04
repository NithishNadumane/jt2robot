"""Independent minimal GLB reader used by the tests to validate exported files."""

from __future__ import annotations

import json
import struct

import numpy as np

DT = {5126: "<f4", 5125: "<u4", 5123: "<u2"}
NC = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_glb(data: bytes) -> tuple[dict, bytes]:
    magic, version, length = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67 and version == 2 and length == len(data)
    jlen, jtype = struct.unpack_from("<II", data, 12)
    assert jtype == 0x4E4F534A and jlen % 4 == 0
    doc = json.loads(data[20:20 + jlen])
    pos = 20 + jlen
    blob = b""
    if pos < len(data):
        blen, btype = struct.unpack_from("<II", data, pos)
        assert btype == 0x004E4942 and blen % 4 == 0
        blob = data[pos + 8:pos + 8 + blen]
        assert len(blob) == doc["buffers"][0]["byteLength"]
    return doc, blob


def accessor(doc: dict, blob: bytes, i: int) -> np.ndarray:
    a = doc["accessors"][i]
    v = doc["bufferViews"][a["bufferView"]]
    n = NC[a["type"]]
    assert v["byteOffset"] % 4 == 0
    assert v["byteOffset"] + v["byteLength"] <= len(blob)
    arr = np.frombuffer(blob, DT[a["componentType"]], a["count"] * n, v["byteOffset"])
    return arr.reshape(-1, n) if n > 1 else arr


def world_triangles(doc: dict, blob: bytes) -> list[tuple[str, np.ndarray]]:
    """(node name, (T,3,3) world-space triangles) for every mesh node, applying node matrices."""
    out = []

    def visit(i: int, parent: np.ndarray) -> None:
        nd = doc["nodes"][i]
        m = parent @ (np.array(nd["matrix"]).reshape(4, 4).T if "matrix" in nd else np.eye(4))
        if "mesh" in nd:
            for prim in doc["meshes"][nd["mesh"]]["primitives"]:
                p = accessor(doc, blob, prim["attributes"]["POSITION"]).astype(float)
                idx = accessor(doc, blob, prim["indices"]).reshape(-1, 3)
                assert idx.max() < len(p)
                w = p @ m[:3, :3].T + m[:3, 3]
                out.append((nd["name"], w[idx]))
        for c in nd.get("children", []):
            visit(c, m)

    for r in doc["scenes"][doc["scene"]]["nodes"]:
        visit(r, np.eye(4))
    return out
