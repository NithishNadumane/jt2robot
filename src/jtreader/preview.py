"""Render a .glb to a PNG picture with numpy only (z-buffer rasteriser + zlib PNG).

Used to check exports without a 3-D viewer (`jtreader preview out/assembly.glb`).

* Reads the GLB's node hierarchy (node matrices applied), POSITION, NORMAL
  and the material baseColorFactor (linear, glTF 2.0).
* Orthographic camera. Views are defined in the *model's* Z-up frame (the
  JT frame); if the file has the Y-up root rotation written by export.py,
  it is detected and undone, so "side" means the same thing for both.
* Gouraud shading in linear light with a camera headlight plus ambient,
  two-sided (exported meshes may be open), then converted to sRGB.
* 2x supersampling, averaged in linear light.
"""

from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .export import Z_UP_TO_Y_UP, linear_to_srgb, srgb_to_linear

_DT = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "<u1"}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

# name -> (camera forward direction, camera up), in the model's Z-up frame
VIEWS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "side": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),     # looking along +X (from the -X side)
    "side-x": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),  # looking along -X
    "front": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),    # looking along +Y (joint caps face-on)
    "back": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "top": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    "iso": ((-1.0, 1.0, -0.8), (0.0, 0.0, 1.0)),
}


@dataclass
class Batch:
    tris: np.ndarray        # (T, 3, 3) model-frame positions
    normals: np.ndarray     # (T, 3, 3) model-frame unit normals per corner
    colour: np.ndarray      # (3,) linear RGB


def read_glb_batches(data: bytes) -> list[Batch]:
    """Triangles of every mesh node of a GLB, in the model's Z-up frame."""
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2:
        raise ValueError("not a glTF 2.0 binary file")
    jlen, _ = struct.unpack_from("<II", data, 12)
    doc = json.loads(data[20:20 + jlen])
    blob = data[20 + jlen + 8:] if 20 + jlen < len(data) else b""

    def acc(i: int) -> np.ndarray:
        a = doc["accessors"][i]
        v = doc["bufferViews"][a["bufferView"]]
        n = _NC[a["type"]]
        arr = np.frombuffer(blob, _DT[a["componentType"]], a["count"] * n,
                            v.get("byteOffset", 0) + a.get("byteOffset", 0))
        return arr.reshape(-1, n) if n > 1 else arr

    out: list[Batch] = []

    def visit(i: int, parent: np.ndarray, root: bool) -> None:
        nd = doc["nodes"][i]
        local = np.array(nd["matrix"]).reshape(4, 4).T if "matrix" in nd else np.eye(4)
        if root and np.allclose(local, Z_UP_TO_Y_UP):
            local = np.eye(4)        # undo export's Y-up root: keep the Z-up model frame
        m = parent @ local
        if "mesh" in nd:
            for prim in doc["meshes"][nd["mesh"]]["primitives"]:
                if prim.get("mode", 4) != 4:
                    continue
                p = acc(prim["attributes"]["POSITION"]).astype(np.float64)
                idx = acc(prim["indices"]).astype(np.int64).reshape(-1, 3) if "indices" in prim \
                    else np.arange(len(p)).reshape(-1, 3)
                w = p @ m[:3, :3].T + m[:3, 3]
                if "NORMAL" in prim["attributes"]:
                    nrm = acc(prim["attributes"]["NORMAL"]).astype(np.float64)
                    nrm = nrm @ np.linalg.inv(m[:3, :3])      # normal matrix
                else:
                    t = w[idx]
                    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
                    nrm = np.zeros_like(w)
                    for k in range(3):
                        np.add.at(nrm, idx[:, k], fn)
                nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
                col = np.array([0.6, 0.6, 0.6])
                if "material" in prim:
                    mat = doc["materials"][prim["material"]]
                    col = np.array(mat.get("pbrMetallicRoughness", {}).get(
                        "baseColorFactor", [0.6, 0.6, 0.6, 1])[:3], dtype=float)
                out.append(Batch(w[idx], nrm[idx], col))
        for c in nd.get("children", []):
            visit(c, m, False)

    for r in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        visit(r, np.eye(4), True)
    return out


def render(batches: list[Batch], view: str = "side", width: int = 800, height: int = 1000,
           supersample: int = 2, background: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> np.ndarray:
    """Rasterise to an (H, W, 3) uint8 sRGB image."""
    if view not in VIEWS:
        raise ValueError(f"unknown view {view!r}; choose from {sorted(VIEWS)}")
    fwd = np.array(VIEWS[view][0], float)
    fwd /= np.linalg.norm(fwd)
    up = np.array(VIEWS[view][1], float)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)

    W, H = width * supersample, height * supersample
    allp = np.concatenate([b.tris.reshape(-1, 3) for b in batches])
    sx, sy = allp @ right, allp @ up
    margin = 0.06
    scale = min(W * (1 - 2 * margin) / max(np.ptp(sx), 1e-9), H * (1 - 2 * margin) / max(np.ptp(sy), 1e-9))
    cx, cy = (sx.max() + sx.min()) / 2, (sy.max() + sy.min()) / 2

    # Gradient background in linear light (lighter at the top, like CAD viewers).
    bg_top = np.array([srgb_to_linear(c) for c in background])
    bg_bot = bg_top * 0.82
    t = np.linspace(0, 1, H)[:, None, None]
    img = (bg_top * (1 - t) + bg_bot * t) * np.ones((H, W, 3))
    zbuf = np.full((H, W), np.inf)

    light = -fwd + 0.35 * up - 0.25 * right          # headlight, slightly from upper left
    light /= np.linalg.norm(light)
    for b in batches:
        tri = b.tris
        px = (tri @ right - cx) * scale + W / 2
        py = H / 2 - (tri @ up - cy) * scale
        pz = tri @ fwd
        inten = 0.28 + 0.72 * np.abs(b.normals @ light)   # (T, 3) per-corner, two-sided
        for k in range(len(tri)):
            x0, x1, x2 = px[k]
            y0, y1, y2 = py[k]
            xmin, xmax = int(max(np.floor(min(x0, x1, x2)), 0)), int(min(np.ceil(max(x0, x1, x2)), W - 1))
            ymin, ymax = int(max(np.floor(min(y0, y1, y2)), 0)), int(min(np.ceil(max(y0, y1, y2)), H - 1))
            if xmin > xmax or ymin > ymax:
                continue
            area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if abs(area) < 1e-12:
                continue
            gx, gy = np.meshgrid(np.arange(xmin, xmax + 1) + 0.5, np.arange(ymin, ymax + 1) + 0.5)
            w0 = ((x1 - gx) * (y2 - gy) - (x2 - gx) * (y1 - gy)) / area
            w1 = ((x2 - gx) * (y0 - gy) - (x0 - gx) * (y2 - gy)) / area
            w2 = 1.0 - w0 - w1
            # Small tolerance closes 1-pixel cracks where float rounding makes a pixel
            # centre on a shared edge miss both triangles.
            eps = -1e-4
            inside = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
            if not inside.any():
                continue
            z = w0 * pz[k, 0] + w1 * pz[k, 1] + w2 * pz[k, 2]
            zb = zbuf[ymin:ymax + 1, xmin:xmax + 1]
            win = inside & (z < zb)
            if not win.any():
                continue
            zb[win] = z[win]
            shade = (w0 * inten[k, 0] + w1 * inten[k, 1] + w2 * inten[k, 2])[win]
            img[ymin:ymax + 1, xmin:xmax + 1][win] = shade[:, None] * b.colour
    if supersample > 1:
        img = img.reshape(height, supersample, width, supersample, 3).mean(axis=(1, 3))
    return (np.asarray(linear_to_srgb(img)) * 255 + 0.5).astype(np.uint8)


def write_png(path: str | Path, rgb: np.ndarray) -> None:
    """Minimal PNG writer (8-bit RGB, no filtering)."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)


def render_glb(glb_path: str | Path, png_path: str | Path, view: str = "side",
               width: int = 800, height: int = 1000) -> None:
    batches = read_glb_batches(Path(glb_path).read_bytes())
    if not batches:
        raise ValueError(f"{glb_path} contains no triangle meshes")
    write_png(png_path, render(batches, view, width, height))
