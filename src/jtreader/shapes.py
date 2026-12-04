"""Shape LOD segments -> triangle meshes.

Spec references (JT File Format Reference 10.6):
  6.1      Shape LOD Segment (Figure 81)
  6.1.1    Tri-Strip Set Shape LOD Element (Figure 82)
  6.1.4    Polygon Set LOD Element (Figure 85); Vertex Shape LOD Data
           (Figure 86, Table 45 Vertex Bindings); TopoMesh LOD Data
           (Figure 89); TopoMesh Topologically Compressed LOD Data (Figure 92);
           Topologically Compressed Rep Data (Figure 93); Topologically
           Compressed Vertex Records (Figure 94)
  10.2.x   compressed arrays (codecs/), Annex D topology (codecs/topology.py)

Differences found in the UR5 file (JT 10.0) and handled here
------------------------------------------------------------
* Between the Vertex Bindings and the TopoMesh LOD Data there is an
  embedded Logical Element Header (I32 length, GUID, base type, object ID)
  whose length runs to just before the element's final U8 version byte.
  The 10.6 layout without it is also accepted.
* See codecs/int32cdp.py and codecs/hashing.py for codec-level notes.
Every topology block is checked against its stored Annex C hash.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .binary import GUID, BinaryReader, JTFormatError
from .codecs.hashing import hash16, hash32
from .codecs.int32cdp import PRED_LAG1, PRED_NULL, read_int32cdp, unpack_residuals
from .codecs.topology import PrimalMesh, TopologySymbols, decode_topology
from .codecs.vertex import read_vertex_coords, read_vertex_normals
from .file import JTFile
from .model import Mesh
from .properties import LateLoaded
from .segments import SHAPE_SEGMENT_TYPES, read_element, segment_data

log = logging.getLogger(__name__)

_JT = bytes((0x9B, 0x6B, 0x00, 0x80, 0xC7, 0xBB, 0x59, 0x97))
TRISTRIP_LOD_TYPE = GUID(0x10DD10AB, 0x2AC8, 0x11D1, _JT)
POLYGON_LOD_TYPE = GUID(0x10DD109F, 0x2AC8, 0x11D1, _JT)
POLYLINE_LOD_TYPE = GUID(0x10DD10A1, 0x2AC8, 0x11D1, _JT)
POINTSET_LOD_TYPE = GUID(0x98134716, 0x0011, 0x0818, bytes((0x19, 0x98, 0x08, 0x00, 0x09, 0x83, 0x5D, 0x5A)))
NULL_LOD_TYPE = GUID(0x3E637AED, 0x2A89, 0x41F8, bytes((0xA9, 0xFD, 0x55, 0x37, 0x37, 0x03, 0x96, 0x82)))

# Table 45 (bits numbered from 1 in the spec -> mask values here)
BIND_COORD = 0x7          # bits 1-3: 2/3/4 component coordinates
BIND_NORMAL = 0x8         # bit 4
BIND_OTHER = ~0xF & 0xFFFFFFFFFFFFFFFF   # colour, flags, texcoords, aux


class ShapeDecodeError(JTFormatError):
    """A Shape LOD element could not be decoded."""


@dataclass
class DecodedLOD:
    mesh: Mesh | None
    kind: str                 # "tristrip", "polygon", "polyline", "pointset", "null", "unknown"
    note: str = ""


def _read_topology(r: BinaryReader) -> TopologySymbols:
    """Topologically Compressed Rep Data, topology part (Figure 93) + hash check."""
    deg = [read_int32cdp(r) for _ in range(8)]
    val = read_int32cdp(r)
    grp = read_int32cdp(r)
    flags = unpack_residuals(read_int32cdp(r), PRED_LAG1)
    masks = [read_int32cdp(r) for _ in range(8)]
    masks_msb = read_int32cdp(r)
    n_lrg = r.i32()
    if n_lrg < 0 or n_lrg * 4 > r.remaining:
        raise ShapeDecodeError(f"bad high-degree mask count {n_lrg}")
    lrg = [r.u32() for _ in range(n_lrg)]
    split_faces = unpack_residuals(read_int32cdp(r), PRED_LAG1)
    split_pos = unpack_residuals(read_int32cdp(r), PRED_NULL)
    stored = r.u32()

    # Composite Hash (Figure 93 description)
    u = 0
    for x in deg:
        u = hash32(x, u)
    u = hash32(val, u)
    u = hash32(grp, u)
    u = hash16(flags, u)
    for i in range(7):
        u = hash32(masks[i], u)
    u = hash32(masks[7], u)
    u = hash32(masks_msb, u)
    u = hash32(lrg, u)
    u = hash32(split_faces, u)
    u = hash32(split_pos, u)
    if u != stored:
        raise ShapeDecodeError(f"topology composite hash mismatch ({u:08x} != {stored:08x})")

    if masks_msb and len(masks_msb) != len(masks[7]):
        raise ShapeDecodeError("attribute mask MSB array not parallel to context 7")
    m7 = [(lo & 0xFFFFFFFF) | ((hi & 0xFFFFFFFF) << 32)
          for lo, hi in zip(masks[7], masks_msb if masks_msb else [0] * len(masks[7]))]
    masks = [[x & 0xFFFFFFFF for x in m] for m in masks[:7]] + [m7]
    return TopologySymbols(deg, list(val), list(grp), [int(x) for x in flags], masks, lrg,
                           [int(x) for x in split_faces], list(split_pos))


def _build_mesh(pm: PrimalMesh, coords: np.ndarray, normals: np.ndarray | None) -> Mesh:
    """Expand (topological vertex, attribute record) corner pairs into mesh vertices."""
    if len(pm.triangles) == 0:
        return Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), None)
    if normals is not None:
        if pm.n_attrs != len(normals):
            raise ShapeDecodeError(f"{pm.n_attrs} attribute records but {len(normals)} normals")
        keys = pm.triangles * (pm.n_attrs + 1) + (pm.corner_attrs + 1)
    else:
        keys = pm.triangles
    uniq, inverse = np.unique(keys.ravel(), return_inverse=True)
    tris = inverse.reshape(-1, 3)
    if normals is not None:
        topo = uniq // (pm.n_attrs + 1)
        attr = uniq % (pm.n_attrs + 1) - 1
        verts = coords[topo]
        nrm = np.where(attr[:, None] >= 0, normals[np.maximum(attr, 0)], 0.0)
    else:
        verts = coords[uniq]
        nrm = None
    mesh = Mesh(verts, tris, nrm)
    _fix_winding(mesh)
    return mesh


def _fix_winding(mesh: Mesh) -> None:
    """Make triangle winding agree with the stored normals (counter-clockwise = front)."""
    if mesh.normals is None or len(mesh.triangles) == 0:
        return
    v = mesh.vertices[mesh.triangles]
    fn = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    vn = mesh.normals[mesh.triangles].sum(axis=1)
    agree = np.einsum("ij,ij->i", fn, vn)
    if (agree < 0).sum() > (agree > 0).sum():
        mesh.triangles = mesh.triangles[:, ::-1].copy()


def decode_lod_element(body: memoryview, type_id: GUID, byte_order: int) -> DecodedLOD:
    """Decode one Shape LOD element body (after its Object ID)."""
    if type_id == NULL_LOD_TYPE:
        return DecodedLOD(None, "null")
    if type_id in (POLYLINE_LOD_TYPE, POINTSET_LOD_TYPE):
        return DecodedLOD(None, "polyline" if type_id == POLYLINE_LOD_TYPE else "pointset",
                          "lines/points are not triangle geometry; skipped")
    if type_id not in (TRISTRIP_LOD_TYPE, POLYGON_LOD_TYPE):
        return DecodedLOD(None, "unknown", f"unknown Shape LOD element type {type_id}")
    kind = "tristrip" if type_id == TRISTRIP_LOD_TYPE else "polygon"

    r = BinaryReader(body, byte_order)
    r.u8()                      # Base Shape LOD Data: I8 version (Figure 87)
    r.u8()                      # Vertex Shape LOD Data: I8 version
    bindings = r.u64()          # U64 Vertex Bindings (Table 45)

    # Embedded element header seen in JT 10.0 files (see module doc).
    if r.remaining >= 25:
        peek = BinaryReader(body, byte_order, r.pos).i32()
        if r.pos + 4 + peek in (len(body) - 1, len(body)):
            inner = read_element(r)
            if inner is not None:
                r = BinaryReader(inner.body, byte_order)

    r.u8()                      # TopoMesh LOD Data: U8 version (Figure 89)
    r.u32()                     # U32 Vertex Records Object ID
    r.u8()                      # TopoMesh Topologically Compressed LOD Data: U8 version
    symbols = _read_topology(r)
    pm = decode_topology(symbols)

    # Topologically Compressed Vertex Records (Figure 94)
    vbind = r.u64()
    r.bytes(4)                  # Quantization Parameters (Figure 91)
    n_topo = r.i32()
    n_attr = r.i32() if n_topo > 0 else 0
    if n_topo <= 0:
        return DecodedLOD(Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)), kind)
    coords = read_vertex_coords(r) if vbind & BIND_COORD else None
    if coords is None or len(coords) != n_topo:
        raise ShapeDecodeError(f"expected {n_topo} vertex coordinates")
    normals = read_vertex_normals(r) if vbind & BIND_NORMAL else None
    if normals is not None and len(normals) != n_attr:
        raise ShapeDecodeError(f"{len(normals)} normals for {n_attr} vertex attribute records")
    note = ""
    if vbind & BIND_OTHER:
        note = "colour/texture/flag data present but not decoded"
    if not bindings & BIND_COORD:
        note = (note + "; " if note else "") + "LOD bindings report no coordinates"
    return DecodedLOD(_build_mesh(pm, coords, normals), kind, note)


def decode_shape_segment(jt: JTFile, ref: LateLoaded) -> DecodedLOD:
    """Load and decode the Shape LOD segment a Late Loaded atom points to."""
    entry = jt.entry(ref.segment_id)
    if entry is None:
        raise ShapeDecodeError(f"shape segment {ref.segment_id} not in TOC")
    data, info = segment_data(jt, entry)
    if info.data_size is None:
        raise ShapeDecodeError("; ".join(info.problems))
    el = read_element(BinaryReader(data, jt.header.byte_order))
    if el is None:
        return DecodedLOD(None, "null", "empty shape segment")
    return decode_lod_element(el.body, el.type_id, jt.header.byte_order)


def best_shape_ref(refs: list[LateLoaded]) -> LateLoaded | None:
    """Most detailed shape segment: lowest segment type in 6..16 (Table 6, note 1)."""
    shape_refs = [x for x in refs if x.segment_type in SHAPE_SEGMENT_TYPES]
    return min(shape_refs, key=lambda x: x.segment_type) if shape_refs else None


def load_meshes(jt: JTFile, parts) -> dict[str, int]:
    """Decode every shape's mesh in place (ShapeRef.mesh, in metres).

    Returns counters: decoded, failed, skipped. Never raises for bad data.
    """
    cache: dict[GUID, Mesh | None] = {}
    stats = {"decoded": 0, "failed": 0, "skipped": 0}
    for part in parts:
        for shape in part.shapes:
            ref = best_shape_ref(shape.late_loaded)
            if ref is None:
                stats["skipped"] += 1
                continue
            if ref.segment_id not in cache:
                try:
                    res = decode_shape_segment(jt, ref)
                    if res.note:
                        log.info("shape %s: %s", ref.segment_id, res.note)
                    cache[ref.segment_id] = res.mesh
                except (JTFormatError, IndexError, ValueError) as exc:
                    log.warning("shape segment %s (part %s) not decoded: %s",
                                ref.segment_id, part.name, exc)
                    cache[ref.segment_id] = None
            local = cache[ref.segment_id]
            if local is None:
                stats["failed"] += 1
                continue
            s = shape.units_scale
            shape.mesh = Mesh(local.vertices * s, local.triangles,
                              None if local.normals is None else local.normals.copy())
            stats["decoded"] += 1
    return stats
