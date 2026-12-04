"""Helpers to build synthetic LSG / meta data element bytes (little-endian)."""

from __future__ import annotations

import struct

from jtreader.binary import GUID
from jtreader.lsg import OBJECT_TYPES
from jtreader.segments import END_OF_ELEMENTS

TYPE_BY_NAME = {v: k for k, v in OBJECT_TYPES.items()}


def guid_bytes(g: GUID) -> bytes:
    return struct.pack("<IHH", g.d1, g.d2, g.d3) + g.d4


def element(kind: str | GUID, oid: int, body: bytes, base_type: int = 0) -> bytes:
    g = TYPE_BY_NAME[kind] if isinstance(kind, str) else kind
    payload = guid_bytes(g) + bytes([base_type]) + struct.pack("<i", oid) + body
    return struct.pack("<i", len(payload)) + payload


def eoe() -> bytes:
    return struct.pack("<i", 16) + guid_bytes(END_OF_ELEMENTS)


def mb(s: str) -> bytes:
    return struct.pack("<i", len(s)) + s.encode("utf-16-le")


def base_node(attrs: list[int] = (), flags: int = 0) -> bytes:
    return b"\x01" + struct.pack("<Ii", flags, len(attrs)) + b"".join(struct.pack("<i", a) for a in attrs)


def group(children: list[int], attrs: list[int] = ()) -> bytes:
    return base_node(attrs) + b"\x01" + struct.pack("<i", len(children)) + b"".join(
        struct.pack("<i", c) for c in children)


def partition(children: list[int]) -> bytes:
    # Group Node Data, U8 version (seen in real files), flags, file name, bbox, area, 3 ranges
    return (group(children) + b"\x01" + struct.pack("<i", 1) + mb("x.jt")
            + struct.pack("<6f", 0, 0, 0, 1, 1, 1) + struct.pack("<f", 0) + struct.pack("<6i", 0, 0, 0, 0, 0, 0))


def metadata(children: list[int], attrs: list[int] = ()) -> bytes:
    return group(children, attrs) + b"\x01"


def part(children: list[int], attrs: list[int] = ()) -> bytes:
    return metadata(children, attrs) + b"\x01" + struct.pack("<i", 0)


def instance(child: int, attrs: list[int] = ()) -> bytes:
    return base_node(attrs) + b"\x01" + struct.pack("<i", child)


def tristrip_shape(bbox=(0, 0, 0, 1, 1, 1)) -> bytes:
    return (base_node() + b"\x01" + struct.pack("<6f", *bbox) + struct.pack("<f", 0)
            + struct.pack("<6i", 0, 0, 0, 0, 0, 0) + struct.pack("<If", 0, 0) + b"\x01" + struct.pack("<Q", 1))


def transform(translation=(0, 0, 0), rot_z90: bool = False) -> bytes:
    """Geometric Transform Attribute (5.4.7) in the stored row-vector layout."""
    m = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [*translation, 1]]
    if rot_z90:  # row-vector convention: p' = p A, so x -> y uses row 0 = (0, 1, 0)
        m[0][:3] = [0, 1, 0]
        m[1][:3] = [-1, 0, 0]
    flat = [v for row in m for v in row]
    ident = [1 if i % 5 == 0 else 0 for i in range(16)]
    mask, vals = 0, b""
    for i in range(16):
        if flat[i] != ident[i]:
            mask |= 0x8000 >> i
            vals += struct.pack("<d", flat[i])
    return b"\x01\x08" + struct.pack("<II", 0, 0) + b"\x01" + struct.pack("<H", mask) + vals


def string_atom(s: str) -> bytes:
    return b"\x01" + struct.pack("<I", 0x40000000) + b"\x01" + mb(s)


def int_atom(v: int) -> bytes:
    return b"\x01" + struct.pack("<I", 0x40000000) + b"\x01" + struct.pack("<i", v)


def property_table(table: dict[int, list[tuple[int, int]]]) -> bytes:
    out = struct.pack("<hi", 1, len(table))
    for oid, pairs in table.items():
        out += struct.pack("<i", oid)
        for k, v in pairs:
            out += struct.pack("<ii", k, v)
        out += struct.pack("<i", 0)
    return out
