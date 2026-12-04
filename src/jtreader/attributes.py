"""Attribute Elements: geometric transforms and materials.

Spec references (JT File Format Reference 10.6):
  5.4    Base Attribute Data          -- I8 version; V1 fields: U8 state flags,
                                         U32 field inhibit, U32 field final (Figures 47/48);
                                         V2 fields: U32 palette index (Figure 49)
  5.4.1  Material Attribute Element   -- Figure 50, Tables 16-18
  5.4.7  Geometric Transform Element  -- Figure 62, Table 39

Matrix convention
-----------------
Spec 5.4.7: points are row vectors and transforms accumulate as ``p' = p A M``
(A = this attribute, M = inherited). The stored matrix therefore has its
translation in the last row. This module returns matrices in the usual
column-vector convention (translation in the last column), i.e. the
transpose of what is stored, so that ``world = parent_world @ local``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .binary import BinaryReader


@dataclass
class BaseAttribute:
    version: int
    state_flags: int
    field_inhibit: int
    field_final: int


@dataclass
class Material:
    ambient: tuple[float, float, float, float]
    diffuse: tuple[float, float, float, float]
    specular: tuple[float, float, float, float]
    emission: tuple[float, float, float, float]
    shininess: float
    reflectivity: float
    bumpiness: float
    data_flags: int


def parse_base_attribute(r: BinaryReader) -> BaseAttribute:
    """Base Attribute Data Fields V1 (Figures 47 and 48)."""
    version = r.u8()
    return BaseAttribute(version, r.u8(), r.u32(), r.u32())


def _read_v2_fields(r: BinaryReader, base: BaseAttribute) -> None:
    """Base Attribute Data Fields V2 (Figure 49): only present when version == 2."""
    if base.version >= 2:
        r.u32()  # palette index


def parse_geometric_transform(r: BinaryReader) -> np.ndarray:
    """Geometric Transform Attribute Element (spec 5.4.7, Figure 62).

    Returns a 4x4 float64 matrix in column-vector convention (see module doc).
    """
    base = parse_base_attribute(r)
    r.u8()                       # I8 version number
    mask = r.u16()               # U16 stored values mask
    stored = np.eye(4).reshape(16)
    # Bit15 -> element [0][0], Bit14 -> [0][1], ..., Bit0 -> [3][3] (row-major).
    for i in range(16):
        if mask & 0x8000:
            stored[i] = r.f64()
        mask = (mask << 1) & 0xFFFF
    _read_v2_fields(r, base)
    return stored.reshape(4, 4).T.copy()


def _rgba(r: BinaryReader) -> tuple[float, float, float, float]:
    return (r.f32(), r.f32(), r.f32(), r.f32())


def parse_material(r: BinaryReader) -> Material:
    """Material Attribute Element (spec 5.4.1, Figure 50)."""
    base = parse_base_attribute(r)
    r.u8()                       # I8 version number (Table 17: 1)
    flags = r.u16()
    amb, dif, spe, emi = _rgba(r), _rgba(r), _rgba(r), _rgba(r)
    mat = Material(amb, dif, spe, emi, r.f32(), r.f32(), r.f32(), flags)
    _read_v2_fields(r, base)
    return mat
