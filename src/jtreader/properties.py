"""Property Atom Elements, the Property Table, names and units.

Spec references (JT File Format Reference 10.6):
  5.5.1  Base Property Atom Data        -- U8 version, U32 state flags (Figure 71)
  5.5.2  String Property Atom           -- + U8 version, MbString value (Figure 72)
  5.5.3  Integer Property Atom          -- + U8 version, I32 value (Figure 73)
  5.5.4  Floating Point Property Atom   -- + U8 version, F32 value (Figure 74)
  5.5.5  JT Object Reference Atom       -- + U8 version, I32 object ID (Figure 75)
  5.5.6  Date Property Atom             -- + U8 version, 6 x I16 (Figure 76)
  5.5.7  Late Loaded Property Atom      -- + U8 version, GUID, I32 type, I32 payload, I32 reserved
  5.5.8  Vector4f Property Atom         -- + U8 version, 4 x F32 (Figure 78)
  5.6    Property Table                 -- Figures 79 and 80
  11.9.1.2  Hidden properties: a trailing "::" marks a key as visible
  11.9.3    JT_PROP_MEASUREMENT_UNITS (lowest node on a path wins; case may vary)
  11.9.5    JT_PROP_NAME
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from .binary import GUID, BinaryReader

log = logging.getLogger(__name__)

# Spec 11.9.3: valid JT_PROP_MEASUREMENT_UNITS values -> metres per unit.
UNIT_TO_METRES: dict[str, float] = {
    "micrometers": 1e-6,
    "millimeters": 1e-3,
    "centimeters": 1e-2,
    "decimeters": 1e-1,
    "meters": 1.0,
    "kilometers": 1e3,
    "mils": 25.4e-6,
    "inches": 0.0254,
    "feet": 0.3048,
    "yards": 0.9144,
    "miles": 1609.344,
}

UNITS_KEY = "JT_PROP_MEASUREMENT_UNITS"
NAME_KEY = "JT_PROP_NAME"


@dataclass(frozen=True)
class LateLoaded:
    """Value of a Late Loaded Property Atom (spec 5.5.7): a pointer to another segment."""

    segment_id: GUID
    segment_type: int
    payload_object_id: int


@dataclass(frozen=True)
class ObjectRef:
    """Value of a JT Object Reference Property Atom (spec 5.5.5)."""

    object_id: int


def _base_property_atom(r: BinaryReader) -> int:
    """Base Property Atom Data (Figure 71). Returns the state flags."""
    r.u8()          # version number
    return r.u32()  # state flags


def parse_string_atom(r: BinaryReader) -> str:
    _base_property_atom(r)
    r.u8()
    return r.mbstring()


def parse_integer_atom(r: BinaryReader) -> int:
    _base_property_atom(r)
    r.u8()
    return r.i32()


def parse_float_atom(r: BinaryReader) -> float:
    _base_property_atom(r)
    r.u8()
    return r.f32()


def parse_object_ref_atom(r: BinaryReader) -> ObjectRef:
    _base_property_atom(r)
    r.u8()
    return ObjectRef(r.i32())


def parse_date_atom(r: BinaryReader) -> str:
    _base_property_atom(r)
    r.u8()
    y, mo, d, h, mi, s = (r.i16() for _ in range(6))
    # Month is stored 0..11 (spec 5.5.6).
    return f"{y:04d}-{mo + 1:02d}-{d:02d} {h:02d}:{mi:02d}:{s:02d}"


def parse_late_loaded_atom(r: BinaryReader) -> LateLoaded:
    _base_property_atom(r)
    r.u8()
    seg_id = r.guid()
    seg_type = r.i32()
    payload = r.i32()
    # "I32: Reserved" (Figure 77) is absent in the UR5 file (JT 10.0): the
    # element ends right after Payload Object ID. Read it only if present.
    if r.remaining >= 4:
        r.i32()
    return LateLoaded(seg_id, seg_type, payload)


def parse_vector4f_atom(r: BinaryReader) -> tuple[float, float, float, float]:
    _base_property_atom(r)
    r.u8()
    return (r.f32(), r.f32(), r.f32(), r.f32())


def parse_base_atom(r: BinaryReader) -> None:
    _base_property_atom(r)
    return None


def parse_property_table(r: BinaryReader) -> dict[int, list[tuple[int, int]]]:
    """Property Table (spec 5.6, Figures 79/80): element ID -> [(key atom ID, value atom ID)]."""
    r.i16()  # version number
    count = r.i32()
    table: dict[int, list[tuple[int, int]]] = {}
    for _ in range(count):
        oid = r.i32()
        pairs: list[tuple[int, int]] = []
        while True:
            key = r.i32()
            if key == 0:          # Figure 80: a 0 key terminates the list
                break
            pairs.append((key, r.i32()))
        table.setdefault(oid, []).extend(pairs)
    return table


def clean_key(key: str) -> str:
    """Strip the visibility marker "::" (spec 11.9.1.2) so keys can be looked up."""
    return key[:-2] if key.endswith("::") else key


def get_prop(props: dict[str, object], key: str) -> object | None:
    """Look up a property ignoring the "::" visibility suffix."""
    if key in props:
        return props[key]
    return props.get(key + "::")


def units_scale(units: str | None) -> float | None:
    """Metres per model unit, or None if the unit string is unknown.

    Spec 11.9.3 note: values may appear with an upper-case first letter.
    """
    if not units:
        return None
    return UNIT_TO_METRES.get(units.strip().lower())


def clean_name(raw: str) -> str:
    """Display name from a JT_PROP_NAME value.

    Tecnomatix/JT DM names look like ``"BASE.asm;0;0:"`` -- the part after the
    first ';' is a revision/instance suffix, not part of the name.
    """
    return raw.split(";", 1)[0].strip()


# --------------------------------------------------------------------------
# Meta Data Segment (spec 8) and Info Segment (spec 9)
# --------------------------------------------------------------------------
PROPERTY_PROXY_TYPE = GUID(0xCE357247, 0x38FB, 0x11D1, bytes((0xA5, 0x06, 0x00, 0x60, 0x97, 0xBD, 0xC6, 0xE1)))
INFO_ELEMENT_TYPE = GUID(0x84C2112A, 0x0001, 0x11E7, bytes((0x80, 0x00, 0xA4, 0x24, 0x9A, 0x27, 0x47, 0x70)))
STRING_ATOM_TYPE = GUID(0x10DD106E, 0x2AC8, 0x11D1, bytes((0x9B, 0x6B, 0x00, 0x80, 0xC7, 0xBB, 0x59, 0x97)))


def parse_property_proxy(r: BinaryReader) -> dict[str, object]:
    """Property Proxy Meta Data Element body (spec 8.2, Figure 101, Table 50)."""
    r.u8()  # version number
    out: dict[str, object] = {}
    while r.remaining >= 4:
        key = r.mbstring()
        if not key:                 # empty key ends the list
            break
        vtype = r.u8()
        if vtype == 1:
            out[key] = r.mbstring()
        elif vtype == 2:
            out[key] = r.i32()
        elif vtype == 3:
            out[key] = r.f32()
        elif vtype == 4:            # Date Property Value (Figure 102)
            y, mo, d, h, mi, s = (r.i16() for _ in range(6))
            out[key] = f"{y:04d}-{mo + 1:02d}-{d:02d} {h:02d}:{mi:02d}:{s:02d}"
        else:                       # 0 = unknown: no value written
            out[key] = None
    return out


def parse_meta_data_segment(data: bytes, byte_order: int) -> dict[str, object]:
    """Properties from a Meta Data segment's Property Proxy elements (spec 8.2).

    Other Meta Data element types (e.g. PMI Manager, spec 8.3) are skipped.
    """
    from .segments import read_element_list  # local import: segments imports file only

    out: dict[str, object] = {}
    for el in read_element_list(BinaryReader(data, byte_order)):
        if el.type_id == PROPERTY_PROXY_TYPE:
            out.update(parse_property_proxy(BinaryReader(el.body, byte_order)))
        else:
            log.debug("meta data element type %s skipped", el.type_id)
    return out


def parse_info_segment(data: bytes, byte_order: int) -> dict[str, str]:
    """Authoring info strings from an Info Segment (spec 9).

    Spec 9 Figure 130 defines an Info Segment Data Element (U8 version, then
    MbString key/value pairs until an empty key). The UR5 file (JT 10.0)
    instead stores String Property Atom elements (5.5.2) in key, value,
    key, value order; both forms are accepted.
    """
    from .segments import read_element_list

    out: dict[str, str] = {}
    pending_key: str | None = None
    for el in read_element_list(BinaryReader(data, byte_order)):
        r = BinaryReader(el.body, byte_order)
        if el.type_id == INFO_ELEMENT_TYPE:
            r.u8()
            while r.remaining >= 4:
                key = r.mbstring()
                if not key:
                    break
                out[key] = r.mbstring()
        elif el.type_id == STRING_ATOM_TYPE:
            s = parse_string_atom(r)
            if pending_key is None:
                pending_key = s
            else:
                out[pending_key] = s
                pending_key = None
        else:
            log.debug("info segment element type %s skipped", el.type_id)
    return out
