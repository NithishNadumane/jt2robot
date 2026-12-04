"""Logical Scene Graph (LSG) segment: elements, property table, assembly tree.

Spec references (JT File Format Reference 10.6):
  4.1.3   Logical Element Header (Figure 17), Element Header (Figure 18)
  5.1     LSG Segment layout (Figure 20)
  5.3.x   Node Elements (Figures 21-45)
  5.4.x   Attribute Elements (see attributes.py)
  5.5.x   Property Atom Elements, 5.6 Property Table (see properties.py)
  11.8    Scene graph construction (Meta Data Node = assembly, Part Node = part)
  Annex A Object Type Identifiers

Layout verified on the UR5 sample (JT 10.0):
  * Element Length counts every byte after the length field itself
    (Object Type ID + Base Type + Object ID + object data).
  * The End-Of-Elements marker is a Logical Element Header whose Object
    Type ID is all 0xFF and whose length is 16 (GUID only).
  * The segment holds two element lists, each ended by End-Of-Elements:
    first the graph elements (nodes + attributes), then the property
    atoms; the Property Table follows the second marker.

Robustness (CLAUDE.md rule 3): each element is decoded from its own byte
slice, so a decode error or an unknown Object Type ID only loses that one
element; it is logged and skipped using the Element Length.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import attributes as attr
from . import properties as props
from .binary import GUID, BinaryReader, JTFormatError
from .file import JTFile
from .model import Node, Part, ShapeRef
from .segments import read_element, segment_data

log = logging.getLogger(__name__)



def _g(d1: int, d2: int, d3: int, *d4: int) -> GUID:
    return GUID(d1, d2, d3, bytes(d4))


_JT = (0x9B, 0x6B, 0x00, 0x80, 0xC7, 0xBB, 0x59, 0x97)
_MD = (0xA5, 0x06, 0x00, 0x60, 0x97, 0xBD, 0xC6, 0xE1)

# Annex A, Table A.1 -- types stored within the LSG segment.
OBJECT_TYPES: dict[GUID, str] = {
    _g(0x10DD1035, 0x2AC8, 0x11D1, *_JT): "BaseNode",
    _g(0x10DD101B, 0x2AC8, 0x11D1, *_JT): "Group",
    _g(0x10DD102A, 0x2AC8, 0x11D1, *_JT): "Instance",
    _g(0x10DD102C, 0x2AC8, 0x11D1, *_JT): "LOD",
    _g(0xCE357245, 0x38FB, 0x11D1, *_MD): "MetaData",
    _g(0xD239E7B6, 0xDD77, 0x4289, 0xA0, 0x7D, 0xB0, 0xEE, 0x79, 0xF7, 0x94, 0x94): "NullShape",
    _g(0xCE357244, 0x38FB, 0x11D1, *_MD): "Part",
    _g(0x10DD103E, 0x2AC8, 0x11D1, *_JT): "Partition",
    _g(0x10DD104C, 0x2AC8, 0x11D1, *_JT): "RangeLOD",
    _g(0x10DD10F3, 0x2AC8, 0x11D1, *_JT): "Switch",
    _g(0x10DD1059, 0x2AC8, 0x11D1, *_JT): "BaseShape",
    _g(0x98134716, 0x0010, 0x0818, 0x19, 0x98, 0x08, 0x00, 0x09, 0x83, 0x5D, 0x5A): "PointSetShape",
    _g(0x10DD1048, 0x2AC8, 0x11D1, *_JT): "PolygonSetShape",
    _g(0x10DD1046, 0x2AC8, 0x11D1, *_JT): "PolylineSetShape",
    _g(0xE40373C1, 0x1AD9, 0x11D3, 0x9D, 0xAF, 0x00, 0xA0, 0xC9, 0xC7, 0xDD, 0xC2): "PrimitiveSetShape",
    _g(0x10DD1077, 0x2AC8, 0x11D1, *_JT): "TriStripSetShape",
    _g(0x10DD107F, 0x2AC8, 0x11D1, *_JT): "VertexShape",
    # attributes
    _g(0x10DD1001, 0x2AC8, 0x11D1, *_JT): "BaseAttribute",
    _g(0x10DD1014, 0x2AC8, 0x11D1, *_JT): "DrawStyleAttribute",
    _g(0x10DD1083, 0x2AC8, 0x11D1, *_JT): "GeometricTransformAttribute",
    _g(0x10DD1028, 0x2AC8, 0x11D1, *_JT): "InfiniteLightAttribute",
    _g(0x10DD1096, 0x2AC8, 0x11D1, *_JT): "LightSetAttribute",
    _g(0x10DD10C4, 0x2AC8, 0x11D1, *_JT): "LinestyleAttribute",
    _g(0x10DD1030, 0x2AC8, 0x11D1, *_JT): "MaterialAttribute",
    _g(0x10DD1045, 0x2AC8, 0x11D1, *_JT): "PointLightAttribute",
    _g(0x8D57C010, 0xE5CB, 0x11D4, 0x84, 0x0E, 0x00, 0xA0, 0xD2, 0x18, 0x2F, 0x9D): "PointstyleAttribute",
    _g(0x10DD1073, 0x2AC8, 0x11D1, *_JT): "TextureImageAttribute",
    _g(0xAA1B831D, 0x6E47, 0x4FEE, 0xA8, 0x65, 0xCD, 0x7E, 0x1F, 0x2F, 0x39, 0xDC): "TextureCoordGenAttribute",
    _g(0x10DD1106, 0x2AC8, 0x11D1, *_JT): "PaletteMapAttribute",
    # property atoms
    _g(0x10DD104B, 0x2AC8, 0x11D1, *_JT): "BasePropertyAtom",
    _g(0xCE357246, 0x38FB, 0x11D1, *_MD): "DatePropertyAtom",
    _g(0x10DD102B, 0x2AC8, 0x11D1, *_JT): "IntegerPropertyAtom",
    _g(0x10DD1019, 0x2AC8, 0x11D1, *_JT): "FloatPropertyAtom",
    _g(0xE0B05BE5, 0xFBBD, 0x11D1, 0xA3, 0xA7, 0x00, 0xAA, 0x00, 0xD1, 0x09, 0x54): "LateLoadedPropertyAtom",
    _g(0x10DD1004, 0x2AC8, 0x11D1, *_JT): "ObjectRefPropertyAtom",
    _g(0x10DD106E, 0x2AC8, 0x11D1, *_JT): "StringPropertyAtom",
    _g(0x2E7DB4BE, 0xC71A, 0x4B18, 0x9D, 0x07, 0xC7, 0x22, 0x7E, 0x9F, 0xEF, 0x76): "Vector4fPropertyAtom",
}

SHAPE_KINDS = frozenset({"BaseShape", "VertexShape", "TriStripSetShape", "PolygonSetShape",
                         "PolylineSetShape", "PointSetShape", "NullShape", "PrimitiveSetShape"})
GROUP_KINDS = frozenset({"Group", "Partition", "MetaData", "Part", "LOD", "RangeLOD", "Switch"})


# --------------------------------------------------------------------------
# Node element decoders. Each reads from just after the Object ID.
# --------------------------------------------------------------------------
def _base_node(r: BinaryReader) -> dict:
    """Base Node Data (5.3.2, Figure 22)."""
    r.u8()
    flags = r.u32()
    n = r.i32()
    if n < 0 or n * 4 > r.remaining:
        raise JTFormatError(f"bad attribute count {n}")
    return {"flags": flags, "attributes": [r.i32() for _ in range(n)], "children": []}


def _group(r: BinaryReader) -> dict:
    """Group Node Data (5.3.4, Figure 26)."""
    d = _base_node(r)
    r.u8()
    n = r.i32()
    if n < 0 or n * 4 > r.remaining:
        raise JTFormatError(f"bad child count {n}")
    d["children"] = [r.i32() for _ in range(n)]
    return d


def _count_ranges(r: BinaryReader) -> None:
    for _ in range(3):  # vertex, node, polygon count ranges: I32 min, I32 max
        r.i32(); r.i32()


def _partition(r: BinaryReader) -> dict:
    """Partition Node Element (5.3.3, Figure 23).

    Figure 23 shows no version number after Group Node Data, but the UR5
    file (JT 10.0) has a U8 there (value 1): with it the element is consumed
    exactly (157/157 bytes) and File Name / BBox decode correctly.
    """
    d = _group(r)
    r.u8()  # version number (see docstring)
    d["partition_flags"] = r.i32()
    d["file_name"] = r.mbstring()
    d["bbox"] = r.bbox_f32()
    r.f32()  # area
    _count_ranges(r)
    return d


def _instance(r: BinaryReader) -> dict:
    """Instance Node Element (5.3.5, Figure 27)."""
    d = _base_node(r)
    r.u8()
    d["children"] = [r.i32()]
    return d


def _meta_data(r: BinaryReader) -> dict:
    """Meta Data Node Data (5.3.7, Figure 30)."""
    d = _group(r)
    r.u8()
    return d


def _part(r: BinaryReader) -> dict:
    """Part Node Element (5.3.6, Figure 28)."""
    d = _meta_data(r)
    r.u8()
    r.i32()  # empty field
    return d


def _lod(r: BinaryReader) -> dict:
    """LOD Node Data (5.3.8, Figure 32)."""
    d = _group(r)
    r.u8()
    return d


def _range_lod(r: BinaryReader) -> dict:
    """Range LOD Node Element (5.3.9, Figure 33)."""
    d = _lod(r)
    r.u8()
    d["range_limits"] = r.vec_f32().tolist()
    d["centre"] = r.coord_f32()
    return d


def _switch(r: BinaryReader) -> dict:
    """Switch Node Element (5.3.10, Figure 34)."""
    d = _group(r)
    r.u8()
    d["selected"] = r.i32()  # stored as U32; -1 means "none" so read signed
    return d


def _base_shape(r: BinaryReader) -> dict:
    """Base Shape Data (5.3.11, Figure 36)."""
    d = _base_node(r)
    r.u8()
    d["bbox"] = r.bbox_f32()
    r.f32()  # area
    _count_ranges(r)
    d["size"] = r.u32()
    d["compression_level"] = r.f32()
    return d


def _vertex_shape(r: BinaryReader) -> dict:
    """Vertex Shape Data (5.3.12, Figure 39); also Tri-Strip and Polygon Set (5.3.13/16)."""
    d = _base_shape(r)
    r.u8()
    d["vertex_binding"] = r.u64()
    return d


NODE_DECODERS: dict[str, Callable[[BinaryReader], dict]] = {
    "BaseNode": _base_node,
    "Group": _group,
    "Partition": _partition,
    "Instance": _instance,
    "MetaData": _meta_data,
    "Part": _part,
    "LOD": _lod,
    "RangeLOD": _range_lod,
    "Switch": _switch,
    "BaseShape": _base_shape,
    "NullShape": _base_shape,          # + U8 version (5.3.17); trailing bytes skipped
    "PrimitiveSetShape": _base_shape,  # remaining fields not needed (5.3.18)
    "VertexShape": _vertex_shape,
    "TriStripSetShape": _vertex_shape,
    "PolygonSetShape": _vertex_shape,
    "PolylineSetShape": _vertex_shape,
    "PointSetShape": _vertex_shape,
}

ATOM_DECODERS: dict[str, Callable[[BinaryReader], object]] = {
    "BasePropertyAtom": props.parse_base_atom,
    "StringPropertyAtom": props.parse_string_atom,
    "IntegerPropertyAtom": props.parse_integer_atom,
    "FloatPropertyAtom": props.parse_float_atom,
    "ObjectRefPropertyAtom": props.parse_object_ref_atom,
    "DatePropertyAtom": props.parse_date_atom,
    "LateLoadedPropertyAtom": props.parse_late_loaded_atom,
    "Vector4fPropertyAtom": props.parse_vector4f_atom,
}


@dataclass
class Element:
    """One decoded LSG element."""

    object_id: int
    type_id: GUID
    base_type: int
    kind: str                       # name from OBJECT_TYPES or "Unknown"
    offset: int                     # offset of the Element Length field in the segment data
    data: dict = field(default_factory=dict)   # decoded fields (nodes)
    value: object = None            # decoded value (property atoms, attributes)


@dataclass
class LSG:
    elements: dict[int, Element] = field(default_factory=dict)
    order: list[int] = field(default_factory=list)          # graph element IDs in file order
    property_table: dict[int, list[tuple[int, int]]] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    def properties_of(self, oid: int) -> dict[str, object]:
        """Key/value properties of an element (spec 5.6), keys as stored."""
        out: dict[str, object] = {}
        for k, v in self.property_table.get(oid, []):
            ke, ve = self.elements.get(k), self.elements.get(v)
            if ke is None or ve is None:
                continue
            out[str(ke.value)] = ve.value
        return out


def _decode(kind: str, body: memoryview, byte_order: int, el: Element) -> None:
    r = BinaryReader(body, byte_order)
    if kind in NODE_DECODERS:
        el.data = NODE_DECODERS[kind](r)
        if r.remaining:
            # Newer local versions may append fields (spec 11.6): skipped via Element Length.
            log.debug("%s element %d: %d trailing bytes not decoded", kind, el.object_id, r.remaining)
    elif kind in ATOM_DECODERS:
        el.value = ATOM_DECODERS[kind](r)
    elif kind == "GeometricTransformAttribute":
        el.value = attr.parse_geometric_transform(r)
    elif kind == "MaterialAttribute":
        el.value = attr.parse_material(r)
    elif kind.endswith("Attribute"):
        el.value = attr.parse_base_attribute(r)
    # else: unknown kind, nothing to decode


def parse_lsg_data(data: bytes, byte_order: int) -> LSG:
    """Decode the (already decompressed) element data of an LSG segment."""
    lsg = LSG()
    r = BinaryReader(data, byte_order)
    lists_done = 0
    unknown: dict[str, int] = {}
    while lists_done < 2:
        if r.remaining < 20:
            lsg.problems.append("LSG data ended before the second End-Of-Elements marker")
            break
        try:
            raw = read_element(r)
        except JTFormatError as exc:
            lsg.problems.append(f"{exc}; stopping")
            log.warning("LSG: %s; stopping", exc)
            break
        if raw is None:
            lists_done += 1
            continue
        kind = OBJECT_TYPES.get(raw.type_id, "Unknown")
        el = Element(raw.object_id, raw.type_id, raw.base_type, kind, raw.offset)
        if kind == "Unknown":
            unknown[str(raw.type_id)] = unknown.get(str(raw.type_id), 0) + 1
        else:
            try:
                _decode(kind, raw.body, byte_order, el)
            except JTFormatError as exc:
                msg = f"{kind} element {raw.object_id} at offset {raw.offset}: {exc}; skipped"
                log.warning(msg)
                lsg.problems.append(msg)
        if raw.object_id in lsg.elements:
            lsg.problems.append(f"duplicate object ID {raw.object_id}")
        lsg.elements[raw.object_id] = el
        if lists_done == 0:
            lsg.order.append(raw.object_id)

    for t, n in unknown.items():
        log.info("LSG: %d element(s) with unknown Object Type ID %s skipped", n, t)
    if lists_done == 2:
        try:
            lsg.property_table = props.parse_property_table(r)
        except JTFormatError as exc:
            lsg.problems.append(f"property table unreadable: {exc}")
            log.warning("LSG property table unreadable: %s", exc)
    return lsg


def parse_lsg(jt: JTFile) -> LSG:
    """Find, decompress and decode the file's LSG segment."""
    entry = jt.lsg_entry
    if entry is None:
        raise JTFormatError("file has no LSG segment")
    if jt.header.major < 10:
        log.warning("JT %s: LSG element layouts are decoded per the 10.6 reference; "
                    "fields may differ for older versions", jt.header.version)
    data, info = segment_data(jt, entry)
    if info.data_size is None:
        raise JTFormatError("LSG segment could not be decompressed: " + "; ".join(info.problems))
    return parse_lsg_data(data, jt.header.byte_order)


# --------------------------------------------------------------------------
# Tree building
# --------------------------------------------------------------------------
@dataclass
class _State:
    world: np.ndarray        # model units, column-vector convention
    units: str | None
    scale: float             # metres per model unit
    material: attr.Material | None
    part: Part | None
    path: str
    name_hint: str | None = None     # name of the Instance node that points here


def _to_metres(m: np.ndarray, scale: float) -> np.ndarray:
    out = m.copy()
    out[:3, 3] *= scale
    return out


class TreeBuilder:
    """Walks the LSG from the root and produces the Node tree and placed Parts."""

    def __init__(self, lsg: LSG, default_units: str | None = None,
                 meta_loader: Callable[[props.LateLoaded], dict[str, object]] | None = None) -> None:
        self.lsg = lsg
        self.parts: list[Part] = []
        self.units_seen: set[str] = set()
        self.root_units: str | None = None
        self.default_units = default_units
        self.meta_loader = meta_loader

    def node_properties(self, oid: int) -> dict[str, object]:
        """LSG properties (5.6) plus late-loaded Meta Data segment properties (8.2)."""
        p = self.lsg.properties_of(oid)
        if self.meta_loader is not None:
            for key, v in list(p.items()):
                if isinstance(v, props.LateLoaded) and v.segment_type == 4:
                    for mk, mv in self.meta_loader(v).items():
                        p.setdefault(mk, mv)   # LSG values win over meta data
        return p

    def name_of(self, oid: int, p: dict[str, object], hint: str | None) -> str:
        """JT_PROP_NAME (11.9.5), else the referring Instance's name, else meta data Name."""
        raw = props.get_prop(p, props.NAME_KEY)
        if isinstance(raw, str) and raw.strip():
            return props.clean_name(raw)
        if hint:
            return hint
        raw = props.get_prop(p, "Name")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        el = self.lsg.elements.get(oid)
        return f"<{el.kind if el else 'missing'} {oid}>"

    def build(self) -> Node | None:
        root_id = next((o for o in self.lsg.order if self.lsg.elements[o].kind == "Partition"), None)
        if root_id is None:
            root_id = next((o for o in self.lsg.order if self.lsg.elements[o].kind in GROUP_KINDS), None)
            if root_id is None:
                return None
            log.warning("LSG does not start with a Partition node; using %d as root", root_id)
        units = self.default_units
        scale = props.units_scale(units) or 1.0
        return self._visit(root_id, _State(np.eye(4), units, scale, None, None, ""), frozenset())

    def _visit(self, oid: int, st: _State, ancestors: frozenset[int]) -> Node | None:
        el = self.lsg.elements.get(oid)
        if el is None:
            log.warning("LSG reference to missing object %d", oid)
            return None
        if oid in ancestors:
            log.warning("LSG cycle at object %d; not followed", oid)
            return None
        p = self.node_properties(oid)
        name = self.name_of(oid, p, st.name_hint)

        # Units (11.9.3): the lowest definition along the path wins.
        u = props.get_prop(p, props.UNITS_KEY)
        units, scale = st.units, st.scale
        if isinstance(u, str):
            s = props.units_scale(u)
            if s is None:
                log.warning("unknown unit %r on node %d; keeping %s", u, oid, units)
            else:
                units, scale = u.strip().lower(), s
                self.units_seen.add(units)
                if self.root_units is None:
                    self.root_units = units

        # Attributes: transforms multiply in order (5.4.7), material replaces (5.4.1).
        local = np.eye(4)
        material = st.material
        for aid in el.data.get("attributes", []):
            a = self.lsg.elements.get(aid)
            if a is None:
                continue
            if a.kind == "GeometricTransformAttribute" and isinstance(a.value, np.ndarray):
                local = local @ a.value
            elif a.kind == "MaterialAttribute" and isinstance(a.value, attr.Material):
                material = a.value
        world = st.world @ local

        node = Node(name=name, kind=el.kind, object_id=oid, properties=p, material=material,
                    local_transform=_to_metres(local, scale), world_transform=_to_metres(world, scale))
        # Paths use assembly/part names only; an Instance hands its name to its child.
        path = f"{st.path}/{name}" if el.kind in ("Partition", "MetaData", "Part") else st.path
        node.path = path
        if el.data.get("flags", 0) & 0x1:  # Table 10: Ignore Flag -> prune subtree
            return node
        part = st.part
        if el.kind == "Part":
            part = Part(name=name, path=path, object_id=oid, world_transform=_to_metres(world, scale),
                        units=units, material=material,
                        late_loaded=[v for v in p.values() if isinstance(v, props.LateLoaded)])
            self.parts.append(part)

        if el.kind in SHAPE_KINDS:
            if part is None:  # shape outside any Part node: give it its own part
                part = Part(name=name, path=path, object_id=oid, world_transform=_to_metres(world, scale),
                            units=units, material=material)
                self.parts.append(part)
            part.shapes.append(ShapeRef(
                object_id=oid, kind=el.kind, world_transform=_to_metres(world, scale),
                units_scale=scale, bbox=el.data.get("bbox"),
                late_loaded=[v for v in p.values() if isinstance(v, props.LateLoaded)]))
            if part.material is None:
                part.material = material

        children = list(el.data.get("children", []))
        if el.kind in ("LOD", "RangeLOD") and len(children) > 1:
            # Alternatives: follow only the first (most detailed) representation.
            node.lod_alternatives = len(children)
            children = children[:1]
        elif el.kind == "Switch":
            sel = el.data.get("selected", -1)
            children = [children[sel]] if 0 <= sel < len(children) else []

        hint = name if el.kind == "Instance" else None
        child_state = _State(world, units, scale, material, part, path, hint)
        for cid in children:
            c = self._visit(cid, child_state, ancestors | {oid})
            if c is not None:
                node.children.append(c)
        return node


def build_tree(lsg: LSG, meta_loader: Callable[[props.LateLoaded], dict[str, object]] | None = None
               ) -> tuple[Node | None, list[Part], str | None]:
    """Return (root node, placed parts, units of the top-most unit definition)."""
    b = TreeBuilder(lsg, meta_loader=meta_loader)
    root = b.build()
    if len(b.units_seen) > 1:
        log.warning("file mixes units %s; each subtree is scaled by its own unit", sorted(b.units_seen))
    if not b.units_seen:
        log.warning("no %s property found; assuming metres", props.UNITS_KEY)
    return root, b.parts, b.root_units


def meta_data_loader(jt: JTFile) -> Callable[[props.LateLoaded], dict[str, object]]:
    """Return a cached loader for Meta Data segments referenced by Late Loaded atoms."""
    cache: dict[GUID, dict[str, object]] = {}

    def load(ref: props.LateLoaded) -> dict[str, object]:
        if ref.segment_id not in cache:
            entry = jt.entry(ref.segment_id)
            out: dict[str, object] = {}
            if entry is None:
                log.warning("meta data segment %s not in TOC", ref.segment_id)
            else:
                data, info = segment_data(jt, entry)
                if info.data_size is not None:
                    try:
                        out = props.parse_meta_data_segment(data, jt.header.byte_order)
                    except JTFormatError as exc:
                        log.warning("meta data segment %s unreadable: %s", ref.segment_id, exc)
            cache[ref.segment_id] = out
        return cache[ref.segment_id]

    return load
