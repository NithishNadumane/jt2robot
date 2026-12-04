"""jtreader: pure-Python reader for JT (ISO 14306) files.

>>> model = read_jt("samples/ur5/UR5.cojt")
>>> model.version
'10.0'
"""

from __future__ import annotations

import logging
from pathlib import Path

from . import cojt_kinematics as kinem
from .binary import JTFormatError
from .containers import ContainerError, open_source
from .file import JTFile
from .lsg import build_tree, meta_data_loader, parse_lsg
from .model import JTModel, Mesh, Node, Part, ShapeRef
from .properties import parse_info_segment, units_scale
from .segments import BREP_SEGMENT_TYPES, list_segments, segment_data, segment_type_name
from .shapes import load_meshes

__all__ = ["read_jt", "JTModel", "Node", "Part", "Mesh", "ShapeRef", "JTFormatError",
           "ContainerError", "NoTessellationError"]


class NoTessellationError(JTFormatError):
    """The file holds only precise (B-rep) geometry, no triangles (CLAUDE.md rule 4)."""


__version__ = "0.1.0"

log = logging.getLogger(__name__)


def _info_properties(jt: JTFile) -> dict[str, object]:
    """Authoring strings from the Info Segment(s) (spec 9)."""
    out: dict[str, object] = {}
    for e in jt.toc:
        if e.segment_type == 31:
            data, info = segment_data(jt, e)
            if info.data_size is not None:
                try:
                    out.update(parse_info_segment(data, jt.header.byte_order))
                except JTFormatError as exc:
                    log.warning("info segment unreadable: %s", exc)
    return out


def read_jt(path: str | Path, meshes: bool = True) -> JTModel:
    """Read a .jt file, a .cojt folder or a .zip and return a :class:`JTModel`.

    Fills: header/segments, assembly tree, part placements (metres), units,
    metadata, kinematics (.cojt side files and Tecnomatix JT properties) and,
    unless ``meshes`` is False, every part's triangle meshes.

    Raises NoTessellationError when the file has B-rep data but no triangles.
    """
    src = open_source(path)
    jt = JTFile.from_bytes(src.jt_bytes, name=src.jt_name)
    model = JTModel(source=src.origin, file=jt)
    model.segments = list_segments(jt)

    lsg = parse_lsg(jt)
    root, parts, units = build_tree(lsg, meta_loader=meta_data_loader(jt))
    model.root, model.parts, model.units = root, parts, units
    if root is not None:
        # Root partition plus its first child (the top assembly) carry the model metadata.
        model.properties.update(root.properties)
        if root.children:
            model.properties.update(root.children[0].properties)
    model.properties.update(_info_properties(jt))

    side = kinem.parse_kinematics(src.side_files)
    in_jt = kinem.from_jt_tree(root, units_scale(units) or 1.0) if root is not None else None
    kin = kinem.merge(side, in_jt)
    if kin is not None:
        kinem.attach_parts(kin, parts)
        kinem.assign_controller_names(kin)
    model.kinematics = kin

    if meshes:
        stats = load_meshes(jt, parts)
        model.properties["_mesh_stats"] = stats
        n_tris = sum(len(m.triangles) for p in parts for m in p.meshes)
        if n_tris == 0:
            brep = sorted({segment_type_name(s.header.segment_type) for s in model.segments
                           if s.header.segment_type in BREP_SEGMENT_TYPES})
            if brep:
                raise NoTessellationError(
                    f"{src.jt_name} contains no triangle (tessellated) geometry, only precise "
                    f"B-rep data ({', '.join(brep)}). jtreader cannot tessellate B-rep. "
                    "Re-export the JT file with tessellation (LODs / triangle meshes) turned on.")
            log.warning("file contains no triangle geometry")
    return model
