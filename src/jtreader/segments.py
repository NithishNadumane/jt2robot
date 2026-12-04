"""Data Segments: segment header, segment types, whole-segment decompression.

Spec references (JT File Format Reference 10.6):
  4.1.3  Data Segment            -- Figure 14 (Segment Header + Data)
         Segment Header          -- Figure 15 (GUID ID, I32 Type, I32 Length)
         Table 6 Segment Types   -- which types support whole-segment compression
         Logical Element Header Compressed -- Figure 19, Tables 8 and 9
  10.4   LZMA compression        -- payload is an XZ-utils (liblzma) stream

Compression algorithm values
----------------------------
Table 9 (v10): 1 = no compression, 3 = LZMA.
JT 8.x / 9.x files use ZLIB instead of LZMA: Compression Flag 2 and
Compression Algorithm 2 (JT 9.5 reference). Both are handled here; only the
LZMA path is confirmed by the UR5 sample (v10.0).
"""

from __future__ import annotations

import logging
import lzma
import zlib
from dataclasses import dataclass

from .binary import GUID, BinaryReader, JTFormatError
from .file import JTFile, TOCEntry

log = logging.getLogger(__name__)

SEGMENT_HEADER_SIZE = 24  # GUID(16) + I32 type + I32 length, Figure 15

# Table 6 -- Segment Types: type -> (name, supports whole-segment compression)
SEGMENT_TYPES: dict[int, tuple[str, bool]] = {
    1: ("Logical Scene Graph", True),
    2: ("JT B-Rep", True),
    3: ("PMI Data", True),
    4: ("Meta Data", True),
    6: ("Shape", False),
    7: ("Shape LOD0", False),
    8: ("Shape LOD1", False),
    9: ("Shape LOD2", False),
    10: ("Shape LOD3", False),
    11: ("Shape LOD4", False),
    12: ("Shape LOD5", False),
    13: ("Shape LOD6", False),
    14: ("Shape LOD7", False),
    15: ("Shape LOD8", False),
    16: ("Shape LOD9", False),
    17: ("XT B-Rep", True),
    18: ("Wireframe Representation", True),
    20: ("ULP", True),
    23: ("STT", True),
    24: ("LWPA", True),
    30: ("MultiXT B-Rep", True),
    31: ("InfoSegment", True),
    33: ("STEP B-rep", True),
}

SHAPE_SEGMENT_TYPES = frozenset(range(6, 17))           # 6 = Shape, 7..16 = Shape LOD0..9
BREP_SEGMENT_TYPES = frozenset({2, 17, 20, 24, 30, 33})  # precise / semi-precise geometry

# Table 9 (v10) plus the v8/v9 ZLIB value.
ALG_NONE = 1
ALG_ZLIB = 2
ALG_LZMA = 3
ALGORITHM_NAMES = {ALG_NONE: "none", ALG_ZLIB: "zlib", ALG_LZMA: "lzma"}


def segment_type_name(seg_type: int) -> str:
    return SEGMENT_TYPES.get(seg_type, (f"Unknown({seg_type})", False))[0]


def supports_compression(seg_type: int) -> bool:
    return SEGMENT_TYPES.get(seg_type, ("", False))[1]


@dataclass
class SegmentHeader:
    """Segment Header (spec 4.1.3, Figure 15)."""

    segment_id: GUID
    segment_type: int
    length: int


@dataclass
class SegmentInfo:
    """Summary of one segment, for listing and for later parsing stages."""

    entry: TOCEntry
    header: SegmentHeader
    compressed: bool
    algorithm: str              # "none", "zlib", "lzma" or "unknown(N)"
    stored_size: int            # bytes of element data as stored in the file
    data_size: int | None       # bytes after decompression (None if it failed)
    problems: list[str]

    @property
    def type_name(self) -> str:
        return segment_type_name(self.header.segment_type)


def read_segment_header(jt: JTFile, entry: TOCEntry) -> SegmentHeader:
    """Read the 24-byte Segment Header at the TOC entry's offset (Figure 15)."""
    r = BinaryReader(jt.data, jt.header.byte_order, entry.offset)
    return SegmentHeader(r.guid(), r.i32(), r.i32())


def _decompress(alg: int, payload: bytes) -> bytes:
    if alg == ALG_LZMA:
        # Spec 10.4: data is produced by liblzma (XZ utils). FORMAT_AUTO accepts
        # both the .xz container and the legacy .lzma ("alone") container.
        return lzma.decompress(payload, format=lzma.FORMAT_AUTO)
    if alg == ALG_ZLIB:
        return zlib.decompress(payload)
    raise JTFormatError(f"unknown compression algorithm {alg}")


def segment_data(jt: JTFile, entry: TOCEntry) -> tuple[bytes, SegmentInfo]:
    """Return the (decompressed) element data of a segment plus a summary.

    For segment types that support whole-segment compression (Table 6), the
    first element starts with the Compression Flag / Compressed Data Length /
    Compression Algorithm fields of Figure 19. The returned bytes start at
    the first Logical Element Header (Figure 17) in all cases.
    Never raises for bad data: problems are recorded in ``SegmentInfo.problems``.
    """
    problems: list[str] = []
    hdr = read_segment_header(jt, entry)
    if hdr.segment_id != entry.segment_id:
        problems.append(f"segment header ID {hdr.segment_id} != TOC ID {entry.segment_id}")
    if hdr.segment_type != entry.segment_type:
        problems.append(f"segment header type {hdr.segment_type} != TOC type {entry.segment_type}")
    if hdr.length != entry.length:
        problems.append(f"segment header length {hdr.length} != TOC length {entry.length}")

    start = entry.offset + SEGMENT_HEADER_SIZE
    end = entry.offset + entry.length
    body = jt.data[start:end]
    seg_type = hdr.segment_type

    if seg_type not in SEGMENT_TYPES:
        problems.append(f"unknown segment type {seg_type}")
        log.info("segment %s has unknown type %d; not decoded", entry.segment_id, seg_type)

    if not supports_compression(seg_type):
        info = SegmentInfo(entry, hdr, False, "none", len(body), len(body), problems)
        return bytes(body), info

    # Figure 19: U32 Compression Flag, I32 Compressed Data Length, U8 Algorithm.
    r = BinaryReader(body, jt.header.byte_order)
    try:
        flag = r.u32()
        clen = r.i32()
        alg = r.u8()
    except JTFormatError as exc:
        problems.append(f"truncated compression header: {exc}")
        return b"", SegmentInfo(entry, hdr, False, "unknown", len(body), None, problems)

    # Table 8: flag 3 = LZMA on (v10); flag 2 = ZLIB on (v8/v9). Anything else: off.
    compressed = flag in (2, 3) and alg in (ALG_ZLIB, ALG_LZMA)
    alg_name = ALGORITHM_NAMES.get(alg, f"unknown({alg})")

    if not compressed:
        # Elements follow the three header fields directly.
        data = bytes(body[r.pos:])
        return data, SegmentInfo(entry, hdr, False, "none", len(data), len(data), problems)

    # "Compressed Data Length" counts the algorithm byte too (Figure 19 text).
    payload_len = clen - 1
    if payload_len < 0 or payload_len > r.remaining:
        problems.append(f"compressed length {clen} does not fit in segment ({r.remaining + 1} bytes left)")
        payload_len = r.remaining
    payload = bytes(body[r.pos : r.pos + payload_len])
    try:
        data = _decompress(alg, payload)
    except (lzma.LZMAError, zlib.error, JTFormatError) as exc:
        problems.append(f"{alg_name} decompression failed: {exc}")
        log.warning("segment %s: %s decompression failed: %s", entry.segment_id, alg_name, exc)
        return b"", SegmentInfo(entry, hdr, True, alg_name, payload_len, None, problems)
    return data, SegmentInfo(entry, hdr, True, alg_name, payload_len, len(data), problems)


def list_segments(jt: JTFile) -> list[SegmentInfo]:
    """Summarise every segment in TOC order (decompressing where needed)."""
    out: list[SegmentInfo] = []
    for entry in jt.toc:
        try:
            _, info = segment_data(jt, entry)
        except JTFormatError as exc:  # header itself unreadable
            log.warning("segment %s unreadable: %s", entry.segment_id, exc)
            continue
        for p in info.problems:
            log.warning("segment %s (%s): %s", entry.segment_id, info.type_name, p)
        out.append(info)
    return out


# --------------------------------------------------------------------------
# Element lists (spec 4.1.3, Figures 17 and 18)
# --------------------------------------------------------------------------
END_OF_ELEMENTS = GUID(0xFFFFFFFF, 0xFFFF, 0xFFFF, b"\xff" * 8)  # Annex A


@dataclass
class RawElement:
    """One element as stored: header fields plus the undecoded object data."""

    offset: int          # offset of the Element Length field
    type_id: GUID
    base_type: int
    object_id: int
    body: memoryview     # object data (after the Object ID)


def read_element(r: BinaryReader) -> RawElement | None:
    """Read one Logical Element Header + data; return None at End-Of-Elements.

    Element Length counts every byte after the length field (Object Type ID,
    Base Type, Object ID and object data) -- verified on the UR5 sample. The
    End-Of-Elements marker carries only the 16-byte GUID (length 16).
    The reader is always left at the start of the next element.
    """
    start = r.pos
    length = r.i32()
    end = r.pos + length
    if length < 16 or end > len(r.data):
        raise JTFormatError(f"bad element length {length} at offset {start}")
    type_id = r.guid()
    if type_id == END_OF_ELEMENTS:
        r.pos = end
        return None
    if length < 21:
        raise JTFormatError(f"element at offset {start} too short ({length} bytes)")
    base_type = r.u8()
    oid = r.i32()
    body = r.data[r.pos:end]
    r.pos = end
    return RawElement(start, type_id, base_type, oid, body)


def read_element_list(r: BinaryReader) -> list[RawElement]:
    """Read elements until End-Of-Elements (or the end of the data)."""
    out: list[RawElement] = []
    while r.remaining >= 20:
        el = read_element(r)
        if el is None:
            break
        out.append(el)
    return out
