"""JT file structure: File Header, TOC Segment, segment index.

Spec references (JT File Format Reference 10.6):
  4.1    File Structure      -- header, then TOC segment, then data segments
  4.1.1  File Header         -- Figure 11
  4.1.2  TOC Segment         -- Figures 12 and 13, Table 5

Version differences
-------------------
The 10.6 reference only defines the v10 layout, where "TOC Offset" (header)
and "Segment Offset" (TOC entry) are U64. JT 8.x and 9.x files (JT 8.1 /
JT 9.5 = ISO 14306:2012 references) store both of these fields as I32; all
other header / TOC fields are identical. These two widths are the only
version-dependent choices made in this module (see ``_offset_width``).
The v8/v9 branch has NOT been verified against a real file yet (the UR5
sample is v10.0).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from .binary import GUID, BinaryReader, JTFormatError, LSB_FIRST, MSB_FIRST

log = logging.getLogger(__name__)

VERSION_STRING_LEN = 80  # spec 4.1.1: UChar Version[80]
SUPPORTED_MAJOR = (8, 9, 10)

_VERSION_RE = re.compile(r"Version\s+(\d+)\.(\d+)")


@dataclass
class FileHeader:
    """Contents of the File Header (spec 4.1.1, Figure 11)."""

    version_string: str          # full 80-char string, trailing padding stripped
    major: int
    minor: int
    byte_order: int              # 0 = LsbFirst, 1 = MsbFirst
    empty_field: int             # I32 Empty Field
    toc_offset: int
    lsg_segment_id: GUID | None  # None when Empty Field != 0 (GUID is then an Empty Field)
    header_size: int             # bytes consumed by the header

    @property
    def version(self) -> str:
        return f"{self.major}.{self.minor}"

    @property
    def byte_order_name(self) -> str:
        return "LsbFirst (little-endian)" if self.byte_order == LSB_FIRST else "MsbFirst (big-endian)"


@dataclass
class TOCEntry:
    """One TOC Entry (spec 4.1.2, Figure 13)."""

    segment_id: GUID
    offset: int        # byte offset from the top of the file
    length: int        # total segment size in bytes (header included)
    attributes: int    # U32 Segment Attributes

    @property
    def segment_type(self) -> int:
        # Table 5: bits 24-31 hold the segment type.
        return (self.attributes >> 24) & 0xFF


def _offset_width(major: int) -> int:
    """Byte width of the header TOC Offset and TOC-entry Segment Offset.

    v10+: U64 (spec 4.1.1 Figure 11, 4.1.2 Figure 13). v8/v9: I32.
    """
    return 8 if major >= 10 else 4


def parse_header(data: bytes) -> FileHeader:
    """Parse the File Header at the start of ``data`` (spec 4.1.1)."""
    if len(data) < VERSION_STRING_LEN + 1:
        raise JTFormatError("file too short to contain a JT File Header")

    raw_version = bytes(data[:VERSION_STRING_LEN])
    text = raw_version.decode("ascii", errors="replace")
    m = _VERSION_RE.match(text)
    if not m:
        raise JTFormatError(f"not a JT file: version string is {text[:40]!r}")
    major, minor = int(m.group(1)), int(m.group(2))

    # Version[76..78] = '\n\r\n' are the ASCII/binary translation detection bytes.
    if raw_version[76:79] != b"\n\r\n":
        log.warning("version string lacks the \\n\\r\\n detection bytes; file may be corrupted "
                    "(e.g. by an ASCII-mode transfer)")
    if major not in SUPPORTED_MAJOR:
        log.warning("JT version %d.%d is outside the supported set %s; trying anyway",
                    major, minor, SUPPORTED_MAJOR)

    byte_order = data[VERSION_STRING_LEN]
    if byte_order not in (LSB_FIRST, MSB_FIRST):
        raise JTFormatError(f"invalid Byte Order value {byte_order}")

    r = BinaryReader(data, byte_order, VERSION_STRING_LEN + 1)
    empty_field = r.i32()
    toc_offset = r.u64() if _offset_width(major) == 8 else r.i32()
    # Figure 11: exactly one GUID follows. It is the LSG Segment ID when
    # Empty Field == 0, otherwise it is a GUID Empty Field.
    g = r.guid()
    lsg_id = g if empty_field == 0 else None

    return FileHeader(
        version_string=text[:75].rstrip(),
        major=major,
        minor=minor,
        byte_order=byte_order,
        empty_field=empty_field,
        toc_offset=toc_offset,
        lsg_segment_id=lsg_id,
        header_size=r.pos,
    )


def parse_toc(data: bytes, header: FileHeader) -> list[TOCEntry]:
    """Parse the TOC Segment located at ``header.toc_offset`` (spec 4.1.2)."""
    if not 0 < header.toc_offset < len(data):
        raise JTFormatError(f"TOC offset {header.toc_offset} outside file (size {len(data)})")
    r = BinaryReader(data, header.byte_order, header.toc_offset)
    count = r.i32()
    wide = _offset_width(header.major) == 8
    entry_size = 16 + (8 if wide else 4) + 4 + 4
    if count < 0 or count * entry_size > r.remaining:
        raise JTFormatError(f"implausible TOC entry count {count}")

    entries: list[TOCEntry] = []
    for i in range(count):
        seg_id = r.guid()
        offset = r.u64() if wide else r.i32()
        length = r.u32()
        attrs = r.u32()
        if offset < 0 or offset + length > len(data):
            log.warning("TOC entry %d (%s) points outside the file (offset %d, length %d); skipped",
                        i, seg_id, offset, length)
            continue
        entries.append(TOCEntry(seg_id, offset, length, attrs))
    return entries


@dataclass
class JTFile:
    """A JT file loaded in memory: header, TOC and a segment index by GUID."""

    data: bytes
    header: FileHeader
    toc: list[TOCEntry]
    name: str = "<memory>"
    by_id: dict[GUID, TOCEntry] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for e in self.toc:
            if e.segment_id in self.by_id:
                log.warning("duplicate segment ID %s in TOC; keeping first", e.segment_id)
                continue
            self.by_id[e.segment_id] = e

    @classmethod
    def from_bytes(cls, data: bytes, name: str = "<memory>") -> "JTFile":
        header = parse_header(data)
        toc = parse_toc(data, header)
        jt = cls(data=data, header=header, toc=toc, name=name)
        if header.lsg_segment_id is not None and header.lsg_segment_id not in jt.by_id:
            log.warning("LSG Segment ID %s from the header is not in the TOC", header.lsg_segment_id)
        return jt

    def entry(self, segment_id: GUID) -> TOCEntry | None:
        return self.by_id.get(segment_id)

    @property
    def lsg_entry(self) -> TOCEntry | None:
        """TOC entry of the root LSG segment (spec 4.1.1, LSG Segment ID)."""
        if self.header.lsg_segment_id is not None:
            e = self.by_id.get(self.header.lsg_segment_id)
            if e is not None:
                return e
        # Fallback: first TOC entry whose type is 1 (Logical Scene Graph).
        return next((e for e in self.toc if e.segment_type == 1), None)
