"""Shared fixtures: path to the UR5 sample and a synthetic JT file builder."""

from __future__ import annotations

import lzma
import struct
import uuid
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
UR5_DIR = ROOT / "samples" / "ur5" / "UR5.cojt"
UR5_JT = UR5_DIR / "UR5.jt"


@pytest.fixture
def ur5_dir() -> Path:
    if not UR5_JT.exists():
        pytest.skip("UR5 sample not present")
    return UR5_DIR


def guid_bytes(u: uuid.UUID, endian: str = "<") -> bytes:
    """GUID as written to a JT file: U32, 2xU16, 8xU8 (spec Table 4)."""
    f = u.fields
    return struct.pack(endian + "IHH", f[0], f[1], f[2]) + u.bytes[8:]


def build_jt(segments: list[tuple[uuid.UUID, int, bytes, int]], major: int = 10,
             endian: str = "<", lsg: uuid.UUID | None = None) -> bytes:
    """Build a minimal JT file.

    ``segments``: (id, segment type, element data, compression algorithm 1/2/3).
    For compressible segment types the Figure 19 compression header is written;
    algorithm 1 means "stored uncompressed".
    """
    from jtreader.segments import supports_compression

    wide = major >= 10
    version = f"Version {major}.0 test".ljust(75).encode() + b" \n\r\n "
    header_len = 80 + 1 + 4 + (8 if wide else 4) + 16
    entry_len = 16 + (8 if wide else 4) + 8
    toc_off = header_len
    pos = toc_off + 4 + entry_len * len(segments)

    bodies: list[bytes] = []
    toc = struct.pack(endian + "i", len(segments))
    for sid, stype, data, alg in segments:
        if supports_compression(stype):
            if alg == 3:
                payload, flag = lzma.compress(data, format=lzma.FORMAT_XZ), 3
            elif alg == 2:
                payload, flag = zlib.compress(data), 2
            else:
                payload, flag = data, 0
            body = struct.pack(endian + "IiB", flag, len(payload) + 1, alg) + payload
        else:
            body = data
        seg = guid_bytes(sid, endian) + struct.pack(endian + "ii", stype, 24 + len(body)) + body
        toc += guid_bytes(sid, endian)
        toc += struct.pack(endian + ("Q" if wide else "i"), pos)
        toc += struct.pack(endian + "II", len(seg), stype << 24)
        bodies.append(seg)
        pos += len(seg)

    lsg_id = lsg or (segments[0][0] if segments else uuid.uuid4())
    header = version + bytes([0 if endian == "<" else 1])
    header += struct.pack(endian + "i", 0)
    header += struct.pack(endian + ("Q" if wide else "i"), toc_off)
    header += guid_bytes(lsg_id, endian)
    assert len(header) == header_len
    return header + toc + b"".join(bodies)
