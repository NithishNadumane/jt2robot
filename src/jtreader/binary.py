"""Low-level binary reader for JT data.

Implements the basic and composite data types of spec section 3.2
(Table 3 "Basic Data Types" and Table 4 "Composite Data Types").
All reads honour the file byte order from the File Header (spec 4.1.1).
"""

from __future__ import annotations

import struct

import numpy as np

LSB_FIRST = 0  # spec 4.1.1, Byte Order: 0 = Least Significant byte first
MSB_FIRST = 1  # spec 4.1.1, Byte Order: 1 = Most Significant byte first


class JTFormatError(Exception):
    """Raised when bytes do not match the layout the spec requires."""


class BinaryReader:
    """Sequential reader over a bytes buffer with a fixed byte order."""

    def __init__(self, data: bytes | memoryview, byte_order: int = LSB_FIRST, pos: int = 0) -> None:
        if byte_order not in (LSB_FIRST, MSB_FIRST):
            raise JTFormatError(f"invalid byte order {byte_order}")
        self.data = memoryview(data) if not isinstance(data, memoryview) else data
        self.byte_order = byte_order
        self.pos = pos
        self._e = "<" if byte_order == LSB_FIRST else ">"

    # -- helpers --------------------------------------------------------------
    def _unpack(self, fmt: str) -> tuple:
        size = struct.calcsize(self._e + fmt)
        if self.pos + size > len(self.data):
            raise JTFormatError(
                f"read of {size} bytes at offset {self.pos} past end of buffer ({len(self.data)})"
            )
        vals = struct.unpack_from(self._e + fmt, self.data, self.pos)
        self.pos += size
        return vals

    @property
    def remaining(self) -> int:
        return len(self.data) - self.pos

    def bytes(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.data):
            raise JTFormatError(f"read of {n} bytes at offset {self.pos} past end of buffer")
        out = bytes(self.data[self.pos : self.pos + n])
        self.pos += n
        return out

    def skip(self, n: int) -> None:
        self.bytes(n)

    # -- Table 3: basic data types -------------------------------------------
    def u8(self) -> int:
        return self._unpack("B")[0]

    uchar = u8

    def u16(self) -> int:
        return self._unpack("H")[0]

    def u32(self) -> int:
        return self._unpack("I")[0]

    def u64(self) -> int:
        return self._unpack("Q")[0]

    def i16(self) -> int:
        return self._unpack("h")[0]

    def i32(self) -> int:
        return self._unpack("i")[0]

    def i64(self) -> int:
        return self._unpack("q")[0]

    def f32(self) -> float:
        return self._unpack("f")[0]

    def f64(self) -> float:
        return self._unpack("d")[0]

    # -- Table 4: composite data types ---------------------------------------
    def guid(self) -> "GUID":
        """GUID: one U32, two U16, eight U8 (spec 3.2, Table 4)."""
        d1 = self.u32()
        d2 = self.u16()
        d3 = self.u16()
        d4 = self.bytes(8)
        return GUID(d1, d2, d3, d4)

    def string(self) -> str:
        """String: I32 count then count single-byte characters (Table 4)."""
        n = self.i32()
        return self.bytes(n).decode("latin-1")

    def mbstring(self) -> str:
        """MbString: I32 count then count UTF-16 U16 elements (Table 4)."""
        n = self.i32()
        raw = self.bytes(2 * n)
        enc = "utf-16-le" if self.byte_order == LSB_FIRST else "utf-16-be"
        return raw.decode(enc, errors="replace")

    def _vec(self, code: str) -> np.ndarray:
        n = self.i32()
        if n < 0:
            raise JTFormatError(f"negative vector count {n} at offset {self.pos - 4}")
        dt = np.dtype(code).newbyteorder(self._e)
        raw = self.bytes(n * dt.itemsize)
        return np.frombuffer(raw, dtype=dt).astype(dt.newbyteorder("="))

    def vec_f32(self) -> np.ndarray:
        return self._vec("f4")

    def vec_f64(self) -> np.ndarray:
        return self._vec("f8")

    def vec_i16(self) -> np.ndarray:
        return self._vec("i2")

    def vec_u16(self) -> np.ndarray:
        return self._vec("u2")

    def vec_i32(self) -> np.ndarray:
        return self._vec("i4")

    def vec_u32(self) -> np.ndarray:
        return self._vec("u4")

    def coord_f32(self) -> tuple[float, float, float]:
        return self._unpack("3f")

    def bbox_f32(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return self.coord_f32(), self.coord_f32()

    def mx4_f32(self) -> np.ndarray:
        """Mx4F32: 16 F32 in row-major order (Table 4)."""
        return np.array(self._unpack("16f"), dtype=np.float64).reshape(4, 4)

    def mx4_f64(self) -> np.ndarray:
        """Mx4F64: 16 F64 in row-major order (Table 4)."""
        return np.array(self._unpack("16d"), dtype=np.float64).reshape(4, 4)


class GUID:
    """128-bit identifier stored as U32, 2xU16, 8xU8 (spec 3.2, Table 4)."""

    __slots__ = ("d1", "d2", "d3", "d4")

    def __init__(self, d1: int, d2: int, d3: int, d4: bytes) -> None:
        self.d1, self.d2, self.d3, self.d4 = d1, d2, d3, bytes(d4)

    def _key(self) -> tuple:
        return (self.d1, self.d2, self.d3, self.d4)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, GUID) and self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __str__(self) -> str:
        # Registry-style text form, e.g. {E72D44F3-88DF-4FB7-B7FA-F090A2841DE7}
        # (the same form Tecnomatix uses in kin_graph.xml).
        h = self.d4.hex().upper()
        return f"{{{self.d1:08X}-{self.d2:04X}-{self.d3:04X}-{h[:4]}-{h[4:]}}}"

    def __repr__(self) -> str:
        return f"GUID('{self}')"

    @classmethod
    def parse(cls, text: str) -> "GUID":
        """Parse '{8-4-4-4-12}' or the spec's '{8-4-4-2-2-2-2-2-2-2-2}' form."""
        t = text.strip().strip("{}")
        parts = t.split("-")
        if len(parts) < 4:
            raise ValueError(f"not a GUID: {text!r}")
        d1, d2, d3 = int(parts[0], 16), int(parts[1], 16), int(parts[2], 16)
        d4 = bytes.fromhex("".join(parts[3:]))
        if len(d4) != 8:
            raise ValueError(f"not a GUID: {text!r}")
        return cls(d1, d2, d3, d4)
