"""Bit readers used by the JT codecs.

Spec references (JT File Format Reference 10.6):
  Annex B.2.1  GetUnsignedBits / GetSignedBits / getNextCodeText: CodeText is a
               VecU32; bits are consumed from the most significant bit of each
               U32 word downwards, word after word.
  3.1          "U32{n}" bit fields (e.g. Probability Context, Figure 132), packed
               into the byte stream and padded with Alignment Bits to a byte.
"""

from __future__ import annotations

from ..binary import JTFormatError


class WordBitReader:
    """MSB-first bit reader over a list of U32 CodeText words (Annex B)."""

    def __init__(self, words: list[int] | tuple[int, ...], n_bits: int) -> None:
        self.words = words
        self.n_bits = n_bits     # total valid bits (CodeText Length)
        self.pos = 0             # bits consumed

    @property
    def remaining(self) -> int:
        return self.n_bits - self.pos

    def read(self, n: int) -> int:
        """Read ``n`` bits as an unsigned integer (MSB first)."""
        if n == 0:
            return 0
        if self.pos + n > len(self.words) * 32:
            raise JTFormatError(f"codetext exhausted (need {n} bits at {self.pos}/{self.n_bits})")
        out = 0
        pos = self.pos
        left = n
        while left:
            w = self.words[pos >> 5]
            off = pos & 31
            take = min(32 - off, left)
            chunk = (w >> (32 - off - take)) & ((1 << take) - 1)
            out = (out << take) | chunk
            pos += take
            left -= take
        self.pos = pos
        return out

    def read_signed(self, n: int) -> int:
        """Read ``n`` bits and sign-extend (GetSignedBits)."""
        if n == 0:
            return 0
        v = self.read(n)
        if v & (1 << (n - 1)):
            v -= 1 << n
        return v

    def read_bit_or_zero(self) -> int:
        """One bit; past the end of the CodeText returns 0 (arithmetic decoder tail)."""
        if self.pos >= len(self.words) * 32:
            self.pos += 1
            return 0
        return self.read(1)


class ByteBitReader:
    """MSB-first bit reader over the byte stream (for U32{n} fields)."""

    def __init__(self, data: bytes | memoryview, pos: int) -> None:
        self.data = data
        self.bitpos = pos * 8

    def read(self, n: int) -> int:
        out = 0
        for _ in range(n):
            byte_i = self.bitpos >> 3
            if byte_i >= len(self.data):
                raise JTFormatError("bit field read past end of data")
            bit = (self.data[byte_i] >> (7 - (self.bitpos & 7))) & 1
            out = (out << 1) | bit
            self.bitpos += 1
        return out

    def read_signed(self, n: int) -> int:
        v = self.read(n)
        if n and v & (1 << (n - 1)):
            v -= 1 << n
        return v

    def align(self) -> int:
        """Skip Alignment Bits; return the byte position after them."""
        self.bitpos = (self.bitpos + 7) & ~7
        return self.bitpos >> 3


def to_i32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v & 0x80000000 else v
