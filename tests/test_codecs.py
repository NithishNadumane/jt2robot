"""Codec unit tests. Encoders below are transcriptions of the Annex B encoders,
used only to produce test input for the decoders."""

import struct

import numpy as np
import pytest

from jtreader.binary import BinaryReader, JTFormatError
from jtreader.codecs.bits import ByteBitReader, WordBitReader, to_i32
from jtreader.codecs.hashing import hash16, hash32
from jtreader.codecs.int32cdp import (ProbContext, arithmetic_decode, bitlength_decode, mtf_decode,
                                      read_int32cdp, unpack_residuals)
from jtreader.codecs.vertex import deering_to_vectors, dequantize


class BitWriter:
    """MSB-first writer producing U32 CodeText words."""

    def __init__(self):
        self.bits = []

    def put(self, value, n):
        for i in range(n - 1, -1, -1):
            self.bits.append((value >> i) & 1)

    def words(self):
        b = self.bits + [0] * (-len(self.bits) % 32)
        return [int("".join(map(str, b[i:i + 32])), 2) for i in range(0, len(b), 32)], len(self.bits)

    def nibbler(self, v):  # Annex B.2.1 _nibblerEmit for a signed value
        u = v & 0xFFFFFFFF
        nbits = (v ^ (v >> 31)).bit_length() + 1
        while nbits > 0:
            self.put(u & 0xF, 4)
            u >>= 4
            nbits -= min(4, nbits)
            self.put(1 if nbits > 0 else 0, 1)


def test_word_bit_reader_crosses_words():
    br = WordBitReader([0x80000001, 0xC0000000], 64)
    assert br.read(1) == 1 and br.read(30) == 0
    assert br.read(3) == 0b111
    assert br.read_signed(2) == 0


def test_byte_bit_reader_and_align():
    bb = ByteBitReader(b"\xA5\xFF", 0)
    assert bb.read(4) == 0xA and bb.read_signed(4) == 5
    assert bb.align() == 1


def test_bitlength_fixed_width():
    vals = [-3, 0, 5, 2]
    w = BitWriter()
    w.put(0, 1)
    w.nibbler(-3)
    w.nibbler(5)
    for v in vals:
        w.put(v + 3, 4)          # (max-min).bit_length() = 4
    words, n = w.words()
    assert bitlength_decode(4, words, n) == vals


def test_bitlength_variable_width():
    w = BitWriter()
    w.put(1, 1)
    w.nibbler(10)                # mean
    w.put(3, 4)                  # width += 3
    w.put(2, 4)                  # run of 2
    w.put(-2 & 7, 3); w.put(1, 3)
    w.put(0, 4)                  # width unchanged
    w.put(1, 4)                  # run of 1
    w.put(3, 3)
    words, n = w.words()
    assert bitlength_decode(3, words, n) == [8, 11, 13]


def arith_encode(symbols, ctx):
    """Annex B.3.1 ArithmeticCodec::encode / _encodeSymbol / _flushEncoder."""
    out = []
    low, high, uf = 0, 0xFFFF, 0
    for e in symbols:
        lo_ct, hi_ct, scale = ctx.cum[e], ctx.cum[e] + ctx.count[e], ctx.total
        rng = high - low + 1
        high = low + (rng * hi_ct) // scale - 1
        low = low + (rng * lo_ct) // scale
        while True:
            if (high & 0x8000) == (low & 0x8000):
                bit = (high >> 15) & 1
                out.append(bit)
                out.extend([1 - bit] * uf)
                uf = 0
            elif (low & 0x4000) and not (high & 0x4000):
                uf += 1
                low &= 0x3FFF
                high |= 0x4000
            else:
                break
            low = (low << 1) & 0xFFFF
            high = ((high << 1) | 1) & 0xFFFF
    out.append((low & 0x4000) >> 14)
    uf += 1
    out.extend([1 - ((low & 0x4000) >> 14)] * uf)
    out.extend([0] * 16)
    w = BitWriter()
    for b in out:
        w.put(b, 1)
    return w.words()


def test_arithmetic_roundtrip_with_escape():
    ctx = ProbContext([(True, 2, 0), (False, 10, 7), (False, 5, -3), (False, 1, 100)])
    rng = np.random.default_rng(1)
    syms = list(rng.choice(4, size=300, p=np.array(ctx.count) / ctx.total))
    words, n = arith_encode(syms, ctx)
    oob = [1000 + i for i, s in enumerate(syms) if s == 0]
    got = arithmetic_decode(len(syms), words, n, ctx, oob)
    oob_it = iter(oob)
    assert got == [next(oob_it) if s == 0 else ctx.value[s] for s in syms]


def packet_bitlength_fixed(vals):
    """Bytes of an Int32CDP using the Bitlength CODEC (fixed width)."""
    w = BitWriter()
    w.put(0, 1)
    lo, hi = min(vals), max(vals)
    w.nibbler(lo); w.nibbler(hi)
    width = (hi - lo).bit_length()
    for v in vals:
        w.put(v - lo, width)
    words, n = w.words()
    return struct.pack("<iBi", len(vals), 1, n) + b"".join(struct.pack("<I", x) for x in words)


def test_int32cdp_bitlength_packet_and_empty():
    data = packet_bitlength_fixed([4, 2, 9]) + struct.pack("<i", 0)
    r = BinaryReader(data)
    assert read_int32cdp(r) == [4, 2, 9]
    assert read_int32cdp(r) == []
    assert r.remaining == 0


def test_int32cdp_chopper():
    msb, lsb = [1, 0, 2], [3, 1, 0]
    data = struct.pack("<iBBiB", 3, 4, 2, 100, 5) + packet_bitlength_fixed(msb) + packet_bitlength_fixed(lsb)
    # Figure 131: orig = (lsb | msb << (span - chop)) + bias, span - chop = 3
    assert read_int32cdp(BinaryReader(data)) == [(l | (m << 3)) + 100 for m, l in zip(msb, lsb)]


def test_int32cdp_mtf_packet():
    data = struct.pack("<iB", 5, 5) + packet_bitlength_fixed([7, 9]) + packet_bitlength_fixed([-1, 0, -1, 1, 0])
    assert read_int32cdp(BinaryReader(data)) == [7, 7, 9, 7, 7]


def test_mtf_errors():
    with pytest.raises(JTFormatError):
        mtf_decode(1, [], [-1])
    with pytest.raises(JTFormatError):
        mtf_decode(1, [3], [2])


def test_unknown_codec_raises():
    with pytest.raises(JTFormatError):
        read_int32cdp(BinaryReader(struct.pack("<iB", 1, 2)))


def test_predictors_first_four_are_primers():
    np.testing.assert_array_equal(unpack_residuals([5, 6, 7, 8, 1, 1], "lag1"), [5, 6, 7, 8, 9, 10])
    np.testing.assert_array_equal(unpack_residuals([1, 2, 3, 4, 1], "xor1"), [1, 2, 3, 4, 5])
    np.testing.assert_array_equal(unpack_residuals([1, 2], "null"), [1, 2])
    assert unpack_residuals([0x7FFFFFFF, 0, 0, 0x7FFFFFFF, 1], "lag1")[-1] == -2**31  # 32-bit wrap


def test_to_i32():
    assert to_i32(0xFFFFFFFF) == -1 and to_i32(5) == 5


def test_dequantize():
    np.testing.assert_allclose(dequantize([0, 15], -1.0, 2.0, 4), [-1.0, 2.0])


def test_deering_axes_and_signs():
    n = 6
    # sextant 0, octant 7 (all components positive), theta = psi = 0
    v = deering_to_vectors(np.array([7 << (2 * n)]), n)
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-6) and (v >= 0).all()
    # octant 0: all components negated
    assert (deering_to_vectors(np.array([0]), n) <= 0).all()
    # psi at its maximum code points towards +Y in sextant 0
    v = deering_to_vectors(np.array([(7 << (2 * n)) | ((1 << n) - 1)]), n)
    assert v[0, 1] > 0.5


def test_hash_deterministic_and_seeded():
    assert hash32([1, 2, 3]) == hash32([1, 2, 3])
    assert hash32([1, 2, 3], 5) != hash32([1, 2, 3])
    assert hash16([1, 2, 3, 4, 5, 6, 7]) != hash16([1, 2, 3, 4, 5, 6, 8])
