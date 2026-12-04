"""Int32 Compressed Data Packet (Int32CDP) and its CODECs.

Spec references (JT File Format Reference 10.6):
  10.2.1     Int32 Compressed Data Packet (Figure 131, Table 65)
             Int32 Probability Context (Figures 132 and 133)
  10.3.2     Bitlength CODEC;          Annex B.2.1 BitLengthCodec::decode
  10.3.3     Arithmetic CODEC;         Annex B.3.1 ArithmeticCodec::decode
  Annex B.1  ProbContext (cumulative counts in stored order),
             CodecDriver::unpackResiduals (Lag1 / Xor1 predictors)

Constants not stated in the spec text
-------------------------------------
``cNibbleWidth`` (Annex B.2.1 nibblerGet) is never given a value. A nibble
is 4 bits; this is confirmed on the UR5 file because every Bitlength
CodeText is consumed exactly and the Annex C hashes of the decoded data
match the stored hashes (see tests).
"""

from __future__ import annotations

import logging

import numpy as np

from ..binary import BinaryReader, JTFormatError
from .bits import ByteBitReader, WordBitReader, to_i32

log = logging.getLogger(__name__)

CODEC_NULL = 0
CODEC_BITLENGTH = 1
CODEC_ARITHMETIC = 3
CODEC_CHOPPER = 4
CODEC_MTF = 5

NIBBLE_WIDTH = 4        # cNibbleWidth (see module doc)
BLK_VAL_BITS = 4        # cBlkValBits  (Annex B.2.1)
BLK_LEN_BITS = 4        # cBlkLenBits  (Annex B.2.1)
MAX_DEPTH = 8           # 10.2.1: recursion depth may not exceed eight

PRED_LAG1 = "lag1"
PRED_XOR1 = "xor1"
PRED_NULL = "null"


# --------------------------------------------------------------------------
# Bitlength CODEC (Annex B.2.1)
# --------------------------------------------------------------------------
def _nibbler_get_signed(br: WordBitReader) -> int:
    val = 0
    n = 0
    while True:
        val |= br.read(NIBBLE_WIDTH) << (n * NIBBLE_WIDTH)
        n += 1
        if not br.read(1):
            break
    sw = n * NIBBLE_WIDTH
    if sw < 32 and val & (1 << (sw - 1)):   # sign-extend
        val -= 1 << sw
    return to_i32(val)


def bitlength_decode(n_values: int, words: list[int], n_bits: int) -> list[int]:
    br = WordBitReader(words, n_bits)
    out: list[int] = []
    if br.read(1) == 0:
        # Fixed-width: min, max, then (max-min).bit_length() bits per value.
        vmin = _nibbler_get_signed(br)
        vmax = _nibbler_get_signed(br)
        width = ((vmax - vmin) & 0xFFFFFFFF).bit_length()
        for _ in range(n_values):
            out.append(to_i32(br.read(width) + vmin))
    else:
        mean = _nibbler_get_signed(br)
        max_decr = -(1 << (BLK_VAL_BITS - 1))
        max_incr = (1 << (BLK_VAL_BITS - 1)) - 1
        width = 0
        while len(out) < n_values:
            while True:
                d = br.read_signed(BLK_VAL_BITS)
                width += d
                if d not in (max_decr, max_incr):
                    break
            run = br.read(BLK_LEN_BITS)
            if width < 0 or width > 32:
                raise JTFormatError(f"bitlength field width {width} out of range")
            for _ in range(run):
                out.append(to_i32(br.read_signed(width) + mean))
        if len(out) > n_values:
            raise JTFormatError("bitlength run overflows value count")
    if br.pos != n_bits:
        log.debug("bitlength: consumed %d of %d bits", br.pos, n_bits)
    return out


# --------------------------------------------------------------------------
# Arithmetic CODEC (Annex B.3.1)
# --------------------------------------------------------------------------
class ProbContext:
    """Int32 Probability Context (Figures 132/133); counts accumulated in stored order."""

    def __init__(self, entries: list[tuple[bool, int, int]]) -> None:
        self.escape = [e[0] for e in entries]
        self.count = [e[1] for e in entries]
        self.value = [e[2] for e in entries]
        self.cum: list[int] = []
        c = 0
        for n in self.count:
            self.cum.append(c)
            c += n
        self.total = c

    def lookup(self, cum_count: int) -> int:
        """Index of the entry whose [cum, cum+count) range holds cum_count."""
        lo, hi = 0, len(self.cum) - 1
        while lo <= hi:
            mid = (lo + hi) >> 1
            if cum_count < self.cum[mid]:
                hi = mid - 1
            elif cum_count >= self.cum[mid] + self.count[mid]:
                lo = mid + 1
            else:
                return mid
        raise JTFormatError("bad probability table")


def read_prob_context(r: BinaryReader) -> ProbContext:
    """Read an Int32 Probability Context from the byte stream at r.pos."""
    bb = ByteBitReader(r.data, r.pos)
    n_entries = bb.read(16)
    occ_bits = bb.read(6)
    val_bits = bb.read(7)
    min_value = to_i32(bb.read(32))
    entries = []
    for _ in range(n_entries):
        esc = bool(bb.read(1))
        cnt = bb.read(occ_bits)
        val = bb.read(val_bits) + min_value   # stored with Min Value subtracted
        entries.append((esc, cnt, to_i32(val)))
    r.pos = bb.align()
    return ProbContext(entries)


def arithmetic_decode(n_values: int, words: list[int], n_bits: int, ctx: ProbContext,
                      oob: list[int]) -> list[int]:
    if ctx.total <= 0:
        raise JTFormatError("empty probability context")
    br = WordBitReader(words, n_bits)
    code = br.read(16) if n_bits >= 16 else br.read_bit_or_zero()
    low, high = 0, 0xFFFF
    total = ctx.total
    out: list[int] = []
    oob_i = 0
    for _ in range(n_values):
        rescaled = (((code - low) + 1) * total - 1) // ((high - low) + 1)
        e = ctx.lookup(rescaled & 0xFFFF)
        if ctx.escape[e]:
            if oob_i >= len(oob):
                raise JTFormatError("arithmetic decoder ran out of out-of-band values")
            out.append(oob[oob_i])
            oob_i += 1
        else:
            out.append(ctx.value[e])
        # _removeSymbolFromStream
        rng = (high - low) + 1
        lo_ct = ctx.cum[e]
        hi_ct = lo_ct + ctx.count[e]
        high = (low + (rng * hi_ct) // total - 1) & 0xFFFF
        low = (low + (rng * lo_ct) // total) & 0xFFFF
        while True:
            if not ((high ^ low) & 0x8000):
                pass
            elif (low >> 14) == 1 and (high >> 14) == 2:
                code ^= 0x4000
                low &= 0x3FFF
                high |= 0x4000
            else:
                break
            low = (low << 1) & 0xFFFF
            high = ((high << 1) | 1) & 0xFFFF
            code = ((code << 1) & 0xFFFF) | br.read_bit_or_zero()
    if oob_i != len(oob):
        log.debug("arithmetic: %d of %d OOB values used", oob_i, len(oob))
    return out


# --------------------------------------------------------------------------
# Int32 Compressed Data Packet (Figure 131)
# --------------------------------------------------------------------------
def read_int32cdp(r: BinaryReader, externally_compressed: bool = False, _depth: int = 0) -> list[int]:
    """Decode one Int32CDP at r.pos and return its (residual) values.

    ``externally_compressed`` selects the Out-Of-Band branch of Figure 131:
    True (segment has LZMA on all data) -> I32 count + VecI32; False ->
    a nested Int32CDP. Shape LOD segments are never externally compressed.
    """
    if _depth > MAX_DEPTH:
        raise JTFormatError("Int32CDP recursion deeper than 8")
    n = r.i32()
    if n == 0:
        return []
    if n < 0:
        raise JTFormatError(f"Int32CDP negative value count {n}")
    codec = r.u8()

    if codec == CODEC_CHOPPER:
        chop = r.u8()
        if chop == 0:
            # Not allowed by 10.2.1 ("always greater than 0"); seen as a plain packet.
            log.debug("chopper with 0 chop bits")
            return read_int32cdp(r, externally_compressed, _depth + 1)
        bias = r.i32()
        span = r.u8()
        msb = read_int32cdp(r, externally_compressed, _depth + 1)
        lsb = read_int32cdp(r, externally_compressed, _depth + 1)
        if len(msb) != n or len(lsb) != n:
            raise JTFormatError("chopper sub-packets have wrong length")
        shift = span - chop
        return [to_i32((l | (m << shift)) + bias) for m, l in zip(msb, lsb)]

    if codec == CODEC_MTF:
        values = read_int32cdp(r, externally_compressed, _depth + 1)
        offsets = read_int32cdp(r, externally_compressed, _depth + 1)
        return mtf_decode(n, values, offsets)

    if codec not in (CODEC_NULL, CODEC_BITLENGTH, CODEC_ARITHMETIC):
        raise JTFormatError(f"unknown Int32CDP CODEC type {codec}")

    n_bits = r.i32()
    # The UR5 file (JT 10.0) stores ceil(bits/32) words with no I32 word count
    # in front (Figure 131 shows "VecU32: CodeText"); verified via Annex C hashes.
    n_words = (n_bits + 31) // 32
    if n_bits < 0 or n_words * 4 > r.remaining:
        raise JTFormatError(f"bad CodeText word count {n_words}")
    words = [r.u32() for _ in range(n_words)]

    if codec == CODEC_ARITHMETIC:
        ctx = read_prob_context(r)
        # Out-of-band data only exists when the context has an escape entry
        # (escapes are the only consumers of OOB values, Annex B.3.1). Verified
        # on the UR5 file: reading OOB unconditionally misaligns the stream,
        # reading it only after escape contexts reproduces the Annex C hashes.
        if not any(ctx.escape):
            oob = []
        elif externally_compressed:
            oob_n = r.i32()
            oob = [r.i32() for _ in range(oob_n)]
        else:
            oob = read_int32cdp(r, externally_compressed, _depth + 1)
        if n_bits == 0 and len(oob) == n:
            return oob          # 10.2.1: everything written out-of-band
        return arithmetic_decode(n, words, n_bits, ctx, oob)

    if codec == CODEC_BITLENGTH:
        return bitlength_decode(n, words, n_bits)

    # Null CODEC: no decoding rules beyond "CodeText"; values are the raw words.
    if len(words) < n:
        raise JTFormatError("Null CODEC: fewer CodeText words than values")
    return [to_i32(w) for w in words[:n]]


MTF_WINDOW = 16      # 10.2.1: window of the 16 most recently seen values
MTF_ESCAPE = -1      # offset marking "new value"; see mtf_decode


def mtf_decode(n: int, values: list[int], offsets: list[int]) -> list[int]:
    """Move-to-Front pseudo-CODEC (10.2.1 prose description).

    The spec describes the encoder only: a new value is appended to the
    "values" stream and an escape goes to "offsets"; a value already in the
    16-entry window emits its offset and moves to the front. The escape
    code is not stated; in the UR5 file -1 occurs exactly len(values)
    times, and decoding with escape = -1, front = offset 0 reproduces the
    Annex C topology hashes.
    """
    if len(offsets) != n:
        raise JTFormatError(f"MTF: {len(offsets)} offsets for {n} values")
    window: list[int] = []
    out: list[int] = []
    vi = 0
    for off in offsets:
        if off == MTF_ESCAPE:
            if vi >= len(values):
                raise JTFormatError("MTF: ran out of window values")
            v = values[vi]
            vi += 1
        else:
            if not 0 <= off < len(window):
                raise JTFormatError(f"MTF: offset {off} outside window of {len(window)}")
            v = window.pop(off)
        window.insert(0, v)
        del window[MTF_WINDOW:]
        out.append(v)
    return out


def unpack_residuals(res: list[int], pred: str) -> np.ndarray:
    """CodecDriver::unpackResiduals (Annex B.1.3): the first 4 values are primers."""
    vals = np.array(res, dtype=np.int64)
    if pred == PRED_NULL or len(vals) <= 4:
        return vals.astype(np.int32)
    out = vals.copy()
    if pred == PRED_LAG1:
        # out[i] = res[i] + out[i-1] for i >= 4  ->  cumulative sum from index 3
        out[3:] = np.cumsum(vals[3:])
    elif pred == PRED_XOR1:
        for i in range(4, len(out)):
            out[i] = vals[i] ^ out[i - 1]
    # Wrap to 32-bit two's complement like the C++ Int32 arithmetic.
    return ((out + (1 << 31)) % (1 << 32) - (1 << 31)).astype(np.int32)


def read_vec_i32(r: BinaryReader, pred: str = PRED_NULL, externally_compressed: bool = False) -> np.ndarray:
    """VecI32{Int32CDP, <pred>}: decode the packet, then undo the predictor."""
    return unpack_residuals(read_int32cdp(r, externally_compressed), pred)
