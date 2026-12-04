"""Annex C hashing (Bob Jenkins' lookup2), used to validate decoded data.

Spec references: 11.7 Hash Value; Annex C hash(), hash2() (= hash32),
hash3() (= jthash16).

hash2() is not printed in Annex C. It is Bob Jenkins' lookup2 ``hash2``:
words are added three at a time and the *word count* is added to ``c``
(Annex C's comment says it equals hash() "except that the length has to be
measured in ub4s"). Checked on the UR5 file: this reproduces the stored
Vertex Coordinate Hash; adding the byte count (4 x words) does not.
"""

from __future__ import annotations

import numpy as np

M32 = 0xFFFFFFFF


def _mix(a: int, b: int, c: int) -> tuple[int, int, int]:
    a = (a - b - c) & M32; a ^= c >> 13
    b = (b - c - a) & M32; b ^= (a << 8) & M32
    c = (c - a - b) & M32; c ^= b >> 13
    a = (a - b - c) & M32; a ^= c >> 12
    b = (b - c - a) & M32; b ^= (a << 16) & M32
    c = (c - a - b) & M32; c ^= b >> 5
    a = (a - b - c) & M32; a ^= c >> 3
    b = (b - c - a) & M32; b ^= (a << 10) & M32
    c = (c - a - b) & M32; c ^= b >> 15
    return a, b, c


def hash_bytes(k: bytes, initval: int = 0) -> int:
    """Annex C ``hash()`` over a byte string."""
    length = len(k)
    a = b = 0x9E3779B9
    c = initval & M32
    i = 0
    n = length
    while n >= 12:
        a = (a + int.from_bytes(k[i:i + 4], "little")) & M32
        b = (b + int.from_bytes(k[i + 4:i + 8], "little")) & M32
        c = (c + int.from_bytes(k[i + 8:i + 12], "little")) & M32
        a, b, c = _mix(a, b, c)
        i += 12
        n -= 12
    c = (c + length) & M32
    t = k[i:]
    # fall-through switch of Annex C
    if n >= 11: c = (c + (t[10] << 24)) & M32
    if n >= 10: c = (c + (t[9] << 16)) & M32
    if n >= 9: c = (c + (t[8] << 8)) & M32
    if n >= 8: b = (b + (t[7] << 24)) & M32
    if n >= 7: b = (b + (t[6] << 16)) & M32
    if n >= 6: b = (b + (t[5] << 8)) & M32
    if n >= 5: b = (b + t[4]) & M32
    if n >= 4: a = (a + (t[3] << 24)) & M32
    if n >= 3: a = (a + (t[2] << 16)) & M32
    if n >= 2: a = (a + (t[1] << 8)) & M32
    if n >= 1: a = (a + t[0]) & M32
    a, b, c = _mix(a, b, c)
    return c


def hash32(words, initval: int = 0) -> int:
    """Annex C ``hash32`` = lookup2 ``hash2`` over 32-bit values."""
    k = [int(x) & M32 for x in np.asarray(words, dtype=np.int64).ravel()]
    length = len(k)
    a = b = 0x9E3779B9
    c = initval & M32
    i = 0
    n = length
    while n >= 3:
        a = (a + k[i]) & M32
        b = (b + k[i + 1]) & M32
        c = (c + k[i + 2]) & M32
        a, b, c = _mix(a, b, c)
        i += 3
        n -= 3
    c = (c + length) & M32
    if n >= 2: b = (b + k[i + 1]) & M32
    if n >= 1: a = (a + k[i]) & M32
    a, b, c = _mix(a, b, c)
    return c


def hash16(shorts, initval: int = 0) -> int:
    """Annex C ``jthash16`` / ``hash3`` over an array of 16-bit values."""
    k = [int(x) & 0xFFFF for x in shorts]
    length = len(k)
    a = b = 0x9E3779B9
    c = initval & M32
    i = 0
    n = length
    while n >= 6:
        a = (a + k[i] + (k[i + 1] << 16)) & M32
        b = (b + k[i + 2] + (k[i + 3] << 16)) & M32
        c = (c + k[i + 4] + (k[i + 5] << 16)) & M32
        a, b, c = _mix(a, b, c)
        i += 6
        n -= 6
    c = (c + length) & M32
    t = k[i:]
    if n >= 5: c = (c + (t[4] << 16)) & M32
    if n >= 4: b = (b + (t[3] << 16)) & M32
    if n >= 3: b = (b + t[2]) & M32
    if n >= 2: a = (a + (t[1] << 16)) & M32
    if n >= 1: a = (a + t[0]) & M32
    a, b, c = _mix(a, b, c)
    return c
