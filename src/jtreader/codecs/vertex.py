"""Vertex coordinate / normal arrays, uniform quantization and the Deering normal codec.

Spec references (JT File Format Reference 10.6):
  10.2.3   Compressed Vertex Coordinate Array (Figure 137)
  10.2.4   Compressed Vertex Normal Array (Figure 138)
  10.2.9   Point Quantizer Data; 10.2.12 Uniform Quantizer Data (Figure 146)
  10.3.1   Uniform Data Quantization (encoder; decoding is its inverse)
  10.3.4   Deering Normal CODEC; Annex B.4.2 DeeringNormalCodec::convertCodeToVec
  Annex C  hashes stored after each array (checked; mismatch -> warning)
"""

from __future__ import annotations

import logging

import numpy as np

from ..binary import BinaryReader, JTFormatError
from .hashing import hash32
from .int32cdp import PRED_LAG1, PRED_NULL, read_int32cdp, unpack_residuals

log = logging.getLogger(__name__)

PSI_MAX = 0.615479709    # Annex B.4.1 fPsiMax


def _float_bits(ints: np.ndarray) -> np.ndarray:
    return (np.asarray(ints, dtype=np.int64) & 0xFFFFFFFF).astype(np.uint32).view(np.float32)


def dequantize(codes: np.ndarray, vmin: float, vmax: float, n_bits: int) -> np.ndarray:
    """Inverse of 10.3.1: value = min + code * (max - min) / iMaxCode."""
    max_code = (1 << n_bits) - 1 if n_bits < 32 else 0xFFFFFFFF
    codes = np.asarray(codes, dtype=np.int64) & 0xFFFFFFFF
    return vmin + codes.astype(np.float64) * ((vmax - vmin) / max_code)


def read_vertex_coords(r: BinaryReader) -> np.ndarray:
    """Compressed Vertex Coordinate Array (10.2.3). Returns (N, 3) float64."""
    n = r.i32()
    n_comp = r.u8()
    if n_comp != 3:
        raise JTFormatError(f"vertex coordinates with {n_comp} components (only 3 is legal)")
    quant = [(r.f32(), r.f32(), r.u8()) for _ in range(3)]   # Point Quantizer Data
    bits = {q[2] for q in quant}
    if len(bits) != 1:
        raise JTFormatError("point quantizer components have different bit counts")
    arrays = [unpack_residuals(read_int32cdp(r), PRED_LAG1) for _ in range(3)]
    stored = r.u32()
    if hash32_chain(arrays) != stored:
        log.warning("vertex coordinate hash mismatch")
    for a in arrays:
        if len(a) != n:
            raise JTFormatError(f"vertex coordinate array has {len(a)} values, expected {n}")
    if quant[0][2] == 0:
        cols = [_float_bits(a).astype(np.float64) for a in arrays]
    else:
        cols = [dequantize(a, q[0], q[1], q[2]) for a, q in zip(arrays, quant)]
    return np.stack(cols, axis=1) if n else np.zeros((0, 3))


def hash32_chain(arrays: list[np.ndarray]) -> int:
    u = 0
    for a in arrays:
        u = hash32(a, u)
    return u


def deering_to_vectors(codes: np.ndarray, n_bits: int) -> np.ndarray:
    """Annex B.4.2 convertCodeToVec for every code; returns (N, 3) float64."""
    codes = np.asarray(codes, dtype=np.int64) & 0xFFFFFFFF
    mask = (1 << n_bits) - 1
    sextant = (codes >> (2 * n_bits + 3)) & 0x7
    octant = (codes >> (2 * n_bits)) & 0x7
    theta = ((codes >> n_bits) & mask) + (sextant & 1)   # sextants 1, 3, 5: theta += 1
    psi = codes & mask
    rng = float(1 << n_bits)
    f_theta = np.arcsin(np.tan(PSI_MAX * (rng - theta) / rng))
    f_psi = PSI_MAX * (psi / rng)
    xx = np.cos(f_theta) * np.cos(f_psi)
    yy = np.sin(f_psi)
    zz = np.sin(f_theta) * np.cos(f_psi)
    x, y, z = xx.copy(), yy.copy(), zz.copy()
    s = sextant
    # case 1: mirror about x=z        z = xx; x = zz
    x = np.where(s == 1, zz, x); z = np.where(s == 1, xx, z)
    # case 2: rotate CW               z = xx; x = yy; y = zz
    x = np.where(s == 2, yy, x); y = np.where(s == 2, zz, y); z = np.where(s == 2, xx, z)
    # case 3: mirror about x=y        y = xx; x = yy
    x = np.where(s == 3, yy, x); y = np.where(s == 3, xx, y)
    # case 4: rotate CCW              y = xx; z = yy; x = zz
    x = np.where(s == 4, zz, x); y = np.where(s == 4, xx, y); z = np.where(s == 4, yy, z)
    # case 5: mirror about y=z        z = yy; y = zz
    y = np.where(s == 5, zz, y); z = np.where(s == 5, yy, z)
    x = np.where(octant & 4, x, -x)
    y = np.where(octant & 2, y, -y)
    z = np.where(octant & 1, z, -z)
    return np.stack([x, y, z], axis=1)


def read_vertex_normals(r: BinaryReader) -> np.ndarray:
    """Compressed Vertex Normal Array (10.2.4). Returns (N, 3) float64 unit vectors."""
    n = r.i32()
    n_comp = r.u8()
    qbits = r.u8()
    if qbits == 0:
        # Figure 138 "VecU32{Int32CDP}": no predictor (the prose mentions Lag1,
        # but only the unpredicted values reproduce the stored hash on UR5).
        arrays = [unpack_residuals(read_int32cdp(r), PRED_NULL) for _ in range(n_comp)]
        stored = r.u32()
        if hash32_chain(arrays) != stored:
            log.warning("vertex normal hash mismatch")
        normals = np.stack([_float_bits(a).astype(np.float64) for a in arrays], axis=1)
    else:
        if qbits > 13:
            raise JTFormatError(f"normal quantization bits {qbits} > 13")
        codes = unpack_residuals(read_int32cdp(r), PRED_NULL)
        stored = r.u32()
        if hash32(codes) != stored:
            log.warning("vertex normal (Deering) hash mismatch")
        normals = deering_to_vectors(codes, qbits)
    if len(normals) != n:
        raise JTFormatError(f"normal array has {len(normals)} entries, expected {n}")
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.where(lens > 0, lens, 1.0)


