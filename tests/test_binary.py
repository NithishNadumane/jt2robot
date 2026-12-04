import struct

import numpy as np
import pytest

from jtreader.binary import GUID, BinaryReader, JTFormatError, LSB_FIRST, MSB_FIRST


def test_basic_types_both_byte_orders():
    for order, e in ((LSB_FIRST, "<"), (MSB_FIRST, ">")):
        data = struct.pack(e + "BHIQhiqfd", 1, 2, 3, 4, -5, -6, -7, 1.5, 2.25)
        r = BinaryReader(data, order)
        assert [r.u8(), r.u16(), r.u32(), r.u64(), r.i16(), r.i32(), r.i64()] == [1, 2, 3, 4, -5, -6, -7]
        assert r.f32() == 1.5 and r.f64() == 2.25
        assert r.remaining == 0


def test_strings_and_vectors():
    data = struct.pack("<i", 3) + b"abc" + struct.pack("<i", 2) + "hé".encode("utf-16-le")
    data += struct.pack("<i3f", 3, 1, 2, 3)
    r = BinaryReader(data)
    assert r.string() == "abc"
    assert r.mbstring() == "hé"
    np.testing.assert_array_equal(r.vec_f32(), [1, 2, 3])


def test_matrix_row_major():
    vals = list(range(16))
    m = BinaryReader(struct.pack(">16f", *vals), MSB_FIRST).mx4_f32()
    assert m[0, 1] == 1 and m[1, 0] == 4


def test_guid_roundtrip_text():
    text = "{881CB073-6A2F-4780-A431-DE4A64C07AF8}"
    g = GUID.parse(text)
    assert str(g) == text
    # Spec example form with 2-digit groups parses to the same structure.
    assert GUID.parse("{3F2504E0-4F89-11D3-9A-0C-03-05-E8-2C-33-01}") == GUID.parse(
        "{3F2504E0-4F89-11D3-9A0C-0305E82C3301}")


def test_read_past_end_raises():
    with pytest.raises(JTFormatError):
        BinaryReader(b"\x00\x01").u32()
    with pytest.raises(JTFormatError):
        BinaryReader(b"x", 7)
