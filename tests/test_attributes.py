import struct

import numpy as np

from jtreader.attributes import parse_geometric_transform, parse_material
from jtreader.binary import BinaryReader

from lsg_builder import transform


def test_translation_goes_to_last_column():
    m = parse_geometric_transform(BinaryReader(transform((10, 20, 30))))
    np.testing.assert_allclose(m[:3, 3], [10, 20, 30])
    np.testing.assert_allclose(m[3], [0, 0, 0, 1])


def test_rotation_convention():
    # Stored row-vector matrix maps x -> y; column form must do the same.
    m = parse_geometric_transform(BinaryReader(transform(rot_z90=True)))
    np.testing.assert_allclose(m @ [1, 0, 0, 1], [0, 1, 0, 1], atol=1e-12)


def test_identity_when_mask_empty():
    body = b"\x01\x08" + struct.pack("<II", 0, 0) + b"\x01" + struct.pack("<H", 0)
    np.testing.assert_array_equal(parse_geometric_transform(BinaryReader(body)), np.eye(4))


def test_material():
    body = b"\x01\x08" + struct.pack("<II", 0, 0) + b"\x01" + struct.pack("<H", 0)
    body += struct.pack("<16f", *([0.1] * 4 + [0.5, 0.6, 0.7, 1.0] + [0] * 8)) + struct.pack("<3f", 10, 0.2, 1)
    mat = parse_material(BinaryReader(body))
    np.testing.assert_allclose(mat.diffuse, (0.5, 0.6, 0.7, 1.0), rtol=1e-6)
    assert mat.shininess == 10
