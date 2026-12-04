import numpy as np

from jtreader.lsg import build_tree, parse_lsg, parse_lsg_data
from jtreader.file import JTFile

from conftest import UR5_JT
from lsg_builder import (element, eoe, instance, int_atom, metadata, part, partition, property_table,
                         string_atom, transform, tristrip_shape)


def small_lsg() -> bytes:
    """Partition(1) -> MetaData(2, mm) -> Instance(3, T=(100,0,0)) -> Part(4) -> Shape(5)."""
    graph = (element("Partition", 1, partition([2]))
             + element("MetaData", 2, metadata([3]))
             + element("Instance", 3, instance(4, attrs=[6]))
             + element("Part", 4, part([5], attrs=[7]))
             + element("TriStripSetShape", 5, tristrip_shape())
             + element("GeometricTransformAttribute", 6, transform((100, 0, 0)))
             + element("GeometricTransformAttribute", 7, transform((0, 0, 50), rot_z90=True)))
    atoms = (element("StringPropertyAtom", 10, string_atom("JT_PROP_MEASUREMENT_UNITS"))
             + element("StringPropertyAtom", 11, string_atom("millimeters"))
             + element("StringPropertyAtom", 12, string_atom("JT_PROP_NAME"))
             + element("StringPropertyAtom", 13, string_atom("Arm.part;0;0:"))
             + element("StringPropertyAtom", 14, string_atom("Level"))
             + element("IntegerPropertyAtom", 15, int_atom(3)))
    table = property_table({2: [(10, 11)], 3: [(12, 13)], 4: [(14, 15)]})
    return graph + eoe() + atoms + eoe() + table


def test_parse_small_lsg():
    lsg = parse_lsg_data(small_lsg(), 0)
    assert not lsg.problems
    assert lsg.order == [1, 2, 3, 4, 5, 6, 7]
    assert lsg.properties_of(4) == {"Level": 3}


def test_tree_transforms_units_and_names():
    root, parts, units = build_tree(parse_lsg_data(small_lsg(), 0))
    assert units == "millimeters"
    assert len(parts) == 1
    p = parts[0]
    assert p.name == "Arm.part"                       # from the Instance's JT_PROP_NAME
    np.testing.assert_allclose(p.position, [0.1, 0, 0.05])   # mm -> m, parent then local
    np.testing.assert_allclose(p.world_transform[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    assert len(p.shapes) == 1 and p.shapes[0].units_scale == 1e-3


def test_unknown_and_broken_elements_are_skipped(caplog):
    from jtreader.binary import GUID
    bogus = GUID(0x12345678, 1, 2, b"\x00" * 8)
    data = (element("Partition", 1, partition([2])) + element(bogus, 50, b"\x01\x02\x03")
            + element("MetaData", 2, b"\x01")  # truncated -> decode error
            + eoe() + eoe() + property_table({}))
    lsg = parse_lsg_data(data, 0)
    assert lsg.elements[50].kind == "Unknown"
    assert any("MetaData element 2" in p for p in lsg.problems)
    root, parts, _ = build_tree(lsg)
    assert root is not None and parts == []


def test_truncated_lsg_does_not_raise():
    data = small_lsg()[:200]
    lsg = parse_lsg_data(data, 0)
    assert lsg.problems


def test_ur5_lsg(ur5_dir):
    jt = JTFile.from_bytes(UR5_JT.read_bytes())
    lsg = parse_lsg(jt)
    assert lsg.problems == []
    root, parts, units = build_tree(lsg)
    assert units == "millimeters"
    assert len(parts) == 18
    # 38 shape nodes; 3 are lower LOD alternatives of cylinder1 -> 35 (= 35 Shape LOD0 segments)
    assert sum(len(p.shapes) for p in parts) == 35
    for p in parts:   # all transforms are rigid
        assert abs(np.linalg.det(p.world_transform[:3, :3]) - 1) < 1e-6
