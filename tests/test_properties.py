import struct

from jtreader.binary import BinaryReader
from jtreader.properties import (clean_name, get_prop, parse_info_segment, parse_late_loaded_atom,
                                 parse_meta_data_segment, parse_property_table, units_scale)

from lsg_builder import element, eoe, guid_bytes, mb, string_atom
from jtreader.properties import PROPERTY_PROXY_TYPE
from jtreader.binary import GUID


def test_units():
    assert units_scale("millimeters") == 1e-3
    assert units_scale("Millimeters") == 1e-3   # spec 11.9.3: first letter may be upper case
    assert units_scale("inches") == 0.0254
    assert units_scale("furlongs") is None and units_scale(None) is None


def test_names_and_hidden_keys():
    assert clean_name("BASE.asm;0;0:") == "BASE.asm"
    assert get_prop({"Name::": "x"}, "Name") == "x"
    assert get_prop({"Name": "y"}, "Name") == "y"


def test_property_table():
    data = struct.pack("<hi", 1, 2) + struct.pack("<iiii", 5, 10, 11, 0) + struct.pack("<ii", 6, 0)
    assert parse_property_table(BinaryReader(data)) == {5: [(10, 11)], 6: []}


def test_late_loaded_with_and_without_reserved():
    g = GUID.parse("{716B0D15-0BF5-11EC-8000-CC44A3087EF6}")
    body = b"\x02" + struct.pack("<I", 0x40000000) + b"\x02" + guid_bytes(g) + struct.pack("<ii", 7, 0)
    for extra in (b"", struct.pack("<i", 1)):
        ll = parse_late_loaded_atom(BinaryReader(body + extra))
        assert ll.segment_id == g and ll.segment_type == 7


def test_property_proxy_segment():
    body = b"\x01" + mb("Name::") + b"\x01" + mb("lnk1") + mb("Count") + b"\x02" + struct.pack("<i", 3)
    body += mb("W") + b"\x03" + struct.pack("<f", 1.5) + mb("")
    data = element(PROPERTY_PROXY_TYPE, 0, body, base_type=9) + eoe()
    assert parse_meta_data_segment(data, 0) == {"Name::": "lnk1", "Count": 3, "W": 1.5}


def test_info_segment_as_string_atoms():
    data = (element("StringPropertyAtom", 1, string_atom("JT_PROP_X")) +
            element("StringPropertyAtom", 2, string_atom("1.0")) + eoe())
    assert parse_info_segment(data, 0) == {"JT_PROP_X": "1.0"}
