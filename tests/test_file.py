import uuid

import pytest

from jtreader.binary import JTFormatError
from jtreader.file import JTFile, parse_header

from conftest import UR5_JT, build_jt


@pytest.mark.parametrize("major", [9, 10])
@pytest.mark.parametrize("endian", ["<", ">"])
def test_synthetic_header_and_toc(major, endian):
    ids = [uuid.uuid4() for _ in range(3)]
    data = build_jt([(ids[0], 1, b"lsg", 1), (ids[1], 7, b"shape", 1), (ids[2], 4, b"meta", 1)],
                    major=major, endian=endian)
    jt = JTFile.from_bytes(data)
    assert jt.header.major == major
    assert jt.header.byte_order == (0 if endian == "<" else 1)
    assert [e.segment_type for e in jt.toc] == [1, 7, 4]
    assert jt.lsg_entry is jt.toc[0]
    assert str(jt.header.lsg_segment_id) == "{" + str(ids[0]).upper() + "}"


def test_not_a_jt_file():
    with pytest.raises(JTFormatError):
        parse_header(b"PK\x03\x04" + b"\x00" * 200)


def test_bad_toc_entry_is_skipped(caplog):
    sid = uuid.uuid4()
    data = bytearray(build_jt([(sid, 1, b"x", 1)]))
    # Corrupt the segment offset of the only TOC entry (U64 after the 16-byte GUID).
    toc = 80 + 1 + 4 + 8 + 16
    data[toc + 4 + 16: toc + 4 + 24] = (10**9).to_bytes(8, "little")
    jt = JTFile.from_bytes(bytes(data))
    assert jt.toc == []
    assert "outside the file" in caplog.text


def test_ur5_header(ur5_dir):
    jt = JTFile.from_bytes(UR5_JT.read_bytes())
    h = jt.header
    assert (h.major, h.minor, h.byte_order) == (10, 0, 0)
    assert h.toc_offset == 109
    assert len(jt.toc) == 75
    assert jt.lsg_entry is not None and jt.lsg_entry.segment_type == 1
