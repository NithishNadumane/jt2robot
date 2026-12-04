import uuid

from jtreader.file import JTFile
from jtreader.segments import list_segments, segment_data, segment_type_name

from conftest import UR5_JT, build_jt

PAYLOAD = b"element data " * 50


def test_compression_variants():
    segs = [(uuid.uuid4(), 1, PAYLOAD, 3),   # LZMA (v10)
            (uuid.uuid4(), 4, PAYLOAD, 2),   # ZLIB (v8/v9)
            (uuid.uuid4(), 3, PAYLOAD, 1),   # compressible type, stored raw
            (uuid.uuid4(), 7, PAYLOAD, 1)]   # Shape LOD: never compressed
    jt = JTFile.from_bytes(build_jt(segs))
    infos = []
    for e in jt.toc:
        data, info = segment_data(jt, e)
        assert data == PAYLOAD
        assert not info.problems
        infos.append(info)
    assert [(i.compressed, i.algorithm) for i in infos] == [
        (True, "lzma"), (True, "zlib"), (False, "none"), (False, "none")]


def test_corrupt_payload_does_not_raise(caplog):
    sid = uuid.uuid4()
    data = bytearray(build_jt([(sid, 1, PAYLOAD, 3)]))
    data[-20:] = b"\xff" * 20  # damage the end of the xz stream
    jt = JTFile.from_bytes(bytes(data))
    infos = list_segments(jt)
    assert infos[0].data_size is None
    assert any("decompression failed" in p for p in infos[0].problems)


def test_unknown_segment_type_is_listed():
    jt = JTFile.from_bytes(build_jt([(uuid.uuid4(), 99, b"???", 1)]))
    info = list_segments(jt)[0]
    assert info.type_name == "Unknown(99)"
    assert "unknown segment type 99" in info.problems


def test_type_names():
    assert segment_type_name(1) == "Logical Scene Graph"
    assert segment_type_name(16) == "Shape LOD9"


def test_ur5_all_segments_decode(ur5_dir):
    jt = JTFile.from_bytes(UR5_JT.read_bytes())
    infos = list_segments(jt)
    assert len(infos) == 75
    assert all(not i.problems and i.data_size is not None for i in infos)
    lsg = next(i for i in infos if i.header.segment_type == 1)
    assert lsg.compressed and lsg.algorithm == "lzma" and lsg.data_size == 64383
