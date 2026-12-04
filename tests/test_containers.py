import zipfile

import pytest

from jtreader.containers import ContainerError, open_source


def test_plain_jt(tmp_path):
    p = tmp_path / "a.jt"
    p.write_bytes(b"jt")
    src = open_source(p)
    assert src.jt_name == "a.jt" and src.jt_bytes == b"jt" and not src.side_files


def test_cojt_folder_picks_named_jt_and_side_files(tmp_path):
    d = tmp_path / "Robot.cojt"
    d.mkdir()
    (d / "other.jt").write_bytes(b"o")
    (d / "Robot.jt").write_bytes(b"main")
    (d / "kin_graph.xml").write_bytes(b"<x/>")
    (d / "preview.bmp").write_bytes(b"BM")
    src = open_source(d)
    assert src.jt_name == "Robot.jt" and src.jt_bytes == b"main"
    assert src.other_jt == ["other.jt"]
    assert set(src.side_files) == {"kin_graph.xml"}


def test_zip_with_cojt_folder(tmp_path):
    z = tmp_path / "Robot_cojt.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("Robot.cojt/Robot.jt", b"main")
        zf.writestr("Robot.cojt/motionparameters.e", b"x ;")
        zf.writestr("Robot.cojt/sub/part.jt", b"p")
    src = open_source(z)
    assert src.jt_name == "Robot.jt" and src.jt_bytes == b"main"
    assert set(src.side_files) == {"motionparameters.e"}


def test_errors(tmp_path):
    with pytest.raises(ContainerError):
        open_source(tmp_path / "missing.jt")
    with pytest.raises(ContainerError):
        open_source(tmp_path)  # empty folder


def test_ur5_folder(ur5_dir):
    src = open_source(ur5_dir)
    assert src.jt_name == "UR5.jt"
    assert {"kin_graph.xml", "motionparameters.e", "TuneData.xml"} <= set(src.side_files)
