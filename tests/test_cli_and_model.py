import io

import numpy as np

from jtreader import read_jt
from jtreader.cli import main, print_inspect
from jtreader.model import Mesh


def test_mesh_bbox():
    m = Mesh(np.array([[0, 0, 0], [1, 2, 3.0]]), np.zeros((0, 3), int))
    lo, hi = m.bbox
    assert list(hi) == [1, 2, 3]


def test_cli_missing_file(capsys, tmp_path):
    assert main(["inspect", str(tmp_path / "nope.jt")]) == 2
    assert "does not exist" in capsys.readouterr().err


def test_read_and_inspect_ur5(ur5_dir):
    model = read_jt(ur5_dir)
    assert model.version == "10.0"
    buf = io.StringIO()
    print_inspect(model, buf)
    text = buf.getvalue()
    assert "Version      : 10.0" in text and "<- LSG" in text and "Kinematics" in text
