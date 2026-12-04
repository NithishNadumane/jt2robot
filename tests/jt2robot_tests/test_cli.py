"""`python -m jt2robot convert|schema`."""

from __future__ import annotations

import io
import json

from jt2robot.cli import main
from jt2robot.robot_yaml import load

from .conftest import UR5, UR5_HINTS


def test_convert_writes_robot_yaml(tmp_path, ur5_model):
    out = io.StringIO()
    rc = main(["convert", str(UR5), "--hints", str(UR5_HINTS), "-o", str(tmp_path)], out=out)
    assert rc == 0, out.getvalue()
    text = out.getvalue()
    assert "kinematics from tecnomatix" in text and "shoulder_lift_joint" in text
    desc = load(tmp_path / "robot.yaml")
    assert len(desc.joints) == 6 and desc.robot.source.hints_file.endswith("ur5.hints.yaml")
    assert all((tmp_path / l.visual.mesh).exists() for l in desc.links)
    assert "max deviation 0.0000 mm" in text


def test_convert_missing_file(tmp_path):
    out = io.StringIO()
    assert main(["convert", str(tmp_path / "nope.jt"), "-o", str(tmp_path)], out=out) == 2
    assert "error" in out.getvalue()


def test_schema_command(tmp_path):
    p = tmp_path / "s.json"
    assert main(["schema", "-o", str(p)], out=io.StringIO()) == 0
    assert json.loads(p.read_text())["title"] == "robot.yaml"
