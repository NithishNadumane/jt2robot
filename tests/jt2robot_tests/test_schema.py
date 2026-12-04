"""robot.yaml models: validation, JSON Schema, YAML round trip."""

from __future__ import annotations

import json

import pytest
import yaml
from pydantic import ValidationError

from jt2robot.robot_yaml import dump, load, save
from jt2robot.schema import (Joint, JointSource, Link, Robot, RobotDescription, SourceInfo,
                             json_schema)

from .conftest import ROOT


def _desc(**kw) -> RobotDescription:
    links = kw.pop("links", [Link(name="a"), Link(name="b")])
    joints = kw.pop("joints", [Joint(name="j", type="revolute", parent="a", child="b",
                                     source=JointSource(method="manual"), confidence=1.0)])
    return RobotDescription(robot=Robot(name="r", base_link="a", source=SourceInfo(file="x.jt")),
                            links=links, joints=joints, **kw)


def test_valid_tree_has_no_errors():
    assert _desc().check() == []


def test_check_finds_structural_errors():
    bad = _desc(joints=[Joint(name="j", type="fixed", parent="a", child="zz",
                              source=JointSource(method="manual"), confidence=1)])
    assert any("unknown link 'zz'" in e for e in bad.check())
    assert any("base_link" in e for e in _desc(links=[Link(name="b")]).check())


def test_unknown_keys_and_bad_values_rejected():
    with pytest.raises(ValidationError):
        Link(name="a", colour="red")
    with pytest.raises(ValidationError):
        Joint(name="j", type="hinge", parent="a", child="b",
              source=JointSource(method="manual"), confidence=1)
    with pytest.raises(ValidationError):
        Joint(name="j", type="fixed", parent="a", child="b",
              source=JointSource(method="manual"), confidence=2)


def test_yaml_round_trip(tmp_path):
    d = _desc()
    p = save(d, tmp_path / "robot.yaml")
    assert p.read_text(encoding="utf-8").startswith("# robot.yaml")
    assert load(p) == d


def test_load_rejects_broken_tree(tmp_path):
    d = _desc()
    data = yaml.safe_load(dump(d))
    data["robot"]["base_link"] = "nope"
    (tmp_path / "r.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="base_link"):
        load(tmp_path / "r.yaml")


def test_schema_file_is_up_to_date():
    on_disk = json.loads((ROOT / "schema" / "robot.schema.json").read_text(encoding="utf-8"))
    assert on_disk == json_schema(), "run: python -m jt2robot schema"


def test_dump_validates_against_json_schema():
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate(yaml.safe_load(dump(_desc())), json_schema())
