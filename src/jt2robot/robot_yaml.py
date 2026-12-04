"""Read and write robot.yaml (validated against the pydantic models)."""

from __future__ import annotations

from pathlib import Path

import yaml

from .schema import RobotDescription

HEADER = """\
# robot.yaml: single source of truth for this robot (written by jt2robot).
# Units: metres, radians, kg, seconds. Joint origins follow URDF (child frame in
# parent frame, rpy fixed-axis). Joint value 0 = zero pose; `home` = joint value
# of the source CAD pose. Values not read from the JT are tagged in `source`
# (e.g. "hint: ..."). Schema: schema/robot.schema.json
"""


class _Dumper(yaml.SafeDumper):
    pass


def _list(d: yaml.SafeDumper, data: list):
    flow = all(isinstance(x, (int, float, str, bool)) or x is None for x in data) and len(data) <= 6
    # Long string lists (part paths) read better one per line.
    if flow and any(isinstance(x, str) and len(x) > 20 for x in data):
        flow = False
    return d.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flow)


_Dumper.add_representer(list, _list)


def dump(desc: RobotDescription) -> str:
    data = desc.model_dump(mode="json", exclude_none=False)
    return HEADER + yaml.dump(data, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=100)


def save(desc: RobotDescription, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(dump(desc), encoding="utf-8")
    return p


def load(path: str | Path) -> RobotDescription:
    """Load and validate robot.yaml (exporters call only this)."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    desc = RobotDescription.model_validate(data)
    errs = desc.check()
    if errs:
        raise ValueError(f"{path}: " + "; ".join(errs))
    return desc
