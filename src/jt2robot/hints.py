"""Hint files: values a JT file does not carry (efforts, masses, mount points).

Format: see ``hints/ur5.hints.yaml``. Joint and link keys may be the source
name (e.g. ``Shoulder``, ``BASE``), the robot.yaml name, or a controller name
(``j2``). By default a hint never overrides a value read from the JT (a conflict
becomes a note); list a field in ``override`` to make the hint win (the JT value
is still recorded in a note). ``name`` renames a link or joint in robot.yaml.

Structure for files without kinematics data (used only when the JT has no
Tecnomatix kinematics, or with ``--ignore-kinematics``):

- ``links.<key>.parts``: which JT parts / assembly nodes form the link (node
  names with or without extension, or ``fnmatch`` patterns on the part path).
- ``joints.<key>.parent`` / ``child`` (link keys or robot.yaml names) and
  ``type``: a hint joint. Its axis, first match wins:
  ``axis`` + ``axis_point`` (exact) > ``dh`` row (exact, from the DH chain placed
  by top-level ``dh.base``) > ``axis_point`` (position; direction from geometry)
  > ``axis`` (direction; position from geometry) > geometry. Each joint records
  which one was used (``axis_source``).
- ``base_link``: the grounded link (otherwise found from the joints / geometry).
- ``extends``: another hints file (relative path) whose content this one
  extends; mappings are merged key by key, lists are replaced.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .schema import Vec3


class _H(BaseModel):
    model_config = ConfigDict(extra="forbid")


OVERRIDABLE = ("lower", "upper", "velocity", "effort", "max_acceleration", "damping", "friction",
               "home")   # home: joint value of the stored geometry (vs. the Tecnomatix homePose)


class DHHint(_H):
    """Denavit-Hartenberg row of one joint (metres, radians). The joint variable at
    the stored pose is the joint's ``home`` value (added to theta, or to d for a
    prismatic joint)."""
    d: float = 0.0
    a: float = 0.0
    alpha: float = 0.0
    theta: float = 0.0                   # constant offset of the joint variable


class DHFrame(_H):
    xyz: Vec3 = (0.0, 0.0, 0.0)          # m, JT world frame
    rpy: Vec3 = (0.0, 0.0, 0.0)          # rad, URDF roll/pitch/yaw


class DHSettings(_H):
    """Where the DH chain lives: frame 0 (base) in the JT world frame, at the stored
    pose, and the convention of the ``dh`` rows (standard = Denavit-Hartenberg 1955
    as used by UR; modified = Craig)."""
    convention: str = "standard"
    base: DHFrame = Field(default_factory=DHFrame)

    @field_validator("convention")
    @classmethod
    def _conv(cls, v: str) -> str:
        if v not in ("standard", "modified"):
            raise ValueError("dh.convention must be 'standard' or 'modified'")
        return v


class JointHint(_H):
    name: str | None = None              # robot.yaml name (rename)
    # structure (hint joints; ignored when the JT has kinematics data)
    type: str | None = None              # revolute / prismatic / fixed / continuous
    parent: str | None = None
    child: str | None = None
    axis: Vec3 | None = None             # direction (world, stored pose); sign is kept
    axis_point: Vec3 | None = None       # m, world, stored pose; with axis: used as is
    dh: DHHint | None = None             # DH row: axis from the DH chain (see Hints.dh)
    home: float | None = None            # joint value of the stored geometry
    override: list[str] = Field(default_factory=list)   # fields where the hint beats the JT
    note: str | None = None              # copied into robot.yaml notes
    effort: float | None = Field(default=None, ge=0)
    velocity: float | None = Field(default=None, ge=0)
    lower: float | None = None
    upper: float | None = None
    max_acceleration: float | None = Field(default=None, ge=0)
    damping: float | None = None
    friction: float | None = None

    @field_validator("override")
    @classmethod
    def _known_fields(cls, v: list[str]) -> list[str]:
        bad = [f for f in v if f not in OVERRIDABLE]
        if bad:
            raise ValueError(f"cannot override {bad}; allowed: {list(OVERRIDABLE)}")
        return v

    @field_validator("type")
    @classmethod
    def _known_type(cls, v: str | None) -> str | None:
        if v is not None and v not in ("revolute", "continuous", "prismatic", "fixed"):
            raise ValueError(f"unknown joint type {v!r}")
        return v

    @property
    def structural(self) -> bool:
        return self.parent is not None and self.child is not None


class LinkHint(_H):
    name: str | None = None              # robot.yaml name (rename)
    mass: float | None = Field(default=None, ge=0)
    parts: list[str] = Field(default_factory=list)   # JT nodes / path patterns of this link


class InterfaceHint(_H):
    name: str
    type: str = "mount"
    link: str
    xyz: Vec3 = (0.0, 0.0, 0.0)          # link frame (added after the axis offset)
    rpy: Vec3 = (0.0, 0.0, 0.0)
    # Point = foot of the common perpendicular from the previous joint's axis on
    # the link's own joint axis, moved this far along the axis (a DH "d").
    axis_distance_from_previous_axis: float | None = None
    z_along_axis: bool = False           # orient frame z along the link's joint axis
    # With z_along_axis: direction the frame's x axis should point (projected
    # perpendicular to z), in the link frame = base frame at the zero pose.
    x_ref: Vec3 = (1.0, 0.0, 0.0)


class Hints(_H):
    source: str = ""
    extends: str | None = None
    base_link: str | None = None
    dh: DHSettings | None = None
    joints: dict[str, JointHint] = Field(default_factory=dict)
    links: dict[str, LinkHint] = Field(default_factory=dict)
    interfaces: list[InterfaceHint] = Field(default_factory=list)
    path: str | None = None


    def structural_joints(self) -> dict[str, JointHint]:
        return {k: j for k, j in self.joints.items() if j.structural}


def load_hints(path: str | Path) -> Hints:
    h = Hints.model_validate(_load_raw(Path(path), set()))
    h.path = str(path)
    return h


def _load_raw(path: Path, seen: set[Path]) -> dict[str, Any]:
    """YAML content with ``extends`` resolved (base first, this file merged on top)."""
    key = path.resolve()
    if key in seen:
        raise ValueError(f"hints: circular 'extends' at {path}")
    seen.add(key)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = data.get("extends")
    if base:
        data = _merge(_load_raw(path.parent / base, seen), data)
    return data


def _merge(base: Any, over: Any) -> Any:
    """Mappings merged key by key (recursively); anything else: ``over`` wins."""
    if isinstance(base, dict) and isinstance(over, dict):
        out = dict(base)
        for k, v in over.items():
            out[k] = _merge(base[k], v) if k in base else v
        return out
    return over


def lookup(table: dict, *keys: str | None):
    """First entry whose key matches one of ``keys`` (case-insensitive); failing
    that, the first entry whose ``name`` (its robot.yaml name) matches one, so a
    hints file keyed by source names still applies after links/joints were renamed
    to those names (e.g. by review)."""
    low = {k.lower(): v for k, v in table.items()}
    for k in keys:
        if k and k.lower() in low:
            return low[k.lower()]
    for k in keys:
        for v in table.values():
            n = getattr(v, "name", None)
            if k and n and n.lower() == k.lower():
                return v
    return None
