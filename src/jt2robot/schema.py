"""robot.yaml data model (pydantic v2). This file defines robot.yaml.

Conventions (shared by every exporter):

* Lengths in metres, angles in radians, masses in kg, times in seconds.
* ``origin`` follows URDF: a joint's origin is the child link frame expressed in
  the parent link frame, rotation as fixed-axis roll/pitch/yaw (R = Rz(y)·Ry(p)·Rx(r)).
* A joint's ``axis`` is a unit vector in the joint (= child link) frame.
* Joint value 0 is the robot's zero pose. ``home`` is the joint value at which
  the source CAD geometry was posed (see ``jt2robot.frames``).
* Any value that did not come from the JT file is marked in the owning
  object's ``source`` map, e.g. ``limits.source.effort = "hint: ..."``.

``schema/robot.schema.json`` is generated from these models
(``python -m jt2robot schema``); never edit it by hand.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "0.1"

Vec3 = tuple[float, float, float]


class _Model(BaseModel):
    """Base: reject unknown keys so typos in robot.yaml are caught."""

    model_config = ConfigDict(extra="forbid")


class Origin(_Model):
    xyz: Vec3 = (0.0, 0.0, 0.0)
    rpy: Vec3 = (0.0, 0.0, 0.0)


class Units(_Model):
    length: Literal["meter"] = "meter"
    angle: Literal["radian"] = "radian"
    mass: Literal["kilogram"] = "kilogram"


class SourceInfo(_Model):
    """Where the robot description was built from."""

    file: str
    format: str = "JT"
    jt_version: str | None = None
    jt_units: str | None = None
    kinematics: str | None = None          # e.g. "tecnomatix", "geometry", "none"
    hints_file: str | None = None
    ignore_kinematics: bool = False        # convert --ignore-kinematics
    flatten_tree: bool = False             # convert --flatten-tree (test mode)
    generator: str = "jt2robot"


class Robot(_Model):
    name: str
    units: Units = Field(default_factory=Units)
    base_link: str
    source: SourceInfo


# --------------------------------------------------------------------- links
class MeshRef(_Model):
    """A mesh file (relative to robot.yaml) in the link frame. Filled in step B."""

    mesh: str
    origin: Origin = Field(default_factory=Origin)
    scale: Vec3 = (1.0, 1.0, 1.0)
    color: tuple[float, float, float, float] | None = None   # RGBA 0..1


class Inertial(_Model):
    mass: float | None = Field(default=None, ge=0)
    com: Vec3 | None = None                  # centre of mass, link frame
    # Inertia tensor about the CoM, link-frame axes.
    inertia: dict[Literal["ixx", "ixy", "ixz", "iyy", "iyz", "izz"], float] | None = None
    source: dict[str, str] = Field(default_factory=dict)  # field -> origin of the value


class Link(_Model):
    name: str
    source_name: str | None = None           # name in the source file
    source_ids: list[str] = Field(default_factory=list)   # JT part paths merged into this link
    visual: MeshRef | None = None
    collision: MeshRef | None = None
    inertial: Inertial = Field(default_factory=Inertial)
    review: list[str] = Field(default_factory=list)       # review edits that shaped this link


# -------------------------------------------------------------------- joints
JointType = Literal["revolute", "continuous", "prismatic", "fixed", "floating", "planar"]


class Limits(_Model):
    lower: float | None = None
    upper: float | None = None
    velocity: float | None = Field(default=None, ge=0)   # rad/s or m/s
    effort: float | None = Field(default=None, ge=0)     # N·m or N
    source: dict[str, str] = Field(default_factory=dict)


class Dynamics(_Model):
    damping: float | None = None
    friction: float | None = None
    source: dict[str, str] = Field(default_factory=dict)


class Drive(_Model):
    """Actuator / controller-facing data (used for ros2_control in step C)."""

    max_acceleration: float | None = Field(default=None, ge=0)   # rad/s² or m/s²
    command_interfaces: list[str] = Field(default_factory=lambda: ["position"])
    state_interfaces: list[str] = Field(default_factory=lambda: ["position", "velocity"])
    source: dict[str, str] = Field(default_factory=dict)


class Mimic(_Model):
    joint: str
    multiplier: float = 1.0
    offset: float = 0.0


class JointSource(_Model):
    """Provenance of a joint."""

    method: Literal["tecnomatix", "geometry", "hint", "manual", "review"]
    detail: str | None = None                # e.g. "JT TxKinModelingBuffer"
    source_name: str | None = None           # joint name in the source
    controller_name: str | None = None       # e.g. j1..j6 (motionparameters.e)


class Joint(_Model):
    name: str
    type: JointType
    parent: str
    child: str
    origin: Origin = Field(default_factory=Origin)
    axis: Vec3 = (0.0, 0.0, 1.0)
    limits: Limits = Field(default_factory=Limits)
    dynamics: Dynamics = Field(default_factory=Dynamics)
    drive: Drive = Field(default_factory=Drive)
    mimic: Mimic | None = None
    home: float = 0.0                        # joint value of the source CAD pose
    source: JointSource
    confidence: float = Field(ge=0, le=1)    # 1.0 = read from explicit kinematics data
    confidence_notes: list[str] = Field(default_factory=list)   # why the confidence is low
    confirmed: bool = False                  # set True once a human has checked it
    review: list[str] = Field(default_factory=list)       # review edits applied to this joint


# ---------------------------------------------------------------- interfaces
class Interface(_Model):
    """A named mount point (tool flange, base mount, ...), as a frame on a link."""

    name: str
    type: Literal["tool_flange", "base_mount", "mount"] = "mount"
    link: str
    origin: Origin = Field(default_factory=Origin)
    source: str = ""


# ---------------------------------------------------------------- review log
class ReviewEdit(_Model):
    """One review edit (``python -m jt2robot review``), replayed in order on every
    convert (FR-10). Joints and links are identified by the JT parts they hold, not
    by name, so an edit survives renames and re-detection; ``part_hashes`` records
    the parts' geometry, and an edit whose parts changed is skipped (with a note)."""

    op: Literal["confirm", "set_type", "set_axis", "set_home", "set_limits", "rename_link",
                "rename_joint", "move_part"]
    # target: a joint (parts of its parent and child link) or a link (its parts)
    parent_parts: list[str] = Field(default_factory=list)
    child_parts: list[str] = Field(default_factory=list)
    link_parts: list[str] = Field(default_factory=list)
    part: str | None = None                  # move_part: the part to move
    part_hashes: dict[str, str] = Field(default_factory=dict)
    # values
    type: JointType | None = None
    axis_world: Vec3 | None = None           # set_axis: direction, JT world frame, stored pose
    home: float | None = None
    limits: dict[Literal["lower", "upper", "velocity", "effort"], float] = Field(
        default_factory=dict)
    name: str | None = None
    text: str = ""                           # the edit as entered, for people


# ---------------------------------------------------------------- top level
class RobotDescription(_Model):
    schema_version: str = SCHEMA_VERSION
    robot: Robot
    links: list[Link]
    joints: list[Joint]
    interfaces: list[Interface] = Field(default_factory=list)
    review: list[ReviewEdit] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    def link(self, name: str) -> Link | None:
        return next((l for l in self.links if l.name == name), None)

    def joint(self, name: str) -> Joint | None:
        return next((j for j in self.joints if j.name == name), None)

    def check(self) -> list[str]:
        """Structural problems (empty list = valid tree)."""
        errs: list[str] = []
        names = [l.name for l in self.links]
        if len(set(names)) != len(names):
            errs.append("duplicate link names")
        if self.robot.base_link not in names:
            errs.append(f"base_link {self.robot.base_link!r} is not a link")
        jnames = [j.name for j in self.joints]
        if len(set(jnames)) != len(jnames):
            errs.append("duplicate joint names")
        children: set[str] = set()
        for j in self.joints:
            for end in (j.parent, j.child):
                if end not in names:
                    errs.append(f"joint {j.name}: unknown link {end!r}")
            if j.child in children:
                errs.append(f"link {j.child} has more than one parent joint")
            children.add(j.child)
        if self.robot.base_link in children:
            errs.append("base_link must not be a joint child")
        for i in self.interfaces:
            if i.link not in names:
                errs.append(f"interface {i.name}: unknown link {i.link!r}")
        return errs


def json_schema() -> dict:
    """JSON Schema for robot.yaml."""
    s = RobotDescription.model_json_schema()
    s["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    s["title"] = "robot.yaml"
    return s
