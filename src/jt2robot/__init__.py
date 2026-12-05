"""jt2robot: JT file -> robot.yaml (single source of truth) -> ROS 2 description.

>>> from jtreader import read_jt
>>> from jt2robot import detect_joints, build_description
>>> model = read_jt("samples/ur5/UR5.cojt", meshes=False)
>>> desc = build_description(model)

One shot (robot.yaml + ROS 2 package + report.md + zip)::

    from jt2robot.oneshot import build
    result = build("robot.cojt", hints="robot.hints.yaml", out="out")
"""

from .build import NoKinematicsError, build_description
from .detect import Detection, detect_joints
from .hints import Hints, load_hints
from .oneshot import BuildError, BuildResult
from .robot_yaml import dump, load, save
from .schema import RobotDescription, json_schema

__all__ = ["detect_joints", "Detection", "build_description", "NoKinematicsError", "Hints",
           "load_hints", "BuildError", "BuildResult", "RobotDescription", "json_schema", "dump", "load", "save"]
__version__ = "0.1.0"
