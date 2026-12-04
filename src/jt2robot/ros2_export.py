"""Step C: robot.yaml -> ROS 2 (Humble) colcon package.

Reads ONLY robot.yaml (and the mesh files it references). Writes::

    <pkg>/
      package.xml, CMakeLists.txt, README.md
      urdf/<robot>.urdf.xacro           top level: args prefix, use_mock_hardware
      urdf/<robot>_macro.xacro          xacro:macro with links/joints (prefix, optional parent)
      urdf/<robot>.ros2_control.xacro   <ros2_control> block (mock_components/GenericSystem)
      urdf/<robot>.urdf                 the same robot fully expanded (prefix ""), for check_urdf
      meshes/visual/*.dae, meshes/collision/*.stl
      config/ros2_controllers.yaml      joint_state_broadcaster + joint_trajectory_controller
      config/<robot>.srdf               MoveIt 2: planning group, named states, ACM
      config/joint_limits.yaml          MoveIt 2 joint limits
      config/kinematics.yaml            MoveIt 2 IK solver (KDL)
      launch/display.launch.py          robot_state_publisher + joint_state_publisher_gui + RViz 2
      launch/control.launch.py          ros2_control with mock hardware + controllers + RViz 2
      rviz/display.rviz

URDF semantics are taken from robot.yaml unchanged: joint origins, axes, limits,
inertials (origin at the CoM, axes = link axes). Interfaces become frame-only
links attached by fixed joints (e.g. ``tool0`` via ``wrist_3_link-tool0_fixed_joint``,
the ur_description naming).
"""

from __future__ import annotations

import shutil
from pathlib import Path
from xml.sax.saxutils import quoteattr

import yaml

from .robot_yaml import load
from .schema import Joint, Link, RobotDescription

URDF_JOINT_TYPES = {"revolute", "continuous", "prismatic", "fixed", "floating", "planar"}


class ExportError(ValueError):
    pass


def _n(v: float) -> str:
    """Compact number: 9 significant digits, no '-0'."""
    s = f"{float(v):.9g}"
    return "0" if s in ("-0", "0") else s


def _v(vals) -> str:
    return " ".join(_n(x) for x in vals)


def _a(s: str) -> str:
    return quoteattr(s)


# --------------------------------------------------------------------- URDF body
def _link_xml(l: Link, p: str, pkg: str, ind: str) -> list[str]:
    out = [f"{ind}<link name={_a(p + l.name)}>"]
    for tag, ref in (("visual", l.visual), ("collision", l.collision)):
        if ref is None:
            continue
        out += [f"{ind}  <{tag}>",
                f"{ind}    <origin xyz={_a(_v(ref.origin.xyz))} rpy={_a(_v(ref.origin.rpy))}/>",
                f"{ind}    <geometry>",
                f"{ind}      <mesh filename={_a(f'package://{pkg}/{ref.mesh}')}"
                + ("" if tuple(ref.scale) == (1.0, 1.0, 1.0) else f" scale={_a(_v(ref.scale))}") + "/>",
                f"{ind}    </geometry>",
                f"{ind}  </{tag}>"]
    I = l.inertial
    if I.mass is not None and I.mass > 0:
        com = I.com or (0.0, 0.0, 0.0)
        it = I.inertia or {}
        if not it:
            # URDF needs a tensor; a tiny sphere-like one keeps solvers happy. robot.yaml says why.
            it = {"ixx": 1e-6, "iyy": 1e-6, "izz": 1e-6, "ixy": 0.0, "ixz": 0.0, "iyz": 0.0}
        out += [f"{ind}  <inertial>",
                f"{ind}    <origin xyz={_a(_v(com))} rpy=\"0 0 0\"/>",
                f"{ind}    <mass value={_a(_n(I.mass))}/>",
                f"{ind}    <inertia " + " ".join(f"{k}={_a(_n(it[k]))}" for k in
                                                ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")) + "/>",
                f"{ind}  </inertial>"]
    out.append(f"{ind}</link>")
    return out


def _joint_xml(j: Joint, p: str, ind: str) -> list[str]:
    if j.type not in URDF_JOINT_TYPES:
        raise ExportError(f"joint {j.name}: type {j.type} has no URDF equivalent")
    out = [f"{ind}<joint name={_a(p + j.name)} type={_a(j.type)}>",
           f"{ind}  <parent link={_a(p + j.parent)}/>",
           f"{ind}  <child link={_a(p + j.child)}/>",
           f"{ind}  <origin xyz={_a(_v(j.origin.xyz))} rpy={_a(_v(j.origin.rpy))}/>"]
    if j.type != "fixed":
        out.append(f"{ind}  <axis xyz={_a(_v(j.axis))}/>")
    L = j.limits
    if j.type in ("revolute", "prismatic", "continuous"):
        if L.effort is None or L.velocity is None:
            raise ExportError(f"joint {j.name}: URDF needs effort and velocity limits "
                              "(add them to the hints file)")
        if j.type != "continuous" and (L.lower is None or L.upper is None):
            raise ExportError(f"joint {j.name}: {j.type} joint needs lower/upper limits")
        lim = (f"lower={_a(_n(L.lower))} upper={_a(_n(L.upper))} " if j.type != "continuous" else "")
        out.append(f"{ind}  <limit {lim}effort={_a(_n(L.effort))} velocity={_a(_n(L.velocity))}/>")
    D = j.dynamics
    if D.damping is not None or D.friction is not None:
        out.append(f"{ind}  <dynamics damping={_a(_n(D.damping or 0))} friction={_a(_n(D.friction or 0))}/>")
    if j.mimic is not None:
        out.append(f"{ind}  <mimic joint={_a(p + j.mimic.joint)} multiplier={_a(_n(j.mimic.multiplier))} "
                   f"offset={_a(_n(j.mimic.offset))}/>")
    out.append(f"{ind}</joint>")
    return out


def interface_joint_name(link: str, frame: str) -> str:
    return f"{link}-{frame}_fixed_joint"


def root_inertia_split(desc: RobotDescription) -> str | None:
    """Name of the extra link carrying the base link's body, if one is needed.

    KDL (robot_state_publisher, MoveIt) ignores the inertia of the root link, so a
    root link with a mass is exported as an empty root plus a fixed child
    ``<base>_inertia`` holding its meshes and inertial (the ur_description layout).
    """
    base = desc.link(desc.robot.base_link)
    if base is None or base.inertial.mass is None or base.inertial.mass <= 0:
        return None
    return f"{base.name}_inertia"


def urdf_body(desc: RobotDescription, prefix: str, pkg: str, ind: str = "  ") -> list[str]:
    """Links, joints and interface frames; ``prefix`` is inserted before every name."""
    out: list[str] = [f"{ind}<!-- links -->"]
    split = root_inertia_split(desc)
    for l in desc.links:
        if split and l.name == desc.robot.base_link:
            body = l.model_copy(update={"name": split})
            out += [f"{ind}<link name={_a(prefix + l.name)}/>"]
            out += _link_xml(body, prefix, pkg, ind)
            out += [f"{ind}<!-- KDL ignores root-link inertia: the base body lives in {split} -->",
                    f"{ind}<joint name={_a(prefix + l.name + '-' + split)} type=\"fixed\">",
                    f"{ind}  <parent link={_a(prefix + l.name)}/>",
                    f"{ind}  <child link={_a(prefix + split)}/>",
                    f"{ind}  <origin xyz=\"0 0 0\" rpy=\"0 0 0\"/>",
                    f"{ind}</joint>"]
            continue
        out += _link_xml(l, prefix, pkg, ind)
    out.append(f"{ind}<!-- joints (origin = child frame in parent frame; value 0 = zero pose) -->")
    for j in desc.joints:
        out += _joint_xml(j, prefix, ind)
    if desc.interfaces:
        out.append(f"{ind}<!-- interface frames -->")
    for i in desc.interfaces:
        out += [f"{ind}<link name={_a(prefix + i.name)}/>",
                f"{ind}<joint name={_a(prefix + interface_joint_name(i.link, i.name))} type=\"fixed\">",
                f"{ind}  <parent link={_a(prefix + i.link)}/>",
                f"{ind}  <child link={_a(prefix + i.name)}/>",
                f"{ind}  <origin xyz={_a(_v(i.origin.xyz))} rpy={_a(_v(i.origin.rpy))}/>",
                f"{ind}</joint>"]
    return out


def movable_joints(desc: RobotDescription) -> list[Joint]:
    return [j for j in desc.joints if j.type in ("revolute", "continuous", "prismatic") and j.mimic is None]


def ros2_control_body(desc: RobotDescription, prefix: str, ind: str = "    ") -> list[str]:
    out = []
    for j in movable_joints(desc):
        L = j.limits
        cmd = j.drive.command_interfaces or ["position"]
        out.append(f"{ind}<joint name={_a(prefix + j.name)}>")
        for ci in cmd:
            out.append(f"{ind}  <command_interface name={_a(ci)}>")
            if ci == "position" and L.lower is not None and j.type != "continuous":
                out += [f"{ind}    <param name=\"min\">{_n(L.lower)}</param>",
                        f"{ind}    <param name=\"max\">{_n(L.upper)}</param>"]
            if ci == "velocity" and L.velocity is not None:
                out += [f"{ind}    <param name=\"min\">{_n(-L.velocity)}</param>",
                        f"{ind}    <param name=\"max\">{_n(L.velocity)}</param>"]
            out.append(f"{ind}  </command_interface>")
        for si in j.drive.state_interfaces or ["position", "velocity"]:
            if si == "position":
                out += [f"{ind}  <state_interface name=\"position\">",
                        f"{ind}    <param name=\"initial_value\">${{initial_{j.name}}}</param>",
                        f"{ind}  </state_interface>"]
            else:
                out.append(f"{ind}  <state_interface name={_a(si)}/>")
        out.append(f"{ind}</joint>")
    return out


# --------------------------------------------------------------------- files
def write_urdf(desc: RobotDescription, pkg: str) -> str:
    lines = ['<?xml version="1.0"?>',
             f"<!-- Generated by jt2robot from robot.yaml ({desc.robot.source.file}). Do not edit. -->",
             f"<robot name={_a(desc.robot.name)}>"]
    lines += urdf_body(desc, "", pkg)
    lines.append("</robot>")
    return "\n".join(lines) + "\n"


def write_macro_xacro(desc: RobotDescription, pkg: str) -> str:
    r = desc.robot.name
    base = desc.robot.base_link
    lines = ['<?xml version="1.0"?>',
             "<!-- Generated by jt2robot from robot.yaml. Do not edit. -->",
             '<robot xmlns:xacro="http://www.ros.org/wiki/xacro">',
             f"  <!-- {r}: prefix is put before every link/joint name. If parent is given,",
             f"       ${{prefix}}{base} is attached to it with a fixed joint at the <origin> block. -->",
             f"  <xacro:macro name=\"{r}\" params=\"prefix:='' parent:='' *origin\">",
             "    <xacro:if value=\"${parent != ''}\">",
             f"      <joint name=\"${{prefix}}{base}_mount_joint\" type=\"fixed\">",
             "        <parent link=\"${parent}\"/>",
             f"        <child link=\"${{prefix}}{base}\"/>",
             "        <xacro:insert_block name=\"origin\"/>",
             "      </joint>",
             "    </xacro:if>"]
    lines += urdf_body(desc, "${prefix}", pkg, ind="    ")
    lines += ["  </xacro:macro>", "</robot>"]
    return "\n".join(lines) + "\n"


def write_ros2_control_xacro(desc: RobotDescription) -> str:
    r = desc.robot.name
    inits = " ".join(f"initial_{j.name}:=0.0" for j in movable_joints(desc))
    lines = ['<?xml version="1.0"?>',
             "<!-- Generated by jt2robot from robot.yaml. Do not edit. -->",
             '<robot xmlns:xacro="http://www.ros.org/wiki/xacro">',
             f"  <xacro:macro name=\"{r}_ros2_control\" params=\"name prefix:='' "
             f"hardware_plugin:=mock_components/GenericSystem {inits}\">",
             "    <ros2_control name=\"${name}\" type=\"system\">",
             "      <hardware>",
             "        <plugin>${hardware_plugin}</plugin>",
             "      </hardware>"]
    lines += ros2_control_body(desc, "${prefix}", ind="      ")
    lines += ["    </ros2_control>", "  </xacro:macro>", "</robot>"]
    return "\n".join(lines) + "\n"


def write_top_xacro(desc: RobotDescription, pkg: str) -> str:
    r = desc.robot.name
    js = movable_joints(desc)
    init_args = "\n".join(f"  <xacro:arg name=\"initial_{j.name}\" default=\"0.0\"/>" for j in js)
    init_pass = " ".join(f"initial_{j.name}=\"$(arg initial_{j.name})\"" for j in js)
    return f"""<?xml version="1.0"?>
<!-- Generated by jt2robot from robot.yaml. Do not edit.
     xacro {r}.urdf.xacro prefix:=<p> ros2_control:=true|false hardware_plugin:=<plugin> -->
<robot name="{r}" xmlns:xacro="http://www.ros.org/wiki/xacro">
  <xacro:arg name="prefix" default=""/>
  <xacro:arg name="ros2_control" default="true"/>
  <xacro:arg name="hardware_plugin" default="mock_components/GenericSystem"/>
{init_args}

  <xacro:include filename="$(find {pkg})/urdf/{r}_macro.xacro"/>
  <xacro:include filename="$(find {pkg})/urdf/{r}.ros2_control.xacro"/>

  <xacro:{r} prefix="$(arg prefix)">
    <origin xyz="0 0 0" rpy="0 0 0"/>
  </xacro:{r}>

  <xacro:if value="$(arg ros2_control)">
    <xacro:{r}_ros2_control name="{r}_system" prefix="$(arg prefix)"
        hardware_plugin="$(arg hardware_plugin)" {init_pass}/>
  </xacro:if>
</robot>
"""


def write_controllers_yaml(desc: RobotDescription) -> str:
    js = [j.name for j in movable_joints(desc)]
    data = {
        "controller_manager": {"ros__parameters": {
            "update_rate": 250,
            "joint_state_broadcaster": {"type": "joint_state_broadcaster/JointStateBroadcaster"},
            "joint_trajectory_controller": {
                "type": "joint_trajectory_controller/JointTrajectoryController"}}},
        "joint_trajectory_controller": {"ros__parameters": {
            "joints": js,
            "command_interfaces": ["position"],
            "state_interfaces": ["position", "velocity"],
            "state_publish_rate": 100.0,
            "action_monitor_rate": 20.0,
            "allow_partial_joints_goal": False,
            "allow_nonzero_velocity_at_trajectory_end": False,
            "constraints": {"stopped_velocity_tolerance": 0.2, "goal_time": 0.0,
                            **{n: {"trajectory": 0.2, "goal": 0.1} for n in js}}}},
    }
    return ("# Generated by jt2robot from robot.yaml. Joint names are without prefix.\n"
            + yaml.safe_dump(data, sort_keys=False))


def write_joint_limits_yaml(desc: RobotDescription) -> tuple[str, list[str]]:
    notes = []
    jl = {}
    for j in movable_joints(desc):
        L, acc = j.limits, j.drive.max_acceleration
        e: dict = {}
        if j.type != "continuous" and L.lower is not None:
            e.update(has_position_limits=True, min_position=L.lower, max_position=L.upper)
        e.update(has_velocity_limits=L.velocity is not None, max_velocity=L.velocity or 0.0)
        e.update(has_acceleration_limits=acc is not None, max_acceleration=acc or 0.0)
        e.update(has_effort_limits=L.effort is not None, max_effort=L.effort or 0.0)
        jl[j.name] = e
        if acc is not None:
            src = j.drive.source.get("max_acceleration", "")
            notes.append(f"{j.name}: max_acceleration {acc:g} rad/s^2 ({src})")
    data = {"default_velocity_scaling_factor": 0.1, "default_acceleration_scaling_factor": 0.1,
            "joint_limits": jl}
    return ("# MoveIt 2 joint limits, generated by jt2robot from robot.yaml.\n"
            + "".join(f"# {n}\n" for n in notes) + yaml.safe_dump(data, sort_keys=False)), notes


def chain_tip(desc: RobotDescription) -> str:
    """Tip of the planning chain: the tool_flange interface if any, else the last link."""
    tool = next((i for i in desc.interfaces if i.type == "tool_flange"), None)
    if tool is not None:
        return tool.name
    children = {j.parent for j in desc.joints}
    leaves = [j.child for j in desc.joints if j.child not in children]
    return leaves[-1] if leaves else desc.robot.base_link


def adjacent_pairs(desc: RobotDescription) -> list[tuple[str, str]]:
    """Link pairs joined by a joint (only links with geometry matter for collisions)."""
    geo = {l.name for l in desc.links if l.collision is not None}
    split = root_inertia_split(desc)
    rename = {desc.robot.base_link: split} if split else {}
    return [(rename.get(j.parent, j.parent), rename.get(j.child, j.child)) for j in desc.joints
            if j.parent in geo and j.child in geo]


def write_srdf(desc: RobotDescription, group: str) -> str:
    js = movable_joints(desc)
    states = [("zero", {j.name: 0.0 for j in js}), ("home", {j.name: j.home for j in js})]
    lines = ['<?xml version="1.0"?>',
             "<!-- MoveIt 2 SRDF, generated by jt2robot from robot.yaml. -->",
             f"<robot name={_a(desc.robot.name)}>",
             f"  <group name={_a(group)}>",
             f"    <chain base_link={_a(desc.robot.base_link)} tip_link={_a(chain_tip(desc))}/>",
             "  </group>"]
    for name, vals in states:
        lines.append(f"  <group_state name={_a(name)} group={_a(group)}>")
        lines += [f"    <joint name={_a(k)} value={_a(_n(v))}/>" for k, v in vals.items()]
        lines.append("  </group_state>")
    lines.append("  <!-- Adjacent links only; run the MoveIt Setup Assistant for a full matrix. -->")
    for a, b in adjacent_pairs(desc):
        lines.append(f"  <disable_collisions link1={_a(a)} link2={_a(b)} reason=\"Adjacent\"/>")
    lines.append("</robot>")
    return "\n".join(lines) + "\n"


def write_kinematics_yaml(group: str) -> str:
    return yaml.safe_dump({group: {"kinematics_solver": "kdl_kinematics_plugin/KDLKinematicsPlugin",
                                   "kinematics_solver_search_resolution": 0.005,
                                   "kinematics_solver_timeout": 0.005}}, sort_keys=False)


def write_package_xml(pkg: str, desc: RobotDescription) -> str:
    run = ["robot_state_publisher", "joint_state_publisher", "joint_state_publisher_gui", "rviz2",
           "xacro", "launch", "launch_ros", "controller_manager", "joint_state_broadcaster",
           "joint_trajectory_controller", "hardware_interface"]
    deps = "\n".join(f"  <exec_depend>{d}</exec_depend>" for d in run)
    return f"""<?xml version="1.0"?>
<?xml-model href="http://download.ros.org/schema/package_format3.xsd" schematypens="http://www.w3.org/2001/XMLSchema"?>
<package format="3">
  <name>{pkg}</name>
  <version>0.1.0</version>
  <description>{desc.robot.name} robot description generated by jt2robot from {Path(desc.robot.source.file).name}</description>
  <maintainer email="maintainer@example.com">maintainer</maintainer>
  <license>TODO</license>

  <buildtool_depend>ament_cmake</buildtool_depend>
{deps}

  <export>
    <build_type>ament_cmake</build_type>
  </export>
</package>
"""


def write_cmakelists(pkg: str) -> str:
    return f"""cmake_minimum_required(VERSION 3.8)
project({pkg})

find_package(ament_cmake REQUIRED)

install(DIRECTORY config launch meshes rviz urdf
  DESTINATION share/${{PROJECT_NAME}})

ament_package()
"""


_LAUNCH_HEAD = '''"""Generated by jt2robot. {doc}"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

PACKAGE = "{pkg}"
XACRO = "{robot}.urdf.xacro"
# Joint values of the pose the CAD (JT) geometry was stored in.
HOME = {home!r}


def robot_description(extra=()):
    cmd = [FindExecutable(name="xacro"), " ",
           PathJoinSubstitution([FindPackageShare(PACKAGE), "urdf", XACRO]),
           " prefix:=", LaunchConfiguration("prefix")]
    for a in extra:
        cmd += [" ", a]
    return {{"robot_description": ParameterValue(Command(cmd), value_type=str)}}
'''


def write_display_launch(pkg: str, desc: RobotDescription) -> str:
    home = {j.name: j.home for j in movable_joints(desc)}
    return _LAUNCH_HEAD.format(
        doc="robot_state_publisher + joint_state_publisher_gui + RViz 2.\n\n"
            "    ros2 launch " + pkg + " display.launch.py [start_pose:=zero|home] [gui:=true|false]",
        pkg=pkg, robot=desc.robot.name, home=home) + '''

def launch_setup(context):
    prefix = LaunchConfiguration("prefix").perform(context)
    pose = LaunchConfiguration("start_pose").perform(context)
    zeros = {prefix + k: v for k, v in HOME.items()} if pose == "home" else {}
    jsp_params = [{"zeros": zeros}] if zeros else []
    # IfCondition/UnlessCondition parse "true"/"false" themselves. Never build a
    # PythonExpression from a launch argument: eval("not true") -> NameError.
    gui = LaunchConfiguration("gui")
    return [
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[robot_description([" ros2_control:=false"])], output="screen"),
        Node(package="joint_state_publisher_gui", executable="joint_state_publisher_gui",
             parameters=jsp_params, condition=IfCondition(gui)),
        Node(package="joint_state_publisher", executable="joint_state_publisher",
             parameters=jsp_params, condition=UnlessCondition(gui)),
        Node(package="rviz2", executable="rviz2", output="log",
             condition=IfCondition(LaunchConfiguration("rviz")),
             arguments=["-d", PathJoinSubstitution([FindPackageShare(PACKAGE), "rviz", "display.rviz"])]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("prefix", default_value="", description="prefix for all link/joint names"),
        DeclareLaunchArgument("start_pose", default_value="zero", choices=["zero", "home"],
                              description="initial slider values: zero pose or the CAD home pose"),
        DeclareLaunchArgument("gui", default_value="true", choices=["true", "false"],
                              description="show the joint sliders"),
        DeclareLaunchArgument("rviz", default_value="true", choices=["true", "false"],
                              description="start RViz 2"),
        OpaqueFunction(function=launch_setup),
    ])
'''


def write_control_launch(pkg: str, desc: RobotDescription) -> str:
    home = {j.name: j.home for j in movable_joints(desc)}
    return _LAUNCH_HEAD.format(
        doc="ros2_control with mock hardware + joint_trajectory_controller + RViz 2.\n\n"
            "    ros2 launch " + pkg + " control.launch.py [start_pose:=zero|home]",
        pkg=pkg, robot=desc.robot.name, home=home) + '''

def launch_setup(context):
    pose = LaunchConfiguration("start_pose").perform(context)
    extra = [f"initial_{k}:={v}" for k, v in HOME.items()] if pose == "home" else []
    desc = robot_description(extra)
    controllers = PathJoinSubstitution([FindPackageShare(PACKAGE), "config", "ros2_controllers.yaml"])
    return [
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[desc], output="screen"),
        # The controller manager reads the URDF from robot_state_publisher's topic.
        Node(package="controller_manager", executable="ros2_control_node",
             parameters=[controllers], output="screen",
             remappings=[("~/robot_description", "/robot_description")]),
        Node(package="controller_manager", executable="spawner",
             arguments=["joint_state_broadcaster", "--controller-manager", "/controller_manager"]),
        Node(package="controller_manager", executable="spawner",
             arguments=["joint_trajectory_controller", "--controller-manager", "/controller_manager"]),
        Node(package="rviz2", executable="rviz2", output="log",
             condition=IfCondition(LaunchConfiguration("rviz")),
             arguments=["-d", PathJoinSubstitution([FindPackageShare(PACKAGE), "rviz", "display.rviz"])]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("prefix", default_value=""),
        DeclareLaunchArgument("start_pose", default_value="zero", choices=["zero", "home"]),
        DeclareLaunchArgument("rviz", default_value="true", choices=["true", "false"]),
        OpaqueFunction(function=launch_setup),
    ])
'''


def write_rviz(desc: RobotDescription) -> str:
    return f"""Panels:
  - Class: rviz_common/Displays
    Name: Displays
    Property Tree Widget:
      Expanded: ~
      Splitter Ratio: 0.5
    Tree Height: 600
  - Class: rviz_common/Views
    Name: Views
Visualization Manager:
  Class: ""
  Displays:
    - Class: rviz_default_plugins/Grid
      Name: Grid
      Enabled: true
      Cell Size: 0.1
      Plane Cell Count: 20
      Color: 160; 160; 164
      Reference Frame: <Fixed Frame>
      Value: true
    - Class: rviz_default_plugins/RobotModel
      Name: RobotModel
      Enabled: true
      Description Source: Topic
      Description Topic:
        Depth: 5
        Durability Policy: Transient Local
        History Policy: Keep Last
        Reliability Policy: Reliable
        Value: /robot_description
      Visual Enabled: true
      Collision Enabled: false
      Alpha: 1
      Value: true
    - Class: rviz_default_plugins/TF
      Name: TF
      Enabled: true
      Marker Scale: 0.15
      Show Arrows: false
      Show Axes: true
      Show Names: true
      Value: true
  Enabled: true
  Global Options:
    Background Color: 48; 48; 48
    Fixed Frame: {desc.robot.base_link}
    Frame Rate: 30
  Name: root
  Tools:
    - Class: rviz_default_plugins/Interact
    - Class: rviz_default_plugins/MoveCamera
    - Class: rviz_default_plugins/Select
    - Class: rviz_default_plugins/Measure
  Value: true
  Views:
    Current:
      Class: rviz_default_plugins/Orbit
      Distance: 2.2
      Focal Point:
        X: -0.35
        Y: 0
        Z: 0.35
      Pitch: 0.45
      Yaw: 5.3
      Target Frame: <Fixed Frame>
      Value: Orbit (rviz)
    Saved: ~
Window Geometry:
  Height: 900
  Width: 1500
"""


def write_readme(pkg: str, desc: RobotDescription, group: str) -> str:
    r = desc.robot.name
    js = ", ".join(j.name for j in movable_joints(desc))
    return f"""# {pkg}

Generated by **jt2robot** from `{desc.robot.source.file}` via `robot.yaml`. Do not edit
by hand: change robot.yaml / the hints file and regenerate.

* `urdf/{r}.urdf.xacro`: top-level (args `prefix`, `ros2_control`, `hardware_plugin`)
* `urdf/{r}.urdf`: expanded URDF (no prefix) for `check_urdf`
* Joints: {js}
* Joint value 0 = zero pose (arm stretched out). `start_pose:=home` starts at the
  pose the CAD model was stored in.
* MoveIt 2: group `{group}` (base `{desc.robot.base_link}` -> tip `{chain_tip(desc)}`),
  `config/{r}.srdf`, `config/joint_limits.yaml`, `config/kinematics.yaml`.

```bash
ros2 launch {pkg} display.launch.py               # sliders + RViz 2
ros2 launch {pkg} display.launch.py start_pose:=home
ros2 launch {pkg} control.launch.py               # ros2_control mock hardware
```
"""


def export_ros2(robot_yaml: str | Path, out_dir: str | Path, package: str | None = None,
                group: str = "ur_manipulator") -> Path:
    """Write the colcon package into ``out_dir/<package>`` and return its path."""
    robot_yaml = Path(robot_yaml)
    desc = load(robot_yaml)
    src_dir = robot_yaml.parent
    pkg = package or f"{desc.robot.name}_jt_description"
    root = Path(out_dir) / pkg
    if root.exists():
        shutil.rmtree(root)
    r = desc.robot.name

    files = {
        "package.xml": write_package_xml(pkg, desc),
        "CMakeLists.txt": write_cmakelists(pkg),
        "README.md": write_readme(pkg, desc, group),
        f"urdf/{r}.urdf": write_urdf(desc, pkg),
        f"urdf/{r}_macro.xacro": write_macro_xacro(desc, pkg),
        f"urdf/{r}.ros2_control.xacro": write_ros2_control_xacro(desc),
        f"urdf/{r}.urdf.xacro": write_top_xacro(desc, pkg),
        "config/ros2_controllers.yaml": write_controllers_yaml(desc),
        "config/joint_limits.yaml": write_joint_limits_yaml(desc)[0],
        f"config/{r}.srdf": write_srdf(desc, group),
        "config/kinematics.yaml": write_kinematics_yaml(group),
        "launch/display.launch.py": write_display_launch(pkg, desc),
        "launch/control.launch.py": write_control_launch(pkg, desc),
        "rviz/display.rviz": write_rviz(desc),
    }
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8", newline="\n")
    for l in desc.links:
        for ref in (l.visual, l.collision):
            if ref is None:
                continue
            src = src_dir / ref.mesh
            if not src.exists():
                raise ExportError(f"link {l.name}: mesh {src} not found")
            dst = root / ref.mesh
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    return root
