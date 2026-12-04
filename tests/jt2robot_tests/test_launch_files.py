"""Generated launch files: compile, static checks, and a no-ROS execution smoke test.

Regression: display.launch.py once built ``PythonExpression(["not ", gui])``.
That compiles fine, but at launch time ROS evaluates the text ``not true`` and
fails with ``NameError: name 'true' is not defined``. So compiling is not
enough: the smoke test below runs every launch file's setup and evaluates every
node condition, for every allowed combination of launch-argument values,
against stand-ins for ``launch``/``launch_ros`` that behave like the real ones
for conditions and Python expressions.

An opt-in test runs the real ``ros2 launch`` in WSL (set JT2ROBOT_WSL_ROS=1).
"""

from __future__ import annotations

import ast
import importlib.util
import itertools
import os
import py_compile
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest


def _launch_files(root: Path) -> list[Path]:
    files = sorted((root / "launch").glob("*.launch.py"))
    assert files, "no launch files generated"
    return files


# ---------------------------------------------------------------- 1. compile
def test_launch_files_py_compile(ros2_package, tmp_path):
    _, root = ros2_package
    for f in _launch_files(root):
        py_compile.compile(str(f), cfile=str(tmp_path / (f.name + "c")), doraise=True)


# ---------------------------------------------------------------- 2. static
FORBIDDEN_NAMES = {"true", "false", "null", "none", "yes", "no"}


def test_launch_files_have_no_eval_or_bare_booleans(ros2_package):
    _, root = ros2_package
    for f in _launch_files(root):
        tree = ast.parse(f.read_text(encoding="utf-8"), str(f))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id not in FORBIDDEN_NAMES, f"{f.name}:{node.lineno}: bare name {node.id!r}"
                assert node.id not in ("PythonExpression", "eval"), \
                    f"{f.name}:{node.lineno}: {node.id} evaluates launch arguments as Python"
            if isinstance(node, ast.alias):
                assert node.name != "PythonExpression", f"{f.name}: imports PythonExpression"


# ---------------------------------------------------------------- 3. smoke test
class _Sub:
    """Stand-in substitution: ``perform(ctx)`` returns text, like launch.Substitution."""

    def __init__(self, *parts, **kw):
        self.parts, self.kw = parts, kw

    def perform(self, ctx) -> str:
        return "".join(_perform(p, ctx) for p in self.parts)


def _perform(x, ctx) -> str:
    if isinstance(x, str):
        return x
    if isinstance(x, (list, tuple)):
        return "".join(_perform(p, ctx) for p in x)
    return x.perform(ctx)


class LaunchConfiguration(_Sub):
    def __init__(self, name, default=None):
        super().__init__()
        self.name = name

    def perform(self, ctx) -> str:
        return ctx.args[self.name]


class PythonExpression(_Sub):
    """Like launch's: evaluates the joined text as Python (that is what broke)."""

    def perform(self, ctx) -> str:
        return str(eval(_perform(self.parts[0], ctx), {}, {}))


def _truthy(text: str) -> bool:
    """launch.conditions.evaluate_condition_expression."""
    t = text.strip().lower()
    if t in ("true", "1"):
        return True
    if t in ("false", "0"):
        return False
    raise ValueError(f"invalid condition value {text!r}")


class IfCondition:
    def __init__(self, predicate):
        self.predicate = predicate

    def evaluate(self, ctx) -> bool:
        return _truthy(_perform(self.predicate, ctx))


class UnlessCondition(IfCondition):
    def evaluate(self, ctx) -> bool:
        return not super().evaluate(ctx)


class DeclareLaunchArgument:
    def __init__(self, name, default_value=None, description="", choices=None):
        self.name, self.default, self.choices = name, default_value, choices


class OpaqueFunction:
    def __init__(self, function):
        self.function = function


class Node:
    def __init__(self, condition=None, parameters=(), arguments=(), **kw):
        self.condition, self.parameters, self.arguments, self.kw = condition, parameters, arguments, kw


class LaunchDescription(list):
    pass


def _stub_modules() -> dict[str, types.ModuleType]:
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        return m

    return {
        "launch": mod("launch", LaunchDescription=LaunchDescription),
        "launch.actions": mod("launch.actions", DeclareLaunchArgument=DeclareLaunchArgument,
                              OpaqueFunction=OpaqueFunction),
        "launch.conditions": mod("launch.conditions", IfCondition=IfCondition,
                                 UnlessCondition=UnlessCondition),
        "launch.substitutions": mod("launch.substitutions", Command=_Sub, FindExecutable=_Sub,
                                    LaunchConfiguration=LaunchConfiguration,
                                    PathJoinSubstitution=_Sub, PythonExpression=PythonExpression),
        "launch_ros": mod("launch_ros"),
        "launch_ros.actions": mod("launch_ros.actions", Node=Node),
        "launch_ros.parameter_descriptions": mod("launch_ros.parameter_descriptions",
                                                 ParameterValue=_Sub),
        "launch_ros.substitutions": mod("launch_ros.substitutions", FindPackageShare=_Sub),
    }


def _load(path: Path, monkeypatch):
    for name, m in _stub_modules().items():
        monkeypatch.setitem(sys.modules, name, m)
    spec = importlib.util.spec_from_file_location(path.stem.replace(".", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _arg_combinations(decls: list[DeclareLaunchArgument]):
    """Every combination of the declared choices (others at their default)."""
    names = [d.name for d in decls]
    options = [d.choices or [d.default] for d in decls]
    for combo in itertools.product(*options):
        yield dict(zip(names, combo))


def test_launch_setup_runs_for_all_argument_values(ros2_package, monkeypatch):
    desc, root = ros2_package
    for f in _launch_files(root):
        module = _load(f, monkeypatch)
        ld = module.generate_launch_description()
        decls = [a for a in ld if isinstance(a, DeclareLaunchArgument)]
        setups = [a for a in ld if isinstance(a, OpaqueFunction)]
        assert setups, f"{f.name}: no OpaqueFunction"
        for d in decls:
            assert d.default is not None, f"{f.name}: argument {d.name} has no default"
            assert d.choices is None or d.default in d.choices
        n_runs = 0
        for args in _arg_combinations(decls):
            ctx = types.SimpleNamespace(args=args)
            nodes = [n for s in setups for n in s.function(ctx)]
            started = [n for n in nodes if n.condition is None or n.condition.evaluate(ctx)]
            assert any(n.kw.get("package") == "robot_state_publisher" for n in started)
            n_runs += 1
        assert n_runs >= 2


def test_display_launch_switches_gui_and_rviz(ros2_package, monkeypatch):
    _, root = ros2_package
    module = _load(root / "launch" / "display.launch.py", monkeypatch)
    setup = next(a for a in module.generate_launch_description() if isinstance(a, OpaqueFunction))

    def started(**over):
        ctx = types.SimpleNamespace(args={"prefix": "", "start_pose": "zero", "gui": "true",
                                          "rviz": "true", **over})
        return {n.kw["package"] for n in setup.function(ctx)
                if n.condition is None or n.condition.evaluate(ctx)}

    assert started() == {"robot_state_publisher", "joint_state_publisher_gui", "rviz2"}
    assert started(gui="false", rviz="false") == {"robot_state_publisher", "joint_state_publisher"}
    # start_pose:=home passes the home values as joint_state_publisher 'zeros'
    ctx = types.SimpleNamespace(args={"prefix": "", "start_pose": "home", "gui": "true", "rviz": "true"})
    jsp = next(n for n in setup.function(ctx) if n.kw["package"] == "joint_state_publisher_gui")
    assert jsp.parameters[0]["zeros"]["shoulder_lift_joint"] == pytest.approx(-1.5707964)


def test_smoke_harness_catches_the_original_bug(monkeypatch):
    """The stand-ins must reproduce the original failure, or the tests above prove nothing."""
    for name, m in _stub_modules().items():
        monkeypatch.setitem(sys.modules, name, m)
    ctx = types.SimpleNamespace(args={"gui": "true"})
    bad = IfCondition(PythonExpression(["not ", LaunchConfiguration("gui")]))
    with pytest.raises(NameError, match="'true' is not defined"):
        bad.evaluate(ctx)
    assert UnlessCondition(LaunchConfiguration("gui")).evaluate(ctx) is False


# ---------------------------------------------------------------- 4. real ROS (opt-in)
WSL_DISTRO = os.environ.get("JT2ROBOT_WSL_DISTRO", "Ubuntu-22.04")


def _wsl_path(p: Path) -> str:
    p = p.resolve()
    return f"/mnt/{p.drive[0].lower()}{p.as_posix()[2:]}"


@pytest.mark.skipif(os.environ.get("JT2ROBOT_WSL_ROS") != "1" or shutil.which("wsl.exe") is None,
                    reason="set JT2ROBOT_WSL_ROS=1 to run ros2 launch in WSL (ROS 2 Humble)")
def test_ros2_launch_in_wsl(ros2_package, tmp_path):
    """Build the package in a temp WSL workspace and run both launch files headless."""
    _, root = ros2_package
    script = tmp_path / "check.sh"
    script.write_text(f"""set -e
source /opt/ros/humble/setup.bash
WS=$(mktemp -d)
mkdir -p $WS/src && cp -r '{_wsl_path(root)}' $WS/src/
cd $WS && colcon build --packages-select {root.name} > /dev/null
source install/setup.bash
for L in "display.launch.py gui:=false rviz:=false" "display.launch.py gui:=false rviz:=false start_pose:=home" "control.launch.py rviz:=false"; do
  echo "=== $L"
  timeout 8 ros2 launch {root.name} $L 2>&1 || true
done
rm -rf $WS
""", encoding="utf-8", newline="\n")
    res = subprocess.run(["wsl.exe", "-d", WSL_DISTRO, "--", "bash", _wsl_path(script)],
                         capture_output=True, timeout=300,
                         env={**os.environ, "MSYS_NO_PATHCONV": "1"})
    out = res.stdout.decode("utf-8", "replace").replace("\0", "")
    assert out.count("===") == 3, out
    assert "Caught exception" not in out, out
    assert "process has died" not in out, out
    assert "robot_state_publisher-1" in out, out
