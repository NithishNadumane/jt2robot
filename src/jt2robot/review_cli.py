"""``python -m jt2robot review robot.yaml [edits...]`` (FR-5).

Without edits: list joints (lowest confidence first) and links. With edits:
apply them in the order given, rebuild robot.yaml and the meshes in the same
folder, append the edits to robot.yaml's ``review`` list, and list again.

Edits (each may be repeated; robot.yaml names, as listed):

    --confirm JOINT|all             a human checked it
    --type JOINT TYPE               revolute | continuous | prismatic | fixed (fixed merges
                                    the two links)
    --axis JOINT X Y Z              axis in the joint frame, as in robot.yaml
    --home JOINT VALUE              joint value at which the CAD geometry is posed
    --limits JOINT KEY=VALUE ...    lower, upper, velocity, effort
    --rename-joint OLD NEW
    --rename-link OLD NEW
    --move-part PART LINK           move a part (id or unique file name) to another link
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path
from typing import TextIO

from .pipeline import open_session, write
from .review import JOINT_TYPES, apply_edit, make_edit
from .robot_yaml import load
from .schema import RobotDescription


class _Op(argparse.Action):
    """Collect edits in command-line order: args.ops = [(op, [values...]), ...]."""

    def __call__(self, parser, namespace, values, option_string=None):
        ops = getattr(namespace, "ops", None) or []
        ops.append((self.dest, list(values) if isinstance(values, list) else [values]))
        namespace.ops = ops


def add_parser(sub) -> None:
    r = sub.add_parser("review", help="list joints by confidence; confirm or fix them",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    r.add_argument("robot_yaml")
    r.set_defaults(ops=[])
    r.add_argument("--confirm", dest="confirm", action=_Op, metavar="JOINT")
    r.add_argument("--type", dest="set_type", action=_Op, nargs=2, metavar=("JOINT", "TYPE"))
    r.add_argument("--axis", dest="set_axis", action=_Op, nargs=4, metavar=("JOINT", "X", "Y", "Z"))
    r.add_argument("--home", dest="set_home", action=_Op, nargs=2, metavar=("JOINT", "VALUE"))
    r.add_argument("--limits", dest="set_limits", action=_Op, nargs="+",
                   metavar="JOINT KEY=VALUE")
    r.add_argument("--rename-joint", dest="rename_joint", action=_Op, nargs=2,
                   metavar=("OLD", "NEW"))
    r.add_argument("--rename-link", dest="rename_link", action=_Op, nargs=2,
                   metavar=("OLD", "NEW"))
    r.add_argument("--move-part", dest="move_part", action=_Op, nargs=2, metavar=("PART", "LINK"))
    r.add_argument("--width", type=int, default=110, help="wrap reasons at this width")


# ---------------------------------------------------------------- listing
def _vec(v) -> str:
    return "(" + ", ".join(f"{x:+.4f}" for x in v) + ")"


def review_list(desc: RobotDescription, out: TextIO, width: int = 110) -> None:
    """Joints, lowest confidence first (unconfirmed before confirmed), then links."""
    from .cli import _table                         # (cli imports this module)
    w = out.write
    r = desc.robot
    w(f"{r.name}: {len(desc.links)} links, {len(desc.joints)} joints, kinematics from "
      f"{r.source.kinematics}, {len(desc.review)} review edit(s), "
      f"{sum(j.confirmed for j in desc.joints)}/{len(desc.joints)} joints confirmed\n")
    joints = sorted(desc.joints, key=lambda j: (j.confirmed, j.confidence))
    rows = [["conf", "ok", "joint", "type", "parent -> child", "axis", "source"]]
    for j in joints:
        rows.append([f"{j.confidence:.2f}", "yes" if j.confirmed else "-", j.name, j.type,
                     f"{j.parent} -> {j.child}", _vec(j.axis) if j.type != "fixed" else "-",
                     j.source.method])
    lines = _table(rows, {0})
    w("\nJoints (lowest confidence first):\n" + lines[0] + "\n")
    for line, j in zip(lines[1:], joints):
        w(line + "\n")
        for why in j.confidence_notes + [f"review: {x}" for x in j.review]:
            w(textwrap.fill(why, width, initial_indent="        - ",
                            subsequent_indent="          ") + "\n")
    rows = [["link", "parts", "mass kg", "source"]]
    for l in desc.links:
        rows.append([l.name, str(len(l.source_ids)),
                     "-" if l.inertial.mass is None else f"{l.inertial.mass:g}",
                     l.source_name or "-"])
    w("\nLinks:\n" + "\n".join(_table(rows, {1, 2})) + "\n")
    for l in desc.links:
        for x in l.review:
            w(f"  {l.name}: {x}\n")


# ---------------------------------------------------------------- edits
def _parse(op: str, vals: list[str]) -> tuple[str, object]:
    """(target name, value) for make_edit."""
    if op == "confirm":
        return vals[0], None
    if op == "set_type":
        if vals[1] not in JOINT_TYPES:
            raise ValueError(f"--type: {vals[1]!r} is not one of {', '.join(JOINT_TYPES)}")
        return vals[0], vals[1]
    if op == "set_axis":
        return vals[0], tuple(float(x) for x in vals[1:4])
    if op == "set_home":
        return vals[0], float(vals[1])
    if op == "set_limits":
        if len(vals) < 2 or any("=" not in kv for kv in vals[1:]):
            raise ValueError("--limits JOINT KEY=VALUE [KEY=VALUE ...]")
        return vals[0], {kv.split("=", 1)[0]: float(kv.split("=", 1)[1]) for kv in vals[1:]}
    if op == "move_part":
        return vals[1], vals[0]                     # target link, part
    return vals[0], vals[1]                         # renames


def cmd_review(args: argparse.Namespace, out: TextIO) -> int:
    path = Path(args.robot_yaml)
    desc = load(path)
    if not args.ops:
        review_list(desc, out, args.width)
        return 0
    src = desc.robot.source
    out.write(f"Re-reading {src.file} (with {len(desc.review)} earlier review edit(s))...\n")
    s = open_session(src.file, src.hints_file, src.ignore_kinematics, src.flatten_tree,
                     desc.review)
    for n in s.review_notes:
        if "skipped" in n:
            out.write(f"  ! {n}\n")
    cur = s.build()
    pending = list(args.ops)
    while pending:
        op, vals = pending.pop(0)
        if op == "confirm" and vals[0] == "all":    # every unconfirmed detected joint, now
            pending[:0] = [("confirm", [j.name]) for j in cur.joints
                           if not j.confirmed and j.source.source_name]
            continue
        text = f"{op} {' '.join(vals)}"
        try:
            target, value = _parse(op, vals)
            e = make_edit(cur, s.det, s.hashes, op, target, value, text)
        except (KeyError, ValueError) as exc:
            out.write(f"error: {text}: {exc.args[0] if exc.args else exc}\nnothing saved\n")
            return 2
        err = apply_edit(s.det, e)
        if err is not None:
            out.write(f"error: {text}: {err}\nnothing saved\n")
            return 2
        s.edits.append(e)
        cur = s.build()                             # names for the next edit
        out.write(f"  {text}\n")
    new, _, p = write(s, path.parent)
    out.write(f"Saved {p} ({len(new.review)} review edit(s))\n\n")
    review_list(new, out, args.width)
    return 0
