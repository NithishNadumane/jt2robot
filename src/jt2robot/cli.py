"""Command line.

    python -m jt2robot build <file> [--hints h.yaml] -o out/      (one shot: robot.yaml + ROS 2
                                                                  package + report.md + zip)
    python -m jt2robot convert <file> [--hints h.yaml] [--ignore-kinematics] [--flatten-tree]
                               [--discard-review] -o out_robot/
    python -m jt2robot review out_robot/robot.yaml [--confirm J] [--type J fixed] ...
    python -m jt2robot detect <file> [--hints h.yaml] [--ignore-kinematics] [--flatten-tree]
                              [--compare] [-o report.md] [--notes notes.md]
    python -m jt2robot ros2 out_robot/robot.yaml -o out_ros/
    python -m jt2robot schema [-o schema/robot.schema.json]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from typing import Sequence, TextIO

from jtreader import ContainerError, JTFormatError, read_jt

from .build import NoKinematicsError, build_description
from .detect import detect_joints, from_tecnomatix
from .detect_compare import (NUMERIC_COLS, compare_detections, flatten_assembly, joint_rows,
                             link_rows, markdown_table, remap_parts)
from .hints import load_hints
from .links import LinkGeometry, export_links, home_pose_error
from .pipeline import open_session, previous_review, write
from .review_cli import add_parser as add_review_parser, cmd_review
from .robot_yaml import save
from .oneshot import BuildError, build as build_all
from .ros2_export import ExportError, export_ros2
from .schema import RobotDescription, json_schema
from .kinematics import rpy_from_matrix
from .urdf_fk import URDF
from .validate import compare, describe_transform, write_report

DEFAULT_SCHEMA = Path("schema/robot.schema.json")


def _table(rows: list[list[str]], right: set[int] = frozenset()) -> list[str]:
    """Rows of cells -> aligned lines (column widths from the content)."""
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return ["  " + "  ".join(c.rjust(w[i]) if i in right else c.ljust(w[i])
                             for i, c in enumerate(r)).rstrip() for r in rows]


def _f(v: float | None, fmt: str) -> str:
    return "-" if v is None else format(v, fmt)


def _hinted(src: dict[str, str], key: str) -> str:
    return "*" if src.get(key, "").startswith("hint") else ""


def summary(desc: RobotDescription, method: str, out: TextIO) -> None:
    r = desc.robot
    w = out.write
    w(f"Robot {r.name}: base_link={r.base_link}, kinematics from {method}, "
      f"source JT {r.source.jt_version} ({r.source.jt_units})\n")

    rows = [["link", "source", "parts", "mass kg", "com (m, link frame)", "visual", "collision"]]
    for l in desc.links:
        I = l.inertial
        rows.append([l.name, l.source_name or "-", str(len(l.source_ids)),
                     _f(I.mass, ".4f") + _hinted(I.source, "mass"),
                     "-" if I.com is None else "(" + ", ".join(f"{v:+.4f}" for v in I.com) + ")",
                     l.visual.mesh if l.visual else "-", l.collision.mesh if l.collision else "-"])
    w(f"\nLinks ({len(desc.links)}):\n" + "\n".join(_table(rows, {2, 3})) + "\n")

    rows = [["joint", "ctrl", "type", "parent -> child", "origin xyz (m)", "axis",
             "lower", "upper", "vel", "effort", "home"]]
    for j in desc.joints:
        L = j.limits
        rows.append([j.name, j.source.controller_name or "-", j.type, f"{j.parent} -> {j.child}",
                     "(" + ", ".join(f"{v:+.6f}" for v in j.origin.xyz) + ")",
                     "(" + ", ".join(f"{v:+g}" for v in j.axis) + ")",
                     _f(L.lower, "+.4f") + _hinted(L.source, "lower"),
                     _f(L.upper, "+.4f") + _hinted(L.source, "upper"),
                     _f(L.velocity, ".4f") + _hinted(L.source, "velocity"),
                     _f(L.effort, "g") + _hinted(L.source, "effort"), f"{j.home:+.4f}"])
    w(f"\nJoints ({len(desc.joints)}), at the zero pose (rpy = 0, link frames world-aligned):\n"
      + "\n".join(_table(rows, {6, 7, 8, 9, 10})) + "\n  (* = value from hints file)\n")

    if desc.interfaces:
        rows = [["interface", "type", "link", "xyz (m)", "rpy (rad)"]]
        for i in desc.interfaces:
            rows.append([i.name, i.type, i.link, "(" + ", ".join(f"{v:+.5f}" for v in i.origin.xyz) + ")",
                         "(" + ", ".join(f"{v:+.4f}" for v in i.origin.rpy) + ")"])
        w(f"\nInterfaces ({len(desc.interfaces)}), from hints:\n" + "\n".join(_table(rows)) + "\n")
    if desc.notes:
        w("\nNotes:\n")
        for n in desc.notes:
            w(f"  - {n}\n")


def geometry_report(geo: dict[str, LinkGeometry], desc: RobotDescription, out: TextIO) -> None:
    rows = [["link", "parts", "tris", "hull tris", "size in link frame (m)", "volume cm3",
             "density kg/m3", "solid from"]]
    for l in desc.links:
        g = geo[l.name]
        if g.visual is None:
            rows.append([l.name, "0", "-", "-", "-", "-", "-", "-"])
            continue
        lo, hi = g.visual.bbox
        rows.append([l.name, str(len(g.parts)), str(len(g.visual.triangles)),
                     str(len(g.collision.triangles)),
                     "(" + ", ".join(f"{v:.4f}" for v in hi - lo) + ")",
                     _f(None if g.volume is None else g.volume * 1e6, ".1f"),
                     _f(g.density, ".0f"),
                     ", ".join(f"{k} x{n}" for k, n in sorted(g.solid_methods.items())) or "-"])
    out.write("\nLink geometry (visual = merged parts, collision = convex hull):\n"
              + "\n".join(_table(rows, {1, 2, 3, 5, 6})) + "\n")
    rows = [["link", "mass", "com (m)", "ixx", "iyy", "izz", "ixy", "ixz", "iyz"]]
    for l in desc.links:
        I = l.inertial
        if I.inertia is None:
            continue
        rows.append([l.name, f"{I.mass:g}", "(" + ", ".join(f"{v:+.4f}" for v in I.com) + ")"]
                    + [f"{I.inertia[k]:.3e}" for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")])
    out.write("\nInertials (link frame, inertia about the CoM, kg m2):\n"
              + "\n".join(_table(rows, set(range(3, 9)))) + "\n")


def cmd_convert(args: argparse.Namespace, out: TextIO) -> int:
    # FR-10: review edits of an earlier robot.yaml in the output folder are replayed
    edits, problem = ([], None) if args.discard_review else previous_review(args.output)
    if problem:
        out.write(f"warning: {problem}\n")
    s = open_session(args.file, args.hints, args.ignore_kinematics, args.flatten_tree, edits)
    try:
        desc, geo, path = write(s, args.output)
    except NoKinematicsError as exc:
        out.write(f"error: {exc}\n")
        return 3
    model, det = s.model, s.det
    if edits:
        ok = sum(n.endswith("applied") for n in s.review_notes)
        out.write(f"Review edits kept from the earlier robot.yaml: {ok}/{len(edits)} applied\n")
        for n in s.review_notes:
            if not n.endswith("applied"):
                out.write(f"  ! {n}\n")
    summary(desc, det.method, out)
    geometry_report(geo, desc, out)
    err = home_pose_error(desc, model, geo)
    out.write(f"\nCheck: link meshes placed by FK at q = home vs JT geometry: "
              f"max deviation {err * 1e3:.4f} mm\n")
    out.write(f"\nWrote {path}, meshes/visual/*.dae, meshes/collision/*.stl, "
              f"preview/zero_pose.glb, preview/home_pose.glb\n")
    return 0


BUILD_EXIT = {"no_joints": 3}


def cmd_build(args: argparse.Namespace, out: TextIO) -> int:
    """One shot: JT -> robot.yaml -> ROS 2 package -> report.md -> zip."""
    w = out.write
    try:
        res = build_all(args.file, args.hints, args.output,
                        ignore_kinematics=args.ignore_kinematics, flatten_tree=args.flatten_tree,
                        keep_review=not args.discard_review, package=args.package,
                        group=args.group, review_threshold=args.review_threshold)
    except BuildError as exc:
        w(f"error ({exc.kind}): {exc}\n")
        return BUILD_EXIT.get(exc.kind, 2)
    d = res.desc
    w(f"{d.robot.name}: JT {d.robot.source.jt_version}, {len(res.session.model.parts)} parts, "
      f"kinematics from {d.robot.source.kinematics}; {len(d.links)} links, {len(d.joints)} joints"
      + (f", {len(d.review)} review edit(s) replayed" if d.review else "") + "\n")
    for x in res.warnings:
        w(f"  ! {x}\n")
    nr = res.needs_review
    w(f"\nNeeds review (confidence < {res.review_threshold:g}, not confirmed): "
      f"{len(nr) or 'none'}\n")
    for j in nr:
        w(f"  {j.confidence:.2f}  {j.name}  {j.type}  {j.parent} -> {j.child}\n")
    w("\nChecks:\n")
    for c in res.checks:
        w(f"  {c.status:4}  {c.name}: {c.detail}\n")
    rel = lambda p: p.as_posix()  # noqa: E731
    w(f"\nWrote {rel(res.robot_yaml)}, {rel(res.package)}/ (URDF {rel(res.urdf)}), "
      f"{rel(res.report)}, {rel(res.zip)}\n")
    return 0 if res.ok else 1


def cmd_detect(args: argparse.Namespace, out: TextIO) -> int:
    """Run joint detection only; optionally compare it with the CAD surfaces and the
    file's Tecnomatix data."""
    hints = load_hints(args.hints) if args.hints else None
    model = read_jt(args.file, meshes=True)
    ref = from_tecnomatix(model) if args.compare else None
    w = out.write
    if args.flatten_tree:
        model, id_map = flatten_assembly(model)
        if ref is not None:
            ref = remap_parts(ref, id_map)
        w(f"Assembly tree flattened: {len(model.parts)} parts directly under the root; no link "
          "nodes, no kinematics, no Tecnomatix properties\n")
    det = detect_joints(model, hints, ignore_kinematics=args.ignore_kinematics)
    w(f"Detection method: {det.method}\n")
    for m in det.messages:
        w(f"  - {m}\n")
    if not det.found:
        return 3
    rows = [["joint", "type", "parent -> child", "axis source", "conf", "axis point (m)",
             "axis dir"]]
    for j in det.joints:
        rows.append([j.name, j.type, f"{j.parent} -> {j.child}", j.axis_source,
                     f"{j.confidence:.2f}", "(" + ", ".join(f"{v:+.5f}" for v in j.axis_point) + ")",
                     "(" + ", ".join(f"{v:+.5f}" for v in j.axis_dir) + ")"])
    w(f"\nLinks ({len(det.links)}): " + "; ".join(f"{l.name} [{len(l.part_paths)} part(s)]"
                                                 for l in det.links) + "\n")
    w(f"\nJoints ({len(det.joints)}), world frame, stored pose:\n" + "\n".join(_table(rows)) + "\n")
    if not args.compare:
        return 0
    if ref is None or not ref.found:
        w("\n--compare: the file has no Tecnomatix kinematics to compare with\n")
        return 2
    c = compare_detections(ref, det)
    w("\nLinks vs Tecnomatix:\n" + "\n".join(_table(link_rows(c), {1})) + "\n")
    jr = joint_rows(c)
    legend = ("(a) vs CAD [pass/fail]: number of CAD surfaces of revolution of both links near "
              "the joint within 1 deg / 1 mm of the detected axis, and the largest angle and "
              "distance (at the contact) between the detected axis and any of them. "
              "(b) vs Tecnomatix [informational]: angle between the axis lines, distance of the "
              "detected axis from the Tecnomatix axis at the contact.")
    w("\nJoints:\n" + legend + "\n" + "\n".join(_table(jr, NUMERIC_COLS)) + "\n")
    for j in c.extra:
        w(f"  extra joint (not in Tecnomatix): {j.name} {j.type} {j.parent} -> {j.child} "
          f"(conf {j.confidence:.2f})\n")
    ok = c.passed(args.angle_tol, args.pos_tol)
    found = sum(j.test is not None for j in c.joints)
    verdict = (f"{found}/{len(c.joints)} joints found, {len(c.extra)} extra; "
               f"(a) vs CAD: max angle {c.max_cad_angle:.4f} deg, max position {c.max_cad_pos:.4f} "
               f"mm: {'PASS' if ok else 'FAIL'} (target {args.angle_tol:g} deg / "
               f"{args.pos_tol:g} mm); (b) vs Tecnomatix: max angle {c.max_angle:.4f} deg, "
               f"max position {c.max_pos:.4f} mm")
    w(f"\n{verdict}\n")
    if args.output:
        p = Path(args.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        hint_txt = f", hints `{Path(args.hints).as_posix()}`" if args.hints else ""
        flat_txt = ", assembly tree flattened" if args.flatten_tree else ""
        notes = ""
        if args.notes and Path(args.notes).exists():
            notes = ("\n## Notes\n\n" + Path(args.notes).read_text(encoding="utf-8").strip()
                     + "\n")
        extra = "".join(f"- extra joint (not in Tecnomatix): `{j.name}` {j.type} "
                        f"{j.parent} -> {j.child} (conf {j.confidence:.2f})\n" for j in c.extra)
        nl = "\n"
        p.write_text(f"# Joint detection vs CAD and Tecnomatix: {Path(args.file).name}\n\n"
                     f"Detection: `{det.method}`{hint_txt}{flat_txt}.\n\n"
                     + markdown_table(link_rows(c), {1}) + nl * 2 + legend + nl * 2
                     + markdown_table(jr, NUMERIC_COLS) + nl * 2 + extra
                     + f"\n**{verdict}**\n" + notes, encoding="utf-8")
        w(f"Wrote {p}\n")
    return 0 if ok else 1


def cmd_ros2(args: argparse.Namespace, out: TextIO) -> int:
    root = export_ros2(args.robot_yaml, args.output, package=args.package, group=args.group)
    files = sorted(str(f.relative_to(root)).replace("\\", "/") for f in root.rglob("*") if f.is_file())
    out.write(f"Wrote ROS 2 package {root} ({len(files)} files):\n")
    for f in files:
        out.write(f"  {f}\n")
    return 0


def cmd_validate(args: argparse.Namespace, out: TextIO) -> int:
    ours, ref = URDF(args.urdf), URDF(args.reference)
    main_cmp = compare(ours, ref, args.base, args.ref_base, args.tip, args.n, args.seed)
    aligned = (compare(ours, ref, args.base, args.ref_aligned_base, args.tip, args.n, args.seed)
               if args.ref_aligned_base and args.ref_aligned_base in ref.links else None)
    c = aligned or main_cmp
    # tool0 orientation at the zero pose, each in its own (aligned) base frame
    R0 = ours.pose({}, args.base, args.tip)[:3, :3]
    rpy = ", ".join(f"{v:+.4f}" for v in np.degrees(rpy_from_matrix(R0)))
    tool_note = (f"`{args.tip}` is placed by the hints file: origin d6 = 0.0823 m along the "
                 f"wrist_3 axis, z along that axis (out of the flange), x towards base +X at "
                 f"the zero pose (`x_ref: [1, 0, 0]`). At q = 0 its orientation in "
                 f"`{args.base}` is rpy ({rpy}) deg. Without any tool-side correction, the "
                 f"orientation error against ur_description's `{args.tip}` is at most "
                 f"**{c.max_rot_deg:.6f} deg** over all configurations, so the two `{args.tip}` frames "
                 f"are the same frame (same x, y and z axes).")
    ref_dir = Path(args.reference).parent
    logs = {}
    for label, fname in (("Generated URDF (via xacro)", "check_urdf_generated.log"),
                         ("ur_description UR5", "check_urdf_official.log")):
        if (ref_dir / fname).exists():
            logs[label] = (ref_dir / fname).read_text(encoding="utf-8", errors="replace")
    ver_file = ref_dir / "ur_description_version.txt"
    ver = ver_file.read_text().strip() if ver_file.exists() else None
    rel = lambda p: Path(p).as_posix()  # noqa: E731
    notes = []
    if args.notes and Path(args.notes).exists():   # robot-specific findings, one "- " bullet per line
        notes = [l[2:].strip() for l in Path(args.notes).read_text(encoding="utf-8").splitlines()
                 if l.startswith("- ")]
    path = write_report(args.output, main_cmp, aligned, rel(args.urdf), rel(args.reference),
                        args.pos_tol, args.rot_tol, logs, ver, tool_note, notes)
    out.write(f"Base: reference {main_cmp.ref_base} in {main_cmp.ours_base}: "
              f"{describe_transform(main_cmp.base_transform)}\n")
    if aligned:
        out.write(f"Base: reference {aligned.ref_base} in {aligned.ours_base}: "
                  f"{describe_transform(aligned.base_transform)}\n")
    out.write(f"Axes: " + ", ".join(f"{a.joint} {'+' if a.sign > 0 else '-'}{a.line_dist_mm:.4f}mm"
                                    for a in c.axes) + "\n")
    out.write(f"{len(c.configs)} configurations: max position error {c.max_pos_mm:.4f} mm, "
              f"max orientation error {c.max_rot_deg:.6f} deg\n")
    ok = c.max_pos_mm <= args.pos_tol and c.max_rot_deg <= args.rot_tol and not c.missing_joints
    out.write(f"{'PASS' if ok else 'FAIL'} (tolerances {args.pos_tol:g} mm / {args.rot_tol:g} deg)\n")
    out.write(f"Wrote {path}\n")
    return 0 if ok else 1


def cmd_schema(args: argparse.Namespace, out: TextIO) -> int:
    p = Path(args.output)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(json_schema(), indent=2) + "\n", encoding="utf-8")
    out.write(f"Wrote {p}\n")
    return 0


def main(argv: Sequence[str] | None = None, out: TextIO | None = None) -> int:
    out = out or sys.stdout
    ap = argparse.ArgumentParser(prog="jt2robot", description="JT -> robot.yaml -> ROS 2")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="build robot.yaml from a .jt/.cojt/.zip")
    c.add_argument("file")
    c.add_argument("--hints", help="hint YAML (efforts, masses, mount points)")
    c.add_argument("-o", "--output", default="out_robot")
    c.add_argument("--ignore-kinematics", action="store_true",
                   help="do not use the file's Tecnomatix kinematics (hint joints / geometry)")
    c.add_argument("--flatten-tree", action="store_true",
                   help="test: put every part directly under the root (no link nodes, no "
                        "Tecnomatix data) before detection; implies --ignore-kinematics")
    c.add_argument("--discard-review", action="store_true",
                   help="do not replay the review edits of an earlier robot.yaml in the "
                        "output folder")
    add_review_parser(sub)
    b = sub.add_parser("build", help="one shot: JT -> robot.yaml + ROS 2 package (plain .urdf "
                                      "included) + report.md + zip")
    b.add_argument("file", help=".jt file, .cojt folder or .zip")
    b.add_argument("--hints", help="hint YAML (efforts, masses, mount points, joints)")
    b.add_argument("-o", "--output", default="out")
    b.add_argument("--ignore-kinematics", action="store_true",
                   help="do not use the file's Tecnomatix kinematics (hint joints / geometry)")
    b.add_argument("--flatten-tree", action="store_true",
                   help="test: put every part directly under the root before detection")
    b.add_argument("--discard-review", action="store_true",
                   help="do not replay the review edits of an earlier robot.yaml in the output")
    b.add_argument("--package", help="ROS 2 package name (default <robot>_description)")
    b.add_argument("--group", default="manipulator", help="MoveIt planning group name")
    b.add_argument("--review-threshold", type=float, default=0.8,
                   help="joints below this confidence are listed as 'needs review'")
    d = sub.add_parser("detect", help="detect joints only (optionally compare with Tecnomatix)")
    d.add_argument("file")
    d.add_argument("--hints", help="hint YAML (links/joints structure, names)")
    d.add_argument("--ignore-kinematics", action="store_true",
                   help="do not use the file's Tecnomatix kinematics (hint joints / geometry)")
    d.add_argument("--compare", action="store_true",
                   help="compare with the CAD surfaces and the file's Tecnomatix kinematics")
    d.add_argument("--flatten-tree", action="store_true",
                   help="test: put every part directly under the root (no link nodes, no "
                        "Tecnomatix data) before detection; implies --ignore-kinematics")
    d.add_argument("--angle-tol", type=float, default=0.1, help="deg")
    d.add_argument("--pos-tol", type=float, default=0.1, help="mm")
    d.add_argument("-o", "--output", help="write the comparison as Markdown")
    d.add_argument("--notes", help="Markdown appended to the report (file-specific findings)")
    r = sub.add_parser("ros2", help="robot.yaml -> ROS 2 colcon package (URDF, xacro, "
                                     "ros2_control, MoveIt 2 config, launch)")
    r.add_argument("robot_yaml")
    r.add_argument("-o", "--output", default="out_ros")
    r.add_argument("--package", help="package name (default <robot>_jt_description)")
    r.add_argument("--group", default="ur_manipulator", help="MoveIt planning group name")
    v = sub.add_parser("validate", help="compare the generated URDF with a reference URDF")
    v.add_argument("--urdf", default="validation/reference/ur5_jt_from_xacro.urdf")
    v.add_argument("--reference", default="validation/reference/ur5_official.urdf")
    v.add_argument("--base", default="base_link", help="base frame of the generated URDF")
    v.add_argument("--ref-base", default="base_link", help="base frame of the reference")
    v.add_argument("--ref-aligned-base", default="base",
                   help="reference frame expected to equal --base (skipped if absent)")
    v.add_argument("--tip", default="tool0")
    v.add_argument("-n", type=int, default=20, help="number of random configurations")
    v.add_argument("--seed", type=int, default=2026)
    v.add_argument("--pos-tol", type=float, default=1.0, help="mm")
    v.add_argument("--rot-tol", type=float, default=0.1, help="deg")
    v.add_argument("--notes", default="validation/ur5_notes.md",
                   help="Markdown bullets with robot-specific findings, added to the report")
    v.add_argument("-o", "--output", default="validation/validation_report.md")
    s = sub.add_parser("schema", help="write the JSON Schema of robot.yaml")
    s.add_argument("-o", "--output", default=str(DEFAULT_SCHEMA))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    try:
        return {"build": cmd_build, "convert": cmd_convert, "detect": cmd_detect, "review": cmd_review,
                "ros2": cmd_ros2, "validate": cmd_validate,
                "schema": cmd_schema}[args.cmd](args, out)
    except (JTFormatError, ContainerError, FileNotFoundError, ValueError) as exc:
        out.write(f"error: {exc}\n")
        return 2
