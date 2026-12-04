"""Command line: ``jtreader inspect <file>`` and ``jtreader export <file> -o out/``."""

from __future__ import annotations

import argparse
import logging

import numpy as np
import sys
from collections import Counter
from typing import Sequence, TextIO

from . import read_jt
from .binary import JTFormatError
from .cojt_kinematics import summary_lines
from .containers import ContainerError
from .model import JTModel, Node
from .properties import units_scale

# Node kinds that are not shown as tree lines: their children are shown instead.
_TRANSPARENT = {"Group", "LOD", "RangeLOD", "Switch", "BaseNode"}
_SHAPES = {"BaseShape", "VertexShape", "TriStripSetShape", "PolygonSetShape", "PolylineSetShape",
           "PointSetShape", "NullShape", "PrimitiveSetShape"}


def _fmt_size(n: int | None) -> str:
    return "?" if n is None else f"{n:,}"


def _pos(m) -> str:
    t = m[:3, 3]
    return f"({t[0]:+.4f}, {t[1]:+.4f}, {t[2]:+.4f})"


def _shape_count(n: Node) -> int:
    return sum(1 for _, c in n.walk() if c.kind in _SHAPES)


def tree_lines(model: JTModel) -> list[str]:
    """Assembly tree: Instance nodes are merged with the node they point to,
    grouping/LOD nodes are flattened, and parts show their shape count."""
    if model.root is None:
        return ["(no assembly tree)"]
    link_of_path = {}
    if model.kinematics is not None:
        link_of_path = {l.node_path: l.name for l in model.kinematics.links if l.node_path}
    rows: list[tuple[str, str]] = []

    def label(n: Node, display_name: str) -> str:
        if n.kind == "Part":
            k = f"part, {_shape_count(n)} shape(s)"
        elif n.kind == "MetaData":
            k = "assembly"
        else:
            k = n.kind.lower()
        if n.path in link_of_path:
            k += f", link {link_of_path[n.path]}"
        return f"{display_name}  [{k}]"

    def visible_children(n: Node) -> list[tuple[str, Node]]:
        out: list[tuple[str, Node]] = []
        for c in n.children:
            if c.kind == "Instance" and len(c.children) == 1:
                out.append((c.name, c.children[0]))
            elif c.kind in _TRANSPARENT:
                out.extend(visible_children(c))
            elif c.kind in _SHAPES:
                continue
            else:
                out.append((c.name, c))
        return out

    def rec(n: Node, name: str, prefix: str, tail: str) -> None:
        rows.append((prefix + label(n, name), _pos(n.world_transform)))
        if n.kind == "Part":
            return
        kids = visible_children(n)
        for i, (cname, c) in enumerate(kids):
            last = i == len(kids) - 1
            rec(c, cname, tail + ("└─ " if last else "├─ "), tail + ("   " if last else "│  "))

    rec(model.root, model.root.name, "", "")
    width = max(len(r[0]) for r in rows) + 2
    return [f"{r[0]:<{width}}{r[1]}" for r in rows]


def part_bbox(part) -> tuple | None:
    """World-space bounding box (metres) of a part's meshes."""
    pts = [m.vertices @ s.world_transform[:3, :3].T + s.world_transform[:3, 3]
           for s in part.shapes if s.mesh is not None and len(s.mesh.vertices)
           for m in [s.mesh]]
    if not pts:
        return None
    allp = np.concatenate(pts)
    return allp.min(axis=0), allp.max(axis=0)


def mesh_lines(model: JTModel) -> list[str]:
    rows = []
    lo_all, hi_all = np.full(3, np.inf), np.full(3, -np.inf)
    total = 0
    for p in model.parts:
        tris = sum(len(m.triangles) for m in p.meshes)
        total += tris
        bb = part_bbox(p)
        if bb is None:
            rows.append(f"  {p.name:<42} {tris:>7}  (no mesh)")
            continue
        lo, hi = bb
        lo_all, hi_all = np.minimum(lo_all, lo), np.maximum(hi_all, hi)
        size = hi - lo
        rows.append(f"  {p.name:<42} {tris:>7}  {_v3(lo)}  {_v3(hi)}  {_v3(size)}  {p.link or ''}")
    head = [f"  {'part':<42} {'tris':>7}  {'world bbox min (m)':<26}  {'world bbox max (m)':<26}  "
            f"{'size (m)':<26}  link"]
    tail = [f"  {'TOTAL':<42} {total:>7}"]
    if np.isfinite(lo_all).all():
        tail.append(f"  whole model bbox: min {_v3(lo_all)}  max {_v3(hi_all)}  size {_v3(hi_all - lo_all)}")
    return head + rows + tail


def _v3(a) -> str:
    return f"({a[0]:+.4f}, {a[1]:+.4f}, {a[2]:+.4f})"


def print_inspect(model: JTModel, out: TextIO = sys.stdout, segments: bool = True) -> None:
    h = model.header
    w = lambda s="": print(s, file=out)  # noqa: E731
    w(f"Source       : {model.source}")
    w(f"JT file      : {model.file.name} ({len(model.file.data):,} bytes)")
    w(f"Version      : {h.version}   [{h.version_string}]")
    w(f"Byte order   : {h.byte_order} = {h.byte_order_name}")
    w(f"TOC offset   : {h.toc_offset}")
    w(f"LSG segment  : {h.lsg_segment_id}")
    w(f"Segments     : {len(model.segments)}")
    sc = units_scale(model.units)
    w(f"Units        : {model.units or 'not stated (assuming metres)'}"
      + (f"  (1 unit = {sc:g} m)" if sc else ""))
    for label, k in (("Model name", "Name::"), ("Native CAD", "Native System::"),
                     ("Source format", "Source Format::"), ("Creator", "Creator::"),
                     ("JT Open", "JT_PROP_JTOPENTOOLKIT_VERSION"),
                     ("DirectModel", "JT_PROP_DIRECTMODEL_VERSION")):
        if k in model.properties:
            w(f"{label:<13}: {model.properties[k]}")
    if segments:
        _print_segments(model, w)
    w()
    w(f"Assembly tree ({len(model.parts)} parts; world origin of each node in metres)")
    for line in tree_lines(model):
        w("  " + line)
    if any(sh.mesh is not None for p in model.parts for sh in p.shapes):
        w()
        stats = model.properties.get("_mesh_stats", {})
        w(f"Meshes (shapes decoded: {stats.get('decoded', '?')}, failed: {stats.get('failed', 0)}, "
          f"without geometry: {stats.get('skipped', 0)})")
        for line in mesh_lines(model):
            w(line)
    if model.kinematics is not None:
        w()
        w("Kinematics")
        for line in summary_lines(model.kinematics):
            w("  " + line)


def _print_segments(model: JTModel, w) -> None:
    h = model.header
    w()
    w(f"{'#':>3}  {'offset':>8}  {'type':<26} {'stored':>8}  {'data':>8}  {'compr':<5}  segment ID")
    for i, s in enumerate(model.segments):
        t = f"{s.header.segment_type:>2} {s.type_name}"
        comp = s.algorithm if s.compressed else "no"
        mark = "  <- LSG" if s.entry.segment_id == h.lsg_segment_id else ""
        w(f"{i:>3}  {s.entry.offset:>8}  {t:<26} {_fmt_size(s.stored_size):>8}  "
          f"{_fmt_size(s.data_size):>8}  {comp:<5}  {s.entry.segment_id}{mark}")
        for p in s.problems:
            w(f"       ! {p}")
    w()
    counts = Counter(s.type_name for s in model.segments)
    w("Segment types: " + ", ".join(f"{n} x{c}" for n, c in sorted(counts.items())))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="jtreader", description="Read JT (ISO 14306) files.")
    ap.add_argument("-v", "--verbose", action="store_true", help="show info-level log messages")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ins = sub.add_parser("inspect", help="print header, segments and structure")
    p_ins.add_argument("path", help=".jt file, .cojt folder or .zip")
    p_ins.add_argument("--no-segments", action="store_true", help="omit the segment table")
    p_exp = sub.add_parser("export", help="export parts as .glb plus tree.json")
    p_exp.add_argument("path", help=".jt file, .cojt folder or .zip")
    p_exp.add_argument("-o", "--out", default="out", help="output folder (default: out)")
    p_exp.add_argument("--format", choices=("glb", "stl"), default="glb")
    p_exp.add_argument("--z-up", action="store_true",
                       help="keep the JT Z-up axes in .glb files (default: rotate to glTF Y-up)")
    p_prev = sub.add_parser("preview", help="render a .glb to a PNG picture")
    p_prev.add_argument("glb", help="exported .glb file (e.g. out/assembly.glb)")
    p_prev.add_argument("-o", "--out", required=True, help="PNG file to write")
    p_prev.add_argument("--view", default="side", help="side, side-x, front, back, top or iso")
    p_prev.add_argument("--size", default="700x1000", help="WIDTHxHEIGHT in pixels")
    args = ap.parse_args(argv)

    # Part names may hold non-ASCII characters (e.g. "rør"); never fail on the console code page.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    if args.cmd == "preview":
        from .preview import render_glb
        try:
            w, h = (int(x) for x in args.size.lower().split("x"))
            render_glb(args.glb, args.out, view=args.view, width=w, height=h)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"wrote {args.out}")
        return 0
    try:
        model = read_jt(args.path)
    except (ContainerError, JTFormatError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.cmd == "inspect":
        print_inspect(model, segments=not args.no_segments)
        return 0
    from .export import export_model
    summary = export_model(model, args.out, fmt=args.format, y_up=not args.z_up)
    print(f"wrote {summary['parts_written']} part file(s) to {summary['dir']}/parts/")
    if "assembly" in summary:
        print(f"wrote {summary['dir']}/{summary['assembly']} (all parts in one file)")
    print(f"wrote {summary['dir']}/tree.json")
    if summary["parts_skipped"]:
        print(f"skipped (no geometry): {', '.join(summary['parts_skipped'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
