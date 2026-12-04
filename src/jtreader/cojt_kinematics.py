"""Tecnomatix kinematics: .cojt side files plus Tecnomatix properties inside the JT.

None of this is part of the JT spec; it is application data. Every rule
below was checked against the UR5 sample.

Side files (.cojt folder)
-------------------------
kin_graph.xml
    An "AddFlow" diagram. Each ``<Node>`` is a link: ``<Text>`` = name,
    ``<Url>`` = link GUID. ``<Link>`` elements would be graph edges; the UR5
    file has none (``Links="0"``).
motionparameters.e
    Controller motion settings (``keyword args ;``, ``*`` = comment): joint
    names j1..jN, singularity ranges, Cartesian speed limits. No axes.

Inside the JT (LSG properties and Meta Data segments)
-----------------------------------------------------
* Link nodes are Meta Data Nodes with ``TxObjType = "TxLink"``;
  ``TxGlobalUniqueId`` equals the kin_graph.xml ``<Url>`` GUID,
  ``TxGmProtoKey`` is the link's key and ``TxWmAttachmentParent`` the key of
  the link it is attached to.
* The root node's Meta Data has ``TxKinModelingBuffer`` = "2,<len>,<xml>":
  ``<joint key=..>`` with ``jointType``, ``parentLink``/``childLink`` (link
  keys), ``axis1``/``axis2`` (two points on the axis, model units),
  ``jointRange`` (low/high limits, radians), ``maxSpeed``/``maxAcc``, and a
  ``homePose``.
* ``TxGmKinBuffer`` = "2,<len>,P3\\nP<n>\\n..." holds names: after a
  ``P<key>`` token come ``<len>`` and then ``len`` decimal character codes.

Verified interpretations (UR5): axis points are expressed in the **child
link's frame** -- transformed by the child link node's world matrix they
give exactly the UR5 DH geometry (d1 = 0.0892, a2 = 0.425, a3 = 0.392,
d4 = 0.109, d5 = 0.0947 m). ``jointType`` 0 is read as revolute (all six
UR5 joints are revolute); other codes are reported as unknown.
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .model import Node, Part

log = logging.getLogger(__name__)

JOINT_TYPES = {0: "revolute"}  # inferred from the UR5 sample; see module doc


@dataclass
class Link:
    name: str
    guid: str | None = None                           # e.g. "{881CB073-...}"
    key: int | None = None                            # TxGmProtoKey
    parent: str | None = None                         # name of the link it is attached to
    node_path: str | None = None                      # path of the JT link node
    parts: list[str] = field(default_factory=list)    # paths of JT parts in this link
    world_transform: np.ndarray | None = None         # link frame, metres


@dataclass
class Joint:
    name: str
    type: str | None = None          # "revolute", or "unknown(<code>)"
    parent: str | None = None        # link name
    child: str | None = None         # link name
    origin: np.ndarray | None = None  # point on axis closest to world origin, metres
    axis: np.ndarray | None = None   # unit direction, world
    lower: float | None = None       # radians (revolute)
    upper: float | None = None
    max_speed: float | None = None
    max_acc: float | None = None
    home: float | None = None        # home pose value
    controller_name: str | None = None   # j1..jN from motionparameters.e
    source: str = ""


@dataclass
class MotionParameters:
    statements: dict[str, list[list[str]]] = field(default_factory=dict)
    joint_names: list[str] = field(default_factory=list)
    singularities: dict[str, tuple[float, float]] = field(default_factory=dict)
    cart_max_lin_speed: float | None = None
    cart_max_lin_acc: float | None = None
    cart_max_rot_speed: float | None = None
    cart_max_rot_acc: float | None = None


@dataclass
class Kinematics:
    links: list[Link] = field(default_factory=list)
    joints: list[Joint] = field(default_factory=list)
    motion: MotionParameters | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def has_joint_geometry(self) -> bool:
        """True when at least one joint has an axis (usable for articulation)."""
        return any(j.axis is not None for j in self.joints)

    def link(self, name: str) -> Link | None:
        return next((l for l in self.links if l.name == name), None)


# --------------------------------------------------------------------------
# Side files
# --------------------------------------------------------------------------
def parse_kin_graph(raw: bytes) -> tuple[list[Link], list[Joint], list[str]]:
    """Parse an AddFlow kin_graph.xml into links and (if present) joints."""
    notes: list[str] = []
    try:
        root = ET.fromstring(raw)  # honours encoding="Windows-1252"
    except ET.ParseError as exc:
        log.warning("kin_graph.xml is not valid XML: %s", exc)
        return [], [], [f"kin_graph.xml unreadable: {exc}"]

    links = [Link(name=(n.findtext("Text") or n.findtext("Tooltip") or "").strip(),
                  guid=(n.findtext("Url") or "").strip() or None)
             for n in root.iter("Node")]

    def endpoint(v: str | None) -> str | None:
        if v and v.lstrip("-").isdigit() and 0 <= int(v) < len(links):
            return links[int(v)].name
        return v

    joints: list[Joint] = []
    edges = list(root.iter("Link"))
    for i, e in enumerate(edges):
        # Edge layout is not documented; record whatever endpoints are given.
        joints.append(Joint(name=(e.findtext("Text") or f"edge{i}").strip(),
                            parent=endpoint(e.get("Org") or e.findtext("Org")),
                            child=endpoint(e.get("Dst") or e.findtext("Dst")),
                            source="kin_graph.xml"))
    if not edges:
        notes.append("kin_graph.xml has no <Link> edges (no joints defined there)")
    return links, joints, notes


_NUM = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")
_JOINT_NAME = re.compile(r"^j\d+$", re.IGNORECASE)


def _num(s: str) -> float | None:
    return float(s) if _NUM.match(s) else None


def parse_motion_parameters(raw: bytes) -> MotionParameters:
    """Parse motionparameters.e: ``keyword arg arg ... ;`` statements."""
    text = raw.decode("latin-1")
    mp = MotionParameters()
    body = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("*"))
    for stmt in body.split(";"):
        toks = stmt.replace(",", " , ").split()
        if not toks:
            continue
        key, args = toks[0], toks[1:]
        mp.statements.setdefault(key, []).append(args)
        for t in args:
            if _JOINT_NAME.match(t) and t.lower() not in mp.joint_names:
                mp.joint_names.append(t.lower())
        if key == "singularity_joint" and len(args) >= 3:
            lo, hi = _num(args[1]), _num(args[2])
            if lo is not None and hi is not None:
                mp.singularities[args[0].lower()] = (lo, hi)
        if key in ("cart_max_lin_speed", "cart_max_lin_acc", "cart_max_rot_speed", "cart_max_rot_acc") and args:
            setattr(mp, key, _num(args[0]))
    mp.joint_names.sort(key=lambda n: int(n[1:]))
    return mp


def parse_kinematics(side_files: dict[str, bytes]) -> Kinematics | None:
    """Kinematics from a .cojt's side files only; None if none are present."""
    files = {k.lower(): v for k, v in side_files.items()}
    if "kin_graph.xml" not in files and "motionparameters.e" not in files:
        return None
    kin = Kinematics()
    if "kin_graph.xml" in files:
        kin.links, kin.joints, notes = parse_kin_graph(files["kin_graph.xml"])
        kin.notes += notes
    if "motionparameters.e" in files:
        kin.motion = parse_motion_parameters(files["motionparameters.e"])
    return kin


# --------------------------------------------------------------------------
# Tecnomatix data inside the JT
# --------------------------------------------------------------------------
def _buffer_payload(value: object) -> str | None:
    """Strip the "<version>,<length>," prefix of a Tx*Buffer property."""
    if not isinstance(value, str):
        return None
    m = re.match(r"^\d+,\d+,", value)
    return value[m.end():] if m else value


def parse_name_buffer(value: object) -> dict[int, str]:
    """Names from TxGmKinBuffer: ``P<key>\\n<len>\\n<code>\\n...`` (see module doc)."""
    text = _buffer_payload(value)
    if text is None:
        return {}
    toks = text.split("\n")
    names: dict[int, str] = {}
    for i, t in enumerate(toks):
        if not re.fullmatch(r"P\d+", t) or i + 1 >= len(toks) or not toks[i + 1].isdigit():
            continue
        n = int(toks[i + 1])
        codes = toks[i + 2:i + 2 + n]
        if len(codes) == n and n > 0 and all(c.isdigit() and 32 <= int(c) < 0x10000 for c in codes):
            names[int(t[1:])] = "".join(chr(int(c)) for c in codes)
    return names


@dataclass
class _RawJoint:
    key: int
    type_code: int | None
    parent_key: int | None
    child_key: int | None
    p1: np.ndarray | None
    p2: np.ndarray | None
    low: float | None
    high: float | None
    max_speed: float | None
    max_acc: float | None


def parse_modeling_buffer(value: object) -> tuple[list[_RawJoint], list[float]]:
    """Joints and home pose from TxKinModelingBuffer XML."""
    text = _buffer_payload(value)
    if not text:
        return [], []
    end = text.rfind(">")
    try:
        root = ET.fromstring(text[: end + 1])
    except ET.ParseError as exc:
        log.warning("TxKinModelingBuffer XML unreadable: %s", exc)
        return [], []

    def f(el: ET.Element | None, tag: str) -> float | None:
        t = el.findtext(tag) if el is not None else None
        return float(t) if t is not None and _NUM.match(t.strip()) else None

    def pt(el: ET.Element | None) -> np.ndarray | None:
        if el is None:
            return None
        v = [f(el, c) for c in "xyz"]
        return None if None in v else np.array(v, dtype=float)

    joints: list[_RawJoint] = []
    for j in root.iter("joint"):
        rng = j.find("jointRange")
        t = f(j, "jointType")
        pk, ck = f(j, "parentLink"), f(j, "childLink")
        joints.append(_RawJoint(
            key=int(j.get("key", "-1")), type_code=None if t is None else int(t),
            parent_key=None if pk is None else int(pk), child_key=None if ck is None else int(ck),
            p1=pt(j.find("axis1")), p2=pt(j.find("axis2")),
            low=f(rng, "lowLimit"), high=f(rng, "highLimit"),
            max_speed=f(j, "maxSpeed"), max_acc=f(j, "maxAcc")))
    home = [float(v.text) for v in root.findall("./device/homePose/values/value")
            if v.text and _NUM.match(v.text.strip())]
    return joints, home


def from_jt_tree(root: "Node", units_scale: float) -> Kinematics | None:
    """Links and joints from Tecnomatix properties in the JT; None if there are none.

    ``units_scale`` converts the joint axis points (model units) to metres.
    """
    link_nodes: dict[int, "Node"] = {}
    kin_props: dict[str, object] = {}
    for _, n in root.walk():
        p = n.properties
        if p.get("TxObjType") == "TxLink" and isinstance(p.get("TxGmProtoKey"), int):
            link_nodes[p["TxGmProtoKey"]] = n
        if "TxKinModelingBuffer" in p and not kin_props:
            kin_props = p
    if not link_nodes and not kin_props:
        return None

    kin = Kinematics()
    key_to_name: dict[int, str] = {}
    for key, n in link_nodes.items():
        name = re.sub(r"\.(asm|part)$", "", n.name, flags=re.IGNORECASE)
        key_to_name[key] = name
    for key, n in link_nodes.items():
        parent_key = n.properties.get("TxWmAttachmentParent")
        kin.links.append(Link(
            name=key_to_name[key], guid=n.properties.get("TxGlobalUniqueId"), key=key,
            parent=key_to_name.get(parent_key) if isinstance(parent_key, int) else None,
            node_path=n.path, world_transform=n.world_transform))

    raw_joints, home = parse_modeling_buffer(kin_props.get("TxKinModelingBuffer"))
    names = parse_name_buffer(kin_props.get("TxGmKinBuffer"))
    for i, rj in enumerate(raw_joints):
        j = Joint(name=names.get(rj.key, f"joint{rj.key}"), source="JT TxKinModelingBuffer",
                  type=JOINT_TYPES.get(rj.type_code, f"unknown({rj.type_code})"),
                  parent=key_to_name.get(rj.parent_key, str(rj.parent_key)),
                  child=key_to_name.get(rj.child_key, str(rj.child_key)),
                  lower=rj.low, upper=rj.high, max_speed=rj.max_speed, max_acc=rj.max_acc,
                  home=home[i] if i < len(home) else None)
        child = link_nodes.get(rj.child_key) if rj.child_key is not None else None
        if rj.p1 is not None and rj.p2 is not None and child is not None:
            T = child.world_transform  # axis points live in the child link's frame
            d = rj.p2 - rj.p1
            if np.linalg.norm(d) > 0:
                axis = T[:3, :3] @ (d / np.linalg.norm(d))
                point = T[:3, :3] @ (rj.p1 * units_scale) + T[:3, 3]
                # Any point on the line is valid; report the one closest to the world origin.
                j.origin = point - np.dot(point, axis) * axis
                j.axis = axis
        kin.joints.append(j)
    if raw_joints and not home:
        kin.notes.append("no homePose in TxKinModelingBuffer")
    return kin


def merge(side: Kinematics | None, jt: Kinematics | None) -> Kinematics | None:
    """Combine side-file and JT kinematics; JT data wins, side files fill gaps.

    Links are matched by GUID; a matched JT link takes the kin_graph.xml
    name (and joint ends are renamed to match).
    """
    if side is None:
        return jt
    if jt is None:
        return side
    out = jt
    by_guid = {l.guid.upper(): l for l in out.links if l.guid}
    renames: dict[str, str] = {}
    for sl in side.links:
        jl = by_guid.get((sl.guid or "").upper())
        if jl is None:
            out.links.append(sl)
            out.notes.append(f"kin_graph.xml link {sl.name} has no matching JT link node")
        elif sl.name and jl.name != sl.name:
            renames[jl.name] = sl.name
            jl.name = sl.name
    for l in out.links:
        l.parent = renames.get(l.parent, l.parent) if l.parent else l.parent
    for j in out.joints:
        j.parent = renames.get(j.parent, j.parent) if j.parent else j.parent
        j.child = renames.get(j.child, j.child) if j.child else j.child
    out.motion = side.motion
    known = {x.name for x in out.joints}
    out.joints += [j for j in side.joints if j.name not in known]
    out.notes += [n for n in side.notes if "no <Link> edges" not in n]
    return out


def attach_parts(kin: Kinematics, parts: list["Part"]) -> None:
    """Fill Link.parts and Part.link from node paths (each part goes to its deepest link)."""
    links = sorted((l for l in kin.links if l.node_path), key=lambda l: -len(l.node_path or ""))
    for part in parts:
        for l in links:
            if part.path == l.node_path or part.path.startswith((l.node_path or "") + "/"):
                l.parts.append(part.path)
                part.link = l.name
                break


def assign_controller_names(kin: Kinematics) -> None:
    """Map motionparameters.e joint names (j1..jN) onto the joint chain, base first.

    Only done when the counts match and the joints form a single chain.
    """
    if kin.motion is None or not kin.motion.joint_names:
        return
    chain = _chain_order(kin)
    if chain is None or len(chain) != len(kin.motion.joint_names):
        kin.notes.append("motionparameters.e joint names not matched to JT joints")
        return
    for j, cname in zip(chain, kin.motion.joint_names):
        j.controller_name = cname


def _chain_order(kin: Kinematics) -> list[Joint] | None:
    """Joints ordered from the base outwards, if they form one serial chain."""
    by_parent: dict[str | None, list[Joint]] = {}
    for j in kin.joints:
        if j.axis is not None:
            by_parent.setdefault(j.parent, []).append(j)
    children = {j.child for js in by_parent.values() for j in js}
    roots = [p for p in by_parent if p not in children]
    if len(roots) != 1:
        return None
    order: list[Joint] = []
    cur = roots[0]
    while cur in by_parent:
        if len(by_parent[cur]) != 1:
            return None
        j = by_parent[cur][0]
        order.append(j)
        cur = j.child
    return order if len(order) == sum(len(v) for v in by_parent.values()) else None


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def _v(a: np.ndarray | None, nd: int = 4) -> str:
    return "-" if a is None else "(" + ", ".join(f"{x:+.{nd}f}" for x in a) + ")"


def summary_lines(kin: Kinematics) -> list[str]:
    """Human-readable summary for `jtreader inspect`."""
    out = [f"Links ({len(kin.links)}):"]
    for l in kin.links:
        out.append(f"  {l.name:<10} parent={l.parent or '-':<10} parts={len(l.parts):<3} {l.guid or ''}")
    out.append(f"Joints ({len(kin.joints)}):")
    for j in kin.joints:
        lim = "-" if j.lower is None else f"[{j.lower:+.3f}, {j.upper:+.3f}]"
        cn = f" ({j.controller_name})" if j.controller_name else ""
        ends = f"{j.parent}->{j.child}"
        out.append(f"  {j.name + cn:<14} {j.type or '?':<9} {ends:<17} "
                   f"axis={_v(j.axis, 3)} through={_v(j.origin)} m  limits={lim} rad"
                   + (f"  home={j.home:+.4f}" if j.home is not None else ""))
    m = kin.motion
    if m is not None:
        for jn, (lo, hi) in m.singularities.items():
            out.append(f"  singularity check: {jn} in [{lo}, {hi}]")
        speeds = [(k, getattr(m, k)) for k in ("cart_max_lin_speed", "cart_max_lin_acc",
                                               "cart_max_rot_speed", "cart_max_rot_acc")]
        out.append("  cartesian limits: " + ", ".join(f"{k}={v}" for k, v in speeds if v is not None))
    for n in kin.notes:
        out.append(f"Note: {n}")
    return out
