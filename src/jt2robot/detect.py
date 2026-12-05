"""Joint detection: one API, three sources, in priority order.

``detect_joints(model, hints)`` returns links and joints in the JT world frame at
the pose the geometry is stored in (the "home" pose):

1. **Tecnomatix kinematics** (``model.kinematics`` from jtreader:
   TxKinModelingBuffer inside the JT plus .cojt side files). Used whenever it has
   joint axes, unless ``ignore_kinematics`` is set.
2. **Hint joints** (``joints.<key>.parent/child`` in the hints file). Axis, first
   match wins: ``axis`` + ``axis_point`` > DH row (:mod:`jt2robot.dh`) >
   ``axis_point`` with geometry direction > ``axis`` with geometry position >
   geometry. ``DetectedJoint.axis_source`` records which.
3. **Geometry** (:mod:`jt2robot.geodetect`) for every touching pair of links not
   already joined by a hint joint: shared surfaces of revolution -> revolute,
   sliding faces -> prismatic, otherwise fixed.

Links (2 and 3): hint links with ``parts``, else one link per child of the
deepest assembly node that contains every part (parts in one sub-assembly are
rigidly together). Parts sitting directly under that node (no sub-assembly of
their own, e.g. a flat export) are merged by geometry when rigidly together
(:func:`merge_rigid_parts`). The kinematic tree is a maximum spanning tree over the
contact graph (hint joints first, then revolute/prismatic, then fixed), rooted
at the grounded base link. Geometry joints get ``confidence`` < 1; nothing found
by geometry or hints is ever ``confirmed``.
"""

from __future__ import annotations

import fnmatch
import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np

from jtreader.model import JTModel

from .dh import dh_axes
from .geodetect import (GeometryAnalysis, GeoParams, LinkMesh, PairJoint, _angle_deg,
                        closest_point, line_distance_at, min_distance)

if TYPE_CHECKING:
    from .hints import Hints, JointHint

log = logging.getLogger(__name__)

Method = Literal["tecnomatix", "hint", "geometry", "none"]
BREP_TYPES = {2: "JT B-Rep", 17: "XT B-Rep", 20: "Wireframe", 24: "ULP", 30: "MultiXT B-Rep",
              33: "STEP B-rep"}


@dataclass
class DetectedLink:
    name: str                                       # name in the source
    parent: str | None = None                       # attachment parent link (source name)
    part_paths: list[str] = field(default_factory=list)
    loose: bool = False                             # one part directly under the common node
    # set by review edits (jt2robot.review), used by build
    rename: str | None = None                       # robot.yaml name
    review: list[str] = field(default_factory=list)


@dataclass
class DetectedJoint:
    name: str                                       # name in the source
    type: str                                       # "revolute", "prismatic", "fixed", ...
    parent: str                                     # source link names
    child: str
    axis_point: np.ndarray                          # a point on the axis, world, metres, home pose
    axis_dir: np.ndarray                            # unit vector, world, home pose
    lower: float | None = None
    upper: float | None = None
    max_velocity: float | None = None
    max_acceleration: float | None = None
    home: float = 0.0                               # joint value of the stored geometry
    controller_name: str | None = None
    detail: str = ""
    confidence: float = 1.0
    method: str = "tecnomatix"                      # tecnomatix / hint / geometry
    location: np.ndarray | None = None              # contact centroid (geometry), world
    evidence: list = field(default_factory=list)    # geodetect.PairJoint.evidence
    surfaces: list = field(default_factory=list)    # geodetect.PairJoint.surfaces (CAD check)
    # where the axis came from: tecnomatix / geometry / hint: axis + axis_point /
    # hint: DH / hint: axis_point, direction from geometry / hint: axis, position from geometry
    axis_source: str = "tecnomatix"
    # geometry evidence (revolute): share of the contact compatible with turning,
    # azimuth coverage of the supporting vertices on each link (deg)
    contact_consistency: float | None = None
    coverage: tuple[float, float] | None = None
    flags: list[str] = field(default_factory=list)  # why the confidence was lowered
    # set by review edits (jt2robot.review), used by build
    confirmed: bool = False
    rename: str | None = None                       # robot.yaml name
    limits: dict[str, float] = field(default_factory=dict)   # lower/upper/velocity/effort
    review: list[str] = field(default_factory=list)


@dataclass
class Detection:
    method: Method
    links: list[DetectedLink] = field(default_factory=list)
    joints: list[DetectedJoint] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return bool(self.joints)


def part_ids(model: JTModel) -> list[str]:
    """Unique id per entry of ``model.parts``: its JT path, plus ``#k`` (k >= 2) when
    the same path occurs more than once (identical sibling instances, e.g. two
    joint lids with the same instance name)."""
    seen: dict[str, int] = {}
    out: list[str] = []
    for p in model.parts:
        seen[p.path] = seen.get(p.path, 0) + 1
        out.append(p.path if seen[p.path] == 1 else f"{p.path}#{seen[p.path]}")
    return out


def detect_joints(model: JTModel, hints: "Hints | None" = None, ignore_kinematics: bool = False,
                  params: GeoParams | None = None) -> Detection:
    """Links and joints of ``model``: Tecnomatix > hint joints > geometry."""
    msgs: list[str] = []
    if ignore_kinematics:
        if model.kinematics is not None:
            msgs.append("Tecnomatix kinematics present but ignored (--ignore-kinematics)")
    else:
        det = from_tecnomatix(model)
        if det is not None and det.found:
            if hints is not None and hints.structural_joints():
                det.messages.append("hint joints (parent/child) not used: the file's Tecnomatix "
                                    "kinematics take priority")
            apply_home_hints(det, hints)
            return det
        msgs = det.messages if det is not None else []
    geo = from_geometry(model, hints, params)
    geo.messages = msgs + geo.messages
    return geo


def from_tecnomatix(model: JTModel) -> Detection | None:
    """Use jtreader's Tecnomatix kinematics; None if the model carries none."""
    kin = model.kinematics
    if kin is None:
        return None
    det = Detection(method="tecnomatix", messages=list(kin.notes))
    det.links = [DetectedLink(name=l.name, parent=l.parent) for l in kin.links]
    by_name = {l.name: l for l in det.links}
    for pid, part in zip(part_ids(model), model.parts):
        if part.link in by_name:
            by_name[part.link].part_paths.append(pid)
    for j in kin.joints:
        if j.axis is None or j.origin is None or not j.parent or not j.child:
            det.messages.append(f"joint {j.name}: no axis/ends in kinematics data, skipped")
            continue
        det.joints.append(DetectedJoint(
            name=j.name, type=j.type or "unknown", parent=j.parent, child=j.child,
            axis_point=np.asarray(j.origin, float), axis_dir=_unit(j.axis),
            lower=j.lower, upper=j.upper, max_velocity=j.max_speed, max_acceleration=j.max_acc,
            home=j.home if j.home is not None else 0.0, controller_name=j.controller_name,
            detail=j.source or "tecnomatix", confidence=1.0, method="tecnomatix"))
    if not det.joints:
        det.messages.append("Tecnomatix kinematics present but no usable joints")
    elif any(j.home for j in det.joints):
        # The file records the homePose but not the joint values of the pose its
        # geometry was saved in; the two need not be the same (seen in real files).
        det.messages.append(
            "stored pose assumed = the Tecnomatix homePose ("
            + ", ".join(f"{j.controller_name or j.name}={j.home:+.4f}" for j in det.joints)
            + "): the JT file does not record the joint values of the pose its geometry is "
              "saved in. If preview/zero_pose.glb is not the robot's zero pose, give the "
              "stored values as joint `home` (with `override: [home]`) in a hints file")
    return det


def apply_home_hints(det: Detection, hints: "Hints | None") -> None:
    """Hinted joint values of the stored geometry (``home``) for Tecnomatix joints
    (in place). Like every hint, a value differing from the file's wins only when
    ``home`` is listed in ``override``."""
    if hints is None:
        return
    from .hints import lookup
    used = []
    for j in det.joints:
        jh = lookup(hints.joints, j.name, j.controller_name)
        if jh is None or jh.home is None or abs(jh.home - j.home) < 1e-9:
            continue
        if "home" in jh.override:
            used.append(f"{j.controller_name or j.name} {j.home:+.4f} -> {jh.home:+.4f}")
            j.home = float(jh.home)
        else:
            det.messages.append(f"joint {j.name}: hint home {jh.home:+.4f} differs from the "
                                f"homePose {j.home:+.4f}; kept the homePose (list `home` in "
                                "`override` to use the hint)")
    if used:
        det.messages.append("stored pose from hints (override of the homePose): "
                            + ", ".join(used))


def _unit(v) -> np.ndarray:
    """Normalise (axes come through float32 matrices, |a| is only ~1 +- 1e-7)."""
    a = np.asarray(v, float)
    return a / np.linalg.norm(a)


# ---------------------------------------------------------------- links
_EXT = re.compile(r"\.(asm|part|prt|jt|catpart|catproduct|sldprt|sldasm|x_t)$", re.IGNORECASE)


def strip_ext(name: str) -> str:
    return _EXT.sub("", name)


def _components(path: str) -> list[str]:
    return [c for c in path.split("#")[0].split("/") if c]


def group_links(model: JTModel) -> list[DetectedLink]:
    """One link per child of the deepest assembly node that contains every part.

    A part sitting directly under that node is a link of its own. Names are the
    node names without extension (made unique with ``#k``).
    """
    ids = part_ids(model)
    comps = [_components(p.path) for p in model.parts]
    if not comps:
        return []
    parents = [c[:-1] for c in comps]
    k = 0
    while all(len(p) > k for p in parents) and len({p[k] for p in parents}) == 1:
        k += 1
    groups: dict[str, DetectedLink] = {}
    names: dict[str, int] = {}
    for pid, c in zip(ids, comps):
        key = "/".join(c[:k + 1]) if len(c) > k + 1 else pid      # sub-assembly, or the part
        if key not in groups:
            base = strip_ext(c[k] if len(c) > k else c[-1])
            names[base] = names.get(base, 0) + 1
            groups[key] = DetectedLink(base if names[base] == 1 else f"{base}#{names[base]}",
                                       loose=key == pid)
        groups[key].part_paths.append(pid)
    return list(groups.values())


def part_matches(pattern: str, pid: str) -> bool:
    """A hint ``parts`` entry matches a node name on the path (with or without
    extension, case-insensitive) or the whole path as an fnmatch pattern."""
    p = pattern.lower()
    if any(p == c.lower() or p == strip_ext(c).lower() for c in _components(pid)):
        return True
    return fnmatch.fnmatchcase(pid.lower(), p)


def links_from_hints(model: JTModel, hints: "Hints | None", messages: list[str],
                     meshes: dict[str, LinkMesh] | None = None) -> list[DetectedLink]:
    """Links defined by ``links.<key>.parts`` in the hints file ([] if none are)."""
    if hints is None:
        return []
    defs = {k: lh.parts for k, lh in hints.links.items() if lh.parts}
    if not defs:
        return []
    links = {k: DetectedLink(k) for k in defs}
    loose: list[str] = []
    for pid in part_ids(model):
        hit = [k for k, pats in defs.items() if any(part_matches(p, pid) for p in pats)]
        if hit:
            links[hit[0]].part_paths.append(pid)
            if len(hit) > 1:
                messages.append(f"part {pid} matches hint links {hit}; put in {hit[0]}")
        else:
            loose.append(pid)
    for k, l in links.items():
        if not l.part_paths:
            messages.append(f"hint link {k}: its parts patterns match no part")
    if loose:
        messages.append(f"{len(loose)} part(s) not listed in any hint link; each is put in the "
                        "hint link it is closest to")
        if meshes is None:
            meshes = {k: _link_mesh(model, l) for k, l in links.items() if l.part_paths}
        for pid in loose:
            links[_closest_link(model, pid, links, meshes)].part_paths.append(pid)
    return [l for l in links.values() if l.part_paths]


def _closest_link(model: JTModel, pid: str, links: dict[str, DetectedLink],
                  meshes: dict[str, LinkMesh] | None) -> str:
    if meshes:
        lm = _link_mesh(model, DetectedLink("_", part_paths=[pid]))
        best = min(((min_distance(lm, meshes[k]), k) for k in links if k in meshes),
                   default=None)
        if best is not None and np.isfinite(best[0]):
            return best[1]
    return next(iter(links))


def _link_mesh(model: JTModel, link: DetectedLink) -> LinkMesh:
    by_id = dict(zip(part_ids(model), model.parts))
    surfaces = []
    for pid in link.part_paths:
        for s in by_id[pid].shapes:
            if s.mesh is None or len(s.mesh.vertices) == 0:
                continue
            T = np.asarray(s.world_transform, float)
            R = T[:3, :3]
            V = s.mesh.vertices @ R.T + T[:3, 3]
            N = None if s.mesh.normals is None else s.mesh.normals @ np.linalg.inv(R)
            surfaces.append((V, s.mesh.triangles, N))
    return LinkMesh.from_surfaces(link.name, surfaces)


def merge_rigid_parts(model: JTModel, links: list[DetectedLink], params: GeoParams | None,
                      messages: list[str]) -> list[DetectedLink]:
    """Merge loose parts (parts with no sub-assembly of their own) that are rigidly
    together, using geometry only:

    1. **Rigid contact**: the contact allows no motion (``fixed``: no shared
       surface of revolution, no sliding faces, or coaxial surfaces whose touching
       faces lock the rotation).
    2. **Spacer**: a loose part whose contacts (two or more) are all revolute
       about one and the same line (tube, ring, disc between two bodies). Turning
       it would be an idle degree of freedom: the motion is the same whichever
       side turns. At most one of those contacts is a joint, so the part is merged
       with the neighbour it shares the larger contact with (more contact
       vertices); its other contact stays a joint candidate.

    Sub-assembly links (parts grouped by the assembly tree) are never merged
    with each other; loose parts join them.
    """
    meshes = {l.name: _link_mesh(model, l) for l in links}
    ga = GeometryAnalysis(meshes, params)
    loose = {l.name for l in links if l.loose}
    group = {l.name: l.name for l in links}

    def find(x: str) -> str:
        while group[x] != x:
            group[x] = group[group[x]]
            x = group[x]
        return x

    def has_assembly(root: str) -> bool:
        return any(n not in loose for n in group if find(n) == root)

    def union(a: str, b: str) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb or (has_assembly(ra) and has_assembly(rb)):
            return False
        if has_assembly(ra) or (not has_assembly(rb) and len(meshes[a].T) >= len(meshes[b].T)):
            ra, rb = rb, ra                           # keep the assembly / bigger part as root
        group[ra] = rb
        return True

    pairs = {}
    for con in ga.contacts():
        if con.a in loose or con.b in loose:
            pairs[con.key] = (con, ga.analyze(con.a, con.b))
    n_rigid = n_spacer = 0
    for con, pj in pairs.values():
        if pj is not None and pj.type == "fixed" and union(con.a, con.b):
            n_rigid += 1
            messages.append(f"merged {con.a} + {con.b}: {pj.detail}")
    for s in sorted(loose):
        mine = [(con, pj) for con, pj in pairs.values() if s in (con.a, con.b)]
        if len(mine) < 2 or any(pj is None or pj.type != "revolute" for _, pj in mine):
            continue
        p0, a0 = mine[0][1].point, mine[0][1].axis
        if not all(_angle_deg(pj.axis, a0) < 0.1
                   and line_distance_at(p0, a0, pj.point, pj.axis, pj.location) < ga.tol.inlier
                   for _, pj in mine):
            continue
        con, _ = max(mine, key=lambda m: len(m[0].idx_a) + len(m[0].idx_b))
        other = con.b if con.a == s else con.a
        if union(s, other):
            n_spacer += 1
            rest = ", ".join(c.b if c.a == s else c.a for c, _ in mine if c is not con)
            messages.append(f"merged {s} + {other}: spacer ({len(mine)} contacts, all revolute "
                            f"about one line; kept as joint candidate: {rest})")
    # Name a merged link after its sub-assembly, else its most connected part (the
    # body the others are attached to, e.g. a housing rather than its cover).
    degree = {l.name: 0 for l in links}
    for con in ga.contacts():
        degree[con.a] += 1
        degree[con.b] += 1
    members: dict[str, list[str]] = {}
    for l in links:
        members.setdefault(find(l.name), []).append(l.name)
    label = {r: max(ms, key=lambda n: (n not in loose, degree[n], len(meshes[n].T)))
             for r, ms in members.items()}
    by_root: dict[str, DetectedLink] = {}
    for l in links:                                   # model order
        r = find(l.name)
        if r not in by_root:
            by_root[r] = DetectedLink(label[r], loose=False)
        by_root[r].part_paths += l.part_paths
    messages.append(f"rigid-part merging (no sub-assemblies to group by): {len(links)} -> "
                    f"{len(by_root)} links ({n_rigid} rigid contact(s), {n_spacer} spacer(s))")
    return list(by_root.values())


# ---------------------------------------------------------------- geometry + hints
def from_geometry(model: JTModel, hints: "Hints | None" = None,
                  params: GeoParams | None = None) -> Detection:
    """Hint joints and geometry-detected joints (no kinematics data needed)."""
    det = Detection(method="geometry")
    if not getattr(model, "parts", None) or not any(s.mesh is not None for p in model.parts
                                                    for s in p.shapes):
        msg = ("no kinematics found: the file has no Tecnomatix kinematics data and no triangle "
               "meshes are loaded for geometry-based joint detection")
        log.warning(msg)
        return Detection(method="none", messages=[msg])

    links = links_from_hints(model, hints, det.messages)
    if links:
        det.messages.append(f"links from hints file: {len(links)}")
    else:
        links = group_links(model)
        det.messages.append(f"links from the assembly tree: {len(links)} "
                            f"({', '.join(l.name for l in links)})")
        if sum(l.loose for l in links) >= 2:
            links = merge_rigid_parts(model, links, params, det.messages)
    meshes = {l.name: _link_mesh(model, l) for l in links}
    brep = sorted({BREP_TYPES[s.header.segment_type] for s in getattr(model, "segments", [])
                   if s.header.segment_type in BREP_TYPES})
    if brep:
        det.messages.append(f"B-rep data present ({', '.join(brep)}) but not decoded by "
                            "jtreader; joint axes come from the triangle meshes")
    ga = GeometryAnalysis(meshes, params)
    det.messages.append(f"geometry tolerances: contact {ga.tol.contact * 1e3:.3g} mm, axis "
                        f"inlier {ga.tol.inlier * 1e3:.3g} mm (model size {ga.tol.size:.3g} m)")
    names = [l.name for l in links]
    resolve = _link_resolver(names, hints)
    dh = dh_axes(hints, det.messages) if hints is not None and any(
        j.dh is not None for j in hints.structural_joints().values()) else {}

    # ---- edges: hint joints (forced), then geometry for every other touching pair
    edges: list[_Edge] = []
    hint_pairs: set[frozenset[str]] = set()
    for key, jh in (hints.structural_joints().items() if hints else []):
        p, c = resolve(jh.parent), resolve(jh.child)
        if p is None or c is None:
            det.messages.append(f"hint joint {key}: unknown link "
                                f"{jh.parent if p is None else jh.child!r}; skipped")
            continue
        e = _hint_edge(key, jh, p, c, ga, det.messages, dh.get(key))
        if e is not None:
            edges.append(e)
            hint_pairs.add(frozenset((p, c)))
    for con in ga.contacts():
        if con.key in hint_pairs:
            continue
        pj = ga.analyze(con.a, con.b)
        if pj is not None:
            edges.append(_Edge(con.a, con.b, pj=pj))

    tree, dropped = _spanning_tree(names, edges)
    root = _choose_root(names, meshes, hints, edges, resolve, det.messages)
    for e in dropped:
        what = f"hint joint {e.hint_key}" if e.hint_key else f"{e.pj.type} joint"
        det.messages.append(f"{e.a} - {e.b}: {what} not used (would close a loop)")

    # ---- orient from the root (BFS), attach unreachable links to the nearest link
    adj: dict[str, list[_Edge]] = {}
    for e in tree:
        adj.setdefault(e.a, []).append(e)
        adj.setdefault(e.b, []).append(e)
    placed, order = {root}, [root]
    queue = [root]
    by_name = {l.name: l for l in links}
    while True:
        while queue:
            n = queue.pop(0)
            for e in adj.get(n, []):
                other = e.b if e.a == n else e.a
                if other in placed:
                    continue
                placed.add(other)
                order.append(other)
                queue.append(other)
                j = _make_joint(e, n, other, meshes, det.messages)
                det.joints.append(j)
                by_name[other].parent = n
        rest = [n for n in names if n not in placed]
        if not rest:
            break
        d, a, b = min((min_distance(meshes[x], meshes[y]), x, y) for x in placed for y in rest)
        det.messages.append(f"link {b} touches no placed link; fixed to the nearest link {a} "
                            f"({d * 1e3:.1f} mm away)")
        loc = meshes[b].V.mean(axis=0) if not meshes[b].empty else np.zeros(3)
        pj = PairJoint(a, b, "fixed", loc, None, 0.2, f"no contact; fixed to nearest link "
                       f"({d * 1e3:.1f} mm)", loc)
        adj.setdefault(a, []).append(_Edge(a, b, pj=pj))
        adj.setdefault(b, []).append(_Edge(a, b, pj=pj))
        queue = [a]
    det.links = [by_name[n] for n in order]

    movable = [j for j in det.joints if j.type != "fixed"]
    if not movable:
        det.messages.append(f"no kinematics found: geometry detection found no revolute or "
                            f"prismatic joint between {len(links)} link(s)")
        return Detection(method="none", links=det.links, messages=det.messages)
    det.method = "hint" if any(j.method == "hint" for j in det.joints) else "geometry"
    from .flags import flag_joints                  # (imports detect: avoid a cycle)
    flag_joints(model, det, ga)
    det.messages.append(f"base link: {root}; joints: "
                        + ", ".join(f"{j.name} ({j.type}, {j.method}, conf {j.confidence:.2f})"
                                    for j in det.joints))
    return det


@dataclass
class _Edge:
    a: str
    b: str
    pj: PairJoint | None = None              # geometry result (also used for hint joints)
    hint_key: str | None = None
    hint: "JointHint | None" = None
    signed: bool = False                     # axis sign given (hint axis / DH): keep it

    @property
    def weight(self) -> float:
        if self.hint is not None:
            return 10.0
        assert self.pj is not None
        return (1.0 if self.pj.type != "fixed" else 0.0) + self.pj.confidence


def _link_resolver(names: list[str], hints: "Hints | None"):
    """Link reference in a hints file (key or robot.yaml name) -> link name."""
    table = {n.lower(): n for n in names}
    if hints is not None:
        for k, lh in hints.links.items():
            if k.lower() in table and lh.name:
                table.setdefault(lh.name.lower(), table[k.lower()])

    def resolve(ref: str | None) -> str | None:
        return table.get(ref.lower()) if ref else None
    return resolve


def _hint_edge(key: str, jh: "JointHint", p: str, c: str, ga: GeometryAnalysis,
               messages: list[str], dh: tuple[np.ndarray, np.ndarray] | None = None
               ) -> _Edge | None:
    """Edge for a hint joint. Axis, first match wins: axis + axis_point > DH row >
    axis_point (+ geometry direction) > axis (+ geometry position) > geometry."""
    jtype = jh.type or "revolute"
    con = ga.contact(p, c)
    loc = None
    if con is not None:
        A, B = ga.meshes[con.a], ga.meshes[con.b]
        loc = np.vstack([A.V[con.idx_a], B.V[con.idx_b]]).mean(axis=0)
    if jtype == "fixed":
        pt = loc if loc is not None else ga.meshes[c].V.mean(axis=0)
        return _Edge(p, c, PairJoint(p, c, "fixed", pt, None, 1.0, "hint (fixed)", pt,
                                     axis_source="hint"), key, jh)
    exact = None
    if jh.axis is not None and jh.axis_point is not None:
        exact = (np.asarray(jh.axis_point, float), _unit(jh.axis), "hint: axis + axis_point")
    elif dh is not None:
        exact = (dh[0], _unit(dh[1]), "hint: DH")
    if exact is not None:
        pt, a, src = exact                       # the hint's point is kept as given
        where = loc if loc is not None else pt
        surf = ga.coaxial_surfaces(p, c, pt, a, where) if con is not None else []
        return _Edge(p, c, PairJoint(p, c, jtype, pt, a, 1.0, src, where, surfaces=surf,
                                     axis_source=src), key, jh, signed=True)
    if con is None:
        messages.append(f"hint joint {key}: links {p} and {c} do not touch and the hint has no "
                        "axis + axis_point or DH row; skipped")
        return None
    want = "prismatic" if jtype == "prismatic" else "revolute"
    hint_dir = None if jh.axis is None else _unit(jh.axis)
    pj = ga.analyze(p, c, want=want, direction=hint_dir)
    if pj is None:
        messages.append(f"hint joint {key}: no {want} axis found in the geometry between {p} "
                        f"and {c}; give axis + axis_point in the hints file. Skipped")
        return None
    assert pj.axis is not None
    signed = False
    if jh.axis_point is not None:                 # position from the hint
        pj.point = np.asarray(jh.axis_point, float)
        pj.axis_source = "hint: axis_point, direction from geometry"
    elif hint_dir is not None:                    # direction from the hint
        pj.axis = hint_dir
        pj.point = closest_point(pj.point, hint_dir, pj.location)
        pj.axis_source = "hint: axis, position from geometry"
        signed = True
    else:
        pj.axis_source = "geometry"
    if pj.axis_source != "geometry":
        pj.surfaces = ga.coaxial_surfaces(p, c, pj.point, pj.axis, pj.location)
    pj.type = jtype
    pj.detail = f"hint joint, axis from {pj.axis_source}: " + pj.detail
    return _Edge(p, c, pj, key, jh, signed=signed)


def _choose_root(names, meshes, hints, edges, resolve, messages) -> str:
    if hints is not None and hints.base_link:
        r = resolve(hints.base_link)
        if r is not None:
            messages.append(f"base link {r}: from hints (base_link)")
            return r
        messages.append(f"hints base_link {hints.base_link!r} is not a link; ignored")
    hint_edges = [e for e in edges if e.hint is not None]
    if hint_edges:
        kids = {e.b for e in hint_edges}
        roots = list(dict.fromkeys(e.a for e in hint_edges if e.a not in kids))
        if len(roots) == 1:
            messages.append(f"base link {roots[0]}: root of the hint joints")
            return roots[0]
    lows = [(float(meshes[n].V[:, 2].min()), i, n) for i, n in enumerate(names)
            if not meshes[n].empty]
    if not lows:
        return names[0]
    # The base is mounted on a flat face that points down (world -z). The lowest link
    # is not reliable: a robot stored stretched out may hang its wrist below the base.
    flat = {n: mounting_face_area(meshes[n]) for n in names if not meshes[n].empty}
    best = max(flat.values())
    if best > 0:
        r = min((z, i, n) for z, i, n in lows if flat[n] >= 0.999 * best)[2]
        messages.append(f"base link {r}: largest flat face pointing down at its bottom "
                        f"({best * 1e4:.1f} cm2; the mounting face. Set base_link in the hints "
                        "file if this is wrong)")
        return r
    r = min(lows)[2]
    messages.append(f"base link {r}: lowest link (smallest world z; no link has a flat face "
                    "pointing down at its bottom; set base_link in the hints file if this is "
                    "wrong)")
    return r


def mounting_face_area(M: LinkMesh, cos_min: float = 0.99, tol: float | None = None) -> float:
    """Area (m2) of the triangles facing world -z that lie in the plane of the
    link's lowest point: a flat mounting face, if the link has one."""
    if M.empty or len(M.T) == 0:
        return 0.0
    V, T = M.V, M.T
    zmin = float(V[:, 2].min())
    tol = tol if tol is not None else max(1e-4, 1e-3 * float(np.ptp(V, axis=0).max()))
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    n = np.cross(b - a, c - a)
    area2 = np.linalg.norm(n, axis=1)
    ok = area2 > 0
    nz = np.zeros(len(T))
    nz[ok] = n[ok, 2] / area2[ok]
    low = np.all(np.stack([a[:, 2], b[:, 2], c[:, 2]], 1) <= zmin + tol, axis=1)
    return float(0.5 * area2[(nz < -cos_min) & low].sum())


def _spanning_tree(names: list[str], edges: list[_Edge]) -> tuple[list[_Edge], list[_Edge]]:
    """Maximum spanning forest (Kruskal): hint joints, then movable, then fixed."""
    parent = {n: n for n in names}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree, dropped = [], []
    for e in sorted(edges, key=lambda e: -e.weight):
        ra, rb = find(e.a), find(e.b)
        if ra == rb:
            if e.hint is not None or (e.pj is not None and e.pj.type != "fixed"):
                dropped.append(e)
            continue
        parent[ra] = rb
        tree.append(e)
    return tree, dropped


def _make_joint(e: _Edge, parent: str, child: str, meshes: dict[str, LinkMesh],
                messages: list[str]) -> DetectedJoint:
    pj = e.pj
    assert pj is not None
    if e.hint is not None and parent != e.a:
        messages.append(f"hint joint {e.hint_key}: parent/child swapped to follow the tree from "
                        f"the base link ({parent} -> {child})")
    axis = pj.axis
    if axis is None:
        axis = np.array([0.0, 0.0, 1.0])
    elif e.signed:
        pass                                                            # sign from the hint
    elif e.hint is not None and e.hint.axis is not None:
        axis = axis if np.dot(axis, e.hint.axis) >= 0 else -axis       # sign from the hint
    else:
        # Geometry has no sign convention: point from the parent towards the child
        # (child centroid side); if that is ambiguous, largest component positive.
        d = np.dot(axis, meshes[child].V.mean(axis=0) - meshes[parent].V.mean(axis=0)) \
            if not (meshes[child].empty or meshes[parent].empty) else 0.0
        if abs(d) < 1e-6:
            d = axis[np.argmax(np.abs(axis))]
        axis = axis if d >= 0 else -axis
    jh = e.hint
    return DetectedJoint(
        name=e.hint_key or f"{parent}-{child}", type=pj.type, parent=parent, child=child,
        axis_point=np.asarray(pj.point, float), axis_dir=_unit(axis),
        home=jh.home if jh is not None and jh.home is not None else 0.0,
        detail=pj.detail, confidence=pj.confidence,
        method="hint" if jh is not None else "geometry",
        location=pj.location, evidence=list(pj.evidence), surfaces=list(pj.surfaces),
        axis_source=pj.axis_source, contact_consistency=pj.contact_consistency,
        coverage=pj.coverage)
