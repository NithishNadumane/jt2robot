"""Step B: per-link meshes (visual + collision) and inertials.

Placement. The JT geometry is stored at the home pose. Forward kinematics from
robot.yaml at q = home gives every link frame's world pose ``T_L(home)``, so a
stored world-space vertex ``v`` goes into its link frame as

    v_link = T_L(home)^-1 · v

Because this uses the same (rounded) numbers the URDF will contain, a URDF at
q = home reproduces the JT geometry exactly, and at q = 0 shows the zero pose.

Outputs (relative to the robot.yaml folder):

    meshes/visual/<link>.dae      all parts of the link, per-part colours (COLLADA)
    meshes/collision/<link>.stl   convex hull of the link
    preview/zero_pose.glb         whole robot at q = 0     (check in any glTF viewer)
    preview/home_pose.glb         whole robot at q = home  (must look like the JT)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from jtreader.export import Z_UP_TO_Y_UP, GltfBuilder
from jtreader.model import JTModel, Part

from .detect import part_ids
from .geometry import (TriMesh, convex_hull, inertia_about_com, is_valid_inertia, merge,
                       solid_props)
from .kinematics import home_config, link_poses
from .mesh_io import write_dae, write_stl
from .schema import Inertial, MeshRef, RobotDescription

log = logging.getLogger(__name__)

DEFAULT_RGBA = (0.7, 0.7, 0.72, 1.0)
COMPUTED = "computed: hint mass, uniform density over the link's mesh volume"


@dataclass
class LinkGeometry:
    name: str
    parts: list[tuple[str, TriMesh, tuple[float, float, float, float]]] = field(default_factory=list)
    visual: TriMesh | None = None
    collision: TriMesh | None = None
    volume: float | None = None
    density: float | None = None
    solid_methods: dict[str, int] = field(default_factory=dict)


def part_world_mesh(part: Part) -> TriMesh:
    """All decoded shapes of a part in JT world coordinates (metres)."""
    ms = []
    for s in part.shapes:
        if s.mesh is None or len(s.mesh.triangles) == 0:
            continue
        m = TriMesh(np.asarray(s.mesh.vertices, float), np.asarray(s.mesh.triangles, np.int64),
                    None if s.mesh.normals is None else np.asarray(s.mesh.normals, float))
        ms.append(m.transformed(s.world_transform))
    return merge(ms)


def build_link_geometry(desc: RobotDescription, model: JTModel) -> dict[str, LinkGeometry]:
    """Meshes of every link in its own frame (no files written)."""
    by_id = dict(zip(part_ids(model), model.parts))
    T_home = link_poses(desc, home_config(desc))
    out: dict[str, LinkGeometry] = {}
    for link in desc.links:
        lg = LinkGeometry(link.name)
        to_link = np.linalg.inv(T_home[link.name])
        for pid in link.source_ids:
            part = by_id.get(pid)
            if part is None:
                log.warning("link %s: part %s not found in the model", link.name, pid)
                continue
            m = part_world_mesh(part)
            if len(m.triangles) == 0:
                continue
            rgba = tuple(part.material.diffuse) if part.material is not None else DEFAULT_RGBA
            lg.parts.append((part.name, m.transformed(to_link), rgba))
        if lg.parts:
            lg.visual = merge([m for _, m, _ in lg.parts])
            lg.collision = convex_hull(lg.visual.vertices)
        out[link.name] = lg
    return out


def compute_inertial(link_inertial: Inertial, lg: LinkGeometry) -> tuple[Inertial, list[str]]:
    """CoM and inertia from the hint mass and the link's part solids (uniform density)."""
    notes: list[str] = []
    if link_inertial.mass is None:
        notes.append(f"link {lg.name}: no mass (add one to the hints file); inertial left empty")
        return link_inertial, notes
    if not lg.parts:
        notes.append(f"link {lg.name}: no geometry; inertial has mass only")
        return link_inertial, notes
    props = []
    for name, m, _ in lg.parts:
        p, method = solid_props(m)
        props.append(p)
        lg.solid_methods[method] = lg.solid_methods.get(method, 0) + 1
    com, I, rho = inertia_about_com(props, link_inertial.mass)
    lg.volume, lg.density = sum(p.volume for p in props), rho
    if not is_valid_inertia(I):
        notes.append(f"link {lg.name}: computed inertia is not physically valid")
    src = dict(link_inertial.source)
    how = ", ".join(f"{n} part(s) as {k}" for k, n in sorted(lg.solid_methods.items()))
    src["com"] = src["inertia"] = f"{COMPUTED} ({how})"
    r = lambda x: round(float(x), 9) + 0.0  # noqa: E731
    new = Inertial(mass=link_inertial.mass, com=(r(com[0]), r(com[1]), r(com[2])),
                   inertia={"ixx": r(I[0, 0]), "ixy": r(I[0, 1]), "ixz": r(I[0, 2]),
                            "iyy": r(I[1, 1]), "iyz": r(I[1, 2]), "izz": r(I[2, 2])},
                   source=src)
    return new, notes


def export_links(desc: RobotDescription, model: JTModel, out_dir: str | Path
                 ) -> dict[str, LinkGeometry]:
    """Write per-link meshes and previews; fill visual/collision/inertial in ``desc``."""
    out = Path(out_dir)
    geo = build_link_geometry(desc, model)
    for link in desc.links:
        lg = geo[link.name]
        if lg.visual is None:
            desc.notes.append(f"link {link.name}: no triangle geometry, no meshes written")
            link.visual = link.collision = None
            continue
        write_dae(lg.parts, out / "meshes" / "visual" / f"{link.name}.dae")
        write_stl(lg.collision, out / "meshes" / "collision" / f"{link.name}.stl", link.name)
        link.visual = MeshRef(mesh=f"meshes/visual/{link.name}.dae")
        link.collision = MeshRef(mesh=f"meshes/collision/{link.name}.stl")
        link.inertial, notes = compute_inertial(link.inertial, lg)
        desc.notes.extend(notes)
    write_preview(desc, geo, out / "preview" / "zero_pose.glb", {})
    write_preview(desc, geo, out / "preview" / "home_pose.glb", home_config(desc))
    return geo


def write_preview(desc: RobotDescription, geo: dict[str, LinkGeometry], path: Path,
                  q: dict[str, float]) -> Path:
    """One .glb with every link placed by forward kinematics at ``q`` (glTF Y-up)."""
    b = GltfBuilder()
    poses = link_poses(desc, q)
    link_nodes = []
    for link in desc.links:
        kids = []
        for i, (name, m, rgba) in enumerate(geo[link.name].parts):
            mi = b.mesh(m, f"{link.name}/{name}", b.material(rgba, name))
            if mi is not None:
                kids.append(b.node(f"{name}#{i}", None, mi))
        link_nodes.append(b.node(link.name, poses[link.name], children=kids))
    root = b.node(desc.robot.name, Z_UP_TO_Y_UP, children=link_nodes)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b.to_glb([root], generator="jt2robot"))
    return path


def home_pose_error(desc: RobotDescription, model: JTModel, geo: dict[str, LinkGeometry]) -> float:
    """Max distance (m) between link meshes placed by FK at q = home and the JT geometry."""
    by_id = dict(zip(part_ids(model), model.parts))
    poses = link_poses(desc, home_config(desc))
    worst = 0.0
    for link in desc.links:
        world = [part_world_mesh(by_id[p]) for p in link.source_ids if p in by_id]
        world = [w for w in world if len(w.triangles)]
        for (_, m, _), w in zip(geo[link.name].parts, world):
            placed = m.transformed(poses[link.name]).vertices
            worst = max(worst, float(np.abs(placed - w.vertices).max()))
    return worst
