"""JT file -> detection (+ review edits) -> robot.yaml + meshes. Shared by the
``convert`` and ``review`` commands."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from jtreader import read_jt
from jtreader.model import JTModel

from .build import build_description
from .detect import Detection, detect_joints
from .detect_compare import flatten_assembly
from .hints import Hints, load_hints
from .links import LinkGeometry, export_links
from .review import apply_review, part_hashes
from .robot_yaml import save
from .schema import ReviewEdit, RobotDescription


@dataclass
class Session:
    """A loaded JT file with its detection, review edits applied."""
    model: JTModel
    hints: Hints | None
    det: Detection
    hashes: dict[str, str]
    ignore_kinematics: bool = False
    flatten_tree: bool = False
    edits: list[ReviewEdit] = field(default_factory=list)
    review_notes: list[str] = field(default_factory=list)

    def build(self) -> RobotDescription:
        desc = build_description(self.model, self.hints, detection=self.det)
        desc.robot.source.ignore_kinematics = self.ignore_kinematics
        desc.robot.source.flatten_tree = self.flatten_tree
        desc.review = list(self.edits)
        desc.notes += self.review_notes
        return desc


def open_session(file: str | Path, hints_path: str | Path | None = None,
                 ignore_kinematics: bool = False, flatten_tree: bool = False,
                 edits: list[ReviewEdit] | None = None, model: JTModel | None = None,
                 hints: Hints | None = None) -> Session:
    """Read ``file`` (or use the already read ``model``), detect joints and replay
    ``edits``. ``hints`` (already loaded) wins over ``hints_path``."""
    if hints is None and hints_path:
        hints = load_hints(hints_path)
    if model is None:
        model = read_jt(file, meshes=True)
    if flatten_tree:
        model, _ = flatten_assembly(model)
    det = detect_joints(model, hints, ignore_kinematics=ignore_kinematics or flatten_tree)
    hashes = part_hashes(model)
    edits = list(edits or [])
    notes = apply_review(det, edits, hashes) if edits else []
    return Session(model, hints, det, hashes, ignore_kinematics, flatten_tree, edits, notes)


def previous_review(output: str | Path) -> tuple[list[ReviewEdit], str | None]:
    """Review edits of an earlier robot.yaml in ``output`` (FR-10), and a problem
    message if that file could not be read."""
    p = Path(output) / "robot.yaml"
    if not p.exists():
        return [], None
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return [ReviewEdit.model_validate(e) for e in data.get("review") or []], None
    except Exception as exc:                        # noqa: BLE001 - report, do not crash
        return [], f"earlier {p} not readable, its review edits were not kept: {exc}"


def write(session: Session, output: str | Path, desc: RobotDescription | None = None
          ) -> tuple[RobotDescription, dict[str, LinkGeometry], Path]:
    """Build robot.yaml from the session (or take ``desc``, built from it and then
    completed by the caller), export the link meshes, save."""
    desc = desc if desc is not None else session.build()
    geo = export_links(desc, session.model, output)
    # meshes of links that no longer exist (merged or renamed by review)
    keep = {Path(output) / m.mesh for l in desc.links for m in (l.visual, l.collision) if m}
    for sub in ("visual", "collision"):
        for f in (Path(output) / "meshes" / sub).glob("*"):
            if f.is_file() and f not in keep:
                f.unlink()
    path = save(desc, Path(output) / "robot.yaml")
    return desc, geo, path
