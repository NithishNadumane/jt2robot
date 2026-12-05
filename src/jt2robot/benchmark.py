"""Run the one-shot build over a folder of sample robots and compare each result
with a reference URDF (e.g. ur_description). Robot-agnostic: every input is found
by convention.

    samples/<key>/<anything>.cojt | .jt | .zip     the JT input (first match)
    hints/<key>.hints.yaml                         optional hints
    validation/samples/<key>/<key>_official.urdf   optional reference URDF
    validation/samples/<key>/MISSING               reference not available (reason inside)
    validation/samples/<key>/check_urdf_generated.log   optional check_urdf output

Used by ``python validation/run_samples.py`` (writes samples/README.md) and by
tests/jt2robot_tests/test_samples.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .oneshot import BuildError, build
from .urdf_fk import URDF
from .validate import compare

INPUT_GLOBS = ("*.cojt", "*.jt", "*.zip")


@dataclass
class Sample:
    key: str
    file: Path
    hints: Path | None = None
    reference: Path | None = None
    reference_note: str = ""                # why there is no reference
    check_urdf_log: Path | None = None


@dataclass
class Run:
    """One build (normal or flattened tree) and its comparison."""
    sample: Sample
    flatten: bool
    error: str | None = None
    jt_version: str = ""
    parts: int = 0
    links: int = 0
    joints: int = 0
    movable: int = 0
    source: str = ""
    needs_review: int = 0
    checks: dict[str, int] = field(default_factory=lambda: {"PASS": 0, "WARN": 0, "FAIL": 0})
    failed_checks: list[str] = field(default_factory=list)
    tool0_mm: float | None = None
    tool0_deg: float | None = None
    tool0_note: str = ""
    missing_joints: list[str] = field(default_factory=list)
    urdf: Path | None = None                # the generated URDF

    def tool0_ok(self, pos_tol: float = 1.0, rot_tol: float = 0.1) -> bool | None:
        if self.tool0_mm is None:
            return None
        return (self.tool0_mm <= pos_tol and self.tool0_deg <= rot_tol   # type: ignore[operator]
                and not self.missing_joints)


def discover(samples: str | Path = "samples", hints: str | Path = "hints",
             refs: str | Path = "validation/samples") -> list[Sample]:
    out = []
    for d in sorted((p for p in Path(samples).iterdir() if p.is_dir()),
                    key=lambda p: natural_key(p.name)):
        f = next((x for g in INPUT_GLOBS for x in sorted(d.glob(g))), None)
        if f is None:
            continue
        s = Sample(key=d.name, file=f)
        h = Path(hints) / f"{d.name}.hints.yaml"
        s.hints = h if h.is_file() else None
        rd = Path(refs) / d.name
        ref = rd / f"{d.name}_official.urdf"
        if (rd / "MISSING").is_file():
            s.reference_note = (rd / "MISSING").read_text(encoding="utf-8").strip()
        elif ref.is_file():
            s.reference = ref
        else:
            s.reference_note = f"no reference URDF ({ref.as_posix()})"
        log = rd / "check_urdf_generated.log"
        s.check_urdf_log = log if log.is_file() else None
        out.append(s)
    return out


def run(sample: Sample, out: str | Path, flatten: bool = False, n: int = 20,
        seed: int = 2026, tip: str = "tool0") -> Run:
    """Build ``sample`` into ``out`` and compare ``tip`` with the reference over ``n``
    random configurations (joints matched by name; base frames aligned at q = 0)."""
    r = Run(sample=sample, flatten=flatten)
    try:
        res = build(sample.file, sample.hints, out, flatten_tree=flatten, keep_review=False)
    except BuildError as exc:
        r.error = f"{exc.kind}: {exc}"
        return r
    d = res.desc
    r.urdf = res.urdf
    r.jt_version = str(d.robot.source.jt_version)
    r.parts = len(res.session.model.parts)
    r.links, r.joints = len(d.links), len(d.joints)
    r.movable = sum(j.type != "fixed" for j in d.joints)
    r.source = str(d.robot.source.kinematics)
    r.needs_review = len(res.needs_review)
    for c in res.checks:
        r.checks[c.status] += 1
        if c.status == "FAIL":
            r.failed_checks.append(f"{c.name}: {c.detail}")
    if sample.reference is None:
        r.tool0_note = sample.reference_note
        return r
    ours, ref = URDF(res.urdf), URDF(sample.reference)
    if tip not in ours.links:
        r.tool0_note = f"no {tip} frame (it comes from the hints' interfaces)"
        return r
    names = {j.name for j in ours.movable}
    missing = [j.name for j in ref.movable if j.name not in names]
    if missing:
        r.tool0_note = (f"not comparable: {len(missing)} reference joint(s) have no joint of "
                        "the same name (names come from hints/review)")
        r.missing_joints = missing
        return r
    ref_base = "base_link" if "base_link" in ref.links else ref.root()
    c = compare(ours, ref, "base_link", ref_base, tip, n, seed)
    r.tool0_mm, r.tool0_deg = c.max_pos_mm, c.max_rot_deg
    return r


def check_urdf_status(sample: Sample, urdf: Path | None = None) -> str:
    """'pass' / 'FAIL' from the check_urdf log, '-' without one, 'stale' if the log is
    older than ``urdf`` (the generated URDF it should be about)."""
    log = sample.check_urdf_log
    if log is None or not log.is_file():
        return "-"
    if urdf is not None and urdf.is_file() and log.stat().st_mtime < urdf.stat().st_mtime:
        return "stale"
    t = log.read_text(encoding="utf-8", errors="replace")
    return "pass" if "Successfully Parsed XML" in t else "FAIL"


def natural_key(s: str) -> list:
    """'ur5' < 'ur5e' < 'ur10' < 'ur20'."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]
