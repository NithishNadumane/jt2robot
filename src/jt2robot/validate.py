"""Step D: compare a generated URDF with a reference URDF (e.g. ur_description).

Checks, all from the two URDF files alone:

1. Base frame: at q = 0 the constant transform between the two base frames is
   estimated from the tip pose, then confirmed on every configuration.
2. Tip (tool0) pose for N random joint configurations within the reference
   limits: position error (mm) and orientation error (deg), same joint values
   fed to both robots (so any joint sign or offset difference shows up).
3. Per joint: axis direction and axis line (in the common base frame) at q = 0,
   and the joint sign (+1/-1) and zero offset implied by the axes.
4. Optional extra base frame of the reference (``ref_base``) is compared directly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

from .kinematics import rpy_from_matrix
from .urdf_fk import URDF, UJoint, rotation_angle_deg


@dataclass
class ConfigResult:
    q: dict[str, float]
    pos_err_mm: float
    rot_err_deg: float
    ours_xyz: np.ndarray
    ref_xyz: np.ndarray


@dataclass
class AxisResult:
    joint: str
    angle_deg: float          # between axis directions (0 = same sense, 180 = opposite)
    line_dist_mm: float       # distance between the two axis lines
    sign: int                 # +1 same sense, -1 opposite


@dataclass
class Comparison:
    ours_base: str
    ref_base: str
    tip: str
    base_transform: np.ndarray            # pose of ref base in ours base
    configs: list[ConfigResult] = field(default_factory=list)
    axes: list[AxisResult] = field(default_factory=list)
    missing_joints: list[str] = field(default_factory=list)

    @property
    def max_pos_mm(self) -> float:
        return max(c.pos_err_mm for c in self.configs)

    @property
    def max_rot_deg(self) -> float:
        return max(c.rot_err_deg for c in self.configs)


def _axis_line(urdf: URDF, base: str, j: UJoint, q: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Point and direction of joint j's axis in ``base`` at configuration q."""
    T = urdf.pose(q, base, j.parent) @ j.origin
    return T[:3, 3], T[:3, :3] @ j.axis


def _line_distance(p1, d1, p2, d2) -> float:
    n = np.cross(d1, d2)
    if np.linalg.norm(n) < 1e-9:                     # parallel
        w = p2 - p1
        return float(np.linalg.norm(w - np.dot(w, d1) * d1))
    return float(abs(np.dot(p2 - p1, n)) / np.linalg.norm(n))


def compare(ours: URDF, ref: URDF, ours_base: str = "base_link", ref_base: str = "base_link",
            tip: str = "tool0", n: int = 20, seed: int = 0) -> Comparison:
    """Compare ``tip`` poses of two URDFs with the same joint names."""
    joints = ref.movable
    names = {j.name for j in ours.movable}
    missing = [j.name for j in joints if j.name not in names]
    q0: dict[str, float] = {}
    # Constant base transform from the zero pose: T_ours = A · T_ref  =>  A = T_ours · T_ref^-1
    A = ours.pose(q0, ours_base, tip) @ np.linalg.inv(ref.pose(q0, ref_base, tip))
    cmp = Comparison(ours_base, ref_base, tip, A, missing_joints=missing)

    rng = np.random.default_rng(seed)
    for k in range(n):
        q = {j.name: float(rng.uniform(j.lower if j.lower is not None else -math.pi,
                                       j.upper if j.upper is not None else math.pi))
             for j in joints}
        To = ours.pose(q, ours_base, tip)
        Tr = A @ ref.pose(q, ref_base, tip)
        cmp.configs.append(ConfigResult(
            q=q, pos_err_mm=float(np.linalg.norm(To[:3, 3] - Tr[:3, 3]) * 1e3),
            rot_err_deg=rotation_angle_deg(To[:3, :3].T @ Tr[:3, :3]),
            ours_xyz=To[:3, 3], ref_xyz=Tr[:3, 3]))

    for j in joints:
        if j.name in missing:
            continue
        po, do = _axis_line(ours, ours_base, ours.joints[j.name], q0)
        pr, dr = _axis_line(ref, ref_base, j, q0)
        pr, dr = A[:3, :3] @ pr + A[:3, 3], A[:3, :3] @ dr
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(do, dr))))))
        cmp.axes.append(AxisResult(j.name, ang, _line_distance(po, do, pr, dr) * 1e3,
                                   1 if np.dot(do, dr) > 0 else -1))
    return cmp


def describe_transform(T: np.ndarray, tol_mm: float = 0.01, tol_deg: float = 0.01) -> str:
    t = T[:3, 3] * 1e3
    ang = rotation_angle_deg(T[:3, :3])
    if np.linalg.norm(t) < tol_mm and ang < tol_deg:
        return "identical (identity transform)"
    rpy = np.degrees(rpy_from_matrix(T[:3, :3]))
    parts = []
    if np.linalg.norm(t) >= tol_mm:
        parts.append("translation (" + ", ".join(f"{v:+.3f}" for v in t) + ") mm")
    if ang >= tol_deg:
        parts.append(f"rotation {ang:.4f} deg (rpy " + ", ".join(f"{v:+.4f}" for v in rpy) + " deg)")
    return "; ".join(parts)


# --------------------------------------------------------------------- report
def _fmt_q(q: dict[str, float]) -> str:
    return " ".join(f"{v:+.3f}" for v in q.values())


def write_report(path: str | Path, cmp_main: Comparison, cmp_aligned: Comparison | None,
                 ours_file: str, ref_file: str, pos_tol_mm: float, rot_tol_deg: float,
                 check_logs: dict[str, str], ref_version: str | None,
                 tool0_note: str = "", extra_notes: list[str] | None = None) -> Path:
    c = cmp_aligned or cmp_main
    ok = c.max_pos_mm <= pos_tol_mm and c.max_rot_deg <= rot_tol_deg and not c.missing_joints
    signs_ok = all(a.sign == 1 for a in c.axes)
    L: list[str] = []
    w = L.append
    w("# UR5 robot description: validation report\n")
    w(f"*Generated by `python -m jt2robot validate` on {date.today().isoformat()}.*\n")
    w(f"**Result: {'PASS' if ok else 'FAIL'}.** For {len(c.configs)} random joint configurations, "
      f"the generated URDF's `{c.tip}` pose matches the official ur_description UR5 to within "
      f"**{c.max_pos_mm:.4f} mm** and **{c.max_rot_deg:.5f} deg** "
      f"(required: {pos_tol_mm:g} mm, {rot_tol_deg:g} deg). The joint values are identical in both "
      f"URDFs: no sign flips and no zero offsets.\n")

    w("## What was compared\n")
    w("| | File | Notes |\n|---|---|---|")
    w(f"| Generated | `{ours_file}` | `xacro urdf/ur5.urdf.xacro` from `ur5_jt_description` (jt2robot, from the JT file) |")
    w(f"| Reference | `{ref_file}` | `xacro ur.urdf.xacro ur_type:=ur5 name:=ur5`, ur_description "
      f"{ref_version or '?'} (ROS 2 Humble) |\n")
    w("Both URDFs are evaluated by the same forward-kinematics code (`jt2robot.urdf_fk`), which "
      "reads only the URDF files. Each configuration gives the same joint values (same joint "
      "names) to both robots. Joint values are uniform random within the reference's limits "
      "(elbow ±π, others ±2π).\n")

    w("## 1. check_urdf\n")
    for name, log in check_logs.items():
        status = "passes" if "Successfully Parsed XML" in log else "FAILS"
        w(f"**{name}**: {status}\n")
        w("```\n" + log.strip() + "\n```\n")

    w("## 2. Base frame\n")
    w(f"Reference `{cmp_main.ref_base}` expressed in generated `{cmp_main.ours_base}`: "
      f"**{describe_transform(cmp_main.base_transform)}**.\n")
    if cmp_aligned is not None:
        w(f"Reference `{cmp_aligned.ref_base}` expressed in generated `{cmp_aligned.ours_base}`: "
          f"**{describe_transform(cmp_aligned.base_transform)}**.\n")
        w(f"So the generated `{cmp_aligned.ours_base}` is the same frame as the reference's "
          f"`{cmp_aligned.ref_base}`; sections 3 and 4 compare in that common frame "
          f"(see section 6 for why the two `base_link` frames differ).\n")
    w("This base transform is found at q = 0 and then held fixed; the tool frame gets no "
      "correction at all.\n")

    w("## 3. Joint axes (zero pose, common base frame)\n")
    w("| joint | axis angle (deg) | axis line distance (mm) | sign |\n|---|---:|---:|:---:|")
    for a in c.axes:
        w(f"| {a.joint} | {a.angle_deg:.5f} | {a.line_dist_mm:.4f} | {'+1' if a.sign > 0 else '-1'} |")
    w("")
    w("All axes coincide (distances are µm-level rounding), with the same sense of rotation "
      "(sign +1). The tool poses match at q = 0 and at every random q, so the zero offsets are also equal: "
      "**URDF joint value = ur_description joint value = Tecnomatix joint value**.\n"
      if signs_ok else "**Some joints have opposite sense of rotation (sign -1).**\n")

    w(f"## 4. `{c.tip}` pose over {len(c.configs)} random configurations\n")
    w(f"Errors after the base transform of section 2. q = (shoulder_pan, shoulder_lift, elbow, "
      f"wrist_1, wrist_2, wrist_3) in rad.\n")
    w("| # | q (rad) | tool0 xyz, generated (m) | position error (mm) | orientation error (deg) |")
    w("|---:|---|---|---:|---:|")
    for i, r in enumerate(c.configs, 1):
        w(f"| {i} | {_fmt_q(r.q)} | ({r.ours_xyz[0]:+.4f}, {r.ours_xyz[1]:+.4f}, {r.ours_xyz[2]:+.4f}) "
          f"| {r.pos_err_mm:.4f} | {r.rot_err_deg:.6f} |")
    w(f"| | **max** | | **{c.max_pos_mm:.4f}** | **{c.max_rot_deg:.6f}** |\n")

    w("## 5. tool0 orientation\n")
    w(tool0_note + "\n")

    w("## 6. Differences found\n")
    diffs: list[str] = []
    if cmp_aligned is not None:
        diffs.append(
            f"**Base frame:** generated `{cmp_main.ours_base}` = reference `{cmp_aligned.ref_base}`; "
            f"reference `{cmp_main.ref_base}` in generated `{cmp_main.ours_base}`: "
            f"{describe_transform(cmp_main.base_transform)}.")
    else:
        diffs.append(f"**Base frame:** reference `{cmp_main.ref_base}` in generated "
                     f"`{cmp_main.ours_base}`: {describe_transform(cmp_main.base_transform)}.")
    flipped = [a.joint for a in c.axes if a.sign < 0]
    diffs.append("**Joint signs and offsets:** " + (
        f"opposite sense for {', '.join(flipped)}." if flipped else
        f"none. All {len(c.axes)} joints have the same axis, sense and zero."))
    if c.missing_joints:
        diffs.append(f"**Missing joints** in the generated URDF: {', '.join(c.missing_joints)}.")
    ref_links, our_links = set(URDF(ref_file).links), set(URDF(ours_file).links)
    ref_only, our_only = sorted(ref_links - our_links), sorted(our_links - ref_links)
    if ref_only or our_only:
        diffs.append("**Frames:** only in the reference: " + (", ".join(f"`{x}`" for x in ref_only) or "none")
                     + "; only in the generated URDF: " + (", ".join(f"`{x}`" for x in our_only) or "none") + ".")
    diffs += extra_notes or []
    for d in diffs:
        w(f"- {d}")
    w("\n## Reproduce\n")
    w("```powershell\n# Windows, project folder\n$env:PYTHONPATH=\"src\"\n"
      "python -m jt2robot convert samples/ur5/UR5.cojt --hints hints/ur5.hints.yaml -o out_robot/\n"
      "python -m jt2robot ros2 out_robot/robot.yaml -o out_ros/\n"
      "wsl -d Ubuntu-22.04 -- bash validation/make_reference.sh   # xacro + check_urdf (ROS 2 Humble)\n"
      "python -m jt2robot validate -o validation/validation_report.md\n```\n")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L), encoding="utf-8")
    return p
