# jt2robot

Turn a JT CAD file of a robot into a robot description: `robot.yaml`, a URDF and a
ROS 2 package, in pure Python, offline, without ROS installed.

The repository has two packages:

- **`jtreader`**: a pure-Python (numpy only) reader for JT files (ISO 14306), versions 8,
  9 and 10 with tessellated geometry. It reads the assembly tree, part transforms
  (in metres), triangle meshes, units and metadata. It opens `.jt` files, Tecnomatix
  `.cojt` folders and `.zip` files, and reads the Tecnomatix kinematics data in a
  `.cojt` folder when it is there.
- **`jt2robot`**: builds a robot description on top of `jtreader`. It finds the joints,
  writes `robot.yaml` (the single source of truth), and exports a ROS 2 package from it.

## Pipeline

```
.jt / .cojt / .zip
   │  jtreader: assembly tree, transforms, meshes, Tecnomatix kinematics
   ▼
detect joints ── 1. Tecnomatix kinematics in the .cojt folder (exact)
   │             2. otherwise geometry: surfaces of revolution and sliding planes
   │                between neighbouring parts, each joint with a confidence
   │  + hints.yaml: what a JT file does not carry (joint names, efforts, velocities,
   │    masses, mount points such as tool0)
   ▼
robot.yaml ── review: rename, change type, set limits, confirm
   │          (CLI or upload page; edits are kept across rebuilds)
   ▼
<name>_description/  ROS 2 package: plain URDF + xacro, visual/collision meshes,
                     ros2_control, MoveIt 2 SRDF + joint limits, RViz launch
report.md            checks, plus the joints that need review at the top
<name>.zip           everything above
```

The URDF zero pose is the pose the geometry is stored in, with each joint turned back by
its home value. This makes URDF joint values equal to the Tecnomatix joint values.

## Install

Python 3.10 or newer.

```bash
git clone <this repo> && cd jt2robot
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[robot,app,test]"
```

`[robot]` is needed for `jt2robot`, `[app]` for the upload page and `[test]` for pytest.
`jtreader` alone needs only numpy.

## Use

### One-shot build

```bash
python -m jt2robot build samples/ur5/UR5.cojt --hints hints/ur5.hints.yaml -o out/
```

This writes `out/robot.yaml`, `out/ur5_description/` (with `urdf/ur5.urdf`),
`out/report.md` and `out/ur5.zip`. Joints with confidence below 0.8 are listed at the top
of `report.md` under "needs review". The hints file is optional. Without it, joints get
generic names and placeholder limits, which are tagged as placeholders in `robot.yaml`.
Run `python -m jt2robot build --help` for all options.

The same build from Python:

```python
from jt2robot.oneshot import build
result = build("samples/ur5/UR5.cojt", hints="hints/ur5.hints.yaml", out="out")
print(result.urdf, result.needs_review, [c.status for c in result.checks])
```

Other commands: `jtreader inspect <file>` / `jtreader export <file> -o out/` (parts as
`.glb` plus `tree.json`), and `python -m jt2robot convert | review | detect | ros2 |
validate | schema`.

### Upload page (local, offline)

```bash
streamlit run app.py
```

Then open http://localhost:8501. You can upload a `.jt` file (or a `.zip` of a `.cojt`
folder) and an optional hints file. The page shows the model and its joint table, with
low-confidence joints highlighted. You can change a joint's type, rename joints and
links, set limits or confirm joints, and each edit rebuilds the files. Download buttons
give `robot.yaml`, the `.urdf`, the report and the full zip. The page listens on
localhost only and sends no usage statistics (`.streamlit/config.toml`).

### Tests

```bash
python -m pytest -m "not samples"     # fast suite, no sample files needed
python -m pytest                      # plus end-to-end runs over samples/ (a few minutes)
```

Tests that need a sample file or the spec are skipped when those files are missing.

## Files not included: sample JT files and the JT spec

Neither is in this repository. Their licences don't allow redistribution, so download
them yourself.

- **Sample robots (Universal Robots).** In the Universal Robots download centre
  (https://www.universal-robots.com/download/), go to CAD files and download the
  robot models for Siemens Process Simulate (`.cojt`, e.g. `UR5_cojt.zip`). Unzip each
  one into its own folder:

  ```
  samples/ur5/UR5.cojt/    samples/ur5e/UR5e.cojt/
  samples/ur10/UR10.cojt/  samples/ur20/UR20.cojt/
  ```

  The hints in `hints/<model>.hints.yaml` match these folder names. See
  [samples/README.md](samples/README.md).
- **JT spec.** This is the *JT File Format Reference* from Siemens Digital Industries
  Software (JT Open program), published as ISO 14306. The parser cites its sections in
  comments. Put it at `docs/jt_reference.pdf` if you want to follow along. A text
  extract for searching (`docs/jt_reference.txt`) can be made with pypdf.

## Validation: 4 Universal Robots

Each sample was built with its hints file. `tool0` was then compared with the official
`ur_description` 2.16.0 model (`ur_type:=<model>`, ROS 2 Humble in WSL) over 20 random
joint configurations. The tolerance is 1 mm / 0.1°. *Flattened tree* is a second build
with `--flatten-tree`: every part is put directly under the root and joints come from
geometry only.

| robot | JT | parts | links | joints found | joint source | needs review | checks pass/warn/fail | check_urdf | max tool0 error (20 configs) | flattened tree |
|---|---|---|---|---|---|---|---|---|---|---|
| ur5 | 10.0 | 18 | 7 | 6 | tecnomatix | 0 | 8/0/0 | pass | 0.0050 mm, 0.0000° | 9 links, 8 joints, 2 need review, checks 6/2/0 |
| ur5e | 10.6 | 8 | 7 | 6 | tecnomatix | 0 | 8/0/0 | pass | 0.0133 mm, 0.0000° | 7 links, 6 joints, 0 need review, checks 6/2/0 |
| ur10 | 10.0 | 11 | 7 | 6 | tecnomatix | 0 | 8/0/0 | pass | 0.0020 mm, 0.0000° | 10 links, 9 joints, 4 need review, checks 6/2/0 |
| ur20 | 10.6 | 16 | 7 | 6 | tecnomatix | 0 | 8/0/0 | pass | 0.3627 mm, 0.0310° | 15 links, 14 joints, 8 need review, checks 6/2/0 |

To reproduce, run `validation/make_sample_refs.sh` (in WSL with ur_description), then
`python validation/run_samples.py --wsl Ubuntu-22.04`. Details and findings are in
[samples/README.md](samples/README.md); the first UR5 validation is in
[validation/validation_report.md](validation/validation_report.md). The
`validation/*/…_official.urdf` files are generated from Universal Robots'
`ur_description` (BSD-3-Clause), for comparison only.

## Known limitations

- **Tessellated geometry only.** Files with only B-rep geometry are refused with a
  message to re-export with tessellation turned on. Only JT versions 8, 9 and 10 are
  supported.
- **The stored pose is not recorded.** A JT file does not say which joint values its
  geometry is saved in. jt2robot assumes the Tecnomatix `homePose`, which was wrong
  for the UR5e and UR10 samples; their hints set the stored pose (`home` with
  `override: [home]`). Each build states this assumption in its report.
- **Geometry detection needs review.** Without Tecnomatix kinematics, it finds the real
  joints but can also add false ones: tube rolls, sliding joints, flange pins and
  screws. These get low confidence and are listed for review, but a person has to
  confirm them. Geometry-only builds are not compared with `tool0`, because joint names
  and zero pose come from that review.
- **A JT file has no dynamics data.** Masses, efforts and velocities come from hints.
  Without hints, `robot.yaml` gets tagged placeholders and inertials are missing (the
  report warns).
- **Simple collision meshes.** Each link's collision mesh is a convex hull.
- **Joint axes are kept as read.** Slightly tilted axes in a file stay tilted (e.g. the
  UR20: 0.36 mm at `tool0`).
- **Tested only on Universal Robots models.** The code has no robot-specific logic, but
  other robots and other CAD exporters have not been tested.
- **No USD / Isaac Sim export yet.**
