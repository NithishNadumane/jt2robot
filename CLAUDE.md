# Task: build a pure-Python JT file reader (jtreader)

Save this message as CLAUDE.md, then follow it.

## Goal
A Python package `jtreader` that reads a JT file (ISO 14306) and returns:
- the assembly tree (node names, parent/child structure)
- each part's transform (4x4 matrix, in metres)
- each part's triangle mesh (vertices, triangles, normals)
- file units and basic metadata (version, properties)
It must work on JT versions 8, 9 and 10 with tessellated (triangle) geometry.

## Inputs
- Spec: docs/jt_reference.pdf (the JT File Format Reference). Read the relevant
  section before writing each part of the parser, and cite the section in a comment.
- Test file: samples/ur5/ (unzipped UR5_cojt.zip: a .cojt folder with .jt file(s))

## Rules
1. Never guess the binary layout. Follow the spec; when unsure, read the spec again
   and check against the real UR5 file.
2. Pure Python + numpy only. Works fully offline.
3. Never crash on unknown data: log unknown segments or elements, skip them, continue.
4. If a file has no triangle data (only B-rep), stop with a clear message telling
   the user to re-export it with tessellation turned on.
5. Handle .jt files, .cojt folders and .zip files (find the main .jt inside).
6. Type hints, comments, and pytest tests for every module.

## Code structure
jtreader/
├── CLAUDE.md
├── pyproject.toml
├── docs/jt_reference.pdf
├── samples/ur5/
├── src/jtreader/
│   ├── __init__.py          # read_jt(path) -> JTModel
│   ├── model.py             # dataclasses: JTModel, Node, Part, Mesh
│   ├── file.py              # header, version, byte order, TOC, segment index
│   ├── segments.py          # segment types, zlib decompression
│   ├── lsg.py               # Logical Scene Graph: partitions, groups, instances, parts
│   ├── attributes.py        # transforms, materials
│   ├── properties.py        # names, units, metadata
│   ├── shapes.py            # Tri-Strip Set Shape LOD -> triangle meshes
│   ├── codecs/              # int CDP, Huffman, arithmetic, bitlength,
│   │                        #   quantised floats, normals (exactly per spec)
│   ├── containers.py        # open .cojt folders and .zip files
│   ├── export.py            # save each part as .glb/.stl, plus tree.json
│   └── cli.py               # `jtreader inspect <file>` and `jtreader export <file> -o out/`
└── tests/

## Steps (do one at a time, show me the output, then wait)
1. Header + TOC + segment list. `jtreader inspect` prints version, byte order
   and every segment (type, size, compressed or not).
2. Assembly tree + transforms + names + units. `inspect` prints the full part tree
   with each part's position in metres.
3. Mesh decoding (shape LOD + codecs). Print triangle count and bounding box per part.
4. Export every part as .glb (placed correctly) plus tree.json. I will open the
   .glb files in a viewer to check the robot looks right.

## Done when
- The UR5 loads with no errors, and the exported parts form the complete arm,
  correctly placed, with sizes that match a real UR5 (about 0.85 m reach).

## Extra notes
- The spec PDF is large (~490 pages). First extract its text to
  docs/jt_reference.txt (use pypdf or pdftotext) so you can search it quickly.
  Never modify the PDF itself.
- samples/ur5/UR5.cojt also contains kin_graph.xml and motionparameters.e.
  These are likely Tecnomatix kinematics data (links, joints, axes, limits).
  Inspect them and add a module src/jtreader/cojt_kinematics.py that parses them
  into a list of links (which JT parts belong to each) and joints (type, axis,
  parent, child, limits), if they contain that data. Print a summary in
  `jtreader inspect`.
- Later, joint detection must use this kinematics data first when it exists,
  and fall back to geometry-based detection when it doesn't (for other JT files).

---

# Phase 2: jt2robot (robot-description layer on top of jtreader)

The JT reader is done and the UR5 export looks correct. Next: build the
robot-description layer on top of it. Do one step at a time, show results, and wait.

## Goal
jt2robot: JT file -> robot.yaml (single source of truth) -> ROS 2 URDF package.
New package src/jt2robot/ that uses jtreader. Exporters read ONLY robot.yaml.

## Step A: robot.yaml
- Pydantic models + JSON Schema (schema/robot.schema.json) for: robot (name, units,
  base_link), links (name, source_ids, visual, collision, inertial), joints (name,
  type, parent, child, origin xyz/rpy, axis, limits lower/upper/velocity/effort,
  dynamics, drive, mimic, source, confidence, confirmed), interfaces (mount points).
- One API: detect_joints(model) -> uses the Tecnomatix/.cojt kinematics first;
  if absent, falls back to geometry-based detection (coaxial cylinders between
  neighbouring links). For now the fallback may be a clear stub that reports
  "no kinematics found", but keep the interface.
- Hint file (hints/ur5.hints.yaml) for values a JT file doesn't carry: joint effort,
  link masses, tool_flange mount point. Take UR5 values from the UR5 datasheet, and
  mark them as hints in robot.yaml.
- Command: python -m jt2robot convert samples/ur5/UR5.cojt --hints hints/ur5.hints.yaml -o out_robot/

## Step B: link frames and meshes
- Each link gets a frame at its joint axis. Export one visual mesh per link
  (merge the link's parts) in that link's frame, plus a simplified collision mesh
  (convex hull is fine for now). Units: metres.
- IMPORTANT, zero pose: the JT geometry is stored at the home pose
  (j2 = -1.5708, j4 = -1.5708). Make the URDF joint value equal the Tecnomatix
  joint value, so the URDF zero pose is the JT pose with each joint rotated back
  by its home value. Explain how you handled it.
- Mass/CoM/inertia: from hint masses + mesh geometry.

## Step C: ROS 2 export
- URDF (+ Xacro), ros2_control YAML, MoveIt 2 SRDF + joint_limits.yaml, packaged
  as a colcon package ur5_jt_description with launch/display.launch.py
  (robot_state_publisher + joint_state_publisher_gui + RViz 2).
- Before this step, ask me where ROS 2 is installed (Windows or WSL/Ubuntu) and
  which distro, and give me exact build/launch commands for that setup.

## Step D: validation
- check_urdf passes.
- Compare against the official UR5 URDF (ur_description, ur_type:=ur5): for at
  least 10 random joint configurations, the tool-flange pose from my URDF and the
  official one must match within 1 mm / 0.1 deg (after aligning base frames and
  any joint sign/offset convention — report any differences you find).
- Write a short validation report (Markdown).

---

# Phase 3: upload -> robot.yaml + URDF (no USD/Isaac Sim for now)

Two steps; show results after each and wait.

## Step 1: one-shot pipeline
- `python -m jt2robot build <file.jt|.cojt|.zip> [--hints h.yaml] -o out/` runs:
  read JT -> detect joints -> robot.yaml -> URDF package (plain .urdf generated in
  Python, no ROS needed) -> validation report.
- Output folder: robot.yaml, <name>_description/ (ROS 2 package incl.
  urdf/<name>.urdf, meshes, launch, config), report.md, and a zip of everything.
- If joints come from geometry, still produce all files, but list every joint with
  confidence < 0.8 at the top of report.md as "needs review".
- Also a Python function build(path, hints=None, out=...) for scripts/CI
  (implemented as jt2robot.oneshot.build).

## Step 2: local upload page (Streamlit, offline on localhost)
- Upload a JT file (.jt, or a .zip of a .cojt folder) and an optional hints.yaml.
- Show model info (JT version, parts, links) and a joint table: name, type,
  parent -> child, axis, limits, source, confidence (low confidence highlighted).
- Change a joint's type (e.g. to fixed), confirm joints, rename, using the same
  review functions as the CLI; re-generate after edits.
- Download buttons: robot.yaml, the .urdf, the full zip (whole ROS 2 package,
  since the URDF references meshes via package://).
- Clear error messages (unsupported JT version, B-rep only, no kinematics and no
  joints detected). Tell the user the command to start it.
Keep everything robot-agnostic and add tests.
