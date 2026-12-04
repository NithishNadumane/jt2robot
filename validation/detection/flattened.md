# Joint detection vs CAD and Tecnomatix: UR5.cojt

Detection: `geometry`, assembly tree flattened.

| detected link | parts | reference link | shared parts |
|---|---:|---|---|
| Size 3_Round base_r02_Simple | 1 | Gound | 1/1 |
| Size 3_House_r11_Simple | 2 | BASE | 2/2 |
| Size 3_House_r11_Simple#2 | 2 | SHOULDER | 2/5 |
| Size 3_House_r11_Simple#3 | 3 | SHOULDER | 3/5 |
| Size 3 to Size 1_Angle_r02_Simple | 1 | ELBOW | 1/4 |
| Size 1_House_r13_Simple | 3 | ELBOW | 3/4 |
| Size 1_House_r13_Simple#2 | 3 | WRIST1 | 2/2 |
| Size 1_House_r13_Simple#3 | 2 | WRIST2 | 2/3 |
| Size 1_Tool flange_r03_Simple | 1 | FLANGE | 1/1 |

(a) vs CAD [pass/fail]: number of CAD surfaces of revolution of both links near the joint within 1 deg / 1 mm of the detected axis, and the largest angle and distance (at the contact) between the detected axis and any of them. (b) vs Tecnomatix [informational]: angle between the axis lines, distance of the detected axis from the Tecnomatix axis at the contact.

| reference joint | detected joint | axis source | type ref/det | (a) CAD surf. | (a) angle (deg) | (a) pos (mm) | (b) angle (deg) | (b) pos (mm) | sign | conf |
|---|---|---|---|---:|---:|---:|---:|---:|---|---:|
| Base | Size 3_Round base_r02_Simple-Size 3_House_r11_Simple | geometry | revolute/revolute | 1 | 0.0000 | 0.0000 | 0.0001 | 0.0005 | +1 | 0.95 |
| Shoulder | Size 3_House_r11_Simple-Size 3_House_r11_Simple#2 | geometry | revolute/revolute | 2 | 0.0012 | 0.0314 | 0.0002 | 0.0319 | +1 | 0.95 |
| Elbow | Size 3_House_r11_Simple#3-Size 3 to Size 1_Angle_r02_Simple | geometry | revolute/revolute | 2 | 0.0022 | 0.0099 | 0.0031 | 0.0578 | -1 | 0.95 |
| Wrist1 | Size 1_House_r13_Simple-Size 1_House_r13_Simple#2 | geometry | revolute/revolute | 1 | 0.0000 | 0.0000 | 0.0022 | 0.1985 | +1 | 0.95 |
| Wrist2 | Size 1_House_r13_Simple#2-Size 1_House_r13_Simple#3 | geometry | revolute/revolute | 2 | 0.0011 | 0.0799 | 0.0011 | 0.3041 | +1 | 0.94 |
| Wrist3 | Size 1_House_r13_Simple#3-Size 1_Tool flange_r03_Simple | geometry | revolute/revolute | 2 | 0.0006 | 0.0537 | 0.0008 | 0.3718 | +1 | 0.95 |

- extra joint (not in Tecnomatix): `Size 3_House_r11_Simple#2-Size 3_House_r11_Simple#3` revolute Size 3_House_r11_Simple#2 -> Size 3_House_r11_Simple#3 (conf 0.95)
- extra joint (not in Tecnomatix): `Size 3 to Size 1_Angle_r02_Simple-Size 1_House_r13_Simple` revolute Size 3 to Size 1_Angle_r02_Simple -> Size 1_House_r13_Simple (conf 0.95)

**6/6 joints found, 2 extra; (a) vs CAD: max angle 0.0022 deg, max position 0.0799 mm: PASS (target 0.1 deg / 0.1 mm); (b) vs Tecnomatix: max angle 0.0031 deg, max position 0.3718 mm**

## Notes

**Why the wrist axes are 0.2-0.4 mm off Tecnomatix in (b), but within 0.1 mm of the CAD in (a).**
The Tecnomatix joint axes match Universal Robots' published DH table
(`hints/ur5_dh.hints.yaml`) to at most 1.1 µm and 0.00014° on all six joints:
they describe the real robot. The CAD in this file is a simplified model (every
part is named `..._Simple` / `..._Simpel`), and its wrist bearing seats are not
placed at the DH positions: measured against the DH axes, the seats sit
0.20 mm (Wrist1), 0.25-0.37 mm (Wrist2) and 0.33-0.42 mm (Wrist3) away. Base,
Shoulder and Elbow seats are within 0.07 mm. The seats also disagree with each
other: the two sides of Wrist2 are 0.16 mm apart and those of Wrist3 0.11 mm.
Geometry detection places each joint axis at the centre of its seats, so its
distance to the CAD (a) is at most half that spread (0.08 mm). Its distance to
Tecnomatix (b) is the CAD's own offset from the DH axes. A detection method can
only be as close to the real robot as the CAD it reads. To get the real axes from
a simplified model, give them in the hints file (`axis` + `axis_point`, or `dh`
rows). The `hints_dh` run shows this: (b) ≤ 0.0011 mm and (a) = the CAD offset.

**What the link grouping used.** With `--ignore-kinematics` alone, links came
from the assembly tree: one link per child of the deepest common node
(`Robot_Simpel_r01`), i.e. the sub-assemblies `Gound.asm`, `BASE.asm`, ...,
`FLANGE.asm`. Tecnomatix created those link assemblies, so this run still
benefits from Tecnomatix structure, though not from its joint data,
`TxGlobalUniqueId` GUIDs or part `link` tags (detection reads none of them).
The `flattened` run removes that structure: all 18 parts directly under one
root, part names kept, no link nodes, no kinematics, no Tecnomatix properties.

**Flattened run: what the geometry can and cannot tell.**
18 parts -> 9 links, 8 revolute joints (Tecnomatix: 7 links, 6 joints).

- Merged as rigid (6): each joint lid on its housing. The lid and housing are
  coaxial, but only 43-51 % of their contact lies on faces that allow turning
  (needs 80 %; every real joint has 97-100 %).
- Merged as spacers (3): the upper-arm tube (`Over arm`), the forearm tube
  (`rør`) and the 2 mm disc `cylinder1`. Each touches two bodies, and both
  contacts are revolute about the same line. Turning it would be an idle degree
  of freedom, so at most one of the two contacts is a joint. The part goes with
  the neighbour it shares the larger contact with. The two tubes end up in the
  same links as in Tecnomatix. `cylinder1` goes to the WRIST1 side (Tecnomatix:
  WRIST2). That is the only part in a different link, and the Wrist2 axis is
  the same line either way.
- All 6 real joints are found, with the same axes as in the assembly-tree run.
- 2 extra revolute joints (confidence 0.95): each tube's other end, about the
  tube's own axis (vertical in the stored pose). Geometrically a round tube in a
  round socket can turn, so a roll joint there cannot be ruled out from the
  meshes. These extras split SHOULDER and ELBOW into two links each. The assembly
  tree, a hints file (`links.<key>.parts`) or a fixed hint joint resolves this.
