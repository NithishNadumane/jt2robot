import numpy as np

from jtreader import read_jt
from jtreader.cojt_kinematics import (Joint, Kinematics, Link, MotionParameters, _chain_order,
                                      parse_kin_graph, parse_kinematics, parse_modeling_buffer,
                                      parse_motion_parameters, parse_name_buffer, merge, summary_lines)

KIN = b"""<?xml version="1.0" encoding="Windows-1252"?>
<AddFlow Nodes="0" Links="1">
  <Node Index="-1"><Text>BASE</Text><Url>{881CB073-6A2F-4780-A431-DE4A64C07AF8}</Url></Node>
  <Node Index="-1"><Text>ARM</Text><Url>{7EDFAAAD-EA82-4A2F-8100-23D6F37B3376}</Url></Node>
  <Link Org="0" Dst="1"><Text>j1</Text></Link>
</AddFlow>"""

MOTION = b"""* comment j9 should be ignored
default_turns j1 0 0.0, j2 0 0.0;
singularity_joint j2 0.0 5.0;
cart_max_lin_speed 3000;
"""

MODELING = ("2,999,<devices><device><homePose key=\"1\"><values><value>0.5</value></values></homePose>"
            "<joints><joint key=\"246\"><jointType>0</jointType><parentLink>19</parentLink>"
            "<childLink>20</childLink><axis1><x>0</x><y>0</y><z>0</z></axis1>"
            "<axis2><x>0</x><y>0</y><z>1000</z></axis2><maxSpeed>1.5</maxSpeed>"
            "<jointRange><limitType>1</limitType><highLimit>3</highLimit><lowLimit>-3</lowLimit>"
            "</jointRange></joint></joints></device></devices>\\@")


def test_kin_graph_links_and_edges():
    links, joints, notes = parse_kin_graph(KIN)
    assert [l.name for l in links] == ["BASE", "ARM"]
    assert links[0].guid == "{881CB073-6A2F-4780-A431-DE4A64C07AF8}"
    assert joints[0].parent == "BASE" and joints[0].child == "ARM"
    assert not notes


def test_bad_xml_does_not_raise():
    links, joints, notes = parse_kin_graph(b"<not xml")
    assert links == [] and joints == [] and notes


def test_motion_parameters():
    mp = parse_motion_parameters(MOTION)
    assert mp.joint_names == ["j1", "j2"]
    assert mp.singularities == {"j2": (0.0, 5.0)}
    assert mp.cart_max_lin_speed == 3000.0
    assert parse_kinematics({"other.xml": b""}) is None


def test_modeling_and_name_buffers():
    joints, home = parse_modeling_buffer(MODELING)
    assert home == [0.5]
    j = joints[0]
    assert (j.key, j.type_code, j.parent_key, j.child_key) == (246, 0, 19, 20)
    np.testing.assert_allclose(j.p2 - j.p1, [0, 0, 1000])
    assert (j.low, j.high, j.max_speed) == (-3, 3, 1.5)
    names = parse_name_buffer("2,99,P3\nP6\n0\n21\nP246\n4\n66\n97\n115\n101\n1\n0\n")
    assert names == {246: "Base"}
    assert parse_modeling_buffer("2,5,<broken") == ([], [])


def test_merge_renames_by_guid_and_keeps_motion():
    jt = Kinematics(links=[Link("base_x", guid="{881CB073-6A2F-4780-A431-DE4A64C07AF8}", key=1)],
                    joints=[Joint("J", parent="base_x", child="other")])
    side = Kinematics(links=[Link("BASE", guid="{881cb073-6a2f-4780-a431-de4a64c07af8}")],
                      motion=MotionParameters(joint_names=["j1"]))
    out = merge(side, jt)
    assert out.links[0].name == "BASE" and out.joints[0].parent == "BASE"
    assert out.motion.joint_names == ["j1"]
    assert any("BASE" in line for line in summary_lines(out))


def test_chain_order():
    ax = np.array([0, 0, 1.0])
    k = Kinematics(joints=[Joint("b", parent="L1", child="L2", axis=ax),
                           Joint("a", parent="L0", child="L1", axis=ax)])
    assert [j.name for j in _chain_order(k)] == ["a", "b"]
    k.joints.append(Joint("c", parent="L0", child="L9", axis=ax))  # branch -> not a chain
    assert _chain_order(k) is None


def test_ur5_kinematics(ur5_dir):
    kin = read_jt(ur5_dir).kinematics
    assert [l.name for l in kin.links] == ["Gound", "BASE", "SHOULDER", "ELBOW", "WRIST1", "WRIST2", "FLANGE"]
    assert [l.parent for l in kin.links] == [None, "Gound", "BASE", "SHOULDER", "ELBOW", "WRIST1", "WRIST2"]
    assert sum(len(l.parts) for l in kin.links) == 18
    assert [j.name for j in kin.joints] == ["Base", "Shoulder", "Elbow", "Wrist1", "Wrist2", "Wrist3"]
    assert [j.controller_name for j in kin.joints] == [f"j{i}" for i in range(1, 7)]
    assert all(j.type == "revolute" for j in kin.joints)
    # UR5 geometry (m): shoulder height d1, upper arm a2, forearm a3, wrist offsets d4/d5.
    z = [j.origin[2] for j in kin.joints]
    assert abs(z[1] - 0.0892) < 1e-3
    assert abs((z[2] - z[1]) - 0.425) < 1e-3
    assert abs((z[3] - z[2]) - 0.392) < 1e-3
    assert abs(abs(kin.joints[4].origin[1]) - 0.109) < 1e-3
    np.testing.assert_allclose(np.abs(kin.joints[0].axis), [0, 0, 1], atol=1e-4)
