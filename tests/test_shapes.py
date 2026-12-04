import uuid

import numpy as np
import pytest

from jtreader import NoTessellationError, read_jt
from jtreader.binary import BinaryReader, GUID
from jtreader.file import JTFile
from jtreader.model import Mesh
from jtreader.properties import LateLoaded
from jtreader.segments import read_element, segment_data
from jtreader.shapes import _fix_winding, best_shape_ref, decode_lod_element, decode_shape_segment

from conftest import UR5_JT, build_jt
from test_lsg import small_lsg


def test_best_shape_ref_prefers_most_detailed():
    g = GUID(1, 2, 3, b"\0" * 8)
    refs = [LateLoaded(g, 9, 0), LateLoaded(g, 7, 0), LateLoaded(g, 4, 0)]
    assert best_shape_ref(refs).segment_type == 7
    assert best_shape_ref([LateLoaded(g, 4, 0)]) is None


def test_fix_winding_flips_inverted_mesh():
    m = Mesh(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]]), np.array([[0, 2, 1]]),
             np.array([[0, 0, 1.0]] * 3))
    _fix_winding(m)
    assert m.triangles.tolist() == [[1, 2, 0]]


def test_unknown_lod_element_is_reported_not_raised():
    res = decode_lod_element(memoryview(b""), GUID(9, 9, 9, b"\0" * 8), 0)
    assert res.mesh is None and res.kind == "unknown"


def test_brep_only_file_raises_clear_error(tmp_path):
    lsg_id = uuid.uuid4()
    data = build_jt([(lsg_id, 1, small_lsg(), 3), (uuid.uuid4(), 17, b"xt", 3)])
    p = tmp_path / "brep_only.jt"
    p.write_bytes(data)
    with pytest.raises(NoTessellationError, match="tessellation"):
        read_jt(p)


def test_ur5_every_lod_decodes(ur5_dir):
    jt = JTFile.from_bytes(UR5_JT.read_bytes())
    shape_entries = [e for e in jt.toc if 6 <= e.segment_type <= 16]
    assert len(shape_entries) == 38
    for e in shape_entries:
        from jtreader.properties import LateLoaded as LL
        res = decode_shape_segment(jt, LL(e.segment_id, e.segment_type, 0))   # hashes checked inside
        assert res.kind == "tristrip" and res.mesh is not None
        m = res.mesh
        assert len(m.triangles) > 0 and m.triangles.max() < len(m.vertices)
        assert np.allclose(np.linalg.norm(m.normals, axis=1), 1, atol=1e-5)
        # no directed edge used twice -> consistent orientation
        e2 = np.stack([m.triangles, np.roll(m.triangles, -1, axis=1)], -1).reshape(-1, 2)
        assert len(np.unique(e2, axis=0)) == len(e2)


def test_ur5_model_meshes_and_size(ur5_dir):
    model = read_jt(ur5_dir)
    assert model.properties["_mesh_stats"] == {"decoded": 35, "failed": 0, "skipped": 0}
    pts = np.concatenate([s.mesh.vertices @ s.world_transform[:3, :3].T + s.world_transform[:3, 3]
                          for p in model.parts for s in p.shapes])
    size = pts.max(axis=0) - pts.min(axis=0)
    assert abs(size[2] - 1.044) < 0.005          # upright UR5, home pose
    assert abs(size[0] - 0.147) < 0.005          # base disc diameter (~149 mm on a real UR5)
    assert sum(len(m.triangles) for p in model.parts for m in p.meshes) == 34012
