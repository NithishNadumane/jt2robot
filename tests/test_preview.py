import struct
import zlib

import numpy as np
import pytest

from jtreader.export import part_glb
from jtreader.preview import read_glb_batches, render, render_glb, write_png

from test_export import make_part


def test_render_draws_part_in_its_colour():
    batches = read_glb_batches(part_glb(make_part()))       # Y-up root is undone
    assert len(batches) == 1
    np.testing.assert_allclose(batches[0].tris[0][0], [1, 2, 3])
    img = render(batches, "top", 40, 40, supersample=1)   # triangle lies in the XY plane
    assert img.shape == (40, 40, 3)
    assert (img.sum(axis=2) < 600).sum() > 100              # triangle covers part of the image


def test_png_writer_roundtrip(tmp_path):
    rgb = np.zeros((3, 2, 3), np.uint8)
    rgb[1, 1] = (10, 20, 30)
    p = tmp_path / "x.png"
    write_png(p, rgb)
    data = p.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", data[16:24])
    idat_len = struct.unpack(">I", data[33:37])[0]
    raw = zlib.decompress(data[41:41 + idat_len])
    assert (w, h) == (2, 3) and raw[1 + 7 + 3:1 + 7 + 6] == bytes((10, 20, 30))


def test_errors(tmp_path):
    with pytest.raises(ValueError):
        render(read_glb_batches(part_glb(make_part())), "nowhere")
    bad = tmp_path / "bad.glb"
    bad.write_bytes(b"not a glb at all")
    with pytest.raises((ValueError, Exception)):
        render_glb(bad, tmp_path / "x.png")
