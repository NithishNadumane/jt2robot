"""Polygon mesh topology decoder (spec Annex D) and dual -> primal conversion.

Spec references (JT File Format Reference 10.6):
  6.1.4      Topologically Compressed Rep Data (Figure 93): the symbol arrays
  Annex D.1  DualVFMesh
  Annex D.2  MeshCoderDriver, MeshCodec, MeshDecoder

The Annex D listing is transcribed method by method. Where the printed
code is inconsistent with itself, the obvious reading is used:
  * "MeshCodec::completeF(Int32 iVtx, Int32 iVSlot)" is completeV (it is
    called as completeV from completeF and documented as such), and its last
    loop calls activateF (activateV takes a face, not a vertex).
  * MeshDecoder::ioFace is missing its final "return iFace".
  * activateF's split error test "iVSlot == -1" is read as "jFSlot == -1".

Dual -> primal (6.1.4 / Annex D introduction): a dual vertex is a primal
polygon (its valence = polygon size, flagged 1 if it is a cover face added
to close the mesh); a dual face is a primal (topological) vertex, numbered
in creation order = the order of the stored vertex coordinates. Vertex
attribute records are assigned to dual-face degree-ring slots through the
face attribute masks: bit=1 starts a new record, bit=0 reuses the record
of the slot immediately clockwise (the previous slot).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..binary import JTFormatError

C_MBITS = 64          # DualVFMesh::cMBits
ACTIVE_WIDTH = 16     # MeshCodec::nextActiveFace search width


@dataclass
class TopologySymbols:
    """The symbol arrays of Figure 93, in MeshCoderDriver terms."""

    face_degrees: list[list[int]]     # 8 contexts (_vviOutDegSyms)
    vertex_valences: list[int]        # _viOutValSyms
    vertex_groups: list[int]          # _viOutVGrpSyms
    vertex_flags: list[int]           # _vuOutVtxFlags
    attr_masks: list[list[int]]       # 8 contexts, context 7 already 64-bit
    attr_masks_large: list[int]       # _vuOutAttrMasksLrg (U32 words)
    split_faces: list[int]            # _viOutSplitFaceSyms
    split_positions: list[int]        # _viOutSplitPosSyms


class DualMesh:
    """DualVFMesh (Annex D.1) with Python lists."""

    def __init__(self) -> None:
        self.v_val: list[int] = []
        self.v_flags: list[int] = []
        self.v_grp: list[int] = []
        self.v_faces: list[list[int]] = []
        self.f_deg: list[int] = []
        self.f_empty: list[int] = []
        self.f_mask: list[int] = []
        self.f_vtxs: list[list[int]] = []
        self.f_attrs: list[list[int]] = []

    # --- creation
    def new_vtx(self, valence: int, grp: int, flags: int) -> int:
        self.v_val.append(valence)
        self.v_grp.append(grp)
        self.v_flags.append(flags)
        self.v_faces.append([-1] * valence)
        return len(self.v_val) - 1

    def new_face(self, degree: int, mask: int, attrs: list[int]) -> int:
        self.f_deg.append(degree)
        self.f_empty.append(degree)
        self.f_mask.append(mask)
        self.f_vtxs.append([-1] * degree)
        self.f_attrs.append(attrs)
        return len(self.f_deg) - 1

    # --- queries / connection
    def face(self, v: int, slot: int) -> int:
        return self.v_faces[v][slot]

    def vtx(self, f: int, slot: int) -> int:
        return self.f_vtxs[f][slot]

    def is_valid_face(self, f: int) -> bool:
        return 0 <= f < len(self.f_deg) and self.f_deg[f] != 0

    def set_vtx_face(self, v: int, slot: int, f: int) -> None:
        self.v_faces[v][slot] = f

    def set_face_vtx(self, f: int, slot: int, v: int) -> None:
        ring = self.f_vtxs[f]
        if ring[slot] != v:
            self.f_empty[f] -= 1
        ring[slot] = v

    def find_vtx_slot(self, f: int, v: int) -> int:
        try:
            return self.f_vtxs[f].index(v)
        except ValueError:
            return -1

    def find_face_slot(self, v: int, f: int) -> int:
        try:
            return self.v_faces[v].index(f)
        except ValueError:
            return -1


class MeshDecoder:
    """MeshCoderDriver + MeshCodec + MeshDecoder (Annex D.2) for decoding."""

    def __init__(self, s: TopologySymbols) -> None:
        self.s = s
        self.m = DualMesh()
        self.deg_pos = [0] * 8
        self.mask_pos = [0] * 8
        self.val_pos = self.grp_pos = self.flag_pos = 0
        self.lrg_pos = self.split_face_pos = self.split_pos_pos = 0
        self.active: list[int] = []
        self.removed: set[int] = set()
        self.attr_ctr = 0

    # ---------------- MeshCoderDriver symbol readers
    def _next_deg(self, ctx: int) -> int:
        arr = self.s.face_degrees[ctx]
        if self.deg_pos[ctx] < len(arr):
            self.deg_pos[ctx] += 1
            return arr[self.deg_pos[ctx] - 1]
        return -1

    def _next_val(self) -> int:
        if self.val_pos < len(self.s.vertex_valences):
            self.val_pos += 1
            return self.s.vertex_valences[self.val_pos - 1]
        return -1

    def _next_grp(self) -> int:
        if self.grp_pos < len(self.s.vertex_groups):
            self.grp_pos += 1
            return self.s.vertex_groups[self.grp_pos - 1]
        return -1

    def _next_flag(self) -> int:
        if self.flag_pos < len(self.s.vertex_flags):
            self.flag_pos += 1
            return self.s.vertex_flags[self.flag_pos - 1]
        return 0

    def _next_mask(self, ctx: int) -> int:
        arr = self.s.attr_masks[ctx]
        if self.mask_pos[ctx] < len(arr):
            self.mask_pos[ctx] += 1
            return arr[self.mask_pos[ctx] - 1] & 0xFFFFFFFFFFFFFFFF
        return 0

    def _next_mask_large(self, degree: int) -> int:
        n_words = (degree + 31) >> 5
        words = self.s.attr_masks_large[self.lrg_pos:self.lrg_pos + n_words]
        if len(words) < n_words:
            return 0
        self.lrg_pos += n_words
        return sum((w & 0xFFFFFFFF) << (32 * k) for k, w in enumerate(words))

    def _next_split_face(self) -> int:
        if self.split_face_pos < len(self.s.split_faces):
            self.split_face_pos += 1
            return self.s.split_faces[self.split_face_pos - 1]
        return -1

    def _next_split_pos(self) -> int:
        if self.split_pos_pos < len(self.s.split_positions):
            self.split_pos_pos += 1
            return self.s.split_positions[self.split_pos_pos - 1]
        return -1

    def _face_cntxt(self, v: int) -> int:
        m = self.m
        val = m.v_val[v]
        n_known = tot = 0
        for f in m.v_faces[v]:
            if m.is_valid_face(f):
                n_known += 1
                tot += m.f_deg[f]
        if val == 3:
            return 0 if tot < n_known * 6 else (1 if tot == n_known * 6 else 2)
        if val == 4:
            return 3 if tot < n_known * 4 else (4 if tot == n_known * 4 else 5)
        if val == 5:
            return 6
        return 7

    # ---------------- MeshDecoder I/O
    def io_vtx(self) -> int:
        sym = self._next_val()
        if sym <= -1:
            return -1
        if sym == 0:
            raise JTFormatError("topology: vertex valence 0")
        return self.m.new_vtx(sym, self._next_grp(), self._next_flag())

    def io_face(self, v: int) -> int:
        ctx = self._face_cntxt(v)
        sym = self._next_deg(ctx)
        if sym == 0:
            return -1                      # SPLIT
        if sym < 0:
            raise JTFormatError("topology: face degree symbols exhausted")
        deg = sym
        if deg <= C_MBITS:
            mask = self._next_mask(min(7, max(0, deg - 2)))
        else:
            mask = self._next_mask_large(deg)
        mask &= (1 << deg) - 1
        n_attrs = bin(mask).count("1")
        attrs = list(range(self.attr_ctr, self.attr_ctr + n_attrs))
        self.attr_ctr += n_attrs
        return self.m.new_face(deg, mask, attrs)

    def io_split_face(self) -> int:
        sym = self._next_split_face()
        if sym <= -1:
            return -2
        n = len(self.active)
        if sym <= 0 or sym > n:
            raise JTFormatError(f"topology: split offset {sym} outside active queue of {n}")
        return self.active[n - sym]

    # ---------------- MeshCodec
    def run(self) -> DualMesh:
        while self._run_component():
            pass
        self._check_all_consumed()
        return self.m

    def _run_component(self) -> bool:
        v = self.io_vtx()                  # ioVtxInit()
        if v == -1:
            return False
        for i in range(self.m.v_val[v]):
            if self._activate_f(v, i) == -2:
                raise JTFormatError("topology: mesh traversal failed")
        while (f := self._next_active_face()) != -1:
            self._complete_f(f)
            self.removed.add(f)
        return True

    def _complete_f(self, f: int) -> None:
        m = self.m
        while (j := m.find_vtx_slot(f, -1)) != -1:
            v = self._activate_v(f, j)
            self._complete_v(v, j)

    def _activate_f(self, v: int, slot: int) -> int:
        m = self.m
        f = self.io_face(v)
        if f >= 0:
            m.set_vtx_face(v, slot, f)
            m.set_face_vtx(f, 0, v)
            self.active.append(f)
        elif f == -1:
            f = self.io_split_face()
            j = self._next_split_pos()
            if f == -2 or j == -1:
                raise JTFormatError("topology: split symbols exhausted")
            m.set_vtx_face(v, slot, f)
            self._add_vtx_to_face(v, slot, f, j)
        return f

    def _activate_v(self, f: int, slot: int) -> int:
        v = self.io_vtx()
        if v == -1:
            raise JTFormatError("topology: vertex valence symbols exhausted")
        self.m.set_vtx_face(v, 0, f)
        self._add_vtx_to_face(v, 0, f, slot)
        return v

    def _complete_v(self, v: int, vslot: int) -> None:
        m = self.m
        val = m.v_val[v]
        vp = m.face(v, 0)
        jp = vslot
        i = 1
        while i < val and (vn := m.face(v, i)) != -1:      # CCW walk
            jp = (jp - 1) % m.f_deg[vp]
            v2 = m.vtx(vp, jp)
            if v2 == -1:
                break
            jn = m.find_vtx_slot(vn, v2)
            if jn < 0:
                raise JTFormatError("topology: inconsistent ring (CCW)")
            jn = (jn - 1) % m.f_deg[vn]
            self._add_vtx_to_face(v, i, vn, jn)
            vp, jp = vn, jn
            i += 1
            if i >= val:
                return
        ilast = i
        vp = m.face(v, 0)
        jp = vslot
        i = val - 1
        while i >= ilast and (vn := m.face(v, i)) != -1:   # CW walk
            jp = (jp + 1) % m.f_deg[vp]
            v2 = m.vtx(vp, jp)
            if v2 == -1:
                break
            jn = m.find_vtx_slot(vn, v2)
            if jn < 0:
                raise JTFormatError("topology: inconsistent ring (CW)")
            jn = (jn + 1) % m.f_deg[vn]
            self._add_vtx_to_face(v, i, vn, jn)
            vp, jp = vn, jn
            i -= 1
            if i < ilast:
                return
        for k in range(ilast, i + 1):
            if self._activate_f(v, k) < -1:
                raise JTFormatError("topology: activateF failed")

    def _add_vtx_to_face(self, v: int, fslot: int, f: int, vslot: int) -> None:
        m = self.m
        d = m.f_deg[f]
        ccw = (vslot + 1) % d
        cw = (vslot - 1) % d
        m.set_face_vtx(f, vslot, v)
        val = m.v_val[v]
        fp = m.vtx(f, cw)
        if fp != -1:
            ip = m.find_face_slot(fp, f)
            s = (fslot + 1) % val
            if m.face(v, s) == -1 and ip >= 0:
                ip = (ip - 1) % m.v_val[fp]
                m.set_vtx_face(v, s, m.face(fp, ip))
        fn = m.vtx(f, ccw)
        if fn != -1:
            inn = m.find_face_slot(fn, f)
            s = (fslot - 1) % val
            if m.face(v, s) == -1 and inn >= 0:
                inn = (inn + 1) % m.v_val[fn]
                m.set_vtx_face(v, s, m.face(fn, inn))

    def _next_active_face(self) -> int:
        act = self.active
        while act and act[-1] in self.removed:
            act.pop()
        lowest = 9999999
        best = -1
        i = len(act) - 1
        while i >= max(0, len(act) - ACTIVE_WIDTH):
            f0 = act[i]
            if f0 in self.removed:
                del act[i]
                i -= 1
                continue
            e = self.m.f_empty[f0]
            if e < lowest:
                lowest, best = e, f0
            i -= 1
        return best

    def _check_all_consumed(self) -> None:
        s = self.s
        left = [len(s.face_degrees[c]) - self.deg_pos[c] for c in range(8)]
        left += [len(s.vertex_valences) - self.val_pos,
                 len(s.split_faces) - self.split_face_pos]
        if any(left):
            raise JTFormatError(f"topology: symbols left over after decoding {left}")


@dataclass
class PrimalMesh:
    """Triangles of the primal mesh, indexed per corner."""

    triangles: np.ndarray        # (T, 3) topological vertex (= coordinate) indices
    corner_attrs: np.ndarray     # (T, 3) vertex attribute record indices (-1 if none)
    face_groups: np.ndarray      # (T,) face group of each triangle
    n_attrs: int                 # number of attribute records referenced


def decode_topology(symbols: TopologySymbols) -> PrimalMesh:
    """Run the Annex D decoder and convert the dual mesh to primal triangles."""
    m = MeshDecoder(symbols).run()
    n_attr_records = sum(len(a) for a in m.f_attrs)

    # Attribute record of each dual-face slot: nearest set mask bit at or
    # clockwise-before the slot (wrapping); see module doc.
    slot_attr: list[list[int]] = []
    for f in range(len(m.f_deg)):
        deg, mask, attrs = m.f_deg[f], m.f_mask[f], m.f_attrs[f]
        if not attrs:
            slot_attr.append([-1] * deg)
            continue
        out = [0] * deg
        k = -1
        for s in range(deg):
            if (mask >> s) & 1:
                k += 1
            out[s] = attrs[k] if k >= 0 else attrs[-1]
        slot_attr.append(out)

    tris: list[tuple[int, int, int]] = []
    tattr: list[tuple[int, int, int]] = []
    groups: list[int] = []
    for v in range(len(m.v_val)):
        if m.v_flags[v] & 1:          # cover face added to close the mesh
            continue
        ring = m.v_faces[v]
        if -1 in ring:
            raise JTFormatError("topology: incomplete dual vertex after decoding")
        corner_attr = [slot_attr[f][m.find_vtx_slot(f, v)] for f in ring]
        # Fan-triangulate polygons (valence 3 = one triangle).
        for k in range(1, len(ring) - 1):
            tris.append((ring[0], ring[k], ring[k + 1]))
            tattr.append((corner_attr[0], corner_attr[k], corner_attr[k + 1]))
            groups.append(m.v_grp[v])
    return PrimalMesh(np.array(tris, dtype=np.int64).reshape(-1, 3),
                      np.array(tattr, dtype=np.int64).reshape(-1, 3),
                      np.array(groups, dtype=np.int64), n_attr_records)
