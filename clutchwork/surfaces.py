"""Do two part surfaces really run through each other?"""
from __future__ import annotations

import re

import numpy as np

from . import cancel


def cross(a: np.ndarray, b: np.ndarray, depth: float) -> bool:
    """True if an edge of one surface passes through a face of the other, reaching at least `depth`
    beyond it on both sides. Parts that merely touch, rest flush or graze do not count."""
    if not len(a) or not len(b):
        return False
    return _Surface(a).crosses(_Surface(b), depth)


class _Surface:
    """Triangle bounds shared by all part pairs that use this surface in the same pose."""

    def __init__(self, triangles: np.ndarray):
        self.triangles = triangles
        a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
        self.triangle_lo = np.minimum(np.minimum(a, b), c)
        self.triangle_hi = np.maximum(np.maximum(a, b), c)
        if len(triangles):
            self.lo, self.hi = self.triangle_lo.min(0), self.triangle_hi.max(0)

    def _near(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        min_x, min_y, min_z = self.triangle_lo.T
        max_x, max_y, max_z = self.triangle_hi.T
        return ((min_x <= hi[0]) & (max_x >= lo[0]) & (min_y <= hi[1]) & (max_y >= lo[1])
                & (min_z <= hi[2]) & (max_z >= lo[2]))

    def crosses(self, other: _Surface, depth: float) -> bool:
        if not len(self.triangles) or not len(other.triangles):
            return False
        lo = np.maximum(self.lo, other.lo) - depth
        hi = np.minimum(self.hi, other.hi) + depth
        if np.any(lo > hi):
            return False
        a, b = self._near(lo, hi), other._near(lo, hi)
        ta, tb = self.triangles[a], other.triangles[b]
        return (_pierces(ta, tb, other.triangle_lo[b], other.triangle_hi[b], depth)
                or _pierces(tb, ta, self.triangle_lo[a], self.triangle_hi[a], depth))


def _pierces(src: np.ndarray, faces: np.ndarray, face_lo: np.ndarray, face_hi: np.ndarray, depth: float) -> bool:
    if not len(src) or not len(faces):
        return False
    p = src.reshape(-1, 3)
    q = src[:, [1, 2, 0]].reshape(-1, 3)
    long = np.linalg.norm(q - p, axis=1) > 2 * depth          # a shorter edge cannot reach that far both ways
    p, q = p[long], q[long]
    n = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    size = np.linalg.norm(n, axis=1)
    valid = size > 1e-6
    faces, n = faces[valid], n[valid] / size[valid, None]
    if not len(p) or not len(faces):
        return False
    edge_lo, edge_hi = np.minimum(p, q), np.maximum(p, q)
    face_lo, face_hi = face_lo[valid], face_hi[valid]
    axis = int(np.ptp(face_lo, axis=0).argmax())
    order = np.argsort(face_lo[:, axis])
    face_lo, face_hi = face_lo - 1e-9, face_hi + 1e-9
    for start in range(0, len(order), 96):
        block = order[start:start + 96]
        lo, hi = face_lo[block], face_hi[block]
        # An edge that misses the whole block cannot meet any of its face bounds.
        block_lo, block_hi = lo.min(0), hi.max(0)
        nearby = np.flatnonzero((edge_hi[:, 0] >= block_lo[0]) & (edge_lo[:, 0] <= block_hi[0])
                                & (edge_hi[:, 1] >= block_lo[1]) & (edge_lo[:, 1] <= block_hi[1])
                                & (edge_hi[:, 2] >= block_lo[2]) & (edge_lo[:, 2] <= block_hi[2]))
        near_lo, near_hi = edge_lo[nearby], edge_hi[nearby]
        possible = (near_hi[:, 0, None] >= lo[:, 0]) & (near_lo[:, 0, None] <= hi[:, 0])
        for dim in (1, 2):
            possible &= (near_hi[:, dim, None] >= lo[:, dim]) & (near_lo[:, dim, None] <= hi[:, dim])
        edges, hits = np.nonzero(possible)
        e, k = nearby[edges], block[hits]
        if not len(e):
            continue
        nf = n[k]
        dp = np.einsum("ek,ek->e", p[e] - faces[k, 0], nf)
        dq = np.einsum("ek,ek->e", q[e] - faces[k, 0], nf)
        crossing = ((dp > depth) & (dq < -depth)) | ((dp < -depth) & (dq > depth))
        if not crossing.any():
            continue
        e, k, dp, dq = e[crossing], k[crossing], dp[crossing], dq[crossing]
        x = p[e] + (q[e] - p[e]) * (dp / (dp - dq))[:, None]
        inside = np.ones(len(e), bool)
        for i in range(3):
            v0, v1 = faces[k, i], faces[k, (i + 1) % 3]
            side = v1 - v0
            lateral = np.einsum("ek,ek->e", np.cross(side, x - v0), n[k]) / np.maximum(np.linalg.norm(side, axis=1), 1e-9)
            inside &= lateral > depth / 2
        if inside.any():
            return True
    return False

# The 95th percentile of crossings sampled in built OMR poses, in LDraw units.
# Sample: 1,582 structural pairs from 40 OMR files; 172 crossed, 95th percentile 0.536 LDU, maximum 2.09.
# A model-derived proxy for plastic tolerances, not a measured one.
PLAY_LDU = 0.54
_SURFACE_EPS_LDU = 1e-4

_FLEXIBLE = re.compile(
    r"^[~=_ ]*(?:technic )?(?:tyre|tire|hose|string|cord|rubber|spring|chain (?:link|tread)"
    r"|tread crawler|tread(?= \(formed)|axle flexible|soft axle|flex-system (?:hose|cable))\b"
)
_RIGID_SUPPORT = re.compile(r"\b(?:rubber band holder|flex-system .*connector|flex-system cable end"
                            r"|tread (?:sprocket|frame)|hose connector)\b")
_CLUTCH_PART = re.compile(r"\bclutch (?:housing|cent(?:er|re)|lid)\b")


def _inside(points, triangles):
    """Keep points with surfaces on both sides, in three directions.

    Rays through seams are discarded. A witness needs an odd number of crossings
    in both directions, so an open face by itself cannot stand in for a solid.
    """
    for direction in np.array([(1., 0.413, 0.269), (0.319, 1., 0.731), (0.697, 0.201, 1.)]):
        if not len(points):
            break
        base = triangles[:, 0]
        edge1, edge2 = triangles[:, 1] - base, triangles[:, 2] - base
        across = np.cross(direction, edge2)
        det = np.einsum("ij,ij->i", edge1, across)
        valid = np.abs(det) > 1e-8
        base, edge1, edge2, across, det = base[valid], edge1[valid], edge2[valid], across[valid], det[valid]
        offset = points[:, None, :] - base
        u = np.einsum("pij,ij->pi", offset, across) / det
        other = np.cross(offset, edge1)
        v = (other @ direction) / det
        t = np.einsum("ij,pij->pi", edge2, other) / det
        through = (u > 1e-8) & (v > 1e-8) & (1 - u - v > 1e-8)
        positive = (through & (t > _SURFACE_EPS_LDU)).sum(1)
        negative = (through & (t < -_SURFACE_EPS_LDU)).sum(1)
        on_face = (through & (np.abs(t) <= _SURFACE_EPS_LDU)).any(1)
        points = points[(positive % 2 == 1) & (negative % 2 == 1) & ~on_face]
    return points


def _built_overlap(a, b):
    if not len(a) or not len(b):
        return False
    if cross(a, b, _SURFACE_EPS_LDU):
        return True
    # Parallel surfaces and duplicate parts may already share interior even when
    # no triangle edge crosses a face. Check strictly inside their shared bounds.
    lo = np.maximum(a.min((0, 1)), b.min((0, 1)))
    hi = np.minimum(a.max((0, 1)), b.max((0, 1)))
    if np.any(hi - lo <= 2 * _SURFACE_EPS_LDU):
        return False
    fractions = np.array(np.meshgrid(*[(0.18, 0.5, 0.82)] * 3)).reshape(3, -1).T
    points = lo + (hi - lo) * fractions
    return bool(len(_inside(_inside(points, a), b)))


class SurfaceHits:
    """Find new surface crossings without asking the solver to stop for them.

    Each instance owns its caches. The sweep and the live marker use the very same
    test with separate pose data. Bounding boxes only nominate part pairs.
    """

    def __init__(self, assembly):
        self.assembly = assembly
        self.parts = np.array([i for u in assembly.units for i in u.parts if len(assembly.wverts[i])], dtype=int)
        self.units = np.array(assembly.part_unit, dtype=int)[self.parts]
        lo = np.array([assembly.wverts[i].min(0) for i in self.parts]).reshape(-1, 3)
        hi = np.array([assembly.wverts[i].max(0) for i in self.parts]).reshape(-1, 3)
        self.centres = (lo + hi) / 2
        self.half_sizes = (hi - lo) / 2
        self.surfaces = {}
        self.built = {}
        self.flexible = set(assembly.flexible) | set(assembly.hoses)
        self.flexible.update(sp.part for _, shock in assembly.shocks for sp in shock.springs)
        self.flexible.update(i for loop in assembly.loops for i in loop.links)
        self.flexible.update(i for i in self.parts if _FLEXIBLE.search(assembly.described(i)))
        self.flexible.difference_update(i for i in self.parts if _RIGID_SUPPORT.search(assembly.described(i)))
        self.meshed = set(assembly.intended_contacts)
        self.meshed.update(tuple(sorted((assembly.gears[i].part, assembly.gears[j].part))) for i, j in assembly.meshes)
        self.meshed.update(tuple(sorted((c.valve, x[0])))
                           for c in assembly.controls if c.valve is not None for x in c.levers)
        universal = [{i for i in unit.parts if "universal joint" in assembly.described(i)} for unit in assembly.units]
        for joint in assembly.joints:
            self.meshed.update(tuple(sorted((i, j))) for i in universal[joint.a] for j in universal[joint.b])
        self.slip_units = {tuple(sorted((hub, gear))) for hub, gear, *_ in assembly.slips}
        self.slip_parts = {i for i in self.parts if _CLUTCH_PART.search(assembly.described(i))}
        self.recent = {}

    def _surface(self, i):
        if i not in self.surfaces:
            self.surfaces[i] = _Surface(self.assembly.surface(i))
        return self.surfaces[i]

    def _as_read(self, i):
        part = self.assembly.parts[i]
        triangles = self._surface(i).triangles
        if part.file_position is not None:
            triangles = triangles + (part.file_position - part.M[:3, 3])
        return triangles

    def _overlapped_as_built(self, parts):
        if parts not in self.built:
            i, j = parts
            a, b = self._surface(i).triangles, self._surface(j).triangles
            original = any(self.assembly.parts[k].file_position is not None for k in parts)
            self.built[parts] = _built_overlap(a, b) or (original and _built_overlap(self._as_read(i), self._as_read(j)))
        return self.built[parts]

    def _candidates(self, rotations, positions, moved):
        relative_movers = np.flatnonzero(moved[self.units])
        if not len(relative_movers):
            return
        rotations = rotations[self.units]
        centres = np.einsum("ijk,ik->ij", rotations, self.centres) + positions[self.units]
        sizes = np.einsum("ijk,ik->ij", np.abs(rotations), self.half_sizes)
        lo, hi = centres - sizes, centres + sizes
        indices = np.arange(len(self.parts))
        for start in range(0, len(relative_movers), 48):
            cancel.check()
            source = relative_movers[start:start + 48]
            eligible = ((self.units[source, None] != self.units)
                        & ((source[:, None] < indices) | ~moved[self.units]))
            for axis in range(3):
                eligible &= ((lo[source, axis, None] <= hi[:, axis])
                             & (hi[source, axis, None] >= lo[:, axis]))
            rows, cols = np.nonzero(eligible)
            yield from zip(self.parts[source[rows]].tolist(), self.parts[cols].tolist())

    def at(self, rotations, positions, accounted=()):
        rotations = rotations.reshape(-1, 3, 3)
        moved = ((np.abs(rotations - np.eye(3)).max((1, 2)) > 1e-8)
                 | (np.abs(positions).max(1) > _SURFACE_EPS_LDU))
        transforms = {}
        posed_surfaces = {}
        for i, j in self._candidates(rotations, positions, moved):
            parts = i, j = min(i, j), max(i, j)
            if parts in accounted or parts in self.meshed:
                continue
            u, v = self.assembly.part_unit[i], self.assembly.part_unit[j]
            if (u, v) not in transforms:
                rr = rotations[u].T @ rotations[v]
                tt = rotations[u].T @ (positions[v] - positions[u])
                transforms[u, v] = rr, tt
            rr, tt = transforms[u, v]
            if np.abs(rr - np.eye(3)).max() < 1e-8 and np.abs(tt).max() < _SURFACE_EPS_LDU:
                continue
            cached = self.recent.get(parts)
            if cached is not None and np.array_equal(rr, cached[0]) and np.array_equal(tt, cached[1]):
                hit = cached[2]
            else:
                if (j, u) not in posed_surfaces:
                    posed_surfaces[j, u] = _Surface(self._surface(j).triangles @ rr.T + tt)
                hit = self._classify(parts, posed_surfaces[j, u], u, v)
                self.recent[parts] = rr, tt, hit
            if hit is not None:
                yield hit

    def _classify(self, parts, b, u, v):
        i, j = parts
        a = self._surface(i)
        if not a.crosses(b, _SURFACE_EPS_LDU):
            return None
        can_only_be_calm = True
        if self._overlapped_as_built(parts):
            reason = "These parts already overlap in the built pose."
        elif i in self.flexible or j in self.flexible:
            reason = "One of these parts can flex."
        elif i in self.slip_parts and j in self.slip_parts and tuple(sorted((u, v))) in self.slip_units:
            reason = "These are two pieces of the same slip clutch."
        elif not a.crosses(b, max(PLAY_LDU, _SURFACE_EPS_LDU)):
            reason = "The surfaces graze within the play measured in built models."
            can_only_be_calm = False
        else:
            return {"parts": parts, "stops": True, "can_only_be_calm": False, "reason": "Two rigid surfaces cross deeper than the measured play."}
        return {"parts": parts, "stops": False, "can_only_be_calm": can_only_be_calm, "reason": reason}
