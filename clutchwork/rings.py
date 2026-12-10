"""Toothed turntables and gear rings: find the teeth from the geometry, and the gears that drive them."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

MODULE_LDU = 1.25          # pitch radius per tooth, the same for every Technic gear
WORM_RADIUS_LDU = 10.0     # pitch radius of the Technic worm
_BINS = 1440
_BARE_RE = re.compile(r"^[~=_ ]*[\d\s-]*\d\w{0,4}$")      # a part a model file carries, named only by a number


@dataclass
class Teeth:
    """A band of gear teeth around a part's own Y axis."""
    inner: bool             # teeth point at the axis (an internal ring) instead of away from it
    count: int              # teeth in a whole circle of this size
    lo: float               # the band along the part's Y axis
    hi: float
    covered: np.ndarray     # which of _BINS directions around the axis carry teeth

    @property
    def full(self) -> bool:
        return bool(self.covered.mean() > 0.97)


@dataclass
class Ring:
    """Teeth placed in the model: one circle, possibly built from several arcs."""
    parts: list             # (part index, Teeth, rotation into the part's frame)
    centre: np.ndarray      # middle of the tooth band, on the axis
    axis: np.ndarray
    radius: float
    half: float             # half the width of the tooth band
    inner: bool

    def covers(self, direction: np.ndarray) -> bool:
        """Whether teeth lie in this direction from the axis, in the built pose."""
        for _, teeth, back in self.parts:
            d = back @ direction
            if teeth.covered[int((np.arctan2(d[2], d[0]) + np.pi) / (2 * np.pi) * _BINS) % _BINS]:
                return True
        return False


@dataclass
class Mesh:
    ring: int               # index into the ring list
    gear: int               # part index
    point: np.ndarray       # where the teeth meet


def candidate(description: str) -> bool:
    """Parts worth searching for ring teeth: turntables, gear rings, and parts with no real name."""
    low = description.lower()
    return "turntable" in low or "gear ring" in low or bool(_BARE_RE.match(description.strip()))


def teeth_of(lib, name: str) -> Teeth | None:
    cache = getattr(lib, "_ring_teeth", None)
    if cache is None:
        cache = lib._ring_teeth = {}
    key = (name, lib.local.get(name))
    if key not in cache:
        cache[key] = _find_teeth(lib.triangles(name))
    return cache[key]


def _find_teeth(tris: np.ndarray) -> Teeth | None:
    """Cut the part into slices across its Y axis. A slice shows teeth when the surface radius, seen
    from outside or from inside, rises and falls exactly N times a turn at a radius of N x 1.25."""
    if not len(tris):
        return None
    y = tris[:, :, 1]
    th = (np.arange(_BINS) + 0.5) / _BINS * 2 * np.pi - np.pi
    hits: dict[tuple[bool, int], list] = {}
    for level in np.arange(y.min() + 0.73, y.max(), 2.0):
        d = y - level
        cut = (d.min(1) < 0) & (d.max(1) > 0)
        if not cut.any():
            continue
        t, d = tris[cut], d[cut]
        ends = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            cross = (d[:, a] < 0) != (d[:, b] < 0)
            f = np.divide(d[:, a], d[:, a] - d[:, b], out=np.zeros(len(d)), where=cross)
            p = t[:, a] + f[:, None] * (t[:, b] - t[:, a])
            ends.append(np.where(cross[:, None], p[:, [0, 2]], np.nan))
        ends = np.stack(ends, 1)                          # two of the three edges cross the slice
        order = np.argsort(np.isnan(ends[:, :, 0]), axis=1, kind="stable")[:, :2]
        seg = np.take_along_axis(ends, order[:, :, None], axis=1)
        length = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1)
        n = np.ceil(length / 0.2).astype(int) + 2
        row = np.repeat(np.arange(len(seg)), n)
        step = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / (np.repeat(n, n) - 1)
        pts = seg[row, 0] + step[:, None] * (seg[row, 1] - seg[row, 0])
        rad = np.hypot(pts[:, 0], pts[:, 1])
        bins = ((np.arctan2(pts[:, 1], pts[:, 0]) + np.pi) / (2 * np.pi) * _BINS).astype(int) % _BINS
        for inner in (False, True):
            prof = np.full(_BINS, np.inf if inner else -np.inf)
            (np.minimum if inner else np.maximum).at(prof, bins, rad)
            got = _period(prof, th)
            if got:
                count, mask = got
                hits.setdefault((inner, count), []).append((float(level), mask))
    best = None
    for (inner, count), found in hits.items():
        if len(found) < 3:                                # a real tooth is several LDU wide
            continue
        covered = np.any([m for _, m in found], axis=0)
        score = len(found) * covered.sum()
        if best is None or score > best[0]:
            levels = [lv for lv, _ in found]
            best = (score, Teeth(inner, count, min(levels) - 1.0, max(levels) + 1.0, covered))
    return best[1] if best else None


def _period(prof: np.ndarray, th: np.ndarray):
    """(tooth count, directions with teeth) if this outline is toothed, else None."""
    seen = np.isfinite(prof)
    if seen.sum() < 50:
        return None
    lo, hi = float(prof[seen].min()), float(prof[seen].max())
    best = None
    for count in range(max(12, int((lo - 5) / MODULE_LDU)), int((hi + 5) / MODULE_LDU) + 1):
        mask = seen & (np.abs(np.where(seen, prof, 0.0) - MODULE_LDU * count) < 5.0)
        if mask.sum() < _BINS * 8 / count:                # fewer than eight teeth proves nothing
            continue
        r = prof[mask] - prof[mask].mean()
        var = float((r ** 2).mean())
        if var < 1e-9:
            continue
        amp = 2 * abs((r * np.exp(-1j * count * th[mask])).mean())
        share = amp ** 2 / 2 / var                        # how much of the unevenness is that one rhythm
        if amp > 2.6 and share > 0.85 and (best is None or amp * share * mask.sum() > best[0]):
            best = (amp * share * mask.sum(), count, mask)
    return (best[1], best[2]) if best else None


def find_rings(lib, parts, descs) -> list[Ring]:
    """Every circle of teeth in the model. Arcs lying on the same circle make one ring."""
    rings: list[Ring] = []
    for i, p in enumerate(parts):
        if not candidate(descs[i]):
            continue
        teeth = teeth_of(lib, p.name)
        if teeth is None:
            continue
        R = p.M[:3, :3]
        axis = R[:, 1] / (np.linalg.norm(R[:, 1]) or 1.0)
        centre = p.M[:3, 3] + R[:, 1] * (teeth.lo + teeth.hi) / 2
        radius, half = MODULE_LDU * teeth.count, (teeth.hi - teeth.lo) / 2
        for ring in rings:
            d = centre - ring.centre
            if (ring.inner == teeth.inner and abs(ring.radius - radius) < 0.5 and abs(axis @ ring.axis) > 0.99
                    and np.linalg.norm(d) < 3.0):
                ring.parts.append((i, teeth, np.linalg.pinv(R)))
                break
        else:
            rings.append(Ring([(i, teeth, np.linalg.pinv(R))], centre, axis, radius, half, teeth.inner))
    return rings


def abutting(ring: Ring) -> list[tuple[int, int]]:
    """Pairs of arcs that meet end to end: they are one rigid ring."""
    out = []
    n = 36
    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    e1 = np.cross(ring.axis, [1.0, 0.0, 0.0] if abs(ring.axis[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(ring.axis, e1)
    masks = []
    for k, (i, teeth, back) in enumerate(ring.parts):
        one = Ring([ring.parts[k]], ring.centre, ring.axis, ring.radius, ring.half, ring.inner)
        masks.append(np.array([one.covers(np.cos(a) * e1 + np.sin(a) * e2) for a in angles]))
    for a in range(len(masks)):
        near = np.any([np.roll(masks[a], s) for s in range(-n // 6, n // 6 + 1)], axis=0)
        for b in range(a + 1, len(masks)):
            if (near & masks[b]).any():
                out.append((ring.parts[a][0], ring.parts[b][0]))
    return out


def find_meshes(rings, gears, wverts) -> list[Mesh]:
    """Every gear placed so that its teeth engage a ring's teeth:
    a gear lying flat beside the teeth, a worm running along them, or a bevel gear standing
    on edge over the rim with its axle pointing at the ring's centre."""
    out = []
    for k, ring in enumerate(rings):
        ax = ring.axis
        side = -1.0 if ring.inner else 1.0
        for gi, g in gears.items():
            d = g.center - ring.centre
            axial = float(d @ ax)
            radial = d - axial * ax
            dist = float(np.linalg.norm(radial))
            if dist < 1.0 or dist > ring.radius + 60.0 or abs(axial) > 80.0:
                continue
            u = radial / dist
            dot = abs(float(g.axis @ ax))
            point = None
            if g.worm:
                if dot < 0.1:
                    along = float(-d @ g.axis + (d @ ax) * (ax @ g.axis))  # worm centre to its nearest point
                    near = g.center + along * g.axis - ring.centre
                    level = float(near @ ax)
                    flat = near - level * ax
                    gap = float(np.linalg.norm(flat))
                    if (abs(gap - (ring.radius + side * WORM_RADIUS_LDU)) < 4.0
                            and abs(level) < ring.half + 4.0 and abs(along) < 26.0):
                        u = flat / gap
                        point = ring.centre + u * ring.radius
            elif dot > 0.98:
                if g.bevel and not g.double:
                    continue
                if abs(dist - (ring.radius + side * g.pitch_radius)) < 2.5 and len(wverts[gi]):
                    span = (wverts[gi] - ring.centre) @ ax
                    if min(float(span.max()), ring.half) - max(float(span.min()), -ring.half) > 3.0:
                        point = ring.centre + u * ring.radius
            elif g.bevel and not ring.inner and dot < 0.1 and abs(float(g.axis @ u)) > 0.98:
                beyond = abs(axial) - ring.half - g.pitch_radius      # how far the rim clears the teeth
                if 1.0 <= dist - ring.radius <= 9.0 and -6.0 <= beyond <= 2.0:
                    point = ring.centre + u * ring.radius + ax * (axial - np.sign(axial) * g.pitch_radius)
            if point is not None and ring.covers(u):
                out.append(Mesh(k, gi, point))
    return out


@dataclass
class Drive:
    pinion: int             # joint: the gear turning in its bearing
    ring: int               # joint: the ring turning against the part that carries it
    ratio: float            # gear turn per ring turn, both measured against the carriers
    carrier: int            # the unit the gear turns in
    base: int               # the unit the ring turns against (the carrier, or rigidly one with it)
    turntable: bool         # the ring turns on a turntable (not on a hinge made for it)
    above: frozenset | set = frozenset()    # units on the upper side of an upright turntable
    ground: int | None = None               # the unit underneath to hold still instead of one of those


def unpinned(rings, meshes, gears, part_unit, joints) -> list:
    """The joints without the ones a meshing gear cannot have: its axle apparently passing through a hole
    in the very ring whose teeth it runs on, off the ring's axis. The ring could then never turn."""
    false = set()
    for mesh in meshes:
        ring, P = rings[mesh.ring], part_unit[mesh.gear]
        owners = {part_unit[i] for i, _, _ in ring.parts}
        if P in owners:
            continue
        for k, j in enumerate(joints):
            if (P in (j.a, j.b) and (j.a in owners or j.b in owners)
                    and np.linalg.norm(np.cross(j.pivot - ring.centre, ring.axis)) > 0.5 * ring.radius):
                false.add(k)
    return [j for k, j in enumerate(joints) if k not in false]


def make_drives(rings, meshes, gears, units, part_unit, joints, Joint, turntables, intended_contacts) -> list[Drive]:
    """Tie each meshing gear's turning to the ring's turning. A ring with no hinge of its own
    (it runs on rollers) gets one about its axis, on the unit that holds the gear's axle."""
    out: list[Drive] = []
    made: dict[int, int] = {}                       # ring -> its joint
    for mesh in meshes:
        ring, g = rings[mesh.ring], gears[mesh.gear]
        P = part_unit[mesh.gear]
        owners = {part_unit[i] for i, _, _ in ring.parts}
        if P < 0 or P in owners or min(owners) < 0:
            continue
        bearings = []
        for k, j in enumerate(joints):
            if j.ball or j.prismatic or P not in (j.a, j.b) or abs(j.axis @ g.axis) < 0.95:
                continue
            G = j.b if j.a == P else j.a
            if G not in owners and np.linalg.norm(np.cross(g.center - j.pivot, j.axis)) < 4.0:
                bearings.append((k, G))
        if not bearings:
            continue
        bearings.sort(key=lambda b: -len(units[b[1]].parts))
        if mesh.ring in made:
            m = made[mesh.ring]
        else:
            coaxial = [m for m, j in enumerate(joints)
                       if not (j.ball or j.prismatic) and (j.a in owners) != (j.b in owners)
                       and abs(j.axis @ ring.axis) > 0.98
                       and np.linalg.norm(np.cross(j.pivot - ring.centre, ring.axis)) < 3.0
                       and P not in (j.a, j.b)]
            held = {G for _, G in bearings}
            coaxial.sort(key=lambda m: (m not in turntables, not held & {joints[m].a, joints[m].b},
                                        -len(units[joints[m].a].parts) - len(units[joints[m].b].parts)))
            if coaxial:
                m = coaxial[0]
            else:
                R = max(owners, key=lambda u: len(units[u].parts))
                m = len(joints)
                joints.append(Joint(bearings[0][1], R, ring.centre.copy(), ring.axis.copy()))
            made[mesh.ring] = m
        j = joints[m]
        base = j.b if j.a in owners else j.a
        R = j.a if base == j.b else j.b
        k, G = next((b for b in bearings if b[1] == base), bearings[0])
        if k == m:
            continue
        a_g, a_r = joints[k].axis, j.axis
        v_g = np.cross(a_g, mesh.point - g.center)
        v_r = np.cross(a_r, mesh.point - ring.centre)
        if v_g @ v_g < 1.0:
            continue
        if g.worm:                          # one thread: each turn moves the ring along by one tooth
            pull = float(np.cross(a_r, mesh.point - ring.centre) @ a_g)
            if abs(pull) < 1e-6:
                continue
            ratio = -pull / MODULE_LDU
        else:
            # the tooth counts fix the ratio exactly; the geometry only says which way it turns
            ratio = float(np.sign(v_g @ v_r)) * round(ring.radius / MODULE_LDU) / g.teeth
            if ratio == 0.0:
                continue
        intended_contacts.update(tuple(sorted((i, g.part))) for i, _, _ in ring.parts)
        if any(d.pinion == k and d.ring == m for d in out):
            continue
        joints[k].slides = False            # a pinion stays in mesh: its axle turns without creeping
        j.slides = False
        _limit(j, base, ring, mesh.point)
        out.append(Drive(k, m, float(ratio), G, base, m in turntables))
    return out


def _limit(joint, base: int, ring: Ring, point: np.ndarray):
    """An arc of teeth runs out: keep the gear on it. Angles are the ring's turn against its base."""
    r = point - ring.centre
    r = r - (r @ ring.axis) * ring.axis
    u = r / np.linalg.norm(r)
    reach = []
    for sign in (1.0, -1.0):
        step, turned = np.radians(0.5), 0.0
        while turned < 2 * np.pi:
            a = -sign * (turned + step)                    # the ring turns one way, the contact the other
            d = u * np.cos(a) + np.cross(joint.axis, u) * np.sin(a)
            if not ring.covers(d):
                break
            turned += step
        if turned >= 2 * np.pi:
            return
        reach.append(sign * turned)
    lo, hi = reach[1], reach[0]
    if joint.swing is not None:                            # a second gear on the same ring
        lo, hi = max(lo, joint.swing[0]), min(hi, joint.swing[1])
    joint.swing = (lo, hi)
    joint.swing_base = base
