"""Chains and treads: find the loops links make, and the path each link crawls along.

A loop is found from where its links sit in the file. Its path runs through the joints between
neighbouring links, and a link's pose after the loop has advanced is a pure function of that distance,
so nothing can drift. Sprockets and gears that touch the path drive it (physics.py ties them
together); the viewer does the same path sum to place the links.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .ldraw import AXLE, ROUND

_LINK_RE = re.compile(r"\b(chain tread|chain link|tread segment)\b", re.I)
_SPROCKET_RE = re.compile(r"\bsprocket\b", re.I)

REACH_LDU = 50.0         # neighbouring links are never farther apart than this, middle to middle
PLANE_LDU = 3.0          # links of one loop sit this close to one plane
GAP_FACTOR = 1.55        # a step this many times the usual one means a link is missing
GAP_SPARE_LDU = 8.0      # but small links are allowed at least this much slack
SHORTEST_LOOP = 6        # links
TIP_INSIDE_LDU = 16.0    # how far inside a wheel's tips the loop's path may run and still be driven by it
TIP_OUTSIDE_LDU = 9.0    # and how far outside them
PITCH_OFF_LDU = 6.0      # how far from a gear's pitch circle the path may run
WHOLE_TEETH = 0.25       # a link spacing within this many teeth of a whole number meshes with that many
SAMPLES = 8              # path points between neighbouring joints


@dataclass
class Wheel:
    part: int
    teeth: int
    radius: float            # LDU from the wheel's axis to the path
    center: np.ndarray
    axis: np.ndarray
    contact: np.ndarray      # nearest point of the path
    forward: np.ndarray      # which way the path runs there
    unit: int = -1
    joint: int = -1          # the hinge that lets it turn against the carrier
    speed: float = 0.0       # LDU the chain advances per radian its unit turns about that hinge's axis


@dataclass
class Loop:
    links: list[int]                         # part indices, in the order the loop runs
    axis: np.ndarray
    reason: str = ""                         # why it cannot crawl; empty if it can
    closed: bool = False
    points: np.ndarray | None = None         # the path, a closed run of points (LDU)
    along: np.ndarray | None = None          # distance along the path to each point, and the total
    spans: list = field(default_factory=list)   # per link: distance along the path to its two joints
    half_width: float = 10.0
    wheels: list[Wheel] = field(default_factory=list)
    carrier: int = -1                        # the unit the wheels turn in; the path travels with it
    riders: dict = field(default_factory=dict)  # part index -> position in `links` of the link carrying it
    cogs: set = field(default_factory=set)      # every gear and sprocket part in the model
    bends: bool = False                         # a rubber tread drawn in segments: it flexes along the path
    follows: bool = False                       # two sprockets on separate supports can swing together

    @property
    def length(self) -> float:
        return float(self.along[-1])

    def following_pose(self, poses: np.ndarray) -> np.ndarray | None:
        """Follow a two-wheel path when the sprockets stay parallel and retain their spacing.

        With that geometry, the complete path has a rigid transform, keeping both the wrap on
        each sprocket and the length of every chain link. If the geometry changes, this fit is
        no longer valid and the viewer keeps the path carried by its original mount.
        """
        first, second = self.wheels
        if min(abs(self.axis @ first.axis), abs(self.axis @ second.axis)) < 0.999:
            return None
        p, q = poses[first.unit], poses[second.unit]
        a = p[:, :3] @ first.center + p[:, 3]
        b = q[:, :3] @ second.center + q[:, 3]
        normal = p[:, :3] @ first.axis * np.sign(self.axis @ first.axis)
        if abs(normal @ (q[:, :3] @ second.axis)) < 0.999:
            return None
        old_span = second.center - first.center
        new_span = b - a
        old_along = _unit(old_span - self.axis * (old_span @ self.axis))
        new_along = _unit(new_span - normal * (new_span @ normal))
        if min(np.linalg.norm(old_along), np.linalg.norm(new_along)) < 0.5:
            return None
        built = np.column_stack((old_along, np.cross(self.axis, old_along), self.axis))
        current = np.column_stack((new_along, np.cross(normal, new_along), normal))
        rotation = current @ built.T
        if np.linalg.norm(rotation @ old_span - new_span) > 0.2:
            return None
        return np.column_stack((rotation, a - rotation @ first.center))

    def at(self, s: float) -> np.ndarray:
        """The point this far along the path."""
        s = s % self.length
        k = int(np.searchsorted(self.along, s, side="right")) - 1
        k = min(max(k, 0), len(self.points) - 1)
        a, b = self.points[k], self.points[(k + 1) % len(self.points)]
        step = self.along[k + 1] - self.along[k]
        return a + (b - a) * ((s - self.along[k]) / step if step > 1e-9 else 0.0)

    def link_motion(self, n: int, advance: float) -> np.ndarray:
        """4x4 motion of link n (in the carrier's frame) once the loop has advanced this far.

        Both of the link's joints stay exactly on the path, so neighbours never come apart. Where the
        path curves differently from where the link started, the straight line between its joints is
        a hair longer or shorter, and the link takes that up along its length."""
        s0, s1 = self.spans[n]
        a0, b0 = self.at(s0), self.at(s1)
        a, b = self.at(s0 + advance), self.at(s1 + advance)
        u, v = b0 - a0, b - a
        d = self.axis
        angle = np.arctan2(d @ np.cross(u, v), u @ v)
        K = np.array([[0, -d[2], d[1]], [d[2], 0, -d[0]], [-d[1], d[0], 0]])
        R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
        e = _unit(u)
        R = R @ (np.eye(3) + (np.linalg.norm(v) / np.linalg.norm(u) - 1.0) * np.outer(e, e))
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = (a + b) / 2 - R @ ((a0 + b0) / 2)
        return T


def is_link(desc: str) -> bool:
    return bool(_LINK_RE.search(desc))


def find_loops(parts, descs, wverts, lib) -> list[Loop]:
    """Every run of chain or tread links in the model, closed or not."""
    ids = [i for i, d in enumerate(descs) if is_link(d) and len(wverts[i])]
    if not ids:
        return []
    mid = {}
    for i in ids:
        v = lib.verts(parts[i].name)
        mid[i] = parts[i].M[:3, :3] @ ((v.min(0) + v.max(0)) / 2) + parts[i].M[:3, 3]
    axes = _pin_axes(parts, ids, mid)
    # a link with a hole running along its own hinge line is joined by real pins: the solver handles those
    ids = [i for i in ids if not any(k == ROUND and abs(_unit(parts[i].M[:3, :3] @ ax) @ _unit(
        parts[i].M[:3, axes[parts[i].name]])) > 0.95 for k, _, ax in ((p.kind, p.pos, p.axis) for p in lib.ports(parts[i].name)))]
    if not ids:
        return []
    d = np.array([_unit(parts[i].M[:3, axes[parts[i].name]]) for i in ids])
    c = np.array([mid[i] for i in ids])
    # links belong together when their pins are parallel, they lie in one plane and are close
    group = list(range(len(ids)))

    def find(x):
        while group[x] != x:
            group[x] = group[group[x]]
            x = group[x]
        return x

    for a in range(len(ids)):
        off = c - c[a]
        near = (np.linalg.norm(off, axis=1) < REACH_LDU) & (np.abs(d @ d[a]) > 0.97) & (np.abs(off @ d[a]) < PLANE_LDU)
        for b in np.flatnonzero(near):
            group[find(int(b))] = find(a)
    bunches: dict[int, list[int]] = {}
    for a in range(len(ids)):
        bunches.setdefault(find(a), []).append(a)

    loops: list[Loop] = []
    for members in bunches.values():
        axis = d[members[0]]
        axis = axis * (1.0 if axis[np.argmax(np.abs(axis))] > 0 else -1.0)
        plane = float(np.mean(c[members] @ axis))
        flat = c - np.outer(c @ axis - plane, axis)
        tangent = {}
        for a in members:
            M, k = parts[ids[a]].M[:3, :3], axes[parts[ids[a]].name]
            tangent[a] = _unit(M[:, 2 if k == 0 else 0])        # the in-plane direction the link runs
        nearest = []
        for a in members:
            dist = np.linalg.norm(flat[members] - flat[a], axis=1)
            dist = dist[dist > 2.0]
            if len(dist):
                nearest.append(dist.min())
        usual = float(np.median(nearest)) if nearest else 0.0
        limit = max(GAP_FACTOR * usual, usual + GAP_SPARE_LDU)
        left = set(members)
        while left:
            run = _walk(min(left), left, flat, tangent, limit)
            left -= set(run)
            link_ids = [ids[a] for a in run]
            loop = Loop(link_ids, axis)
            loop.bends = all("tread segment" in descs[i].lower() for i in link_ids)
            loop.half_width = max(float(np.ptp(wverts[i] @ axis)) / 2 for i in link_ids)
            ends = float(np.linalg.norm(flat[run[0]] - flat[run[-1]]))
            if len(run) < SHORTEST_LOOP:
                loop.reason = f"only {len(run)} link{'s' if len(run) > 1 else ''} here, too few to make a loop"
            elif ends > limit:
                loop.reason = f"it is not closed in the file: its two ends are {ends / 20:.1f} studs apart"
            else:
                loop.closed = True
                origins = np.array([parts[i].M[:3, 3] for i in link_ids])
                origins -= np.outer(origins @ axis - plane, axis)
                _lay_path(loop, flat[run], origins)
            loops.append(loop)
    return loops


def _pin_axes(parts, ids, mid) -> dict[str, int]:
    """Which of its own axes each kind of link hinges about: the one that stays the same for the most
    neighbours lying in the same plane. Straight runs cannot tell x from y, curves can."""
    c = np.array([mid[i] for i in ids])
    R = np.array([_unit_columns(parts[i].M[:3, :3]) for i in ids])
    score: dict[str, np.ndarray] = {}
    for n, i in enumerate(ids):
        off = c - c[n]
        near = np.linalg.norm(off, axis=1) < REACH_LDU
        near[n] = False
        s = score.setdefault(parts[i].name, np.zeros(3))
        for k in range(3):
            mine = R[n][:, k]
            same = (np.abs(R[near].transpose(0, 2, 1) @ mine) > 0.97).any(1)
            s[k] += int((same & (np.abs(off[near] @ mine) < PLANE_LDU)).sum())
    # ties go to x, then z: y is a link's thickness
    return {name: max((0, 2, 1), key=lambda k: s[k]) for name, s in score.items()}


def _walk(start: int, free: set, at, tangent, limit: float) -> list[int]:
    """Follow neighbours from one link, both ways, preferring the one straight ahead."""
    used = {start}

    def step(here, heading):
        best, bj = np.inf, None
        for j in free - used:
            v = at[j] - at[here]
            dist = float(np.linalg.norm(v))
            if dist > limit or dist < 1e-6:
                continue
            u = v / dist
            turn = 1.0 - float(heading @ u)
            skew = 2.0 - abs(float(u @ tangent[here])) - abs(float(u @ tangent[j]))
            cost = dist * (1.0 + turn + skew)
            if turn < 1.35 and cost < best:
                best, bj = cost, j
        return bj

    def follow(here, heading):
        path = []
        while True:
            j = step(here, heading)
            if j is None:
                return path
            used.add(j)
            path.append(j)
            heading, here = _unit(at[j] - at[here]), j

    ahead = follow(start, tangent[start])
    back = _unit(at[start] - at[ahead[0]]) if ahead else -tangent[start]
    return follow(start, back)[::-1] + [start] + ahead


def _lay_path(loop: Loop, mids: np.ndarray, origins: np.ndarray):
    """The joints between neighbouring links, and a smooth closed curve through them."""
    n = len(mids)
    steps = np.linalg.norm(np.roll(origins, -1, 0) - origins, axis=1)
    usual = float(np.median(np.linalg.norm(np.roll(mids, -1, 0) - mids, axis=1)))
    travel = np.roll(mids, -1, 0) - np.roll(mids, 1, 0)
    ahead = np.einsum("ij,ij->i", mids - origins, travel)
    if (steps > 0.55 * usual).all() and (steps < 1.6 * usual).all() and (
            (ahead > 1.0).all() or (ahead < -1.0).all()):
        joints = origins if ahead[0] > 0 else np.roll(origins, 1, 0)   # a chain: each origin is a pin
    else:
        joints = (mids + np.roll(mids, 1, 0)) / 2                      # a belt drawn in segments
    pts = []
    for k in range(n):
        p0, p1, p2, p3 = (joints[(k + o) % n] for o in (-1, 0, 1, 2))
        t01, t12, t23 = (max(float(np.linalg.norm(b - a)), 1e-3) ** 0.5 for a, b in ((p0, p1), (p1, p2), (p2, p3)))
        m1 = (p2 - p1) + t12 * ((p1 - p0) / t01 - (p2 - p0) / (t01 + t12))     # centripetal Catmull-Rom
        m2 = (p2 - p1) + t12 * ((p3 - p2) / t23 - (p3 - p1) / (t12 + t23))
        t = np.arange(SAMPLES)[:, None] / SAMPLES
        pts.append((2 * t ** 3 - 3 * t ** 2 + 1) * p1 + (t ** 3 - 2 * t ** 2 + t) * m1
                   + (-2 * t ** 3 + 3 * t ** 2) * p2 + (t ** 3 - t ** 2) * m2)
    loop.points = np.vstack(pts)
    seg = np.linalg.norm(np.roll(loop.points, -1, 0) - loop.points, axis=1)
    loop.along = np.concatenate([[0.0], np.cumsum(seg)])
    marks = [float(loop.along[k * SAMPLES]) for k in range(n)]
    loop.spans = [(marks[k], marks[(k + 1) % n] + (loop.length if k == n - 1 else 0.0)) for k in range(n)]


def find_wheels(loops, parts, descs, wverts, lib, gears, spin_axis):
    """The sprockets and gears each closed loop's path runs round."""
    cand = []
    for i, desc in enumerate(descs):
        if not len(wverts[i]):
            continue
        if i in gears and not gears[i].worm:
            cand.append((i, gears[i].center, _unit(gears[i].axis), gears[i].teeth))
        elif _SPROCKET_RE.search(desc) and not is_link(desc):
            v = lib.verts(parts[i].name)
            middle = (v.min(0) + v.max(0)) / 2
            local = next((_unit(p.axis) for p in sorted(lib.ports(parts[i].name), key=lambda p: p.kind != AXLE)
                          if p.kind in (AXLE, ROUND)                       # the hole through its middle
                          and np.linalg.norm(np.cross(p.pos - middle, _unit(p.axis))) < 3.0), None)
            if local is None:
                ax = spin_axis(lib, parts[i], wverts[i])
                local = _unit(np.linalg.solve(parts[i].M[:3, :3], ax))
            else:
                ax = _unit(parts[i].M[:3, :3] @ local)
            cand.append((i, parts[i].M[:3, :3] @ middle + parts[i].M[:3, 3], ax, _teeth(v - middle, local)))
    for loop in loops:
        if not loop.closed:
            continue
        d = loop.axis
        found = []
        for i, c, ax, teeth in cand:
            if abs(ax @ d) < 0.97:
                continue
            rel = loop.points - c
            side = abs(float(rel[0] @ d))
            if side > loop.half_width + 2.0:
                continue
            flat = rel - np.outer(rel @ d, d)
            dist = np.linalg.norm(flat, axis=1)
            k = int(np.argmin(dist))
            r = wverts[i] - c
            tip = float(np.linalg.norm(r - np.outer(r @ d, d), axis=1).max())
            if i in gears:                              # a chain rides on a gear's pitch circle
                if abs(dist[k] - gears[i].pitch_radius) > PITCH_OFF_LDU:
                    continue
            elif not (tip - TIP_INSIDE_LDU <= dist[k] <= tip + TIP_OUTSIDE_LDU):
                continue
            tangent = _unit(loop.points[(k + 1) % len(loop.points)] - loop.points[k - 1])
            misfit = side + (abs(dist[k] - gears[i].pitch_radius) if i in gears else 0.0)
            found.append((misfit, Wheel(i, teeth, float(dist[k]), c, ax, loop.points[k].copy(), tangent)))
        # a loop with sprockets runs on those: gears lying beside it are only passing
        if any(w.part not in gears for _, w in found):
            found = [f for f in found if f[1].part not in gears]
        wheels: list[Wheel] = []
        for _, w in sorted(found, key=lambda f: f[0]):        # one wheel per axle line, the best seated
            if not any(np.linalg.norm(np.cross(w.center - o.center, o.axis)) < 3.0 for o in wheels):
                wheels.append(w)
        if wheels and all(w.teeth for w in wheels):
            # a loop moves the same number of teeth past every wheel: size them by tooth count
            per_tooth = float(np.median([w.radius / w.teeth for w in wheels]))
            if not loop.bends:
                # A link also meets a whole number of teeth, so the spacing of the links says exactly how
                # far one tooth carries them. Where the file happens to lay the path round a wheel does not.
                # A gear's tooth spacing is known; a sprocket's is read off where the path runs.
                spacing = loop.length / len(loop.links)
                known = [gears[w.part].pitch_radius / w.teeth for w in wheels if w.part in gears]
                teeth = spacing / (2 * np.pi * (float(np.median(known)) if known else per_tooth))
                if round(teeth) >= 1 and abs(teeth - round(teeth)) < WHOLE_TEETH:
                    per_tooth = spacing / (2 * np.pi * round(teeth))
            for w in wheels:
                w.radius = per_tooth * w.teeth
        loop.wheels = wheels
        loop.cogs = {c[0] for c in cand}
        if not wheels:
            loop.reason = "no sprocket or gear touches it, so nothing can drive it"


def _teeth(v: np.ndarray, axis: np.ndarray) -> int:
    """How many teeth a sprocket has: the finest turn about its axis that maps its outline onto itself.
    0 if it has no such symmetry. `v` is measured from the sprocket's middle."""
    if not len(v):
        return 0
    e1 = _unit(np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0]))
    p = np.unique(np.round(np.c_[v @ e1, v @ np.cross(axis, e1)], 1), axis=0)
    r = np.hypot(p[:, 0], p[:, 1])
    outer = p[r > 0.93 * r.max()]
    some = outer[:: max(1, len(outer) // 200)]
    for n in range(40, 2, -1):
        t = 2 * np.pi / n
        q = some @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        if (((q[:, None] - outer[None]) ** 2).sum(-1).min(1) < 0.64).mean() > 0.9:
            return n
    return 0


def mount(loops, units, part_unit, joints, anchor):
    """Say which unit carries each loop, and which hinge turns each of its wheels."""
    for loop in loops:
        if not loop.closed:
            continue
        # units that are nothing but gears and sprockets are wheels, never the bearing of one
        pure = {u for u, un in enumerate(units) if un.parts and all(i in loop.cogs for i in un.parts)}
        options = []                      # (wheel, [(joint, bearing unit)])
        for w in loop.wheels:
            line = [(k, j) for k, j in enumerate(joints)
                    if not (j.ball or j.prismatic) and abs(j.axis @ w.axis) >= 0.95
                    and np.linalg.norm(np.cross(j.pivot - w.center, w.axis)) <= 4.0]
            # from the gear, through any twin gears on the same axle, to the first thing that holds them
            queue, seen, hinges = [part_unit[w.part]], {part_unit[w.part]}, []
            w.unit = queue[0]
            while queue and not hinges:
                u = queue.pop(0)
                for k, j in line:
                    if u not in (j.a, j.b):
                        continue
                    other = j.b if j.a == u else j.a
                    if other not in pure:
                        w.unit = u
                        hinges.append((k, other))
                    elif other not in seen:
                        seen.add(other)
                        queue.append(other)
                hinges = [(k, g) for k, g in hinges if w.unit in (joints[k].a, joints[k].b)]
            options.append((w, hinges))
        turning = {w.unit for w, h in options if h}
        votes: dict[int, int] = {}
        for _, hinges in options:
            for g in {g for _, g in hinges}:
                votes[g] = votes.get(g, 0) + 1
        if votes:
            loop.carrier = max(votes, key=lambda g: (g not in turning, votes[g], g == anchor, len(units[g].parts)))
        else:                              # nothing turns: the links ride on whatever holds the wheels
            held = [w.unit for w, _ in options if w.unit >= 0]
            loop.carrier = max(held, key=held.count) if held else anchor
        for w, hinges in options:
            if w.unit == loop.carrier or not hinges:
                continue
            k = next((k for k, g in hinges if g == loop.carrier), hinges[0][0])
            w.joint = k
            for h, _ in hinges:                  # the chain keeps its wheel in line: the axle cannot creep
                if joints[h].slides:
                    joints[h].slides = False
                    joints[h].label = joints[h].label.replace("slider ", "hinge ", 1)
            around = np.cross(joints[k].axis, w.contact - w.center)
            w.speed = w.radius * (1.0 if around @ w.forward >= 0 else -1.0)
        supports = {next((g for k, g in hinges if k == w.joint), w.unit) for w, hinges in options}
        loop.follows = len(loop.wheels) == 2 and len(supports) == 2 and all(w.unit >= 0 for w in loop.wheels)
        if loop.wheels and not any(w.joint >= 0 for w in loop.wheels):
            loop.reason = "its sprockets or gears are fixed in place and cannot turn"


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _unit_columns(M):
    return M / np.maximum(np.linalg.norm(M, axis=0), 1e-9)
