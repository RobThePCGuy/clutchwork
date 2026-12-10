"""Air cylinders: which parts make one, how far it slides, and which valve its hoses lead to.

Everything is read from the library's descriptions, drawings and the parts' own shapes. How far a
piston slides comes from the library's retracted (-f1) and extended (-f2) drawings of the cylinder.
Only a cylinder with no such drawing falls back to a shape reading: along its axis, a barrel has a
closed floor and an open mouth, and the piston runs between them. Hoses are followed from the nipple
each end is pushed onto.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

# Hoses and hose fittings are drawn only: they flex, so they never block a moving part. A hose
# connector, nozzle or reel is an ordinary solid part.
HOSE_RE = re.compile(r"(?<![tw])hose(?![ -]?(connector|nozzle|reel))|pneumatic (tube|t-piece)", re.I)
# Air lines and hose segments also join nothing. (A whole flexible hose may still be fixed by its
# ends: some models build with them.)
LOOSE_HOSE_RE = re.compile(r"pneumatic ?(tube|t-piece|hose(?![ -]?connector))|hose.*segment", re.I)
_CYL_RE = re.compile(r"pneumatic (cylinder|pump)", re.I)
_NOT_CYL_RE = re.compile(r"bracket|sticker|spring|air ?tank|diagram", re.I)
_PISTON_RE = re.compile(r"piston|gasket", re.I)
_HAND_RE = re.compile(r"knob", re.I)
_PUMP_RE = re.compile(r"for pump|pneumatic pump", re.I)
_VALVE_RE = re.compile(r"pneumatic valve(?!.*\b(lever|cover)\b)", re.I)
_LEVER_RE = re.compile(r"pneumatic valve lever", re.I)
_JUNCTION_RE = re.compile(r"pneumatic (distribution block|t-piece|hose connector)", re.I)
_ROD_RE = re.compile(r"piston(?!.*gasket)", re.I)
_SEGMENT_RE = re.compile(r"pneumatic tube (segment|end)", re.I)

HEAD_LDU = 8.0            # how thick the seal on the inner end of a piston is
GUIDE_LDU = 4.0           # how thick the wall at the mouth of the barrel is
FLOOR_REACH_LDU = 2.5     # geometry this close to the axis can only be the floor of the barrel
MIN_STROKE_LDU = 8.0
LINE_LDU = 3.0            # parts of one cylinder sit this close to one line
JOIN_LDU = 3.0            # two pieces of one tube meet this closely
SEAT_OFF_LDU = 2.5        # how well a hose end must sit on a nipple
LEVER_TILT_RAD = 0.42


@dataclass
class Cylinder:
    body: list[int]                  # part indices of barrel, caps and base
    rod: list[int]                   # part indices of piston, rod, head and seal
    eye: np.ndarray                  # world point (LDU) on the axis at the rod's outer end
    out: np.ndarray                  # direction the rod extends
    travel: tuple[float, float]      # how far it can go from the built pose: (in, negative; out)
    pump: bool = False               # worked by the mechanism, not by the user
    name: str = ""
    joint: int = -1

    @property
    def stroke(self) -> float:
        return self.travel[1] - self.travel[0]


@dataclass
class Control:
    """One thing the user can work: a valve with the cylinders its hoses reach, or one cylinder."""
    cylinders: list[int]
    valve: int | None = None                       # part index of the valve casing
    levers: list[tuple] = field(default_factory=list)   # (part index, pivot, axis, tilt toward "out")
    name: str = ""


def _u(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _line_clusters(ids, parts, wverts):
    """Group parts whose own Y axes lie on one line and whose lengths along it overlap."""
    groups: list[dict] = []
    for i in sorted(ids, key=lambda i: -np.ptp(wverts[i], axis=0).max()):
        d, o = _u(parts[i].M[:3, 1]), parts[i].M[:3, 3]
        for g in groups:
            if abs(g["d"] @ d) < 0.98 or np.linalg.norm(np.cross(o - g["o"], g["d"])) > LINE_LDU:
                continue
            t = (wverts[i] - g["o"]) @ g["d"]
            if t.min() <= g["hi"] + 6 and t.max() >= g["lo"] - 6:
                g["ids"].append(i)
                g["lo"], g["hi"] = min(g["lo"], float(t.min())), max(g["hi"], float(t.max()))
                break
        else:
            t = (wverts[i] - o) @ d
            groups.append({"ids": [i], "o": o, "d": d, "lo": float(t.min()), "hi": float(t.max())})
    return groups


def _unnamed_halves(lib, parts, wverts, wports, air, pistons):
    """A model may carry its own drawing of a barrel or a piston, named only by a number. One on the
    same line as a named half is known by its shape: a barrel has hose nipples and surrounds the
    piston; a piston is long, thin and has a cross hole for its eye."""
    barrels, rods = [], []
    taken = set(air)
    lows = {i: wverts[i].min(0) for i in range(len(parts)) if len(wverts[i])}
    highs = {i: wverts[i].max(0) for i in lows}
    for i in air:
        d, o = _u(parts[i].M[:3, 1]), parts[i].M[:3, 3]
        ti = (wverts[i] - o) @ d
        for j in lows:
            if j in taken or np.any(lows[j] > highs[i]) or np.any(highs[j] < lows[i]):
                continue
            oj = parts[j].M[:3, 3]
            if abs(_u(parts[j].M[:3, 1]) @ d) < 0.98 or np.linalg.norm(np.cross(oj - o, d)) > LINE_LDU:
                continue
            r = wverts[j] - o
            t = r @ d
            if min(t.max(), ti.max()) - max(t.min(), ti.min()) < 20.0:
                continue
            radial = np.linalg.norm(r - np.outer(t, d), axis=1)
            if i in pistons and radial.max() > 14.0 and next(_walk(lib, parts[j].name, parts[j].M, _NIPPLE), None) is not None:
                barrels.append(j)
                taken.add(j)
            elif (i not in pistons and radial.max() < 14.5 and np.ptp(t) > 40.0
                  and any(k in ("round", "axle") and abs(ax @ d) < 0.3 for k, _, ax in wports[j])):
                rods.append(j)
                taken.add(j)
    return barrels, rods


_DRAWINGS: dict[str, list] = {}


def _part_name(lib, name: str) -> str:
    """The name a part goes by now: the library keeps old numbers as "~Moved to" redirects."""
    path = lib.find(name)
    while path:
        with path.open(encoding="utf-8", errors="replace") as f:
            moved = re.match(r"0 ~Moved to (\S+)", f.readline())
        if not moved:
            break
        name = moved.group(1).lower() + ".dat"
        path = lib.find(name)
    return re.sub(r"-f\d(?=\.dat$)", "", name)


def _pieces(lib, name, M, depth=0):
    """A drawing taken apart into the same pieces a model is (see Library.shortcut_children)."""
    kids = lib.shortcut_children(name) if depth < 6 else None
    if not kids:
        yield _part_name(lib, name), name, M
        return
    for l in kids:
        yield from _pieces(lib, l[3], M @ l[2], depth + 1)


def _drawings(lib) -> list:
    """Every cylinder and pump the library draws both retracted and extended, as the two lists of pieces."""
    key = str(lib.root)
    if key not in _DRAWINGS:
        found = []
        for path in sorted((lib.root / "parts").glob("*-f1.dat")):
            name = path.name.lower()
            other = name[:-5] + "2.dat"
            if lib.find(other) and _CYL_RE.search(lib.description(name)) and not _NOT_CYL_RE.search(lib.description(name)):
                found.append([list(_pieces(lib, n, np.eye(4))) for n in (name, other)])
        _DRAWINGS[key] = found
    return _DRAWINGS[key]


def _drawn_travel(lib, parts, wverts, body, rod, out) -> tuple[float, float] | None:
    """The travel from the built pose, from the library's two drawings of this cylinder; None if it has none.

    The barrel's largest piece must be in the drawing (caps are shared between cylinders). The piston's
    place against that piece says where along the stroke the model was built. A model built a little
    past a drawn end keeps its built pose as that end."""
    barrel = max(body, key=lambda i: np.ptp(wverts[i], axis=0).max())
    barrel_name = _part_name(lib, parts[barrel].name)
    rod_names = {i: _part_name(lib, parts[i].name) for i in rod}
    # every piece on the cylinder's line, springs included, to tell apart drawings that share their parts
    o = parts[barrel].M[:3, 3]
    here = {_part_name(lib, p.name) for p in parts if np.linalg.norm(np.cross(p.M[:3, 3] - o, out)) <= LINE_LDU
            and abs(float((p.M[:3, 3] - o) @ out)) < 400.0}
    fits = []
    for first, second in _drawings(lib):
        a = {n: M for n, _, M in first}
        b = {n: M for n, _, M in second}
        if barrel_name not in a or barrel_name not in b or not np.allclose(a[barrel_name], b[barrel_name]):
            continue
        into_barrel = np.linalg.inv(a[barrel_name])
        for i, name in rod_names.items():
            if name not in a or name not in b:
                continue
            start = (into_barrel @ a[name][:, 3])[:3]
            shift = (into_barrel @ b[name][:, 3])[:3] - start
            stroke = float(np.linalg.norm(shift))
            if stroke < MIN_STROKE_LDU:                      # this piece does not move: not the piston
                continue
            e = shift / stroke
            if _u(parts[barrel].M[:3, :3] @ e) @ out < 0.98:
                continue
            built = np.linalg.solve(parts[barrel].M[:3, :3], parts[i].M[:3, 3] - o)
            at = float((built - start) @ e)
            names = set(a) | set(b)
            score = len(names & here) - len(names - here)
            fits.append((score, (min(-at, 0.0), max(stroke - at, 0.0))))
            break
    if not fits:
        return None
    best = [t for score, t in fits if score == max(f[0] for f in fits)]
    return best[0] if np.allclose(best, best[0], atol=0.5) else None      # drawings disagree: cannot tell


def find_cylinders(lib, parts, descs, wverts, wports, notes: list[str]):
    """Return (cylinders, hand pumps as lists of part indices that stay one solid piece)."""
    air = [i for i, d in enumerate(descs)
           if _CYL_RE.search(d) and not _NOT_CYL_RE.search(d) and len(wverts[i])]
    pistons = {i for i in air if _PISTON_RE.search(descs[i])}
    barrels, own_rods = _unnamed_halves(lib, parts, wverts, wports, air, pistons)
    air += barrels + own_rods
    pistons |= set(own_rods)
    rods = _line_clusters([i for i in air if i in pistons], parts, wverts)
    bodies = _line_clusters([i for i in air if i not in pistons], parts, wverts)
    pairs = []
    for r, rod in enumerate(rods):
        for b, body in enumerate(bodies):
            d, o = body["d"], body["o"]
            if abs(rod["d"] @ d) < 0.98 or np.linalg.norm(np.cross(rod["o"] - o, d)) > LINE_LDU:
                continue
            t = np.concatenate([(wverts[i] - o) @ d for i in rod["ids"]])
            overlap = min(t.max(), body["hi"]) - max(t.min(), body["lo"])
            if overlap > 4:
                pairs.append((float(overlap), r, b))
    out: list[Cylinder] = []
    solid: list[list[int]] = []
    used_r: set[int] = set()
    used_b: set[int] = set()
    for _, r, b in sorted(pairs, reverse=True):
        if r in used_r or b in used_b:
            continue
        used_r.add(r)
        used_b.add(b)
        rod, body = rods[r]["ids"], bodies[b]["ids"]
        if not any(i in own_rods or _ROD_RE.search(descs[i]) for i in rod):   # a seal with no piston rod
            solid.append(body + rod)
            notes.append(f"an air cylinder ({parts[body[0]].name}) has no piston rod in this file")
            continue
        if any(_HAND_RE.search(descs[i]) for i in rod):
            solid.append(body + rod)
            continue
        d, o = bodies[b]["d"], bodies[b]["o"]
        tr = np.concatenate([(wverts[i] - o) @ d for i in rod])
        eyes = [pos for i in rod for k, pos, ax in wports[i] if k in ("round", "axle") and abs(ax @ d) < 0.3]
        if eyes:
            eye_t = float((eyes[0] - o) @ d)
            into = 1.0 if eye_t < (tr.min() + tr.max()) / 2 else -1.0
        else:                      # no eye drawn: it is the end that sticks out of the barrel
            into = 1.0 if bodies[b]["lo"] - tr.min() > tr.max() - bodies[b]["hi"] else -1.0
            eye_t = float(tr.min() if into > 0 else tr.max())
        u = d * into                                    # from the mouth toward the floor
        travel = _drawn_travel(lib, parts, wverts, body, rod, -u)
        # Fallback, only for a cylinder the library does not draw both ways: end stops read from the
        # shapes. It is an estimate, and has read longer than the drawings where both exist.
        vb = np.vstack([wverts[i] for i in body]) - o
        t = vb @ u
        mouth = float(t.min()) + GUIDE_LDU
        radial = np.linalg.norm(vb - np.outer(t, u), axis=1)
        floor_pts = t[(radial < FLOOR_REACH_LDU) & (t > mouth + MIN_STROKE_LDU)]
        floor = float(floor_pts.min()) if len(floor_pts) else float(t.max())
        tip = max(float(((wverts[i] - o) @ u).max()) for i in rod)
        if travel is None:
            travel = (-max(floor - tip, 0.0), max(tip - HEAD_LDU - mouth, 0.0))
        if travel[1] - travel[0] < MIN_STROKE_LDU:
            notes.append(f"an air cylinder ({parts[body[0]].name}) has no room to slide as drawn")
            solid.append(body + rod)
            continue
        out.append(Cylinder(sorted(body), sorted(rod), o + d * eye_t, -u, travel,
                            pump=any(_PUMP_RE.search(descs[i]) for i in body)))
    lone = [i for r, g in enumerate(rods) if r not in used_r for i in g["ids"]]
    if lone:
        notes.append(f"{len(lone)} piston part(s) are not inside any cylinder barrel in this file")
    return out, solid


def _walk(lib, name, M, want, depth=0):
    """Every placement of the primitives or sub-parts named in `want` inside a part."""
    for l in lib.lines(name) or []:
        if l[0] != "1":
            continue
        T = M @ l[2]
        base = l[3].rsplit("/", 1)[-1]
        if base in want:
            yield T
        elif depth < 6:
            yield from _walk(lib, l[3], T, want, depth + 1)


_NIPPLE = ("4-4con3.dat",)                       # the cone a hose is pushed onto
_END_PIECES = ("165.dat", "71533k01.dat")        # tube ends, found inside one-piece hoses


class _Sets:
    def __init__(self):
        self.p: dict = {}

    def find(self, x):
        while self.p.setdefault(x, x) != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def _hose_network(parts, descs, wverts, lib, drawing=None):
    """Join nipples that a hose runs between. Returns (sets, nipples as (part, position, direction))."""
    nipples = []
    for i, d in enumerate(descs):
        if "pneumatic" not in d.lower() or _SEGMENT_RE.search(d) or (HOSE_RE.search(d) and not _JUNCTION_RE.search(d)):
            continue
        for T in _walk(lib, parts[i].name, parts[i].M, _NIPPLE):
            nipples.append((i, T[:3, 3], _u(T[:3, 1])))
    net = _Sets()
    ends: list[tuple] = []                # (network node, origin, axis) of every tube end piece
    tips: list[tuple] = []                # (network node, point) where separate tube pieces may meet
    segments = {}
    for i, d in enumerate(descs):
        if _SEGMENT_RE.search(d):
            M = parts[i].M
            node = ("piece", i)
            length = float(np.ptp(lib.verts(parts[i].name)[:, 1])) if len(lib.verts(parts[i].name)) else 0.0
            a, run = M[:3, 3], M[:3, 1] * length
            if re.search(r"tube end", d, re.I):       # the tube runs on from the end piece's origin
                ends.append((node, a, _u(M[:3, 1])))
                tips.append((node, a))
            else:                                      # segments overlap by any amount: sample along each
                steps = max(1, int(np.ceil(np.linalg.norm(run) / 1.5)))
                tips += [(node, a + run * k / steps) for k in range(steps + 1)]
                if drawing is not None and len(lib.verts(parts[i].name)):
                    v = wverts[i] - a
                    d = _u(run)
                    radius = float(np.linalg.norm(v - np.outer(v @ d, d), axis=1).max())
                    segments[node] = (a, a + run, radius)
        elif HOSE_RE.search(d) and not _JUNCTION_RE.search(d):     # a whole hose drawn as one part
            node = ("hose", i)
            for T in _walk(lib, parts[i].name, parts[i].M, _END_PIECES):
                ends.append((node, T[:3, 3], _u(T[:3, 1])))
    # pieces of one tube meet end to end
    cells: dict = {}
    for node, p in tips:
        key = tuple(int(x) for x in np.floor(p / JOIN_LDU))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for other, q in cells.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                        if np.linalg.norm(p - q) < JOIN_LDU:
                            net.union(node, other)
        cells.setdefault(key, []).append((node, p))
    roots = {node: net.find(node) for node, *_ in ends if drawing is not None and node[0] == "piece"}
    groups = {}
    for node, segment in segments.items():
        groups.setdefault(net.find(node), {})[node[1]] = segment
    attachments = {}
    for node, o, axis in ends:
        best = None
        for k, (_, pos, out) in enumerate(nipples):
            rel = pos - o
            along = float(rel @ axis)
            off = float(np.linalg.norm(rel - along * axis))
            if off < SEAT_OFF_LDU and -4.0 <= along <= 14.0 and axis @ out < -0.85:
                if best is None or off < best[0]:
                    best = (off, k)
        if best:
            net.union(node, ("nipple", best[1]))
            if node in roots:
                attachments.setdefault(roots[node], []).append((node[1], nipples[best[1]][0], o))
    if drawing is not None:
        drawing.extend(_visual_tubes(groups, attachments))
    # a T-piece or distribution block passes air between all its openings
    for i, d in enumerate(descs):
        if not _JUNCTION_RE.search(d) or not len(wverts[i]):
            continue
        for k, (j, _, _) in enumerate(nipples):
            if j == i:
                net.union(("nipple", k), ("junction", i))
        if "block" in d.lower():                  # its openings are not drawn as nipples
            lo, hi = wverts[i].min(0) - 10, wverts[i].max(0) + 10
            for node, o, axis in ends:
                if any(np.all((p >= lo) & (p <= hi)) for p in (o, o + axis * 20)):
                    net.union(node, ("junction", i))
    return net, nipples


def _visual_tubes(groups, attachments):
    """Follow a single uninterrupted run of pieces from one seated end to the other."""
    for group, ends in attachments.items():
        if len(ends) != 2 or group not in groups:
            continue
        first, last = ends
        remaining = groups[group].copy()
        points = [first[2]]
        radius = float(np.median([r for _, _, r in remaining.values()]))
        while remaining:
            distance, part, direction = min(
                (float(np.linalg.norm(at - points[-1])), part, side)
                for part, segment in remaining.items() for side, at in enumerate(segment[:2]))
            if distance > JOIN_LDU:
                break
            next_point = remaining.pop(part)[1 - direction]
            if np.linalg.norm(next_point - points[-1]) > 0.05:
                points.append(next_point)
        if remaining or np.linalg.norm(last[2] - points[-1]) > JOIN_LDU:
            continue
        if np.linalg.norm(last[2] - points[-1]) > 0.05:
            points.append(last[2])
        else:
            points[-1] = last[2]
        if len(points) >= 2 and radius > 0.0:
            yield [first[0], *groups[group], last[0]], (first[1], last[1]), np.array(points), radius


def visual_hoses(parts, wverts, part_unit, lib):
    """Rest curves and the two moving units that hold their seated ends."""
    descriptions = [lib.description(p.name) for p in parts]
    if not any(_SEGMENT_RE.search(d) for d in descriptions):
        return []
    tubes = []
    _hose_network(parts, descriptions, wverts, lib, tubes)
    return [(segments, tuple(part_unit[i] for i in ends), points, radius)
            for segments, ends, points, radius in tubes
            if min(part_unit[i] for i in ends) >= 0 and part_unit[ends[0]] != part_unit[ends[1]]]


def tube_poses(tubes, poses):
    """Distribute each end's movement along the built route, leaving both ends exactly seated."""
    for _, units, points, _ in tubes:
        first, last = poses[units[0]], poses[units[1]]
        a = first[:, :3] @ points[0] + first[:, 3] - points[0]
        b = last[:, :3] @ points[-1] + last[:, 3] - points[-1]
        along = np.r_[0.0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
        s = (along / along[-1])[:, None]
        yield points + (1 - s) * a + s * b


def find_controls(parts, descs, wverts, wports, lib, cylinders: list[Cylinder], idle: set[int],
                  hand_pumps: list[list[int]]) -> list[Control]:
    """One control for every valve whose hoses reach cylinders, and one for every other cylinder.
    `idle` are the cylinders with nothing pinned to their piston."""
    work = [c for c, cyl in enumerate(cylinders) if not cyl.pump]
    if not work:
        return []
    net, nipples = _hose_network(parts, descs, wverts, lib)
    at: dict[int, list[int]] = {}
    for k, (i, _, _) in enumerate(nipples):
        at.setdefault(i, []).append(k)
    cyl_nets = {c: {net.find(("nipple", k)) for i in cylinders[c].body for k in at.get(i, [])} for c in work}
    valves = [i for i, d in enumerate(descs) if _VALVE_RE.search(d) and len(at.get(i, [])) == 3]
    reach: dict[int, dict[int, list[int]]] = {}              # valve -> cylinder -> outlet nipples joined
    # Which openings of a valve take air in depends on the valve's generation, so the hoses say it:
    # a line that also reaches another valve or a pump brings air in; any other line goes out.
    pumps = {i for group in hand_pumps for i in group} | {i for i, d in enumerate(descs) if _PUMP_RE.search(d)}
    pumps |= {i for cyl in cylinders if cyl.pump for i in cyl.body}
    on_line: dict = {}
    for v in valves:
        for k in at[v]:
            on_line.setdefault(net.find(("nipple", k)), set()).add(v)
    feed = {line for line, vs in on_line.items() if len(vs) > 1}
    feed |= {net.find(("nipple", k)) for i in pumps for k in at.get(i, [])}
    # a cylinder on the air supply, with nothing to push, is the model's pump
    for c in list(work):
        if c in idle and cyl_nets[c] & feed:
            cylinders[c].pump = True
            work.remove(c)
    for n, c in enumerate(work):
        cylinders[c].name = f"Cylinder {n + 1}"
    reach: dict[int, dict[int, list[int]]] = {}              # valve -> cylinder -> outlet nipples joined
    for v in valves:
        for k in at[v]:
            line = net.find(("nipple", k))
            if line in feed:
                continue
            for c in work:
                if line in cyl_nets[c]:
                    reach.setdefault(v, {}).setdefault(c, []).append(k)
    claims: dict[int, list[int]] = {}
    for v, got in reach.items():
        for c in got:
            claims.setdefault(c, []).append(v)
    controls: list[Control] = []
    taken: set[int] = set()
    for v in valves:
        mine = sorted(c for c in reach.get(v, {}) if len(claims[c]) == 1)   # two valves: cannot tell, so neither
        if not mine:
            continue
        taken.update(mine)
        controls.append(Control(mine, valve=v, levers=_levers(parts, descs, wports, nipples, v,
                                                              cylinders[mine[0]], reach[v][mine[0]])))
    for n, ctl in enumerate(controls):
        ctl.name = f"Valve {n + 1}: " + ", ".join(cylinders[c].name.lower() for c in ctl.cylinders)
    controls += [Control([c], name=cylinders[c].name) for c in work if c not in taken]
    return controls


def _levers(parts, descs, wports, nipples, valve, cyl, outlets) -> list[tuple]:
    """The lever sitting on this valve, with the axis it rocks about."""
    c = parts[valve].M[:3, 3]
    near = [(float(np.linalg.norm(parts[i].M[:3, 3] - c)), i) for i, d in enumerate(descs) if _LEVER_RE.search(d)]
    if not near or min(near)[0] > 40.0:
        return []
    i = min(near)[1]
    axles = [(pos, ax) for k, pos, ax in wports[i] if k == "axle"]
    pivot, axis = axles[0] if axles else (parts[i].M[:3, 3], _u(parts[i].M[:3, 2]))
    # tip the lever toward the outlet that feeds the closed end of the barrel; which way a real
    # valve leans is not in the file, so this only makes the two positions look different
    floor_end = cyl.eye - cyl.out * 1000.0
    ends = [(float(np.linalg.norm(pos - floor_end)), k) for k, (j, pos, _) in enumerate(nipples) if j in cyl.body]
    side = 1.0
    if ends and outlets:
        toward = nipples[outlets[0]][1] - c
        side = 1.0 if float(np.cross(axis, parts[i].M[:3, 1]) @ toward) >= 0 else -1.0
    return [(i, pivot, axis, side * LEVER_TILT_RAD)]
