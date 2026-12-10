"""Shock absorbers: which parts make one up, which way it slides, how far, and where its spring sits.

A shock is two rigid sides on one line, the body and the piston, plus the springs on that line.
Parts are recognised by their library descriptions; every distance is measured from their geometry.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

LINE_LDU = 2.5            # how far off the shock's line a piece's origin may sit
MOUNT_LDU = 12.0          # same, for a body whose origin is not on the line (a shock built into a brick)
END_GAP_LDU = 10.0        # pieces of one shock may miss each other lengthways by this much
EYE_LDU = 20.0            # length of the eye on the far end of a piston
# A spring with no compressed drawing of itself gives at most this share of its length. Where the library
# draws both states, an ordinary shock spring loses about 0.4 of its length and a long damped one 0.7.
SPRING_SQUASH = 0.45
DAMPED_SQUASH = 0.7
BARE_SHARE = 0.7          # a shock with no spring drawn uses this share of the room inside it
BARE_MAX_LDU = 60.0

_PISTON_RE = re.compile(r"\b(piston|rod|gasket|bottom|bushing)\b")


@dataclass
class Spring:
    part: int
    start: float              # where it begins along the shock's axis, measured from `point`
    length: float             # as built


@dataclass
class Shock:
    body: list[int]
    piston: list[int]
    springs: list[Spring]
    point: np.ndarray         # a point on the shock's line (LDU)
    axis: np.ndarray          # along the line, from the body towards the piston's end
    inward: float             # how far it can shorten from the built pose
    outward: float            # how far it can lengthen (only a shock built compressed)
    damped: bool = False


def _plain(desc: str) -> str:
    return desc.lstrip("~=_ ").lower()


def is_shock_assembly(desc: str) -> bool:
    return _plain(desc).startswith("technic shock absorber")


def _kind(desc: str) -> str | None:
    """"spring", "body", "piston" or None for a part that is no piece of a shock."""
    low = _plain(desc)
    if "shock" not in low or "minifig" in low:
        return None
    if "spring" in low and "holder" not in low:
        return "spring"
    if low.startswith("technic shock absorber") or (low.startswith("brick") and "shock absorber" in low):
        return "piston" if _PISTON_RE.search(low) else "body"
    return None


@dataclass
class _Piece:
    ids: list[int]
    origin: np.ndarray
    axis: np.ndarray
    verts: np.ndarray

    def span(self, point, axis) -> tuple[float, float]:
        t = (self.verts - point) @ axis
        return float(t.min()), float(t.max())

    def off_line(self, point, axis) -> float:
        r = self.origin - point
        return float(np.linalg.norm(r - (r @ axis) * axis))


def _overlap(a: tuple[float, float], b: tuple[float, float]) -> float:
    return min(a[1], b[1]) - max(a[0], b[0])


def _sides(pieces: list[_Piece]) -> list[_Piece]:
    """Pieces of one side that share a line and meet (a cylinder and its cap) become one."""
    out: list[_Piece] = []
    for p in pieces:
        for q in out:
            if (abs(p.axis @ q.axis) > 0.98 and p.off_line(q.origin, q.axis) < LINE_LDU
                    and _overlap(p.span(q.origin, q.axis), q.span(q.origin, q.axis)) > -END_GAP_LDU):
                q.ids += p.ids
                q.verts = np.vstack([q.verts, p.verts])
                break
        else:
            out.append(p)
    return out


def _coil_stack(tris: np.ndarray, point: np.ndarray, axis: np.ndarray) -> float | None:
    """How long a spring would be with its coils touching: cut it along half planes through its
    axis and add up the thickness of wire each cut passes through."""
    e1 = np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    rel = tris - point
    t, x, y = rel @ axis, rel @ e1, rel @ e2
    mx, my = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    x, y = x - mx, y - my
    sums = []
    for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False) + 0.07:
        side = y * np.cos(ang) - x * np.sin(ang)
        front = x * np.cos(ang) + y * np.sin(ang)
        spans = []
        for k in np.flatnonzero((side.min(1) < 0) & (side.max(1) > 0)):
            hit = []
            for i, j in ((0, 1), (1, 2), (2, 0)):
                if side[k, i] * side[k, j] < 0:
                    f = side[k, i] / (side[k, i] - side[k, j])
                    if front[k, i] + (front[k, j] - front[k, i]) * f > 0:
                        hit.append(t[k, i] + (t[k, j] - t[k, i]) * f)
            if len(hit) == 2:
                spans.append(sorted(hit))
        spans.sort()
        total, end = 0.0, -np.inf
        for a, b in spans:
            total += max(0.0, b - max(a, end))
            end = max(end, b)
        if spans:
            sums.append(total)
    return float(np.median(sums)) if sums else None


def _drawn_length(lib, name: str) -> float | None:
    v = lib.verts(name)
    return float(np.ptp(v, axis=0).max()) if len(v) else None


def _spring_give(lib, part, spring: Spring, tris, point, axis, damped: bool) -> tuple[float, float]:
    """(how much more it can compress, how far it is already compressed from its free length)."""
    name = part.name
    desc = lib.description(name).lower()
    m = re.match(r"(.*)-f([12])\.dat$", name)
    if m:      # the library draws this spring both extended and compressed: that is its real travel
        other = f"{m.group(1)}-f{3 - int(m.group(2))}.dat"
        here, there = _drawn_length(lib, name), _drawn_length(lib, other)
        if here and there and abs(here - there) > 1.0:
            if "(compressed" in desc and there > here:
                return 0.0, there - here
            if there < here:
                return here - there, 0.0
    solid = _coil_stack(tris, point, axis)
    cap = (DAMPED_SQUASH if damped else SPRING_SQUASH) * spring.length
    if solid is None or solid > 0.9 * spring.length:      # not drawn as separate coils
        return cap, 0.0
    return min(cap, spring.length - solid), 0.0


def find_shocks(lib, parts, descs, wverts) -> list[Shock]:
    kinds = {i: k for i in range(len(parts)) if (k := _kind(descs[i])) and len(wverts[i])}
    if not kinds:
        return []
    pieces: dict[str, list[_Piece]] = {"body": [], "piston": []}
    for i, k in kinds.items():
        if k != "spring":
            M = parts[i].M
            pieces[k].append(_Piece([i], M[:3, 3].copy(), M[:3, 1] / (np.linalg.norm(M[:3, 1]) or 1.0), wverts[i]))
    bodies, pistons = _sides(pieces["body"]), _sides(pieces["piston"])
    # the best pairs first: on the line before merely near it, then the longest shared stretch
    pairs = []
    for x, p in enumerate(pistons):
        for y, b in enumerate(bodies):
            if abs(p.axis @ b.axis) < 0.98:
                continue
            off = b.off_line(p.origin, p.axis)
            shared = _overlap(b.span(p.origin, p.axis), p.span(p.origin, p.axis))
            if off < MOUNT_LDU and shared > -END_GAP_LDU:
                pairs.append((off >= LINE_LDU, -shared, x, y))
    used_p: set[int] = set()
    used_b: set[int] = set()
    shocks: list[Shock] = []
    for _, _, x, y in sorted(pairs):
        if x in used_p or y in used_b:
            continue
        used_p.add(x)
        used_b.add(y)
        p, b = pistons[x], bodies[y]
        point, axis = p.origin.copy(), p.axis.copy()
        if sum(p.span(point, axis)) < sum(b.span(point, axis)):
            axis = -axis
        damped = any("damped" in descs[i].lower() for i in b.ids + p.ids)
        shocks.append(Shock(b.ids, p.ids, [], point, axis, 0.0, 0.0, damped))
    whole = [np.vstack([wverts[i] for i in s.body + s.piston]) for s in shocks]
    for i, k in kinds.items():
        if k != "spring":
            continue
        best, bs = 0.0, None
        for s, v in zip(shocks, whole):
            mid = (wverts[i].min(0) + wverts[i].max(0)) / 2 - s.point
            if np.linalg.norm(mid - (mid @ s.axis) * s.axis) > 3.0:
                continue
            t, tw = (wverts[i] - s.point) @ s.axis, (v - s.point) @ s.axis
            shared = _overlap((t.min(), t.max()), (tw.min(), tw.max()))
            if shared > best:
                best, bs = shared, s
        if bs is not None:
            t = (wverts[i] - bs.point) @ bs.axis
            bs.springs.append(Spring(i, float(t.min()), float(np.ptp(t))))
    for s in shocks:
        mouth = max(float(((wverts[i] - s.point) @ s.axis).max()) for i in s.body)
        far = max(float(((wverts[i] - s.point) @ s.axis).max()) for i in s.piston)
        room = max(0.0, far - EYE_LDU - mouth)             # how far the piston's eye is from the body
        gives = []
        for sp in s.springs:
            tri = lib.triangles(parts[sp.part].name)
            if not len(tri):
                continue
            M = parts[sp.part].M
            gives.append(_spring_give(lib, parts[sp.part], sp, tri @ M[:3, :3].T + M[:3, 3], s.point, s.axis,
                                      s.damped))
        if not gives:
            s.inward = min(BARE_MAX_LDU, BARE_SHARE * room)
        elif any(g[1] > 0 for g in gives):                 # drawn compressed: it can only come back out
            s.outward = min(g[1] for g in gives if g[1] > 0)
        else:
            s.inward = min(min(g[0] for g in gives), room)
    return shocks
