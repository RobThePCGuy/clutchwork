"""Turn a flat list of LDraw parts into rigid units and joints."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from . import cancel, chains
from .ldraw import ANTI, AXLE, BALL, DUPLO_AXLE, DUPLO_ROUND, ROUND, STUD, Library, PartInst
from .rings import abutting, find_meshes, find_rings, make_drives, unpinned
from .pneumatics import HOSE_RE, LOOSE_HOSE_RE, find_controls, find_cylinders
from .shocks import find_shocks

_CONNECTOR_RE = re.compile(
    r"^~?technic (axle pin|pin|axle)(?!\s+(and|connector|joiner|extender|hole))\b", re.I)

SLIDING_AXLE_MIN_LDU = 110.0   # 6L axles and longer act as sliders as well as bearings
SLIDE_TRAVEL_LDU = 40.0        # each way
THIN_OVERLAP_LDU = 3.0         # a part must really overlap the shaft to count
WORM_RADIUS_LDU = 10.0         # pitch radius of the Technic worm
KNOB_RADIUS_LDU = 20.0         # knob wheels sit 40 apart side by side, or 20 each from where their axles cross
RIDE_LDU = 2.0                 # how close a cut-off group must be to ride on a part
TYRE_OFFSET_LDU = 12.0         # how far a tyre's middle may sit from its wheel's
TOUCH_LDU = 1.5                # isolated parts closer than this to another part are fixed to it

# Linear actuators, by the length in their library title: (how far the piston's eye stands beyond the
# front of the barrel when fully in, travel in LDU, turns of the input shaft for the whole travel).
# The first two are read from the library's own "(Contracted)" and "(Extended)" assemblies. The turns
# are not in the library or in anything LEGO publishes: they are hobbyists' hand counts (Eurobricks
# forum for 4 and 12, a TechnicBRICKs review for 8, which RobotShop gives as 26).
ACTUATORS = {4: (10.0, 60.0, 19.75), 8: (12.0, 100.0, 26.5), 12: (12.0, 160.0, 43.75)}
ACTUATOR_BASE_LDU = 20.0       # a large actuator's base is drawn from its mounting hole, this far off the barrel
_ACTUATOR_RE = re.compile(r"linear actuator\s+(\d+)\s*x", re.I)


@dataclass
class Joint:
    a: int
    b: int
    pivot: np.ndarray       # LDU
    axis: np.ndarray
    slides: bool = False
    label: str = ""
    motor: bool = False
    ball: bool = False      # turns every way about the pivot (ball and socket)
    crank: bool = False     # an engine crankshaft turning in the frame
    prismatic: bool = False # slides only (a gear rack in its guide); b moves along axis relative to a
    travel: tuple | None = None    # slide limits (LDU) of a prismatic joint or a shock absorber
    slot: np.ndarray | None = None  # a pin in a slot: the hinge may also shift this way
    swing: tuple | None = None     # turn limits (rad) of an arc of gear teeth: how far it turns against swing_base
    swing_base: int | None = None
    cardan: np.ndarray | None = None   # a wheel joint (ball with driving pins in a slotted cup): a also
                                       # turns about `axis` and b about this, so spin passes through (ball is set too)
    cylinder: int | None = None     # an air cylinder: b (the rod) slides out of a along axis, within travel
    spring: bool = False    # a shock absorber: slides along its length and rests where it was built


@dataclass
class Unit:
    parts: list[int] = field(default_factory=list)       # structural part indices
    attached: list[int] = field(default_factory=list)    # connector part indices
    mass: float = 0.0                                     # relative units
    com: np.ndarray = field(default_factory=lambda: np.zeros(3))
    inertia: np.ndarray = field(default_factory=lambda: np.eye(3))


@dataclass
class Assembly:
    parts: list[PartInst]
    units: list[Unit]
    part_unit: list[int]
    joints: list[Joint]
    anchor: int
    drive: int | None
    notes: list[str]
    gears: dict = field(default_factory=dict)
    meshes: list = field(default_factory=list)   # (part_i, part_j) pairs that mesh
    wverts: list = field(default_factory=list)
    guessed: list[int] = field(default_factory=list)   # parts attached by contact alone
    flexible: list[int] = field(default_factory=list)  # hoses and tracks, shown but not simulated
    racks: list = field(default_factory=list)   # (pinion joint, rack joint, LDU per radian, guide unit)
    surface: object = None      # part index -> its triangles in the built pose, made only when asked for
    rings: list = field(default_factory=list)   # rings.Drive: gears turning turntables and gear rings
    diffs: list = field(default_factory=list)   # Differential, one per differential housing
    snug: list = field(default_factory=list)    # unit pairs that sit inside one another without a joint
    cylinders: list = field(default_factory=list)   # air cylinders (pneumatics.Cylinder)
    controls: list = field(default_factory=list)    # what the user can work (pneumatics.Control)
    hoses: set = field(default_factory=set)         # hose parts: they block nothing
    shocks: list = field(default_factory=list)   # (slide joint, Shock)
    loops: list = field(default_factory=list)    # chain and tread loops (chains.Loop), closed or not
    shifts: list = field(default_factory=list)  # driving rings that can lock clutch gears to their shaft
    slips: list = field(default_factory=list)   # slip clutches: (hub unit, gear unit, centre, axis)
    actuators: list = field(default_factory=list)   # (screw joint, piston joint, LDU per radian, barrel unit)
    described: object = None    # part index -> its library description, lower case
    planetary_hubs: list[tuple[int, int]] = field(default_factory=list)  # input and wheel hinges
    intended_contacts: set[tuple[int, int]] = field(default_factory=set)  # parts meant to mesh or slide inside each other


class _UF:
    def __init__(self, n):
        self.p = list(range(n))
        self.apart: list[tuple[int, int]] = []     # pairs that must never end up in one rigid body

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def barred(self, a, b) -> bool:
        a, b = self.find(a), self.find(b)
        return a != b and any({self.find(x), self.find(y)} == {a, b} for x, y in self.apart)

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b and not (self.apart and self.barred(a, b)):
            self.p[b] = a
            return True
        return False


def _closest(a: np.ndarray, b: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, reach: float) -> float:
    """The smallest distance between two point samples when it is under `reach`, else infinity.
    Only points near the other part can be that close, so the rest are never compared."""
    a = a[np.all((a >= b_lo - reach) & (a <= b_hi + reach), axis=1)]
    if not len(a):
        return np.inf
    b = b[np.all((b >= a.min(0) - reach) & (b <= a.max(0) + reach), axis=1)]
    if not len(b):
        return np.inf
    d = float(np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1).min()))
    return d if d < reach else np.inf


def _world_verts(lib, p):
    v = lib.verts(p.name)
    return v @ p.M[:3, :3].T + p.M[:3, 3] if len(v) else v


_SHAFT_PRIM_RE = re.compile(r"^(?:(confric|connect|axleend)\w*|daxle)\.dat$")


_PRIM_KIND = (("axleend", "axle"), ("confric", "pin_friction"), ("connect", "pin_smooth"),
              ("daxle", DUPLO_AXLE))


def _shafts(lib: Library, part, wverts: np.ndarray, fallback: bool) -> list[tuple]:
    """Every straight shaft a part carries: (start, direction, length, kind), in world space.

    Pin and axle ends are drawn with named primitives placed along their own axis, so each end is
    read directly and tells us what it is (axle, friction pin, smooth pin). Ends of one kind on one
    line merge into one shaft. This works for any part: a plain axle, a double pin, a hub with
    axles sticking out. With `fallback`, a part with no such primitives uses its longest direction
    (kind None: the caller decides from the part's description)."""
    segs: list[tuple] = []      # (origin, dir, t0, t1, kind)
    for l in lib.lines(part.name) or []:
        base = l[3].rsplit("/", 1)[-1] if l[0] == "1" else ""
        if not _SHAFT_PRIM_RE.match(base):
            continue
        kind = next(k for pre, k in _PRIM_KIND if base.startswith(pre))
        Mw = part.M @ l[2]
        d = Mw[:3, 1] / (np.linalg.norm(Mw[:3, 1]) or 1.0)
        pv = lib.verts(l[3])
        if not len(pv):
            continue
        w = pv @ Mw[:3, :3].T + Mw[:3, 3]
        t = (w - Mw[:3, 3]) @ d
        segs.append((Mw[:3, 3].copy(), d, float(t.min()), float(t.max()), kind))
    shafts: list[list] = []
    for o, d, t0, t1, kind in segs:
        for sh in shafts:
            a0, d0, lo, hi, k0 = sh
            off = np.linalg.norm(np.cross(o - a0, d0))
            if k0 == kind and abs(d @ d0) > 0.98 and off < 2.5:
                s0 = (o - a0) @ d0
                sign = 1.0 if d @ d0 > 0 else -1.0
                e0, e1 = sorted((s0 + sign * t0, s0 + sign * t1))
                sh[2], sh[3] = min(lo, e0), max(hi, e1)
                break
        else:
            shafts.append([o, d, t0, t1, kind])
    # An axle is drawn as end caps plus plain geometry between them, and sometimes only one cap.
    # Stretch each axle along its line to the part's real extent, stopping at any pin on that line.
    for sh in shafts:
        a0, d0, lo, hi, k0 = sh
        if k0 != "axle" or not len(wverts):
            continue
        r = wverts - a0
        t = r @ d0
        near = np.linalg.norm(r - np.outer(t, d0), axis=1) < 7.0
        if not near.any():
            continue
        new_lo, new_hi = float(t[near].min()), float(t[near].max())
        for b0, e0, l2, h2, k2 in shafts:
            if k2 == "axle" or abs(e0 @ d0) < 0.98 or np.linalg.norm(np.cross(b0 - a0, d0)) > 2.5:
                continue
            s0 = (b0 - a0) @ d0
            sign = 1.0 if e0 @ d0 > 0 else -1.0
            p0, p1 = sorted((s0 + sign * l2, s0 + sign * h2))
            if p1 <= (lo + hi) / 2:
                new_lo = max(new_lo, p1)
            elif p0 >= (lo + hi) / 2:
                new_hi = min(new_hi, p0)
        sh[2], sh[3] = min(lo, new_lo) if new_lo <= lo else lo, max(hi, new_hi) if new_hi >= hi else hi
    out = [(a0 + d0 * lo, d0, hi - lo, k) for a0, d0, lo, hi, k in shafts if hi - lo > 4.0]
    if out or not fallback or not len(wverts):
        return out
    c = wverts.mean(0)
    _, _, vt = np.linalg.svd(wverts - c, full_matrices=False)
    d = vt[0]
    t = (wverts - c) @ d
    return [(c + d * t.min(), d, float(t.max() - t.min()), None)]


_SOFT_RE = re.compile(r"\b(cable|flexible segment|string|chain tread|chain link|tread segment)\b|^~?ls\d+$|lsynth", re.I)
# parts that are normally fixed to the axle running through them
_GRIPS_RE = re.compile(r"wheel|rim|gear|pulley|cam\b|propeller|rotor|disc|crank|hub|joint|connector", re.I)
_TYRE_RE = re.compile(r"^[~=_ ]*(tyre|tire)\b", re.I)
_RACK_RE = re.compile(r"\b(gear|steering) rack\b", re.I)
_ROUND_PRIM_RE = re.compile(r"^\d+-\d+(cyl|edge|ring|disc|ndis|con)")


def _spin_axis(lib: Library, part, wverts: np.ndarray) -> np.ndarray:
    """The axis a round part is drawn around: the direction most of its circles and cylinders share."""
    groups: list[list] = []
    for l in lib.lines(part.name) or []:
        if l[0] != "1" or not _ROUND_PRIM_RE.match(l[3].rsplit("/", 1)[-1]):
            continue
        d = _u(part.M[:3, :3] @ l[2][:3, 1])
        for g in groups:
            if abs(g[0] @ d) > 0.98:
                g[1] += 1
                break
        else:
            groups.append([d, 1])
    if groups:
        return max(groups, key=lambda g: g[1])[0]
    c = wverts.mean(0)
    return np.linalg.svd(wverts - c, full_matrices=False)[2][0]


def _one_line(defs) -> bool:
    a0, d0 = defs[0][0], defs[0][1]
    return all(abs(d @ d0) > 0.98 and np.linalg.norm(np.cross(a - a0, d0)) < 2.5 for a, d, *_ in defs[1:])


def _rings_axis(verts: np.ndarray, a: np.ndarray, d: np.ndarray, L: float) -> bool:
    """True if the part's geometry forms a ring around the shaft line (a hole drawn as plain mesh)."""
    if not len(verts):
        return False
    r = verts - a
    t = r @ d
    perp = r - np.outer(t, d)
    rad = np.linalg.norm(perp, axis=1)
    near = (rad < 6.5) & (t > -2) & (t < L + 2)
    if near.sum() < 8:
        return False
    if (t[near].max() - t[near].min()) < THIN_OVERLAP_LDU:
        return False
    e1 = perp[near][np.argmax(rad[near])]
    e1 = e1 / (np.linalg.norm(e1) or 1.0)
    e2 = np.cross(d, e1)
    ang = np.sort(np.arctan2(perp[near] @ e2, perp[near] @ e1))
    gaps = np.diff(np.concatenate([ang, [ang[0] + 2 * np.pi]]))
    return bool(gaps.max() < np.pi / 2)        # walls on all sides


def _classify(desc: str):
    m = _CONNECTOR_RE.match(desc.strip())
    if not m:
        return None
    kind = m.group(1).lower()
    if kind == "axle":
        return "axle"
    if kind == "axle pin":
        low = desc.lower()
        return "axle_pin_f" if ("friction" in low and "without friction" not in low) else "axle_pin"
    low = desc.lower()
    return "pin_friction" if ("friction" in low and "without friction" not in low) else "pin_smooth"


def _bond(conn_kind: str, port_kind: str, motor: bool) -> str:
    """Rigid or revolute? A pin always turns in its holes (friction only resists), and several pins
    through one mount are caught later as a rigid assembly. An axle is gripped by a cross hole and
    turns in a round hole. The axle end of an axle-pin grips; its pin end turns."""
    if motor and port_kind == AXLE:
        return "revolute"
    if conn_kind in ("pin_friction", "pin_smooth"):
        return "revolute"
    if conn_kind == "axle":
        return "rigid" if port_kind == AXLE else "revolute"
    return "rigid" if port_kind == AXLE else "revolute"       # axle pins


def build(parts: list[PartInst], lib: Library) -> Assembly:
    n = len(parts)
    descs = [lib.description(p.name) for p in parts]
    ckind = [_classify(d) for d in descs]
    motor = ["motor" in d.lower() for d in descs]
    cancel.check()
    wverts = [_world_verts(lib, p) for p in parts]
    cancel.check()
    wports = []
    for p in parts:
        R, t = p.M[:3, :3], p.M[:3, 3]
        wports.append([(pt.kind, R @ pt.pos + t, _u(R @ pt.axis)) for pt in lib.ports(p.name)])
    shaft_defs = {}
    for i in range(n):
        if len(wverts[i]):
            defs = _shafts(lib, parts[i], wverts[i], fallback=ckind[i] is not None)
            if defs:
                shaft_defs[i] = defs
    # a pin or axle part that is also a body in its own right: it has a hole, or ends pointing different ways
    hybrid = {i for i in range(n) if ckind[i] is not None and (
        (any(w in descs[i].lower() for w in ("hole", "bush")) and any(k in (ROUND, AXLE) for k, _, _ in wports[i]))
        or (i in shaft_defs and not _one_line(shaft_defs[i])))}
    structural = [i for i in range(n) if ckind[i] is None or i in hybrid]
    is_struct = set(structural)
    screws = _find_actuators(lib, parts, descs, wverts)
    for s in screws:
        motor[s.screw] = False          # the large actuator's input bush is borrowed from a motor
    shaft_kind: dict[int, str] = {}
    gears: dict[int, Gear] = {}
    free_gears: set[int] = set()    # clutch gears: they turn freely on whatever runs through them
    for i in structural:
        g = _gear_of(descs[i], parts[i])
        if g:
            gears[i] = g
            g.part = i
            holes = [(pos, ax) for k, pos, ax in wports[i] if k == AXLE]
            # a round hole through the middle (and no cross hole) also lets a gear turn freely
            peg = not holes and len(wverts[i]) > 0 and any(
                k == ROUND and np.linalg.norm(np.cross((wverts[i].min(0) + wverts[i].max(0)) / 2 - pos, _u(ax))) < 3.0
                for k, pos, ax in wports[i])
            if ("clutch" in descs[i].lower() or peg) and len(wverts[i]):
                free_gears.add(i)
                bores = [(pos, ax) for k, pos, ax in wports[i] if k == ROUND]
                g.axis = _u(bores[0][1]) if bores else _spin_axis(lib, parts[i], wverts[i])
                if bores:
                    d = g.center - bores[0][0]
                    g.center = bores[0][0] + (d @ g.axis) * g.axis
                wports[i] = [q for q in wports[i] if q[0] != AXLE]
                if not bores:               # the round bore is drawn as plain geometry
                    wports[i].append((ROUND, g.center, g.axis))
            elif holes:                     # the axle hole defines the real rotation axis
                g.axis = _u(holes[0][1])
                d = g.center - holes[0][0]
                g.center = holes[0][0] + (d @ g.axis) * g.axis   # centre on the axis
            else:
                if len(wverts[i]) > 30:
                    # axle hole drawn as plain geometry: a flat gear is thinnest along its axle
                    v = wverts[i]
                    c = v.mean(0)
                    w, vec = np.linalg.eigh(np.cov((v - c).T))
                    g.axis, g.center = _u(vec[:, 0]), c
                if "peghole" not in descs[i].lower():       # a peg hole is round: that gear turns freely
                    wports[i].append((AXLE, g.center, g.axis))
            if "crown" in descs[i].lower():
                _crown_teeth(g, wverts[i])
            elif g.bevel and not (g.double or g.knob):
                g.bevel_profile = _bevel_profile(g, wverts[i])
    pinions = _rack_pairs(parts, descs, wverts, gears)
    pinions += _worm_racks(lib, parts, descs, wverts, gears)
    toothed = find_rings(lib, parts, descs)
    ring_meshes = find_meshes(toothed, gears, wverts)
    # links of a closed loop that a wheel runs in are placed by the loop's path, not by pins or touch
    loops = chains.find_loops(parts, descs, wverts, lib)
    chains.find_wheels(loops, parts, descs, wverts, lib, gears, _spin_axis)
    linked = {i: loop for loop in loops if loop.wheels for i in loop.links}
    structural = [i for i in structural if i not in linked]
    is_struct = set(structural)
    for i in linked:
        shaft_defs.pop(i, None)
    link_holes = [(i, pos, ax) for i in linked for k, pos, ax in wports[i] if k == ROUND]
    through: list[tuple] = []                    # (loop, link, part pinned through one of its holes)
    uf = _UF(n)
    for ring in toothed:
        for i, j in abutting(ring):
            uf.union(i, j)
    diffs = _find_differentials(lib, parts, descs, wverts, wports, structural, gears)
    planetary = _planetary_hubs(lib, parts, descs, structural)
    wheel_descs = descs
    if planetary:
        # Embedded OMR shortcuts may contain the original numeric headings for their shafts.
        # Recover the joint roles only from the corresponding official library descriptions.
        wheel_descs = list(descs)
        for i in structural:
            old = parts[i].name.rsplit(" - ", 1)
            if len(old) == 2 and re.fullmatch(r"\w+", descs[i]):
                official = lib.description(old[-1])
                if "constant velocity" in official.lower():
                    wheel_descs[i] = official
    wheel_joints = _find_wheel_joints(parts, wheel_descs, wverts, wports, structural,
                                     {shaft: back for shaft, _, back, _, _ in planetary})
    # each shock absorber is two rigid sides that slide on each other; its springs hang off the body
    shocks = [s for s in find_shocks(lib, parts, descs, wverts) if all(i in is_struct for i in s.body + s.piston)]
    for s in shocks:
        for side in (s.body, s.piston):
            for i in side[1:]:
                uf.union(side[0], i)
    uf.apart = [(s.body[0], s.piston[0]) for s in shocks]
    uf.apart.extend((p.rack, p.guide) for p in pinions if p.guide is not None)
    for shaft, wheel, back, front, _ in planetary:
        uf.union(back, front)
        uf.apart.extend(((back, shaft), (back, wheel), (shaft, wheel)))
    springs = {sp.part for s in shocks for sp in s.springs}     # they change shape: nothing may hang on one
    notes: list[str] = []
    for i in structural:
        if not len(wverts[i]):
            notes.append(f"part {parts[i].name} has no geometry in the library")

    # --- air cylinders and hoses ---------------------------------------------
    hoses = {i for i in range(n) if HOSE_RE.search(descs[i])}
    unjoined = {i for i in hoses if LOOSE_HOSE_RE.search(descs[i])}      # these join nothing at all
    cylinders, hand_pumps = find_cylinders(lib, parts, descs, wverts, wports, notes)
    side_of = {i: (c, side) for c, cyl in enumerate(cylinders)
               for side, ids in enumerate((cyl.body, cyl.rod)) for i in ids}

    def apart(i, j) -> bool:
        """A piston and its own barrel: the only link between them is the slide."""
        x, y = side_of.get(i), side_of.get(j)
        return x is not None and y is not None and x[0] == y[0] and x[1] != y[1]

    # --- pins and axles ------------------------------------------------------
    connected: set[int] = set()                  # parts with any pin/axle/stud link
    revolute: list[tuple[int, int, int]] = []   # (part, part, connector)
    attach: dict[int, int] = {}                 # connector -> a part it belongs to
    shafts: dict[int, tuple] = {}               # shaft id -> (start, direction, length)
    owner: dict[int, int] = {}                   # shaft id -> connector part
    motor_cis: set[int] = set()
    used_ports: set[tuple[int, int]] = set()     # (part, port index) holes that already hold a shaft
    force_slide: set[int] = set()
    next_vid = n
    # bounding boxes, so each search only looks at parts that are actually nearby
    lows = {i: wverts[i].min(0) for i in structural if len(wverts[i])}
    highs = {i: wverts[i].max(0) for i in structural if len(wverts[i])}
    box_ids = np.array(sorted(lows), dtype=int)
    box_lo = np.array([lows[i] for i in box_ids]) if len(box_ids) else np.zeros((0, 3))
    box_hi = np.array([highs[i] for i in box_ids]) if len(box_ids) else np.zeros((0, 3))

    def overlapping(lo, hi, pad):
        """Structural parts whose bounding box comes within pad of the box lo..hi."""
        cancel.check()
        if not len(box_ids):
            return []
        m = np.all(box_lo - pad <= hi, axis=1) & np.all(box_hi + pad >= lo, axis=1)
        return [int(x) for x in box_ids[m]]

    def holders(pt, pad):
        """Structural parts whose bounding box contains the point."""
        return overlapping(pt, pt, pad)

    # --- driving rings sit on a ridged joiner or an axle; slip clutch lids close their gear ---
    carried = _ring_hosts(lib, parts, descs, wverts, wports, structural, shaft_defs)   # ring or extension -> host
    lids = {}                                                                  # lid -> its gear housing
    for i in structural:
        if "clutch lid" in descs[i].lower() and i in lows:
            for j in free_gears:
                if np.linalg.norm(parts[j].M[:3, 3] - parts[i].M[:3, 3]) < 3.0:
                    lids[i] = j
    placed = set(carried) | set(lids)       # fixed by these rules, so no other rule may attach them
    hosts = set(carried.values())
    # --- a linear actuator's barrel pieces are one body, its piston pieces another ----------
    for s in screws:
        for group in (s.body, s.piston):
            for i in group[1:]:
                uf.union(group[0], i)
        connected.update([*s.body, *s.piston, s.screw])

    # --- tyres belong to the wheel they are centred on, and to nothing else --------------
    rims = [i for i in structural if i in lows and re.search(r"\b(wheel|rim|hub)\b", descs[i], re.I)
            and not _TYRE_RE.match(descs[i])]
    shod: set[int] = set()
    for i in structural:
        if i not in lows or not _TYRE_RE.match(descs[i]):
            continue
        mid = (lows[i] + highs[i]) / 2
        gap, j = min(((float(np.linalg.norm((lows[j] + highs[j]) / 2 - mid)), j) for j in rims), default=(np.inf, -1))
        if gap < TYRE_OFFSET_LDU:
            uf.union(j, i)
            connected.update((i, j))
            shod.add(i)

    for ci in range(n):
        if ci not in shaft_defs or ci in unjoined or ci in springs:
            continue
        defs = shaft_defs[ci]
        rigid: list[int] = []
        rev: list[tuple[int, int]] = []          # (part, shaft id)
        for k, (a, d, L, pk) in enumerate(defs):
            kind = pk or ckind[ci] or "pin_smooth"
            duplo = kind == DUPLO_AXLE
            round_hole, axle_hole = (DUPLO_ROUND, DUPLO_AXLE) if duplo else (ROUND, AXLE)
            vid = ci if k == 0 else next_vid
            if k:
                next_vid += 1
            owner[vid] = ci
            shafts[vid] = (a, d, L)
            shaft_kind[vid] = kind
            far = a + d * L
            for si in overlapping(np.minimum(a, far), np.maximum(a, far), 10.0):
                if si == ci or si in shod or si in unjoined or si in springs or apart(ci, si):
                    continue
                if si in placed:
                    if carried.get(si) == ci:             # a ring mounted straight on this axle
                        rigid.append(si)
                    continue
                best = None
                hit_ports = []
                for pi, (pkind, pos, axis) in enumerate(wports[si]):
                    if pkind not in (round_hole, axle_hole) or abs(axis @ d) < 0.9:
                        continue
                    rel = pos - a
                    tt = float(rel @ d)
                    if np.linalg.norm(rel - tt * d) > 3.0 or not (-6 <= tt <= L + 6):
                        continue
                    hit_ports.append((si, pi))
                    if best is None or pkind == axle_hole:
                        best = pkind
                if best is None and not duplo and not any(k != BALL for k, _, _ in wports[si]) and _rings_axis(wverts[si], a, d, L):
                    # hole drawn as plain geometry: wheels and the like grip the axle, holders let it turn
                    grips = _GRIPS_RE.search(descs[si]) and "holder" not in descs[si].lower()
                    best = AXLE if kind.startswith("axle") and grips else ROUND
                if best is None:
                    continue
                sv = wverts[si]
                if len(sv):
                    r = sv - a
                    tv = r @ d
                    near = np.linalg.norm(r - np.outer(tv, d), axis=1) < (11.0 if duplo else 8.0)
                    if not near.any():
                        continue
                    if min(tv[near].max(), L) - max(tv[near].min(), 0.0) < THIN_OVERLAP_LDU:
                        continue
                bond = _bond("axle" if duplo else kind, AXLE if best == axle_hole else ROUND, motor[si])
                used_ports.update(hit_ports)
                if motor[si] and best == AXLE and bond == "revolute":
                    motor_cis.add(vid)
                (rigid if bond == "rigid" else rev).append(si if bond == "rigid" else (si, vid))
        if ci in is_struct:
            rigid.append(ci)                     # a connector with several ends is one rigid body
        for li, pos, axis in link_holes:         # whatever this holds is carried by the link it goes through
            for a, d, L, _ in defs:
                tt = float((pos - a) @ d)
                if abs(axis @ d) > 0.9 and np.linalg.norm(pos - a - tt * d) < 3.0 and -6 <= tt <= L + 6:
                    through.extend((linked[li], li, x) for x in rigid + [x for x, _ in rev])
                    break
        connected.update(rigid)
        connected.update(x for x, _ in rev)
        for x in rigid[1:]:
            uf.union(rigid[0], x)
        if rigid:
            if ci not in is_struct:
                attach[ci] = rigid[0]
            for x, vid in rev:
                revolute.append((x, rigid[0], vid))
        elif rev:
            if ci not in is_struct:
                attach[ci] = rev[0][0]
            for (x, vx), (y, _) in zip(rev, rev[1:]):
                revolute.append((x, y, vx))

    # --- pins drawn as plain geometry (crank pins, moulded-on pegs) ----------------------
    # A round hole that no pin or axle went into, with another part's pin-sized cylinder passing
    # through it, is a hinge on the hole's axis.
    for si in structural:
        cancel.check()
        for pi, (kind, pos, axis) in enumerate(wports[si]):
            if kind != ROUND or (si, pi) in used_ports or si in unjoined:
                continue
            sr = wverts[si] - pos
            sr = sr[(np.abs(sr) < 12.5).all(1)]                # nothing farther off can be this hole's wall
            st = sr @ axis
            wall = st[(np.abs(st) < 10.5) & (np.abs(np.linalg.norm(sr - np.outer(st, axis), axis=1) - 6.0) < 0.5)]
            if len(wall) < 4 or np.ptp(wall) < 2.0:
                continue                                       # cannot tell which way this hole runs
            for t in holders(pos, 1.0):
                if t == si or t in shod or t in unjoined or t in springs or t in placed or apart(si, t) or uf.find(t) == uf.find(si):
                    continue
                if any(k in (ROUND, AXLE) and abs(ax2 @ axis) > 0.9
                       and np.linalg.norm(np.cross(p2 - pos, axis)) < 3.0 for k, p2, ax2 in wports[t]):
                    continue                                   # it has its own hole on this line: stacked, not through
                r = wverts[t] - pos
                r = r[(np.abs(r) < 12.5).all(1)]
                tv = r @ axis
                rad = np.linalg.norm(r - np.outer(tv, axis), axis=1)
                window = np.abs(tv) < 10.5
                m = window & (rad < 6.6)
                if m.sum() < 16 or (rad[m] > 5.0).sum() < 12:
                    continue
                if (window & (rad < 4.0)).sum() > m.sum() / 2:
                    continue                                   # mostly thinner than a pin: not one
                if min(tv[m].max(), wall.max()) - max(tv[m].min(), wall.min()) < 3.0:
                    continue                                   # lies against the hole's face without going in
                skin = r[m & (rad > 3.5)] - np.outer(tv[m & (rad > 3.5)], axis)
                e1 = _u(np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0]))
                ang = np.arctan2(skin @ np.cross(axis, e1), skin @ e1)
                if len(set(((ang + np.pi) / (2 * np.pi) * 12).astype(int) % 12)) < 10:
                    continue                                   # not centred on the hole: something passing beside it
                shafts[next_vid] = (pos - axis * 10, axis, 20.0)
                shaft_kind[next_vid] = "pin_smooth"
                revolute.append((si, t, next_vid))
                connected.update((si, t))
                used_ports.add((si, pi))
                next_vid += 1
                break

    # --- engine cranks: the connecting rod's big end turns on the crankshaft ----------------
    # The two halves of the crank pin are often not drawn through the hole, so the parts' names say it.
    for si in structural:
        cancel.check()
        if "connecting rod" not in descs[si].lower():
            continue
        for pi, (kind, pos, axis) in enumerate(wports[si]):
            if kind != ROUND or (si, pi) in used_ports:
                continue
            near = [t for t in holders(pos, 2.0) if t != si and "crankshaft" in descs[t].lower()
                    and np.linalg.norm(wverts[t] - pos, axis=1).min() < 11.0]
            for t in near:
                shafts[next_vid] = (pos - axis * 10, axis, 20.0)
                shaft_kind[next_vid] = "pin_smooth"
                revolute.append((si, t, next_vid))
                connected.update((si, t))
                used_ports.add((si, pi))
                next_vid += 1

    # --- ball joints: a ball held inside another part -----------------------------------------
    ball_links: list[tuple[int, int, np.ndarray]] = []
    for si in range(n):
        for kind, pos, _axis in wports[si]:
            if kind != BALL or si in unjoined:
                continue
            for t in holders(pos, 2.0):
                if t == si or t in unjoined:
                    continue
                r = wverts[t] - pos
                dist = np.linalg.norm(r, axis=1)
                m = (dist < 13.0) & (dist > 1e-6)
                if m.sum() < 12:
                    continue
                if np.linalg.norm((r[m] / dist[m, None]).mean(0)) > 0.75:
                    continue                                   # only on one side of the ball: not holding it
                ball_links.append((si, t, pos))
                connected.update((si, t))
                break

    # --- pistons slide in their cylinders ---------------------------------------------------
    for i in structural:
        if "piston" not in descs[i].lower() or "pneumatic" in descs[i].lower() or i not in lows:
            continue
        c = (lows[i] + highs[i]) / 2
        for t in holders(c, 0.0):
            if t != i and "cylinder" in descs[t].lower():
                ax = _spin_axis(lib, parts[i], wverts[i])
                shafts[next_vid] = (c - ax * 10, ax, 20.0)
                shaft_kind[next_vid] = "pin_smooth"
                force_slide.add(next_vid)
                revolute.append((i, t, next_vid))
                connected.update((i, t))
                next_vid += 1
                break

    # --- studs into tubes ------------------------------------------------------
    studs = [(si, pos, ax) for si in structural if si not in unjoined for k, pos, ax in wports[si] if k == STUD]
    antis = [(si, pos, ax) for si in structural if si not in unjoined for k, pos, ax in wports[si] if k == ANTI]
    if studs and antis:
        sp = np.array([s[1] for s in studs])
        for ai, apos, aax in antis:
            diff = apos - sp
            axial = np.abs(diff @ _u(aax))
            lateral = np.linalg.norm(diff - np.outer(diff @ _u(aax), _u(aax)), axis=1)
            ok = np.where((axial < 3.5) & (lateral < 15.0))[0]   # farther off, it only rests on the stud tips
            for k in ok:
                si, _, sax = studs[k]
                if si != ai and sax @ aax < -0.5 and not apart(si, ai):
                    uf.union(si, ai)
                    connected.update((si, ai))

    # --- turntables: top and bottom halves turn on each other --------------------------
    tt = [i for i in structural if "turntable" in descs[i].lower()]
    # a half the model file carries under a bare number is known by its full circle of outside teeth
    tt += [i for ring in toothed if not ring.inner for i, teeth, _ in ring.parts
           if teeth.full and "turntable" not in descs[i].lower() and i in is_struct]
    turned: list[tuple[int, int]] = []                    # (part, part) of every turntable
    for x, i in enumerate(tt):
        for j in tt[x + 1:]:
            ax_i, ax_j = _u(parts[i].M[:3, 1]), _u(parts[j].M[:3, 1])
            gap = parts[j].M[:3, 3] - parts[i].M[:3, 3]
            if abs(ax_i @ ax_j) > 0.98 and np.linalg.norm(gap - (gap @ ax_i) * ax_i) < 2.5 and abs(gap @ ax_i) < 30:
                shafts[next_vid] = (parts[i].M[:3, 3] - ax_i * 10, ax_i, 20.0)
                shaft_kind[next_vid] = "pin_smooth"
                revolute.append((i, j, next_vid))
                connected.update((i, j))
                turned.append((i, j))
                next_vid += 1

    # --- universal joints: each end turns on one of the centre cross's two pins ---------
    for i in structural:
        low = descs[i].lower()
        if "universal joint" not in low or "centre" not in low or not len(wverts[i]):
            continue
        R, c = parts[i].M[:3, :3], parts[i].M[:3, 3]
        local = (wverts[i] - c) @ R
        ext = np.abs(local).max(0)
        cross = [(_u(R[:, k]), float(ext[k])) for k in np.argsort(-ext)[:2]]   # the two pin directions
        taken: set[int] = set()
        for j in structural:
            lj = descs[j].lower()
            if j == i or "universal joint" not in lj or "centre" in lj or not len(wverts[j]):
                continue
            if np.linalg.norm(wverts[j] - c, axis=1).min() > 12.0:
                continue
            score = []
            for k, (ax, e) in enumerate(cross):      # which pin's tips does this end wrap around?
                tips = np.array([c + ax * e, c - ax * e])
                score.append(max(np.linalg.norm(wverts[j] - t, axis=1).min() for t in tips))
            k = int(np.argmin(score))
            if k in taken:
                k = 1 - k
            taken.add(k)
            ax = cross[k][0]
            shafts[next_vid] = (c - ax * 10, ax, 20.0)
            shaft_kind[next_vid] = "pin_smooth"
            revolute.append((i, j, next_vid))
            connected.update((i, j))
            next_vid += 1

    # --- differentials: ring gears fixed to the casing, inner gears turning inside it ---------
    for df in diffs:
        for r in df.ring_parts:
            uf.union(df.part, r)
            connected.update((df.part, r))
        for side in (0, 1):
            g = df.side_gear[side]
            ci = _output_axle(df, side, shafts, shaft_kind, owner)
            axle = None if ci is None else ci if ci in is_struct else attach.get(ci)
            if g is None:                    # the file leaves this gear out: the axle that reaches in is the output
                g = None if axle is None or uf.find(axle) == uf.find(df.part) else axle
            elif ci is not None:             # a side gear sits on that axle, even if drawn barely onto its end
                if axle is None:
                    attach[ci] = g
                elif uf.find(axle) != uf.find(df.part):
                    uf.union(g, axle)
            df.out_part[side] = g
            if g is None:
                continue
            shafts[next_vid] = (df.point + df.axis * (df.mid - 10), df.axis, 20.0)
            shaft_kind[next_vid] = "pin_smooth"
            revolute.append((df.part, g, next_vid))
            connected.update((df.part, g))
            next_vid += 1
        for key in df.sats:
            g = gears[key]
            shafts[next_vid] = (g.center - g.axis * 10, g.axis, 20.0)
            shaft_kind[next_vid] = "pin_smooth"
            revolute.append((df.part, g.part, next_vid))
            connected.update((df.part, g.part))
            next_vid += 1

    # --- wheel joints: a driven hub turns in its bearing ----------------------------------
    for w in wheel_joints:
        connected.update((w.driver, w.cup))
        if w.bearing is not None:
            shafts[next_vid] = (w.center - w.spin * 10, w.spin, 20.0)
            shaft_kind[next_vid] = "pin_smooth"
            revolute.append((w.bearing, w.cup, next_vid))
            connected.update((w.bearing, w.cup))
            next_vid += 1
    for shaft, wheel, back, front, axis in planetary:
        connected.update((shaft, wheel, back, front))
        for i in (shaft, wheel):
            shafts[next_vid] = (parts[i].M[:3, 3] - axis * 10, axis, 20.0)
            shaft_kind[next_vid] = "pin_smooth"
            revolute.append((back, i, next_vid))
            next_vid += 1
    # --- air cylinders: one solid barrel, one solid piston, and a slide between the two ---------
    slide_of: dict[int, int] = {}                 # shaft id -> cylinder
    for c, cyl in enumerate(cylinders):
        for group in (cyl.body, cyl.rod):
            for i in group[1:]:
                uf.union(group[0], i)
            connected.update(group)
        shafts[next_vid] = (cyl.eye - cyl.out * 10, cyl.out, 20.0)
        shaft_kind[next_vid] = "pin_smooth"
        revolute.append((cyl.body[0], cyl.rod[0], next_vid))
        slide_of[next_vid] = c
        next_vid += 1
    for group in hand_pumps:                      # a hand pump has no motion of its own here
        for i in group[1:]:
            uf.union(group[0], i)
        connected.update(group)
    # --- parts pinned to a chain link and to nothing else travel with it ---------------
    if through:
        graph = _UF(n)
        for i in structural:
            graph.union(i, uf.find(i))
        for a_, b_, _ in revolute + ball_links:
            graph.union(a_, b_)
        whole: dict[int, list[int]] = {}
        for i in structural:
            whole.setdefault(graph.find(i), []).append(i)
        main = max(whole, key=lambda g: len(whole[g]))
        riders: set[int] = set()
        for loop, li, x in through:
            g = graph.find(x)
            if g != main and x not in riders:
                for i in whole.get(g, []):
                    loop.riders[i] = loop.links.index(li)
                    riders.add(i)
        if riders:
            structural = [i for i in structural if i not in riders]
            revolute = [r for r in revolute if r[0] not in riders and r[1] not in riders]
            ball_links = [b for b in ball_links if b[0] not in riders and b[1] not in riders]
            for i in riders:
                lows.pop(i, None)
                highs.pop(i, None)
            box_ids = np.array(sorted(lows), dtype=int)
            box_lo = np.array([lows[i] for i in box_ids]) if len(box_ids) else np.zeros((0, 3))
            box_hi = np.array([highs[i] for i in box_ids]) if len(box_ids) else np.zeros((0, 3))
    # --- slip clutches: the toothed housing turns on its centre, and drives it until it jams ---
    slip_parts: list[tuple[int, int]] = []       # (centre, housing)
    for i in structural:
        low = descs[i].lower()
        if not re.search(r"clutch cent(er|re)\b", low) or "with" in low:
            continue
        for j in free_gears:
            gap = parts[j].M[:3, 3] - parts[i].M[:3, 3]
            if "clutch housing" in descs[j].lower() and np.linalg.norm(gap) < 3.0:
                g = gears[j]
                shafts[next_vid] = (g.center - g.axis * 10, g.axis, 20.0)
                shaft_kind[next_vid] = "pin_smooth"
                revolute.append((j, i, next_vid))
                connected.update((i, j))
                slip_parts.append((i, j))
                next_vid += 1
                break

    # --- isolated parts ride along with what they touch -------------------------------
    # Wheels, slopes, plates and tiles with no pin, axle or stud link recognised: if one touches
    # another part it is fixed to it.
    sizes: dict[int, int] = {}
    for i in structural:
        sizes[uf.find(i)] = sizes.get(uf.find(i), 0) + 1
    soft = {i for i in structural if i in hoses or _SOFT_RE.search(descs[i])}   # they flex: never glue them to a mover
    meshed = {(m.rack, m.gear) for m in pinions}
    meshed |= {(i, m.gear) for m in ring_meshes for i, _, _ in toothed[m.ring].parts}   # never glue to its gear
    loose_racks = {m.rack for m in pinions if m.rack not in connected and sizes.get(uf.find(m.rack), 0) == 1}
    # likewise a gear ring with no pins: it runs on rollers, turned by its gear
    loose_racks |= {i for m in ring_meshes for i, _, _ in toothed[m.ring].parts if i not in connected}
    for i in structural:
        if i in soft or i in loose_racks or i in springs or i in placed:   # a rack with no pins rides in its guide: never glue it
            continue
        if i in connected or sizes.get(uf.find(i), 0) != 1 or i not in lows:
            continue
        sv_i = wverts[i][::max(1, len(wverts[i]) // 300)]
        reach = TOUCH_LDU if wports[i] else 2 * TOUCH_LDU     # a tyre sits a little off its rim
        best, bj = reach, None
        for j in overlapping(lows[i], highs[i], reach):
            if j == i or j in soft or j in springs or j in placed or uf.find(j) == uf.find(i) or (j, i) in meshed or uf.barred(i, j):
                continue
            if (i in hosts and j in free_gears) or (j in hosts and i in free_gears):
                continue                          # a ringed shaft and its clutch gears are never fixed by touch
            apart = np.maximum(0.0, np.maximum(lows[j] - highs[i], lows[i] - highs[j]))
            if apart @ apart >= best * best:                  # even their boxes are farther than the best so far
                continue
            sv_j = wverts[j][::max(1, len(wverts[j]) // 300)]
            dmin = _closest(sv_i, sv_j, lows[j], highs[j], best)
            if dmin < best:
                best, bj = dmin, j
        if bj is not None:
            uf.union(i, bj)

    # --- engine cylinders are mounted solidly, usually by slots the part drawing does not mark ---
    for i in structural:
        low = descs[i].lower()
        if "engine" not in low or "cylinder" not in low or i not in lows:
            continue
        sv_i = wverts[i][::max(1, len(wverts[i]) // 400)]
        mounts = []
        for j in overlapping(lows[i], highs[i], 1.0):
            if j == i:
                continue
            lj = descs[j].lower()
            if any(w in lj for w in ("piston", "connecting rod", "crankshaft", "bush", "cylinder")):
                continue
            sv_j = wverts[j][::max(1, len(wverts[j]) // 400)]
            if _closest(sv_i, sv_j, lows.get(j, -np.inf), highs.get(j, np.inf), 1.0) < 1.0:
                mounts.append(j)
        if mounts:
            size: dict[int, int] = {}
            for k in structural:
                size[uf.find(k)] = size.get(uf.find(k), 0) + 1
            uf.union(i, max(mounts, key=lambda j: size[uf.find(j)]))

    # --- nothing hangs in mid-air ------------------------------------------------------
    # A group with no recognised link to the main frame rides on whatever it touches most. This is a
    # guess, so the parts are remembered and reported as such.
    held = [(attach.get(x, x), y, pos) for x, y, pos in ball_links]    # a ball on a pin belongs to the pin's part
    held += [(w.driver, w.cup, w.center) for w in wheel_joints]
    held += [(s.body[0], i, s.point) for s in screws for i in (s.piston[0], s.screw)]
    loose = [i for i in structural if i not in placed]

    def ringed(i, j):                        # a ringed shaft is never fixed to a clutch gear by contact
        return any(g in free_gears and uf.find(h) in {uf.find(x) for x in hosts} for g, h in ((i, j), (j, i)))
    guessed = _ride_along(uf, loose, wverts, lambda lo, hi, pad: [x for x in overlapping(lo, hi, pad) if x not in placed],
                          lows, highs, revolute, held, soft | springs, meshed, loose_racks, ringed)
    for s in shocks:
        for sp in s.springs:
            uf.union(s.body[0], sp.part)
            connected.update((s.body[0], sp.part))
    for i, host in carried.items():          # a ring turns with its shaft (it only slides along it)
        if host in is_struct:
            uf.union(host, i)
            connected.update((host, i))
    for lid, housing in lids.items():
        uf.union(housing, lid)
        connected.update((housing, lid))

    # barrel, screw and piston move against each other only as the actuator allows, set up below
    for s in screws:
        own = {uf.find(s.body[0]), uf.find(s.screw), uf.find(s.piston[0])}
        revolute = [r for r in revolute
                    if not (uf.find(r[0]) != uf.find(r[1]) and {uf.find(r[0]), uf.find(r[1])} <= own)]

    # --- over-constrained pairs become rigid ------------------------------------
    while True:
        pairs: dict[tuple[int, int], list[int]] = {}
        for a_, b_, ci in revolute:
            ra, rb = uf.find(a_), uf.find(b_)
            if ra != rb and ci not in slide_of:       # a slide is not a pin: it locks nothing by itself
                pairs.setdefault((min(ra, rb), max(ra, rb)), []).append(ci)
        merged = False
        for (ra, rb), cs in pairs.items():
            a0, d0, _ = shafts[cs[0]]
            for c in cs[1:]:
                a1, d1, _ = shafts[c]
                off = np.linalg.norm(np.cross(a1 - a0, d0))
                if abs(d0 @ d1) < 0.95 or off > 2.0:
                    merged = uf.union(ra, rb)          # the two sides of a shock stay two bodies
                    break
            if merged:
                break
        if not merged:
            break

    other_links = {attach.get(x, x) for a_, b_, _ in ball_links for x in (a_, b_)}   # a ball on a pin: the pin's part
    other_links |= {x for w in wheel_joints for x in (w.cup, w.driver, w.bearing) if x is not None}
    other_links |= {x for s in shocks for x in s.body + s.piston}
    other_links |= {x for s in screws for x in (s.body[0], s.piston[0], s.screw)}
    other_links |= {x for c in cylinders for x in c.body + c.rod}
    _seat_bearing_bricks(uf, structural, descs, gears, revolute, shafts, other_links)

    # hoses and chain tracks are not simulated: any not fixed to something solid stays still with the frame.
    # This waits until the locked joints have merged, so the frame is the real one and not a small piece of it.
    flexible = sorted(soft)
    strays: list[int] = []          # hoses and tracks fixed to the frame for want of anything better
    if soft and len(soft) < len(structural):
        solid_sets = {uf.find(i) for i in structural if i not in soft}
        jointed = {x for a_, b_, _ in revolute + ball_links for x in (a_, b_)}
        sizes = {}
        for i in structural:
            if i not in soft:
                sizes[uf.find(i)] = sizes.get(uf.find(i), 0) + 1
        linked = _UF(n)                                  # which groups hang together through joints
        for x, y, _ in revolute + ball_links:
            linked.union(uf.find(x), uf.find(y))
        whole: dict[int, int] = {}
        for r, k in sizes.items():
            whole[linked.find(r)] = whole.get(linked.find(r), 0) + k
        main = max(whole, key=whole.get)
        shafted = {uf.find(i) for i in carried}      # a shaft with a driving ring is never the frame
        frame = max((r for r in sizes if linked.find(r) == main), key=lambda r: (r not in shafted, sizes[r]))
        for i in flexible:
            if uf.find(i) not in solid_sets and i not in jointed:
                uf.union(frame, i)
                strays.append(i)

    # --- units ----------------------------------------------------------------------
    roots: dict[int, int] = {}
    units: list[Unit] = []
    part_unit = [-1] * n
    for si in structural:
        cancel.check()
        r = uf.find(si)
        if r not in roots:
            roots[r] = len(units)
            units.append(Unit())
        u = roots[r]
        units[u].parts.append(si)
        part_unit[si] = u
    for ci, si in attach.items():
        if part_unit[si] < 0:                    # held by something that travels with a chain
            for loop in loops:
                if si in loop.riders:
                    loop.riders[ci] = loop.riders[si]
            continue
        part_unit[ci] = part_unit[si]
        units[part_unit[si]].attached.append(ci)
    for u in units:
        _mass_props(u, wverts)

    # --- joints ------------------------------------------------------------------------
    joints: list[Joint] = []
    seen: dict[tuple[int, int], int] = {}
    for a_, b_, ci in sorted(revolute, key=lambda r: r[2] in slide_of):     # cylinders after every pin
        ua, ub = part_unit[a_], part_unit[b_]
        if ci in slide_of:
            cyl = cylinders[slide_of[ci]]
            if ua == ub or (min(ua, ub), max(ua, ub)) in seen:
                notes.append(f"an air cylinder ({parts[cyl.body[0]].name}) is held solid by other joints")
                continue
            seen[(min(ua, ub), max(ua, ub))] = cyl.joint = len(joints)
            joints.append(Joint(ua, ub, cyl.eye, cyl.out, slides=True, travel=cyl.travel, cylinder=slide_of[ci]))
            continue
        if ua == ub:
            continue
        a, d, L = shafts[ci]
        slides = ci in force_slide or (shaft_kind.get(ci) == "axle" and L >= SLIDING_AXLE_MIN_LDU
                                       and not _captured(lib, parts, units, part_unit, wverts, b_, a_, a, d))
        key = (min(ua, ub), max(ua, ub))
        if key in seen:
            joints[seen[key]].slides |= bool(slides)
            joints[seen[key]].motor |= bool(ci in motor_cis)
            continue
        seen[key] = len(joints)
        joints.append(Joint(ua, ub, a + d * L / 2, d, bool(slides), motor=bool(ci in motor_cis)))
    # one ball between two units turns every way; two balls leave a hinge about the line through them
    balls: dict[tuple[int, int], list] = {}
    for a_, b_, pos in ball_links:
        ua, ub = part_unit[a_], part_unit[b_]
        if ua < 0 or ub < 0 or ua == ub:
            continue
        got = balls.setdefault((min(ua, ub), max(ua, ub)), [])
        if all(np.linalg.norm(pos - q) > 3.0 for _, _, q in got):
            got.append((ua, ub, pos))
    for key, got in balls.items():
        if key in seen:
            continue
        seen[key] = len(joints)
        ua, ub, pos = got[0]
        if len(got) == 1:
            joints.append(Joint(ua, ub, pos, np.array([1.0, 0.0, 0.0]), ball=True))
        else:
            joints.append(Joint(ua, ub, pos, _u(got[1][2] - pos)))
    joints = unpinned(toothed, ring_meshes, gears, part_unit, joints)
    hub_joints = []
    for shaft, wheel, back, _, axis in planetary:
        mounts = [next((k for k, j in enumerate(joints) if not (j.ball or j.slides or j.prismatic)
                        and {j.a, j.b} == {part_unit[back], part_unit[i]} and abs(j.axis @ axis) > 0.98), None)
                  for i in (shaft, wheel)]
        if all(k is not None for k in mounts):
            hub_joints.append(tuple(mounts))
    snug: list[tuple[int, int]] = []
    for w in wheel_joints:
        ua, ub = part_unit[w.cup], part_unit[w.driver]
        if ua < 0 or ub < 0 or ua == ub:
            continue
        joints.append(Joint(ua, ub, w.center, w.cup_axis, ball=True, cardan=w.driver_axis))
        if w.bearing is not None and part_unit[w.bearing] != ub:
            snug.append((part_unit[w.bearing], ub))
    sprung = []
    for s in shocks:
        ua, ub = part_unit[s.body[0]], part_unit[s.piston[0]]
        if ua == ub:
            continue
        mid = s.point + s.axis * float(np.mean((wverts[s.body[0]] - s.point) @ s.axis))
        joint = Joint(ua, ub, mid, s.axis, slides=True, travel=(-s.inward, s.outward), spring=True)
        key = (min(ua, ub), max(ua, ub))
        if key in seen and not joints[seen[key]].spring:
            k = seen[key]
            joints[k] = joint                   # the shock itself is how these two move
        else:
            k = seen[key] = len(joints)
            joints.append(joint)
        sprung.append((k, s))
    # re-homing below may drop duplicate joints: keep the joints themselves, find their numbers after
    sprung_j = [(joints[k], s) for k, s in sprung]
    cyl_j = [joints[c.joint] if c.joint >= 0 else None for c in cylinders]
    turning = {part_unit[i] for i, host in carried.items() if part_unit[i] >= 0}   # shafts with a driving ring
    _rehome(units, part_unit, joints, gears, free_gears, lids, _pick_anchor(units, joints, motor, soft, turning))
    at = {id(j): k for k, j in enumerate(joints)}
    sprung = [(at[id(j)], s) for j, s in sprung_j if id(j) in at]
    for c, j in zip(cylinders, cyl_j):
        c.joint = at.get(id(j), -1) if j is not None else c.joint
    intended_contacts = set()
    racks = _rack_joints(pinions, gears, units, part_unit, joints, soft, intended_contacts)
    halves = {frozenset((part_unit[i], part_unit[j])) for i, j in turned}
    turntables = {k for k, j in enumerate(joints) if frozenset((j.a, j.b)) in halves
                  and not (j.ball or j.prismatic)}
    swings = make_drives(toothed, ring_meshes, gears, units, part_unit, joints, Joint, turntables, intended_contacts)
    drives = {r[0] for r in racks}
    for df in diffs:
        _mount_differential(df, units, part_unit, joints)
        inside = {df.part, *df.ring_parts, *df.side_gear, *(gears[k].part for k in df.sats)} - {None}
        intended_contacts.update(combinations(sorted(inside), 2))
    actuators = _actuator_joints(screws, parts, part_unit, joints, notes, intended_contacts)
    for cylinder in cylinders:
        intended_contacts.update(tuple(sorted((i, j))) for i in cylinder.body for j in cylinder.rod)
    turns = {a[0] for a in actuators}
    pistons = {a[1] for a in actuators}
    slewing = {d.pinion: "turntable drive " if d.turntable else "gear ring drive " for d in swings}
    for k, j in enumerate(joints):
        kind = ("actuator drive " if k in turns else "actuator " if k in pistons
                else slewing[k] if k in slewing else "rack drive " if k in drives else "rack " if j.prismatic
                else "wheel joint " if j.cardan is not None else "ball " if j.ball
                else "cylinder " if j.cylinder is not None else "shock " if j.spring
                else "slider " if j.slides else "hinge ")
        j.label = kind + f"{_nm(parts, units, j.a)} ↔ {_nm(parts, units, j.b)}"
    for shaft, wheel in hub_joints:
        joints[shaft].label = "planetary hub input"
        joints[wheel].label = "planetary hub wheel"
    for x, df in enumerate(diffs):
        tag = f"differential {x + 1} " if len(diffs) > 1 else "differential "
        for what, k in zip(("housing", "left side", "right side"), df.mounts):
            if k is not None:
                joints[k].label = tag + what

    inner = {key for df in diffs for key in df.sats}       # tied to their housing, not meshed one by one
    cancel.check()
    meshes = _find_meshes({k: g for k, g in gears.items() if k not in inner}, part_unit)
    anchor = _pick_anchor(units, joints, motor, soft, turning)
    _mark_ground(swings, units, part_unit, joints, soft, strays, wverts, {i for pair in turned for i in pair})
    # an engine's crankshaft is a natural thing to turn
    cranks = {part_unit[i] for i in range(n) if "crankshaft" in descs[i].lower()}
    for j in joints:
        if not (j.ball or j.slides or j.prismatic) and anchor in (j.a, j.b) and (j.a in cranks or j.b in cranks):
            j.crank = True
    drive = _pick_drive(units, joints, anchor, motor)
    chains.mount(loops, units, part_unit, joints, anchor)
    for loop in loops:
        for i in (loop.links + list(loop.riders)) if loop.wheels else []:
            if part_unit[i] < 0:                 # drawn on the carrier, moved on top of that by the path
                part_unit[i] = loop.carrier
                units[loop.carrier].attached.append(i)
    idle = {c for c, cyl in enumerate(cylinders) if cyl.joint >= 0 and
            sum(joints[cyl.joint].b in (j.a, j.b) for j in joints) == 1}
    cancel.check()
    controls = find_controls(parts, descs, wverts, wports, lib, cylinders, idle, hand_pumps)
    shifts = _shifters(lib, parts, descs, wverts, part_unit, gears, free_gears, carried)
    slips = [(part_unit[h], part_unit[g], gears[g].center, gears[g].axis) for h, g in slip_parts
             if part_unit[h] != part_unit[g]]
    return Assembly(parts, units, part_unit, joints, anchor, drive, notes, gears, meshes, wverts, guessed, flexible,
                    racks, _surfaces(lib, parts), swings, diffs, snug, cylinders, controls, hoses, sprung, loops, shifts, slips,
                    actuators, lambda i: descs[i].lower(), hub_joints, intended_contacts)


# --- loose bearing bricks ------------------------------------------------------------------
_STUDDED_RE = re.compile(r"^[~=_ ]*(?:technic )?(?:brick|plate|tile|bracket)\b", re.I)
_BEARING_BRICK_RE = re.compile(r"^[~=_ ]*technic brick\b.*\b(?:holes?|open cent(?:er|re))\b", re.I)


def _seat_bearing_bricks(uf, structural, descs, gears, revolute, shaft_lines, other_links):
    """A Technic brick that a gear shaft runs through is there to hold that shaft. A file often leaves out what
    ties such bricks together (the body over a chassis), and left alone each would swing round with the shaft.
    Bricks with nothing but bearings on gear shafts are made one with the other bearings of the same shaft.
    Beams are left alone: one pivoting on a shaft may well be a lever or a boom."""
    members: dict[int, list[int]] = {}
    root_of = [-1] * len(descs)
    for i in structural:
        root_of[i] = uf.find(i)
        members.setdefault(root_of[i], []).append(i)
    turning: dict[int, list] = {}       # a shaft, and the gears it turns about
    for pair in _find_meshes(gears, root_of):
        for g in pair:
            turning.setdefault(root_of[gears[g].part], []).append(gears[g])
    shafts = set(turning)
    joined: dict[int, set[int]] = {r: set() for r in members}
    taken = {uf.find(x) for x in other_links}
    for a_, b_, ci in revolute:
        ra, rb = uf.find(a_), uf.find(b_)
        if ra != rb and ra in joined and rb in joined:
            joined[ra].add(rb)
            joined[rb].add(ra)
            a, d, _ = shaft_lines[ci]
            for r in (ra, rb):          # a hole off the gear's own line is a crank pin, not a bearing
                if r in turning and not any(abs(g.axis @ d) > 0.98 and np.linalg.norm(np.cross(g.center - a, d)) < 3.0
                                            for g in turning[r]):
                    taken.add(rb if r == ra else ra)
    bricks = {r for r, ids in members.items() if any(_BEARING_BRICK_RE.search(descs[i]) for i in ids)}
    loose = {r for r in bricks - shafts - taken if joined[r] and joined[r] <= shafts
             and all(_STUDDED_RE.search(descs[i]) for i in members[r])}
    # loose bricks that share shafts are one frame, but only if at most one fixed brick bears all those shafts:
    # between two that may move against each other, a brick is a link
    left = set(loose)
    while left:
        group, edge = set(), {min(left)}
        while edge:
            r = edge.pop()
            group.add(r)
            edge |= {o for s in joined[r] for o in joined[s] & loose} - group
        left -= group
        borne = set().union(*(joined[r] for r in group))
        firm = set().union(*(joined[s] for s in borne)) & bricks - loose - shafts
        if len(firm) > 1 or len(group) + len(firm) < 2:
            continue
        hold = min(firm) if firm else min(group)
        for r in sorted(group):
            uf.union(hold, r)


# --- gear shifting -------------------------------------------------------------------------
RING_THROW_LDU = 10.0       # a driving ring moves half a stud from the middle to either side


@dataclass
class Shift:
    """One driving ring: where it can be put along its shaft, and what each place locks together."""
    parts: list[int]                    # the ring and any extensions that slide with it
    unit: int                           # the unit of the shaft it turns with
    axis: np.ndarray
    centre: np.ndarray                  # the ring's middle in the built pose (LDU)
    offsets: dict                       # position (-1, 0, 1) -> how far along the axis from where it was built
    gears: dict                         # position -> clutch gear part it locks (neutral has none)
    built: int                          # the position it was built in
    radius: float
    catches: list = field(default_factory=list)   # (catch part, the point of it that sits on the ring)
    rotary: dict[int, np.ndarray] = field(default_factory=dict)  # catch unit -> tooth surface vertices


_RING_RE = re.compile(r"driving ring(?!.*(joiner|ridges|connector))", re.I)


def _ring_hosts(lib, parts, descs, wverts, wports, structural, shaft_defs) -> dict[int, int]:
    """For every driving ring (and ring extension), the joiner or axle it is mounted on."""
    rings, exts = [], []
    for i in structural:
        low = descs[i].lower()
        if "driving ring" in low and "joiner" not in low and "ridges" not in low and len(wverts[i]):
            (exts if "extension" in low else rings).append(i)
    out: dict[int, int] = {}
    axes = {}
    for i in rings:
        c, d = parts[i].M[:3, 3], _spin_axis(lib, parts[i], wverts[i])
        axes[i] = d
        best = None
        for j in structural:
            low = descs[j].lower()
            if j == i or "driving ring" in low and "joiner" not in low and "ridges" not in low or not len(wverts[j]):
                continue
            # a joiner by its name, or by its shape: a part with cross holes along this line
            if not ("joiner" in low or "connector" in low) and (_GEAR_RE.search(low) or not any(
                    k == AXLE and abs(ax @ d) > 0.98 and np.linalg.norm(np.cross(p - c, d)) < 3.0 for k, p, ax in wports[j])):
                continue
            r = wverts[j] - c
            t = r @ d
            mid = (wverts[j].min(0) + wverts[j].max(0)) / 2 - c
            off = np.linalg.norm(mid - (mid @ d) * d)
            if off < 3.0 and t.min() < 5.0 and t.max() > -5.0 and np.ptp(t) < 80.0:
                if best is None or abs(mid @ d) < best[0]:
                    best = (abs(mid @ d), j)
        if best is None:
            for j, defs in shaft_defs.items():
                for a, ax, length, kind in defs:
                    tt = float((c - a) @ ax)
                    if (kind == "axle" and abs(ax @ d) > 0.98 and np.linalg.norm(c - a - tt * ax) < 3.0
                            and -5.0 < tt < length + 5.0):
                        best = (0.0, j)
        if best is not None:
            out[i] = best[1]
    for i in exts:
        c = parts[i].M[:3, 3]
        near = []
        for r in [r for r in out if r in axes]:      # rings only, not extensions already placed
            gap = c - parts[r].M[:3, 3]
            along = gap @ axes[r]
            if np.linalg.norm(gap - along * axes[r]) < 3.0 and abs(along) < 60.0:
                near.append((abs(along), r))
        if near:
            out[i] = out[min(near)[1]]
    return out


def _ray_depths(tri: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """For each (x, y), the greatest height z of the triangles above it; -inf where there are none."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    det = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    ok = np.abs(det) > 1e-9
    a, b, c, det = a[ok], b[ok], c[ok], det[ok]
    out = np.full(len(pts), -np.inf)
    for n, (x, y) in enumerate(pts):
        w0 = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / det
        w1 = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / det
        w2 = 1 - w0 - w1
        m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if m.any():
            out[n] = (w0[m] * a[m, 2] + w1[m] * b[m, 2] + w2[m] * c[m, 2]).max()
    return out


def _clutch_face(tri: np.ndarray, centre: np.ndarray, toward: np.ndarray) -> bool:
    """True if the side of a gear facing `toward` has a clutch pocket: a flat floor sunk well behind
    the face, with notches round it for the ring's dogs."""
    e1 = _u(np.cross(toward, [1.0, 0.0, 0.0] if abs(toward[0]) < 0.9 else [0.0, 1.0, 0.0]))
    basis = np.array([e1, np.cross(toward, e1), toward])
    t = (tri.reshape(-1, 3) - centre) @ basis.T
    t = t.reshape(-1, 3, 3)
    t = t[(np.abs(t[:, :, :2]).min(1) < 20.0).all(1)]
    ang = np.linspace(0.013, 2 * np.pi + 0.013, 48, endpoint=False)
    rows = {r: _ray_depths(t, np.stack([r * np.cos(ang), r * np.sin(ang)], 1)) for r in (8.5, 11.0, 13.5, 14.5, 16.0)}
    floor = rows[11.0]
    mid = np.median(floor)
    if not np.isfinite(mid) or np.mean(np.abs(floor - mid) < 1.5) < 0.8:
        return False
    face = max(np.percentile(np.where(np.isfinite(v), v, -1e9), 90) for v in rows.values())
    notched = any(np.ptp(v[np.isfinite(v)]) > 2.0 for r, v in rows.items() if r in (13.5, 14.5) and np.isfinite(v).any())
    return bool(face - mid >= 5.0 and notched)


def _shifters(lib, parts, descs, wverts, part_unit, gears, free_gears, carried) -> list[Shift]:
    """Driving rings that have a clutch gear within reach on at least one side."""
    out: list[Shift] = []
    surface = _surfaces(lib, parts)
    catches = [i for i, d in enumerate(descs) if "changeover" in d.lower() and "catch" in d.lower() and len(wverts[i])]
    for i, host in carried.items():
        if "extension" in descs[i].lower() or part_unit[i] < 0:
            continue
        c, d = parts[i].M[:3, 3].copy(), _spin_axis(lib, parts[i], wverts[i])
        k = int(np.argmax(np.abs(d)))
        if d[k] < 0:
            d = -d                          # the same way round for every ring, so positions read alike
        group = [i] + [e for e, h in carried.items() if e != i and "extension" in descs[e].lower() and h == host
                       and abs((parts[e].M[:3, 3] - c) @ d) < 60.0]
        t = np.concatenate([(wverts[p] - c) @ d for p in group])
        mid = 0.0                           # the middle position, measured from where the ring was built
        if any(q.kind == AXLE for q in lib.ports(parts[host].name)) and _classify(descs[host]) is None:
            th = (wverts[host] - c) @ d
            mid = float(th.min() + th.max()) / 2
        found = {}
        for side in (-1, 1):
            end = mid + (t.max() if side > 0 else t.min())
            best = None
            for g in free_gears:
                if "clutch housing" in descs[g].lower() or part_unit[g] < 0 or part_unit[g] == part_unit[i]:
                    continue
                gear = gears[g]
                r = gear.center - c
                along = float(r @ d)
                if abs(gear.axis @ d) < 0.98 or np.linalg.norm(r - along * d) > 3.0 or (along - mid) * side <= 0:
                    continue
                tg = (wverts[g] - c) @ d
                gap = side * (float(tg.min() if side > 0 else tg.max()) - end)
                if not -8.0 <= gap < RING_THROW_LDU:
                    continue
                if (best is None or gap < best[0]) and _clutch_face(surface(g), gear.center, -side * d):
                    best = (gap, g)
            if best:
                found[side] = best[1]
        if not found:
            continue
        built = int(np.clip(round(-mid / RING_THROW_LDU), -1, 1))
        if built not in found:
            built = 0
        offsets = {p: 0.0 if p == built else mid + p * RING_THROW_LDU for p in (-1, 0, 1) if p == 0 or p in found}
        radius = float(np.linalg.norm((wverts[i] - c) - np.outer((wverts[i] - c) @ d, d), axis=1).max())
        sh = Shift(group, part_unit[i], d, c, offsets, found, built, radius)
        for q in catches:
            r = wverts[q] - c
            along = r @ d
            near = (np.linalg.norm(r - np.outer(along, d), axis=1) < radius + 2.0) & (along > t.min() - 2) & (along < t.max() + 2)
            if near.any():
                tip = wverts[q][near].mean(0)
                if "rotary" in descs[q].lower():
                    # The cam presents a different part of its surface as it rotates, and can
                    # shift the ring even when its own shaft is parallel to the ring's shaft.
                    sh.rotary.setdefault(part_unit[q], np.unique(wverts[q], axis=0))
                    close = along[np.linalg.norm(r - np.outer(along, d), axis=1) < radius + 2.0]
                    tip += d * ((close.min() + close.max()) / 2 - (tip - c) @ d)
                sh.catches.append((q, tip))
        out.append(sh)
    return sorted(out, key=lambda s: tuple(np.round(s.centre, 0)))


def _rehome(units, part_unit, joints, gears, free_gears, lids, anchor):
    """A gear turning freely on a shaft really turns about a line fixed in whatever bears that shaft.
    Join it to the bearing, so its angle is measured the same way as the angle of every gear it meshes."""
    free_units = {part_unit[g] for g in free_gears                      # not one that is fixed to other things
                  if all(p in free_gears or p in lids for p in units[part_unit[g]].parts)}
    for g in sorted(free_gears):
        G = part_unit[g]
        gear = gears[g]
        if G not in free_units:
            continue

        def on_line(j):
            cancel.check()
            r = j.pivot - gear.center
            return (not (j.ball or j.prismatic) and abs(j.axis @ gear.axis) > 0.98
                    and np.linalg.norm(r - (r @ gear.axis) * gear.axis) < 3.0)

        line = [j for j in joints if on_line(j)]
        bearings = {id(j) for j in line}
        dist = {anchor: 0}                  # how far each unit is from the frame without this shaft's bearings
        queue = [anchor]
        for u in queue:
            for j in joints:
                if id(j) not in bearings and u in (j.a, j.b):
                    v = j.b if j.a == u else j.a
                    if v not in dist:
                        dist[v] = dist[u] + 1
                        queue.append(v)

        def rank(u):
            return (u != anchor, dist.get(u, 1 << 30), -len(units[u].parts))

        for j in [j for j in line if G in (j.a, j.b)]:
            A = j.b if j.a == G else j.a
            if A == anchor:
                continue
            others = [q.b if q.a == A else q.a for q in line if A in (q.a, q.b)]
            others = [B for B in others if B != G and B not in free_units]
            if not others:
                continue
            B = min(others, key=rank)
            if rank(B) < rank(A):
                if j.a == A:
                    j.a = B
                else:
                    j.b = B
        seen = set()
        for j in [j for j in line if G in (j.a, j.b)]:
            key = (min(j.a, j.b), max(j.a, j.b))
            if key in seen:
                del joints[next(n for n, q in enumerate(joints) if q is j)]
            seen.add(key)


@dataclass
class _Screw:
    body: list              # part indices: the barrel first, then its base or cap
    piston: list
    screw: int              # the part the input shaft turns
    point: np.ndarray       # on the barrel's centre line
    axis: np.ndarray        # along the barrel, towards the piston
    out: float              # how far the piston stands out as built, LDU from fully in
    stroke: float
    turns: float


def _title(lib: Library, name: str, desc: str) -> str:
    """A part's description. A model's own copy of a library part is sometimes titled with nothing but
    its number: the library's part of that number then says what it is."""
    t = desc.strip().lower()
    if re.fullmatch(r"u?\d+[a-z]?(c\d+)?", t) and name.endswith(t + ".dat") and name != t + ".dat":
        return lib.description(t + ".dat") or desc
    return desc


def _find_actuators(lib, parts, descs, wverts) -> list[_Screw]:
    """Every linear actuator: a barrel, with its piston and input screw on the same centre line."""
    titles = [_title(lib, p.name, descs[i]).lower() for i, p in enumerate(parts)]
    ours = [i for i, t in enumerate(titles) if len(wverts[i]) and ("linear actuator" in t or "axle bush" in t)]
    barrels = [i for i in ours if _ACTUATOR_RE.search(titles[i]) and re.search(r"\bbody\b(?! assembly)", titles[i])]
    out = []
    taken: set[int] = set()
    for b in barrels:
        size = int(_ACTUATOR_RE.search(titles[b]).group(1))
        if size not in ACTUATORS:
            continue
        closed, stroke, turns = ACTUATORS[size]
        c, d = parts[b].M[:3, 3], _u(parts[b].M[:3, 2])
        along = (wverts[b] - c) @ d
        back, front = float(along.min()), float(along.max())

        def on_line(i, offsets=(0.0,)):
            """How far along the barrel part i sits, if it is on its centre line and points along it."""
            cancel.check()
            if abs(_u(parts[i].M[:3, 2]) @ d) < 0.98:
                return None
            for dy in offsets:
                r = parts[i].M[:3, 3] + parts[i].M[:3, :3] @ np.array([0.0, -dy, 0.0]) - c
                if np.linalg.norm(r - (r @ d) * d) < 3.0:
                    return float(r @ d)
            return None

        body, piston, screw = [b], [], []
        for i in ours:
            if i == b or i in taken:
                continue
            t = on_line(i, (0.0, ACTUATOR_BASE_LDU) if re.search(r"\bbase\b", titles[i]) else (0.0,))
            if t is None:
                continue
            if re.search(r"\bpiston\b", titles[i]):
                if front - 40 <= t <= front + closed + stroke + 30:
                    piston.append((t, i))
            elif "axle bush" in titles[i] or "axle actuator" in titles[i]:
                if back - 80 <= t <= front:
                    screw.append((abs(t - back), i))
            elif re.search(r"\b(base|cap)\b", titles[i]) and back - 80 <= t <= front + 20:
                body.append(i)
        if not screw:   # some models leave the input bush out: whatever grips the axle going in is the input
            for i, p in enumerate(parts):
                if i in ours or i in taken or not len(wverts[i]):
                    continue
                for port in lib.ports(p.name):
                    if port.kind != AXLE:
                        continue
                    r = p.M[:3, :3] @ port.pos + p.M[:3, 3] - c
                    t = float(r @ d)
                    if (back - 80 <= t <= back and abs(_u(p.M[:3, :3] @ port.axis) @ d) > 0.98
                            and np.linalg.norm(r - t * d) < 3.0):
                        screw.append((back - t, i))
        if not piston or not screw:
            continue
        piston.sort(reverse=True)               # the part with the eye stands farthest out
        s = min(screw)[1]
        built = float(np.clip(piston[0][0] - front - closed, 0.0, stroke))
        out.append(_Screw(body, [i for _, i in piston], s, c.copy(), d, built, stroke, turns))
        taken.update([*body, *(i for _, i in piston), s])
    return out


def _actuator_joints(screws, parts, part_unit, joints, notes, intended_contacts) -> list[tuple]:
    """The screw turns in the barrel, the piston slides along it, and a thread ties the two together."""
    out: list[tuple] = []
    for s in screws:
        B, S, P = part_unit[s.body[0]], part_unit[s.screw], part_unit[s.piston[0]]
        if B in (S, P) or S == P:
            notes.append(f"the linear actuator {parts[s.body[0]].name.replace('.dat', '')} is locked solid by the "
                         "parts joined to it")
            continue

        def put(a, b, joint):
            have = [m for m, j in enumerate(joints) if {j.a, j.b} == {a, b}]
            if not have:
                joints.append(joint)
                return len(joints) - 1
            if not (joint.prismatic and joints[have[0]].prismatic):    # two actuators side by side share one
                joints[have[0]] = joint
            return have[0]

        k = put(B, S, Joint(B, S, s.point.copy(), s.axis))
        m = put(B, P, Joint(B, P, s.point.copy(), s.axis, prismatic=True, travel=(-s.out, s.stroke - s.out)))
        # a right-hand thread: turning the input forwards about the piston's direction draws the piston in
        per_rad = -s.stroke / (s.turns * 2 * np.pi) * float(np.sign(s.axis @ joints[m].axis))
        if joints[m].a != B:
            per_rad = -per_rad
        out.append((k, m, per_rad, B))
        intended_contacts.update(tuple(sorted((i, j))) for i in s.body for j in [s.screw, *s.piston])
        intended_contacts.update(tuple(sorted((s.screw, i))) for i in s.piston)
    return out


def _surfaces(lib, parts):
    def of(i: int) -> np.ndarray:
        t = lib.triangles(parts[i].name)
        return t @ parts[i].M[:3, :3].T + parts[i].M[:3, 3] if len(t) else t
    return of


@dataclass
class _Pinion:
    rack: int               # part indices
    gear: int
    along: np.ndarray       # direction the rack runs
    toward: np.ndarray      # from the gear's centre to the teeth
    lo: float               # where the teeth start and end along the rack, measured from the gear
    hi: float
    lead: float = 0.0       # a worm advances one rack tooth per turn instead of rolling on its pitch circle
    guide: int | None = None


def _worm_racks(lib, parts, descs, wverts, gears) -> list[_Pinion]:
    """Find a worm above a line of actual LDraw rack teeth. The worm's outer radius depends on its shape."""
    worms = [g for g in gears.values() if g.worm and len(wverts[g.part])]
    out = []
    if not worms:
        return out
    tooth = lib.verts("toothr.dat")
    for i, part in enumerate(parts):
        if not _RACK_RE.search(descs[i]) or "housing" in descs[i].lower():
            continue
        shapes = [part.M @ line[2] for line in lib.lines(part.name) or []
                  if line[0] == "1" and line[3].rsplit("/", 1)[-1] == "toothr.dat"]
        if len(shapes) < 3 or not len(tooth):
            continue
        centres = np.array([T[:3, 3] for T in shapes])
        along = _u(centres[-1] - centres[0])
        normal = _u(shapes[0][:3, 1])
        if abs(along @ normal) > 0.05:
            continue
        depths = tooth @ shapes[0][:3, :3].T @ normal
        centres += float(depths.max()) * normal
        spread = np.sort(centres @ along)
        gaps = np.diff(spread)
        lead = float(np.median(gaps))
        if lead <= 0 or not np.allclose(gaps, lead, atol=0.2):
            continue
        for g in worms:
            if abs(g.axis @ along) < 0.98:
                continue
            rel = centres - g.center
            axial = rel @ along
            rim = wverts[g.part] - g.center
            z = rim @ g.axis
            radius = float(np.linalg.norm(rim - np.outer(z, g.axis), axis=1).max())
            face = float(-rel[0] @ normal)
            sideways = float(abs(rel[0] @ np.cross(along, normal)))
            if (sideways <= 3.0 and radius - 6.0 <= face <= radius + 0.5
                    and axial.min() <= z.max() and axial.max() >= z.min()):
                seat = descs[i].lower() + " housing"
                guides = [j for j, d in enumerate(descs) if d.lower() == seat and len(wverts[j])
                          and np.all(wverts[i].min(0) <= wverts[j].max(0))
                          and np.all(wverts[j].min(0) <= wverts[i].max(0))
                          and abs(_u(parts[j].M[:3, :3] @ (part.M[:3, :3].T @ along)) @ along) > 0.98
                          and abs(float((parts[j].M[:3, 3] - part.M[:3, 3]) @ np.cross(along, normal))) < 3.0]
                guide = guides[0] if len(guides) == 1 else None
                out.append(_Pinion(i, g.part, along, -normal, float(axial.min()), float(axial.max()), lead, guide))
    return out


def _rack_pairs(parts, descs, wverts, gears) -> list[_Pinion]:
    """Every gear whose pitch circle touches the teeth of a rack."""
    out = []
    for i, desc in enumerate(descs):
        if not _RACK_RE.search(desc) or "housing" in desc.lower() or not len(wverts[i]):
            continue
        M, c0 = parts[i].M[:3, :3], parts[i].M[:3, 3]
        cols = M / np.maximum(np.linalg.norm(M, axis=0), 1e-9)
        along = cols[:, int(np.argmax(np.ptp((wverts[i] - c0) @ cols, axis=0)))]
        mid = (wverts[i].min(0) + wverts[i].max(0)) / 2
        for g_i, g in gears.items():
            if g.worm or g.knob or abs(g.axis @ along) > 0.15:
                continue
            r = g.pitch_radius
            n = _u(np.cross(g.axis, along))
            if (mid - g.center) @ n < 0:
                n = -n
            if abs((mid - g.center) @ g.axis) > 12.0:
                continue                               # beside the rack, not over it
            rel = wverts[i] - g.center
            slab = np.abs(rel @ g.axis) < 10.5         # teeth are drawn with corners only at their edges
            window = slab & (np.abs(rel @ along) < r + 3.0)
            if window.sum() < 3:
                continue
            tip = float((rel[window] @ n).min())
            if not (r - 6.0 <= tip <= r + 3.0):
                continue
            teeth = rel[slab & (rel @ n <= tip + 3.0)] @ along
            out.append(_Pinion(i, g_i, along, n, float(teeth.min()), float(teeth.max())))
    return out


def _rack_joints(pinions, gears, units, part_unit, joints, soft, intended_contacts) -> list[tuple]:
    """Tie each pinion's turning to its rack's sliding, both measured against the unit that holds
    the pinion's axle. Adds the rack's sliding joint, and lets pins that drive swinging arms shift
    sideways the way they do in a steering rack's slots."""
    out: list[tuple] = []
    for p in pinions:
        R, P = part_unit[p.rack], part_unit[p.gear]
        if R < 0 or P < 0 or R == P:
            continue
        axle = gears[p.gear].axis
        bearings = [(k, j.b if j.a == P else j.a) for k, j in enumerate(joints)
                    if not (j.ball or j.prismatic) and P in (j.a, j.b) and R not in (j.a, j.b)
                    and abs(j.axis @ axle) > 0.95]
        fits = []                       # bearings whose unit leaves the rack free to run along its length
        for k, G in sorted(bearings, key=lambda b: -sum(i not in soft for i in units[b[1]].parts)):  # hoses weigh nothing
            if p.guide is not None and G != part_unit[p.guide]:
                continue
            have = [m for m, j in enumerate(joints) if {j.a, j.b} == {R, G}]
            if not have or (p.guide is not None and len(have) == 1) or ((joints[have[0]].prismatic or joints[have[0]].slides)
                            and abs(joints[have[0]].axis @ p.along) > 0.95):
                fits.append((k, G, have))
        if not fits:
            continue
        k, G, have = fits[0]
        joints[k].slides = False        # a pinion stays on its rack: its axle turns without creeping
        if have and p.guide is not None:
            # The matching housing guides the rack along its length. A hinge inferred between them
            # from a coincident transverse hole would prevent this motion.
            m = have[0]
            travel = (min(-p.hi, 0.0), max(-p.lo, 0.0))
            joints[m] = Joint(G, R, joints[m].pivot, p.along, prismatic=True, travel=travel)
        elif have:
            m = have[0]
        else:
            m = len(joints)
            travel = (min(-p.hi, 0.0), max(-p.lo, 0.0))     # the pinion stays on the teeth
            joints.append(Joint(G, R, gears[p.gear].center + p.toward * gears[p.gear].pitch_radius,
                                p.along, prismatic=True, travel=travel))
        per_rad = (-p.lead / (2 * np.pi) * float(joints[k].axis @ joints[m].axis) if p.lead else
                   gears[p.gear].pitch_radius * float(np.cross(joints[k].axis, p.toward) @ joints[m].axis))
        if abs(per_rad) < 1.0:
            continue
        intended_contacts.add(tuple(sorted((p.rack, gears[p.gear].part))))
        if not any(o[0] == k and o[1] == m for o in out):
            out.append((k, m, per_rad, G))
    for k, m, _, G in out:
        R = joints[m].b if joints[m].a == G else joints[m].a
        along = joints[m].axis
        for h in joints:
            if h.ball or h.slides or h.prismatic or R not in (h.a, h.b) or abs(h.axis @ along) > 0.5:
                continue
            X = h.b if h.a == R else h.a
            if any({o.a, o.b} == {X, G} and not (o.ball or o.slides or o.prismatic) and abs(o.axis @ h.axis) > 0.95
                   for o in joints):
                h.slot = _u(np.cross(h.axis, along))      # an arm swings while the rack runs straight
    return out


@dataclass
class Gear:
    teeth: int
    bevel: bool
    double: bool
    center: np.ndarray
    axis: np.ndarray
    worm: bool = False
    knob: bool = False      # a knob wheel: a few rounded lobes that interlock only with another knob wheel
    face: np.ndarray | None = None    # crown gears: the way the teeth stand out along the axle
    tip: float = 0.0                  # crown gears: how far the teeth reach that way from the centre
    part: int = -1          # the part carrying these teeth (one part can carry two rings)
    bevel_profile: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def pitch_radius(self) -> float:      # LDU; 1 tooth = 0.5 mm of pitch radius
        return KNOB_RADIUS_LDU if self.knob else self.teeth * 1.25


_GEAR_RE = re.compile(r"technic gear (\d+) tooth", re.I)
_KNOB_RE = re.compile(r"technic gear\s+(\d+)\s+knob", re.I)


def _gear_of(desc: str, part) -> Gear | None:
    low = desc.lower()
    if low.startswith("technic worm gear"):      # one thread: each turn moves the other gear by one tooth
        R, t = part.M[:3, :3], part.M[:3, 3]
        return Gear(1, False, False, t.copy(), _u(R[:, 2]), worm=True)
    m = _KNOB_RE.search(desc)
    if m:                    # engages side by side or at right angles; drawn around its own Z axis
        R, t = part.M[:3, :3], part.M[:3, 3]
        return Gear(int(m.group(1)), True, True, t.copy(), _u(R[:, 2]), knob=True)
    m = _GEAR_RE.search(desc)
    if not m or "worm" in low or "knob" in low or "rack" in low or re.search(r"clutch (cent(er|re)|lid)\b(?!.*with)", low):
        return None
    R, t = part.M[:3, :3], part.M[:3, 3]
    return Gear(int(m.group(1)), "bevel" in low, "double bevel" in low, t.copy(), _u(R[:, 1]))


def _crown_teeth(g: Gear, v: np.ndarray):
    """A crown gear's teeth stand out from one face of its disc: find which way, and how far."""
    rel = v - g.center
    h = rel @ g.axis
    r = np.linalg.norm(rel - np.outer(h, g.axis), axis=1) / g.pitch_radius
    rim, web = h[(r > 0.85) & (r < 1.15)], h[(r > 0.5) & (r < 0.75)]
    if len(rim) and len(web):
        s = 1.0 if rim.min() + rim.max() > web.min() + web.max() else -1.0
        g.face, g.tip = s * g.axis, float((s * rim).max())


def _bevel_profile(gear: Gear, verts: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The radius of the tooth rim at each axial slice of a single bevel gear's conical face."""
    rel = verts - gear.center
    axial = rel @ gear.axis
    radius = np.linalg.norm(rel - np.outer(axial, gear.axis), axis=1)
    rim = radius >= 0.75 * gear.pitch_radius
    slices, bins = np.unique(np.round(axial[rim], 2), return_inverse=True)
    if len(slices) < 2:
        return None
    outer = np.zeros(len(slices))
    np.maximum.at(outer, bins, radius[rim])
    if np.ptp(outer) < 1.0:
        return None
    return slices, outer


def _crown_meets(crown: Gear, gear: Gear) -> bool:
    """A gear lying across a crown meshes when their axles cross, its pitch line dips into the
    crown's teeth, and it sits over the toothed ring."""
    hit = _line_gap(crown.center, crown.axis, gear.center, gear.axis)
    if not hit or hit[2] > 3.0:
        return False
    on_crown, on_gear, _ = hit
    out = np.linalg.norm(gear.center - on_gear)
    radius = gear.pitch_radius
    if gear.bevel and not gear.double:
        if gear.bevel_profile is None:
            return False
        slices, outer = gear.bevel_profile
        # Sample the face where the crown's pitch circle crosses the pinion's axle.
        signed = float((gear.center - on_gear) @ gear.axis)
        at = float(np.copysign(crown.pitch_radius, signed)) - signed
        if not slices[0] <= at <= slices[-1]:
            return False
        radius = float(np.interp(at, slices, outer))
    above = (on_crown - crown.center) @ crown.face - radius - crown.tip
    return bool(-8.5 <= above <= 0.5 and abs(out - crown.pitch_radius) < 6.0)


# --- wheel joints -------------------------------------------------------------------------
HUB_REACH_LDU = 45.0       # how far outboard of the joint's middle a driven wheel hub may start
HUB_OFF_LDU = 9.0          # how far off the hub's own line a shaft end may be drawn


@dataclass
class WheelJoint:
    driver: int                 # the part ending in a ball with driving pins
    cup: int                    # the slotted part those pins turn: a joint half or a wheel hub
    bearing: int | None         # what a wheel hub turns in
    center: np.ndarray
    cup_axis: np.ndarray        # the hinge fixed in the cup, across its spin
    driver_axis: np.ndarray     # the hinge fixed in the driver, across its shaft
    spin: np.ndarray            # the line the cup turns on


def _planetary_hubs(lib, parts, descs, structural):
    """The library draws the sealed hub as two body shells, a driving shaft and a wheel carrier."""
    family = "technic steering wheel bearing with planetary gear reduction"
    roles = {}
    for i in structural:
        part = parts[i]
        desc = descs[i].lower()
        if " - " in part.name and not desc.startswith(family):
            desc = lib.description(part.name.rsplit(" - ", 1)[-1]).lower()
        for role in ("driving shaft", "wheel hub", "body front", "body back"):
            if desc.lstrip("~").startswith(family) and desc.endswith(role):
                roles.setdefault(role, []).append(i)
                break
        else:
            # Older embedded shortcuts gave their carrier a temporary name. The complete library
            # assembly in its parent path identifies the family, and the mounting geometry selects it.
            parent = part.path.rsplit(" > ", 1)[-1].rsplit(" - ", 1)[-1]
            outer = lib.description(parent).lower() if parent and part.name in lib.local else ""
            if outer.startswith(family) and "wheel hub" in outer:
                roles.setdefault("wheel hub", []).append(i)
    out = []
    for shaft in roles.get("driving shaft", []):
        origin = parts[shaft].M[:3, 3]
        axis = _u(parts[shaft].M[:3, 2])
        others = []
        for role, offset in (("wheel hub", -30), ("body back", 0), ("body front", -30)):
            at = origin + offset * axis
            fits = [i for i in roles.get(role, []) if i != shaft
                    and np.linalg.norm(parts[i].M[:3, 3] - at) < 2.0
                    and abs(_u(parts[i].M[:3, 2]) @ axis) > 0.98]
            if len(fits) != 1:
                break
            others.append(fits[0])
        if len(others) == 3:
            out.append((shaft, *others, axis))
    return out


def _find_wheel_joints(parts, descs, wverts, wports, structural, planetary=None) -> list:
    """Balls with driving pins sitting in a slotted joint half or wheel hub. Their ball ports are taken
    away, so they are not also treated as plain ball sockets, which would pass no spin on."""
    low = {i: descs[i].lower() for i in structural if len(wverts[i])}
    drivers = [i for i, d in low.items() if "axle driver" in d or ("constant velocity" in d and "female" not in d)]
    halves = [i for i, d in low.items() if "constant velocity" in d and "female" in d]
    hubs = [i for i, d in low.items() if ("wheel hub" in d or d.rstrip().endswith("wheel spindle"))
            and "planetary" not in d]
    bearings = [i for i, d in low.items() if ("wheel bearing" in d or "spindle steering arm" in d) and i not in hubs]
    planetary = planetary or {}
    hubs += list(planetary)
    out = []
    for i in drivers:
        M = parts[i].M
        ends = [pos for k, pos, _ in wports[i] if k == BALL] or [M[:3, 3].copy()]
        for c in ends:
            shaft = _u(M[:3, 2])
            if (wverts[i].mean(0) - c) @ shaft < 0:
                shaft = -shaft
            cup, bearing = next((j for j in halves if np.linalg.norm(parts[j].M[:3, 3] - c) < 8.0), None), None
            middle = c
            if cup is None:
                for j in hubs:
                    line, rel = _u(parts[j].M[:3, 2]), parts[j].M[:3, 3] - c
                    off = rel - (rel @ line) * line
                    if np.linalg.norm(rel) < HUB_REACH_LDU and np.linalg.norm(off) < HUB_OFF_LDU:
                        bearing = planetary.get(j)
                        if bearing is None:
                            bearing = next((b for b in bearings if np.linalg.norm(parts[b].M[:3, 3] - c) < 22.0), None)
                        if bearing is not None:
                            # files draw the shaft end a little off a hub on sprung axles: the hub
                            # can only turn about its own line, so the joint's middle belongs on it
                            cup, middle = j, c + off
                            break
            if cup is None:
                continue
            spin = _u(parts[cup].M[:3, 2])
            if spin @ shaft < 0:
                spin = -spin
            across = np.cross(spin, shaft)
            if np.linalg.norm(across) < 1e-3:            # straight: any square pair does
                across = np.cross(shaft, [0.0, 0.0, 1.0] if abs(shaft[2]) < 0.9 else [0.0, 1.0, 0.0])
            across = _u(across)
            out.append(WheelJoint(i, cup, bearing, middle.copy(), across, _u(np.cross(shaft, across)), spin))
            wports[i] = [p for p in wports[i] if not (p[0] == BALL and np.linalg.norm(p[1] - c) < 1.0)]
    return out


# --- differentials ------------------------------------------------------------------------
_TEETH_RE = re.compile(r"(\d+) tooth", re.I)
SATELLITE_LDU = (10.0, 24.0)      # how far from the housing's axis a satellite gear sits
SIDE_GEAR_LDU = (8.0, 27.0)       # how far from the housing's middle a side gear sits


@dataclass
class Differential:
    part: int                   # the casing
    ring_parts: list            # separate ring gears fixed to the casing
    point: np.ndarray           # a point on the axis (the casing's origin)
    axis: np.ndarray
    mid: float                  # the middle of the housing, measured along the axis from the point
    side_gear: list = field(default_factory=lambda: [None, None])   # side gear parts, left (-) and right (+)
    sats: list = field(default_factory=list)                        # gear keys of the satellites
    out_part: list = field(default_factory=lambda: [None, None])    # the part that turns with each output
    h: int = -1                 # units: housing, outputs (None when the file has nothing there), bearing
    out: list = field(default_factory=lambda: [None, None])
    g: int | None = None
    mounts: list = field(default_factory=lambda: [None, None, None])   # joints on the bearing unit: housing, sides

    @property
    def center(self) -> np.ndarray:
        return self.point + self.axis * self.mid


def _find_differentials(lib, parts, descs, wverts, wports, structural, gears) -> list:
    """Every differential housing, with its ring gears added to `gears` and its inner gears found."""
    out = []
    low = {i: descs[i].lower() for i in structural}
    casings = [i for i in structural if "differential" in low[i] and "crown wheel" not in low[i]
               and "sticker" not in low[i] and len(wverts[i])]
    crowns = [i for i in structural if "differential" in low[i] and "crown wheel" in low[i] and len(wverts[i])]
    extra = len(parts)                                   # keys for a part's second ring
    for c in casings:
        axis = _u(_spin_axis(lib, parts[c], wverts[c]))
        if axis[int(np.argmax(np.abs(axis)))] < 0:
            axis = -axis                                 # so that left and right mean the same on every housing
        point = parts[c].M[:3, 3].copy()

        def on_axis(pos, within=4.0):
            return np.linalg.norm(np.cross(pos - point, axis)) < within

        span = (wverts[c] - point) @ axis
        radius = float(np.linalg.norm((wverts[c] - point) - np.outer(span, axis), axis=1).max())
        lo, hi = float(span.min()), float(span.max())
        counts = [] if "casing" in low[c] else [int(x) for x in _TEETH_RE.findall(descs[c])]
        # a separate ring gear or crown wheel that encircles the end of this casing belongs to it
        ring_parts = []
        if not counts:
            for i in structural:
                is_ring = i in crowns or (i in gears and "peghole" in low[i]
                                          and gears[i].pitch_radius >= 0.9 * radius)
                if i == c or not is_ring or not len(wverts[i]):
                    continue
                mid_i = (wverts[i].min(0) + wverts[i].max(0)) / 2
                t = (wverts[i] - point) @ axis
                if on_axis(mid_i) and min(hi, t.max()) - max(lo, t.min()) > 6.0:
                    ring_parts.append(i)
        ends = [lo, hi]
        for i in ring_parts:
            t = (wverts[i] - point) @ axis
            ends += [float(t.min()), float(t.max())]
        mid = (min(ends) + max(ends)) / 2
        df = Differential(c, ring_parts, point, axis, float(mid))

        # --- the teeth round the outside: where they are is measured from the drawing --------
        def add_ring(key, part, teeth, bevel, keep):
            v = wverts[part] - point
            t = v @ axis
            r = np.linalg.norm(v - np.outer(t, axis), axis=1)
            R = teeth * 1.25
            tips = t[(r > R + 0.5) & (r < R + 4.5) & keep(t)]
            if not len(tips):
                return
            at = float((tips.min() + tips.max()) / 2)
            gears[key] = Gear(teeth, bevel, False, point + axis * at, axis, part=part)

        if len(counts) == 1:
            add_ring(c, c, counts[0], "bevel" in low[c], lambda t: np.ones(len(t), bool))
        elif len(counts) == 2:
            v = wverts[c] - point
            t = v @ axis
            r = np.linalg.norm(v - np.outer(t, axis), axis=1)
            reach = [r[(t - mid) * s > 10].max(initial=0.0) for s in (-1, 1)]
            big = 1 if reach[1] > reach[0] else -1
            for key, teeth in zip((c, extra), sorted(counts, reverse=True)):
                s = big if teeth == max(counts) else -big
                add_ring(key, c, teeth, False, lambda t, s=s: (t - mid) * s > 10)
            extra += 1
        for i in ring_parts:
            if i in crowns:
                m = _TEETH_RE.search(descs[i])
                if m:
                    add_ring(i, i, int(m.group(1)), True, lambda t: np.ones(len(t), bool))

        # --- the small gears inside ---------------------------------------------------------
        for key, g in list(gears.items()):
            if g.part == c or g.part in ring_parts or g.worm:
                continue
            rel = g.center - df.center
            along = float(rel @ axis)
            off = float(np.linalg.norm(rel - along * axis))
            lean = abs(g.axis @ axis)
            if lean > 0.98 and off < 4.0 and SIDE_GEAR_LDU[0] < abs(along) < SIDE_GEAR_LDU[1] \
                    and any(k == AXLE for k, _, _ in wports[g.part]):
                df.side_gear[int(along > 0)] = g.part
            elif lean < 0.2 and SATELLITE_LDU[0] < off < SATELLITE_LDU[1] and abs(along) < 8.0 \
                    and np.linalg.norm(np.cross(rel - along * axis, g.axis)) < 4.0:
                df.sats.append(key)
        out.append(df)
    return out


def _output_axle(df, side, shafts, shaft_kind, owner):
    """The axle that reaches into the housing from one end, else None."""
    s = 1.0 if side else -1.0
    for vid, (a, d, L) in shafts.items():
        if vid not in owner or shaft_kind.get(vid) != "axle" or abs(d @ df.axis) < 0.98:
            continue
        if np.linalg.norm(np.cross(a - df.point, df.axis)) > 3.0:
            continue
        t = sorted((float((p - df.center) @ df.axis) * s for p in (a, a + d * L)))
        if -8.0 < t[0] < 18.0 < t[1] and owner[vid] != df.part:     # goes in at this end and stops before the other
            return owner[vid]
    return None


def _mount_differential(df, units, part_unit, joints):
    """Find the units of a differential and hang housing and sides on one bearing unit, so that each
    of the three turns against the same thing."""
    df.h = part_unit[df.part]
    df.out = [None if p is None or part_unit[p] < 0 else part_unit[p] for p in df.out_part]
    if df.h < 0:
        return
    trio = [df.h, *df.out]

    def coaxial(j):
        return not (j.ball or j.prismatic) and abs(j.axis @ df.axis) > 0.95 \
            and np.linalg.norm(np.cross(j.pivot - df.point, df.axis)) < 4.0

    def between(x, y):
        return next((k for k, j in enumerate(joints) if {j.a, j.b} == {x, y} and coaxial(j)), None)

    for x in df.out:                                  # the sides turn in the housing: they never creep out
        k = None if x is None else between(df.h, x)
        if k is not None:
            joints[k].slides = False
    links: dict[int, set[int]] = {}                   # other unit -> which of the three it holds on this axis
    for j in joints:
        if coaxial(j):
            for mine, other in ((j.a, j.b), (j.b, j.a)):
                if mine in trio and other not in trio:
                    links.setdefault(other, set()).add(trio.index(mine))
    if not links:
        return
    df.g = max(links, key=lambda u: (len(links[u] - {0}), 0 in links[u], len(units[u].parts)))
    if between(df.g, df.h) is None:
        joints.append(Joint(df.g, df.h, df.center.copy(), df.axis.copy()))
    df.mounts = [None if x is None else between(df.g, x) for x in trio]


def _ride_along(uf, structural, wverts, overlapping, lows, highs, revolute, ball_links, soft,
                meshed=(), loose_racks=(), never=None) -> list[int]:
    """Fix each group that is cut off from the main frame to the part it has the most contact with.
    A group is held by its bearing rather than by a pinion turning in it, and never by its own rack."""
    graph = _UF(len(wverts))
    for i in structural:
        graph.union(i, uf.find(i))
    for a_, b_, _ in revolute + ball_links:
        if a_ in lows and b_ in lows:
            graph.union(a_, b_)
    for r, g in meshed:
        if r in loose_racks and r in lows and g in lows:
            graph.union(r, g)
    turning = {uf.find(g) for _, g in meshed}
    groups: dict[int, list[int]] = {}
    for i in structural:
        if i in lows:
            groups.setdefault(graph.find(i), []).append(i)
    if len(groups) < 2:
        return []
    main = max(groups, key=lambda g: sum(1 for i in groups[g] if i not in soft))
    joined = set(groups.pop(main)) - soft
    groups = {g: m for g, m in groups.items() if 2 * sum(i in soft for i in m) <= len(m)}   # mostly hose or track
    sample: dict[int, np.ndarray] = {}

    def pts(i):
        if i not in sample:
            v = np.unique(np.round(wverts[i], 1), axis=0)
            sample[i] = v[::max(1, len(v) // 400)]
        return sample[i]

    def contact(i, j) -> int:
        cancel.check()
        a, b = pts(i), pts(j)
        a = a[np.all((a >= lows[j] - RIDE_LDU) & (a <= highs[j] + RIDE_LDU), axis=1)]
        b = b[np.all((b >= lows[i] - RIDE_LDU) & (b <= highs[i] + RIDE_LDU), axis=1)]
        if not len(a) or not len(b):
            return 0
        return int((((a[:, None, :] - b[None, :, :]) ** 2).sum(-1).min(1) < RIDE_LDU ** 2).sum())

    best: dict[int, tuple] = {}              # group -> (holds still, contact points, its part, host part)
    owner = {i: g for g, members in groups.items() for i in members}

    def offer(new_parts):
        for j in new_parts:
            for i in overlapping(lows[j], highs[j], RIDE_LDU):
                g = owner.get(i)
                if g in groups:
                    if any(r == j and graph.find(p) == g for r, p in meshed) or uf.barred(i, j) or (never and never(i, j)):
                        continue
                    c = contact(i, j)
                    rank = (uf.find(i) not in turning, c)
                    if c and rank > best.get(g, (False, 0))[:2]:
                        best[g] = (*rank, i, j)

    offer(joined)
    guessed: list[int] = []
    while best:
        g = max(best, key=lambda k: best[k][1])
        _, _, i, j = best.pop(g)
        uf.union(i, j)
        members = groups.pop(g)
        joined.update(members)
        guessed.extend(members)
        offer([m for m in members if m not in soft])
    return sorted(guessed)


def _line_gap(c1, a1, c2, a2):
    """Closest points between two lines and their distance."""
    n = np.cross(a1, a2)
    if np.linalg.norm(n) < 1e-6:
        return None
    n = n / np.linalg.norm(n)
    w = c2 - c1
    A = np.array([a1, -a2, n]).T
    s, t, _ = np.linalg.solve(A, w)
    return c1 + s * a1, c2 + t * a2, abs(w @ n)


def _find_meshes(gears, part_unit):
    out = []
    ids = sorted(gears)
    for x, i in enumerate(ids):
        for j in ids[x + 1:]:
            gi, gj = gears[i], gears[j]
            ui, uj = part_unit[gi.part], part_unit[gj.part]
            if ui == uj or ui < 0 or uj < 0:
                continue
            dot = abs(gi.axis @ gj.axis)
            if gi.worm or gj.worm:
                if gi.worm != gj.worm and dot < 0.1:
                    worm, wheel = (gi, gj) if gi.worm else (gj, gi)
                    hit = _line_gap(worm.center, worm.axis, wheel.center, wheel.axis)
                    if hit and abs(hit[2] - (wheel.pitch_radius + WORM_RADIUS_LDU)) < 4.0                             and np.linalg.norm(hit[1] - wheel.center) < 8.0                             and np.linalg.norm(hit[0] - worm.center) < 26.0:
                        out.append((i, j) if gi.worm else (j, i))      # the worm is always listed first
                continue
            if gi.knob != gj.knob:      # lobes and teeth do not fit each other
                continue
            if dot > 0.98 and not ((gi.bevel and not gi.double) or (gj.bevel and not gj.double)):
                d = gj.center - gi.center
                axial = abs(d @ gi.axis)
                dist = np.linalg.norm(d - (d @ gi.axis) * gi.axis)
                if axial < 7.0 and abs(dist - (gi.pitch_radius + gj.pitch_radius)) < 2.5:
                    out.append((i, j))
            elif dot < 0.1 and (gi.face is None) != (gj.face is None):
                crown, other = (gi, gj) if gi.face is not None else (gj, gi)
                if _crown_meets(crown, other):
                    out.append((i, j))
            elif dot < 0.1 and gi.bevel and gj.bevel:
                hit = _line_gap(gi.center, gi.axis, gj.center, gj.axis)
                if hit and hit[2] < 3.0:
                    A = (hit[0] + hit[1]) / 2
                    d1, d2 = abs((gi.center - A) @ gi.axis), abs((gj.center - A) @ gj.axis)
                    if abs(d1 - gj.pitch_radius) < 7.0 and abs(d2 - gi.pitch_radius) < 7.0:
                        out.append((i, j))
    return out


def _captured(lib, parts, units, part_unit, wverts, rigid_part, bearing_part, a, d):
    """True when the parts rigid with the axle sit on both sides of the bearing, so it cannot slide."""
    ru = part_unit[rigid_part]
    if ru < 0:
        return False
    ts = []
    for i in units[ru].parts:
        v = wverts[i]
        if len(v):
            r = v - a
            t = r @ d
            near = np.linalg.norm(r - np.outer(t, d), axis=1) < 30.0
            if near.any():
                ts.append(t[near])
    bv = wverts[bearing_part]
    if not ts or not len(bv):
        return False
    r = bv - a
    tb = r @ d
    near = np.linalg.norm(r - np.outer(tb, d), axis=1) < 8.0
    if not near.any():
        return False
    t = np.concatenate(ts)
    return bool(t.min() < tb[near].min() - 0.5 and t.max() > tb[near].max() + 0.5)


def _nm(parts, units, u):
    ids = sorted({parts[i].name.replace(".dat", "") for i in units[u].parts})
    return "/".join(ids[:2]) + ("+" if len(ids) > 2 else "")


def _u(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _mass_props(u: Unit, wverts):
    ms, cs, boxes = [], [], []
    for i in u.parts:
        v = wverts[i]
        if not len(v):
            continue
        lo, hi = v.min(0), v.max(0)
        size = np.maximum(hi - lo, 1.0)
        ms.append(float(np.prod(size)))
        cs.append((lo + hi) / 2)
        boxes.append(size)
    if not ms:
        u.mass, u.com, u.inertia = 1.0, np.zeros(3), np.eye(3)
        return
    ms = np.array(ms)
    ms = ms / 1000.0  # relative mass; scaled to kilograms in the physics module
    cs = np.array(cs)
    com = (cs * ms[:, None]).sum(0) / ms.sum()
    I = np.zeros((3, 3))
    for m, c, s in zip(ms, cs, boxes):
        Ib = np.diag([(s[1] ** 2 + s[2] ** 2), (s[0] ** 2 + s[2] ** 2), (s[0] ** 2 + s[1] ** 2)]) * m / 12.0
        r = c - com
        I += Ib + m * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    u.mass, u.com, u.inertia = float(ms.sum()), com, I


def _pick_anchor(units, joints, motor, soft, turning=()):
    """The frame: the biggest unit inside the biggest connected group (a motor's group wins)."""
    adj: dict[int, set[int]] = {i: set() for i in range(len(units))}
    for j in joints:
        adj[j.a].add(j.b)
        adj[j.b].add(j.a)
    seen: set[int] = set()
    best_score, best = -1.0, 0
    for start in range(len(units)):
        if start in seen:
            continue
        comp, stack = {start}, [start]
        while stack:
            x = stack.pop()
            for y in adj[x]:
                if y not in comp:
                    comp.add(y)
                    stack.append(y)
        seen |= comp
        score = sum(1 for u in comp for p in units[u].parts if p not in soft) + (1000 if any(motor[p] for u in comp for p in units[u].parts) else 0)
        if score > best_score:
            best_score = score
            # a shaft carrying a driving ring is there to turn, so it is never the frame
            best = max(comp, key=lambda u: (u not in turning, sum(1 for p in units[u].parts if p not in soft)))
    return best


def _mark_ground(swings, units, part_unit, joints, soft, strays, wverts, halves):
    """For each driven turntable that stands upright, note which units are above it and which unit
    underneath should hold still while it runs, so that the top swings and not the ground. A side
    hanging below its turntable (a grapple under a crane) is not the ground: nothing is noted then."""
    for d in swings:
        t = joints[d.ring]
        if not d.turntable or abs(t.axis[1]) < 0.9:
            continue
        adj: dict[int, set[int]] = {i: set() for i in range(len(units))}
        for j in joints:
            if {j.a, j.b} != {t.a, t.b}:
                adj[j.a].add(j.b)
                adj[j.b].add(j.a)

        def side(start):
            seen, stack = {start}, [start]
            while stack:
                for y in adj[stack.pop()] - seen:
                    seen.add(y)
                    stack.append(y)
            return seen

        def heights(ids):       # LDraw's y axis points down
            pts = [wverts[i][:, 1] for i in ids if len(wverts[i])]
            return np.concatenate(pts) if pts else None

        a, b = side(t.a), side(t.b)
        ha, hb = (heights([i for i in units[u].parts if i in halves]) for u in (t.a, t.b))
        if a & b or ha is None or hb is None:
            continue                    # also joined some other way: no telling which side is the ground
        low, high = (a, b) if ha.mean() > hb.mean() else (b, a)
        floor = [heights([i for u in s for i in units[u].parts if i not in soft]) for s in (low, high)]
        if floor[0] is None or floor[1] is None or floor[0].max() < floor[1].max() - 40.0:
            continue
        d.above = high
        d.ground = max(low, key=lambda u: sum(1 for p in units[u].parts if p not in soft))
        # tracks and hoses lying below the turntable belong to the ground, not to what swings
        level = float(t.pivot[1])
        for i in strays:
            u = part_unit[i]
            if u in high and len(wverts[i]) and wverts[i][:, 1].mean() > level:
                units[u].parts.remove(i)
                units[d.ground].parts.append(i)
                part_unit[i] = d.ground
                _mass_props(units[u], wverts)
                _mass_props(units[d.ground], wverts)


def _pick_drive(units, joints, anchor, motor):
    for k, j in enumerate(joints):
        if j.motor:
            return k
    deg = [0] * len(units)
    for j in joints:
        deg[j.a] += 1
        deg[j.b] += 1
    for k, j in enumerate(joints):
        if j.slides or j.ball or j.prismatic or anchor not in (j.a, j.b):
            continue
        other = j.b if j.a == anchor else j.a
        if deg[other] >= 3:
            return k
    for k, j in enumerate(joints):
        if not (j.slides or j.ball or j.prismatic):
            return k
    return None
