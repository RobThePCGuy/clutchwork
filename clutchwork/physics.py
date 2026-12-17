"""MuJoCo model of an Assembly.

Every body frame sits at the world origin with identity orientation when the
model is built, so all positions in the MJCF are plain world coordinates and a
body's pose later *is* the motion to apply to its parts. Lengths are scaled
from LDU to metres (1 LDU = 0.4 mm).
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from itertools import islice
from xml.etree import ElementTree as ET
from xml.etree.ElementTree import Element, SubElement, tostring

import mujoco
import numpy as np

from . import cancel
from .assemble import SLIDE_TRAVEL_LDU, Assembly, Gear
from .surfaces import SurfaceHits, cross

M_PER_LDU = 0.0004
KG_PER_REL_MASS = (M_PER_LDU ** 3) * 1000 * 315.0  # relative mass = bbox LDU^3 / 1000; ABS at ~30% fill
RACK_SLIP_LDU = 0.25     # teeth cannot skip: a rack at its end may not run on past this
SETTLED_M = 2e-5         # a twentieth of an LDU: below this an error that has stopped shrinking is done
GEAR_SLIP_RAD = 0.005    # meshed gears cannot slip: a train that disagrees by more than this is jammed
SLOT_LDU = 20.0        # how far a pin may shift in a slot, each way
STILL_PLANET = 1e-2    # how strongly a differential keeps turning as one block when nothing says otherwise
PLANET_GIVE = 0.01     # rad: smaller creep of side against housing is pulled back, larger is real motion
SPRING_PULL = 0.03     # how hard a shock is drawn back to rest: far weaker than any pin or gear
SPRING_REST_M = 1e-6   # a shock this close to its built length is at rest
SPRING_PLAY_LDU = 0.5  # slack past each end of a shock's travel, so rounding never jams it
PUSH_TRY = 0.25        # the share of its travel used to find out what a shock moves
PUSH_STEP_LDU = 1.0    # shock travel between the poses recorded along a push
PUSH_SINK_LDU = 2.0    # during a push, parts packed round a suspension may brush this deep before it counts
PUSH_NEIGHBOUR_LDU = 4.0   # and parts built this close beside each other are meant to slide past
LARGE_UNKNOWNS = 2000    # past this, solving one step takes seconds
SPARSE_NORMAL_MIN_COLS = 128    # dense products are cheap for small groups
CLUTCH_ARM_LDU = 20.0  # a locked clutch holds a point this far off the shaft; its error over this is the slip
SWEEP_BUDGET_S = 15.0  # a sweep that has not ended by then stops where it is: the viewer must not hang
SWING_STEP = 0.002     # solver step size of a swinging hinge in actuator models (shafts: 0.02)
LOOP_ANCHOR_SPAN = 20.0  # LDU between the two points that make a loop hinge
# the directions whose farthest corners every collision hull keeps: six faces and eight corners
AIR_SECONDS = 1.2        # how long a cylinder takes over its whole stroke
AIR_CLOSE_LDU = 1.0      # a cylinder stops when the pins it pushes can no longer follow this closely
AIR_PROBE_LDU = 3.0      # step used to find how far each cylinder really gets
_HULL_DIRS = np.vstack([np.eye(3), -np.eye(3),
                        np.array([[(i >> k & 1) * 2 - 1 for k in range(3)] for i in range(8)], float)])


def _across_crown(g1, g2) -> bool:
    """A straight gear lying across a crown gear (a worm on a crown is the worm's business)."""
    return ((g1.face is None) != (g2.face is None) and not (g1.worm or g2.worm)
            and abs(g1.axis @ g2.axis) < 0.5)


@dataclass
class _Plan:
    count: np.ndarray       # entries per equation, and which unknowns they touch: the shape this plan fits
    used: np.ndarray
    at: np.ndarray          # where each wanted entry sits in the sparse table
    scale: np.ndarray
    blocks: list            # per independent group: (equations, unknowns, entries, position in its small table)
    rows: np.ndarray        # every group's equations end to end, and where each group starts
    firsts: np.ndarray
    group: np.ndarray       # for each unknown, the group it belongs to (-1: none)


@dataclass
class _NormalRows:
    rows: np.ndarray
    cols: np.ndarray
    entries: np.ndarray

    def add_products(self, h, g, values, miss):
        jac = values[self.entries]
        h[np.ix_(self.cols, self.cols)] += jac.T @ jac
        g[self.cols] += jac.T @ miss[self.rows]


SEEN_LDU = 2.0              # a unit whose middle shifts this far, or that turns this much, is seen to move
SEEN_TURN = 0.06            # (largest change in its turning matrix, about 3.5 degrees)
WATCH_STRIDE_RAD, WATCH_STRIDES = 0.35, 4     # a first drive is tried this far each way (80 degrees)
WATCH_SHARE = 0.4           # a drive that swings more of the model than this is a poor thing to open on
WATCH_TRIES, WATCH_BUDGET_S = 16, 6.0
WATCH_GAP_LDU = 1.0         # a replacement first drive must keep every pin this close (0.4 mm)


class Sim:
    def __init__(self, asm: Assembly):
        self.asm = asm
        self.ground = None
        self.drive: int | None = asm.drive
        self.speed = 0.0            # rad/s
        self.target: float | None = None   # hold the drive joint at this angle (rad)
        self.range: tuple[float, float] | None = None   # drive joint limits (rad); None = free to spin
        self._dir = 1.0
        self._why = ""
        self._moved_for: int | None = None
        self.dofs: dict[int, int] = {}
        self.body_of_unit: dict[int, int] = {}
        self.shocks = dict(asm.shocks)      # slide joint -> Shock
        self.lock_springs = False
        self._pushed: list[int] = []        # shock unknowns being pushed by hand
        self.push: dict | None = None
        self._live: dict | None = None
        self.racks = list(asm.racks)
        self._marking = None            # the collision model kept for marking hits on screen
        self.stop_at_blocks = False     # the viewer switches this on; sweeps and checks run through hits
        self.blocked: dict | None = None    # the hit that halted the mechanism, until it has backed away
        self._guard: SurfaceHits | None = None
        self._guard_known: tuple[bytes, set] | None = None   # a pose, and the pairs already crossing hard in it
        self._guard_from: tuple | None = None      # the last pose looked at and found clear: where a block returns to
        self._guard_left: tuple = ()               # the drive and pose the last guarded step ended on
        self._guard_calm: set = set()       # pairs that can never stop anything, not looked at again
        self.slack: set[tuple[int, int]] = set()    # crown meshes let go because they led into something locked
        self.rings = list(asm.rings)
        self.held: dict[tuple[int, int], float] = {}    # (differential, 1 left or 2 right) -> angle it is held at
        self.air_goal: dict[int, bool] = {}      # control -> moving out (True) or in
        self.air_state: dict[int, bool] = {}     # control -> the way it was last flipped
        self.air_why: dict[int, str] = {}        # control -> why it stopped short
        self._air_moved = np.zeros(len(asm.units), bool)
        self._seen = np.zeros(len(asm.units), bool)         # units the last sweep moved far enough to see
        self._centres = np.array([np.concatenate([asm.wverts[i] for i in u.parts if len(asm.wverts[i])] or
                                                 [np.zeros((1, 3))]).mean(0) for u in asm.units]).reshape(-1, 3)
        self.untied: set[tuple[int, int]] = set()    # (loop, joint): wheels the chain does not hold in step
        self.shift_pos = [sh.built for sh in asm.shifts]
        self.threads = list(asm.actuators)   # screw and piston of each linear actuator
        self.jammed: set[int] = set()        # piston joints that cannot move in this build
        self._build()
        # an actuator that cannot move either way holds its piston still and lets its input spin, as the
        # clutch inside the real one does
        jam = [t for t in self.threads if t[0] in self.dofs and not self._thread_runs(t)]
        if jam:
            self.jammed = {t[1] for t in jam}
            self.threads = [t for t in self.threads if t[1] not in self.jammed]
            self._rebuild()
        self._free_jammed_crowns()
        # a rack or gear ring that cannot run in this build must not jam the gears that lead to it: let it go
        stuck = [r for r in self.racks if r[0] in self.dofs and not self._runs(r[0])]
        held = [r for r in self.rings if r.pinion in self.dofs and not self._runs(r.pinion)]
        if stuck or held:
            self.racks = [r for r in self.racks if not any(r is x for x in stuck)]
            self.rings = [r for r in self.rings if not any(r is x for x in held)]
            self._rebuild()
        # a turntable that runs swings what is on top of it: if the frame is up there, hold the ground instead
        anchor = asm.anchor
        for r in self.rings:
            if anchor in r.above:
                anchor = r.ground
        if anchor != asm.anchor:
            asm.anchor = anchor
            self._rebuild()
        # Nor may one wheel that cannot turn hold a whole chain still. Where the tied wheels are stuck,
        # untie them, leave out those that are stuck even alone, and tie the rest again.
        for n in range(len(self.loop_turns)):
            turns = self.loop_turns[n]
            if len(turns) < 2 or any(self._can_turn(k) for k, _ in turns):
                continue
            self.untied |= {(n, k) for k, _ in turns}
            self._rebuild()
            free = [k for k, _ in self.loop_turns[n] if self._can_turn(k)]
            if not free:                       # nothing gains by untying them
                self.untied -= {(n, k) for k, _ in turns}
                self._rebuild()
                continue
            self.untied -= {(n, k) for k in free}
            self._rebuild()
            if len(free) > 1 and not any(self._can_turn(k) for k in free):   # they fight each other too
                self.untied |= {(n, k) for k in free}
                self._rebuild()
        if self.drive not in self.dofs:   # the preferred drive joint closes a loop; pick a real tree joint
            self.drive = self._pick_tree_drive()
        self.unreached = [u for u in range(len(asm.units)) if u not in self.anchor_component]
        self.reset()

    # -- model -------------------------------------------------------------
    def _rebuild(self):
        self.dofs, self.body_of_unit, self.drive = {}, {}, self.asm.drive
        self._build()

    def _runs(self, k: int) -> bool:
        """Whether joint k can be turned at all, either way."""
        return any(self.moved_units(k, angle, bar, hits=False)
                   for angle, bar in ((0.3, 1.5), (-0.3, 1.5), (0.1, 0.4), (-0.1, 0.4)))

    def _jammed(self, tie) -> bool:
        ends = [k for k in tie[:2] if k in self.dofs]
        return bool(ends) and not any(self._runs(k) for k in ends)

    def _free_jammed_crowns(self):
        """A crown pair that can be turned from neither side leads into a part of the build that is
        locked, and would lock everything else on its side too. Let it go, as with a stuck rack."""
        stuck = [t[2] for t in self.crown_ties if self._jammed(t)]
        if not stuck:
            return
        self.slack.update(stuck)
        self._rebuild()
        for mesh in stuck:                  # one release often frees the rest: take back every pair that now runs
            self.slack.discard(mesh)
            self._rebuild()
            if any(t[2] == mesh and self._jammed(t) for t in self.crown_ties):
                self.slack.add(mesh)
                self._rebuild()

    def _build(self):
        a = self.asm
        adj: dict[int, list[tuple[int, int]]] = {i: [] for i in range(len(a.units))}
        for k, j in enumerate(a.joints):
            adj[j.a].append((j.b, k))
            adj[j.b].append((j.a, k))
        parent: dict[int, tuple[int, int] | None] = {}
        tree_edges: dict[int, list[tuple[int, int]]] = {}
        tree_joint: set[int] = set()
        # a rack and its pinion's axle must be real joints of the motion tree, so they are taken
        # as soon as either end is reached
        first = {k for r in self.racks + self.threads for k in r[:2]}
        first |= {k for r in self.rings for k in (r.pinion, r.ring)}
        first |= {k for pair in a.planetary_hubs for k in pair}
        # so must the joints that put a differential's housing and sides on their bearing
        diff_joints: set[int] = set()
        for df in a.diffs:
            trio = [df.h, *df.out]
            around = {df.g, *trio} - {None}
            here = [k for k, j in enumerate(a.joints)
                    if j.a in around and j.b in around and self._coaxial(j, df.axis, df.point)]
            diff_joints.update(here)
            for x, mount in zip(trio, df.mounts):
                if mount is not None:
                    first.add(mount)
                elif x is not None and x != df.h:
                    first.update([k for k in here if {a.joints[k].a, a.joints[k].b} == {df.h, x}][:1])

        def take(v, via):
            parent[v] = via
            if via is not None:
                tree_edges.setdefault(via[0], []).append((v, via[1]))
                tree_joint.add(via[1])
            q.append(v)
            for w, k in adj[v]:
                if k in first and w not in parent:
                    take(w, (v, k))

        def grow(start):
            take(start, None)
            while q:
                u = q.popleft()
                for v, k in adj[u]:
                    if v not in parent:
                        take(v, (u, k))

        q: deque = deque()
        if a.units:                     # a file can hold nothing that makes a rigid piece (one loose part, say)
            grow(a.anchor)
        self.anchor_component = set(parent)
        # separate pieces with no joint to the frame: each becomes its own anchored sub-mechanism
        for root in range(len(a.units)):
            if root not in parent:
                grow(root)
        self.parent = parent

        root = Element("mujoco", model="technic")
        SubElement(root, "compiler", angle="radian")
        wheels = sum(j.cardan is not None for j in a.joints)
        rows = (6 * len(a.joints) + len(a.meshes) + len(self.racks) + len(self.threads) + len(self.rings) + 4 * len(a.diffs)
                + 3 * wheels + 1)
        dofs = 2 * len(a.joints) + 1
        SubElement(root, "size", memory=f"{min(1024, max(64, rows * dofs * 24 // 2 ** 20))}M")   # big models
        SubElement(root, "option", timestep="0.001", gravity="0 0 0", integrator="implicit", jacobian="sparse")
        SubElement(SubElement(root, "default"), "joint", damping="2e-7", armature="1e-8")
        world = SubElement(root, "worldbody")

        body_el: dict[int, Element] = {}
        self._sign: dict[int, float] = {}      # cylinder joints whose slide reads backwards

        def add_body(u: int, parent_el: Element, via: int | None):
            un = a.units[u]
            body = SubElement(parent_el, "body", name=f"u{u}", pos="0 0 0")
            body_el[u] = body
            m = max(un.mass * KG_PER_REL_MASS, 1e-6)
            I = un.inertia * KG_PER_REL_MASS * M_PER_LDU ** 2
            I = (I + I.T) / 2 + np.eye(3) * 1e-12
            SubElement(body, "inertial", pos=_v(un.com * M_PER_LDU), mass=f"{m:.6e}",
                       fullinertia=" ".join(f"{x:.6e}" for x in (I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2])))
            if via is not None and a.joints[via].prismatic:
                j = a.joints[via]
                lo, hi = (0.0, 0.0) if via in self.jammed else j.travel
                if u == j.a:                     # the guide is the child here: it moves the other way
                    lo, hi = -hi, -lo
                SubElement(body, "joint", name=f"j{via}s", type="slide", axis=_v(j.axis), limited="true",
                           range=f"{lo * M_PER_LDU:.5f} {max(hi, lo + 0.1) * M_PER_LDU:.5f}")
            elif via is not None:
                j = a.joints[via]
                axis = _v(j.axis)
                pos = _v(j.pivot * M_PER_LDU)
                if j.cardan is not None:         # two square hinges: the one fixed in the parent comes first
                    axis = _v(j.axis if u == j.b else j.cardan)
                hinge = SubElement(body, "joint", name=f"j{via}", type="hinge", pos=pos, axis=axis)
                if j.swing is not None and any(r.ring == via for r in self.rings):
                    lo, hi = j.swing             # the ring against its base, which may be the child here
                    if u == j.swing_base:
                        lo, hi = -hi, -lo
                    hinge.set("limited", "true")
                    hinge.set("range", f"{lo:.5f} {max(hi, lo + 0.001):.5f}")
                if j.cardan is not None:
                    SubElement(body, "joint", name=f"j{via}y", type="hinge", pos=pos,
                               axis=_v(j.cardan if u == j.b else j.axis))
                elif j.ball:                     # a ball joint is three hinges through one point
                    for tag, ax2 in (("y", "0 1 0"), ("z", "0 0 1")):
                        SubElement(body, "joint", name=f"j{via}{tag}", type="hinge", pos=pos, axis=ax2)
                if j.slides:
                    if j.travel and u == j.a:        # the barrel is the child here: it moves the other way
                        self._sign[via] = -1.0
                    SubElement(body, "joint", name=f"j{via}s", type="slide", axis=axis,
                               limited="true", range=_slide_range(j, u == j.a))
                if j.slot is not None:
                    _slot_joint(body, via, j)
            for v, k in tree_edges.get(u, []):
                add_body(v, body, k)

        if a.units:
            add_body(a.anchor, world, None)
        for u in range(len(a.units)):
            if parent.get(u, 0) is None and u != a.anchor:
                add_body(u, world, None)

        eq = SubElement(root, "equality")
        self.loop_joints: list[int] = []
        self.connect_rows = 0               # constraint rows used by loop pins (gear rows follow)
        # a differential side and its housing that both turn on the bearing are already on one line:
        # pinning them to each other too would only fight over how exactly the file drew that line
        slack: set[int] = set()
        for df in a.diffs:
            for side, x in enumerate(df.out, 1):
                if df.mounts[0] in tree_joint and df.mounts[side] in tree_joint:
                    slack.update(k for k in diff_joints if {a.joints[k].a, a.joints[k].b} == {df.h, x})
        for k, j in enumerate(a.joints):
            if k in tree_joint or j.prismatic or k in slack:
                continue
            self.loop_joints.append(k)
            first = f"u{j.a}"
            if j.slot is not None and not j.slides:
                car = SubElement(body_el[j.a], "body", name=f"x{k}", pos="0 0 0")
                SubElement(car, "inertial", pos=_v(j.pivot * M_PER_LDU), mass="1e-6",
                           diaginertia="1e-12 1e-12 1e-12")
                _slot_joint(car, k, j)
                first = f"x{k}"
            if j.slides:
                # a slider that closes a loop: a weightless carrier slides on one side, and the
                # other side is pinned to the carrier
                car = SubElement(body_el[j.a], "body", name=f"x{k}", pos="0 0 0")
                SubElement(car, "inertial", pos=_v(j.pivot * M_PER_LDU), mass="1e-6",
                           diaginertia="1e-12 1e-12 1e-12")
                SubElement(car, "joint", name=f"j{k}s", type="slide", axis=_v(j.axis),
                           limited="true", range=_slide_range(j, False))
                first = f"x{k}"
            if j.cardan is not None:
                # a wheel joint that closes a loop: a weightless carrier takes the two hinges on one
                # side, and the other side is pinned to it at three points, which holds it fully
                car = SubElement(body_el[j.a], "body", name=f"x{k}", pos="0 0 0")
                SubElement(car, "inertial", pos=_v(j.pivot * M_PER_LDU), mass="1e-6",
                           diaginertia="1e-12 1e-12 1e-12")
                for tag, ax2 in (("", j.axis), ("y", j.cardan)):
                    SubElement(car, "joint", name=f"j{k}{tag}", type="hinge", pos=_v(j.pivot * M_PER_LDU),
                               axis=_v(ax2))
                first = f"x{k}"
                points = [j.pivot, j.pivot + j.axis * LOOP_ANCHOR_SPAN, j.pivot + j.cardan * LOOP_ANCHOR_SPAN]
            else:
                points = [j.pivot] if j.ball else [j.pivot, j.pivot + j.axis * LOOP_ANCHOR_SPAN]
            for p in points:
                SubElement(eq, "connect", body1=first, body2=f"u{j.b}", anchor=_v(p * M_PER_LDU),
                           solref="0.004 1")
                self.connect_rows += 3
        # one switchable lock per pair a clutch can join: the shaft and the gear turn as one while it is on
        self.clutches: list[tuple[int, int]] = []
        wanted = [(sh.unit, a.part_unit[g], sh.centre, sh.axis) for sh in a.shifts for g in sh.gears.values()]
        for x, y, centre, axis in wanted + list(a.slips):
            if x == y or (x, y) in self.clutches:
                continue
            off = np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0])
            at = (centre + off / np.linalg.norm(off) * CLUTCH_ARM_LDU) * M_PER_LDU
            SubElement(eq, "connect", name=f"c{len(self.clutches)}", body1=f"u{x}", body2=f"u{y}", anchor=_v(at),
                       solref="0.004 1")
            self.clutches.append((x, y))
        self.gear_pairs: list[tuple[int, int, float]] = []
        self.crown_ties: list[tuple] = []      # (joint, joint, mesh) for gears lying across a crown
        tendons = Element("tendon")

        def couple(terms: dict[int, float]):
            """One constraint over several joints: the weighted sum of their angles stays zero."""
            terms = {k: c for k, c in terms.items() if abs(c) > 1e-9}
            if not terms:
                return
            name = f"t{len(tendons)}"
            fixed = SubElement(tendons, "fixed", name=name)
            for k, c in terms.items():
                SubElement(fixed, "joint", joint=f"j{k}", coef=f"{c:.6f}")
            SubElement(eq, "tendon", tendon1=name, solref="0.004 1")

        # The sealed hub's teeth are absent from the LDraw mesh. A direct teardown and X-ray
        # measured 10 sun and 44 ring teeth (Eurobricks topic 173330, comment 3147786).
        for shaft, wheel in a.planetary_hubs:
            if shaft in tree_joint and wheel in tree_joint:
                j, h = a.joints[shaft], a.joints[wheel]
                bearing = next(iter({j.a, j.b} & {h.a, h.b}))
                signed = float(j.axis @ h.axis)
                if parent[bearing] is not None and parent[bearing][1] in (shaft, wheel):
                    signed = -signed
                couple({shaft: signed * 10.0, wheel: -54.0})

        # what each differential's angles are measured against: the unit carrying its axles, or, for
        # one with nothing carrying it, the first thing under the housing that does not turn with it
        bases: list = []
        for df in a.diffs:
            base = df.g
            if base is None:
                base = df.h
                while base in (df.h, *df.out) and self.parent.get(base) \
                        and self._coaxial(a.joints[self.parent[base][1]], df.axis, df.point):
                    base = self.parent[base][0]
            bases.append(base)
        measured = {u: base for df, base in zip(a.diffs, bases) for u in (df.h, *df.out) if u is not None}

        def turning(unit: int, k: int) -> dict[int, float]:
            """The joints that add up to a gear's turning. Usually its own bearing; on a differential the
            parts can ride on one another, and then every joint back to what carries them counts."""
            if unit not in measured:
                return {k: 1.0}
            j = a.joints[k]
            chain = self._spin(unit, measured[unit], j.axis, j.pivot, tree_joint)
            return chain if chain and diff_joints & set(chain) else {k: 1.0}

        housings = {p for df in a.diffs for p in (df.part, *df.ring_parts)}
        rings = {key for key, g in a.gears.items() if g.part in housings}
        for i, j in a.meshes:
            if (i, j) in self.slack:
                continue
            ui, uj = a.part_unit[a.gears[i].part], a.part_unit[a.gears[j].part]
            ji, jj = self._rot_joint(ui, tree_joint, a.gears[i]), self._rot_joint(uj, tree_joint, a.gears[j])
            if ji is None or jj is None or ji == jj:
                continue
            if a.gears[i].worm:                # worm first: the wheel (jj) follows the worm (ji)
                k = self._worm_ratio(a.gears[i], a.gears[j], a.joints[ji].axis, a.joints[jj].axis)
                ji, jj, ui, uj = jj, ji, uj, ui
            else:
                k = self._mesh_ratio(a.gears[i], a.gears[j], a.joints[ji].axis, a.joints[jj].axis)
            if k is None:
                continue
            if i in rings or j in rings:
                # the geometry gives the sense; the size is the tooth counts, whatever spacing the file drew
                gi, gj = a.gears[i], a.gears[j]
                k = float(np.copysign(gj.teeth / gi.teeth, k))
            self.gear_pairs.append((ji, jj, k))
            if _across_crown(a.gears[i], a.gears[j]):
                self.crown_ties.append((ji, jj, (i, j)))
            one, other = turning(ui, ji), turning(uj, jj)
            if one == {ji: 1.0} and other == {jj: 1.0}:
                SubElement(eq, "joint", joint1=f"j{ji}", joint2=f"j{jj}", polycoef=f"0 {k:.6f} 0 0 0",
                           solref="0.004 1")
            else:
                for n, c in other.items():
                    one[n] = one.get(n, 0.0) - k * c
                couple(one)

        # differentials: measured against the housing, the two sides turn equally and opposite, and
        # each small gear inside turns as its teeth on a side gear require
        self.diffs: list[dict] = []
        for df, base in zip(a.diffs, bases):
            trio = (df.h, *df.out)
            chains = [None if u is None or u < 0 else self._spin(u, base, df.axis, df.point, tree_joint) for u in trio]
            rel = [None if u is None or u < 0 or side == 0 else
                   self._spin(u, df.h, df.axis, df.point, tree_joint) for side, u in enumerate(trio)]
            if rel[1] is not None and rel[2] is not None:
                both = dict(rel[1])
                for n, c in rel[2].items():
                    both[n] = both.get(n, 0.0) + c
                couple(both)
            side = 1 if rel[1] else 2 if rel[2] else None
            for key in df.sats if side else ():
                sat = a.gears[key]
                u = a.part_unit[sat.part]
                ks = self._rot_joint(u, tree_joint, sat)
                if ks is None or self.parent[u][0] != df.h:
                    continue
                apex = df.point + ((sat.center - df.point) @ df.axis) * df.axis
                mate = apex + df.axis * (sat.pitch_radius if side == 2 else -sat.pitch_radius)
                k = self._mesh_ratio(sat, Gear(sat.teeth, True, False, mate, df.axis), a.joints[ks].axis, df.axis)
                if k is None:
                    continue
                terms = {ks: 1.0}
                for n, c in rel[side].items():
                    terms[n] = terms.get(n, 0.0) - k * c
                couple(terms)
            self.diffs.append({"chains": chains, "free": rel[side] if side else None})
        if len(tendons):
            root.append(tendons)
        # drives that turn a differential: the joints tied to one by gears or by the differential itself
        tied = [{pair[0], pair[1]} for pair in self.gear_pairs]
        tied += [{int(term.get("joint")[1:]) for term in tendon} for tendon in tendons]
        self.diff_drives = {k for d in self.diffs for c in d["chains"] if c for k in c}
        while grown := [t for t in tied if t & self.diff_drives and not t <= self.diff_drives]:
            self.diff_drives.update(*grown)
        for r in self.rings:                # counted with the gear rows: radians of the gear
            if r.pinion not in tree_joint or r.ring not in tree_joint:
                continue
            # as for racks: flip whichever joint has its carrier as the child
            spin = -1.0 if self.parent.get(r.carrier) and self.parent[r.carrier][1] == r.pinion else 1.0
            turn = -1.0 if self.parent.get(r.base) and self.parent[r.base][1] == r.ring else 1.0
            SubElement(eq, "joint", joint1=f"j{r.pinion}", joint2=f"j{r.ring}",
                       polycoef=f"0 {spin * turn * r.ratio:.8f} 0 0 0", solref="0.004 1")
        # a chain passes the same length round every wheel it runs on, so those wheels turn together
        self.tree_joint = tree_joint
        self.loop_turns: list[list[tuple[int, float]]] = []     # per loop: (joint, LDU the chain moves per radian)
        self.chain_pairs: list[tuple[int, int, float]] = []
        for n, loop in enumerate(a.loops):
            turns: dict[int, float] = {}
            for w in loop.wheels if loop.closed else []:
                got = self._wheel_turn(w, tree_joint)
                if got:
                    turns.setdefault(*got)
            self.loop_turns.append(list(turns.items()))
            tied = [(k, speed) for k, speed in turns.items() if (n, k) not in self.untied]
            for k, speed in tied[1:]:
                first, lead = tied[0]
                self.chain_pairs.append((k, first, lead / speed))
                SubElement(eq, "joint", joint1=f"j{k}", joint2=f"j{first}",
                           polycoef=f"0 {lead / speed:.6f} 0 0 0", solref="0.004 1")
        self.rack_rows = 0                  # these rows follow the gear rows and are in metres
        self.thread_rows = 0                # actuator threads come last, in metres too
        self.thread_slides: list[int] = []  # the piston joint behind each of those rows
        for n, (k, m, per_rad, guide) in enumerate(self.racks + self.threads):
            if k not in tree_joint or m not in tree_joint or a.joints[m].ball:
                continue
            # joint angles are child against parent: flip whichever one has the guide as the child
            spin = -1.0 if self.parent.get(guide) and self.parent[guide][1] == k else 1.0
            run = -1.0 if self.parent.get(guide) and self.parent[guide][1] == m else 1.0
            coef = spin * run * per_rad * M_PER_LDU      # written as metres of rack per radian: a row in radians
            SubElement(eq, "joint", joint1=f"j{m}s", joint2=f"j{k}", polycoef=f"0 {coef:.8f} 0 0 0",
                       solref="0.004 1")                     # would dwarf the pin rows and stall the solver
            if n < len(self.racks):
                self.rack_rows += 1
            else:
                self.thread_rows += 1
                self.thread_slides.append(m)
        if not len(eq):
            root.remove(eq)

        xml = tostring(root, "unicode")
        self.model = mujoco.MjModel.from_xml_string(xml)
        self._build_collision(xml)
        self.data = mujoco.MjData(self.model)
        m = self.model
        hinge = m.jnt_type == int(mujoco.mjtJoint.mjJNT_HINGE)
        bounded = m.jnt_limited.astype(bool)           # sliders, and rings with only an arc of teeth
        self._sc = np.ones(m.nv)                       # how far one step of each unknown reaches
        self._sc[m.jnt_dofadr[hinge]] = 0.02
        # An actuator needs many turns of its input. Where the build leaves something loose, those turns must
        # go into the gears and shafts: while a shaft is being driven, swinging an arm or the actuator itself
        # is made dear, so it happens only when the linkage calls for it.
        self._spins = self._shaft_joints() if self.threads else set()
        self._sc_shaft = self._sc.copy()
        if self.threads:
            for k in tree_joint - self._spins:
                if not a.joints[k].prismatic:
                    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"j{k}")
                    self._sc_shaft[m.jnt_dofadr[jid]] = SWING_STEP
        self._lo, self._hi = np.full(m.nv, -np.inf), np.full(m.nv, np.inf)
        self._lo[m.jnt_dofadr[bounded]] = m.jnt_range[bounded, 0]
        self._hi[m.jnt_dofadr[bounded]] = m.jnt_range[bounded, 1]
        self._plans: dict = {}
        self._normal_plan: _Plan | None = None
        self._normal_blocks: dict[int, list[_NormalRows] | None] = {}

        def rows_for(terms: dict[int, float]):
            ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"j{k}") for k in terms]
            return (np.array([m.jnt_dofadr[i] for i in ids], int), np.array(list(terms.values()), float),
                    np.array([m.jnt_qposadr[i] for i in ids], int))

        for df in self.diffs:
            df["angle"] = [rows_for(c) if c else None for c in df["chains"]]
        self._planets = [rows_for(df["free"]) for df in self.diffs if df["free"]]
        self._rest = np.zeros(len(self._planets))
        self._eq_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"c{n}") for n in range(len(self.clutches))]
        self._built_eq = m.eq_data.copy()
        self._slipping = False
        for u in range(len(a.units)):
            self.body_of_unit[u] = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"u{u}")
        self._body_ids = np.array([self.body_of_unit[u] for u in range(len(a.units))], dtype=int)
        for k in tree_joint:
            if a.joints[k].prismatic:
                continue
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"j{k}")
            self.dofs[k] = (int(self.model.jnt_qposadr[jid]), int(self.model.jnt_dofadr[jid]))
        self.slide_q: dict[int, int] = {}
        self.spring_q: dict[int, tuple[int, int, float]] = {}   # shock joint -> (position, unknown, sense)
        for k in range(len(a.joints)):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"j{k}s")
            if jid < 0:
                continue
            if not a.joints[k].spring:
                self.slide_q[k] = int(self.model.jnt_qposadr[jid])
                continue
            # a slide in the motion tree measures the child against its parent: flip it if the body is the child
            via = self.parent.get(a.joints[k].a)
            flipped = k in tree_joint and via is not None and via[1] == k
            self.spring_q[k] = (int(self.model.jnt_qposadr[jid]), int(self.model.jnt_dofadr[jid]),
                                -1.0 if flipped else 1.0)
        self._springs = np.array([v[1] for v in self.spring_q.values()], int)
        self._qadr = np.zeros(self.model.nv, int)       # for each sliding unknown, where its position is kept
        self._qadr[self._springs] = [v[0] for v in self.spring_q.values()]
        free_slides = []                                # long axles with play along their bearings
        for k, q in self.slide_q.items():
            if not a.joints[k].prismatic:
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"j{k}s")
                dof = int(self.model.jnt_dofadr[jid])
                free_slides.append(dof)
                self._qadr[dof] = q
        self._slides = np.array(free_slides, int)
        self._rest_q = np.zeros(self.model.nq)            # where the unknowns that are drawn back want to be
        self._drawn = self._springs                     # which unknowns those are
        # cylinders the user works hold their place until told otherwise, as a closed valve holds air
        self._held = {c: int(self.model.jnt_dofadr[self._slide_id(a.cylinders[c].joint)])
                      for ctl in a.controls for c in ctl.cylinders if a.cylinders[c].joint in self.slide_q}

    @staticmethod
    def _coaxial(j, axis, point) -> bool:
        return not (j.ball or j.prismatic) and abs(j.axis @ axis) > 0.95 \
            and np.linalg.norm(np.cross(j.pivot - point, axis)) < 4.0

    def _spin(self, unit: int, base: int, axis, point, tree_joint: set) -> dict[int, float] | None:
        """How `unit` turns against `base` about one line: the joints of the motion tree between them,
        each with its sense. None when a joint on the way does not turn on that line."""
        def down(u):
            path = [(u, None)]
            while self.parent.get(u):
                below, k = self.parent[u]
                path[-1] = (u, k)
                path.append((below, None))
                u = below
            return path

        up_unit, up_base = down(unit), down(base)
        shared = {u for u, _ in up_unit} & {u for u, _ in up_base}
        if not shared:
            return None
        chain: dict[int, float] = {}
        for path, sense in ((up_unit, 1.0), (up_base, -1.0)):
            for u, k in path:
                if u in shared:
                    break
                j = self.asm.joints[k]
                if k not in tree_joint or not self._coaxial(j, axis, point):
                    return None
                chain[k] = sense if j.axis @ axis > 0 else -sense
        return chain

    def _centred(self, u: int, j) -> bool:
        """Is every part of unit u centred on this joint's line, so turning there only spins it in place?"""
        cancel.check()
        a = self.asm
        mids = [(a.wverts[i].min(0) + a.wverts[i].max(0)) / 2 for i in a.units[u].parts if len(a.wverts[i])]
        return bool(mids) and all(np.linalg.norm(np.cross(p - j.pivot, j.axis)) < 4.0 for p in mids)

    def _shaft_joints(self) -> set[int]:
        """Joints that only spin something round: a gear on its own axis, a bare shaft, a universal joint,
        an actuator's screw."""
        a = self.asm
        spinning: dict[int, list] = {}
        for g in a.gears.values():              # a part can carry a second ring under a key past the parts
            u = a.part_unit[g.part]
            if u >= 0 and u != a.anchor:
                spinning.setdefault(u, []).append(g)
        crosses = {u for i, u in enumerate(a.part_unit) if u >= 0 and "universal joint" in a.described(i)}
        out = {t[0] for t in self.threads}
        for k, j in enumerate(a.joints):
            if j.prismatic or j.ball:
                continue
            if (j.a in crosses and j.b in crosses) or any(
                    u != a.anchor and self._centred(u, j) for u in (j.a, j.b)) or any(
                    abs(g.axis @ j.axis) > 0.95 and np.linalg.norm(np.cross(g.center - j.pivot, j.axis)) < 3.0
                    for u in (j.a, j.b) for g in spinning.get(u, [])):
                out.add(k)
        return out

    def _rot_joint(self, unit: int, tree_joint: set, gear) -> int | None:
        """The tree joint that lets this gear's unit turn about the gear's own axis."""
        par = self.parent.get(unit)
        if not par:
            return None
        k = par[1]
        j = self.asm.joints[k]
        if k in tree_joint and not (j.ball or j.prismatic) and abs(j.axis @ gear.axis) > 0.95:
            return k
        return None

    def _wheel_turn(self, w, tree_joint: set) -> tuple[int, float] | None:
        """The tree joint that turns a chain wheel, and how far the chain moves per radian of it."""
        if w.joint < 0:
            return None
        joints = self.asm.joints
        par = self.parent.get(w.unit)
        for k in ([par[1]] if par else []) + [w.joint]:
            j = joints[k]
            if k not in tree_joint or j.ball or j.prismatic or abs(j.axis @ w.axis) < 0.95:
                continue
            if np.linalg.norm(np.cross(j.pivot - w.center, w.axis)) > 4.0:
                continue
            # joint angles are child against parent: flip it when the wheel is the parent
            sign = 1.0 if par and par[1] == k else -1.0
            return k, w.speed * sign * (1.0 if j.axis @ joints[w.joint].axis >= 0 else -1.0)
        return None

    def _can_turn(self, k: int) -> bool:
        return k in self.dofs and bool(self.moved_units(k, 0.3, 1.5, hits=False) or self.moved_units(k, 0.1, 0.4, hits=False))

    def _rebuild(self):
        self.dofs, self.body_of_unit, self.drive = {}, {}, self.asm.drive
        self._build()

    def advances(self) -> list[float]:
        """How far (LDU) each loop of the assembly has crawled round its path at the current pose."""
        out = []
        for n, turns in enumerate(self.loop_turns):
            far = 0.0
            for k, speed in turns:                      # tied wheels agree; of untied ones, follow the fastest
                step = speed * float(self.data.qpos[self.dofs[k][0]])
                if abs(step) > abs(far):
                    far = step
            out.append(far)
        return out

    def still_wheels(self, n: int) -> int:
        """How many of a loop's wheels do not keep step with it: fixed in place, or stuck in this model."""
        keeping = {k for k, _ in self.loop_turns[n] if (n, k) not in self.untied}
        return sum((got := self._wheel_turn(w, self.tree_joint)) is None or got[0] not in keeping
                   for w in self.asm.loops[n].wheels)

    def loops_moving(self) -> list[bool]:
        """Which loops crawl while the drive joint is swept through its range."""
        if self.drive is None:
            return [False] * len(self.asm.loops)
        if self._moved_for != self.drive:
            self.probe(1.0)
        return [bool(x) for x in self._crawled]

    @staticmethod
    def _worm_ratio(worm, wheel, a_worm, a_wheel):
        """q_wheel = k * q_worm for a right-handed single-thread worm."""
        r = worm.center - wheel.center
        r = r - (r @ wheel.axis) * wheel.axis - (r @ worm.axis) * worm.axis
        n = np.linalg.norm(r)
        if n < 1e-6:
            return None
        along = float(np.cross(a_wheel, r / n * wheel.pitch_radius) @ a_worm)
        return -1.25 / along if abs(along) > 1e-6 else None

    @staticmethod
    def _mesh_ratio(g1, g2, a1, a2):
        """q1 = k * q2 for two meshing gears, from matching surface speed at the pitch point."""
        c1, c2 = g1.center, g2.center
        r1, r2 = g1.pitch_radius, g2.pitch_radius
        if abs(g1.axis @ g2.axis) > 0.98:
            d = c2 - c1
            d = d - (d @ g1.axis) * g1.axis
            n = np.linalg.norm(d)
            if n < 1e-6:
                return None
            P = c1 + r1 * d / n
        else:
            n = np.cross(g1.axis, g2.axis)
            w = c2 - c1
            s_, t_, _ = np.linalg.solve(np.array([g1.axis, -g2.axis, n / np.linalg.norm(n)]).T, w)
            A = ((c1 + s_ * g1.axis) + (c2 + t_ * g2.axis)) / 2
            s1 = 1.0 if (c1 - A) @ g1.axis >= 0 else -1.0
            s2 = 1.0 if (c2 - A) @ g2.axis >= 0 else -1.0
            P = A + s1 * r2 * g1.axis + s2 * r1 * g2.axis
        u1 = np.cross(a1, P - c1)
        u2 = np.cross(a2, P - c2)
        if u1 @ u1 < 1e-9 or abs(u2 @ u1) < 1e-9:
            return None
        # the places give the direction; the teeth give the amount, however loosely the gears were placed
        return float(np.copysign(r2 / r1, u2 @ u1))

    def _pick_tree_drive(self) -> int | None:
        """A hinge in the motion tree to drive: prefer ones next to the frame that move the most units."""
        a = self.asm
        below: dict[int, int] = {}
        for u in self.parent:
            p = self.parent[u]
            while p is not None:
                below[p[1]] = below.get(p[1], 0) + 1
                p = self.parent.get(p[0])
        best, bk = -1, None
        for k, j in enumerate(a.joints):
            if k not in self.dofs or j.slides or j.ball or j.a not in self.anchor_component:
                continue
            score = below.get(k, 0) + (5 if a.anchor in (j.a, j.b) else 0)
            if score > best:
                best, bk = score, k
        return bk

    def moved_units(self, k: int, angle: float = 0.3, bar: float = 1.5, hits: bool = True) -> int:
        """How many units move when joint k alone is turned by `angle` and the mechanism still closes
        (and, with `hits`, nothing runs into anything). A stuck hinge fails this: its closure error grows in
        proportion to the angle."""
        cancel.check()
        saved = self.drive
        self.reset()
        self.drive = k
        self.data.qpos[self.dofs[k][0]] = angle
        self.theta = angle
        self.solve(iters=40)
        n = 0
        self._crawling = 0                    # loops that move at this pose
        if not self._closure_bad(bar, contact=hits):
            self._crawling = sum(abs(x) > 0.5 for x in self.advances())
            for p in self.poses():
                M = np.array(p).reshape(3, 4)
                if np.abs(M[:, :3] - np.eye(3)).max() > 0.001 or np.abs(M[:, 3]).max() > 0.05:
                    n += 1
        self.drive = saved
        self.reset()
        return n

    def _carry_on(self, prev, now, adr: int, trial: float) -> bool:
        """Repeat the last step's motion. Where every constraint still closes (a gear train turning),
        that is the answer, and a very large model is spared solving for it. Smaller ones are always
        solved: where a build has play, the solver and a repeated step can settle it differently."""
        if prev is None or self.model.nv < LARGE_UNKNOWNS:
            return False
        d = self.data
        step = now - prev
        step[np.abs(step) < 1e-5] = 0.0          # only what really moved: numerical noise must not build up
        d.qpos[:] = np.clip(now + step, self._lo, self._hi)
        d.qpos[adr] = trial
        mujoco.mj_fwdPosition(self.model, d)
        return bool(d.ne) and float(np.abs(d.efc_pos[:d.ne]).max()) < 1e-8       # 0.000025 LDU

    def moving_flags(self) -> list[bool]:
        """Which units moved at all while the drive joint was swept, or a cylinder was worked."""
        if self.drive is None:
            return [bool(x) for x in self._air_moved]
        if self._moved_for != self.drive:
            self.probe(1.0)
        return [bool(x) for x in self._moved | self._air_moved]

    def seen_flags(self) -> list[bool]:
        """Which units a person would see move: far enough in the sweep, or worked by a cylinder. A drive whose
        whole motion is tiny is shown as it is."""
        every = self.moving_flags()
        if self.drive is None:
            return every
        seen = self._seen | self._air_moved
        return [bool(x) for x in seen] if self._seen.any() else every

    def _shifted(self) -> np.ndarray:
        """Units that stand visibly away from where they were built: turned, or their middle moved."""
        ids = np.array([self.body_of_unit[u] for u in range(len(self.asm.units))])
        R = self.data.xmat[ids].reshape(-1, 3, 3)
        now = np.einsum("nij,nj->ni", R, self._centres) + self.data.xpos[ids] / M_PER_LDU
        turned = np.abs(R - np.eye(3)).max((1, 2)) > SEEN_TURN
        return turned | (np.linalg.norm(now - self._centres, axis=1) > SEEN_LDU)

    # -- air cylinders --------------------------------------------------------
    def _slide_id(self, k: int) -> int:
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"j{k}s")

    def extension(self, c: int) -> float:
        """How far cylinder c stands out from fully retracted, in LDU."""
        cyl = self.asm.cylinders[c]
        q = float(self.data.qpos[self.slide_q[cyl.joint]]) / M_PER_LDU
        return self._sign.get(cyl.joint, 1.0) * q - cyl.travel[0]

    def _set_extension(self, c: int, ext: float):
        cyl = self.asm.cylinders[c]
        self.data.qpos[self.slide_q[cyl.joint]] = (self._sign.get(cyl.joint, 1.0) * (ext + cyl.travel[0])
                                                   * M_PER_LDU)

    def set_air(self, n: int, out: bool):
        """Flip control n: its cylinders run out, or home."""
        if 0 <= n < len(self.asm.controls):
            self.air_goal[n] = self.air_state[n] = bool(out)
            self.air_why.pop(n, None)

    def _air_try(self, want: dict[int, float]) -> bool:
        """Move the cylinders in `want` to these extensions and let everything pinned to them follow.
        First everything else holds still; then other cylinders may follow (two may share one arm),
        then the driven joint too, and last cylinders sharing a valve may settle among themselves."""
        d = self.data
        saved = d.qpos.copy()
        others = set(self._held) - set(want)
        tries = [(want, set(), False)]
        if others:
            tries.append((want, others, False))
        if self.drive is not None:
            tries.append((want, others, True))
        if len(want) > 1:
            tries += [({c: want[c]}, set(self._held) - {c}, True) for c in want]
        for held, free, drive_free in tries:
            d.qpos[:] = saved
            for c, ext in held.items():
                self._set_extension(c, ext)
            mask = np.ones(self.model.nv, bool)
            if self.drive is not None and not drive_free:
                mask[self.dofs[self.drive][1]] = False
            mask[[adr for c, adr in self._held.items() if c not in free]] = False
            self.solve(free=np.flatnonzero(mask), iters=30)
            # a cylinder runs to its own end stops: only the linkage can stop it short
            if not self._closure_bad(AIR_CLOSE_LDU, collide=False):
                if drive_free:
                    theta = float(d.qpos[self.dofs[self.drive][0]])
                    if abs(theta - self.theta) > 1e-6:
                        self.theta, self.target = theta, None
                return True
        d.qpos[:] = saved
        mujoco.mj_fwdPosition(self.model, d)
        return False

    def _air_advance(self, seconds: float, step: float | None = None):
        for n, out in list(self.air_goal.items()):
            want, moving = {}, False
            for c in self.asm.controls[n].cylinders:
                if c not in self._held:
                    continue
                cyl = self.asm.cylinders[c]
                now = self.extension(c)
                gap = (cyl.stroke if out else 0.0) - now
                most = step or cyl.stroke / AIR_SECONDS * seconds
                want[c] = now + float(np.clip(gap, -most, most))
                moving |= abs(gap) > 0.05
            if not moving:
                del self.air_goal[n]
                continue
            for part in (1.0, 0.5, 0.2):      # near its limit a linkage still gets a little farther
                if self._air_try({c: self.extension(c) + part * (x - self.extension(c)) for c, x in want.items()}):
                    break
            else:
                self.air_why[n] = self._why
                del self.air_goal[n]
                continue
            if part < 1.0:                    # creeping up on the limit: this is as far as it goes
                self.air_why[n] = "the linkage cannot close any further"
                del self.air_goal[n]

    def probe_controls(self) -> list[dict]:
        """Work every control both ways from the built pose: where each cylinder really gets to,
        what stops it, and which units it moves."""
        out = []
        self._air_moved[:] = False
        for n, ctl in enumerate(self.asm.controls):
            reach = {c: [None, None] for c in ctl.cylinders if c in self._held}
            why, units = {}, np.zeros(len(self.asm.units), bool)
            for side, goal in enumerate((False, True)):
                cancel.check()
                self.reset()
                self.set_air(n, goal)
                for _ in range(200):
                    if n not in self.air_goal:
                        break
                    self._air_advance(0.0, AIR_PROBE_LDU)
                    units |= self._displaced()
                for c in reach:
                    reach[c][side] = self.extension(c)
                if n in self.air_why:
                    why["out" if goal else "in"] = self.air_why[n]
            self._air_moved |= units
            stroke = {c: self.asm.cylinders[c].stroke for c in reach}
            out.append({"reach": {c: [r[0] + self.asm.cylinders[c].travel[0], r[1] + self.asm.cylinders[c].travel[0]]
                                  for c, r in reach.items()},
                        "in_ldu": {c: r[0] for c, r in reach.items()}, "out_ldu": {c: r[1] for c, r in reach.items()},
                        "stroke_ldu": stroke, "units": int(units.sum()), "why": why})
        self.reset()
        return out

    def _displaced(self) -> np.ndarray:
        ids = np.array([self.body_of_unit[u] for u in range(len(self.asm.units))])
        turned = np.abs(self.data.xmat[ids] - np.eye(3).ravel()).max(1) > 0.001
        return turned | (np.abs(self.data.xpos[ids]).max(1) / M_PER_LDU > 0.05)

    def auto_drive(self, candidates: int = 24):
        """Drive a motor's own joint if there is one, else the hinge that sets the most units moving.
        Shocks are held at rest while looking, so that swinging a suspension arm does not count as a
        mechanism. A model with nothing else to turn may still be driven through its suspension."""
        self.lock_springs = True
        try:
            self._auto_drive(candidates)
            if self.drive is None and self.spring_q:
                self.lock_springs = False
                self._auto_drive(candidates)
        finally:
            self.lock_springs = False

    def _auto_drive(self, candidates: int):
        a = self.asm
        for k, j in enumerate(a.joints):
            # a motor or crank that cannot turn here is no use as the default: fall through to the others
            if j.motor and k in self.dofs and max(self.moved_units(k, 0.3, 1.5), self.moved_units(k, 0.1, 0.4)) > 1:
                self.set_drive(k)
                return
        # a set with linear actuators is built around them: show the one that carries the most and can really
        # travel (3 LDU one way or the other, not just a hair before something stops it)
        carries, bk = 1, None
        for k, m, per_rad, _ in self.threads:
            if k in self.dofs:
                n = self._reaches(k, m, per_rad, 3.0)
                if n > carries:
                    carries, bk = n, k
        if bk is not None:
            self.set_drive(bk)
            return
        below: dict[int, int] = {}
        for u in self.parent:
            p = self.parent[u]
            while p is not None:
                below[p[1]] = below.get(p[1], 0) + 1
                p = self.parent.get(p[0])
        ks = [k for k, j in enumerate(a.joints)
              if k in self.dofs and not j.slides and not j.ball and j.a in self.anchor_component]
        ks.sort(key=lambda k: -below.get(k, 0))
        # try the joints with the most hanging off them, then the biggest gear trains, then any engine
        trains: dict[int, int] = {}
        for x, y, _ in self.gear_pairs:
            rx, ry = x, y
            while trains.setdefault(rx, rx) != rx:
                rx = trains[rx]
            while trains.setdefault(ry, ry) != ry:
                ry = trains[ry]
            trains[rx] = ry
        members: dict[int, list[int]] = {}
        for k in trains:
            r = k
            while trains[r] != r:
                r = trains[r]
            members.setdefault(r, []).append(k)
        usable = set(ks)
        geared = [k for g in sorted(members.values(), key=len, reverse=True)
                  for k in [k for k in sorted(g) if k in usable][:3]]
        steering = {r[0] for r in self.racks} | {r.pinion for r in self.rings}
        first = list(dict.fromkeys(ks[:candidates] + geared[:candidates]
                                   + [k for k in ks if a.joints[k].crank or k in steering]))
        chain_wheels = [k for turns in self.loop_turns for k, _ in turns]
        best, bk = 0, None
        engine, ek = 0, None
        able: dict[int, int] = {}           # joints that move something, and how many units

        def reach(k):                      # how far either way this joint still closes
            return sum(bool(self.moved_units(k, side * angle, 1.5)) for angle in (0.2, 0.35, 0.6, 1.2) for side in (1, -1))

        for pos, k in enumerate(first + [k for k in ks if k not in set(first)]):
            # only search further if nothing moves yet; a chain ties joints together, so there look at them all
            if pos >= len(first) and (pos >= 200 or (best > 1 and not chain_wheels)):
                break
            # strict test first; a stiff build that only closes at a small angle still counts
            n = max(self.moved_units(k, 0.3, 1.5), self.moved_units(k, 0.1, 0.4))
            if n > 1:
                able[k] = n
            # a joint that moves at one angle but hits something on its first step would show nothing
            if ((n > best or (chain_wheels and n == best > 1 and reach(k) > reach(bk)))
                    and (self.moved_units(k, 0.03, 0.4) or self.moved_units(k, -0.03, 0.4)) and self._starts(k)):
                best, bk = n, k
            if a.joints[k].crank and n > engine:
                engine, ek = n, k
        if engine > 1 and engine * 3 >= best:      # show the engine, unless something far bigger can move
            bk = ek
        # a crawling chain is worth watching: take a chain wheel when that costs none of the motion
        shown, sk = (0, 0, 0), None
        for k in dict.fromkeys(k for k in chain_wheels if k in usable):
            for angle, bar in ((0.3, 1.5), (0.1, 0.4)):
                n = self.moved_units(k, angle, bar)
                crawling = self._crawling
                if crawling and (n >= best or best <= 1) and (crawling, n) >= shown[:2]:
                    score = (crawling, n, reach(k))
                    if score > shown:
                        shown, sk = score, k
        chosen = bk if sk is None else sk               # None when no joint can really move
        if chosen is not None:
            chosen = self._better_to_watch(chosen, able, set(chain_wheels) & usable)
        self.set_drive(chosen)

    def _watch(self, k: int, whole: bool = False) -> tuple[bool, float, tuple[int, int, int]]:
        """Turn joint k a fair way each direction from rest, as someone watching would see it. Returns whether it
        runs into nothing on the way, the largest share of the model's parts it carries along, and what it moves:
        chains crawling, gears turning, units. With `whole` the turn carries on past a hit, to measure it all."""
        saved, a = self.drive, self.asm
        total = max(1, sum(len(u.parts) for u in a.units))
        clean, share, crawl, gears, units = True, 0.0, 0, 0, 0
        self._carried_chain = False         # it swings what a chain or tread sits on
        self._watched = (0, 0.0)            # most strides reached one way, and the worst gap at a pin on the way
        for side in (1.0, -1.0):
            self.reset()
            self.drive = k
            for stride in range(1, WATCH_STRIDES + 1):
                cancel.check()
                self.theta = side * WATCH_STRIDE_RAD * stride
                self.data.qpos[self.dofs[k][0]] = self.theta
                self.solve(iters=20)
                if self._closure_bad(contact=False):
                    break
                self._watched = (max(self._watched[0], stride), max(self._watched[1], self.loop_error_ldu()))
                if clean and self.collision():
                    clean = False
                    if not whole:
                        break
                moved = np.flatnonzero(self._shifted())
                self._carried_chain |= any(loop.carrier in set(moved.tolist()) for loop in a.loops if loop.wheels)
                parts = [i for u in moved for i in a.units[u].parts]
                share = max(share, len(parts) / total)
                gears = max(gears, sum(i in a.gears for i in parts))
                crawl = max(crawl, sum(abs(x) > 0.5 for x in self.advances()))
                units = max(units, len(moved))
            if not (clean or whole):
                break
        self.drive = saved
        self.reset()
        return clean, share, (int(crawl), int(gears), int(units))

    def _better_to_watch(self, chosen: int, able: dict[int, int], chain_wheels: set) -> int:
        """Keep the chosen drive unless it looks broken (runs into parts, or swings much of the model round) or
        carries a chain about while the chain stands still. Then look for one that runs into nothing, stays in place
        and still shows a mechanism at work: a crawling chain, or at least a third as many pieces."""
        began = time.perf_counter()
        clean, share, first = self._watch(chosen, whole=True)
        seen = first
        broken = not clean or share > WATCH_SHARE
        idle_chain = self._carried_chain and not seen[0]
        if not (broken or idle_chain):
            return chosen
        enough = max(4, able.get(chosen, 0) // 3)
        others = sorted((set(able) | chain_wheels) - {chosen},
                        key=lambda k: (k not in chain_wheels, -able.get(k, 0), k))
        best, pick = None, chosen
        for k in others[:WATCH_TRIES]:
            if time.perf_counter() - began > WATCH_BUDGET_S:
                break
            clean, share, seen = self._watch(k)
            reached, gap = self._watched           # it must really run, with its pins meeting
            if (clean and share <= WATCH_SHARE and reached == WATCH_STRIDES and gap <= WATCH_GAP_LDU
                    and seen[0] >= first[0] and (seen[0] > 0 or (broken and seen[2] >= enough))
                    and (best is None or seen > best) and self._starts(k)):
                best, pick = seen, k
        return pick

    def _starts(self, k: int) -> bool:
        """Whether the sweep can take its first step either way: a test at a larger angle can jump over
        something in the way."""
        saved = self.drive
        free = False
        for angle in (0.03, -0.03):
            self.reset()
            self.drive = k
            self.data.qpos[self.dofs[k][0]] = angle
            self.solve(iters=30)
            if not self._closure_bad():
                free = True
                break
        self.drive = saved
        self.reset()
        return free

    # -- running -----------------------------------------------------------
    def prepare_ground(self, lib):
        from .ground import Ground
        self.ground = Ground(self, lib)
        return self.ground

    def reset(self, *, ground: bool = True):
        self.push, self._pushed = None, []
        self.blocked = None
        self.target = None
        self.theta = 0.0
        self._dir = 1.0
        self.air_goal.clear()
        self.air_state.clear()
        self.air_why.clear()
        mujoco.mj_resetData(self.model, self.data)
        self.model.eq_data[:] = self._built_eq     # locks are made at the built angle
        self._apply_clutches()
        mujoco.mj_fwdPosition(self.model, self.data)
        self._levers = [self._lever_position(i) for i in range(len(self.asm.shifts))]
        self._lever_rest: set = set()    # pairs left crossing by a lever that was swung, which block nothing
        self._rest[:] = 0.0
        self.held = dict.fromkeys(self.held, 0.0)
        if ground and self.ground is not None:
            self.ground.reset()

    # -- clutches and gear shifting ---------------------------------------
    def _slip_ids(self) -> list[int]:
        return [self.clutches.index((x, y)) for x, y, _, _ in self.asm.slips if (x, y) in self.clutches]

    def _engaged(self) -> set[int]:
        a = self.asm
        on = set() if self._slipping else set(self._slip_ids())
        for sh, pos in zip(a.shifts, self.shift_pos):
            if pos in sh.gears:
                pair = (sh.unit, a.part_unit[sh.gears[pos]])
                if pair in self.clutches:
                    on.add(self.clutches.index(pair))
        return on

    def _apply_clutches(self):
        """Switch each lock on or off. One that has just come on holds the parts at their present angle."""
        on = self._engaged()
        fresh = [n for n in on if not self.data.eq_active[self._eq_ids[n]]]
        if fresh:
            mujoco.mj_fwdPosition(self.model, self.data)
        for n, e in enumerate(self._eq_ids):
            self.data.eq_active[e] = n in on
        for n in fresh:
            self._anchor(n)

    def _anchor(self, n: int):
        d, e = self.data, self._eq_ids[n]
        x, y = (self.body_of_unit[u] for u in self.clutches[n])
        at = d.xpos[x] + d.xmat[x].reshape(3, 3) @ self.model.eq_data[e, 0:3]
        self.model.eq_data[e, 3:6] = d.xmat[y].reshape(3, 3).T @ (at - d.xpos[y])

    def _release_slips(self, release: bool):
        self._slipping = release
        self._apply_clutches()

    def _catch(self, i: int):
        """The changeover catch resting on ring i, if it is a separate piece: (unit, point of it on the ring)."""
        sh = self.asm.shifts[i]
        for part, tip in sh.catches:
            u = self.asm.part_unit[part]
            if u >= 0 and u not in (sh.unit, self.asm.anchor):
                return u, tip
        return None

    def _catch_travel(self, i: int):
        """How far along the shaft the catch has carried its point from where it was built (LDU), with the
        point where it is now. Measured in the shaft's own frame, so a gearbox that moves about does not count."""
        unit, tip = self._catch(i)
        sh, d = self.asm.shifts[i], self.data
        c, s = self.body_of_unit[unit], self.body_of_unit[sh.unit]
        at = d.xmat[c].reshape(3, 3) @ (tip * M_PER_LDU) + d.xpos[c]
        if unit in sh.rotary:
            vertices = sh.rotary[unit] @ d.xmat[c].reshape(3, 3).T
            local = (vertices + (d.xpos[c] - d.xpos[s]) / M_PER_LDU) @ d.xmat[s].reshape(3, 3)
            relative = local - sh.centre
            axial = relative @ sh.axis
            near = np.linalg.norm(relative - np.outer(axial, sh.axis), axis=1) < sh.radius + 2.0
            if not near.any():
                return None, at
            edge = axial[near]
            return float((edge.min() + edge.max()) / 2 - (tip - sh.centre) @ sh.axis), at
        local = d.xmat[s].reshape(3, 3).T @ (at - d.xpos[s]) / M_PER_LDU
        return float((local - tip) @ sh.axis), at

    def _lever_position(self, i: int):
        """The ring position the catch is pointing at now, or None if there is no catch."""
        if self._catch(i) is None:
            return None
        moved = self._catch_travel(i)[0]
        if moved is None:
            return None
        offsets = self.asm.shifts[i].offsets
        return min(offsets, key=lambda p: abs(offsets[p] - moved))

    def _move_lever(self, i: int):
        """Swing ring i's catch to match the ring, taking its linkage along, if the linkage allows.
        The catch finds its own pivot: all that is asked is where its point on the ring should end up."""
        catch = self._catch(i)
        if catch is None or catch[0] in self.asm.shifts[i].rotary:
            return
        m, d = self.model, self.data
        sh = self.asm.shifts[i]
        want = sh.offsets[self.shift_pos[i]]
        c, s = self.body_of_unit[self._catch(i)[0]], self.body_of_unit[sh.unit]
        free = np.ones(m.nv, bool)
        if self.drive is not None:
            free[self.dofs[self.drive][1]] = False
        saved = d.qpos.copy()
        mujoco.mj_fwdPosition(m, d)
        start = self._catch_travel(i)[0]
        jc, js = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for step in range(1, 25):
            mujoco.mj_fwdPosition(m, d)
            moved, at = self._catch_travel(i)
            goal = start + (want - start) * min(step / 6, 1.0)
            ne = d.ne
            if step > 6 and abs(moved - want) < 0.2 and (not ne or np.abs(d.efc_pos[:ne]).max() < SETTLED_M):
                break
            J = np.zeros((ne + 1, m.nv))
            for r in range(ne):
                a0, n = d.efc_J_rowadr[r], d.efc_J_rownnz[r]
                J[r, d.efc_J_colind[a0:a0 + n]] = d.efc_J[a0:a0 + n]
            mujoco.mj_jac(m, d, jc, None, at, c)
            mujoco.mj_jac(m, d, js, None, at, s)
            J[ne] = (d.xmat[s].reshape(3, 3) @ sh.axis) @ (jc - js)
            res = np.append(d.efc_pos[:ne], (moved - goal) * M_PER_LDU)
            A = J[:, free] * self._sc[free]
            H = A.T @ A
            H.flat[::len(H) + 1] += 1e-9 * max(float((A * A).sum()) / len(H), 1e-30)
            dq = np.zeros(m.nv)
            dq[free] = -np.linalg.solve(H, A.T @ res) * self._sc[free]
            big = np.abs(dq).max()
            if big > 0.2:
                dq *= 0.2 / big
            d.qpos[:] = np.clip(d.qpos + dq, self._lo, self._hi)
        self.solve(iters=25)
        if self._closure_bad(collide=False) or abs(self._catch_travel(i)[0] - want) > 3.0:
            d.qpos[:] = saved
        mujoco.mj_fwdPosition(m, d)

    def settle_levers(self):
        """After a reset, put every catch back where its ring is."""
        for i, sh in enumerate(self.asm.shifts):
            if self.shift_pos[i] != sh.built:
                self._move_lever(i)
        self._lever_rest = self._crossing_pairs() if self.asm.slips else set()
        self._levers = [self._lever_position(i) for i in range(len(self.asm.shifts))]

    def shift(self, i: int, pos: int) -> dict | None:
        """Move driving ring i to a position while the mechanism stays where it is.
        Returns the new sweep of the drive joint, or None if nothing changed."""
        if not (0 <= i < len(self.asm.shifts)) or pos not in self.asm.shifts[i].offsets or pos == self.shift_pos[i]:
            return None
        qpos, locks = self.data.qpos.copy(), self.model.eq_data.copy()
        on = self.data.eq_active.copy()
        theta, target, direction = self.theta, self.target, self._dir
        self.shift_pos[i] = pos
        report = self.probe(1.0)                    # what the drive can do now
        self.data.qpos[:] = qpos
        self.model.eq_data[:] = locks
        self.data.eq_active[:] = on                 # locks that stay on keep their angle
        self._slipping = False
        self._apply_clutches()
        self.theta, self.target, self._dir = theta, target, direction
        if self.range is not None and not self.range[0] <= theta <= self.range[1]:
            self.range = (self.range[0] + theta, self.range[1] + theta)
        self._move_lever(i)
        mujoco.mj_fwdPosition(self.model, self.data)
        self._levers = [self._lever_position(n) for n in range(len(self.asm.shifts))]
        self._lever_rest = self._crossing_pairs() if self.asm.slips else set()
        return report

    def restore_shifts(self):
        self.shift_pos = [sh.built for sh in self.asm.shifts]

    def ring_offsets(self) -> dict[int, list[float]]:
        """Per sliding ring part: how far it has moved along its shaft, in the built frame (LDU)."""
        return {p: [round(float(x), 3) for x in sh.axis * sh.offsets[pos]]
                for sh, pos in zip(self.asm.shifts, self.shift_pos) for p in sh.parts}

    def set_drive(self, k: int | None):
        self.blocked = None
        self.drive = k if (k in self.dofs) else None
        # whatever is being driven cannot also be held
        self.held = {(x, side): v for (x, side), v in self.held.items()
                     if set(self.diffs[x]["chains"][side] or ()) - {self.drive}}

    # -- differentials ---------------------------------------------------------
    def diff_angles(self) -> list[list]:
        """Per differential: how far the housing, left side and right side have turned (rad)."""
        q = self.data.qpos
        return [[None if t is None else float(t[1] @ q[t[2]]) for t in df["angle"]] for df in self.diffs]

    def hold(self, x: int, side: int, on: bool) -> bool:
        """Hold one side of a differential (1 left, 2 right) where it is, or let it go. False when
        holding it would stop the drive."""
        key = (x, side)
        if not on:
            self.held.pop(key, None)
            return True
        rows = self.diffs[x]["angle"][side]
        if rows is None or not set(self.diffs[x]["chains"][side] or ()) - {self.drive}:
            return False
        saved, rest = self.data.qpos.copy(), self._rest.copy()
        self.held[key] = float(rows[1] @ saved[rows[2]])
        if self.drive is not None:
            self.data.qpos[self.dofs[self.drive][0]] += 0.1
        self.solve(iters=30)
        ok = self._gear_error() <= GEAR_SLIP_RAD
        self.data.qpos[:] = saved
        self._rest[:] = rest
        mujoco.mj_fwdPosition(self.model, self.data)
        if not ok:
            del self.held[key]
        return ok

    def _holds(self) -> list[tuple]:
        return [(*self.diffs[x]["angle"][side], value) for (x, side), value in self.held.items()]

    def _gear_error(self) -> float:
        """The worst disagreement (rad) in any gear train, differential or held side."""
        d = self.data
        locks = 3 * sum(bool(d.eq_active[e]) for e in self._eq_ids)     # clutch locks follow the loop pins
        gear = d.efc_pos[min(d.ne, self.connect_rows + locks):d.ne - self.thread_rows - self.rack_rows]
        worst = float(np.abs(gear).max()) if len(gear) else 0.0
        return max([worst] + [abs(float(c @ d.qpos[q]) - v) for _, c, q, v in self._holds()])

    # The mechanism is solved geometrically, not simulated: the driven joint is set and every
    # other joint is found by Gauss-Newton on the loop and gear constraints. It cannot jam,
    # oscillate or drift, and it reports its own residual.
    # -- collisions -----------------------------------------------------------
    COLLIDE_TOL_M = 0.5 * M_PER_LDU      # touching is fine; sinking in by more than 0.5 LDU is a hit

    def _build_collision(self, xml: str):
        """A second model of the same bodies and joints carrying each part's convex hull.
        Units joined to each other never collide (pins pass through holes); pairs that already
        overlap in the finished build are exempt (hulls of concave parts overlap at rest)."""
        cancel.check()
        a = self.asm
        root = ET.fromstring(xml)
        eq = root.find("equality")
        if eq is not None:
            root.remove(eq)
        asset = ET.SubElement(root, "asset")
        bodies = {b.get("name"): b for b in root.iter("body")}
        rng = np.random.default_rng(0)
        dropped: set[int] = set()
        meshes: list[tuple[int, int]] = []
        stretchy = {sp.part for s in self.shocks.values() for sp in s.springs}   # they give way
        # Hoses and tracks are only drawn, never moved, so whatever carries them would run into them. In an
        # actuator model the input shafts turn many times over, buried among gears and bearings: parts that
        # only spin where they are cannot truly run into anything, so a tight fit must not stop the actuator.
        unjudged = set(a.flexible) if a.actuators else set()
        if self.threads:
            screws = {a.joints[k].b if a.joints[k].a == guide else a.joints[k].a for k, _, _, guide in self.threads}
            spinning = screws | {u for j in a.joints if not (j.ball or j.prismatic or j.slides)
                                 for u in (j.a, j.b) if u != a.anchor and self._centred(u, j)}
            for u in spinning:
                unjudged.update(a.units[u].parts)
        for u, un in enumerate(a.units):
            for pi in un.parts:
                v = a.wverts[pi]
                if len(v) < 8 or pi in a.hoses or pi in stretchy or pi in unjudged:
                    continue
                v = _distinct(np.round(v * M_PER_LDU, 5))
                if len(v) > 240:
                    ext = set(np.argmax(v @ _HULL_DIRS.T, axis=0).tolist())
                    pick = set(rng.choice(len(v), 240, replace=False).tolist()) | ext
                    v = v[sorted(pick)]
                meshes.append((u, pi))
                SubElement(asset, "mesh", name=f"m{pi}", inertia="shell",
                           vertex=" ".join(map("%.5f".__mod__, v.ravel().tolist())))
        for _ in range(40):                       # drop parts whose hull MuJoCo cannot build (flat, degenerate)
            root2 = ET.fromstring(ET.tostring(root))
            asset2 = root2.find("asset")
            bodies2 = {b.get("name"): b for b in root2.iter("body")}
            for u, pi in meshes:
                if pi in dropped:
                    continue
                SubElement(bodies2[f"u{u}"], "geom", type="mesh", mesh=f"m{pi}", contype="1", conaffinity="1",
                           mass="1e-9", group="3")
            gone = {f"m{pi}" for pi in dropped}
            for m in [m for m in asset2 if m.get("name") in gone]:
                asset2.remove(m)
            contact = SubElement(root2, "contact")
            pairs = [(j.a, j.b) for j in a.joints] + list(a.snug)
            for k, m, _, guide in self.racks + self.threads:   # a pinion and its rack, a screw and its
                                                              # piston, are meant to touch
                ends = [u for u in (a.joints[k].a, a.joints[k].b, a.joints[m].a, a.joints[m].b) if u != guide]
                pairs.append((ends[0], ends[-1]))
            for r in self.rings:                      # so are a gear and the ring it drives
                gear, ring = a.joints[r.pinion], a.joints[r.ring]
                pairs.append((gear.b if gear.a == r.carrier else gear.a, ring.b if ring.a == r.base else ring.a))
            for df in a.diffs:                   # so are the gears inside a differential
                inside = {df.h, df.g, *df.out, *(a.part_unit[a.gears[k].part] for k in df.sats)} - {None, -1}
                pairs += [(x, y) for x in inside for y in inside if x < y]
            pairs += self.clutches                   # a locked clutch is one inside the other
            for x, y in dict.fromkeys((min(p), max(p)) for p in pairs):
                if x != y:
                    SubElement(contact, "exclude", body1=f"u{x}", body2=f"u{y}")
            try:
                self.cmodel = mujoco.MjModel.from_xml_string(ET.tostring(root2, "unicode"))
                break
            except ValueError as e:
                import re as _re
                m = _re.search(r"m(\d+)", str(e))
                if not m or int(m.group(1)) in dropped:
                    self.cmodel = None
                    break
                dropped.add(int(m.group(1)))
        else:
            self.cmodel = None
        self.cdata = mujoco.MjData(self.cmodel) if self.cmodel is not None else None
        self._surface: dict[int, np.ndarray] = {}
        self._beside: dict[tuple[int, int], bool] = {}
        self._baseline_hits: set = set()
        self._baseline_hits = set(self._hits(np.zeros(self.model.nq))) if self.cmodel is not None else set()

    def _hits(self, qpos: np.ndarray) -> dict:
        """Body pairs whose hulls are sunk into each other by more than the tolerance at this pose,
        with the pairs of shapes responsible."""
        cm, cd = self.cmodel, self.cdata
        cd.qpos[:] = qpos
        mujoco.mj_fwdPosition(cm, cd)
        out: dict = {}
        for i in range(cd.ncon):
            c = cd.contact[i]
            if c.dist < -self.COLLIDE_TOL_M:
                pair = tuple(sorted((int(cm.geom_bodyid[c.geom1]), int(cm.geom_bodyid[c.geom2]))))
                out.setdefault(pair, set()).add((int(c.geom1), int(c.geom2)))
        return out

    def _neighbours(self, g: int, h: int) -> bool:
        """Whether the parts behind two hulls were built right beside each other."""
        key = (min(g, h), max(g, h))
        if key not in self._beside:
            u, v = (self.asm.wverts[self._part_of(x)][::2] for x in key)
            reach = PUSH_NEIGHBOUR_LDU
            u = u[np.all((u >= v.min(0) - reach) & (u <= v.max(0) + reach), axis=1)]
            v = v[np.all((v >= u.min(0) - reach) & (v <= u.max(0) + reach), axis=1)] if len(u) else v[:0]
            self._beside[key] = bool(len(v)) and any(
                ((u[i:i + 400, None] - v[None]) ** 2).sum(-1).min() < reach ** 2 for i in range(0, len(u), 400))
        return self._beside[key]

    def _part_of(self, geom: int) -> int:
        cm = self.cmodel
        return int(mujoco.mj_id2name(cm, mujoco.mjtObj.mjOBJ_MESH, int(cm.geom_dataid[geom]))[1:])

    def _placed(self, geom: int) -> np.ndarray:
        """The real surface of the part behind a hull, at the pose last given to the collision model."""
        cm = self.cmodel
        part = self._part_of(geom)
        if part not in self._surface:
            self._surface[part] = self.asm.surface(part)
        b = int(cm.geom_bodyid[geom])
        return self._surface[part] @ self.cdata.xmat[b].reshape(3, 3).T + self.cdata.xpos[b] / M_PER_LDU

    def _crossing(self, known: set | tuple = (), sink: float | None = None):
        """Every new body pair in collision at the current pose, with the two parts that cross.
        Pairs listed in `known` are not looked at again. `sink` (LDU) overrides how far surfaces
        must run through each other to count, and then parts built side by side may slide past."""
        if self.cmodel is None:
            return
        for pair, shapes in self._hits(self.data.qpos).items():
            if pair in self._baseline_hits or pair in known:
                continue
            # a hull fills in every hollow, so it only raises the question: the real surfaces answer it
            for g, h in shapes:
                if sink and self._neighbours(g, h):
                    continue
                if cross(self._placed(g), self._placed(h), sink or self.COLLIDE_TOL_M / M_PER_LDU):
                    yield pair, (self._part_of(g), self._part_of(h))
                    break

    def _crossing_pairs(self) -> set:
        """Every new body pair whose real surfaces cross at the current pose."""
        return {pair for pair, _ in self._crossing()}

    def collision(self, sink: float | None = None, also: set | tuple = ()) -> tuple | None:
        """A new body pair in collision at the current pose, else None. `sink` (LDU) overrides how
        far surfaces must run through each other to count. Pairs in `also` are not news."""
        return next((pair for pair, _ in self._crossing(also, sink)), None)

    def passing(self, qpos: np.ndarray, most: int = 80) -> list[dict]:
        """Classified part pairs at the displayed pose, on working data owned by the marker thread."""
        if self._marking is None:
            self._marking = (mujoco.MjData(self.model), SurfaceHits(self.asm))
        data, marker = self._marking
        data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, data)
        hits = marker.at(data.xmat[self._body_ids], data.xpos[self._body_ids] / M_PER_LDU)
        return list(islice(hits, most))

    def touching(self, most: int = 4) -> list[tuple[int, int]]:
        """The parts crossing one another at the current pose, at most `most` pairs."""
        return [parts for _, parts in islice(self._crossing(), most)]

    def _part_names(self, body_id: int) -> str:
        name = mujoco.mj_id2name(self.cmodel, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
        u = int(name[1:]) if name.startswith("u") else -1
        ids = sorted({self.asm.parts[i].name.replace(".dat", "") for i in self.asm.units[u].parts})[:2] if 0 <= u < len(self.asm.units) else []
        return "/".join(ids)

    def _plan(self, ne: int, mask: np.ndarray) -> "_Plan":
        """Split the equations into groups that share no unknown. Each group is solved on its own,
        and a group that already closes is not solved at all."""
        d = self.data
        count = d.efc_J_rownnz[:ne]
        start = d.efc_J_rowadr[:ne]
        used = d.efc_J_colind[:int(start[-1] + count[-1])]
        shaft = self.drive in self._spins
        steps = self._sc_shaft if shaft else self._sc
        key = (shaft, mask.tobytes())
        plan = self._plans.get(key)
        if plan is not None and np.array_equal(plan.count, count) and np.array_equal(plan.used, used):
            return plan
        at = np.repeat(start - np.cumsum(count) + count, count) + np.arange(int(count.sum()))
        row = np.repeat(np.arange(ne), count)
        col = d.efc_J_colind[at].copy()
        keep = mask[col]
        at, row, col = at[keep], row[keep], col[keep]
        root = list(range(self.model.nv))

        def find(x):
            while root[x] != x:
                root[x] = root[root[x]]
                x = root[x]
            return x

        rows_l, cols_l = row.tolist(), col.tolist()
        for i in range(1, len(cols_l)):
            if rows_l[i] == rows_l[i - 1]:
                a, b = find(cols_l[i - 1]), find(cols_l[i])
                if a != b:
                    root[b] = a
        group = np.array([find(c) for c in cols_l], dtype=int)
        order = np.argsort(group, kind="stable")
        cuts = np.flatnonzero(np.diff(group[order])) + 1
        blocks = []
        for entries in (np.split(order, cuts) if len(order) else []):
            rows, local_row = np.unique(row[entries], return_inverse=True)
            cols, local_col = np.unique(col[entries], return_inverse=True)
            blocks.append((rows, cols, entries, local_row * len(cols) + local_col))
        every = np.concatenate([b[0] for b in blocks]) if blocks else np.zeros(0, int)
        firsts = np.cumsum([0] + [len(b[0]) for b in blocks[:-1]]) if blocks else np.zeros(0, int)
        owner = np.full(self.model.nv, -1)
        for b, block in enumerate(blocks):
            owner[block[1]] = b
        plan = _Plan(count.copy(), used.copy(), at, steps[col], blocks, every, firsts.astype(int), owner)
        self._plans[key] = plan
        return plan

    def _sparse_normal(self, plan: _Plan, group: int) -> list[_NormalRows] | None:
        if self._normal_plan is not plan:
            self._normal_plan = plan
            self._normal_blocks.clear()
        if group in self._normal_blocks:
            return self._normal_blocks[group]
        self._normal_blocks[group] = None
        rows, cols, _, flat = plan.blocks[group]
        size = len(cols)
        if size < SPARSE_NORMAL_MIN_COLS:
            return None

        # Rows that touch the same joints can multiply in a much narrower matrix.
        row, col = np.divmod(flat, size)
        counts = np.bincount(row, minlength=len(rows)).astype(np.int64)
        if 16 * int(counts @ counts) >= len(rows) * size * size:
            return None
        starts = np.cumsum(counts) - counts
        by_cols: dict[bytes, list[int]] = {}
        for i, (start, count) in enumerate(zip(starts, counts)):
            by_cols.setdefault(col[start:start + count].tobytes(), []).append(i)
        result = []
        for indices in by_cols.values():
            these = np.array(indices)
            at = starts[these[0]]
            width = counts[these[0]]
            result.append(_NormalRows(these, col[at:at + width].copy(), starts[these, None] + np.arange(width)))
        self._normal_blocks[group] = result
        return result

    def solve(self, free: list[int] | None = None, iters: int = 25, tol: float = 1e-9, *,
              sparse_normal: bool = False) -> bool:
        """Move the free joints onto the constraint manifold. Return whether sparse products ran."""
        cancel.check()
        m, d = self.model, self.data
        mask = np.zeros(m.nv, bool)
        if free is None:
            mask[:] = True
            if self.drive is not None:
                mask[self.dofs[self.drive][1]] = False
            mask[list(self._held.values())] = False
        else:
            mask[free] = True
        if self.lock_springs:
            mask[self._springs] = False
        mask[self._pushed] = False
        soft = np.zeros(m.nv, bool)             # free to give, but drawn back to rest (shocks, mostly)
        soft[self._drawn] = mask[self._drawn]
        softq = self._qadr[soft]
        want = self._rest_q[softq]
        unknowns = int(mask.sum())
        if not unknowns:
            mujoco.mj_fwdPosition(m, d)
            return False
        used_sparse = False
        before = pulled = None              # each group's error, and shock pull, at the previous step
        holds = self._holds()
        for _ in range(iters):
            mujoco.mj_fwdPosition(m, d)
            ne = d.ne
            if ne == 0:
                if len(softq) and np.abs(d.qpos[softq] - want).max() > 0:
                    d.qpos[softq] = want
                    mujoco.mj_fwdPosition(m, d)
                break
            r = d.efc_pos[:ne]
            off = [float(c @ d.qpos[q]) - v for _, c, q, v in holds]
            resting = not len(softq) or np.abs(d.qpos[softq] - want).max() < SPRING_REST_M
            if resting and np.abs(r).max() < tol and max(map(abs, off), default=0.0) < tol:
                break
            plan = self._plan(ne, mask)
            values = d.efc_J[plan.at] * plan.scale          # the non-zero entries only
            damping = 1e-9 * max(float(values @ values) / unknowns, 1e-30)
            dq = np.zeros(m.nv)
            if plan.blocks:
                worst = np.maximum.reduceat(np.abs(r[plan.rows]), plan.firsts)
                extra: dict[int, list] = {}         # rows of our own, filed under the group they belong to
                if holds or self._planets:
                    wanted = [(adr, c, miss, 1.0) for (adr, c, _, _), miss in zip(holds, off)]
                    # a differential that nothing else decides turns as one block
                    wanted += [(adr, c, float(c @ d.qpos[q]) - self._rest[x], STILL_PLANET)
                               for x, (adr, c, q) in enumerate(self._planets)]
                    for adr, c, miss, weight in wanted:
                        live = plan.group[adr] >= 0
                        if not live.any():
                            continue
                        b = int(plan.group[adr][live][0])
                        live &= plan.group[adr] == b
                        extra.setdefault(b, []).append((adr[live], c[live], miss, weight))
                        if weight == 1.0:
                            worst[b] = max(worst[b], abs(miss))
                open_ = worst >= tol
                if before is not None and len(before) == len(worst):
                    # a group that has stopped improving, far inside a hair's width, is as closed as it gets
                    open_ &= (worst >= SETTLED_M) | (worst < 0.9 * before)
                before = worst
                if not resting:
                    held = [cols[soft[cols]] for _, cols, _, _ in plan.blocks]
                    pull = np.array([np.abs(d.qpos[self._qadr[c]] - self._rest_q[self._qadr[c]]).max() if len(c) else 0.0
                                     for c in held])
                    giving = pull >= SPRING_REST_M          # and still on its way back
                    if pulled is not None and len(pulled) == len(pull):
                        giving &= pull < 0.98 * pulled
                    pulled = pull
                    open_ |= giving
                    loose = np.setdiff1d(np.flatnonzero(soft), np.concatenate(held))
                    d.qpos[self._qadr[loose]] = self._rest_q[self._qadr[loose]]   # nothing holds these off rest
                if not open_.any():
                    break
                steps = self._sc_shaft if self.drive in self._spins else self._sc
                for b in np.flatnonzero(open_):
                    rows, cols, entries, flat = plan.blocks[b]
                    rows_extra = extra.get(int(b), ())
                    sparse = self._sparse_normal(plan, int(b)) if sparse_normal else None
                    miss = r[rows]
                    if sparse is None:
                        J = np.zeros(len(rows) * len(cols))
                        J[flat] = values[entries]
                        J = J.reshape(len(rows), len(cols))
                        for adr, c, gap, weight in rows_extra:
                            line = np.zeros(len(cols))
                            line[np.searchsorted(cols, adr)] = weight * c * steps[adr]
                            J = np.vstack([J, line])
                            miss = np.append(miss, weight * gap)
                        H, g = J.T @ J, J.T @ miss
                    else:
                        used_sparse = True
                        H = np.zeros((len(cols), len(cols)))
                        g = np.zeros(len(cols))
                        group_values = values[entries]
                        for submatrix in sparse:
                            submatrix.add_products(H, g, group_values, miss)
                        for adr, c, gap, weight in rows_extra:
                            at = np.searchsorted(cols, adr)
                            line = weight * c * steps[adr]
                            H[np.ix_(at, at)] += line[:, None] * line
                            g[at] += line * (weight * gap)
                    # Light damping selects the smallest step that closes the loops.
                    H.flat[::len(cols) + 1] += damping
                    at = np.flatnonzero(soft[cols])
                    if len(at):                 # one weak equation each: be at rest
                        q = self._qadr[cols[at]]
                        H[at, at] += SPRING_PULL ** 2
                        g[at] += SPRING_PULL ** 2 * (d.qpos[q] - self._rest_q[q])
                    dq[cols] = -np.linalg.solve(H, g) * steps[cols]
            big = np.abs(dq).max()
            if big > 0.3:
                dq *= 0.3 / big
            d.qpos[:] = np.clip(d.qpos + dq, self._lo, self._hi)
        mujoco.mj_fwdPosition(m, d)
        for x, (_, c, q) in enumerate(self._planets):
            now = float(c @ d.qpos[q])
            if abs(now - self._rest[x]) > PLANET_GIVE:  # something made the small gears turn: rest there now
                self._rest[x] = now
        return used_sparse

    # -- pushing the suspension by hand ---------------------------------------
    def live_shocks(self) -> dict[int, dict]:
        """The shocks that can give in the built pose: which way, how far, and what that moves."""
        if self._live is None:
            keep = self.data.qpos.copy()            # asking must not disturb the pose on screen
            rest = self._origin = self.model.qpos0.copy()
            self._live = {}
            for k, s in self.shocks.items():
                way, travel = (-1.0, s.inward) if s.inward >= s.outward else (1.0, s.outward)
                if travel < 1.0 or k not in self.spring_q:
                    continue
                if self._squeeze({k: way * travel * PUSH_TRY}, rest):
                    self._live[k] = {"way": way, "travel": travel, "units": self._carried()}
            self._pose(keep)
        return self._live

    def _carried(self) -> list[int]:
        """The units a hand would see move: some corner of their box has shifted by half an LDU."""
        out = []
        for u, un in enumerate(self.asm.units):
            v = [self.asm.wverts[p] for p in un.parts if len(self.asm.wverts[p])]
            if not v:
                continue
            lo, hi = np.min([x.min(0) for x in v], axis=0), np.max([x.max(0) for x in v], axis=0)
            box = np.array([[(lo, hi)[i >> k & 1][k] for k in range(3)] for i in range(8)])
            b = self.body_of_unit[u]
            now = box @ self.data.xmat[b].reshape(3, 3).T + self.data.xpos[b] / M_PER_LDU
            if np.abs(now - box).max() > 0.5:
                out.append(u)
        return out

    def sprung_units(self) -> list[int]:
        return sorted({u for v in self.live_shocks().values() for u in v["units"]})

    def _squeeze(self, change: dict[int, float], start: np.ndarray, iters: int = 40) -> bool:
        """From the pose `start`, change the length of these shocks (LDU) and settle everything
        else. False if the mechanism cannot follow."""
        d = self.data
        d.qpos[:] = start
        for k, by in change.items():
            adr, _, sense = self.spring_q[k]
            d.qpos[adr] = start[adr] + sense * by * M_PER_LDU
        self._pushed = [self.spring_q[k][1] for k in change]
        # sliding axles stay where they were unless the stroke really needs them to move
        self._rest_q, self._drawn = self._origin, np.concatenate([self._springs, self._slides])
        # a hand is on the model, not the motor: the driven joint turns if the suspension needs it to
        driven, self.drive = self.drive, None
        self.solve(iters=iters)
        self.drive = driven
        self._pushed = []
        self._rest_q, self._drawn = np.zeros(self.model.nq), self._springs
        return not self._closure_bad(sink=PUSH_SINK_LDU)

    def _pose(self, qpos: np.ndarray):
        self.data.qpos[:] = qpos
        mujoco.mj_fwdPosition(self.model, self.data)

    def _where(self, unit: int, local: np.ndarray) -> np.ndarray:
        b = self.body_of_unit[unit]
        return self.data.xmat[b].reshape(3, 3) @ local + self.data.xpos[b] / M_PER_LDU

    # -- grabbing a part and dragging it ---------------------------------------
    def _spot_rate(self, k: int, unit: int, local: np.ndarray) -> np.ndarray | None:
        """How fast the spot `local` on `unit` moves (LDU per radian) when joint k turns from the pose it is in
        now; None when k cannot turn either way from here. A small turn first; at a dead centre (a piston at
        the top of its stroke) the spot hardly moves for it, so a larger turn is measured. The pose is left
        exactly as it was."""
        start, saved, target = self.data.qpos.copy(), self.drive, self.target
        adr = self.dofs[k][0]
        try:
            self.drive = k
            was = self._where(unit, local)
            found = None
            for step in (0.02, 0.3):
                for s in (step, -step):
                    self.data.qpos[:] = start
                    self.data.qpos[adr] = start[adr] + s
                    self.solve(iters=20)
                    if not self._closure_bad(contact=False):
                        found = (self._where(unit, local) - was) / s
                        break
                if found is not None and float(np.linalg.norm(found)) > 2.0:
                    break
            return found
        finally:
            self.drive, self.target = saved, target
            self._pose(start)

    def grab_options(self, unit: int, local, most: int = 40) -> list[dict]:
        """The joints a hand on this spot could turn, from the pose now, and how the spot moves for each: the
        joints between its piece and the frame first, then the drive in use, then the nearest other joints
        (a piston pushes a crank that is not between it and the frame). Only joints that really move it."""
        local = np.asarray(local, float)
        able = [k for k in self.dofs if not self.asm.joints[k].ball
                and not self.asm.joints[k].slides and not self.asm.joints[k].prismatic]
        chain, up = [], self.parent.get(unit)
        while up is not None:
            if up[1] in able:
                chain.append(up[1])
            up = self.parent.get(up[0])
        spot = self._where(unit, local)
        rest = sorted((k for k in able if k not in chain),
                      key=lambda k: float(np.linalg.norm(self.asm.joints[k].pivot - spot)))
        order = list(dict.fromkeys(chain + ([self.drive] if self.drive in able else []) + rest))[:most]
        out = []
        for k in order:
            cancel.check()
            v = self._spot_rate(k, unit, local)
            if v is not None and float(np.linalg.norm(v)) > 2.0:     # at least 2 LDU per radian, a visible motion
                out.append({"joint": k, "rate": [round(float(x), 3) for x in v], "between": k in chain})
        return out

    def hold_drive(self, k: int) -> dict | None:
        """Make k the drive without moving anything: a new drive's range is measured from the built pose (as the
        drive list does) and the mechanism is put back where it was, with the hand holding it there. Returns
        the new sweep, or None when k was already the drive."""
        start = self.data.qpos.copy()
        probe = None
        if k != self.drive:
            self.set_drive(k)
            self.range = None
            probe = self.probe(1.0)
        self._pose(start)
        self.theta = float(start[self.dofs[k][0]])
        self.target, self.speed = self.theta, 0.0
        return probe

    def spot_local(self, unit: int, point) -> list[float]:
        """A point (LDU, in the model as it stands now) in the frame of the unit it is on."""
        b = self.body_of_unit[unit]
        R = self.data.xmat[b].reshape(3, 3)
        return [float(x) for x in R.T @ (np.asarray(point, float) - self.data.xpos[b] / M_PER_LDU)]

    def spot_now(self, unit: int, local) -> list[float]:
        return [float(x) for x in self._where(unit, np.asarray(local, float))]

    def start_push(self, unit: int | None = None, point=None) -> dict:
        """Get ready to push on `unit` at `point` (where it is now, LDU), or on every shock at once.
        The whole stroke is worked out now, from this pose; squashing then moves along it, and letting
        go returns by the same road to exactly where things were."""
        self.end_push()
        live = self.live_shocks()
        if not live:
            return {"ok": False, "why": "no shock absorber here can give"}
        start = self._origin = self.data.qpos.copy()
        local = None
        if unit is not None and point is not None:
            self._pose(start)
            b = self.body_of_unit[unit]
            local = self.data.xmat[b].reshape(3, 3).T @ (np.asarray(point, float) - self.data.xpos[b] / M_PER_LDU)
        known = self._baseline_hits
        if self.cmodel is not None:             # parts already touching in this pose are not a new collision
            self._baseline_hits = known | set(self._hits(start))
        try:
            reach: dict[int, float] = {}
            near = {k: v for k, v in live.items() if unit in v["units"]}     # only these can carry that spot
            for k, v in (near or live).items():
                self._pose(start)
                was = None if local is None else self._where(unit, local)
                if self._squeeze({k: v["way"] * v["travel"] * PUSH_TRY}, start):
                    reach[k] = 0.0 if was is None else float(np.linalg.norm(self._where(unit, local) - was))
            if not reach:
                return {"ok": False, "why": self._why or "the suspension cannot move from here"}
            top = max(reach.values())
            # the shocks that carry the pushed spot; a push on the frame presses on all of them
            chosen = [k for k, r in reach.items() if top < 0.5 or r >= 0.4 * top]
            steps = int(np.clip(np.ceil(max(live[k]["travel"] for k in chosen) / PUSH_STEP_LDU), 8, 64))
            path, pose = [start], start
            moving = list(chosen)
            while len(path) <= steps and moving:
                want = {k: (live[k]["way"] * live[k]["travel"] / steps if k in moving else 0.0) for k in chosen}
                if self._squeeze(want, pose, 30):
                    pose = self.data.qpos.copy()
                    path.append(pose)
                    continue
                # one corner has hit its stop: find it, hold it there and let the others go on
                stuck = next((k for k in moving if len(moving) > 1 and
                              self._squeeze({**want, k: 0.0}, pose, 30)), None)
                if stuck is None:
                    break
                moving.remove(stuck)
        finally:
            self._baseline_hits = known
            self._pose(start)
        if len(path) < 2:
            return {"ok": False, "why": self._why or "the suspension cannot move from here"}
        move = None
        if local is not None:
            was = self._where(unit, local)
            self._pose(path[-1])
            move = [float(x) for x in self._where(unit, local) - was]
            self._pose(start)
        damped = any(self.shocks[k].damped for k in chosen)
        self.push = {"path": path, "at": 0.0, "goal": 0.0, "release": False, "damped": damped}
        return {"ok": True, "move": move, "shocks": chosen, "stroke": (len(path) - 1) / steps}

    def squash(self, amount: float):
        if self.push:
            self.push["goal"], self.push["release"] = float(np.clip(amount, 0.0, 1.0)), False

    def release(self):
        if self.push:
            self.push["goal"], self.push["release"] = 0.0, True

    def end_push(self):
        """Put everything back where it was before the push, at once."""
        if self.push:
            self._pose(self.push["path"][0])
            self.push = None

    def _push_step(self, seconds: float):
        p = self.push
        rate = 7.0 if p["damped"] else 14.0
        p["at"] += (p["goal"] - p["at"]) * min(1.0, rate * seconds)
        if abs(p["goal"] - p["at"]) < 0.002:
            p["at"] = p["goal"]
        if p["release"] and p["at"] == 0.0:
            self.end_push()
            return
        path = p["path"]
        s = p["at"] * (len(path) - 1)
        i = min(int(s), len(path) - 2)
        self._pose(path[i] + (path[i + 1] - path[i]) * (s - i))

    def shortened_ldu(self) -> dict[int, float]:
        """How much shorter than built each shock is now."""
        return {k: -sense * float(self.data.qpos[q]) / M_PER_LDU for k, (q, _, sense) in self.spring_q.items()}

    def spring_poses(self) -> dict[int, list[float]]:
        """Per spring part: its motion from the built pose, which squeezes it along its shock so that
        one end stays seated on the body and the other follows the piston."""
        out = {}
        short = self.shortened_ldu()
        for k, s in self.shocks.items():
            for sp in s.springs:
                b = self.body_of_unit[self.asm.part_unit[sp.part]]
                f = max(0.2, (sp.length - short.get(k, 0.0)) / sp.length)
                S = np.eye(3) + (f - 1.0) * np.outer(s.axis, s.axis)
                t = -(f - 1.0) * (s.axis @ s.point + sp.start) * s.axis
                R = self.data.xmat[b].reshape(3, 3)
                M = np.column_stack([R @ S, R @ t + self.data.xpos[b] / M_PER_LDU])
                out[sp.part] = [round(float(x), 5) for x in M.ravel()]
        return out

    def step(self, seconds: float):
        if self.ground is not None and self.ground.enabled:
            before = self.ground.sample()
            self._guarded(seconds, self._step)
            self.ground.advance(before)
        else:
            self._guarded(seconds, self._step)

    def air_step(self, seconds: float):
        """Work the air controls alone, while the drive has no measured bounds yet."""
        before = self.ground.sample() if self.ground is not None and self.ground.enabled else None
        self._guarded(seconds, self._air_advance)
        if before is not None:
            self.ground.advance(before)

    # -- stopping where parts would block the real model ------------------------
    def _hard_hits(self) -> set:
        """Part pairs crossing deeply enough to stop the real model, at the pose in self.data."""
        if self._guard is None:
            self._guard = SurfaceHits(self.asm)
        hard = set()
        for hit in self._guard.at(self.data.xmat[self._body_ids], self.data.xpos[self._body_ids] / M_PER_LDU,
                                  self._guard_calm):
            if hit["stops"]:
                hard.add(hit["parts"])
            elif hit["can_only_be_calm"]:
                self._guard_calm.add(hit["parts"])
        return hard

    def _turn_ahead(self, seconds: float) -> float:
        if self.drive is None:
            return 0.0
        if self.target is None:
            return abs(self.speed) * seconds
        tgt = self.target if self.range is None else float(np.clip(self.target, *self.range))
        pace = 8.0 if self.range is None else max(8.0, (self.range[1] - self.range[0]) / 8.0)
        return min(abs(tgt - self.theta), pace * seconds)

    def _guarded(self, seconds: float, move):
        """Run `move`, but end on the last clear pose if it would push one rigid part through another.
        Pairs that already cross where the move starts are not news, so the mechanism can always back out."""
        if not self.stop_at_blocks or self.push or (self.drive is None and not self.air_goal):
            move(seconds)
            return
        d = self.data
        if self._guard_from is None or (self.drive, d.qpos.tobytes()) != self._guard_left:
            self._guard_from = self._snapshot()         # something else posed the model since the last step
        # looking costs far more than turning, so it happens every few degrees, and closely beside a block
        stride = 0.01 if self.blocked else 0.06
        slices = int(np.clip(np.ceil(self._turn_ahead(seconds) / stride), 1, 6))
        dt = seconds / slices
        for _ in range(slices):
            before = d.qpos.copy()
            move(dt)
            was = self._guard_from
            if np.abs(d.qpos - was[0]).max(initial=0.0) < 1e-9:
                continue
            still = np.abs(d.qpos - before).max(initial=0.0) < 1e-9
            if not still and not self.air_goal and abs(self.theta - was[1]) < stride:
                continue
            key = was[0].tobytes()
            if self._guard_known is None or self._guard_known[0] != key:
                moved_to = d.qpos.copy()
                self._pose(was[0])
                self._guard_known = key, self._hard_hits()
                self._pose(moved_to)
            known = self._guard_known[1]
            now = self._hard_hits()
            if now - known and self.asm.slips and self.drive is not None:
                # a slip clutch gives before anything is called blocked
                self._undo(was)
                self._release_slips(True)
                move(dt)
                self._release_slips(False)
                now = self._hard_hits()
            new = now - known
            if new:
                self._undo(was)
                self.speed, self.target = 0.0, None
                self.air_goal.clear()
                self.blocked = {"parts": min(new), "theta": self.theta}
                break
            self._guard_known = d.qpos.tobytes(), now
            self._guard_from = self._snapshot()
            if self.blocked and (abs(self.theta - self.blocked["theta"]) > 0.02 or self.air_goal):
                self.blocked = None
        self._guard_left = self.drive, d.qpos.tobytes()

    def _snapshot(self) -> tuple:
        return (self.data.qpos.copy(), self.theta, self._dir, self._rest.copy(), list(self.shift_pos),
                list(self._levers))

    def _undo(self, was):
        qpos, self.theta, self._dir, rest, shifts, levers = was     # the pose only: speed and target are the person's
        self._rest[:] = rest
        self._levers = list(levers)
        if shifts != list(self.shift_pos):
            self.shift_pos[:] = shifts
            self._apply_clutches()
        self._pose(qpos)

    def _step(self, seconds: float):
        if self.push:                 # a hand on the suspension holds the drive still
            self._push_step(seconds)
            return
        if self.air_goal:
            self._air_advance(seconds)
        if self.drive is None:
            return
        adr = self.dofs[self.drive][0]
        before = (self.data.qpos.copy(), self.theta) if self.air_state else None
        n = max(1, int(np.ceil(seconds / 0.004)))
        h = seconds / n
        start = (self.data.qpos.copy(), self.theta, self._dir) if self.asm.slips else None
        self._run(adr, n, h, may_slip=start is not None)
        if start and (not self._playback_closed() or self.collision(also=self._lever_rest)):
            # the way is blocked: the slip clutch gives, so the drive runs on and what is beyond it stands
            self.data.qpos[:], self.theta, self._dir = start
            self._release_slips(True)
            self._run(adr, n, h)
            self._release_slips(False)
        # the drive's range was measured with the cylinders as built: with one moved it may end sooner
        if before and self.theta != before[1] and self.loop_error_ldu() > 2.0:
            self.data.qpos[:] = before[0]
            self.theta, self._dir, self.target = before[1], -self._dir, None
            mujoco.mj_fwdPosition(self.model, self.data)
        # a catch turned through the model's own lever carries its ring with it
        for i in range(len(self.asm.shifts)):
            at = self._lever_position(i)
            if at is not None and at != self._levers[i]:
                self._levers[i] = at
                self.shift_pos[i] = at
                self._apply_clutches()

    def _run(self, adr: int, n: int, h: float, *, may_slip: bool = False):
        if (not self.speed or self.target is not None or self.air_state
                or self.model.nv < SPARSE_NORMAL_MIN_COLS):
            self._drive_steps(adr, n, h)
            return
        d = self.data
        saved = d.qpos.copy(), self.theta, self._dir, self._rest.copy()
        try:
            if not self._drive_steps(adr, n, h, sparse_normal=True) or self._playback_closed():
                return
        except np.linalg.LinAlgError:
            pass

        d.qpos[:], self.theta, self._dir, self._rest[:] = saved
        self._drive_steps(adr, n, h)
        # Keep the existing slip retry available if a locked clutch blocks the drive.
        if not may_slip and not self._playback_closed():
            d.qpos[:], self.theta, self._dir, self._rest[:] = saved
            self._dir *= -1
            mujoco.mj_fwdPosition(self.model, d)

    def _playback_closed(self) -> bool:
        d = self.data
        return (np.isfinite(d.qpos).all() and np.isfinite(d.efc_pos[:d.ne]).all()
                and (d.qpos >= self._lo).all() and (d.qpos <= self._hi).all()
                and not self._closure_bad(contact=False))

    def _drive_steps(self, adr: int, n: int, h: float, *, sparse_normal: bool = False) -> bool:
        used_sparse = False
        for _ in range(n):
            if self.target is not None:
                tgt = self.target if self.range is None else float(np.clip(self.target, *self.range))
                # follow the hand at 8 rad/s, faster when the whole range is many turns (an actuator)
                pace = 8.0 if self.range is None else max(8.0, (self.range[1] - self.range[0]) / 8.0)
                self.theta += float(np.clip(tgt - self.theta, -pace * h, pace * h))
            else:
                self.theta += self.speed * self._dir * h
                if self.range is not None:       # a boom or arm swings back and forth within its range
                    lo, hi = self.range
                    if self.theta >= hi:
                        self.theta, self._dir = hi, -1.0 if self.speed > 0 else 1.0
                    elif self.theta <= lo:
                        self.theta, self._dir = lo, 1.0 if self.speed > 0 else -1.0
            self.data.qpos[adr] = self.theta
            used_sparse |= self.solve(iters=6, sparse_normal=sparse_normal)
        return self.solve(iters=25, sparse_normal=sparse_normal) or used_sparse

    def poses(self, *, rolling: bool = False) -> list[list[float]]:
        """Per unit: 3x4 row-major [R|t] in LDU (the unit's motion from its built pose)."""
        out = []
        for u in range(len(self.asm.units)):
            b = self.body_of_unit[u]
            R = self.data.xmat[b].reshape(3, 3)
            t = self.data.xpos[b] / M_PER_LDU
            if rolling and self.ground is not None and self.ground.enabled:
                R, t = self.ground.visual_pose(u, R, t)
            out.append([round(float(x), 4) for x in (*R[0], t[0], *R[1], t[1], *R[2], t[2])])
        return out

    def loop_error_ldu(self) -> float:
        """Worst gap (LDU) at any loop-closing pin; gear rows are in radians and excluded."""
        d = self.data
        n = min(d.ne, self.connect_rows)
        return float(np.abs(d.efc_pos[:n]).max() / M_PER_LDU) if n else 0.0

    def hinge_angle(self, k: int) -> float:
        return float(self.data.qpos[self.dofs[k][0]])

    def slider_pos_ldu(self) -> dict[int, float]:
        out = {k: float(self.data.qpos[q]) / M_PER_LDU for k, q in self.slide_q.items()}
        for c, cyl in enumerate(self.asm.cylinders):    # a cylinder reads from fully retracted
            if cyl.joint in out:
                out[cyl.joint] = self.extension(c)
        return out

    # -- self check ----------------------------------------------------------
    def _rack_at_end(self) -> bool:
        for _, m, _, _ in self.racks:
            if m in self.slide_q and self.asm.joints[m].prismatic:
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"j{m}s")
                lo, hi = self.model.jnt_range[jid]
                q = self.data.qpos[self.slide_q[m]]
                if min(abs(q - lo), abs(q - hi)) < 0.05 * M_PER_LDU:
                    return True
        return False

    def _ring_at_end(self) -> bool:
        for r in self.rings:
            if self.asm.joints[r.ring].swing is not None and r.ring in self.dofs:
                q = self.data.qpos[self.dofs[r.ring][0]]
                adr = self.dofs[r.ring][1]
                if min(abs(q - self._lo[adr]), abs(q - self._hi[adr])) < 0.002:
                    return True
        return False

    def _thread_slip(self) -> float:
        """How far (LDU) the worst actuator's piston is from where its screw says it must be."""
        d = self.data
        rows = d.efc_pos[d.ne - self.thread_rows:d.ne]
        return float(np.abs(rows).max()) / M_PER_LDU if len(rows) else 0.0

    def _at_stop(self, m: int) -> bool:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"j{m}s")
        if jid < 0:
            return False
        q = self.data.qpos[self.slide_q[m]]
        return bool(np.abs(self.model.jnt_range[jid] - q).min() < 0.05 * M_PER_LDU)

    def _thread_runs(self, thread) -> bool:
        """Can this actuator's piston start travelling one way or the other?"""
        k, m, per_rad, _ = thread
        saved, ran = self.drive, False
        for sign in (1.0, -1.0):
            self.reset()
            self.drive = k
            for step in (1, 2):           # half a radian a stride, as the sweep uses
                self.data.qpos[self.dofs[k][0]] = sign * step * 0.5
                self.solve(iters=12)
                if self.loop_error_ldu() > 1.0 or self._thread_slip() > RACK_SLIP_LDU:
                    break
                # a jammed piston stays put; one that follows half of what its thread asks is moving,
                # however slowly the solver closes a long linkage in these few steps
                moved = abs(self.data.qpos[self.slide_q[m]]) / M_PER_LDU
                if moved > 0.4 or moved > 0.5 * abs(per_rad) * step * 0.5:
                    ran = True
                    break
            if ran:
                break
        self.drive = saved
        self.reset()
        return ran

    def _reaches(self, k: int, m: int, per_rad: float, far: float) -> int:
        """Turn actuator input k until its piston has moved `far` LDU one way or the other. Returns how many
        units that moved, or 0 if something stops it first."""
        saved, got = self.drive, 0
        for sign in (1.0, -1.0):
            self.reset()
            self.drive = k
            for step in range(1, int(far / abs(per_rad) / 0.5) + 4):      # half-radian strides, with some to spare
                cancel.check()
                self.data.qpos[self.dofs[k][0]] = sign * step * 0.5
                self.solve(iters=12)
                if self._closure_bad(contact=False):
                    break
                if abs(self.data.qpos[self.slide_q[m]]) >= far * M_PER_LDU:
                    got = int(self._displaced().sum())
                    break
            if got:
                break
        self.drive = saved
        self.reset()
        return got

    def _closure_bad(self, bar: float = 2.0, contact: bool = True, collide: bool = True,
                     sink: float | None = None) -> bool:
        d = self.data
        held = 3 * sum(bool(d.eq_active[e]) for e in self._eq_ids)
        n_conn = min(d.ne, self.connect_rows + held)
        lock = d.efc_pos[min(d.ne, self.connect_rows):n_conn]
        end = d.ne - self.thread_rows
        gear = d.efc_pos[n_conn:end - self.rack_rows]
        rack = d.efc_pos[end - self.rack_rows:end]
        if self.thread_rows and self._thread_slip() > RACK_SLIP_LDU:     # a screw thread cannot slip
            slipped = np.abs(d.efc_pos[d.ne - self.thread_rows:d.ne]) > RACK_SLIP_LDU * M_PER_LDU
            self._why = ("an actuator reaches the end of its travel"
                         if any(self._at_stop(m) for m, off in zip(self.thread_slides, slipped) if off)
                         else "an actuator cannot move any further")
            return True
        if len(lock) and float(np.abs(lock).max()) > 2 * GEAR_SLIP_RAD * CLUTCH_ARM_LDU * M_PER_LDU:
            self._why = "two gears locked to one shaft fight each other"
            return True
        if (self.loop_error_ldu() > bar or (len(gear) > 0 and float(np.abs(gear).max()) > GEAR_SLIP_RAD)
                or (len(rack) > 0 and float(np.abs(rack).max()) > bar * M_PER_LDU)
                or (len(rack) > 0 and float(np.abs(rack).max()) > RACK_SLIP_LDU * M_PER_LDU and self._rack_at_end())
                or (self.held and self._gear_error() > GEAR_SLIP_RAD)):
            self._why = ("a rack reaches the end of its teeth" if self._rack_at_end() else
                         "a gear ring reaches the end of its teeth" if self._ring_at_end() else
                         "a held side stops it" if self.held else "the linkage cannot close any further")
            return True
        hit = self.collision(sink) if contact and collide else None
        if hit:
            self._why = f"{self._part_names(hit[0])} hits {self._part_names(hit[1])}"
            return True
        return False

    def _actuator_sweep(self) -> tuple[float, float] | None:
        """When the drive joint feeds an actuator: how far (rad) it may need to turn to run the whole
        stroke, and a stride that moves no piston more than 1 LDU and no hinge more than half a radian."""
        if not self.threads:
            return None
        adr = self.dofs[self.drive][0]
        hinges = np.array([q for q, _ in self.dofs.values()], int)
        rates: dict[int, float] = {}
        fastest = 1.0
        for sign in (1.0, -1.0):
            self.reset(ground=False)
            self.data.qpos[adr] = sign * 0.2
            self.solve(iters=40)
            if self.loop_error_ldu() > 2.0:
                continue
            fastest = max(fastest, float(np.abs(self.data.qpos[hinges]).max()) / 0.2)
            for _, m, _, _ in self.threads:
                if m in self.slide_q:
                    rate = abs(float(self.data.qpos[self.slide_q[m]])) / M_PER_LDU / 0.2
                    rates[m] = max(rates.get(m, 0.0), rate)
        self.reset(ground=False)
        moving = {m: r for m, r in rates.items() if r > 0.01}
        if not moving:
            return None
        far = max((self.asm.joints[m].travel[1] - self.asm.joints[m].travel[0]) / r for m, r in moving.items())
        stride = min(0.5 / fastest, 1.0 / max(moving.values()))
        return far * 1.1 + 2 * np.pi, float(np.clip(stride, 0.03, 0.5))

    def probe(self, revolutions: float = 1.0, *, time_budget: float | None = SWEEP_BUDGET_S,
              count_hit_time: bool = True) -> dict:
        """Sweep the drive joint both ways until the mechanism can no longer close (or it has
        turned a full revolution). Record surface hits separately from the simulated range.
        Keep going and remember which parts had moved by the first detected hit on each side.
        The function checker can keep the original solver time budget while adding hit reasons."""
        self._seen_before_hit = np.zeros(len(self.asm.units), bool)
        self._crawled_before_hit = np.zeros(len(self.asm.loops), bool)
        if self.drive is None:
            self.range = None
            return {"ok": True, "note": "nothing to drive", "sweep_complete": True, "full_turn": False,
                    "actuator": False, "swept_rad": 0.0, "range_rad": None, "slider_travel_ldu": {},
                    "worst_loop_error_ldu": 0.0, "slips": None, "limited_by": {}, "touches": [], "first_hit": {}}
        met = {}
        first_hit = {}
        marker = SurfaceHits(self.asm)
        accounted = set()
        reported_both = set()
        adr = self.dofs[self.drive][0]
        limit = 2 * np.pi * revolutions
        stride = 0.03
        geared = self._actuator_sweep()
        if geared:      # a whole stroke takes many turns of the input: sweep farther, in longer strides
            limit, stride = max(limit, geared[0]), geared[1]
        lo_s: dict[int, float] = {}
        hi_s: dict[int, float] = {}
        worst = 0.0
        reach = {}
        limits = {}
        slips = None
        self._moved = np.zeros(len(self.asm.units), bool)
        self._moved_for = self.drive
        self._seen = np.zeros(len(self.asm.units), bool)
        self._crawled = np.zeros(len(self.asm.loops), bool)
        complete = True
        for sign, side in ((1.0, "up"), (-1.0, "down")):
            self.reset(ground=False)
            skip_hits = accounted.copy()
            theta = 0.0
            prev = None                     # the pose one step back
            step = stride
            until = None if time_budget is None else time.perf_counter() + time_budget
            while abs(theta) < limit:
                cancel.check()
                if until is not None and time.perf_counter() > until:
                    complete = False
                    limits[sign] = f"the sweep was cut short after {time_budget:.0f} seconds"
                    break
                trial = theta + sign * step
                saved = self.data.qpos.copy()
                if not self._carry_on(prev, saved, adr, trial):
                    self.data.qpos[:] = saved
                    self.data.qpos[adr] = trial
                    self.solve(iters=30)
                prev = saved
                bad = self._closure_bad(contact=False)
                if bad and self.asm.slips:
                    why = self._why
                    self.data.qpos[:] = saved
                    self._release_slips(True)
                    self.data.qpos[adr] = trial
                    self.solve(iters=30)
                    bad = self._closure_bad(contact=False)
                    self._release_slips(False)
                    if not bad:
                        slips = why
                if bad:
                    self.data.qpos[:] = saved
                    if step > 0.05:             # close in on the stop in shorter strides
                        step /= 2
                        continue
                    limits[sign] = self._why
                    break
                hit_start = time.perf_counter() if until is not None and not count_hit_time else None
                before_or_at_hit = side not in first_hit
                for hit in marker.at(self.data.xmat[self._body_ids], self.data.xpos[self._body_ids] / M_PER_LDU, skip_hits):
                    at = {**hit, "angle_rad": trial}
                    met.setdefault((hit["parts"], hit["stops"]), at)
                    parts, stops = hit["parts"], hit["stops"]
                    if hit["can_only_be_calm"]:
                        accounted.add(parts)
                        skip_hits.add(parts)
                    if (parts, not stops) in met:
                        reported_both.add(parts)
                    if stops and side not in first_hit:
                        first_hit[side] = {**at, "clear_rad": theta}
                    if side in first_hit:
                        skip_hits.update(reported_both)
                if hit_start is not None:
                    until += time.perf_counter() - hit_start
                theta = trial
                self._moved |= self._displaced()
                seen = self._shifted()
                crawled = np.abs(np.array(self.advances())) > 0.5
                self._seen |= seen
                self._crawled |= crawled
                if before_or_at_hit:
                    self._seen_before_hit |= seen
                    self._crawled_before_hit |= crawled
                worst = max(worst, self.loop_error_ldu())
                for k, v in self.slider_pos_ldu().items():
                    lo_s[k] = min(lo_s.get(k, v), v)
                    hi_s[k] = max(hi_s.get(k, v), v)
            reach[sign] = theta
        self.reset(ground=False)
        swept = reach[1.0] - reach[-1.0]
        full = complete and not geared and swept >= limit and len(limits) < 2
        self.range = None if full else (reach[-1.0], reach[1.0])
        return {"ok": swept > 0.05, "full_turn": bool(full), "range_rad": None if full else [reach[-1.0], reach[1.0]],
                "sweep_complete": complete, "actuator": bool(geared), "swept_rad": swept,
                "slider_travel_ldu": {k: hi_s[k] - lo_s[k] for k in lo_s},
                "worst_loop_error_ldu": worst, "slips": slips,
                "limited_by": {"up": limits.get(1.0), "down": limits.get(-1.0)},
                "touches": list(met.values()), "first_hit": first_hit}


def _distinct(v: np.ndarray) -> np.ndarray:
    """The different rows of v, in order of x then y then z (np.unique does this far more slowly)."""
    v = v[np.lexsort(v.T[::-1])]
    return v[np.concatenate([[True], (v[1:] != v[:-1]).any(1)])] if len(v) else v


def _slide_range(j, flipped: bool) -> str:
    """The limits of a joint that slides: a shock's own travel with a little play, an air cylinder's own
    stroke, else the free play of a long axle."""
    if j.spring:
        lo, hi = j.travel[0] - SPRING_PLAY_LDU, j.travel[1] + SPRING_PLAY_LDU
    else:
        lo, hi = j.travel or (-SLIDE_TRAVEL_LDU, SLIDE_TRAVEL_LDU)
    if flipped:
        lo, hi = -hi, -lo
    return f"{lo * M_PER_LDU:.5f} {hi * M_PER_LDU:.5f}"


def _slot_joint(body, k: int, j):
    t = SLOT_LDU * M_PER_LDU
    SubElement(body, "joint", name=f"j{k}p", type="slide", axis=_v(j.slot), limited="true",
               range=f"{-t:.5f} {t:.5f}")


def _v(a) -> str:
    return " ".join(f"{float(x):.6f}" for x in a)
