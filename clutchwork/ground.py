"""Geometric floor motion in LDraw coordinates. The mechanism stays in its built frame."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from . import cancel
from .assemble import _spin_axis, _TYRE_RE
from .physics import M_PER_LDU

if TYPE_CHECKING:
    from .ldraw import Library
    from .physics import Sim

DOWN = np.array([0., 1., 0.])
PLANE = [0, 2]
CONTACT_LDU = 0.5             # allow for the mesh facets and rounding in LDraw files
SCRUB_ALLOWANCE = 0.5         # LDU of slip per LDU of travel
ROUND_DIRECTIONS = np.array([[math.cos(a), math.sin(a)] for a in np.arange(16) * math.tau / 16])
INTEGRAL_TYRE = re.compile(r"^[~=_ ]*(?:technic )?wheel\b.*\b(?:integral|integrated)\b.*\btyre\b", re.I)


def _unit(vector):
    return vector / np.linalg.norm(vector)


def _across(axis):
    return _unit(np.cross(axis, np.eye(3)[np.argmin(abs(axis))]))


def _quarter(point):
    """Motion in x,z from a positive turn about LDraw's down axis."""
    return np.array([point[1], -point[0]])


@dataclass
class Wheel:
    unit: int
    bearing: int | None
    center: np.ndarray
    axis: np.ndarray
    mark: np.ndarray
    axial: np.ndarray
    radial: np.ndarray
    radius: float
    bottom: float
    turns: list[tuple[int, float]]
    free_joint: int | None

    def tread(self, axis):
        """Lowest point on the tread profile swept around the axle."""
        vertical = DOWN - axis * axis[1]
        height = np.linalg.norm(vertical)
        y = self.axial * axis[1] + self.radial * height
        at = y >= y.max() - 1e-5
        return self.axial[at].mean() * axis + self.radial[at].mean() / height * vertical


def _wheel(sim: Sim, lib: Library, part: int, joints: dict) -> Wheel | None:
    a = sim.asm
    u, v = a.part_unit[part], a.wverts[part]
    if u not in sim.anchor_component or not len(v):
        return None
    middle = (v.min(0) + v.max(0)) / 2
    # A bearing through the tread gives a candidate axis. Confirm it against the tread
    # itself, since a steering pivot or suspension hinge can also pass through a wheel.
    axes = [a.joints[k].axis for k in joints[u] if sim._coaxial(a.joints[k], a.joints[k].axis, middle)]
    axes.append(_spin_axis(lib, a.parts[part], v))
    axes.extend(np.linalg.eigh(np.cov(v.T))[1].T if len(v) > 3 else ())
    best = None
    tried = []
    for axis in map(_unit, axes):
        if not np.isfinite(axis).all() or any(abs(axis @ other) > 0.9999 for other in tried):
            continue
        tried.append(axis)
        across = _across(axis)
        basis = np.array([axis, across, np.cross(axis, across)])
        shape = (v - middle) @ basis.T
        middle_local = (shape.min(0) + shape.max(0)) / 2
        offset = shape - middle_local
        widths = np.ptp(offset[:, 1:] @ ROUND_DIRECTIONS.T, axis=0)
        if widths.max() < 1 or np.ptp(offset[:, 0]) > 1.2 * widths.min():
            continue
        roundness = widths.min() / widths.max()
        if roundness < 0.90 or (best is not None and roundness <= best[0] + 0.002):
            continue
        best = (roundness, axis, across, middle + middle_local @ basis, offset)
    if best is None:
        return None
    _, axis, mark, center, offset = best
    radial = np.linalg.norm(offset[:, 1:], axis=1)
    turns = []
    carrier = u
    while (parent := sim.parent.get(carrier)) is not None:
        base, k = parent
        j = a.joints[k]
        if not sim._coaxial(j, axis, center):
            break
        turns.append((sim.dofs[k][0], float(np.sign(j.axis @ axis))))
        carrier = base
    via = sim.parent.get(u)
    free = (via[1] if via and turns and not any(p and p[0] == u for p in sim.parent.values())
            and a.joints[via[1]].cardan is None else None)
    bearing = carrier if turns else None
    if bearing is None:
        for k in joints[u]:
            j = a.joints[k]
            if sim._coaxial(j, axis, center):
                bearing = j.b if j.a == u else j.a
                break
    return Wheel(u, bearing, center, axis, mark, offset[:, 0], radial, float(radial.max()),
                 float(v[:, 1].max()), turns, free)


def _feet(sim: Sim) -> dict[int, np.ndarray]:
    """Feet on paired planar four-bars, with the mechanism's frame as the fixed link."""
    a = sim.asm
    adj = {u: [] for u in sim.anchor_component}
    for k, j in enumerate(a.joints):
        if j.a in adj and not (j.ball or j.prismatic or j.cardan is not None) and abs(j.axis[1]) < 0.1:
            adj[j.a].append((j.b, k))
            adj[j.b].append((j.a, k))
    candidates = {}
    for arm, k in adj[a.anchor]:
        axis = a.joints[k].axis
        for foot, j in adj[arm]:
            if foot == a.anchor or abs(a.joints[j].axis @ axis) < 0.99:
                continue
            for other, l in adj[foot]:
                if other in (arm, a.anchor) or abs(a.joints[l].axis @ axis) < 0.99:
                    continue
                if any(frame == a.anchor and abs(a.joints[m].axis @ axis) > 0.99 for frame, m in adj[other]):
                    candidates[foot] = axis
    if len(candidates) < 2:
        return {}
    shapes = {u: np.vstack([a.wverts[i] for i in a.units[u].parts if len(a.wverts[i])] or [np.empty((0, 3))])
              for u in adj}
    lows = {u: v[:, 1].max() for u, v in shapes.items() if len(v)}
    frame_y = max((y for u, y in lows.items() if u not in candidates), default=np.inf)
    feet = {}
    for u, axis in candidates.items():
        if lows.get(u, -np.inf) <= frame_y + CONTACT_LDU:
            continue
        v = shapes[u]
        if any(w != u and lows.get(w, -np.inf) > frame_y + CONTACT_LDU
               and abs(other_axis @ axis) > 0.99
               and abs((v.mean(0) - shapes[w].mean(0)) @ axis) > CONTACT_LDU
               for w, other_axis in candidates.items()):
            feet[u] = v
    return feet


class Ground:
    def __init__(self, sim: Sim, lib: Library):
        self.sim = sim
        self.wheels: list[Wheel] = []
        self.feet: dict[int, np.ndarray] = {}
        self.floor_y = None
        self.why = ""
        self.enabled = False
        self.reset()
        a = sim.asm
        joints: dict[int, list[int]] = {u: [] for u in sim.anchor_component}
        for k, j in enumerate(a.joints):
            if j.a in joints:
                joints[j.a].append(k)
                joints[j.b].append(k)
        tyres = [i for i in range(len(a.parts))
                 if _TYRE_RE.match(a.described(i)) or INTEGRAL_TYRE.match(a.described(i))]
        for i in tyres:
            cancel.check()
            wheel = _wheel(sim, lib, i, joints)
            if wheel is not None and abs(wheel.axis[1]) < 0.5:
                self.wheels.append(wheel)
        self.free_wheels = {w.unit: w for w in self.wheels if w.free_joint is not None}
        if self.wheels:
            bottom = max(w.bottom for w in self.wheels)
            on = np.array([w.center[PLANE] for w in self.wheels if bottom - w.bottom <= CONTACT_LDU])
            if len(on) >= 3 and np.linalg.matrix_rank(on - on.mean(0), tol=CONTACT_LDU) == 2:
                self.floor_y = bottom
            else:
                self.why = "Fewer than three tyre contacts spread across the lowest plane."
        elif not tyres and a.units and (feet := _feet(sim)):
            self.feet = feet
            self.floor_y = float(max(v[:, 1].max() for v in self.feet.values()))
        else:
            self.why = ("No supported tyre treads were found." if tyres else
                        "No tyre treads or paired walking feet were found.")
        units = set(self.feet)
        for w in self.wheels:
            units.add(w.unit)
            if w.bearing is not None:
                units.add(w.bearing)
        self.bodies = {u: sim.body_of_unit[u] for u in units}

    @property
    def available(self):
        return self.floor_y is not None

    def set_enabled(self, on: bool):
        self.enabled = on and self.available
        if not self.enabled:
            self.reset()

    def reset(self):
        self.transform = (0., 0., 0.)
        self.free_spin: dict[int, float] = {}
        self.scrub = self.rolling_error = 0.
        self.blocked = False

    def info(self):
        return {"available": self.available, "why": self.why, "y": self.floor_y}

    def state(self):
        return {"enabled": self.enabled, "transform": self.transform, "scrub": self.scrub,
                "rollingError": self.rolling_error, "blocked": self.blocked}

    def sample(self):
        d = self.sim.data
        return {u: (d.xmat[b].reshape(3, 3).copy(), d.xpos[b] / M_PER_LDU) for u, b in self.bodies.items()}, d.qpos.copy()

    def advance(self, before):
        self.scrub = self.rolling_error = 0.
        self.blocked = False
        after, q = self.sample()
        old, q0 = before
        if np.array_equal(q, q0):
            return
        if self.feet:
            self._walk(old, after)
        else:
            self._roll(old, after, q - q0)

    def _walk(self, before, after):
        low = {u: v @ after[u][0][1] + after[u][1][1] for u, v in self.feet.items()}
        u = max(low, key=lambda u: low[u].max())
        y = low[u].max()
        if y < self.floor_y - CONTACT_LDU:
            return
        # Use the same material points on both sides of a step, including at foot transfer.
        point = self.feet[u][low[u] >= y - 1e-5].mean(0)
        r0, t0 = before[u]
        r1, t1 = after[u]
        delta = (r0 @ point + t0 - r1 @ point - t1)[PLANE]
        x, z, heading = self.transform
        self.transform = (float(x + delta[0]), float(z + delta[1]), heading)

    def _roll(self, before, after, turns):
        sim = self.sim
        d = sim.data
        # A wheel on an otherwise independent bearing may spin visually. Any bearing
        # used by a live mechanism constraint keeps its solver angle, even if stationary.
        end = int(d.efc_J_rowadr[d.ne - 1] + d.efc_J_rownnz[d.ne - 1]) if d.ne else 0
        constrained = set(d.efc_J_colind[:end][abs(d.efc_J[:end]) > 1e-9])
        on = []
        for w in self.wheels:
            r0, t0 = before[w.unit]
            r1, t1 = after[w.unit]
            a0, a1 = r0 @ w.axis, r1 @ w.axis
            if max(abs(a0[1]), abs(a1[1])) >= 0.5 or a0 @ a1 <= 0:
                continue
            tread0, tread1 = w.tread(a0), w.tread(a1)
            c0 = r0 @ w.center + t0
            c1 = r1 @ w.center + t1
            base = w.bottom - (w.center + w.tread(w.axis))[1]
            if max(abs(c0[1] + tread0[1] + base - self.floor_y),
                   abs(c1[1] + tread1[1] + base - self.floor_y)) > CONTACT_LDU:
                continue
            spin = self._spin(w, before, after, turns)
            free = (w.free_joint is not None and w.free_joint != sim.drive
                    and sim.dofs[w.free_joint][1] not in constrained and abs(spin) < 1e-7)
            side = _unit((a0 + a1)[PLANE])
            point = (c0 + tread0 + c1 + tread1)[PLANE] / 2
            on.append((w, point, (c1 - c0)[PLANE], side, spin, free))
        if not any(abs(spin) > 1e-7 for _, _, _, _, spin, _ in on):
            return
        self._fit(on)

    @staticmethod
    def _spin(w, before, after, turns):
        if w.bearing is None:
            return 0.
        # Compare the wheel against its bearing, so steering and suspension travel do
        # not masquerade as rolling. Remove any change in axle direction at that bearing.
        r0 = before[w.bearing][0].T @ before[w.unit][0]
        r1 = after[w.bearing][0].T @ after[w.unit][0]
        a0, a1 = r0 @ w.axis, r1 @ w.axis
        if a0 @ a1 <= 0:
            return 0.
        v = np.cross(a0, a1)
        mark0, mark1 = r0 @ w.mark, r1 @ w.mark
        swept = mark0 + np.cross(v, mark0) + np.cross(v, np.cross(v, mark0)) / (1 + a0 @ a1)
        spin = math.atan2(a1 @ np.cross(swept, mark1), swept @ mark1)
        hint = sum(turns[k] * sign for k, sign in w.turns)
        return spin + math.tau * round((hint - spin) / math.tau)

    def _fit(self, on):
        pivot = np.mean([p for _, p, _, _, _, _ in on], axis=0)
        steer = any(abs(side @ _quarter(on[0][3])) > 1e-5 for _, _, _, side, _, _ in on)
        rows, wanted, contacts = [], [], []
        for w, p, local, side, spin, free in on:
            contact = np.column_stack((np.eye(2), _quarter(p - pivot)))
            along = -_quarter(side)
            # Along is axle cross down. The frame moves against the tread's spin.
            rows.append(side @ contact)
            wanted.append(-float(side @ local))
            if not free:
                rows.append(along @ contact)
                wanted.append(-float(along @ local) - w.radius * spin)
            contacts.append((contact, along, local, w, spin, free))
        cols = 3 if steer else 2
        fitted = np.zeros(3)
        fitted[:cols] = np.linalg.lstsq(np.asarray(rows)[:, :cols], wanted, rcond=None)[0]
        self.scrub = max(abs(float(side @ (c @ fitted + local)))
                         for (_, _, _, side, _, _), (c, _, local, _, _, _) in zip(on, contacts))
        self.rolling_error = max((abs(float(along @ (c @ fitted + local)) + w.radius * spin)
                                  for c, along, local, w, spin, free in contacts if not free), default=0.)
        travel = max(np.linalg.norm(c @ fitted) for c, *_ in contacts)
        self.blocked = bool(max(self.scrub, self.rolling_error) > SCRUB_ALLOWANCE * travel + 1e-6)
        if self.blocked:
            return
        x, z, heading = self.transform
        yaw = fitted[2]
        velocity = fitted[:2] - yaw * _quarter(pivot)
        mid = heading + yaw / 2
        dx, dz = np.sinc(yaw / math.tau) * (math.cos(mid) * velocity + math.sin(mid) * _quarter(velocity))
        self.transform = (float(x + dx), float(z + dz), float(heading + yaw))
        free_spins: dict[int, list[float]] = {}
        for c, along, local, w, _, free in contacts:
            if free:
                sign = float(np.sign(w.axis @ self.free_wheels[w.unit].axis))
                spin = -sign * float(along @ (c @ fitted + local)) / w.radius
                free_spins.setdefault(w.unit, []).append(spin)
        for u, spins in free_spins.items():
            self.free_spin[u] = (self.free_spin.get(u, 0.) + sum(spins) / len(spins)) % math.tau

    def visual_pose(self, unit, r, t):
        spin = self.free_spin.get(unit)
        if not spin:
            return r, t
        w = self.free_wheels[unit]
        axis = w.axis
        skew = np.cross(axis, np.eye(3)).T
        extra = np.eye(3) + math.sin(spin) * skew + (1 - math.cos(spin)) * (skew @ skew)
        return r @ extra, t + r @ (w.center - extra @ w.center)
