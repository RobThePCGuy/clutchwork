"""Which drive the viewer opens a model on: the one a person would pick.

`Sim.auto_drive` stays as it is (diagnose and the function checker are measured against it). This only changes
the drive the viewer starts on, in this order:

1. The set has confirmed answer-key rows: the control of the first one the engine really works, judged the way the
   function checker judges it (turned both ways, every part the row says must move moves, nothing it says must
   stay still moves).
2. Otherwise, if the opening drive is not a main input (or is the control of a key row the engine does not work):
   the main input that shows the most at work, among those that set something else moving a little way both ways
   with nothing in the way and do not swing most of the model about (auto_drive's own tests).
3. Otherwise the opening drive as it is. Never a drive the engine cannot move.

It looks for a few seconds at most, so a model does not open much later: a drive it had no time to try is not
picked, and the opening drive stays. A model so large that one solve takes seconds keeps its opening drive.
"""
from __future__ import annotations

import time
from pathlib import Path

from . import cancel
from .functions import _drive_for, _grade_turn, _moved_parts, resolve, rows_for
from .names import MAIN, joint_names
from .physics import LARGE_UNKNOWNS, WATCH_SHARE

BUDGET_S = 6.0          # the most the choice may add to opening a model
TRY_S = 1.0             # one direction of one key control's sweep


def offered(sim) -> set[int]:
    """The joints the drive list offers (the same rule as `State.info`)."""
    chain_wheels = {k for turns in sim.loop_turns for k, _ in turns}
    return {k for k, j in enumerate(sim.asm.joints)
            if k in sim.dofs and not j.ball and (not (j.slides or j.prismatic) or k in chain_wheels)}


class _Look:
    """Tries drives on the model's own solver until a deadline. Running out of time only means a drive is not
    picked: one step of a huge model can outlast a sweep's own time limit, so the engine's cancel checks also end
    a try at the deadline (and still end the whole load when a newer model is asked for)."""

    def __init__(self, sim, until: float):
        self.sim, self.until = sim, until

    def _within(self, how):
        left = self.until - time.perf_counter()
        if left <= 1.0:
            return None
        overtaken = getattr(cancel._here, "overtaken", None)
        cancel.watch(lambda: bool(overtaken and overtaken()) or time.perf_counter() > self.until)
        try:
            return how(left)
        except cancel.Cancelled:
            if overtaken and overtaken():
                raise
            return None
        finally:
            cancel.watch(overtaken)

    def works(self, k: int, must: dict[int, str], still: dict[int, str]) -> bool | None:
        """Whether drive k passes the function checker when swept both ways for a
        shorter time. None when it cannot turn or moves nothing else (the checker's own two tests)."""
        sim = self.sim

        def how(left):
            # a quick look first, auto_drive's own test: a control that sets nothing else moving is not swept
            if max(sim.moved_units(k, 0.3, 1.5), sim.moved_units(k, 0.1, 0.4)) <= 1:
                return None
            sim.set_drive(k)
            r = sim.probe(1.0, time_budget=min(TRY_S, left / 2))
            if r.get("swept_rad", 0) < 0.05 or (int(sim._seen.sum()) <= 1 and not sim._crawled.any()):
                return None
            moved = _moved_parts(sim, sim._seen, sim._crawled)
            return _grade_turn(sim, r, moved, must, still)[0] == "works"
        return self._within(how)

    def watch(self, k: int) -> tuple[int, int, int] | None:
        """What drive k shows at work: chains crawling, how far it turns clear of every other part (auto_drive's
        own count, out of 8), pieces moving. None unless it sets something else moving a little way both ways
        with nothing in the way, and leaves most of the model where it stands."""
        sim = self.sim

        def how(_):
            if min(sim.moved_units(k, 0.2, 1.5), sim.moved_units(k, -0.2, 1.5)) <= 1:
                return None
            _, share, seen = sim._watch(k, whole=True)
            if share > WATCH_SHARE:
                return None
            clear = sum(bool(sim.moved_units(k, side * angle, 1.5)) for angle in (0.2, 0.35, 0.6, 1.2)
                        for side in (1, -1))
            return seen[0], clear, seen[2]
        return self._within(how)


def _from_key(sim, rows: list[dict], can: set[int], look: _Look, failed: set[int]) -> int | None:
    """The control of the first confirmed row the engine really works. Controls of rows it does not work go into
    `failed`: opening on one would name a job the model is then seen not to do."""
    parts = sim.asm.parts
    for fn in rows:
        if fn.get("status") != "confirmed" or not fn.get("control") or fn.get("action", "turn") != "turn":
            continue
        c, _ = resolve(fn["control"], parts)
        if c is None or sim.asm.part_unit[c] < 0:
            continue
        k = _drive_for(sim, sim.asm.part_unit[c])
        if k not in can:
            continue
        must, still = {}, {}
        for role, into in (("must_move", must), ("must_stay", still)):
            for ref in fn.get(role) or []:
                i, _ = resolve(ref, parts)
                if i is not None:
                    into[i] = ref.get("name") or ""
        # every part the row names must be in this file, as the checker requires
        resolved = len(must) == len(fn.get("must_move") or []) and len(still) == len(fn.get("must_stay") or [])
        if must and resolved and look.works(k, must, still):
            return k
        failed.add(k)
    return None


def _main_input(sim, groups: list[str], can: set[int], look: _Look, failed: set[int]) -> int | None:
    """The main input that shows the most at work, in the drive list's own order when two show as much."""
    below: dict[int, int] = {}
    for up in sim.parent.values():
        while up is not None:
            below[up[1]] = below.get(up[1], 0) + 1
            up = sim.parent.get(up[0])
    best, pick = None, None
    for k in sorted((k for k in can - failed if groups[k] == MAIN), key=lambda k: (-below.get(k, 0), k)):
        seen = look.watch(k)
        if seen is not None and (best is None or seen > best):
            best, pick = seen, k
    return pick


def first_pick(sim, lib, path: Path) -> str:
    """Set the drive the viewer opens on, after `auto_drive`. Says which rule chose it and how long it took."""
    began = time.perf_counter()
    if sim.model.nv >= LARGE_UNKNOWNS:      # one solve of a model this large takes seconds: no time to try drives
        return "kept: too large to try other drives quickly"
    start, held = sim.drive, dict(sim.held)
    look = _Look(sim, began + BUDGET_S)
    rows = rows_for(path)
    can, failed = offered(sim), set()
    pick, why = None, "kept"
    try:
        pick = _from_key(sim, rows, can, look, failed)
        if pick is not None:
            why = "answer key"
        else:
            groups = joint_names(sim.asm, sim, lib, rows)[1]
            if start is None or groups[start] != MAIN or start in failed:
                pick = _main_input(sim, groups, can, look, failed)
                why = "main input" if pick is not None else "kept"
    finally:
        sim.held = held
        sim.set_drive(start if pick is None else pick)
        sim.reset(ground=False)
    return f"{why} ({time.perf_counter() - began:.1f} s)"
