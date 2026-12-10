"""Why isn't this moving? Built-in diagnosis, plus a one-command check of every model.

    python -m clutchwork.diagnose "C:\\folder\\of\\models" [more folders]
"""
from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import cancel
from .assemble import Assembly, _classify
from .corrections import apply as apply_corrections
from .ldraw import Library, flatten_model, read_studio_io
from .names import brief, listed, part_name
from .physics import Sim

TOUCH_NEAR_LDU = 3.0


def _sample(v: np.ndarray, n: int = 250) -> np.ndarray:
    return v[:: max(1, len(v) // n)] if len(v) else v


def part_card(asm: Assembly, sim: Sim, lib: Library, i: int, moving: list[bool]) -> dict:
    """Everything the app knows about one part."""
    p = asm.parts[i]
    u = asm.part_unit[i]
    ports = Counter(pt.kind for pt in lib.ports(p.name))
    desc = lib.description(p.name)
    role = "connector (pin or axle)" if _classify(desc) else ("gear" if i in asm.gears else "structural part")
    joints, mine = [], []
    if u >= 0:
        for k, j in enumerate(asm.joints):
            if u in (j.a, j.b):
                joints.append(j.label)
                mine.append(k)
    where = "unattached" if u < 0 else ("main frame group" if u in sim.anchor_component else "separate piece, held still")
    # drives to try on it: the joints between it and the frame, nearest first, then the others on its piece
    chain, up = [], sim.parent.get(u)
    while up is not None:
        chain.append(up[1])
        up = sim.parent.get(up[0])
    drives = list(dict.fromkeys(k for k in chain + mine if k in sim.dofs and not asm.joints[k].ball))[:6]
    holes = [f"{n} {what}{'s' if n > 1 else ''}" for kind, what in
             (("round", "pin hole"), ("axle", "axle hole"), ("stud", "stud"), ("anti", "stud socket"), ("ball", "ball joint"))
             if (n := ports.get(kind, 0))]
    notes = []
    moves = bool(moving[u]) if 0 <= u < len(moving) else False
    for n, loop in enumerate(asm.loops):
        if i in loop.links or i in loop.riders:
            role = "chain or tread link" if i in loop.links else "carried by a chain link"
            if sim.loops_moving()[n]:
                moves = True
            elif loop.reason:
                notes.append(f"its chain stays still: {loop.reason}")
    if i in asm.guessed:
        notes.append("no pin, axle or stud links this group to the frame, so it was attached to what it touches (a guess)")
    if not ports and role == "structural part" and not joints:
        notes.append("the app found no holes or studs on this part, so pins and axles cannot attach to it")
    if moves:
        why = ""
    elif u < 0:
        why = "It is drawn but is not part of the mechanism."
    elif u not in sim.anchor_component:
        why = "No pin, axle or stud joins it to the rest of the model, so it stays still."
    elif sim.drive is None:
        why = "No drive is picked."
    elif u == asm.anchor:
        why = "It belongs to the frame that everything else turns against."
    else:
        why = "The drive you picked does not move it."
    return {"i": i, "name": p.name, "description": desc, "plain": part_name(lib, p.name), "color": p.color,
            "role": role, "unit": u, "moves": moves, "ports": dict(ports), "holes": ", ".join(holes), "why": why,
            "drives": drives, "group": where, "joints": joints, "notes": notes,
            "unit_parts": len(asm.units[u].parts) if u >= 0 else 0}


def diagnose(asm: Assembly, sim: Sim, lib: Library) -> dict:
    """Pieces not joined to the main frame, what each touches, and parts with nothing recognised on them."""
    parts, pu = asm.parts, asm.part_unit
    main = sim.anchor_component
    adj: dict[int, set[int]] = {u: set() for u in range(len(asm.units))}
    for j in asm.joints:
        adj[j.a].add(j.b)
        adj[j.b].add(j.a)
    seen: set[int] = set()
    pieces_units: list[set[int]] = []
    for u in range(len(asm.units)):
        if u in main or u in seen:
            continue
        comp, stack = {u}, [u]
        while stack:
            x = stack.pop()
            for y in adj[x]:
                if y not in comp and y not in main:
                    comp.add(y)
                    stack.append(y)
        seen |= comp
        pieces_units.append(comp)
    samples = {i: _sample(asm.wverts[i]) for i in range(len(parts)) if len(asm.wverts[i])}
    out = []
    for comp in sorted(pieces_units, key=lambda c: -sum(len(asm.units[u].parts) for u in c)):
        cancel.check()
        members = sorted(i for i in samples if pu[i] in comp)      # a part with no shape is not drawn: leave it out
        if not members:
            continue
        touching: dict[int, float] = {}
        for i in members:
            lo, hi = samples[i].min(0), samples[i].max(0)
            for j, sj in samples.items():
                if pu[j] in comp or pu[j] < 0:
                    continue
                if np.any(lo - TOUCH_NEAR_LDU > sj.max(0)) or np.any(sj.min(0) - TOUCH_NEAR_LDU > hi):
                    continue
                d = float(np.sqrt(((samples[i][:, None] - sj[None]) ** 2).sum(-1).min()))
                if d < TOUCH_NEAR_LDU and d < touching.get(j, 1e9):
                    touching[j] = d
        no_ports = [i for i in members if not lib.ports(parts[i].name) and not _classify(lib.description(parts[i].name))
                    and i not in asm.gears]
        hints = []
        if touching:
            near = sorted(touching, key=touching.get)[:3]
            hints.append("It rests against " + listed([brief(part_name(lib, parts[j].name)) for j in near]) +
                         ", but no pin, axle or stud holds it.")
        else:
            hints.append("It touches nothing else in the model, so it may simply be loose.")
        if no_ports:
            hints.append("No holes or studs were found on " +
                         listed([brief(part_name(lib, parts[i].name)) for i in no_ports]) + ".")
        out.append({
            "title": listed([brief(part_name(lib, parts[i].name)) for i in members], 4),
            "units": sorted(comp),
            "parts": [{"i": i, "name": parts[i].name, "description": lib.description(parts[i].name)} for i in members],
            "touching": [{"i": j, "name": parts[j].name, "description": lib.description(parts[j].name),
                          "distance": round(touching[j], 1)} for j in sorted(touching, key=touching.get)[:8]],
            "hints": hints,
        })
    return {"pieces": out, "unconnected_units": sum(len(c) for c in pieces_units),
            "total_units": len(asm.units), "unconnected_parts": sum(len(p["parts"]) for p in out),
            "flexible": len(asm.flexible),
            "guessed": [{"i": i, "name": parts[i].name, "description": lib.description(parts[i].name)} for i in asm.guessed]}


def check_all(folders: list[Path], lib: Library) -> int:
    files = sorted(f for d in folders for f in Path(d).rglob("*") if f.suffix.lower() in (".ldr", ".mpd", ".io"))
    print(f"{'model':36s} {'parts':>5s} {'units':>5s} {'joints':>6s} {'loose':>5s} {'drive range':>12s} {'pins close':>10s}  status")
    bad = 0
    for f in files:
        try:
            t = time.time()
            lib = Library(lib.root)     # one library per model: custom parts never leak between files
            raw = f.read_bytes()
            parts = flatten_model(read_studio_io(raw) if f.suffix.lower() == ".io" else raw.decode("utf-8", "replace"), lib)
            fixed = apply_corrections(f, parts)
            asm = __import__("clutchwork.assemble", fromlist=["build"]).build(parts, lib)
            sim = Sim(asm)
            sim.auto_drive()
            r = sim.probe(1.0)
            rng = "none" if sim.drive is None else ("full turn" if r.get("full_turn") else f"{np.degrees(r['swept_rad']):.0f} deg")
            loose = len(sim.unreached)
            status = "ok" if sim.drive is not None and r.get("ok") and loose == 0 else (
                "NOTHING MOVES" if sim.drive is None else f"{loose} loose unit(s)" if loose else "check drive")
            if sim.drive is None:
                bad += 1
            print(f"{f.stem[:36]:36s} {len(parts):5d} {len(asm.units):5d} {len(asm.joints):6d} {loose:5d} "
                  f"{rng:>12s} {r.get('worst_loop_error_ldu', 0) * 0.4:8.3f}mm  {status}  ({time.time() - t:.1f}s)" + (f"  [{len(fixed)} correction(s)]" if fixed else ""))
        except Exception as e:
            bad += 1
            print(f"{f.stem[:36]:36s} FAILED: {type(e).__name__}: {e}")
    return bad


def main():
    from .server import find_library
    folders = [Path(a) for a in sys.argv[1:] if not a.startswith("--")] or [Path("models")]
    raise SystemExit(1 if check_all(folders, Library(find_library())) else 0)


if __name__ == "__main__":
    main()
