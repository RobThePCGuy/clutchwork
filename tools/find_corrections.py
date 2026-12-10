"""Look for mistakes in LDraw set files that leave a piece loose, and propose corrections for them.

    .venv\\Scripts\\python tools\\find_corrections.py models\\omr [--only=42082,8880]

It looks for a pin or axle running parallel to a pin hole (within 10 degrees) but 3 to 6 LDU off its line:
under 3 LDU the engine joins them anyway, and real parts cannot overlap like that, so one was placed a little
wrong. The proposal moves the part that has no exact connection anywhere else onto the line. Proposals go to data/corrections/<file>.json with status "proposed"; nothing is applied
until a different reader confirms each one against LEGO's instructions.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clutchwork.assemble import _classify, _shafts, build  # noqa: E402
from clutchwork.functions import load, where  # noqa: E402
from clutchwork.ldraw import AXLE, ROUND  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "corrections"
MOST_DEG, LO_LDU, HI_LDU = 10.0, 3.0, 6.0     # under 3 LDU the engine joins them anyway; past 6 it is not a near miss
EXACT_LDU = 0.5

def holes(lib, p):
    R, t = p.M[:3, :3], p.M[:3, 3]
    for port in lib.ports(p.name):
        if port.kind in (ROUND, AXLE):
            a = R @ port.axis
            yield R @ port.pos + t, a / (np.linalg.norm(a) or 1.0), port.kind


def near_miss(start, d, length, centre, axis):
    """How far the hole at `centre` must move to sit on the shaft, or None if it is not a near miss."""
    if abs(float(d @ axis)) < np.cos(np.radians(MOST_DEG)):
        return None
    s = float((centre - start) @ d)
    if s < -2 or s > length + 2:
        return None
    foot = start + d * s
    off = foot - centre
    return off if LO_LDU <= np.linalg.norm(off) <= HI_LDU else None


def propose(model: Path) -> list[dict]:
    """Pins or axles that run parallel to a pin hole but 3 to 6 LDU off it. Real parts cannot sit like that (the
    pin would cut through the hole's wall), so one of the two was placed a little wrong. The one that has no
    exact connection anywhere else is the one that slipped; if both have, the case is unclear and is left."""
    lib, parts = load(model, corrected=False)
    asm = build(parts, lib)
    centres = np.array([p.M[:3, 3] for p in parts])
    pins = {j: _shafts(lib, parts[j], asm.wverts[j], False) for j in range(len(parts))
            if _classify(lib.description(parts[j].name))}
    hole = {i: list(holes(lib, parts[i])) for i in range(len(parts))}
    exact: dict[int, int] = {}
    misses = []
    for j, shafts in pins.items():
        for i in np.flatnonzero(np.linalg.norm(centres - centres[j], axis=1) < 80):
            i = int(i)
            if i == j:
                continue
            for start, d, length, _ in shafts:
                for c, a, _k in hole[i]:
                    if abs(float(d @ a)) < np.cos(np.radians(MOST_DEG)):
                        continue
                    s = float((c - start) @ d)
                    if s < -2 or s > length + 2:
                        continue
                    off = start + d * s - c
                    n = float(np.linalg.norm(off))
                    if n <= EXACT_LDU:
                        exact[i] = exact.get(i, 0) + 1
                        exact[j] = exact.get(j, 0) + 1
                    elif LO_LDU < n <= HI_LDU:
                        misses.append((n, off, i, j))
    out, used = [], set()
    for n, off, i, j in sorted(misses, key=lambda m: m[0]):
        slipped, move = (i, off) if not exact.get(i) and exact.get(j) else (j, -off) if not exact.get(j) and exact.get(i) else (None, None)
        if slipped is None or slipped in used:
            continue
        used.add(slipped)
        other = j if slipped == i else i
        out.append({
            "what": f"{lib.description(parts[slipped].name)} sits {n:.1f} LDU off the line of "
                    f"{lib.description(parts[other].name)}, which real parts cannot do, so the two do not join",
            "parts": [{"part": parts[slipped].name, "index": slipped, "at": where(parts[slipped])}],
            "move": [round(float(x), 2) for x in move],
            "joins": {"part": parts[other].name, "index": other, "at": where(parts[other])},
            "found_by": "tools/find_corrections.py",
            "status": "proposed", "confirmed_by": "", "where": None, "notes": "",
        })
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")] or ["models/omr"]
    only = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--only=")), "")
    files = sorted(f for d in args for f in Path(d).glob("*.*") if f.suffix.lower() in (".ldr", ".mpd") and ( not only or any(o in f.stem for o in only.split(","))))
    OUT.mkdir(parents=True, exist_ok=True)
    total = 0
    for f in files:
        try:
            found = propose(f)
        except Exception as e:      # say so and carry on with the next file
            print(f"{f.stem}: FAILED {type(e).__name__}: {e}", flush=True)
            continue
        dest = OUT / f"{f.stem}.json"
        if found:
            old = json.loads(dest.read_text("utf-8")) if dest.exists() else {"corrections": []}
            kept = [c for c in old["corrections"] if c.get("status") == "confirmed"]
            known = {json.dumps(c["parts"]) for c in kept}
            rel = f.resolve().relative_to(ROOT).as_posix()
            dest.write_text(json.dumps({"model": rel, "corrections": kept + [c for c in found if json.dumps(c["parts"]) not in known]},
                                       indent=1), "utf-8")
            total += len(found)
        print(f"{f.stem}: {len(found)} proposed", flush=True)
    print(f"{total} proposed corrections in {len(files)} files")


if __name__ == "__main__":
    main()
