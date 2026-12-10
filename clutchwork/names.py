"""Names a builder can read, for the joints the viewer lists and the parts it talks about.

The `label` on a joint stays as it is (it carries part numbers, which the tools and checkers match on)."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

# what a drive is, most useful first: the list is offered in this order
MAIN, GEARS, OTHER = "Main inputs", "Gear shafts", "Other joints"
_LONGEST = 30


def part_name(lib, name: str) -> str:
    """The library's description of a part without its filing marks, or the file name if it has none."""
    d = (lib.description(name) or "").lstrip("~_=| ").strip()
    d = re.sub(r"\s+", " ", re.sub(r"^Technic\s+", "", d))
    return d or name.removesuffix(".dat")


def brief(text: str, most: int = _LONGEST) -> str:
    """A name cut at a word, for places with little room."""
    if len(text) <= most:
        return text
    text = re.sub(r"\s*\([^)]*\)?$", "", text) or text
    if len(text) <= most:
        return text
    return text[:most].rsplit(" ", 1)[0].rstrip(" ,/(") + "…"


def listed(names: list[str], most: int = 3) -> str:
    """Names with a count for repeats: "Beam 7 x2, Pin and 3 more"."""
    seen = Counter(names)
    first = [f"{n} x{c}" if c > 1 else n for n, c in seen.most_common(most)]
    more = sum(c for _, c in seen.most_common()[most:])
    return ", ".join(first) + (f" and {more} more" if more else "")


def _teeth(counts: list[int]) -> str:
    """"24 and 8 teeth"; a worm has a single thread, so it is called what it is."""
    plain = [str(t) for t in counts if t > 1]
    said = (["worm"] if len(plain) < len(counts) else []) + ([" and ".join(plain) + " teeth"] if plain else [])
    return ", ".join(said)


def _unit_names(asm, lib) -> list[str]:
    """What to call each rigid unit: its biggest gear, else its wheel, else its largest part."""
    out = []
    for unit in asm.units:
        teeth = [asm.gears[i].teeth for i in unit.parts if i in asm.gears]
        if teeth:
            out.append(f"{max(teeth)} tooth gear" if max(teeth) > 1 else "worm gear")
            continue
        drawn = [i for i in unit.parts if len(asm.wverts[i])]
        if not drawn:
            out.append("part")
            continue
        wheels = [i for i in drawn if part_name(lib, asm.parts[i].name).startswith(("Wheel", "Tyre", "Tire"))]
        big = max(wheels or drawn, key=lambda i: float(np.ptp(asm.wverts[i], axis=0).sum()))
        out.append(brief(part_name(lib, asm.parts[big].name)))
    return out


def _cranks(asm, frame: set) -> dict[int, int]:
    """Hinges that are crankshafts, found from the shape of the linkage rather than the parts: the turning
    piece carries a pin off its own axis, a rod on that pin carries another pin, and the piece on that pin
    slides in a straight line. Joint index -> how many sliding pieces (pistons) it works."""
    near: dict[int, list[int]] = {}
    for k, j in enumerate(asm.joints):
        near.setdefault(j.a, []).append(k)
        near.setdefault(j.b, []).append(k)
    # pieces that slide against the frame (an engine's pistons), not the free play of an axle in its holes
    slid = set()
    for j in asm.joints:
        if (j.slides or j.prismatic) and not j.spring and j.cylinder is None and (j.a in frame) != (j.b in frame):
            slid.add(j.b if j.a in frame else j.a)
    slid -= frame
    out = {}
    for k, j in enumerate(asm.joints):
        if j.slides or j.prismatic or j.ball or (j.a in frame) == (j.b in frame):     # it must turn in the frame
            continue
        axis = j.axis / (np.linalg.norm(j.axis) or 1.0)
        pistons = set()
        crank = j.b if j.a in frame else j.a
        for k2 in near.get(crank, []):
            j2 = asm.joints[k2]
            if k2 == k or j2.slides or j2.prismatic:
                continue
            off = j2.pivot - j.pivot
            if np.linalg.norm(off - axis * (off @ axis)) < 4.0:      # on the axis: not a crank pin
                continue
            # from the crank pin, through the rod (and any pin pieces) to a piece sliding against the frame
            seen, edge = {crank}, [j2.b if j2.a == crank else j2.a]
            for _ in range(3):
                nxt = []
                for u in edge:
                    if u in seen or u in frame:
                        continue
                    seen.add(u)
                    if u in slid:
                        pistons.add(u)
                        continue
                    for k3 in near.get(u, []):
                        j3 = asm.joints[k3]
                        if not (j3.slides or j3.prismatic):
                            nxt.append(j3.b if j3.a == u else j3.a)
                edge = nxt
        if pistons:
            out[k] = len(pistons)
    return out


def key_names(asm, sim, rows: list[dict]) -> dict[int, str]:
    """Drive names from the answer key: a confirmed row's control, worked through the joint that turns it,
    gives that joint the row's own name for the control (written by someone reading LEGO's instructions)."""
    from .functions import _drive_for, resolve
    out = {}
    for fn in rows:
        if fn.get("status") != "confirmed" or not fn.get("control") or fn.get("action", "turn") != "turn":
            continue
        i, _ = resolve(fn["control"], asm.parts)
        if i is None or asm.part_unit[i] < 0:
            continue
        k = _drive_for(sim, asm.part_unit[i])
        said = (fn["control"].get("name") or "").strip()
        if k is not None and said and k not in out:
            out[k] = said[0].upper() + said[1:]
    return out


def joint_names(asm, sim, lib, key: list[dict] | None = None) -> tuple[list[str], list[str]]:
    """For every joint: a readable name, and which group of drives it belongs to. Names do not repeat.
    `key`: the model's answer-key rows, if it has some; confirmed rows name the drives they work."""
    units = _unit_names(asm, lib)
    cranks = _cranks(asm, {asm.anchor})
    told = key_names(asm, sim, key or [])
    child, below = {}, Counter()
    for u, up in sim.parent.items():
        if up is None:
            continue
        child[up[1]] = (u, up[0])
        p = up
        while p is not None:                    # how much hangs off each joint, to list the big ones first
            below[p[1]] += 1
            p = sim.parent.get(p[0])
    actuators = {k for k, _, _, _ in sim.threads}
    chain_wheels = {k for turns in sim.loop_turns for k, _ in turns}
    names, groups = [""] * len(asm.joints), [OTHER] * len(asm.joints)
    counted: Counter = Counter()
    order = sorted(range(len(asm.joints)), key=lambda k: (-below[k], k))
    for k in order:
        j = asm.joints[k]
        moved, on = child.get(k, (j.b, j.a))
        teeth = sorted({asm.gears[i].teeth for i in asm.units[moved].parts if i in asm.gears}, reverse=True)
        pair = f"{units[moved]} turning on {units[on]}"
        slide = f"{units[moved]} sliding on {units[on]}"
        group, kind, extra = OTHER, "", ""
        if j.motor:
            group, kind = MAIN, "Motor"
        elif k in actuators:
            group, kind = MAIN, "Linear actuator"
        elif j.label.startswith("turntable drive"):
            group, kind = MAIN, "Turntable"
        elif j.label.startswith("gear ring drive"):
            group, kind = MAIN, "Gear ring"
        elif j.label.startswith("rack drive"):
            group, kind = MAIN, "Rack drive"
        elif j.label.startswith("planetary hub"):
            group, kind = MAIN, j.label.capitalize()
        elif k in chain_wheels:
            group, kind = MAIN, "Chain wheel"
            extra = f" ({_teeth(teeth[:1])})" if teeth else ""
        elif j.label.startswith("differential"):
            group, kind = MAIN, j.label[0].upper() + j.label[1:]
        elif j.crank or k in cranks:
            group, kind = MAIN, "Engine crankshaft" if j.crank or cranks[k] > 1 else "Crank"
            if not j.crank:
                extra = f" ({cranks[k]} pistons)" if cranks[k] > 1 else " (works a sliding piece)"
        elif j.spring:
            kind, extra = "Shock", f": {slide}"
        elif j.cylinder is not None:
            kind, extra = "Air cylinder", f": {slide}"
        elif j.slides or j.prismatic:
            kind, extra = "", slide
        elif teeth:
            group, kind = GEARS, "Gear shaft"
            extra = f": {_teeth(teeth[:3])}"
        else:
            kind, extra = "", pair
        groups[k] = group
        if k in told:                           # the instructions' own word for this control
            groups[k] = MAIN
            counted[told[k]] += 1
            names[k] = told[k] + (f" ({counted[told[k]]})" if counted[told[k]] > 1 else "")
        elif kind.startswith("Differential"):
            names[k] = kind
        elif extra.startswith(":") or not kind:
            counted[kind + extra] += 1
            n = counted[kind + extra]
            names[k] = kind + extra + (f" ({n})" if n > 1 else "")
        else:
            counted[kind] += 1
            names[k] = f"{kind} {counted[kind]}{extra}"
    return names, groups
