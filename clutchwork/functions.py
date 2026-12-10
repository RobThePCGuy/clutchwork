"""Does each set work like the real one? The answer key and the checker that scores the engine against it.

The answer key is data/functions/<model file stem>.json, written by people reading LEGO's own building
instructions (format: data/functions/FORMAT.md). This module never writes it. It only:

    python -m clutchwork.functions parts models/omr/42082-1.mpd [--find=gear] [--near=x,y,z --within=40]
                                                   list a model's parts, for writing the key (no engine)
    python -m clutchwork.functions validate [data/functions/42082-1.json ...]
                                                   check key files' shape and part references (no engine)
    python -m clutchwork.functions models [--only=42082] [--jobs=4] [--tag=name]
                                                   score every confirmed function in the engine
    (--drafts scores draft rows too, for testing the checker only; its file is marked and is never a baseline)

For each confirmed function the checker works the control in the real engine (turns it both ways through its
whole range, works the valve, or presses the suspension) and reports works / partly / no with the reason. Results
go to data/functions/results/<date>.json with the git commit they were measured at. Draft rows are listed in the
counts and never scored.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
KEY = ROOT / "data" / "functions"
NEAR_LDU = 4.0          # a part named by the key is found at most this far from where the key says it is


# --- reading the model ------------------------------------------------------------------------------------------
def load(model: Path, corrected: bool = True):
    """A fresh parts library for every model, so custom parts one file carries never leak into another. With
    `corrected`, Clutchwork's confirmed corrections for this file are applied (as the app does); the parts
    listing for writing the key reads the file as it is."""
    from .ldraw import Library, flatten_model, read_studio_io
    from .server import find_library
    lib = Library(find_library())
    raw = model.read_bytes()
    text = read_studio_io(raw) if model.suffix.lower() == ".io" else raw.decode("utf-8", "replace")
    parts = flatten_model(text, lib)
    if corrected:
        from .corrections import apply
        apply(model, parts)
    return lib, parts


def where(p) -> list[float]:
    return [round(float(x), 1) for x in p.M[:3, 3]]


def list_parts(model: Path, find: str = "", near: str = "", within: float = 40.0) -> list[dict]:
    lib, parts = load(model, corrected=False)
    centre = np.array([float(x) for x in near.split(",")]) if near else None
    out = []
    for i, p in enumerate(parts):
        d = lib.description(p.name)
        row = {"index": i, "part": p.name, "description": d, "colour": p.color, "at": where(p), "in": p.path}
        if find and find.lower() not in f"{p.name} {d} {p.path}".lower():
            continue
        if centre is not None and np.linalg.norm(p.M[:3, 3] - centre) > within:
            continue
        out.append(row)
    return out


FIELDS = {"id", "what", "kind", "where", "action", "control", "must_move", "must_stay", "status", "drafted_by"}
KINDS = {"gear train", "differential", "linear actuator", "pneumatics", "shock absorber", "chain or track", "turntable",
         "gear shift", "steering", "piston engine", "rack", "linkage", "winch", "other"}


def validate(path: Path) -> list[str]:
    """Shape and part references of one key file, without running the engine."""
    bad = []
    k = json.loads(path.read_text("utf-8"))
    for f in ("set", "model", "functions"):
        if f not in k:
            bad.append(f"missing '{f}'")
    if bad:
        return bad
    if Path(k["model"]).stem != path.stem:
        bad.append(f"file is named {path.stem} but describes {k['model']}")
    _, parts = load(ROOT / k["model"])
    ids = set()
    for fn in k["functions"]:
        fid = fn.get("id", "?")
        if fid in ids:
            bad.append(f"{fid}: id used twice")
        if not str(fid).startswith(path.stem + "/"):
            bad.append(f"{fid}: an id starts with its own file's name ({path.stem}/..), so ids stay unique across files")
        ids.add(fid)
        if missing := FIELDS - set(fn):
            bad.append(f"{fid}: missing {sorted(missing)}")
        if fn.get("kind") not in KINDS:
            bad.append(f"{fid}: kind '{fn.get('kind')}' is not one of the listed kinds")
        if fn.get("action") not in ("turn", "air", "press"):
            bad.append(f"{fid}: action must be turn, air or press")
        if fn.get("status") not in ("draft", "confirmed"):
            bad.append(f"{fid}: status must be draft or confirmed")
        if fn.get("status") == "confirmed" and (not fn.get("confirmed_by") or fn.get("confirmed_by") == fn.get("drafted_by")):
            bad.append(f"{fid}: confirmed by its own drafter, or by nobody")
        w = fn.get("where") or {}
        if not w.get("book") or not isinstance(w.get("page"), int):
            bad.append(f"{fid}: 'where' needs a book and a page number")
        if fn.get("control") is None:
            continue
        for role in ("control", "must_move", "must_stay"):
            refs = fn.get(role) or []
            for ref in ([refs] if isinstance(refs, dict) else refs):
                i, why = resolve(ref, parts)
                if i is None:
                    bad.append(f"{fid} {role}: {why}")
                elif i != ref.get("index"):
                    bad.append(f"{fid} {role}: index {ref.get('index')} is not {ref['part']} at {ref['at']} (found it at {i})")
        if not fn.get("must_move"):
            bad.append(f"{fid}: nothing listed that must move")
    return bad


def resolve(ref: dict, parts) -> tuple[int | None, str]:
    """The part a key row names: its number at its place in the flattened file, else the same part nearest to
    where the key says it is. Never a guess beyond NEAR_LDU."""
    name = ref["part"].lower()
    at = np.asarray(ref["at"], float)
    i = ref.get("index")
    if isinstance(i, int) and 0 <= i < len(parts) and parts[i].name.lower() == name \
            and np.linalg.norm(parts[i].M[:3, 3] - at) <= NEAR_LDU:
        return i, ""
    near = [(float(np.linalg.norm(p.M[:3, 3] - at)), j) for j, p in enumerate(parts) if p.name.lower() == name]
    near = [x for x in near if x[0] <= NEAR_LDU]
    if not near:
        return None, f"the model file has no {ref['part']} at {ref['at']}"
    return min(near)[1], ""


# --- working a control ------------------------------------------------------------------------------------------
def _drive_for(sim, u: int) -> int | None:
    """The joint that turns the control's piece: the one joining it toward the frame, else any it sits on."""
    up = sim.parent.get(u)
    if up is not None and up[1] in sim.dofs and not sim.asm.joints[up[1]].ball:
        return up[1]
    for k, j in enumerate(sim.asm.joints):
        if u in (j.a, j.b) and k in sim.dofs and not j.ball:
            return k
    return None


def _turn(sim, k: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """Sweep drive k both ways through its whole range. Units seen to move, chain loops that crawled, the report."""
    sim.set_drive(k)
    r = sim.probe(1.0, count_hit_time=False)
    return sim._seen.copy(), sim._crawled.copy(), r


def _air(sim, n: int) -> np.ndarray:
    from .physics import AIR_PROBE_LDU
    seen = np.zeros(len(sim.asm.units), bool)
    for goal in (False, True):
        sim.reset()
        sim.set_air(n, goal)
        for _ in range(200):
            if n not in sim.air_goal:
                break
            sim._air_advance(0.0, AIR_PROBE_LDU)
            seen |= sim._shifted()
    sim.reset()
    return seen


def _unit_corners(sim) -> np.ndarray:
    """The 8 corners of each unit's box as built (LDU), kept on the sim so a press computes them once."""
    got = getattr(sim, "_unit_box_corners", None)
    if got is None:
        out = []
        members: list[list[int]] = [[] for _ in sim.asm.units]     # every part graded with the unit, pins and axles too
        for i, u in enumerate(sim.asm.part_unit):
            if 0 <= u < len(members) and len(sim.asm.wverts[i]):
                members[u].append(i)
        for m in members:
            v = [sim.asm.wverts[p] for p in m]
            if v:
                lo, hi = np.min([w.min(0) for w in v], axis=0), np.max([w.max(0) for w in v], axis=0)
            else:
                lo = hi = np.zeros(3)
            out.append([[(lo, hi)[i >> k & 1][k] for k in range(3)] for i in range(8)])
        got = sim._unit_box_corners = np.array(out, float)
    return got


def _shifted_against(sim, ref: int) -> np.ndarray:
    """Units that moved as seen from unit `ref` (the tyre on the ground), measured at the corners of each unit's box
    (every part graded with the unit). A unit counts only when both tests agree: its corners travelled relative to
    the reference's middle (axes as built), AND its corners moved in the reference's own frame. A tyre rolling during
    the press fools only the second test; parts swinging rigidly with the reference fool only the first."""
    from .physics import M_PER_LDU, SEEN_LDU
    ids = np.array([sim.body_of_unit[u] for u in range(len(sim.asm.units))])
    R = sim.data.xmat[ids].reshape(-1, 3, 3)
    x = sim.data.xpos[ids] / M_PER_LDU
    box = _unit_corners(sim)                                        # (units, 8, 3), as built
    corners = np.einsum("nij,nkj->nki", R, box) + x[:, None, :]
    ref_mid = R[ref] @ sim._centres[ref] + x[ref]
    travelled = np.linalg.norm(corners - box - (ref_mid - sim._centres[ref]), axis=2).max(1) > SEEN_LDU
    in_ref = (corners - x[ref]) @ R[ref]                            # corners in the reference unit's own frame
    posed = np.linalg.norm(in_ref - box, axis=2).max(1) > SEEN_LDU
    return travelled & posed


SHOCK_GIVES_LDU = 1.0       # a shock named in a press row must shorten at least this much to count as worked


def _press(sim, u: int, point, ground: int | None = None) -> tuple[np.ndarray, str, dict]:
    """Press the body down at `point` on unit `u`. The engine holds the frame still and lifts the wheels; the
    answer key describes the real set, where the wheels stay on the ground and the body goes down. So movement
    is judged as seen from `ground` (the row's first must_stay part, a tyre or wheel) when it is given."""
    sim.reset()
    r = sim.start_push(u, point)
    seen = np.zeros(len(sim.asm.units), bool)
    gave: dict[int, float] = {}                 # each shock's most shortening during the press (LDU)
    if not r.get("ok"):
        return seen, r.get("why", "it cannot be pressed"), gave
    for pose in sim.push["path"]:
        sim._pose(pose)
        seen |= sim._shifted() if ground is None else _shifted_against(sim, ground)
        for k, v in sim.shortened_ldu().items():
            gave[k] = max(gave.get(k, 0.0), v)          # shortening only: a shock that stretches was not pressed
    sim.end_push()
    sim.reset()
    return seen, "", gave


def _moved_parts(sim, seen: np.ndarray, crawled: np.ndarray | None) -> set[int]:
    a = sim.asm
    out = {i for i, u in enumerate(a.part_unit) if 0 <= u < len(seen) and seen[u]}
    if crawled is not None:
        for n, loop in enumerate(a.loops):
            if n < len(crawled) and crawled[n]:
                out |= set(loop.links) | set(loop.riders)
    return out


def _grade(moved: set[int], must: dict[int, str], still: dict[int, str], *,
           reachable: set[int] | None = None, sweep_complete: bool = True) -> tuple[str, str]:
    if reachable is None:
        reachable = moved
    got = must.keys() & reachable
    late = [name for i, name in must.items() if i in moved and i not in reachable]
    miss = [name for i, name in must.items() if i not in moved]
    wrong = [name for i, name in still.items() if i in moved]
    reasons = []
    if late:
        reason = "The simulation first moved " + ", ".join(late) + " after a blocking collision"
        reasons.append(reason if sweep_complete else reason + " in the range checked so far")
    if miss:
        reasons.append(("did not move: " if got or late else "nothing it should move moved: ") + ", ".join(miss))
    if wrong:
        reasons.append("moved but should stay still: " + ", ".join(wrong))
    if not got:
        return "no", "; ".join(reasons)
    return ("partly", "; ".join(reasons)) if reasons else ("works", "")


def _grade_turn(sim, report, moved, must, still):
    # The probe combines movement up to first contact independently in each direction.
    reachable = _moved_parts(sim, sim._seen_before_hit, sim._crawled_before_hit) if report["first_hit"] else moved
    return _grade(moved, must, still, reachable=reachable, sweep_complete=report["sweep_complete"])


def check_function(sim, parts, lib, fn: dict) -> dict:
    out = {"id": fn["id"], "what": fn["what"]}
    refs = {}
    for key in ("control",):
        i, why = resolve(fn["control"], parts)
        if i is None:
            return {**out, "result": "no", "why": "control not found: " + why}
        refs["control"] = i
    must, still = {}, {}
    for ref in fn.get("must_move", []):
        i, why = resolve(ref, parts)
        if i is None:
            return {**out, "result": "no", "why": "a part it should move was not found: " + why}
        must[i] = ref.get("name") or lib.description(parts[i].name)
    for ref in fn.get("must_stay", []):
        i, why = resolve(ref, parts)
        if i is None:
            return {**out, "result": "no", "why": "a part that should stay still was not found: " + why}
        still[i] = ref.get("name") or lib.description(parts[i].name)
    c = refs["control"]
    u = sim.asm.part_unit[c]
    if u < 0:
        return {**out, "result": "no", "why": "the control is not attached to anything the engine understands"}
    action = fn.get("action", "turn")
    via = ""
    if action == "air":
        n = next((n for n, ctl in enumerate(sim.asm.controls)
                  if ctl.valve == c or any(p == c for p, *_ in ctl.levers)
                  or any(c in sim.asm.cylinders[cy].body or c in sim.asm.cylinders[cy].rod
                         for cy in ctl.cylinders)), None)
        if n is None:
            return {**out, "result": "no", "why": "the engine finds no air valve or cylinder control at this part"}
        moved = _moved_parts(sim, _air(sim, n), None)
        result, why = _grade(moved, must, still)
    elif action == "press":
        first = next(iter(still), None)
        if first is None or sim.asm.part_unit[first] < 0:
            return {**out, "result": "no", "why": "a press is judged from the first part that should stay still (a tyre "
                    "on the ground), and " + ("the row names none" if first is None else "that part is not attached to anything")}
        seen, why, gave = _press(sim, u, parts[c].M[:3, 3], sim.asm.part_unit[first])
        if why:
            return {**out, "result": "no", "why": "pressing here does nothing: " + why}
        moved = _moved_parts(sim, seen, None)
        # a shock half named as moving only counts when its own shock really shortened
        for k, sh in sim.shocks.items():
            if gave.get(k, 0.0) < SHOCK_GIVES_LDU:
                moved -= set(sh.body) | set(sh.piston)
        result, why = _grade(moved, must, still)
    else:
        k = _drive_for(sim, u)
        if k is None:
            return {**out, "result": "no", "why": "the control is held solid: the engine finds no joint that turns it"}
        seen, crawled, r = _turn(sim, k)
        moved = _moved_parts(sim, seen, crawled)
        out["turned"] = sim.asm.joints[k].label
        out["pieces_moved"] = int(seen.sum())
        if r.get("swept_rad", 0) < 0.05:
            lim = [x for x in (r.get("limited_by") or {}).values() if x]
            return {**out, "result": "no", "why": "the control cannot turn: " + ("; ".join(dict.fromkeys(lim)) or "it is held solid")}
        if int(seen.sum()) <= 1 and not crawled.any():
            why = "turning it moves nothing else: in this file it spins free on its own axle"
            return {**out, "result": "no", "why": why}
        result, why = _grade_turn(sim, r, moved, must, still)
    # a gearbox may have to be in the right position: try each driving ring's positions, one ring at a time
    if result != "works" and action == "turn" and sim.asm.shifts:
        # Among equally blocked settings, report the one that actually drove the required outputs.
        rank = {"no": 0, "partly": 1, "works": 2}
        best_rank = rank[result], len(must.keys() & moved)
        best = (result, why, "")
        for i, sh in enumerate(sim.asm.shifts):
            for pos in sh.offsets:
                if pos == sim.shift_pos[i]:
                    continue
                sim.shift_pos[i] = pos
                sim._apply_clutches()
                seen, crawled, r = _turn(sim, k)
                moved2 = _moved_parts(sim, seen, crawled)
                res2, why2 = _grade_turn(sim, r, moved2, must, still)
                candidate = rank[res2], len(must.keys() & moved2)
                if candidate > best_rank:
                    best_rank = candidate
                    best = (res2, why2, f"with gear shift {i + 1} in position {pos}")
                    out["pieces_moved"] = int(seen.sum())
                sim.restore_shifts()
                sim._apply_clutches()
            if best[0] == "works":
                break
        result, why, via = best
    return {**out, "result": result, "why": why, **({"setting": via} if via else {})}


def check_model(job: tuple[str, list[dict]]) -> list[dict]:
    """Score the confirmed functions of one model file (run in its own process: one library per model)."""
    from . import cancel  # noqa: F401  (the engine checks it while sweeping)
    from .assemble import build
    from .physics import Sim
    model, fns = job
    t = time.time()
    try:
        lib, parts = load(ROOT / model)
        sim = Sim(build(parts, lib))
    except Exception as e:
        return [{"id": f["id"], "what": f["what"], "result": "no", "why": f"the model would not load: {e}"} for f in fns]
    out = []
    for f in fns:
        try:
            r = check_function(sim, parts, lib, f)
        except Exception as e:
            r = {"id": f["id"], "what": f["what"], "result": "no", "why": f"the checker failed: {type(e).__name__}: {e}"}
        sim.reset()
        out.append(r)
    for r in out:
        r["model"] = model
    print(f"{model}: {sum(r['result'] == 'works' for r in out)}/{len(out)} work ({time.time() - t:.0f}s)", flush=True)
    return out


def model_record(model: Path, folder: Path) -> dict:
    """The data file written for a model, found by the file's contents and never by its name or place: a copy
    of a shipped set under any name is that set, and a different file that borrows a set's name is not.
    packaging/model-sha256.json holds the SHA-256 of every set file the data was written against."""
    try:
        digest = sha256(Path(model).read_bytes()).hexdigest()
        fingerprints = json.loads((ROOT / "packaging" / "model-sha256.json").read_text("utf-8"))
        for original, known in fingerprints.items():
            if known != digest:
                continue
            record_file = folder / (Path(original).stem + ".json")
            if record_file.is_file():
                record = json.loads(record_file.read_text("utf-8"))
                if record.get("model") == original:
                    return record
    except (OSError, ValueError):
        pass
    return {}


def rows_for(model: Path) -> list[dict]:
    """The answer-key rows for a model file, if the key has it."""
    return model_record(model, KEY).get("functions", [])


def read_key(only: str = "") -> list[dict]:
    keys = []
    for f in sorted(KEY.glob("*.json")):
        if only and not any(o in f.stem for o in only.split(",")):
            continue
        keys.append(json.loads(f.read_text("utf-8")))
    return keys


def commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "clutchwork", "web"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return sha + ("+uncommitted changes" if dirty else "")
    except OSError:
        return "unknown"


def score(only: str = "", jobs: int = 4, drafts_too: bool = False) -> dict:
    keys = read_key(only)
    work, drafts, confirmed, unmatched = [], 0, 0, 0
    for k in keys:
        fns = [f for f in k["functions"] if f.get("status") == "confirmed" or drafts_too]
        drafts += sum(f.get("status") != "confirmed" for f in k["functions"])
        confirmed += len(fns)
        unmatched += sum(not f.get("control") for f in fns)    # listed, but no part in the file to work
        fns = [f for f in fns if f.get("control")]
        if fns:
            work.append((k["model"], fns))
    results = []
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as ex:
        for rs in ex.map(check_model, work):
            results.extend(rs)
    count = {r: sum(x["result"] == r for x in results) for r in ("works", "partly", "no")}
    report = {**({"WARNING": "drafts were scored: not a baseline, never quote these numbers"} if drafts_too else {}),"measured": time.strftime("%Y-%m-%d %H:%M"), "commit": commit(), "sets": len({k["set"] for k in keys}),
              "model_files": len(keys), "confirmed": confirmed, "drafts_not_scored": drafts,
              "confirmed_without_a_part_to_work": unmatched, "count": count,
              "results": results}
    return report


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opt = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in sys.argv[1:] if a.startswith("--"))
    if "help" in opt or "h" in opt or not args or args[0] not in ("parts", "validate", "models"):
        print(__doc__)
        return
    if args and args[0] == "validate":
        files = [Path(a) for a in args[1:]] or sorted(KEY.glob("*.json"))
        bad = 0
        for f in files:
            for b in validate(f):
                bad += 1
                print(f"{f.name}: {b}")
        print(f"{len(files)} file(s) checked, {bad} problem(s)")
        raise SystemExit(1 if bad else 0)
    if args and args[0] == "parts":
        rows = list_parts(Path(args[1]), opt.get("find", ""), opt.get("near", ""), float(opt.get("within", "40")))
        for r in rows:
            print(f"{r['index']:5d}  {r['part']:18s} {r['colour']:4d}  {str(r['at']):28s} {r['description'][:60]:60s}  {r['in']}")
        return
    report = score(opt.get("only", ""), int(opt.get("jobs", "4")), "drafts" in opt)
    out = KEY / "results"
    out.mkdir(parents=True, exist_ok=True)
    name = out / (time.strftime("%Y-%m-%d") + (f"-{opt['tag']}" if "tag" in opt else "") +
                  ("-DRAFTS" if "drafts" in opt else "") + ".json")
    name.write_text(json.dumps(report, indent=1), "utf-8")
    c = report["count"]
    if report.get("WARNING"):
        print("\nDRAFT ROWS SCORED: testing only, not a baseline")
    print(f"\n{report['confirmed']} confirmed functions in {report['model_files']} model files "
          f"({report['drafts_not_scored']} drafts not scored, {report['confirmed_without_a_part_to_work']} with no part "
          f"in the file to work): {c['works']} work, {c['partly']} partly, {c['no']} no")
    print(f"measured {report['measured']} at {report['commit']} -> {name.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
