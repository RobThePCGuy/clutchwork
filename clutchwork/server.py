"""Local web server: serves the viewer, the LDraw library, and live poses."""
from __future__ import annotations

import argparse
import base64
import binascii
import copy
import hashlib
import json
import mimetypes
import os
import re
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

from . import cancel
from .assemble import build
from .corrections import apply as apply_corrections
from .first_pick import first_pick
from .first_run import Fetch, own_library
from .functions import rows_for
from .ldraw import Library, damaged_lines, flat_ldr, flatten_model, read_studio_io
from .diagnose import diagnose, part_card
from .names import GEARS, MAIN, OTHER, brief, joint_names, listed, part_name
from .physics import Sim
from .pneumatics import tube_poses, visual_hoses

WEB = Path(__file__).resolve().parent.parent / "web"
OPENED = Path.home() / ".clutchwork" / "opened"        # copies of the files a person opens from the page
_NO_SHAPE = re.compile(r"part (.+) has no geometry in the library")


class Unreadable(Exception):
    """A file that cannot be opened as a model; the message says why, in plain words."""


class State:
    def __init__(self, lib: Library | None, model_dirs: list[Path]):
        self.lib = lib              # None until the parts library is on this computer (first start)
        self.fetch = Fetch()
        self.token = ""             # the launcher's own secret: only it may hand over files from elsewhere
        self.viewers = 0            # pages watching right now, and when the last one went away
        self.alone_since = time.time()
        self.model_dirs = model_dirs
        self.lock = threading.Lock()
        self.load_lock = threading.Lock()   # one model is built at a time (the library holds the file's own parts)
        self.asked = 0.0            # when the newest model was asked for: older builds give up
        self.loading = ""           # the name of the model being built
        self.stage = ""
        self.stage_n = 0
        self.stage_of = 6
        self.serial = 0             # goes up with each model, so a page can tell it is showing an old one
        self.path = ""
        self.sim: Sim | None = None
        self.asm = None
        self.flat = ""
        self.flat_tag = ""          # names the drawing in self.flat, so a page can tell its preview is the same one
        self.preview: dict = {}     # the model being opened, drawn before its mechanics are worked out
        self.name = ""
        self.paused = False
        self.frame = 0
        self._pose_session = str(time.time_ns())
        self.latest = json.dumps({"session": self._pose_session})
        self._pose_key = self._pose_data = None
        self.report: dict = {}
        self.sweep_job: object | None = None
        self.sweep_revision = 0
        self.moving: list = []
        self.air: list = []
        self.diag: dict = {}
        self.names: list = []       # a readable name and a group for every joint
        self.groups: list = []
        self.touch: list = []       # part pairs passing through each other now (drives run through hits)
        self.watch_hits = True      # the person can switch the live hit check off (it costs up to half the CPU)
        self.stop_at_blocks = True  # the drive halts where one rigid part would run into another
        self.sprung: list = []
        self.drawn_hoses: list = []

    def models(self) -> list[dict]:
        out = []
        for d in self.model_dirs:
            if d.is_dir():
                for p in sorted(d.rglob("*")):
                    if p.suffix.lower() in (".ldr", ".mpd", ".io") and len(p.relative_to(d).parts) <= 3:
                        out.append({"name": p.stem, "path": str(p)})
        return titled(out)

    def allowed(self, path: Path) -> bool:
        path = path.resolve()
        return any(d.resolve() in path.parents for d in self.model_dirs)

    def load(self, path: Path, asked: float | None = None):
        """Open a model. A newer request makes an older one give up, raising cancel.Cancelled."""
        ticket = float(asked or time.time() * 1000)
        with self.lock:
            if ticket < self.asked:
                raise cancel.Cancelled
            self.asked, self.loading, self.stage, self.preview = ticket, path.stem, "", {}
            self._publish()
        try:
            with self.load_lock:
                cancel.watch(lambda: self.asked != ticket)
                try:
                    self._load(path)
                finally:
                    cancel.watch(None)
        finally:
            with self.lock:
                if self.asked == ticket:
                    self.loading = ""
                    self.stage = ""
                    self.preview = {}
                    self._publish()

    def cancel(self) -> dict:
        with self.lock:
            if not self.loading:
                return {"ok": True, "was": False}
            self.asked = time.time() * 1000
            self.loading = ""
            self.stage = ""
            self.preview = {}
            self._publish()
            return {"ok": True, "was": True}

    def _stage(self, label: str, n: int):
        cancel.check()
        with self.lock:
            cancel.check()
            self.stage, self.stage_n = label, n
            self._publish()

    def _load(self, path: Path):
        if self.lib is None:
            raise Unreadable("The LEGO parts library is not on this computer yet.")
        self._stage("Reading the model file", 1)
        try:
            raw = path.read_bytes()
        except OSError as e:
            raise Unreadable(f"The file could not be read ({e.strerror}).") from e
        if path.suffix.lower() == ".io":        # a BrickLink Studio file: a zip holding an LDraw model
            try:
                text = read_studio_io(raw)
            except (RuntimeError, ValueError, OSError) as e:
                raise Unreadable("This .io file could not be opened.") from e
        else:
            text = raw.decode("utf-8", "replace")
        cancel.check()
        self._stage("Identifying LEGO parts", 2)
        lib = Library(self.lib.root)    # its own: the model on screen keeps its custom parts while this one loads
        parts = flatten_model(text, lib)
        if not parts:
            raise Unreadable("There are no LEGO parts in this file.")
        names = {p.name for p in parts}
        if not any(n in lib.local or lib.find(n) is not None for n in names):
            raise Unreadable("None of the parts in this file are in your parts library, for example "
                             f"{sorted(names)[0]}.")
        fixed = apply_corrections(path, parts)      # the only step that moves parts: the picture is final from here
        flat = flat_ldr(parts, lib)
        tag = hashlib.sha1(flat.encode()).hexdigest()[:16]
        cancel.check()
        with self.lock:             # the page may draw it now, while the mechanics are worked out
            cancel.check()
            self.preview = {"seq": self.asked, "name": path.stem, "path": str(path), "parts": len(parts),
                            "tag": tag, "flat": flat}
        self._stage("Finding mechanical connections", 3)
        asm = build(parts, lib)
        asm.notes.extend(fixed)
        cancel.check()
        self._stage("Preparing the mechanisms", 4)
        sim = Sim(asm)
        sim.auto_drive()
        first_pick(sim, lib, path)      # the drive a person would pick, for the viewer only
        cancel.check()
        self._stage("Testing how far it moves", 5)
        report = sim.probe(1.0)
        report["gear_meshes"] = len(sim.gear_pairs)
        air = air_info(asm, sim.probe_controls())
        moving = sim.seen_flags()
        sprung = sim.sprung_units()
        cancel.check()
        self._stage("Checking the details", 6)
        diag = diagnose(asm, sim, lib)
        sim.prepare_ground(lib)
        drawn_hoses = visual_hoses(parts, asm.wverts, asm.part_unit, lib)
        joint_said, groups = joint_names(asm, sim, lib, rows_for(path))
        damaged = damaged_lines(text)
        if damaged:
            asm.notes.append(f"{damaged} damaged line{'s' if damaged > 1 else ''} in this file could not be read and "
                             f"{'were' if damaged > 1 else 'was'} left out.")
        cancel.check()
        with self.lock:
            cancel.check()
            self.asm, self.sim, self.name, self.path, self.lib = asm, sim, path.stem, str(path), lib
            self.flat, self.report, self.air, self.moving, self.sprung = flat, report, air, moving, sprung
            self.flat_tag = tag
            self.diag, self.names, self.groups = diag, joint_said, groups
            self.drawn_hoses = drawn_hoses
            self.touch = []      # the last model's touching pairs name parts this one may not have
            self.paused = False
            self.serial += 1
            self.stage = ""
            self._finish_sweep_in_background()
            self._publish()

    def _stop_sweep(self):
        if self.sweep_job is not None:
            self.sweep_job = None
            self.sweep_revision += 1

    def _prepare_drive_sweep(self):
        """Forget results for the previous choice without making an info request probe the live solver."""
        s = self.sim
        s.range = None
        s._moved_for = s.drive
        s._moved = np.zeros(len(s.asm.units), bool)
        s._seen = np.zeros_like(s._moved)
        s._crawled = np.zeros(len(s.asm.loops), bool)
        self.moving = s.seen_flags()
        self.report = {"gear_meshes": len(s.gear_pairs), "sweep_complete": s.drive is None}
        self.sweep_revision += 1

    def _drive_range_unchecked(self):
        return self.report.get("sweep_complete") is False and "swept_rad" not in self.report

    def _finish_sweep_in_background(self):
        """Called under the state lock. A long sweep runs on its own solver and pose."""
        self._stop_sweep()
        if self.report.get("sweep_complete", True):
            return
        live = self.sim
        worker = copy.deepcopy(live, {id(self.asm): self.asm})
        serial, drive, shifts = self.serial, live.drive, tuple(live.shift_pos)
        passes = (True, False) if self._drive_range_unchecked() else (False,)
        job = self.sweep_job = object()

        def superseded():
            return (self.sweep_job is not job or self.serial != serial or self.sim is not live
                    or live.drive != drive or tuple(live.shift_pos) != shifts)

        def finish():
            cancel.watch(superseded)
            try:
                for preliminary in passes:
                    cancel.check()
                    report = worker.probe() if preliminary else worker.probe(time_budget=None)
                    with self.lock:
                        cancel.check()
                        live.range = worker.range
                        live._moved_for = worker._moved_for
                        live._moved, live._seen, live._crawled = worker._moved, worker._seen, worker._crawled
                        self.moving = live.seen_flags()
                        self.report.update(report)
                        if report["sweep_complete"]:
                            self.sweep_job = None
                        self.sweep_revision += 1
                        self._publish()
                    if report["sweep_complete"]:
                        break
            except cancel.Cancelled:
                pass
            finally:
                cancel.watch(None)
                with self.lock:
                    if self.sweep_job is job:
                        self.sweep_job = None
                        self.sweep_revision += 1
                        self._publish()

        threading.Thread(target=finish, daemon=True).start()

    def info(self) -> dict:
        a, s = self.asm, self.sim
        chain_wheels = {k for turns in s.loop_turns for k, _ in turns}
        order = {MAIN: 0, GEARS: 1, OTHER: 2}
        below: Counter = Counter()
        for up in s.parent.values():
            while up is not None:
                below[up[1]] += 1
                up = s.parent.get(up[0])
        # only joints that can be driven are offered; the one in use is always listed
        drives = [k for k, j in enumerate(a.joints)
                  if k == s.drive or (k in s.dofs and not j.ball and (not (j.slides or j.prismatic) or k in chain_wheels))]
        drives.sort(key=lambda k: (order[self.groups[k]], -below[k], k))
        return {
            "name": self.name,
            "path": self.path,
            "serial": self.serial,
            "flatTag": self.flat_tag,       # names its drawing: a page that drew the preview need not draw it again
            "sweepRevision": self.sweep_revision,
            "sweepPending": self.sweep_job is not None,
            "loading": self.loading,
            "stage": self.stage,
            "stageN": self.stage_n,
            "stageOf": self.stage_of,
            "parts": len(a.parts),
            "units": len(a.units),
            "anchor": a.anchor,
            "ground": s.ground.info(),
            "partUnit": a.part_unit,
            "moving": [m or u in self.sprung for u, m in enumerate(self.moving)],
            "joints": [{"label": j.label, "name": self.names[k], "slides": j.slides or j.prismatic, "spring": j.spring,
                        "ball": j.ball, "a": j.a, "b": j.b, "pivot": [float(x) for x in j.pivot]}
                       for k, j in enumerate(a.joints)],
            "drives": [{"k": k, "name": self.names[k], "group": self.groups[k]} for k in drives],
            "shocks": len(s.shocks),
            "liveShocks": len(s.live_shocks()) if s.shocks else 0,
            "sprung": self.sprung,
            "springParts": [sp.part for x in s.shocks.values() for sp in x.springs],
            "drive": s.drive,
            "diffs": [{"parts": [[] if u is None or u < 0 else a.units[u].parts for u in (df.h, *df.out)],
                       "turns": [t is not None for t in s.diffs[x]["angle"]],
                       "joint": df.mounts[0] if df.mounts[0] in s.dofs else None}
                      for x, df in enumerate(a.diffs)],
            "air": self.air,
            "sliderNames": self._slider_names(),
            "cylinderSliders": [c.joint for c in a.cylinders if c.joint >= 0],
            "cylinderParts": [i for c in a.cylinders for i in c.body + c.rod],
            "levers": [{"part": i, "pivot": [float(x) for x in p], "axis": [float(x) for x in ax]}
                       for ctl in a.controls for i, p, ax, _ in loose_levers(a, ctl)],
            "notes": self._notes()[0],
            "info": self._notes()[1],
            "report": {**self.report, "touches": [self._named(hit) for hit in self.report.get("touches", [])],
                       "first_hit": {side: self._named(hit) for side, hit in self.report.get("first_hit", {}).items()}},
            "chains": self._chains(),
            "hoses": [{"parts": parts, "radius": radius} for parts, _, _, radius in self.drawn_hoses],
            "gearbox": sorted({p for sh in a.shifts for p in (*sh.parts, *sh.gears.values())}),
            "shifts": [{"pos": s.shift_pos[i], "parts": sorted({*sh.parts, *sh.gears.values()}),
                        "options": [{"pos": p, "label": "Neutral" if p not in sh.gears else
                                     (("A: " if p < 0 else "B: ") if len(sh.gears) > 1 else "")
                                     + f"{a.gears[sh.gears[p]].teeth} teeth"}
                                    for p in sorted(sh.offsets)]}
                       for i, sh in enumerate(a.shifts)],
        }

    def _slider_names(self) -> dict[int, str]:
        """A short name for every joint that slides, for the readout over the view."""
        a, s = self.asm, self.sim
        out = {c.joint: c.name or "Pump" for c in a.cylinders if c.joint >= 0}
        pistons = {m for _, m, _, _ in s.threads}
        racks = {r[1] for r in s.racks}
        count: Counter = Counter()
        for k in sorted(s.slide_q):
            if k in out:
                continue
            kind = ("Actuator" if k in pistons else "Shock" if a.joints[k].spring else
                    "Rack" if k in racks else "Slider")
            count[kind] += 1
            out[k] = f"{kind} {count[kind]}"
        return out

    def _notes(self) -> tuple[list[str], list[str]]:
        """What is wrong with this model, each thing said once; and what is only worth knowing."""
        a = self.asm
        missing = Counter(m.group(1) for n in a.notes if (m := _NO_SHAPE.fullmatch(n)))
        out, calm = [], []
        if missing:
            total = sum(missing.values())
            what = listed([x.removesuffix(".dat") for x in missing.elements()])
            calm.append(f"{total} part{'s are' if total > 1 else ' is'} not drawn: the LDraw library on this computer has "
                        f"no shape for {what}. {'They do' if total > 1 else 'It does'} not move.")
        for note, n in Counter(x for x in a.notes if not _NO_SHAPE.fullmatch(x)).items():
            note = re.sub(r"\(([\w.\-]+\.dat)\)", lambda m: f"({brief(part_name(self.lib, m.group(1)))})", note)
            out.append(note[0].upper() + note[1:] + (f" (x{n})" if n > 1 else ""))
        loose = len(self.diag.get("pieces", []))
        if loose and a.joints:
            calm.append(f"{loose} loose group{'s are' if loose > 1 else ' is'} not joined to the rest, so "
                        f"{'they stay' if loose > 1 else 'it stays'} still. See Loose parts below.")
        return out, calm

    def _named(self, hit: dict) -> dict:
        """Add the two part names to a contact report."""
        return {**hit, "names": [part_name(self.lib, self.asm.parts[i].name) for i in hit["parts"]]}

    def _chains(self) -> list[dict]:
        """Every chain loop: whether it crawls under this drive, why not, and what the viewer needs to draw it."""
        a, s = self.asm, self.sim
        crawls = s.loops_moving()
        out = []
        for n, loop in enumerate(a.loops):
            running = crawls[n]
            reason = loop.reason
            drives = sorted({k for k, _ in s.loop_turns[n]})
            if not running and not reason:
                usable = [k for k in drives if k in s.dofs]
                reason = ("its sprockets cannot turn as the model is joined" if not s.loop_turns[n] else
                          f"to run it, pick {self.names[usable[0]]} under Drive" if usable and s.drive not in usable else
                          "this drive does not turn its sprockets")
            c = {"links": len(loop.links), "parts": loop.links + sorted(loop.riders), "closed": loop.closed,
                 "running": running, "reason": "" if running else reason,
                 "stillWheels": s.still_wheels(n) if running else 0, "drives": drives}
            if running or loop.follows:
                at = {i: k for k, i in enumerate(loop.links)}
                at.update(loop.riders)
                c.update(carrier=loop.carrier, axis=[float(x) for x in loop.axis], bends=loop.bends,
                         path=[[round(float(x), 4) for x in p] for p in loop.points],
                         along=[round(float(x), 4) for x in loop.along],
                         move=[[i, round(float(loop.spans[k][0]), 4), round(float(loop.spans[k][1]), 4)]
                               for i, k in at.items()])
            out.append(c)
        return out

    def mark(self):
        """Keep the list of parts passing through each other up to date, beside the moving mechanism."""
        last = None
        while True:
            time.sleep(0.05)
            with self.lock:
                if not self.watch_hits:
                    self.touch, last = [], None
                    continue
                sim = None if self.loading else self.sim
                pose = None if sim is None else sim.data.qpos.copy()
            if sim is None or (key := (id(sim), pose.tobytes())) == last:
                continue
            began = time.perf_counter()
            try:
                found = sim.passing(pose)
            except Exception:           # a model swapped out mid-look: try again on the next pose
                found = []
            with self.lock:
                if sim is self.sim and found != self.touch:
                    self.touch = found
            last = key
            time.sleep(min(1.0, time.perf_counter() - began))     # leave the mechanism at least half the time

    def _publish(self):
        s = self.sim
        # "opening" names the opening in progress, so a page that did not start it can ask for its preview
        head = {"serial": self.serial, "loading": self.loading, "sweepRevision": self.sweep_revision,
                "stage": self.stage, "stageN": self.stage_n, "stageOf": self.stage_of,
                "opening": self.asked if self.loading else 0}
        if s is None:
            self._publish_pose(head)
            return

        # Compare the state that can affect the picture before building thousands of matrices.
        ground = s.ground.state()
        shifts = tuple(s.shift_pos)
        held = sorted(s.held)
        key = (head, s.data.qpos.tobytes(), s.data.xpos.tobytes(), s.data.xmat.tobytes(),
               s.drive, s.speed, s.target is not None, self.paused, shifts, held,
               dict(s.air_state), ground, dict(s.ground.free_spin), self.touch, s.blocked, self.stop_at_blocks)
        if key == self._pose_key:
            return
        self._pose_key = key
        poses = s.poses(rolling=True)
        chain_poses = {}
        hoses = []
        if self.drawn_hoses or any(loop.follows for loop in s.asm.loops):
            matrices = np.asarray(poses).reshape(-1, 3, 4)
            hoses = [points.round(4).tolist() for points in tube_poses(self.drawn_hoses, matrices)]
            for n, loop in enumerate(s.asm.loops):
                if loop.follows and (fit := loop.following_pose(matrices)) is not None:
                    chain_poses[n] = fit.ravel().tolist()
        self._publish_pose({
            **head,
            "drive": s.drive,
            "touch": [self._named(hit) for hit in self.touch],
            "stopAtBlocks": self.stop_at_blocks,
            "blocked": self._named({"parts": s.blocked["parts"]}) if s.blocked else None,
            "poses": poses,
            "ground": ground,
            "angle": s.hinge_angle(s.drive) if s.drive is not None else 0.0,
            "speed": s.speed,
            "hand": s.target is not None,
            "sliders": s.slider_pos_ldu(),
            "air": [{"out": s.air_state.get(n)} for n in range(len(s.asm.controls))],
            "levers": {i: 0.0 if n not in s.air_state else tilt if s.air_state[n] else -tilt
                       for n, ctl in enumerate(s.asm.controls) for i, _, _, tilt in loose_levers(s.asm, ctl)},
            "springs": s.spring_poses(),
            "squashed": round(max([0.0] + [abs(v) for v in s.shortened_ldu().values()]), 2),
            "chains": [round(x, 4) for x in s.advances()],
            "chainPoses": chain_poses,
            "hosePoints": hoses,
            "rings": s.ring_offsets(),
            "shifts": shifts,
            "paused": self.paused,
            "diffs": s.diff_angles(),
            "held": held,
        })

    def _publish_pose(self, data):
        # Solver changes below the precision of a pose do not make a new snapshot.
        if data == self._pose_data:
            return
        self._pose_data = data
        self.frame += 1
        self.latest = json.dumps({**data, "session": self._pose_session, "f": self.frame, "t": time.perf_counter()})

    def run(self):
        dt = 1 / 60
        nxt = time.perf_counter()
        while True:
            nxt += dt
            with self.lock:
                if self.sim and not self.loading:     # the old model rests while the next one is built
                    s = self.sim
                    s.stop_at_blocks = self.stop_at_blocks
                    if not s.stop_at_blocks:
                        s.blocked = None
                    if s.push or (not self.paused and not self._drive_range_unchecked()):
                        shifts = tuple(s.shift_pos)
                        s.step(dt)
                        if self.sweep_job is not None and tuple(s.shift_pos) != shifts:
                            self._prepare_drive_sweep()
                            self._finish_sweep_in_background()
                    elif not self.paused and s.air_goal:
                        # While the drive has no measured bounds, the air controls still work.
                        s.air_step(dt)
                    self._publish()
            time.sleep(max(0.0, nxt - time.perf_counter()))
            if time.perf_counter() - nxt > 0.5:
                nxt = time.perf_counter()


def save_opened(name: str, text: str) -> Path:
    """Keep a copy of a model file a person opened. The same file again is not saved twice, a different file with
    the same name gets a number, and nothing already there is ever replaced."""
    stem, suffix = Path(Path(name).name).stem, Path(name).suffix.lower()
    stem = "".join("_" if c in '<>:"/|?*' + chr(92) or ord(c) < 32 else c for c in stem).strip(" .") or "model"
    if suffix not in (".ldr", ".mpd"):
        raise ValueError("Only .ldr and .mpd model files can be opened.")
    OPENED.mkdir(parents=True, exist_ok=True)
    for n in range(1, 1000):
        dest = OPENED / f"{stem}{'' if n == 1 else f' ({n})'}{suffix}"
        if not dest.exists():
            dest.write_text(text, "utf-8")
            return dest
        if dest.read_text("utf-8", "replace") == text:
            return dest
    raise ValueError("Too many files with this name.")


def titled(models: list[dict]) -> list[dict]:
    """Give each model a title a person can search: its set number with a name, where any file carries one."""
    names: dict[str, str] = {}
    split = {}
    for m in models:
        got = re.fullmatch(r"(\d{3,6}-\d+)(?:[_ \-]+(.*))?", m["name"])
        number, name = (got.group(1), got.group(2) or "") if got else ("", "")
        if number and not name:
            try:
                with open(m["path"], encoding="utf-8", errors="replace") as f:
                    head = f.readline()
            except OSError:
                head = ""
            # "0 FILE 8832-1 - Roadster - main.ldr" names its set; "0 FILE 8880 - main.ldr" does not
            said = re.match(r"0\s+FILE\s+[\d\-]+\s*-\s*(.+?)(?:\s*-\s*main)?\.(?:ldr|mpd)\s*$", head, re.I)
            if said and said.group(1).strip().lower() not in ("main", "model"):
                name = said.group(1)
        split[m["path"]] = (number, name)
        if number and name:
            names.setdefault(number, name)
    for m in models:
        number, name = split[m["path"]]
        pretty = re.sub(r"[_\-]+", " ", name or names.get(number, "")).strip()
        if pretty.isdigit() or pretty == number.split("-")[0]:      # a "name" that only repeats the number
            pretty = ""
        m["title"] = (f"{number} · {pretty}" if pretty else number) if number else m["name"].replace("_", " ")
    seen: Counter = Counter()
    for m in sorted(models, key=lambda m: -len(m["name"])):    # of two alike, the file with the name keeps it plain
        seen[m["title"]] += 1
        if seen[m["title"]] > 1:
            m["title"] += f" (file {m['name']})"       # two files with the same title: say which is which
    return models


def loose_levers(asm, ctl) -> list[tuple]:
    """A valve's lever is tipped by the viewer, unless the model's own linkage already moves it."""
    return [x for x in ctl.levers if not any(asm.part_unit[x[0]] in (j.a, j.b) for j in asm.joints)]


def air_info(asm, probed: list[dict]) -> list[dict]:
    """What the panel says about each thing the user can work."""
    out = []
    for ctl, got in zip(asm.controls, probed):
        notes = []
        if ctl.valve is None:
            notes.append("No hose in this file joins it to a valve, so you move it directly.")
        for c in ctl.cylinders:
            if c not in got["out_ldu"]:
                notes.append(f"{asm.cylinders[c].name} cannot move: other joints hold it solid.")
        for c, far in got["out_ldu"].items():
            run, stroke = max(far - got["in_ldu"][c], 0.0) / 20, got["stroke_ldu"][c] / 20
            who = asm.cylinders[c].name
            if run < 0.1:
                notes.append(f"{who} cannot move: the parts pinned to it do not let it.")
            elif run < stroke - 0.1:
                notes.append(f"{who} slides {run:.1f} of its {stroke:.1f} studs, then the linkage stops it.")
            else:
                notes.append(f"{who} slides its full {stroke:.1f} studs.")
        parts = [i for c in ctl.cylinders for i in asm.cylinders[c].body + asm.cylinders[c].rod]
        if ctl.valve is not None:
            parts += [ctl.valve] + [x[0] for x in ctl.levers]
        out.append({"name": ctl.name, "direct": ctl.valve is None, "parts": parts, "notes": notes})
    return out


def make_handler(st: State):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, code, body: bytes, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode())

        def do_GET(self):
            u = urlparse(self.path)
            p = unquote(u.path)
            if p == "/":
                p = "/index.html"
            if p == "/api/models":
                return self._json(st.models())
            if p == "/api/setup":           # first start: is the parts library here, and how is the download going
                return self._json({"needed": st.lib is None, **st.fetch.report()})
            if p == "/api/folders":
                return self._json([str(d.resolve()) for d in st.model_dirs])
            if p == "/api/info":
                with st.lock:
                    return self._json(st.info() if st.sim else
                                      {"loading": st.loading, "stage": st.stage, "stageN": st.stage_n,
                                       "stageOf": st.stage_of} if st.loading else {})
            if p == "/api/flat.ldr":
                tag = parse_qs(u.query).get("tag", [""])[0]
                with st.lock:
                    if not tag:
                        return self._send(200, st.flat.encode(), "text/plain")
                    # a page asks for one drawing by name: an opening that was cancelled or replaced has none
                    flat = (st.preview.get("flat") if st.preview.get("tag") == tag else
                            st.flat if st.flat_tag == tag else None)
                    return self._send(200, flat.encode(), "text/plain") if flat else self._send(404, b"")
            if p == "/api/preview":         # the model a page asked for, drawn before its mechanics are ready
                try:
                    seq = float(parse_qs(u.query).get("seq", [""])[0])
                except ValueError:
                    return self._json({"error": "no such opening"}, 400)
                with st.lock:
                    pv = st.preview
                    if pv and pv["seq"] == seq:
                        return self._json({k: v for k, v in pv.items() if k != "flat"})
                    # not yet started, or still identifying its parts: ask again; anything else has ended
                    return self._json({"pending": st.asked < seq or (st.asked == seq and bool(st.loading))})
            if p == "/api/diagnose":
                with st.lock:
                    return self._json(st.diag)
            if p == "/api/part":
                try:
                    i = int(parse_qs(u.query).get("i", ["-1"])[0])
                    with st.lock:
                        return self._json(part_card(st.asm, st.sim, st.lib, i, st.moving))
                except (ValueError, IndexError):
                    return self._json({"error": "no such part"}, 404)
            if p == "/api/pose":
                return self._send(200, st.latest.encode())
            if p == "/api/stream":
                return self._stream()
            if p.startswith("/ldraw/"):
                if st.lib is None:
                    return self._send(404, b"")
                rel = p[len("/ldraw/"):]
                f = (st.lib.root / rel).resolve()
                if st.lib.root.resolve() in f.parents and f.is_file():
                    return self._send(200, f.read_bytes(), "text/plain")
                return self._send(404, b"")
            f = (WEB / p.lstrip("/")).resolve()
            if WEB.resolve() in f.parents and f.is_file():
                return self._send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream")
            self._send(404, b"")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            p = urlparse(self.path).path
            if p == "/api/load":
                path = Path(body.get("path", ""))
                if not st.allowed(path):
                    return self._json({"error": "That file is not in a model folder."}, 403)
                try:
                    st.load(path, body.get("seq"))
                except cancel.Cancelled:
                    return self._json({"error": "Another model was picked.", "cancelled": True}, 409)
                except Unreadable as e:
                    return self._json({"error": str(e)}, 422)
                except Exception as e:  # report to the page instead of dying
                    return self._json({"error": f"The app could not work this model out ({type(e).__name__}: {e})."},
                                      500)
                with st.lock:
                    return self._json(st.info())
            if p == "/api/upload":
                try:
                    name, text = body.get("name", ""), body.get("text", "")
                    if Path(name).suffix.lower() == ".io":      # a BrickLink Studio file arrives as base64 bytes
                        try:
                            text = read_studio_io(base64.b64decode(body.get("b64", "")))
                        except (RuntimeError, binascii.Error) as e:
                            raise ValueError("This .io file could not be opened.") from e
                        name = Path(name).stem + ".mpd"
                    return self._json({"path": str(save_opened(name, text))})
                except ValueError as e:
                    return self._json({"error": str(e)}, 422)
            if p == "/api/cancel":
                return self._json(st.cancel())
            if p == "/api/hits":            # switch the live check for parts passing through each other
                with st.lock:
                    st.watch_hits = bool(body.get("on", True))
                    if not st.watch_hits:
                        st.touch = []
                return self._json({"on": st.watch_hits})
            if p == "/api/blocks":          # switch halting where parts would run into each other
                with st.lock:
                    st.stop_at_blocks = bool(body.get("on", True))
                    st._publish()
                return self._json({"on": st.stop_at_blocks})
            if p == "/api/setup/library":   # the person said yes: fetch the parts library once
                def ready(root: Path):
                    st.lib = Library(root)
                st.fetch.start(ready)
                return self._json(st.fetch.report())
            if p == "/api/open-file":       # the launcher hands over a file opened from Windows (double-click)
                if not st.token or self.headers.get("X-Clutchwork") != st.token:
                    return self._json({"error": "Only Clutchwork itself can do that."}, 403)
                try:
                    src = Path(body.get("path", ""))
                    if src.suffix.lower() == ".io":
                        text, name = read_studio_io(src.read_bytes()), src.stem + ".mpd"
                    else:
                        text, name = src.read_text("utf-8", "replace"), src.name
                    copy = save_opened(name, text)
                except (OSError, ValueError, RuntimeError) as e:
                    return self._json({"error": f"That file could not be opened ({e})."}, 422)
                open_in_background(st, copy)
                return self._json({"path": str(copy)})
            with st.lock:
                s = st.sim
                if not s:
                    return self._json({"error": "No model is open."}, 400)
                if p == "/api/control":
                    if "serial" in body and (body["serial"] != st.serial or st.loading):
                        return self._json({"ok": False})
                    if "ground" in body:
                        on = bool(body["ground"])
                        if on and not s.ground.available:
                            return self._json({"error": s.ground.why}, 400)
                        s.ground.set_enabled(on)
                    resweep = False
                    if "drive" in body:
                        s.set_drive(body["drive"])
                        if s.drive is not None:
                            s.reset(ground=False)
                        s.settle_levers()
                        st._prepare_drive_sweep()
                        resweep = True
                    if "shift" in body:
                        report = s.shift(int(body["shift"][0]), int(body["shift"][1]))
                        if report:
                            st.report.update({k: v for k, v in report.items() if k != "ok"})
                            st.moving = s.seen_flags()
                            resweep = True
                    if "speed" in body:             # asking for a speed or an angle also ends a pause
                        s.speed = float(body["speed"])
                        s.target = None
                        st.paused = False
                    if "angle" in body:
                        s.target = float(body["angle"])
                        st.paused = False
                    if "paused" in body:
                        st.paused = bool(body["paused"])
                    if "air" in body:
                        s.set_air(int(body["air"]["id"]), bool(body["air"]["out"]))
                        st.paused = False
                    if body.get("reset"):           # back to how the model opened, and still
                        s.held = {}
                        s.restore_shifts()
                        s.reset()
                        s.speed = 0.0
                        st.paused = False
                        if s.asm.shifts:           # the sweep depends on where the rings are
                            st.report.update({k: v for k, v in s.probe(1.0).items() if k != "ok"})
                            st.moving = s.seen_flags()
                            resweep = True
                    result = {"ok": True}
                    if "hold" in body:
                        x, side, on = body["hold"]
                        result["ok"] = 0 <= x < len(s.diffs) and side in (1, 2) and s.hold(x, side, bool(on))
                        if result["ok"]:
                            st._stop_sweep()
                            resweep = st._drive_range_unchecked()
                    if "push" in body:          # take hold: {"part": i, "point": [x, y, z]} or {} for every shock
                        part = body["push"].get("part")
                        unit = st.asm.part_unit[part] if part is not None else -1
                        result = s.start_push(unit if unit >= 0 else None, body["push"].get("point"))
                    if "grab" in body:          # a hand on a part: {"part": i, "point": [x, y, z]} where it is now
                        part = int(body["grab"]["part"])
                        unit = st.asm.part_unit[part] if 0 <= part < len(st.asm.parts) else -1
                        if unit < 0 or unit == st.asm.anchor:
                            result = {"ok": False, "why": "it is part of the frame"}
                        else:
                            spot = s.spot_local(unit, body["grab"]["point"])
                            options = [{**o, "name": st.names[o["joint"]]} for o in s.grab_options(unit, spot)]
                            result = {"ok": bool(options), "unit": unit, "spot": spot, "options": options,
                                      **({} if options else {"why": "nothing a hand can turn moves it from here"})}
                    if "takeDrive" in body:     # drive this joint from where the mechanism is now, held by the hand
                        k = int(body["takeDrive"])
                        if k not in s.dofs:
                            return self._json({"error": "That joint cannot be turned."}, 400)
                        if k != s.drive:
                            s.set_drive(k)
                            st._prepare_drive_sweep()
                            s.settle_levers()
                            resweep = True
                        s.hold_drive(k)
                        st.paused = False
                    if "dragTo" in body:        # follow the hand: the angle wanted, and the grabbed spot to report
                        d = body["dragTo"]
                        s.target = float(d["angle"])
                        st.paused = False
                        unit, spot = int(d["unit"]), d["spot"]
                        rate = s._spot_rate(s.drive, unit, spot) if s.drive is not None else None
                        result = {"ok": True, "angle": s.theta, "at": s.spot_now(unit, spot),
                                  "rate": None if rate is None else [float(x) for x in rate]}
                    if "squash" in body:        # how far down the stroke, 0 to 1
                        s.squash(float(body["squash"]))
                    if body.get("release"):
                        s.release()
                    if resweep:
                        st._finish_sweep_in_background()
                    st._publish()
                    return self._json(result)
            self._json({"error": "unknown"}, 404)

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = None
            heartbeat_at = 0.0
            with st.lock:
                st.viewers += 1
            try:
                while True:
                    snapshot = st.latest
                    now = time.perf_counter()
                    if snapshot is not last:
                        last = snapshot
                        self.wfile.write(f"data: {snapshot}\n\n".encode())
                        self.wfile.flush()
                        heartbeat_at = now + 1.0
                    elif now >= heartbeat_at:
                        self.wfile.write(f"event: heartbeat\ndata: {now}\n\n".encode())
                        self.wfile.flush()
                        heartbeat_at = now + 1.0
                    time.sleep(0.008)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return
            finally:
                with st.lock:
                    st.viewers -= 1
                    if not st.viewers:
                        st.alone_since = time.time()

    return H


def open_in_background(st: State, path: Path):
    """Open a model no page asked for (a double-click, --open). Every page follows it: its picture while the
    mechanics are worked out, then the finished model."""
    def open_it():
        try:
            st.load(path)
        except cancel.Cancelled:
            pass
        except Exception as e:  # noqa: BLE001  the page shows the stage and any error itself
            print(f"could not open {path}: {type(e).__name__}: {e}", flush=True)
    threading.Thread(target=open_it, daemon=True).start()


def find_library(required: bool = True) -> Path | None:
    for c in (os.environ.get("LDRAW_LIBRARY"), Path.home() / "LDraw" / "ldraw", Path.home() / "ldraw",
              own_library(), Path("C:/LDraw"), Path("/opt/ldraw")):
        if c and (Path(c) / "parts").is_dir():
            return Path(c)
    if required:
        raise SystemExit("No LDraw parts library found. Set LDRAW_LIBRARY to its folder.")
    return None


def serve(dirs: list[Path], port: int, library: Path | None, token: str = ""):
    """Run Clutchwork on this computer only (127.0.0.1). Without a library it starts on the first-run page."""
    st = State(Library(library) if library else None, [*dirs, OPENED])     # OPENED: files opened from the page
    st.token = token
    threading.Thread(target=st.run, daemon=True).start()
    threading.Thread(target=st.mark, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(st))
    return srv, st


def main():
    ap = argparse.ArgumentParser(description="Clutchwork: interactive LEGO Technic mechanism viewer")
    ap.add_argument("models", nargs="*", help="folders holding .ldr models")
    ap.add_argument("--library", help="LDraw library folder (the one with parts/ and p/)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", metavar="FILE", help="model to load at start")
    args = ap.parse_args()
    lib = Path(args.library) if args.library else find_library()
    dirs = [Path(m) for m in args.models] or [Path.home() / "Documents"]
    srv, st = serve(dirs, args.port, lib)
    if args.open:       # in the background, so a page can show it while it opens
        open_in_background(st, Path(args.open))
    print(f"Clutchwork: http://127.0.0.1:{args.port}/   (library: {lib})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
