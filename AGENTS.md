# Clutchwork: the rules of the codebase

For anyone working on the code, person or coding agent. Read this before your first change.

## What this is

Clutchwork works out how a LEGO Technic model moves from its LDraw file alone (no hand-made rigs), then runs it
in a 3D viewer in the browser: drive a crank or motor, turn it by hand, watch sliders, gears, chains, air
cylinders and shock absorbers move. It does one thing: simulate. It is not a building editor.

## Where things are

- `clutchwork/ldraw.py`: reads .ldr, .mpd and Studio .io files and the parts library (shapes, pin and axle holes,
  studs).
- `clutchwork/assemble.py`: groups parts into rigid units, finds hinges, sliders, gear meshes, racks, balls.
- `clutchwork/physics.py`: `Sim`, the geometric solver (Gauss-Newton on loop and gear constraints, MuJoCo as the
  geometry engine).
- `clutchwork/pneumatics.py`, `shocks.py`, `chains.py`, `rings.py`, `ground.py`, `surfaces.py`: air, springs,
  chains and treads, turntables, floor contact, part surfaces for hit checks.
- `clutchwork/names.py`: readable names in the drive list. `diagnose.py`: why a part does or does not move.
- `clutchwork/server.py` + `web/index.html`: the local server and the whole viewer (three.js, vendored in
  `web/vendor/three`).
- `clutchwork/app.py`, `first_run.py`, `packaging/`, `tools/build_app.py`: the Windows app and installer.
- `clutchwork/functions.py` + `data/functions/`: the answer key (what each real set does, read from LEGO's
  building instructions) and the checker that scores the engine against it.
- `data/corrections/`: confirmed mistakes in set files, applied on load, never written back to the file.
- `models/omr/`: 235 set files from the LDraw Official Model Repository (CCAL 2.0, each author's credit kept).

## Checking a change

There is no unit test suite on purpose. Behaviour is checked by running the real engine on real sets:

```
python -m clutchwork.functions validate          # answer-key files: shape and part references
python -m clutchwork.diagnose models             # every set: loads, units, joints, drive range, pin closure
python -m clutchwork.functions models --jobs=4   # score the engine against the answer key
```

Run `diagnose` and `functions models` before and after an engine change and compare. Then open the sets you
touched in the viewer and watch them move. A pull request that changes the engine says which sets got better,
which got worse, and how you saw it.

## Laws

1. **Clean room.** Nothing from any repository, file or list whose licence is unknown or does not allow it. Ideas
   from public prose are fine; code, data and function lists from other projects are not.
2. **Local and private.** It runs on the user's own computer and the user's models never leave it: no uploads, no
   accounts, no telemetry. The server listens on 127.0.0.1 only. Fetching what the app needs (the LDraw parts
   library, after asking) is fine. LEGO instruction PDFs fetched for the answer key are research material: kept in
   the gitignored `instructions/` folder, never committed, never shipped.
3. **Never show a fact the engine cannot back.** No rounded-up numbers, no guessed names, no control for a
   capability that does not exist. An honest gap beats a plausible guess.
4. **Fix general logic, never special-case a model.** Recognise parts from the library's own descriptions and
   shapes, not from part-number lists, so parts nobody listed still work. The few exceptions are named in the
   code with the reason the shape cannot tell.
5. **Tests only for things that will never change** (data formats on disk, ground truth about real sets, safety
   guards). No tests that pin wording, layout or thresholds.
6. **Whoever wrote it does not certify it.** A "done" is a claim until someone has watched it happen: a live run, a
   measurement, a screenshot. Mutation-test any check that guards correctness (break it, watch it fail, restore).
7. **Plain English** in everything the user sees, and no em dashes.
