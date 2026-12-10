# The answer key: what each set is supposed to do

One JSON file per LDraw model file, named after it: `models/omr/42082-1.mpd` has `data/functions/42082-1.json`,
`models/omr/42023-1_Excavator.mpd` has `data/functions/42023-1_Excavator.json`. Written by reading LEGO's own
building instructions. Nothing here comes from any other project's lists (law 1 in AGENTS.md).

```json
{
  "set": "42082-1",
  "model": "models/omr/42082-1.mpd",
  "title": "Rough Terrain Crane",
  "books": {"6245460": "Book 1 of 2", "6245504": "Book 2 of 2"},
  "not_in_file": "anything the instructions show that the LDraw file leaves out (or empty)",
  "functions": [
    {
      "id": "42082-1/01",
      "what": "Turning the knob on the side of the turntable raises and lowers the boom",
      "kind": "linear actuator",
      "where": {"book": "6245504", "page": 214, "step": 512},
      "action": "turn",
      "control": {"part": "32270.dat", "index": 4012, "at": [-120.0, -310.0, 40.0], "name": "boom lift knob"},
      "must_move": [{"part": "32278.dat", "index": 4380, "at": [0.0, -400.0, 120.0], "name": "boom"}],
      "must_stay": [{"part": "64179.dat", "index": 0, "at": [0.0, -239.0, 0.0], "name": "chassis"}],
      "status": "draft",
      "drafted_by": "agent name or person",
      "confirmed_by": "",
      "notes": ""
    }
  ]
}
```

## Fields

- `what`: plain English, one sentence, what a person does and what happens. Name the function, not the
  parts ("raises the boom", not "turns the 24 tooth gear").
- `kind`: one of `gear train`, `differential`, `linear actuator`, `pneumatics`, `shock absorber`,
  `chain or track`, `turntable`, `gear shift`, `steering`, `piston engine`, `rack`, `linkage`, `winch`, `other`.
- `where`: the book (its file name without `.pdf`), the page counted in the PDF from 1, and the step number
  printed on that page (null if the page has none, such as a function demo page). This is the evidence:
  the page must show the function, either a demo picture with arrows or the step that builds it.
- `action`: `turn` (a knob, gear, crank, wheel or axle turned by hand), `air` (a valve lever or a pump),
  `press` (push the body down on its suspension).
- `control`, `must_move`, `must_stay`: parts in the LDraw file, each `part` (the file name, lower case, as
  `python -m clutchwork.functions parts <model>` lists it), `index` (its place in that list), `at` (its
  position in LDU, as listed) and a short `name` saying what it is in the model. The checker finds a part by
  number at that index, else the same part within 4 LDU of `at`.
  - The control is the part a hand turns or pushes (the knob, the crank, the valve's lever). For a wheel
    that drives something (an engine turned by pushing the car), the control is a road wheel or tyre.
    For a function a motor drives, the control is the first gear or axle the motor turns (the motor
    itself is fixed to the frame): trace from the motor's output through the gearbox, and say in `notes`
    which selector position the book shows. A function that only a motor's wiring or a switch decides
    (lights, the battery switch) has `"control": null`.
  - `must_move`: 1 to 4 parts that clearly belong to what must move (the boom, the pistons, the bucket).
    Pick sturdy beams of that assembly, not pins.
  - `must_stay`: 1 to 3 parts that must not move when this control is worked. Always include one part of the
    main frame, and include what a wrong mechanism would wrongly move (the other boom, the wheels) when the
    instructions make clear it stays still.
- `status`: `draft` when written; `confirmed` only when a second, different reader has checked the row
  against the cited page and the parts listing. The writer of a row never confirms it. `confirmed_by`
  names the checker. Only confirmed rows are scored.

## Rules

- List every function the instructions show, including ones Clutchwork cannot do yet (motors, lights,
  hand-moved doors). A function needing something the file does not have still gets a row; say so in `notes`.
- One control can drive several functions through a gearbox: one row per function, and `notes` says which
  gear position (the checker tries every position itself).
- Doors, hatches and parts simply swung by hand count only when the instructions point them out as a
  function (an arrow or a demo picture).
- Never guess a part reference. If the file's parts cannot be matched to the page with confidence, write the
  row with `"control": null` and say why in `notes`; it is counted and never scored.

## Press rows

A press row describes the real set standing on its wheels: the hand pushes the body down and the tyres stay on
the ground. `control` is the body or frame part pushed; `must_move` is what goes down with the body (the shock
half fixed to the body side, body beams); `must_stay` starts with a tyre or wheel, then only parts rigid with that
wheel or its axle (never a shock half: a shock is pinned at both ends and tilts as it works). The engine holds the frame still and lifts the wheels instead, so the checker judges a press row's
movement as seen from its first `must_stay` part, which must therefore be on the ground side.
