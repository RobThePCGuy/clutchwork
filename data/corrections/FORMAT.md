# Corrections to LDraw set files

One JSON file per model file that has any, named after it (`models/omr/42082-1.mpd` has
`data/corrections/42082-1.json`). The model files themselves are never edited.

```json
{
  "model": "models/omr/42082-1.mpd",
  "corrections": [
    {
      "what": "Technic Beam 5 sits 4.0 LDU off the line of Technic Axle 5, which real parts cannot do, so the two do not join",
      "parts": [{"part": "32316.dat", "index": 23, "at": [64.0, -74.0, 0.0]}],
      "move": [-4.0, 0.0, 0.0],
      "joins": {"part": "3705.dat", "index": 21, "at": [60.0, -64.0, 0.0]},
      "found_by": "tools/find_corrections.py",
      "status": "proposed",
      "confirmed_by": "",
      "where": {"book": "6245460", "page": 112, "step": 214},
      "notes": ""
    }
  ]
}
```

- `parts`: the parts to move, found the way the answer key finds parts (number at that index, else the
  same part within 4 LDU of `at`). `move` is added to each one's position, in LDU.
- `status`: `proposed` by the finder; `confirmed` only by a different reader who saw, on the cited
  instruction page, that these parts really join. Only confirmed corrections are applied, by the app,
  `diagnose` and the function checker, and each says which ones it applied.
- Nothing here comes from any other project's list of mistakes (AGENTS.md law 1).
