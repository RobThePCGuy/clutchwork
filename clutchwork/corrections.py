"""Clutchwork's own corrections for mistakes in LDraw set files, kept as data beside the untouched originals.

data/corrections/<model file stem>.json holds, per model file, corrections our own check proposed and a
second reader confirmed against LEGO's instructions (format: data/corrections/FORMAT.md). Only confirmed
ones are applied, to the parts as read, never to the file. A correction whose parts are not where it says
is skipped and reported, never guessed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .functions import ROOT, model_record

FOLDER = ROOT / "data" / "corrections"


def for_model(model: Path) -> list[dict]:
    """The corrections listed for a model file."""
    return model_record(model, FOLDER).get("corrections", [])


def apply(model: Path, parts: list) -> list[str]:
    """Apply the confirmed corrections for this model to its flattened parts, in place. Returns one plain
    sentence per correction: what was corrected, or why it was skipped."""
    from .functions import resolve
    said = []
    for c in for_model(model):
        if c.get("status") != "confirmed":
            continue
        found = [resolve(ref, parts) for ref in c["parts"]]
        missing = [why for i, why in found if i is None]
        if missing:
            said.append(f"Skipped a correction ({c['what']}): {missing[0]}.")
            continue
        move = np.asarray(c.get("move", [0, 0, 0]), float)
        for i, _ in found:
            if parts[i].file_position is None:
                parts[i].file_position = parts[i].M[:3, 3].copy()
            parts[i].M = parts[i].M.copy()
            parts[i].M[:3, 3] += move
        w = c.get("where") or {}
        page = f" (LEGO's instructions, book {w['book']} page {w['page']})" if w.get("book") else ""
        said.append(f"Fixed a slip in this file{page}: {c['what'].replace(', so the two do not join', '')}; "
                    f"it is moved {np.linalg.norm(move):.1f} LDU onto it, as the instructions build it.")
    return said
