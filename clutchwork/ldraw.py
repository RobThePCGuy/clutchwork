"""LDraw reading: models, library parts, geometry and connection points.

Coordinates stay in LDraw units (LDU) and the LDraw axes (y points down).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .shocks import is_shock_assembly

DEFAULT_COLOR = 7


def _mat(v) -> np.ndarray:
    x, y, z, a, b, c, d, e, f, g, h, i = v
    return np.array([[a, b, c, x], [d, e, f, y], [g, h, i, z], [0, 0, 0, 1]], float)


def _color(tok: str) -> int:
    try:
        return int(tok, 0)
    except ValueError:
        return DEFAULT_COLOR


def parse_lines(text: str) -> list[tuple]:
    out: list[tuple] = []
    for raw in text.splitlines():
        t = raw.split()
        if not t:
            continue
        k = t[0]
        try:
            if k == "1" and len(t) >= 15:
                out.append(("1", _color(t[1]), _mat([float(v) for v in t[2:14]]),
                            " ".join(t[14:]).replace("\\", "/").lower()))
            elif k == "3" and len(t) >= 11:
                out.append(("3", np.array([float(v) for v in t[2:11]]).reshape(3, 3)))
            elif k == "4" and len(t) >= 14:
                out.append(("4", np.array([float(v) for v in t[2:14]]).reshape(4, 3)))
            elif k == "0":
                out.append(("0", " ".join(t[1:])))
        except ValueError:
            continue
    return out


# --- port recognition -------------------------------------------------------

ROUND, AXLE, STUD, ANTI, BALL = "round", "axle", "stud", "anti", "ball"
DUPLO_AXLE, DUPLO_ROUND = "duplo axle", "duplo round"

_ROUND_RE = re.compile(r"^(d?n?|w)?(peghol\w*|connhol\w*|beamhol\w*|pinhol\w*|steerend)\.dat$")
_AXLE_RE = re.compile(r"^d?axl[e2-5]?ho(le|l\d|\d\d)\.dat$|^axleend\w*hole\.dat$")
_STUDS = {"stud.dat", "stud2.dat", "stud2a.dat"}
_ANTI_RE = re.compile(r"^stud[34]\w*\.dat$")
_SKIP_RE = re.compile(r"^(\d+-\d+|rect|tri|box|edge|ring|disc|ndis|con\d|chrd|tang|cyl|cyli|stud\d)")


def _port_kind(name: str, rot: np.ndarray) -> str | None:
    base = name.rsplit("/", 1)[-1]
    if base == "daxlehole.dat":       # the LDraw primitive for the larger Duplo axle profile
        return DUPLO_AXLE
    if _AXLE_RE.match(base):
        return AXLE
    if _ROUND_RE.match(base):
        return ROUND
    if base in _STUDS:
        return STUD
    if _ANTI_RE.match(base):
        return ANTI
    if base == "joint8ball.dat":
        return BALL
    if base == "8-8sphe.dat":
        r = [np.linalg.norm(rot[:, k]) for k in range(3)]
        if max(r) - min(r) < 0.6 and 4.0 <= r[0] <= 10.0:      # a full ball of ball-joint size
            return BALL
    if base == "4-4cyli.dat":
        # Some plates draw a pin hole as a bare 4 LDU tall, radius 6 cylinder.
        if (abs(np.linalg.norm(rot[:, 0]) - 6) < .6 and abs(np.linalg.norm(rot[:, 2]) - 6) < .6
                and abs(np.linalg.norm(rot[:, 1]) - 4) < .1):
            return ROUND
    return None


@dataclass
class Port:
    kind: str
    pos: np.ndarray
    axis: np.ndarray


_SHORTCUT_ORG = re.compile(r"^!LDRAW_ORG\s+(unofficial_)?shortcut", re.I)
_TREAD_RE = re.compile(r"\btread\b.*\bformed\b", re.I)
_LOOSE_ORG = re.compile(r"^!LDRAW_ORG\s+(unofficial_)?(\d+_)?(primitive|subpart)", re.I)


class Library:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self._find: dict[str, Path | None] = {}
        self._lines: dict[str, list | None] = {}
        self._verts: dict[str, np.ndarray] = {}
        self._ports: dict[str, list[Port]] = {}
        self._tris: dict[str, np.ndarray] = {}
        self._shortcut: dict[str, list | None] = {}
        self.local: dict[str, str] = {}   # parts a model file carries inside itself: name -> raw text

    def set_local(self, local: dict[str, str]):
        """Swap in the parts embedded in the model being loaded (they can shadow library names)."""
        for n in set(self.local) | set(local):
            for cache in (self._find, self._lines, self._verts, self._ports, self._tris, self._shortcut):
                cache.pop(n, None)
        self.local = dict(local)

    def find(self, name: str) -> Path | None:
        if name not in self._find:
            hit = None
            for sub in ("parts", "p", "models"):
                p = self.root / sub / name
                if p.is_file():
                    hit = p
                    break
            self._find[name] = hit
        return self._find[name]

    def lines(self, name: str):
        if name not in self._lines:
            if name in self.local:
                self._lines[name] = parse_lines(self.local[name])
                return self._lines[name]
            p = self.find(name)
            ls = parse_lines(p.read_text("utf-8", "replace")) if p else None
            # '~Moved to X' files are redirects: use the target part instead
            if ls and ls[0][0] == "0" and ls[0][1].startswith("~Moved to"):
                subs = [l for l in ls if l[0] == "1"]
                if len(subs) == 1 and subs[0][3] != name:
                    ls = self.lines(subs[0][3]) or ls
            self._lines[name] = ls
        return self._lines[name]

    def shortcut_children(self, name: str):
        """A library 'shortcut' is several real parts pre-assembled (a complete universal joint, a wheel
        with its tyre). Return its type-1 lines so the pieces can move on their own, or None."""
        if name not in self._shortcut:
            ls = self.lines(name) or []
            kids = None
            # some complete shock absorbers are filed as single parts, though they are drawn from separate pieces
            made_of_pieces = (any(l[0] == "0" and _SHORTCUT_ORG.match(l[1]) for l in ls)
                              or is_shock_assembly(self.description(name)))
            if made_of_pieces and not any(l[0] in ("3", "4") for l in ls):
                subs = [l for l in ls if l[0] == "1"]
                if len(subs) > 1 and all((f := self.find(l[3])) is not None and f.parent.name == "parts" for l in subs):
                    kids = subs
            elif _TREAD_RE.search(self.description(name)):
                # a moulded tread is drawn as a ring of segments: take them apart so it can crawl
                subs = [l for l in ls if l[0] == "1"]
                if (len(subs) > 1 and not any(l[0] in ("3", "4") for l in ls)
                        and all("tread segment" in self.description(l[3]).lower() for l in subs)):
                    kids = subs
            self._shortcut[name] = kids
        return self._shortcut[name]

    def description(self, name: str) -> str:
        ls = self.lines(name) or []
        for l in ls:
            if l[0] == "0":
                return l[1]
        return ""

    def verts(self, name: str, depth: int = 0) -> np.ndarray:
        """All triangle corners of a part in its own frame."""
        if name in self._verts:
            return self._verts[name]
        out: list[np.ndarray] = []
        for l in self.lines(name) or []:
            if l[0] == "3":
                out.append(l[1])
            elif l[0] == "4":
                out.append(l[1])
            elif l[0] == "1" and depth < 12:
                sub = self.verts(l[3], depth + 1)
                if len(sub):
                    out.append(sub @ l[2][:3, :3].T + l[2][:3, 3])
        v = np.vstack(out) if out else np.zeros((0, 3))
        self._verts[name] = v
        return v

    def triangles(self, name: str, depth: int = 0) -> np.ndarray:
        """A part's surface as (n, 3, 3) triangles in its own frame."""
        if name in self._tris:
            return self._tris[name]
        out: list[np.ndarray] = []
        for l in self.lines(name) or []:
            if l[0] == "3":
                out.append(np.asarray(l[1], float).reshape(1, 3, 3))
            elif l[0] == "4":
                q = np.asarray(l[1], float).reshape(4, 3)
                out.append(np.stack([q[[0, 1, 2]], q[[0, 2, 3]]]))
            elif l[0] == "1" and depth < 12:
                sub = self.triangles(l[3], depth + 1)
                if len(sub):
                    out.append(sub @ l[2][:3, :3].T + l[2][:3, 3])
        t = np.concatenate(out) if out else np.zeros((0, 3, 3))
        self._tris[name] = t
        return t

    def ports(self, name: str, depth: int = 0) -> list[Port]:
        if name in self._ports:
            return self._ports[name]
        res: list[Port] = []
        duplo = self.description(name).lower().lstrip("~").startswith("duplo ")
        invert = False
        for l in self.lines(name) or []:
            if l[0] != "1":
                if l[0] == "0" and l[1].upper() == "BFC INVERTNEXT":
                    invert = True
                continue
            M, sub = l[2], l[3]
            rot = M[:3, :3]
            kind = _port_kind(sub, rot)
            if kind is None and duplo and invert and sub.rsplit("/", 1)[-1] in ("4-4cylo.dat", "4-4cyli.dat"):
                # The gearbox draws its axle bearings as inward-facing, radius 9 LDU cylinders.
                radial = np.linalg.norm(rot[:, [0, 2]], axis=0)
                if np.all(np.abs(radial - 9.0) < 0.2) and np.linalg.norm(rot[:, 1]) >= 4.0:
                    kind = DUPLO_ROUND
            invert = False
            if kind:
                axis = rot[:, 1] / (np.linalg.norm(rot[:, 1]) or 1.0)
                pos = M[:3, 3].copy()
                if kind == ANTI:
                    # tube origin is its closed end; the open end is 4 primitive units away
                    pos = pos - rot[:, 1] * 4.0
                res.append(Port(kind, pos, axis))
            elif depth < 8 and not _SKIP_RE.match(sub.rsplit("/", 1)[-1]):
                for p in self.ports(sub, depth + 1):
                    res.append(Port(p.kind, rot @ p.pos + M[:3, 3], _unit(rot @ p.axis)))
        self._ports[name] = res
        return res


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


# --- models -------------------------------------------------------------------

@dataclass
class PartInst:
    name: str
    color: int
    M: np.ndarray  # world transform (LDU)
    path: str = ""  # the sub-models it sits in, outermost first, joined by " > " (empty in the main model)
    file_position: np.ndarray | None = None  # position before any confirmed translation


_PART_ORG = re.compile(r"^!LDRAW_ORG\s+(unofficial_)?(\d+_)?(part|subpart|primitive)", re.I)
_MODEL_ORG = re.compile(r"^!LDRAW_ORG\s+(unofficial_)?(model|shortcut)", re.I)


def _is_part_section(lines: list, lib: Library) -> bool:
    """A file inside the model that is itself a part (custom or unofficial), not a sub-model."""
    for l in lines:
        if l[0] == "0" and _PART_ORG.match(l[1]):
            return True
        if l[0] == "0" and _MODEL_ORG.match(l[1]):
            return False
    if any(l[0] in ("3", "4") for l in lines):
        return True
    for l in lines:
        if l[0] == "1":
            f = lib.find(l[3])
            if l[3].startswith(("s/", "48/", "8/")) or (f is not None and f.parent.name in ("p", "48", "8", "s")):
                return True
    return False


def _is_spring_mesh(name: str, lines: list) -> bool:
    """A generated spring: bare triangles labelled as a sub-model. Walked as a sub-model it would draw
    nothing, so it has to be treated as a part."""
    return ("spring" in name and any(l[0] in ("3", "4") for l in lines)
            and not any(l[0] == "1" for l in lines))


def flatten_model(text: str, lib: Library) -> list[PartInst]:
    """Expand sub-models until only parts remain. Parts the file carries inside itself go to lib.local."""
    sections: dict[str, list] = {}
    first = None
    chunks: list[tuple[str, list[str]]] = []
    for raw in text.splitlines():
        t = raw.split()
        if len(t) >= 3 and t[0] == "0" and t[1].upper() == "FILE":
            name = " ".join(t[2:]).replace("\\", "/").lower()
            chunks.append((name, []))
            continue
        if len(t) >= 2 and t[0] == "0" and t[1].upper() == "NOFILE":
            continue
        if chunks:
            chunks[-1][1].append(raw)
        else:
            chunks.append(("__main__", [raw]))
    lib.set_local({})
    local: dict[str, str] = {}
    for name, ls in chunks:
        if name in sections:
            continue
        parsed = parse_lines("\n".join(ls))
        first = first or name
        if name != first and (_is_part_section(parsed, lib) or _is_spring_mesh(name, parsed)):
            local[name] = "\n".join(ls)
        else:
            sections[name] = parsed
    lib.set_local(local)
    parts: list[PartInst] = []

    def place(name: str, M: np.ndarray, color: int, depth: int, path: str):
        kids = lib.shortcut_children(name) if name not in lib.local and depth < 6 else None
        if not kids:
            parts.append(PartInst(name, color, M, path))
            return
        for l in kids:
            place(l[3], M @ l[2], color if l[1] in (16, 24) else l[1], depth + 1, path)

    def walk(name: str, M: np.ndarray, color: int, depth: int, path: str):
        for l in sections[name]:
            if l[0] != "1":
                continue
            c = color if l[1] in (16, 24) else l[1]
            if l[3] in sections and depth < 20:
                walk(l[3], M @ l[2], c, depth + 1, f"{path} > {l[3]}" if path else l[3])
            else:
                place(l[3], M @ l[2], c, 0, path)

    if first is not None:                       # None: the file is empty
        walk(first, np.eye(4), DEFAULT_COLOR, 0, "")
    return parts


STUDIO_PASSWORD = b"soho0909"     # the one password BrickLink Studio uses for every .io file


def read_studio_io(data: bytes) -> str:
    """A BrickLink Studio .io file as LDraw text. The file is a zip archive (password protected since
    Studio 2.2, plain before) holding the model as model.ldr. Custom parts it carries under
    CustomParts/ are added as sections of a multi-part file, the way a .mpd carries its own parts."""
    import io
    import zipfile
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise ValueError("This .io file is damaged or is not a BrickLink Studio file.") from None
    names = {n.lower(): n for n in z.namelist()}
    if "model.ldr" not in names:
        raise ValueError("This .io file has no model in it (no model.ldr).")

    def text(name: str) -> str:
        return z.read(name, pwd=STUDIO_PASSWORD).decode("utf-8-sig", "replace").replace("\r\n", "\n")

    model = text(names["model.ldr"]).rstrip("\n")
    extra = []
    for low, name in sorted(names.items()):
        if low.startswith("customparts/") and low.endswith(".dat"):
            rel = low.split("/", 2)[2] if low.count("/") >= 2 else low.split("/", 1)[1]
            # CustomParts/parts/x.dat is called x.dat; CustomParts/parts/s/y.dat is s/y.dat; p/ holds primitives
            rel = rel.removeprefix("parts/") if not low.startswith("customparts/p/") else rel
            extra.append(f"0 FILE {rel}\n{text(name).rstrip()}\n0 NOFILE")
    if not extra:
        return model + "\n"
    if not model.lstrip().upper().startswith("0 FILE"):
        model = "0 FILE model.ldr\n" + model + "\n0 NOFILE"
    return model + "\n" + "\n".join(extra) + "\n"


def damaged_lines(text: str) -> int:
    """How many lines that place a part or draw a shape cannot be read, and so are left out."""
    return sum(1 for line in text.splitlines()
               if line.split()[:1] in (["1"], ["3"], ["4"]) and not parse_lines(line))


def flat_ldr(parts: list[PartInst], lib: Library) -> str:
    """The model as one file from which the viewer builds exactly one object per part, in order.

    The viewer's loader does that only for whole parts: a bare shape or piece of a part (a string drawn
    as hundreds of cylinders, say) is melted into the model around it, and a reference nothing answers
    makes it drop the whole part that holds it. Such shapes are wrapped as parts of their own, and
    dead references are left out."""
    local = lib.local
    out = ["0 FILE flat.ldr", "0 flat model"]
    wraps: dict[str, tuple[str, bool]] = {}      # part name -> (what the model calls instead, is there a shape)
    for p in parts:
        if p.name not in wraps:
            wraps[p.name] = _shown_as(p.name, lib)
        m = p.M
        nums = [m[0, 3], m[1, 3], m[2, 3], *m[0, :3], *m[1, :3], *m[2, :3]]
        out.append(f"1 {p.color} " + " ".join(f"{v:.5f}" for v in nums) + f" {wraps[p.name][0]}")
    for name, (shown, there) in wraps.items():
        if shown != name:
            out += ["0 NOFILE", f"0 FILE {shown}", "0 Wrapped shape", "0 !LDRAW_ORG Unofficial_Part"]
            if there:
                out.append(f"1 16 0 0 0 1 0 0 0 1 0 0 0 1 {name}")
    for name, text in local.items():
        # the viewer looks embedded sub-parts up under the library folder they would live in
        shown = "parts/" + name if name.startswith("s/") else "p/" + name if name.startswith("48/") else name
        kept = [line for line in text.split("\n") if _answered(line, lib)]
        out += ["0 NOFILE", f"0 FILE {shown}", *kept]
    return "\n".join(out) + "\n"


def _shown_as(name: str, lib: Library) -> tuple[str, bool]:
    """The name the flat model uses for a part, and whether any shape stands behind it."""
    if name in lib.local:
        loose = name.startswith(("s/", "48/", "8/")) or any(
            l[0] == "0" and _LOOSE_ORG.match(l[1]) for l in lib.lines(name) or [])
    else:
        found = lib.find(name)
        if found is None:
            return "wrap~" + name.replace("/", "~"), False
        loose = found.parent.name != "parts"
    return ("wrap~" + name.replace("/", "~"), True) if loose else (name, True)


def _answered(line: str, lib: Library) -> bool:
    """False for a reference to a file that neither the model nor the library holds."""
    t = line.split()
    if len(t) < 15 or t[0] != "1":
        return True
    ref = " ".join(t[14:]).replace("\\", "/").lower()
    return ref in lib.local or lib.find(ref) is not None
