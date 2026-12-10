"""Read an LDraw drive path using only the part library and the file's geometry.

From the repository root: python tools/trace_drive.py MODEL PART_INDEX
Use the same LDraw library as "python -m clutchwork.functions parts MODEL".
"""
from __future__ import annotations

import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
import heapq
from itertools import combinations
import os
from pathlib import Path
import re

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clutchwork.ldraw import Library, flatten_model, read_studio_io


# Small allowances for the decimal transforms in an LDraw file. A mesh at
# nominal pitch also needs overlapping tooth faces, even on parallel axes.
POSITION = 0.12  # LDU
ANGLE = 0.003   # sine of the angle between nominally parallel axes
PITCH_PER_TOOTH = 1.25  # LDU of radius for standard Technic teeth
NEAR_PITCH = 0.5  # report a close, visibly off-pitch pair only as possible
TOOTH_COUNT = re.compile(r"\b(\d+)\s+(?:large\s+)?(?:tooth|teeth)\b")
CYLINDER = re.compile(r"^(?:48/)?4-4cyl[io]\.dat$")


def unit(vector):
    return vector / np.linalg.norm(vector)


def offset(vector, axis):
    return vector - np.dot(vector, axis) * axis


def parallel(first, second):
    return np.linalg.norm(np.cross(first, second)) <= ANGLE


def vector_text(vector):
    return "[" + ", ".join(f"{0 if abs(v) < 0.0005 else v:.3f}" for v in vector) + "]"


@dataclass
class Span:
    start: np.ndarray
    end: np.ndarray

    @property
    def axis(self):
        return unit(self.end - self.start)

    @property
    def centre(self):
        return (self.start + self.end) / 2

    def project(self, axis, origin):
        return sorted((np.dot(self.start - origin, axis), np.dot(self.end - origin, axis)))

    def on_line(self, other):
        return (parallel(self.axis, other.axis)
                and np.linalg.norm(offset(other.centre - self.centre, self.axis)) <= POSITION)

    def overlap(self, other):
        a, b = self.project(self.axis, self.start)
        c, d = other.project(self.axis, self.start)
        return min(b, d) - max(a, c)

    def placed(self, matrix):
        rotation, position = matrix[:3, :3], matrix[:3, 3]
        return Span(rotation @ self.start + position, rotation @ self.end + position)


@dataclass
class Surface:
    role: str
    span: Span
    arm: np.ndarray
    radius: float | None = None


@dataclass
class Profile:
    band: Span
    teeth: int | None
    kind: str
    outer: float

    @property
    def pitch(self):
        return self.teeth * PITCH_PER_TOOTH if self.teeth and self.kind != "knob" else None


@dataclass
class Axis:
    part: int
    line: Span
    surfaces: list[Surface] = field(default_factory=list)
    profiles: list[Profile] = field(default_factory=list)


@dataclass
class Edge:
    target: int
    reason: str
    possible: bool
    terminal: bool = False
    selector: tuple[int, int] | None = None


def exact_radial_scale(matrix):
    radial = matrix[:3, [0, 2]]
    axial = matrix[:3, 1]
    return (np.linalg.norm(axial) > POSITION
            and np.allclose(radial.T @ radial, np.eye(2), atol=0.003)
            and np.all(np.abs(radial.T @ unit(axial)) <= ANGLE))


def library_path(override):
    home = Path.home()
    candidates = [override] if override else [
        os.environ.get("LDRAW_LIBRARY"), home / "LDraw" / "ldraw", home / "ldraw",
        Path(os.environ.get("LOCALAPPDATA") or home / ".local" / "share") / "Clutchwork" / "ldraw",
        Path("C:/LDraw"), Path("/opt/ldraw"),
    ]
    for candidate in candidates:
        if candidate and (Path(candidate) / "parts").is_dir():
            return Path(candidate)
    raise ValueError("No LDraw parts library found. Set LDRAW_LIBRARY or pass --library.")


def part_kind(description):
    if "gear rack" in description:
        return "rack"
    if "differential" in description:
        return "differential"
    if "driving ring" in description and "joiner" not in description:
        return "driving ring"
    if description.startswith(("tyre ", "tire ")):
        return "tyre"
    if description.startswith("wheel rim "):
        return "rim"
    if "universal joint" in description:
        if re.search(r"\b(?:centre|center)(?: type \d+)?$", description):
            return "universal centre"
        if re.search(r"\bend\b", description) and "complete" not in description:
            return "universal end"
    if "gear" in description and "technic" in description:
        if "worm gear" in description:
            return "worm"
        if "knob" in description:
            return "knob"
        if TOOTH_COUNT.search(description) and "gear ring quarter" not in description:
            for special in ("crown", "bevel", "large tooth", "stepper", "timing wheel"):
                if special in description:
                    return special
            if "clutch center" in description or "clutch centre" in description:
                return "clutch centre"
            return "spur"
    return ""


GEAR_KINDS = {"spur", "bevel", "crown", "worm", "knob", "differential",
              "large tooth", "stepper", "timing wheel"}


def surfaces(lib, name, kind):
    """Use the library's male and female primitives, including their length.

    The drawings of the solid axle and the hole use different primitives.
    A few holes consist of separate tooth walls and must be grouped first.
    Edge-only primitives carry no evidence of insertion depth.
    """
    features = []

    def walk(subpart, matrix, inverted=False, stack=()):
        if subpart in stack or len(stack) == 12:
            return
        flip = False
        for line in lib.lines(subpart) or ():
            if line[0] == "0" and line[1].upper() == "BFC INVERTNEXT":
                flip = True
            if line[0] != "1":
                continue
            placed, child = matrix @ line[2], line[3]
            inside = inverted ^ flip
            flip = False
            source = lib.find(child)
            if source is None and child not in lib.local:
                continue
            if source is not None and source.is_relative_to(lib.root / "p"):
                description = lib.description(child).lower()
                role = None
                if description in {"technic axle", "technic axle perimeter", "technic axle end 20 ldu",
                                   "technic axle sloped", "technic axle truncated to fit ball joint",
                                   "technic axle truncated to fit technic beam end surface"}:
                    role = "axle hole" if inside else "axle"
                elif description.startswith("technic axle hole") and not inside:
                    if any(word in description for word in ("closed", "open ", "perimeter", "sliding",
                                                            "semi-reduced")):
                        role = "axle hole"
                    if description.endswith(" tooth"):
                        role = "tooth wall"
                elif ("peg hole" in description or "connector hole" in description
                      or "beam hole" in description) and "duplo" not in description:
                    role = "round hole"
                elif re.match(r"technic (?:friction )?pin (?:\d|middle)", description) and "rib" not in description:
                    role = "pin" if not inside else None
                elif CYLINDER.fullmatch(child) and kind in GEAR_KINDS:
                    radius = np.linalg.norm(placed[:3, [0, 2]], axis=0)
                    # Bare inward-facing walls of otherwise unlabelled gear bores.
                    if (inside or child.endswith("cyli.dat")) and min(radius) >= 5.8 and max(radius) <= 6.2:
                        role = "round hole"
                if role in {"axle", "axle hole", "tooth wall", "pin"} and not exact_radial_scale(placed):
                    continue
                if role:
                    shape = lib.verts(child)
                    if len(shape):
                        y = shape[:, 1]
                        low, high = placed[:3, 3] + np.outer([min(y), max(y)], placed[:3, 1])
                        if np.linalg.norm(high - low) > POSITION:
                            features.append(Surface(role, Span(low, high), placed[:3, 0]))
                elif description.startswith("technic bush "):
                    walk(child, placed, inside, (*stack, subpart))
                continue
            walk(child, placed, inside, (*stack, subpart))

    walk(name, np.eye(4))
    walls = [item for item in features if item.role == "tooth wall"]
    for a, b in combinations(walls, 2):
        different_sides = np.dot(unit(a.arm), unit(b.arm)) < 0.9
        if different_sides and a.span.on_line(b.span) and a.span.overlap(b.span) > POSITION:
            a.role = b.role = "axle hole"
    return [item for item in features if item.role != "tooth wall"]


def axis_groups(items):
    groups = []
    for item in items:
        for line, members in groups:
            if line.on_line(item.span):
                members.append(item)
                break
        else:
            groups.append((item.span, [item]))
    return groups


def describe_profiles(lib, name, kind, description, groups):
    """Locate the ring of teeth from the outer vertices around a candidate axis."""
    vertices = lib.verts(name)
    if len(vertices) < 8:
        return []
    # A few gears have no named bore primitive. Try the local coordinate
    # axes through the centre of the drawing as well as actual bore axes.
    midpoint = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    candidates = [line for line, _ in groups]
    for axis in np.eye(3):
        line = Span(midpoint, midpoint + axis)
        if not any(line.on_line(other) for other in candidates):
            candidates.append(line)
    counts = [int(n) for n in TOOTH_COUNT.findall(description)]
    if kind == "knob":
        match = re.search(r"(\d+)\s+knob", description)
        counts = [int(match[1])] if match else [None]
    if not counts:
        counts = [None]
    best_score, best = -np.inf, []
    for line in candidates:
        axis = line.axis
        coordinates = vertices - line.start
        along = coordinates @ axis
        radial_vectors = coordinates - np.outer(along, axis)
        radii = np.linalg.norm(radial_vectors, axis=1)
        outer = radii.max()
        if outer <= 6:
            continue
        basis = unit(offset(np.eye(3)[np.argmin(np.abs(axis))], axis))
        angles = np.arctan2(radial_vectors @ np.cross(axis, basis), radial_vectors @ basis)
        sector = np.floor((angles + np.pi) * (8 / (2 * np.pi))).astype(int) % 8
        profiles = []
        score = 0
        for count in counts:
            pitch = count * PITCH_PER_TOOTH if count else None
            expected = pitch and kind not in {"knob", "large tooth", "stepper", "timing wheel"}
            if expected and outer < pitch + 0.3:
                continue
            if expected and kind == "spur" and outer > pitch + 4:
                # Older nonstandard gears can have inward vertices near our
                # pitch circle while their actual tooth rings are much larger.
                continue
            if expected:
                tooth = (radii > pitch + 0.35) & (radii < pitch + 7)
                if len(counts) > 1:
                    # Keep each toothed end of a multi-gear differential separate.
                    tooth &= radii < pitch + 3.8
                    tooth_positions = along[tooth]
                    if not len(tooth_positions):
                        continue
                    end = tooth_positions[np.argmax(radii[tooth])]
                    tooth &= np.abs(along - end) <= 7
            else:
                tooth = radii >= outer * 0.8
            if not np.any(tooth):
                continue
            coverage = len(np.unique(sector[tooth]))
            low, high = along[tooth].min(), along[tooth].max()
            if coverage < (6 if expected else 4) or high - low <= POSITION:
                continue
            band = Span(line.start + low * axis, line.start + high * axis)
            profiles.append(Profile(band, count, kind, float(radii[tooth].max())))
            score += coverage - (abs(radii[tooth].max() - pitch - 2.5) if expected else 0)
        if profiles and score > best_score:
            best_score, best = score, profiles
    return best


def bore_at(lib, name, band):
    """Read a centre aperture drawn with polygons instead of hole primitives."""
    axis = band.axis
    side = unit(offset(np.eye(3)[np.argmin(np.abs(axis))], axis))
    frame = np.column_stack((side, np.cross(axis, side), axis))
    triangles = (lib.triangles(name) - band.centre) @ frame
    # Work in a small box around the bore. Loose coordinates elsewhere in
    # the tooth drawing cannot establish the inside cross or round profile.
    lo, hi = triangles.min(axis=1), triangles.max(axis=1)
    triangles = triangles[np.all((lo[:, :2] < 7) & (hi[:, :2] > -7), axis=1)]
    if not len(triangles):
        return None
    angles = np.arange(72) * (2 * np.pi / 72)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    starts = triangles
    ends = np.roll(triangles, -1, axis=1)
    radii = []
    half = np.linalg.norm(band.end - band.start) / 2
    for height in (-0.71 * half, 0.13 * half, 0.67 * half):
        crosses = (starts[:, :, 2] <= height) != (ends[:, :, 2] <= height)
        segments = crosses.sum(axis=1) == 2
        source, target = starts[segments][crosses[segments]], ends[segments][crosses[segments]]
        point = source[:, :2] + (target[:, :2] - source[:, :2]) * (
            (height - source[:, 2]) / (target[:, 2] - source[:, 2]))[:, None]
        start, end = point[::2], point[1::2]
        delta = end - start
        denominator = directions[:, 0, None] * delta[:, 1] - directions[:, 1, None] * delta[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            along = (start[:, 0] * delta[:, 1] - start[:, 1] * delta[:, 0]) / denominator
            across = (start[:, 0] * directions[:, 1, None] - start[:, 1] * directions[:, 0, None]) / denominator
        valid = (along > 0) & (across >= -1e-8) & (across <= 1 + 1e-8)
        rays = np.where(valid, along, np.inf).min(axis=1, initial=np.inf)
        radii.append(rays)
    radii = np.array(radii)
    if np.all((radii >= 5.7) & (radii <= 6.2)):
        return Surface("round hole", band, side)
    if np.any(radii <= 2.5):
        return None
    phase = np.angle(np.minimum(radii, 6.3) @ np.exp(4j * angles)) / 4
    deviation = np.abs(np.angle(np.exp(4j * (angles[None, :] - phase[:, None])))) / 4
    tips = radii[deviation < 0.13]
    if (np.all(tips > 5.4) and np.count_nonzero(tips < 6.3) >= tips.size / 2
            and np.all(radii[deviation > 0.65] < 4.4)
            and np.max(np.abs(np.angle(np.exp(4j * (phase - phase[1]))))) < 0.08):
        arm = frame @ np.array([np.cos(phase[1]), np.sin(phase[1]), 0])
        return Surface("drawn axle hole", band, arm)
    return None


def rack_teeth(lib, name, transform, depth=0):
    if depth == 8:
        return
    for line in lib.lines(name) or ():
        if line[0] != "1":
            continue
        placed, child = transform @ line[2], line[3]
        source = lib.find(child)
        if source is None and child not in lib.local:
            continue
        if lib.description(child).lower().startswith("single tooth for technic gear racks"):
            shape = lib.verts(child)
            if len(shape):
                # The pitch line is halfway up this tooth primitive.
                low, high = shape.min(axis=0), shape.max(axis=0)
                centre = (low + high) / 2
                left, right = centre.copy(), centre.copy()
                left[2], right[2] = low[2], high[2]
                tooth = Span(left, right).placed(placed)
                yield tooth, unit(placed[:3, 0]), unit(placed[:3, 1])
        elif source is None or not source.is_relative_to(lib.root / "p"):
            yield from rack_teeth(lib, child, placed, depth + 1)


def mesh(first, second):
    a, b = first.band, second.band
    axis_a, axis_b = a.axis, b.axis
    shift = b.centre - a.centre
    distance = np.linalg.norm(shift)
    kinds = {first.kind, second.kind}
    ordinary = kinds <= {"spur", "bevel", "crown", "differential"}
    pitch_a, pitch_b = first.pitch, second.pitch
    dimensions = f"centre distance {distance:.3f} LDU"
    if parallel(axis_a, axis_b):
        spacing = np.linalg.norm(offset(shift, axis_a))
        overlap = a.overlap(b)
        if spacing <= POSITION or overlap <= POSITION:
            return None
        dimensions += f", parallel axis spacing {spacing:.3f} LDU, tooth faces overlap {overlap:.3f} LDU"
        if ordinary and pitch_a and pitch_b:
            pitch = pitch_a + pitch_b
            if abs(spacing - pitch) <= POSITION:
                certain = kinds == {"spur"}
                return not certain, f"parallel teeth at pitch distance {pitch:.3f} LDU, {dimensions}"
            if abs(spacing - pitch) <= NEAR_PITCH:
                return True, f"parallel teeth near pitch distance {pitch:.3f} LDU, {dimensions}"
        elif "worm" not in kinds and abs(spacing - first.outer - second.outer) < 3.5:
            return True, f"special tooth profiles reach each other, {dimensions}"
        return None

    # Closest points of the two centre lines. For a perpendicular pair each
    # wheel must reach the other's tooth band, on one of its two radial sides.
    dot = np.dot(axis_a, axis_b)
    normal = unit(np.cross(axis_a, axis_b))
    separation = abs(np.dot(shift, normal))
    along_a = np.dot(shift, axis_a - dot * axis_b) / (1 - dot * dot)
    along_b = np.dot(shift, dot * axis_a - axis_b) / (1 - dot * dot)
    half_a = np.linalg.norm(a.end - a.start) / 2
    half_b = np.linalg.norm(b.end - b.start) / 2
    dimensions += f", axis separation {separation:.3f} LDU"
    if "worm" in kinds and kinds != {"worm"}:
        worm_outer, gear_pitch = (first.outer, pitch_b) if first.kind == "worm" else (second.outer, pitch_a)
        if (gear_pitch and abs(along_a) < half_a + POSITION and abs(along_b) < half_b + POSITION
                and worm_outer - 4 <= separation - gear_pitch <= worm_outer + POSITION):
            return True, f"worm reaches the other tooth band, {dimensions}"
    elif kinds & {"bevel", "crown", "knob", "differential"} and abs(dot) <= ANGLE and separation <= 1:
        inner_a = (pitch_a or first.outer) - 3
        inner_b = (pitch_b or second.outer) - 3
        # The pitch point can lie on a bevel's sloping flank. Use its
        # measured outside radius as the upper bound for a candidate only.
        if (inner_b - half_a <= abs(along_a) <= second.outer + half_a + 1.5
                and inner_a - half_b <= abs(along_b) <= first.outer + half_b + 1.5):
            return True, f"right-angle tooth bands can meet, {dimensions}"
    return None


class Trace:
    def __init__(self, lib, parts):
        self.lib, self.parts = lib, parts
        self.descriptions = [lib.description(part.name) for part in parts]
        self.kinds = [part_kind(re.sub(r"\s+", " ", d.lower().lstrip("~=_ "))) for d in self.descriptions]
        self.axes: list[Axis] = []
        self.by_part = defaultdict(list)
        self.edges: dict[int, list[Edge]] = defaultdict(list)
        self.groups()
        self.axles()
        self.gears()
        self.couplings()

    def add_axis(self, part, line, features):
        node = len(self.axes)
        self.axes.append(Axis(part, line, features))
        self.by_part[part].append(node)
        return node

    def groups(self):
        shapes = {}
        for i, (part, description, kind) in enumerate(zip(self.parts, self.descriptions, self.kinds)):
            # Scaled CAD segments (e.g. hoses drawn with cylinders) cannot be
            # treated as standard Technic shafts or gears.
            rotation = part.M[:3, :3]
            if not np.all(np.isfinite(part.M)) or not np.allclose(rotation.T @ rotation, np.eye(3), atol=0.003):
                continue
            if part.name not in shapes:
                items = surfaces(self.lib, part.name, kind)
                groups = axis_groups(items)
                profiles = (describe_profiles(self.lib, part.name, kind, description.lower(), groups)
                            if kind in GEAR_KINDS else [])
                if len(profiles) == 1 and not any(
                        line.on_line(profiles[0].band) and any(s.role in {"axle hole", "round hole"} for s in group)
                        for line, group in groups):
                    bore = bore_at(self.lib, part.name, profiles[0].band)
                    if bore:
                        groups = axis_groups([*items, bore])
                shapes[part.name] = groups, profiles
            groups, profiles = shapes[part.name]
            for line, members in groups:
                self.add_axis(i, line.placed(part.M), [
                    Surface(item.role, item.span.placed(part.M), rotation @ item.arm) for item in members
                ])
            for profile in profiles:
                band = profile.band.placed(part.M)
                node = self.axis_at(i, band)
                self.axes[node].profiles.append(Profile(band, profile.teeth, profile.kind, profile.outer))
            if kind in {"driving ring", "clutch centre", "universal end", "tyre", "rim"}:
                self.special_axis(i)

    def axis_at(self, part, span):
        for node in self.by_part[part]:
            if self.axes[node].line.on_line(span):
                return node
        return self.add_axis(part, span, [])

    def special_axis(self, part_index):
        part = self.parts[part_index]
        kind = self.kinds[part_index]
        vertices = self.lib.verts(part.name)
        if not len(vertices):
            return
        low, high = vertices.min(axis=0), vertices.max(axis=0)
        size = high - low
        local_axis = int(np.argmin(size))
        if kind in {"driving ring", "universal end", "clutch centre"}:
            # These can be longer than their diameter. Use their cylindrical
            # wall drawings, or an existing axle bore, to fix the axis.
            dimensions = self.by_part[part_index]
            if dimensions:
                axis = self.axes[dimensions[0]].line.axis
                local_axis = int(np.argmax(np.abs(part.M[:3, :3].T @ axis)))
            else:
                cylinders = []
                for line in self.lib.lines(part.name) or ():
                    if line[0] == "1" and CYLINDER.fullmatch(line[3]):
                        origin = line[2][:3, 3]
                        axis = line[2][:3, 1]
                        if np.linalg.norm(axis) > 1:
                            coord = int(np.argmax(np.abs(axis)))
                            if np.linalg.norm(np.delete(origin, coord)) <= POSITION:
                                cylinders.append(coord)
                if not cylinders or len(set(cylinders)) != 1:
                    return
                local_axis = cylinders[0]
        if size[local_axis] <= POSITION:
            return
        start, end = (low + high) / 2, (low + high) / 2
        start[local_axis], end[local_axis] = low[local_axis], high[local_axis]
        band = Span(start, end).placed(part.M)
        node = self.axis_at(part_index, band)
        radius = None
        if kind in {"tyre", "rim"}:
            radial = np.linalg.norm(np.delete(vertices - (low + high) / 2, local_axis, axis=1), axis=1)
            radius = float(radial.min() if kind == "tyre" else radial.max())
        self.axes[node].surfaces.append(Surface(kind, band, np.zeros(3), radius))

    def link(self, a, b, reason, possible=False, terminal=False, selector=None):
        self.edges[a].append(Edge(b, reason, possible, terminal, selector))
        self.edges[b].append(Edge(a, reason, possible, terminal, selector))

    def axles(self):
        # Bucket finite shaft and hole spans so only physically nearby pieces
        # are compared. The extra cell at a boundary covers decimal rounding.
        cells = defaultdict(list)
        for i, axis in enumerate(self.axes):
            for item in axis.surfaces:
                if item.role in {"axle hole", "drawn axle hole", "round hole"}:
                    for cell in cells_for(item.span):
                        cells[cell].append((i, item))
        for i, axis in enumerate(self.axes):
            matches = {}
            for male in axis.surfaces:
                if male.role not in {"axle", "pin"}:
                    continue
                candidates = {id(item): (j, item) for cell in cells_for(male.span) for j, item in cells[cell]}
                for j, female in candidates.values():
                    receiver = self.axes[j]
                    if axis.part == receiver.part:
                        continue
                    axis_dot = abs(np.dot(male.span.axis, female.span.axis))
                    if axis_dot < 0.9998:
                        continue
                    overlap = male.span.overlap(female.span)
                    if overlap <= POSITION:
                        continue
                    keyed = male.role == "axle" and female.role in {"axle hole", "drawn axle hole"}
                    angle = np.linalg.norm(np.cross(male.span.axis, female.span.axis))
                    direction = male.span.axis
                    origin = male.span.start
                    lo, hi = male.span.project(direction, origin)
                    flo, fhi = female.span.project(direction, origin)
                    ends = origin + np.outer([max(lo, flo), min(hi, fhi)], direction)
                    gap = max(np.linalg.norm(offset(end - female.span.start, female.span.axis)) for end in ends)
                    near = angle > ANGLE or gap > POSITION
                    if near and (not keyed or overlap < 2 or angle > 0.02 or gap > 0.8):
                        continue
                    if male.role == "pin" and female.role != "round hole":
                        continue
                    differential = self.kinds[receiver.part] == "differential"
                    if male.role == "pin" and not receiver.profiles:
                        continue
                    phase = None
                    if keyed:
                        arm_a = unit(offset(male.arm, male.span.axis))
                        arm_b = unit(offset(female.arm, male.span.axis))
                        sine = min(abs(np.dot(arm_a, arm_b)), np.linalg.norm(np.cross(arm_a, arm_b)))
                        if sine > ANGLE:
                            phase = float(np.degrees(np.arcsin(sine)))
                    # Prefer matching keying to rotated profiles, then to a round counterbore.
                    drawn = female.role == "drawn axle hole"
                    rank = (2 if keyed and phase is None and not near and not drawn else int(keyed), overlap)
                    if j not in matches or rank > matches[j][0]:
                        matches[j] = (rank, male.role, differential, phase, drawn, near, angle, gap)
            for j, ((keyed, overlap), role, differential, phase, drawn, near, angle, gap) in sorted(matches.items()):
                detail = f"{overlap:.3f} LDU of overlap, axis {vector_text(axis.line.axis)}"
                if differential:
                    self.link(i, j, f"shaft at a differential output, other outputs affect the drive, {detail}", True)
                elif keyed and (phase is not None or drawn or near):
                    evidence = ["axle overlaps cross-shaped hole"]
                    if drawn:
                        evidence.append("cross profile measured from the gear drawing")
                    if near:
                        evidence.append(f"axes off by up to {gap:.3f} LDU and {np.degrees(np.arcsin(angle)):.2f} degrees")
                    if phase is not None:
                        evidence.append(f"crosses are {phase:.2f} degrees apart in the file")
                    self.link(i, j, ", ".join([*evidence, detail]), True)
                elif keyed:
                    self.link(i, j, f"axle fits the cross-shaped axle hole, {detail}")
                else:
                    self.link(i, j, f"{role} in a round hole, free to turn independently, {detail}", True, True)

    def gears(self):
        gears = [(i, profile) for i, axis in enumerate(self.axes) for profile in axis.profiles]
        for (i, a), (j, b) in combinations(gears, 2):
            if self.axes[i].part == self.axes[j].part:
                continue
            if np.linalg.norm(a.band.centre - b.band.centre) > a.outer + b.outer + 25:
                continue
            fit = mesh(a, b)
            if fit:
                possible, reason = fit
                self.link(i, j, f"{gear_text(self.axes[i].part, a)} with {gear_text(self.axes[j].part, b)}, "
                          f"{reason}", possible)
        for i, kind in enumerate(self.kinds):
            if kind != "rack" or "housing" in self.descriptions[i].lower():
                continue
            part = self.parts[i]
            teeth = list(rack_teeth(self.lib, part.name, part.M))
            if len(teeth) < 2:
                continue
            for j, profile in gears:
                if not profile.pitch or profile.kind not in {"spur", "bevel"}:
                    continue
                for tooth, along, outward in teeth:
                    shift = profile.band.centre - tooth.centre
                    spacing = np.dot(shift, outward)
                    if (abs(spacing - profile.pitch) <= NEAR_PITCH
                            and abs(np.dot(shift, along)) <= 4 + POSITION
                            and parallel(profile.band.axis, tooth.axis)
                            and profile.band.overlap(tooth) > POSITION):
                        node = self.add_axis(i, tooth, [])
                        self.link(j, node, f"{gear_text(self.axes[j].part, profile)} reaches rack #{i}, "
                                  f"gear axis to rack pitch line {spacing:.3f} LDU, "
                                  f"centre to rack tooth {np.linalg.norm(shift):.3f} LDU", True)
                        break

    def couplings(self):
        special = [(i, item) for i, axis in enumerate(self.axes) for item in axis.surfaces
                   if item.role in {"driving ring", "clutch centre", "universal end", "tyre", "rim"}]
        ends = [(i, item) for i, item in special if item.role == "universal end"]
        for centre, kind in enumerate(self.kinds):
            if kind != "universal centre":
                continue
            pivot = self.parts[centre].M[:3, 3]
            nearby = [(i, unit(item.span.centre - pivot)) for i, item in ends
                      if np.linalg.norm(self.parts[self.axes[i].part].M[:3, 3] - pivot) <= POSITION
                      and np.linalg.norm(offset(item.span.centre - pivot, item.span.axis)) <= POSITION
                      and np.linalg.norm(item.span.centre - pivot) > POSITION]
            if len(nearby) == 2 and np.dot(nearby[0][1], nearby[1][1]) < -0.5:
                self.link(nearby[0][0], nearby[1][0], f"universal joint ends meet at centre #{centre}", True)
        for i, item in special:
            role, span = item.role, item.span
            if role == "universal end" or role == "rim":
                continue
            for j, axis in enumerate(self.axes):
                if self.axes[i].part == axis.part:
                    continue
                description = self.descriptions[axis.part].lower()
                if role == "tyre":
                    for rim in (s for s in axis.surfaces if s.role == "rim"):
                        if (span.on_line(rim.span) and span.overlap(rim.span) >= 0.8 * np.linalg.norm(rim.span.end - rim.span.start)
                                and -POSITION <= rim.radius - item.radius <= 8):
                            self.link(i, j, f"concentric tyre and rim, tyre opening radius {item.radius:.3f} LDU, "
                                      f"rim outer radius {rim.radius:.3f} LDU", True)
                    continue
                if not span.on_line(axis.line):
                    continue
                if role == "driving ring":
                    extension = "extension" in self.descriptions[self.axes[i].part].lower()
                    if not extension and "axle joiner" in description:
                        ridges = "ridges for driving ring" in description or any(
                            line[0] == "1" and "axle joiner ridge" in self.lib.description(line[3]).lower()
                            for line in self.lib.lines(self.parts[axis.part].name) or ())
                        if ridges and any(s.role == "axle hole" and span.overlap(s.span) > POSITION
                                          for s in axis.surfaces):
                            self.link(i, j, "driving ring overlaps its ridged axle joiner, selector position unverified", True)
                    if self.kinds[axis.part] == "driving ring" and "extension" in description:
                        for other in (s.span for s in axis.surfaces if s.role == "driving ring"):
                            direction = np.dot(other.centre - span.centre, span.axis)
                            if not extension and abs(direction) > POSITION and span.overlap(other) >= -2:
                                self.link(i, j, "driving ring meets an extension on one side, selector position unverified",
                                          True, selector=(i, 1 if direction > 0 else -1))
                            elif (extension and i < j and span.overlap(other) > POSITION
                                  and abs(direction) > 0.5 * np.linalg.norm(span.end - span.start)
                                  and np.dot(span.axis, other.axis) > 0.999):
                                self.link(i, j, "aligned driving ring extensions overlap, check the coupling", True)
                    if "clutch" in description:
                        for profile in axis.profiles:
                            gap = -span.overlap(profile.band)
                            direction = np.dot(profile.band.centre - span.centre, span.axis)
                            if gap <= 10 + POSITION and abs(direction) > POSITION:
                                selector = None if extension else (i, 1 if direction > 0 else -1)
                                self.link(i, j, f"driving ring can reach clutch gear #{axis.part}, selector position unverified",
                                          True, selector=selector)
                                break
                elif role == "clutch centre" and "clutch" in description and axis.profiles:
                    if any(np.linalg.norm(span.centre - p.band.centre) <= POSITION for p in axis.profiles):
                        self.link(i, j, "concentric friction clutch housing and centre, may slip under load", True)

    def label(self, part):
        instance = self.parts[part]
        description = self.descriptions[part] or "description unavailable"
        return f"#{part} {instance.name} {description}"

    def stop(self, node):
        axis = self.axes[node]
        kind = self.kinds[axis.part]
        description = self.descriptions[axis.part].lower()
        if kind in {"rack", "universal end", "differential", "driving ring", "tyre", "rim"}:
            return {
                "rack": "rack motion is outside this axle trace",
                "universal end": "no matching universal joint centre and second end located",
                "differential": "internal gears and output speeds depend on the other shafts",
                "driving ring": "no further selector connection located",
                "tyre": "tyre is the outside end of this rotation path",
                "rim": "no further supported connection on this wheel rim",
            }[kind]
        if "constant velocity" in description:
            return "constant-velocity joint interface requires a separate check"
        if "actuator" in description or "spindle" in description or "motor" in description:
            return "internal drive of this part is outside the trace"
        if axis.profiles:
            return "no further matching gear or keyed shaft located"
        return "no further axle overlap or supported drive connection located"

    def print_from(self, start):
        print(self.label(start))
        roots = [node for node in self.by_part[start] if self.edges[node] or self.axes[node].profiles]
        if self.parts[start].path:
            print(f"  In {self.parts[start].path}")
        if not roots:
            print("  STOP no overlapping shaft, matching gear or supported coupling found from this part.")
            return
        # Prefer a route with fewer possible links when the same axis can be
        # reached several ways. A bearing is a leaf, never a source of torque.
        queue = [(0, 0, i, (), None) for i in roots]
        heapq.heapify(queue)
        reached = defaultdict(dict)
        costs = {}
        parents = {}
        while queue:
            possible, length, node, choices, upstream = heapq.heappop(queue)
            if any(all(choice in choices for choice in old) for old in reached[node]):
                continue
            reached[node][choices] = (possible, length)
            if node not in costs:
                costs[node] = (possible, length)
                parents[node] = upstream
            for edge in self.edges[node]:
                if edge.terminal or not compatible(edge, choices):
                    continue
                updated = choices
                if edge.selector is not None and edge.selector not in choices:
                    updated = tuple(sorted((*choices, edge.selector)))
                heapq.heappush(queue, (possible + edge.possible, length + 1, edge.target, updated, node))
        for node in sorted(costs, key=lambda n: (costs[n], self.axes[n].part, n)):
            axis = self.axes[node]
            if node in roots:
                print(f"  START axis {vector_text(axis.line.axis)} at {vector_text(axis.line.centre)} LDU")
            upstream = parents.get(node)
            branches = [edge for edge in self.edges[node] if edge.target != upstream]
            if not any(not edge.terminal for edge in branches):
                print(f"  STOP {self.label(axis.part)} at axis {vector_text(axis.line.axis)}, {self.stop(node)}.")
            for edge in sorted(branches, key=lambda e: (e.possible, self.axes[e.target].part)):
                target = self.axes[edge.target].part
                paths = [cost for choices, cost in reached[node].items() if compatible(edge, choices)]
                if edge.terminal:
                    ending = " | STOP at bearing, no drive carried across the round fit"
                elif not paths:
                    ending = " | STOP this branch requires the selector in the opposite position"
                elif parents.get(edge.target) != node:
                    ending = " | STOP this branch rejoins an axis listed elsewhere"
                else:
                    ending = ""
                confidence = "POSSIBLE" if edge.possible else "CERTAIN"
                route = " (after a possible link)" if paths and min(paths)[0] and not edge.possible else ""
                print(f"  {confidence}{route} #{axis.part} -> {self.label(target)} | {edge.reason}{ending}")


def compatible(edge, choices):
    return edge.selector is None or (edge.selector[0], -edge.selector[1]) not in choices


def cells_for(span):
    low = np.floor((np.minimum(span.start, span.end) - POSITION) / 40).astype(int)
    high = np.floor((np.maximum(span.start, span.end) + POSITION) / 40).astype(int)
    for x in range(low[0], high[0] + 1):
        for y in range(low[1], high[1] + 1):
            for z in range(low[2], high[2] + 1):
                yield x, y, z


def gear_text(index, profile):
    if profile.kind == "knob":
        count = f"{profile.teeth} knobs" if profile.teeth else "knobs"
    else:
        count = f"{profile.teeth} teeth" if profile.teeth else "tooth count unavailable"
    return f"#{index} {profile.kind} ({count}, axis {vector_text(profile.band.axis)})"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path, help="LDraw model (.ldr, .mpd or Studio .io)")
    parser.add_argument("index", type=int, help="zero-based index from clutchwork.functions parts")
    parser.add_argument("--library", type=Path, help="local LDraw library folder")
    args = parser.parse_args()
    try:
        lib = Library(library_path(args.library))
        raw = args.model.read_bytes()
        text = read_studio_io(raw) if args.model.suffix.lower() == ".io" else raw.decode("utf-8", "replace")
        parts = flatten_model(text, lib)
    except (OSError, ValueError, RuntimeError, NotImplementedError) as error:
        parser.error(str(error))
    if not 0 <= args.index < len(parts):
        parser.error(f"part index {args.index} is out of range for this file ({len(parts)} parts)")
    print(f"{args.model} | {len(parts)} parts | distances in LDraw units (20 LDU per stud)")
    print("CERTAIN describes a measured fit. POSSIBLE needs a separate check for drive transfer.")
    print("Selector branches show alternatives. The file alone cannot establish which are engaged.")
    Trace(lib, parts).print_from(args.index)


if __name__ == "__main__":
    main()
