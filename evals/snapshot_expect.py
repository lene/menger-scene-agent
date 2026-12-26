"""Eval conditions read from the validator's evaluated scene (msa#57).

A regex on the scene text wants one spelling: `Hypercube(dimension = dimension, ...)` with
`val dimension = 5`, `PlaneRotation("xv", xvTurn)`, `level = baseLevel + ...` and a neutral
`Scale[4](1f, 1f, 1f, 1f)` are all correct scenes a literal pattern rejects (DeepSeek live run,
2026-12-11). The validator's `snapshots` are the scene after evaluation -- vals resolved,
arguments by name, neutral values as they are -- so these keys read those (the keys are listed in
evals/script/README.md). A key whose field the snapshot lacks stays a text condition.

A snapshot is one checked time; an animated scene has 25 (`t` from 0 to `durationSeconds`), a
still scene one. An object is followed across the samples by its index in `objects`.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from core.snapshot_facts import is_scaled

# A plane's angle in the snapshot is the scene's, rounded to a float; one degree is a turn.
ANGLE_TOLERANCE = 0.5
# A level or a scale factor in the snapshot equals the scene's within the float's rounding.
VALUE_TOLERANCE = 1e-3
# Aluminium is a metal (presets have `metallic` 1: Steel, Chrome, Gold, Copper; a dielectric 0)
# of a light, nearly colourless grey: every channel at least SILVER_MIN_CHANNEL and the channels
# within SILVER_MAX_SPREAD of each other (Steel 0.62 0.64 0.67, Chrome 0.9; Gold and Copper
# have a spread of 0.5 and 0.52).
METALLIC_FROM = 0.5
SILVER_MIN_CHANNEL = 0.5
SILVER_MAX_SPREAD = 0.1
EDGE_RADIUS_TOLERANCE = 1e-4
_PROJECTION_PLANES = {"rotXW": "xw", "rotYW": "yw", "rotZW": "zw"}

SNAPSHOT_KEYS = (
    "dimensions", "plane_rotations", "scale_neutral", "scale_varies_on", "rises_from",
    "silvery_metal", "projection_varies", "edge_radius", "duration_over",
    "caustics_intensity_over",
)

Series = List[dict]  # one object's snapshot dict at each checked time


def object_series(snapshots: Sequence[dict]) -> List[Series]:
    """Per object (by index in `objects`), its snapshot dicts over the samples."""
    count = len((snapshots[0].get("objects") or [])) if snapshots else 0
    return [[s["objects"][i] for s in snapshots if i < len(s.get("objects") or [])]
            for i in range(count)]


def _of_type(series: Sequence[Series], name: str) -> List[Series]:
    """Each object's samples in which it is a `name`. An object may change its type: the
    hand-over of an extrusion shows a Cube at scale 0 and the Tesseract after it."""
    of_type = ([o for o in s if o.get("dslType") == name] for s in series)
    return [s for s in of_type if s]


def object_levels(snapshots: Sequence[dict], name: str) -> List[Optional[float]]:
    """The highest level each `name` object reaches over the samples (`None`: no level)."""
    return [max((o["level"] for o in s if o.get("level") is not None), default=None)
            for s in _of_type(object_series(snapshots), name)]


def object_extents(snapshots: Sequence[dict]) -> Dict[str, Tuple[float, float]]:
    """`{type: (bottom, top)}` in y of each object at the first sample: its `pos` plus and minus
    half its `size`. A cylinder placed by `p0`/`p1` has its `pos` at the origin in the snapshot
    (it has no end caps): the caller overrides it."""
    return {s[0]["dslType"]: (s[0]["pos"][1] - s[0]["size"] / 2, s[0]["pos"][1] + s[0]["size"] / 2)
            for s in object_series(snapshots)
            if s[0].get("pos") and s[0].get("size") is not None}


def _planes(o: dict) -> List[Tuple[str, float]]:
    """The plane rotations an object is turned by: an n-dimensional view's `planes`, a 4D
    view's three rotations (a plane at 0 degrees is not a turn)."""
    nd = (o.get("ndProjection") or {}).get("planes") or []
    four = o.get("projection") or {}
    return ([(str(p["plane"]), float(p["angle"])) for p in nd]
            + [(plane, float(four[key])) for key, plane in _PROJECTION_PLANES.items()
               if four.get(key)])


def _factors(o: dict, axis: int) -> List[float]:
    """The first `axis + 1` scale factors, 1 for an absent scale or missing axes."""
    given = [float(f) for f in o.get("scale") or ()]
    return given + [1.0] * (axis + 1 - len(given))


def _is_one(value: float) -> bool:
    return abs(value - 1.0) <= VALUE_TOLERANCE


def _varies(values: Sequence[float]) -> bool:
    return max(values) - min(values) > VALUE_TOLERANCE


def _absent(names: Sequence[str], series: Sequence[Series]) -> List[str]:
    return [f"no {name} object" for name in names if not _of_type(series, name)]


def _dimension_problems(wanted: Dict[str, int], series: Sequence[Series]) -> List[str]:
    problems = []
    for name, n in wanted.items():
        dims = [s[0].get("dimension") for s in _of_type(series, name)]
        if not dims or any(d != n for d in dims):
            problems.append(f"{name} dimension {dims}, expected {n}")
    return problems


def _plane_rotation_problems(wanted: Sequence[Sequence], series: Sequence[Series]) -> List[str]:
    turns = [t for s in series for o in s for t in _planes(o)]
    return [f"no turn of {angle} degrees in the {plane} plane (turns: {sorted(set(turns))})"
            for plane, angle in wanted
            if not any(p == plane and abs(a - angle) <= ANGLE_TOLERANCE for p, a in turns)]


def _scale_neutral_problems(names: Sequence[str], series: Sequence[Series]) -> List[str]:
    return _absent(names, series) or [
        f"{name} is scaled" for name in names
        if any(is_scaled(o.get("scale")) for s in _of_type(series, name) for o in s)]


def _scale_varies_problems(wanted: Dict[str, int], series: Sequence[Series]) -> List[str]:
    """The object is stretched along `axis` only: that factor changes over the samples, the
    others stay 1 (an extrusion along the fourth axis)."""
    problems = _absent(list(wanted), series)
    for name, axis in wanted.items():
        for s in _of_type(series, name):
            rows = [_factors(o, axis) for o in s]
            others = [f for row in rows for k, f in enumerate(row) if k != axis]
            if not _varies([row[axis] for row in rows]) or not all(map(_is_one, others)):
                problems.append(f"{name} is not extruded along axis {axis} alone "
                                f"(its factors: {[o.get('scale') for o in s][:3]} ...)")
    return problems


def _rises_from_problems(wanted: Dict[str, Sequence[float]],
                         series: Sequence[Series]) -> List[str]:
    """The object starts at a level in range (the first sample) and a later sample is higher: a
    sponge that "gets more intricate" (any start level), or that also starts at level 1."""
    problems = _absent(list(wanted), series)
    for name, (lo, hi) in wanted.items():
        for s in _of_type(series, name):
            levels = [o.get("level") for o in s]
            start = levels[0]
            if start is None or not lo - VALUE_TOLERANCE <= start <= hi + VALUE_TOLERANCE:
                problems.append(f"{name} starts at level {start}, expected {lo} to {hi}")
            elif max((v for v in levels if v is not None), default=start) - start <= VALUE_TOLERANCE:
                problems.append(f"{name} stays at level {start}: it does not rise")
    return problems


def _silvery_metal_problems(names: Sequence[str], series: Sequence[Series]) -> List[str]:
    def silvery(material: dict) -> bool:
        rgb = (material.get("color") or [0, 0, 0])[:3]
        return (material.get("metallic", 0) >= METALLIC_FROM and min(rgb) >= SILVER_MIN_CHANNEL
                and max(rgb) - min(rgb) <= SILVER_MAX_SPREAD)

    return _absent(names, series) or [
        f"{name} is not a light grey metal" for name in names
        if not any(silvery(s[0].get("material") or {}) for s in _of_type(series, name))]


def _edge_radius_problems(radius: float, series: Sequence[Series]) -> List[str]:
    radii = sorted({o["edgeRadius"] for s in series for o in s if o.get("edgeRadius") is not None})
    if any(abs(r - radius) <= EDGE_RADIUS_TOLERANCE for r in radii):
        return []
    return [f"no edge radius {radius} (edge radii: {radii})"]


def _projection_varies_problems(wanted: Dict[str, int], series: Sequence[Series]) -> List[str]:
    """At least n objects whose 4D view's value (`rotXW` ...) changes over the samples."""
    problems = []
    for key, minimum in wanted.items():
        turning = sum(
            1 for s in series
            if len(s) > 1 and _varies([float((o.get("projection") or {}).get(key) or 0)
                                       for o in s]))
        if turning < minimum:
            problems.append(f"{turning} object(s) with a changing {key}, expected {minimum}")
    return problems


# The first argument is the key's value as the case file has it (JSON: its shape differs per key).
def _duration_problems(seconds: float, snapshots: Sequence[dict]) -> List[str]:
    """The animation lasts longer than `seconds`: the validator samples it from t = 0 to its
    `durationSeconds`, so the last sample's `t` is its length."""
    last = float(snapshots[-1].get("t") or 0.0)
    return [] if last > seconds + VALUE_TOLERANCE else [
        f"the scene lasts {last:g} s, expected more than {seconds:g}"]


def _caustics_intensity_problems(minimum: float, snapshots: Sequence[dict]) -> List[str]:
    """Some checked time has caustics brighter than `minimum` (1 is the DSL's default)."""
    found = [(s.get("caustics") or {}).get("intensity") for s in snapshots]
    if any(v is not None and v > minimum + VALUE_TOLERANCE for v in found):
        return []
    return [f"caustics intensity {sorted({str(v) for v in found})}, expected more than {minimum:g}"]


# The first argument is the key's value as the case file has it (JSON: its shape differs per key).
_OBJECT_CHECKS: Dict[str, Callable[[Any, Sequence[Series]], List[str]]] = {
    "dimensions": _dimension_problems,
    "plane_rotations": _plane_rotation_problems,
    "scale_neutral": _scale_neutral_problems,
    "scale_varies_on": _scale_varies_problems,
    "rises_from": _rises_from_problems,
    "silvery_metal": _silvery_metal_problems,
    "projection_varies": _projection_varies_problems,
    "edge_radius": _edge_radius_problems,
}


def snapshot_problems(expect: dict, snapshots: Sequence[dict]) -> List[str]:
    """The `expect` keys that read the validator's snapshots. Without snapshots (the stub
    validator, a validator image older than result schema 1.1.0) they cannot be decided: that
    is a problem, not a pass."""
    keys = [k for k in SNAPSHOT_KEYS if k in expect]
    if keys and not snapshots:
        return [f"{', '.join(keys)} read the validator's snapshots, which this run has none of "
                f"(run with --validator)"]
    series = object_series(snapshots)
    found = [p for key in keys if key in _OBJECT_CHECKS for p in _OBJECT_CHECKS[key](expect[key], series)]
    if "duration_over" in expect:
        found += _duration_problems(expect["duration_over"], snapshots)
    if "caustics_intensity_over" in expect:
        found += _caustics_intensity_problems(expect["caustics_intensity_over"], snapshots)
    return found
