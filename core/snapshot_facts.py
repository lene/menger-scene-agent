"""Change reports and checks from the validator's evaluated scene (result schema 1.1.0; since
3.0.0 its `caustics` and `render` are objects with named fields).

Usability review 2026-10, session 4: the agent knew a scene only by parsing its text
(`core/scene_facts.py`), which cannot resolve local vals, constants, `if`/`else` camera legs or
`math.cos`. Its change lists came out empty ("Nothing the facts cover changed", F90), a colour
change kept a procedural that overrode it (F89), and 8b's camera path had a 90-degree look
error and three jumps nothing saw (F102). menger's `SceneValidator` now returns the evaluated
scene: `snapshots` (one per checked time) and, for an animated scene, `cameraPath` (every
0.05 s). Pure functions over those JSON objects; no I/O.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Optional, Sequence

# --- formatting -----------------------------------------------------------------------------


def _num(x: float) -> str:
    return f"{round(x, 3):g}"


def _fmt(value: object) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return _num(float(value))
    if isinstance(value, list):
        return "(" + ", ".join(_fmt(v) for v in value) + ")"
    return "none" if value is None else str(value)


# --- manifest lookups -----------------------------------------------------------------------

# Emission is left out: a glowing Glass is still Glass (it is shown separately).
_MATERIAL_KEYS = ("ior", "roughness", "metallic", "specular", "filmThickness", "dispersion")
_PRESET_TOLERANCE = 1e-4
# Every metal preset shares Gold's non-colour values, so for a metal the colour decides the
# name (msa#66): a preset with `metallic` at or above this is metallic, and a material only has
# its name when each RGB component is within the colour tolerance of the preset's. A dielectric
# (a tinted Glass is still Glass) ignores the colour.
_METALLIC_PRESET = 0.5
_PRESET_COLOUR_TOLERANCE = 0.02
_RGB = slice(0, 3)
# `RenderSettings`' fields (the keys of a snapshot's `render` object, result schema 3.0.0) with
# the label each gets in a report and its DSL default. A field the snapshot lacks is the default.
_RENDER_SETTINGS = (
    ("transparentShadows", "transparent shadows", "Auto"),
    ("antialiasing", "antialiasing", False),
    ("aaMaxDepth", "AA depth", 2),
    ("aaThreshold", "AA threshold", 0.1),
    ("maxRayDepth", "max ray depth", None),
    ("accumulation", "accumulation", 1),
    ("denoise", "denoise", "Off"),
    ("ambient", "ambient", None),
)
# The presets come from the manifest's structured `proceduralPresets` (review 2026-10-14,
# menger#81). They were parsed out of the `proceduralType` description with a regex, so
# rewording that sentence silently broke the F89 repair.


def procedural_names(manifest: dict) -> dict[int, str]:
    return {p["id"]: p["name"] for p in manifest.get("proceduralPresets", [])}


def colour_replacing_procedurals(manifest: dict) -> set[int]:
    return {p["id"] for p in manifest.get("proceduralPresets", []) if p.get("effect") == "replaces"}


DEFAULT_AXES = tuple("xyzwvuts")
_AXES_SENTENCE = re.compile(r"The axes are ((?:[a-z] )+[a-z])\b")


def axis_letters(manifest: dict) -> tuple[str, ...]:
    """The axis letters in order (x y z w v u t s), from the manifest's nD view convention;
    the default order if that sentence is not there."""
    for text in manifest.get("conventions", []):
        found = _AXES_SENTENCE.search(text) if isinstance(text, str) else None
        if found:
            return tuple(found.group(1).split())
    return DEFAULT_AXES


# A missing `scale` is all ones (the identity): every comparison below pads it with ones.
_SCALE_IDENTITY_TOLERANCE = 1e-9
# What a shown scale may differ from the scene's, per axis (a factor, not degrees).
_SHOWN_SCALE_TOLERANCE = 0.01


def is_scaled(scale: Optional[Sequence[float]]) -> bool:
    return any(abs(float(f) - 1.0) > _SCALE_IDENTITY_TOLERANCE for f in scale or ())


def _padded(scale: Optional[Sequence[float]], length: int) -> list[float]:
    """`scale` as floats, with ones for a missing scale or missing trailing axes."""
    given = [float(f) for f in scale or ()]
    return given + [1.0] * (length - len(given))


def scale_text(scale: Sequence[float], axes: Sequence[str] = DEFAULT_AXES) -> str:
    """"x 1, y 1, z 1, w 0.5": a factor per axis. The axis letters are padded with the default
    order, then numbers, so no factor is dropped."""
    letters = [*axes, *DEFAULT_AXES[len(axes):]]
    return ", ".join(
        f"{letters[i] if i < len(letters) else i + 1} {_num(float(f))}"
        for i, f in enumerate(scale)
    )


def _is_close(a: object, b: object, tolerance: float) -> bool:
    return abs(float(a) - float(b)) <= tolerance  # type: ignore[arg-type]


def _is_preset(preset: dict, material: dict, colour: Sequence[float]) -> bool:
    """The preset's non-colour values are the material's; a metal's colour must match too."""
    return all(
        _is_close(preset.get(k, 0), material.get(k, 0), _PRESET_TOLERANCE) for k in _MATERIAL_KEYS
    ) and _metal_colour_matches(preset, colour)


def _metal_colour_matches(preset: dict, colour: Sequence[float]) -> bool:
    if float(preset.get("metallic", 0)) < _METALLIC_PRESET:
        return True
    preset_colour = preset.get("color") or []
    return len(preset_colour) >= len(colour[_RGB]) and all(
        _is_close(p, c, _PRESET_COLOUR_TOLERANCE)
        for p, c in zip(preset_colour[_RGB], colour[_RGB])
    )


def material_name(material: Optional[dict], manifest: dict) -> str:
    """The preset whose non-colour values the material has (a tinted Glass is still Glass) and,
    for a metal, whose colour it has too, else "custom"; plus its colour, alpha and emission."""
    if material is None:
        return "none"
    colour = material.get("color") or [1, 1, 1, 1]
    preset = next(
        (m["name"] for m in manifest.get("materials", []) if _is_preset(m, material, colour)),
        "custom material",
    )
    text = f"{preset}, colour {_fmt(colour[:3])}, alpha {_num(colour[3])}"
    if float(material.get("emission", 0)) > 0:
        text += f", emission {_num(material['emission'])}"
    return text


# --- summaries and change lines -------------------------------------------------------------


def _summary(values: list[object]) -> str:
    """One value over all checked times: constant, or "animated from A to B" (with the peak
    when it is neither end)."""
    if all(v == values[0] for v in values):
        return _fmt(values[0])
    first, last = values[0], values[-1]
    if all(isinstance(v, (int, float)) for v in values):
        peak = max(values)  # type: ignore[type-var]
        low = min(values)  # type: ignore[type-var]
        if peak not in (first, last):
            return f"animated {_fmt(first)} -> peak {_fmt(peak)} -> {_fmt(last)}"
        if low not in (first, last):
            return f"animated {_fmt(first)} -> low {_fmt(low)} -> {_fmt(last)}"
    return f"animated from {_fmt(first)} to {_fmt(last)}"


def _same(a: object, b: object) -> bool:
    """Equal values; floats within the precision a 32-bit float keeps."""
    if isinstance(a, float) or isinstance(b, float):
        return (isinstance(a, (int, float)) and isinstance(b, (int, float))
                and not isinstance(a, bool) and not isinstance(b, bool)
                and math.isclose(a, b, rel_tol=1e-6))
    return a == b


def _ambient(value: object) -> str:
    """`{kind, samples, radius}` -> "constant", "occlusion, 8 samples, radius 2.5"; a null radius
    is unlimited."""
    if not isinstance(value, dict):
        return _fmt(value)
    if value.get("kind") != "occlusion":
        return str(value.get("kind"))
    radius = value.get("radius")
    return (f"occlusion, {_fmt(value.get('samples'))} samples, "
            + ("unlimited radius" if radius is None else f"radius {_fmt(radius)}"))


def _render_settings(value: object) -> Optional[str]:
    """A snapshot's `render` object -> its non-default fields only, None when all are default
    (or the scene sets no render settings)."""
    if not isinstance(value, dict):
        return None
    differences = [
        f"{label} {_ambient(actual) if key == 'ambient' else _fmt(actual)}"
        for key, label, default in _RENDER_SETTINGS
        if not _same(actual := value.get(key, default), default)
    ]
    return ", ".join(differences) or None


def _caustics(value: object) -> Optional[str]:
    """A snapshot's `caustics` object -> one line with every field (the model changes any of
    them: the intensity makes caustics "stronger"); None when the scene sets no caustics."""
    if not isinstance(value, dict):
        return None
    radius = value.get("initialRadius")
    return (
        f"{'on' if value.get('enabled') else 'off'}, "
        f"{_fmt(value.get('photonsPerIteration'))} photons x "
        f"{_fmt(value.get('iterations'))} iterations, "
        + ("automatic initial radius" if radius is None else f"initial radius {_fmt(radius)}")
        + f", radius reduction {_fmt(value.get('radiusReduction'))}"
        f", intensity {_fmt(value.get('intensity'))}"
    )


def _kind(o: dict) -> str:
    """The DSL name the scene wrote (`Sponge`); the renderer's (`sponge`) for snapshots
    from a validator image older than result schema 1.2.0 (review 2026-10-14, menger#92)."""
    return str(o.get("dslType") or o["objectType"])


def _labels(objects: list[dict]) -> list[str]:
    counts: dict[str, int] = {}
    for o in objects:
        counts[_kind(o)] = counts.get(_kind(o), 0) + 1
    seen: dict[str, int] = {}
    labels = []
    for o in objects:
        kind = _kind(o)
        seen[kind] = seen.get(kind, 0) + 1
        labels.append(kind if counts[kind] == 1 else f"{kind} #{seen[kind]}")
    return labels


def _scale_lengths(*scenes: Sequence[dict]) -> dict[str, int]:
    """Per object label, the number of `scale` factors where the object is scaled in any
    snapshot of any scene: those objects get a scale value everywhere (ones where it is
    missing), so a scale added or dropped between turns is a change, not an absence."""
    lengths: dict[str, int] = {}
    for snapshots in scenes:
        for snap in snapshots:
            objects = snap.get("objects") or []
            for label, o in zip(_labels(objects), objects):
                if is_scaled(o.get("scale")):
                    lengths[label] = max(lengths.get(label, 0), len(o["scale"]))
    return lengths


def _object_fields(
    o: dict, manifest: dict, axes: Sequence[str], scale_length: int
) -> dict[str, object]:
    names = procedural_names(manifest)
    proc = int(o.get("proceduralType", 0))
    fields: dict[str, object] = {
        # The renderer's name carries the subtype of a DSL type with more than one (a `Sponge`
        # is `sponge` for `Mesh`, `sponge-recursive-ias` for `RecursiveIAS`): shown so a subtype change
        # is reported, now that the label is the DSL name.
        "subtype": o.get("objectType") if o.get("dslType") else None,
        "position": o.get("pos"),
        "size": o.get("size"),
        "level": o.get("level"),
        "rotation": o.get("rotation"),
        "colour": o.get("color"),
        "material": material_name(o.get("material"), manifest),
        "procedural": "none" if proc == 0 else f"{proc} {names.get(proc, '?')}",
        "edge tubes": o.get("edgeRadius"),
        "edge material": (
            material_name(o.get("edgeMaterial"), manifest) if o.get("edgeMaterial") else None
        ),
    }
    if proc:
        fields["procedural scale"] = o.get("proceduralScale")
    if scale_length:
        fields["scale"] = scale_text(_padded(o.get("scale"), scale_length), axes)
    projection = o.get("projection")
    if projection:
        for key in ("eyeW", "screenW", "rotXW", "rotYW", "rotZW"):
            fields[f"4D {key}"] = projection.get(key)
    return {k: v for k, v in fields.items() if v is not None}


def summarise(
    snapshots: list[dict], manifest: dict, scale_lengths: Optional[dict[str, int]] = None
) -> dict[tuple[str, str], str]:
    """Every value of a scene, keyed (subject, field) -- subject "scene", "camera", an object
    label ("Sponge", "Icositetrachoron #2"), a plane ("plane #2") or a light ("Directional light") -- summarised over
    its checked times. Objects are matched by type and order between scenes. `scale_lengths`
    (`_scale_lengths` over both scenes of a comparison) makes a scale of one scene show as all
    ones in the other."""
    if not snapshots:
        return {}
    axes = axis_letters(manifest)
    if scale_lengths is None:
        scale_lengths = _scale_lengths(snapshots)
    result: dict[tuple[str, str], list[object]] = {}

    def put(subject: str, name: str, value: object) -> None:
        result.setdefault((subject, name), []).append(value)

    for snap in snapshots:
        camera = snap.get("camera") or {}
        put("camera", "position", camera.get("position"))
        put("camera", "looks at", camera.get("lookAt"))
        put("scene", "background", snap.get("background"))
        put("scene", "caustics", _caustics(snap.get("caustics")))
        render_settings = _render_settings(snap.get("render"))
        if render_settings is not None:
            put("scene", "render settings", render_settings)
        objects = snap.get("objects") or []
        for label, o in zip(_labels(objects), objects):
            for name, value in _object_fields(
                o, manifest, axes, scale_lengths.get(label, 0)
            ).items():
                put(label, name, value)
        # Planes (result schema 1.2.0, menger#92): a plane change used to be missing from the
        # change list, and the readback guessed.
        planes = snap.get("planes") or []
        for i, plane in enumerate(planes, 1):
            subject = "plane" + (f" #{i}" if len(planes) > 1 else "")
            put(subject, "position", f"{plane.get('axis')} = {_fmt(plane.get('value'))}")
            put(subject, "colour", plane.get("color"))
            put(subject, "checker colour", plane.get("checkerColor"))
            if plane.get("material"):
                put(subject, "material", material_name(plane.get("material"), manifest))
        lights = snap.get("lights") or []
        for i, light in enumerate(lights, 1):
            subject = f"{light.get('kind', 'light')} light" + (f" #{i}" if len(lights) > 1 else "")
            for name in ("direction", "position", "intensity", "color"):
                if light.get(name) is not None:
                    put(subject, name, light.get(name))
    summaries = {k: _summary(v) for k, v in result.items() if any(x is not None for x in v)}
    duration = snapshots[-1].get("t", 0)
    if duration:
        summaries[("scene", "duration")] = f"{_num(duration)} s"
    return summaries


def _key_text(key: tuple[str, str]) -> str:
    subject, name = key
    return name if subject == "scene" else f"{subject} {name}"


def _summaries(
    before: list[dict], after: list[dict], manifest: dict
) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], str]]:
    lengths = _scale_lengths(before, after)
    return summarise(before, manifest, lengths), summarise(after, manifest, lengths)


def snapshot_changes(before: list[dict], after: list[dict], manifest: dict) -> list[str]:
    """What changed between two turns' evaluated scenes, with values: "<what>: old -> new",
    "added <object> (...)", "removed <object>". Empty means no evaluated value changed."""
    old, new = _summaries(before, after, manifest)
    old_subjects = {s for s, _ in old}
    new_subjects = {s for s, _ in new}
    added, gone = new_subjects - old_subjects, old_subjects - new_subjects
    changes = []
    for subject in sorted(added):
        parts = [
            f"{name} {value}"
            for (s, name), value in new.items()
            if s == subject and name in ("position", "size", "level", "material")
        ]
        changes.append(f"added {subject} ({', '.join(parts)})")
    changes += [f"removed {subject}" for subject in sorted(gone)]
    for key in sorted(set(old) | set(new)):
        if key[0] in added or key[0] in gone:
            continue
        if old.get(key) != new.get(key):
            changes.append(f"{_key_text(key)}: {old.get(key, 'none')} -> {new.get(key, 'none')}")
    return changes


def _change_kind(key: tuple[str, str]) -> Optional[str]:
    """`core.scene_facts._ASKED_FOR`'s kind a changed value belongs to, if it is one the user
    should hear about when the request did not ask for it."""
    subject, name = key
    if subject == "camera":
        return "camera"
    if name == "position":
        return "pos"
    if name in ("material", "colour"):
        return "material"
    if name.startswith("4D "):
        return "projection"
    if name == "scale":
        return "scale"
    return None


def unrequested_changes(
    before: list[dict], after: list[dict], prompt: str, manifest: dict
) -> list[str]:
    """F8/F39 with values (session 4, F90): a moved object or camera, a changed material or 4D
    projection the request did not ask for. A refactor that keeps the values (8a: a projection
    moved into a local val) is no change, so it is not reported."""
    from core.scene_facts import _asked_for  # same package; the keyword lists live there

    old, new = _summaries(before, after, manifest)
    warnings = []
    for key in sorted(set(old) & set(new)):
        kind = _change_kind(key)
        if kind is not None and old[key] != new[key] and not _asked_for(kind, prompt):
            warnings.append(f"also changed {_key_text(key)}: {old[key]} -> {new[key]}")
    return warnings


# --- checks ---------------------------------------------------------------------------------


@dataclass
class CheckResult:
    """`findings` go back to the model like a lint finding (a repair round); `warnings` and
    `notes` are only shown."""

    findings: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


_PATTERN_WORDS = re.compile(
    r"\b(pattern|procedural|texture|grain|noise|marble|wood|xyz|rgb|colou?r(ed)? by)\b", re.I
)


# A glow request on an object whose colour a pattern replaces is a conflict the scene keeps
# (generation rule 21): composed with a NOT DONE line, not resolved by dropping the pattern.
_GLOW_WORDS = re.compile(r"\b(glow\w*|emissi\w*|emit\w*|shine|shining|light up)\b", re.I)


def procedural_override_findings(
    before: list[dict], after: list[dict], prompt: str, manifest: dict
) -> list[str]:
    """F89: a turn changed an object's material or colour but kept a non-zero procedural, which
    either imitates the old material (wood on aluminium) or replaces the new colour (green
    under xyz_rgb_local). Not for a replacing pattern under a glow request: that conflict is
    kept and marked NOT DONE (session 6, msa#51; `dropped_pattern_findings`)."""
    if not before or not after or _PATTERN_WORDS.search(prompt):
        return []
    replacing = colour_replacing_procedurals(manifest)
    glow = _GLOW_WORDS.search(prompt) is not None
    names = procedural_names(manifest)
    old_objects, new_objects = before[0].get("objects") or [], after[0].get("objects") or []
    findings = []
    for label, o_old, o_new in zip(_labels(new_objects), old_objects, new_objects):
        if o_old.get("objectType") != o_new.get("objectType"):
            continue
        proc = int(o_new.get("proceduralType", 0))
        if proc == 0 or int(o_old.get("proceduralType", 0)) != proc or (glow and proc in replacing):
            continue
        old_mat = material_name(o_old.get("material"), manifest)
        new_mat = material_name(o_new.get("material"), manifest)
        colour_changed = o_old.get("color") != o_new.get("color") or old_mat != new_mat
        if not colour_changed:
            continue
        effect = (
            "replaces the new colour, so it is never seen"
            if proc in replacing
            else "belongs to the look of the old material"
        )
        findings.append(
            f"{label}: the material/colour changed ({old_mat} -> {new_mat}) but proceduralType "
            f"{proc} ({names.get(proc, '?')}) stayed, and it {effect}; drop it (proceduralType = 0) "
            "unless the request asked for that pattern"
        )
    return findings


def dropped_pattern_findings(
    before: list[dict], after: list[dict], prompt: str, manifest: dict
) -> list[str]:
    """Session 6 (msa#51): "make the 24-cell glow orange" on an xyz_rgb_local 24-cell replaced
    the colouring with an orange material, reported only as a removed property. The glow
    conflicts with a pattern that replaces the colour; rule 21 keeps the pattern and marks the
    glow NOT DONE with a nearest."""
    if not before or not after or _PATTERN_WORDS.search(prompt) or not _GLOW_WORDS.search(prompt):
        return []
    replacing = colour_replacing_procedurals(manifest)
    names = procedural_names(manifest)
    old_objects, new_objects = before[0].get("objects") or [], after[0].get("objects") or []
    return [
        f"{label}: the request asks for a glow, and this turn dropped its proceduralType {proc} "
        f"({names.get(proc, '?')}), which the request did not ask to drop. Keep proceduralType "
        f"{proc}: it replaces the colour, so the glow colour conflicts with it. Compose the rest "
        "and mark the glow NOT DONE with that conflict and a nearest (an emissive shell around "
        "the object)"
        for label, o_old, o_new in zip(_labels(new_objects), old_objects, new_objects)
        if o_old.get("objectType") == o_new.get("objectType")
        and (proc := int(o_old.get("proceduralType", 0))) in replacing
        and int(o_new.get("proceduralType", 0)) == 0
    ]


_SAME_MATERIAL_WORDS = re.compile(r"\bsame\b[\w\s,]{0,20}\bmaterial\b", re.I)


def same_material_edge_findings(after: list[dict], prompt: str) -> list[str]:
    """Session 5 (F120, msa#53): "the same size and material as the sponge" copied the Film
    but never the sponge's edge tubes. A 4D object without edges next to one with them, after
    such a request, gets the edges named as missing."""
    if not after or not _SAME_MATERIAL_WORDS.search(prompt):
        return []
    objects = after[0].get("objects") or []
    four_d = [(label, o) for label, o in zip(_labels(objects), objects) if o.get("projection")]
    with_edges = [(label, o) for label, o in four_d if o.get("edgeRadius")]
    if not with_edges:
        return []
    source, edged = with_edges[0]
    return [
        f"{label}: the request asks for the same material as another object, but it has no edge "
        f"tubes while {source} has edgeRadius {edged['edgeRadius']:g}"
        + (" and an edge material" if edged.get("edgeMaterial") else "")
        + "; copy them, or say in the doc comment why not"
        for label, o in four_d
        if not o.get("edgeRadius")
    ]


PROJECTION_KEYS = ("rotXW", "rotYW", "rotZW", "eyeW")
_ROTATION_KEYS = PROJECTION_KEYS[:3]


def _snapshot_t(snapshot: dict) -> float:
    return float(snapshot.get("t") or 0.0)


def _carries_view(o: dict) -> bool:
    """A 4D/nD view (`projection`), or a scale that a window shows and a kept scene must keep."""
    return isinstance(o.get("projection"), dict) or is_scaled(o.get("scale"))


def _scale_between(a: Optional[Sequence[float]], b: Optional[Sequence[float]], share: float) -> dict:
    """The interpolated `scale` of an object between two snapshots, as `{"scale": [...]}`, or
    `{}` when it is all ones in both. A different number of factors is a different object: the
    newer scale, not interpolated."""
    if not (is_scaled(a) or is_scaled(b)):
        return {}
    if a and b and len(a) != len(b):
        return {"scale": [float(f) for f in b]}
    length = len(a or b or ())
    start, end = _padded(a, length), _padded(b, length)
    return {"scale": [x + (y - x) * share for x, y in zip(start, end)]}


def projections_at(snapshots: Sequence[dict], t: float) -> tuple[list[tuple[str, dict]], bool]:
    """Per object that has a view or a scale, its DSL name and its 4D values at `t`
    (`PROJECTION_KEYS`, only for an object with a projection) plus its per-axis `scale` under
    "scale" (only when it is not all ones), and whether they are
    interpolated: the validator samples an animation 25 times, so the values come from the two
    snapshots around t (session 6 read the sample at t = 2 for a window paused at 2.16, 9.6
    degrees off; msa#49). Outside the sampled range, the end snapshot. `[]` without snapshots."""
    ordered = sorted(snapshots, key=_snapshot_t)
    if not ordered:
        return [], False
    a = ([s for s in ordered if _snapshot_t(s) <= t] or ordered[:1])[-1]
    b = ([s for s in ordered if _snapshot_t(s) >= t] or ordered[-1:])[0]
    span = _snapshot_t(b) - _snapshot_t(a)
    share = (t - _snapshot_t(a)) / span if span > 0 else 0.0
    first, second = (s.get("objects") or [] for s in (a, b))
    if len(second) != len(first):
        second, share = first, 0.0

    def at_t(pa: dict, pb: dict, key: str) -> float:
        start = float(pa.get(key) or 0)
        return start + (float(pb.get(key) or 0) - start) * share

    def values(oa: dict, ob: dict) -> dict:
        pa, pb = oa.get("projection"), ob.get("projection")
        view = (
            {k: at_t(pa or {}, pb or {}, k) for k in PROJECTION_KEYS}
            if isinstance(pa, dict) or isinstance(pb, dict) else {}
        )
        return {**view, **_scale_between(oa.get("scale"), ob.get("scale"), share)}

    return [
        (str(oa.get("dslType") or oa.get("objectType")), values(oa, ob))
        for oa, ob in zip(first, second)
        if _carries_view(oa) or _carries_view(ob)
    ], share != 0.0


# "Keep them like that": the view the window shows, with no new rotation asked for (session 6
# follow-up, msa#49). "Keep it gold and spin it faster" is not one.
_KEEP_VIEW_WORDS = re.compile(
    r"\bkeep (them|it|this|that|these|the (view|rotation|angle|projection)s?)\b|"
    r"\blike (that|this)\b|\bas it is\b|\bwhat i see\b|\bthis angle\b", re.I
)
_NEW_ROTATION_WORDS = re.compile(r"\b(rotate|spin|turn|faster|slower|degrees?)\b|\d", re.I)
_SHOWN_TOLERANCE = 0.5


def asks_to_keep_view(prompt: str) -> bool:
    return bool(_KEEP_VIEW_WORDS.search(prompt)) and not _NEW_ROTATION_WORDS.search(prompt)


def _kept_scale_finding(
    name: str, t: float, want: Optional[Sequence[float]], got: Optional[Sequence[float]],
    axes: Sequence[str],
) -> list[str]:
    length = max(len(want or ()), len(got or ()))
    shown, actual = _padded(want, length), _padded(got, length)
    if all(abs(x - y) <= _SHOWN_SCALE_TOLERANCE for x, y in zip(shown, actual)):
        return []
    return [
        f"{name}: the window showed scale {scale_text(shown, axes)} at t = {_num(t)} s, but the "
        f"scene now gives {scale_text(actual, axes)} there; set `scale` to what the window showed "
        "(to the animated expression if it is animated, keeping its rate): an unset scale is "
        "all ones"
    ]


def kept_view_findings(
    t: float, shown: list[tuple[str, dict]], after: list[dict],
    axes: Sequence[str] = DEFAULT_AXES,
) -> list[str]:
    """After "keep them like that", the scene must give at the window's t what the window
    showed there. Session 6 follow-up (msa#49): the shown values became the animation's start
    (a 40 degree jump at the paused t), and then an unset rotYW, whose default is 10, dropped
    the window's +15. A shown `scale` is kept per axis, a missing one counting as all ones."""
    if not shown:
        return []
    remaining = list(projections_at(after, t)[0])

    def shift(key: str, want: float, got: float) -> float:
        diff = want - got
        return (diff + 180.0) % 360.0 - 180.0 if key in _ROTATION_KEYS else diff

    findings = []
    for name, values in shown:
        # Matched by name in order; an object the scene no longer gives a view or a scale
        # has no values at all (a dropped scale is all ones).
        at = next((i for i, (other, _) in enumerate(remaining) if other == name), None)
        got = remaining.pop(at)[1] if at is not None else {}
        findings += [
            f"{name}: the window showed {key} {_num(want)} at t = {_num(t)} s, but the scene now "
            f"gives {_num(got[key])} there; add {_num(round(shift(key, want, got[key]), 2))} to "
            f"{name}'s {key} (to the animated expression if it is animated, keeping its rate), "
            "and write an unset rotation explicitly: its default is not 0"
            for key, want in values.items()
            if key in PROJECTION_KEYS and key in got
            and abs(shift(key, want, got[key])) > _SHOWN_TOLERANCE
        ]
        if "scale" in values or "scale" in got:
            findings += _kept_scale_finding(name, t, values.get("scale"), got.get("scale"), axes)
    return findings


_FLIGHT_WORDS = re.compile(r"\b(fly|flies|flight|flying|through|travel|tunnel|follow)\b", re.I)
_LOOK_AHEAD_WORDS = re.compile(
    r"\b(look(s|ing)? (along|ahead|forward|where)|flight direction|facing forward)\b", re.I
)
_INSIDE_WORDS = re.compile(r"\b(through|inside|into|tunnel)\b", re.I)
# A step this many times larger than both its neighbours and than the path's median step is a
# jump, not a fast leg (8b 010: 0.46 units at 7.55 s against 0.03 around it).
JUMP_FACTOR = 3.0
# Look direction and direction of travel further apart than this (8b 004: 90 degrees).
LOOK_ANGLE_DEGREES = 60.0
# Neighbouring steps whose lengths differ by more than this factor: an abrupt speed change.
SPEED_FACTOR = 3.0
# Share of a "through" flight spent outside every object before it is worth a warning.
OUTSIDE_SHARE = 0.5
_MOVING = 1e-6


def _sub(a: list[float], b: list[float]) -> list[float]:
    return [x - y for x, y in zip(a, b)]


def _norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _angle(a: list[float], b: list[float]) -> float:
    na, nb = _norm(a), _norm(b)
    if na < _MOVING or nb < _MOVING:
        return 0.0
    cos = max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b)) / (na * nb)))
    return math.degrees(math.acos(cos))


def _spans(times: list[float]) -> str:
    """ "5-7.5 s, 10.5 s" from sorted sample times, merging neighbours."""
    if not times:
        return ""
    spans, start, prev = [], times[0], times[0]
    for t in times[1:]:
        if t - prev > 0.11:
            spans.append((start, prev))
            start = t
        prev = t
    spans.append((start, prev))
    return ", ".join(f"{_num(a)} s" if a == b else f"{_num(a)}-{_num(b)} s" for a, b in spans)


def _inside_any(p: list[float], objects: list[dict]) -> bool:
    for o in objects:
        half = float(o.get("size", 1)) / 2
        centre = o.get("pos") or [0, 0, 0]
        if all(abs(p[i] - centre[i]) <= half for i in range(3)):
            return True
    return False


def camera_path_check(camera_path: list[dict], snapshots: list[dict], prompt: str) -> CheckResult:
    """F102: jumps between the legs of a flight, a camera that looks away from where it moves,
    abrupt speed changes, and a "through" flight spent mostly outside."""
    result = CheckResult()
    points = [s.get("position") for s in camera_path]
    if len(points) < 3 or any(p is None for p in points):
        return result
    times = [float(s.get("t", 0)) for s in camera_path]
    steps = [_norm(_sub(points[i], points[i - 1])) for i in range(1, len(points))]
    moving = sorted(s for s in steps if s > _MOVING)
    if not moving:
        return result
    median = moving[len(moving) // 2]
    jumps = [
        times[i + 1]
        for i in range(1, len(steps) - 1)
        if steps[i] > JUMP_FACTOR * max(steps[i - 1], steps[i + 1], median)
    ]
    if jumps:
        result.findings.append(
            f"the camera jumps at t = {_spans(jumps)} (a leg does not start where the previous "
            "one ends): make each leg start at the previous leg's end point"
        )
    if _FLIGHT_WORDS.search(prompt):
        away = []
        for i in range(1, len(points) - 1):
            velocity = _sub(points[i + 1], points[i - 1])
            look = _sub(camera_path[i].get("lookAt") or points[i], points[i])
            if _norm(velocity) > _MOVING and _angle(velocity, look) > LOOK_ANGLE_DEGREES:
                away.append(times[i])
        if away:
            message = (
                f"the camera looks more than {_num(LOOK_ANGLE_DEGREES)} degrees away from its "
                f"direction of travel at t = {_spans(away)}"
            )
            if _LOOK_AHEAD_WORDS.search(prompt):
                result.findings.append(message + ": aim lookAt along the path's tangent")
            else:
                result.warnings.append(message)
        abrupt = [
            times[i + 1]
            for i in range(1, len(steps))
            if min(steps[i], steps[i - 1]) > _MOVING
            and max(steps[i], steps[i - 1]) > SPEED_FACTOR * min(steps[i], steps[i - 1])
            and times[i + 1] not in jumps
            and times[i] not in jumps
        ]
        if abrupt:
            result.warnings.append(f"the camera speed changes abruptly at t = {_spans(abrupt)}")
    if _INSIDE_WORDS.search(prompt) and snapshots:
        objects = snapshots[0].get("objects") or []
        outside = sum(1 for p in points if not _inside_any(p, objects))
        if objects and outside / len(points) > OUTSIDE_SHARE:
            result.warnings.append(
                f"the camera is outside the objects for {round(100 * outside / len(points))}% "
                "of the flight"
            )
    return result


_SIZE_WORDS = re.compile(
    r"\b(size|big|bigger|small|smaller|large|larger|tiny|huge|scale|scaled|units?)\b", re.I
)
_EDGE_COLOUR_WORDS = re.compile(
    r"\bedges?\b.{0,40}\b(gold|chrome|copper|colou?r|material|metal|glass|black|white|red|green|blue)\b|\b(gold|chrome|copper|colou?r(ed)?|black|white|red|green|blue)\b.{0,20}\bedges?\b",
    re.I,
)
_DEFAULT_SIZE = 1.0


def unasked_choice_notes(
    before: list[dict], after: list[dict], prompt: str, manifest: dict
) -> list[str]:
    """F93: values the agent chose for a new object that the request did not name -- shown, so
    the user can say otherwise (session 4: a size-2.5 sponge, copper edges, a glass 24-cell)."""
    if not after:
        return []
    old_labels = set(_labels(before[0].get("objects") or [])) if before else set()
    objects = after[0].get("objects") or []
    material_words = {m["name"].lower() for m in manifest.get("materials", [])}
    prompt_words = set(re.findall(r"[a-z]+", prompt.lower()))
    notes = []
    for label, o in zip(_labels(objects), objects):
        if label in old_labels:
            continue
        chosen = []
        size = float(o.get("size", _DEFAULT_SIZE))
        if abs(size - _DEFAULT_SIZE) > _PRESET_TOLERANCE and not _SIZE_WORDS.search(prompt):
            chosen.append(f"size {_num(size)} (default 1)")
        if (
            o.get("material")
            and not (prompt_words & material_words)
            and "material" not in prompt_words
        ):
            chosen.append(material_name(o.get("material"), manifest).split(",")[0])
        if o.get("edgeMaterial") and not _EDGE_COLOUR_WORDS.search(prompt):
            chosen.append(material_name(o.get("edgeMaterial"), manifest).split(",")[0] + " edges")
        if chosen:
            notes.append(
                f"chose for the {label}, unasked: {', '.join(chosen)} -- say if you want otherwise"
            )
    return notes


def check_turn(
    before: list[dict], after: list[dict], camera_path: list[dict], prompt: str, manifest: dict
) -> CheckResult:
    """All snapshot checks of one turn."""
    result = camera_path_check(camera_path, after, prompt)
    result.findings = (
        procedural_override_findings(before, after, prompt, manifest)
        + dropped_pattern_findings(before, after, prompt, manifest)
        + same_material_edge_findings(after, prompt)
        + result.findings
    )
    result.notes = unasked_choice_notes(before, after, prompt, manifest)
    return result
