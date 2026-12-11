"""core/snapshot_facts.py against real validator snapshots of usability session 4's scenes
(tests/fixtures/snapshots/*.json, produced by menger's SceneValidator, result schema 2.0.0,
with each `render` text replaced by the object result schema 3.0.0 writes for it (the text was
the same in all of them: transparent shadows On, every other field at its default; menger#66);
re-recorded 2026-11-28 for menger#202 from the session's scenes in the 4.0.0 names, 8a-006
in place of 8a-005, whose edge-tubed level-3 tesseract sponge the validator now refuses)."""

from __future__ import annotations

import json
from pathlib import Path

from core.snapshot_facts import (
    camera_path_check,
    check_turn,
    material_name,
    snapshot_changes,
    summarise,
    unrequested_changes,
)

_FIXTURES = Path(__file__).parent / "fixtures" / "snapshots"
_MANIFEST = json.loads(
    (Path(__file__).resolve().parent.parent / "reference" / "dsl-manifest.json").read_text()
)


def _load(name: str) -> dict:
    return json.loads((_FIXTURES / f"{name}.json").read_text())


def test_task_2_reports_exactly_the_duration_and_level_floor():
    # Session 4 Task 2 "slower, and start it already at level 1": the readback said "Nothing
    # the facts cover changed".
    changes = snapshot_changes(
        _load("task2-001")["snapshots"], _load("task2-002")["snapshots"], _MANIFEST
    )

    assert changes == [
        "TesseractSponge level: animated from 0.5 to 2 -> animated from 1 to 2",
        "duration: 10 s -> 20 s",
    ]


def test_a_material_change_is_reported_with_preset_names_and_values():
    changes = snapshot_changes(
        _load("t4-015")["snapshots"], _load("t4-016")["snapshots"], _MANIFEST
    )

    assert (
        "Icositetrachoron material: Glass, colour (1, 1, 1), alpha 0.02 -> "
        "Glass, colour (1, 0.45, 0), alpha 0.5, emission 0.35"
    ) in changes


def test_an_added_object_is_one_line_with_its_main_values():
    changes = snapshot_changes(
        _load("8a-004")["snapshots"], _load("8a-006")["snapshots"], _MANIFEST
    )

    assert changes[0] == (
        "added TesseractSponge (position (0, 0, 0), size 4, "
        "level animated 0 -> peak 3 -> 0, material Glass, colour (1, 1, 1), alpha 0.02)"
    )


def test_identical_snapshots_have_no_changes():
    snapshots = _load("8b-010")["snapshots"]

    assert snapshot_changes(snapshots, snapshots, _MANIFEST) == []


def _render(**changes):
    """A snapshot's `render` object (validator result 3.0.0): the DSL defaults, with `changes`."""
    return {"transparentShadows": "Auto", "antialiasing": False, "aaMaxDepth": 2,
            "aaThreshold": 0.1, "maxRayDepth": None, "accumulation": 1, "denoise": "Off",
            "ambient": None, **changes}


def test_summarise_reports_only_non_default_render_settings():
    from core.snapshot_facts import summarise

    snapshot = [{"t": 0, "render": _render(antialiasing=True, aaMaxDepth=3, accumulation=4)}]

    assert summarise(snapshot, _MANIFEST)[("scene", "render settings")] == (
        "antialiasing true, AA depth 3, accumulation 4"
    )


def test_summarise_reports_transparent_shadows_off_as_non_default():
    # menger 6b753e63: transparentShadows is Auto by default, so an explicit false is a choice.
    from core.snapshot_facts import summarise

    snapshot = [{"t": 0, "render": _render(transparentShadows="Off")}]

    assert summarise(snapshot, _MANIFEST)[("scene", "render settings")] == (
        "transparent shadows Off"
    )


def test_summarise_reports_a_non_default_ambient():
    # menger 2fe49a71: shadows are gone from RenderSettings; ambient (dff2a148) is its last field.
    from core.snapshot_facts import summarise

    ambient = {"kind": "constant", "samples": None, "radius": None}
    snapshot = [{"t": 0, "render": _render(ambient=ambient)}]

    assert summarise(snapshot, _MANIFEST)[("scene", "render settings")] == "ambient constant"


def test_summarise_reports_an_occlusion_ambient_with_its_samples_and_radius():
    from core.snapshot_facts import summarise

    limited = {"kind": "occlusion", "samples": 8, "radius": 2.5}
    unlimited = {"kind": "occlusion", "samples": 16, "radius": None}

    assert summarise([{"t": 0, "render": _render(ambient=limited)}], _MANIFEST)[
        ("scene", "render settings")] == "ambient occlusion, 8 samples, radius 2.5"
    assert summarise([{"t": 0, "render": _render(ambient=unlimited)}], _MANIFEST)[
        ("scene", "render settings")] == "ambient occlusion, 16 samples, unlimited radius"


def test_summarise_reports_the_caustics_field_by_field():
    from core.snapshot_facts import summarise

    caustics = {"enabled": True, "photonsPerIteration": 500000, "iterations": 20,
                "initialRadius": 1.0, "radiusReduction": 0.8, "intensity": 2.5}
    automatic = dict(caustics, initialRadius=None, enabled=False)

    assert summarise([{"t": 0, "caustics": caustics}], _MANIFEST)[("scene", "caustics")] == (
        "on, 500000 photons x 20 iterations, initial radius 1, radius reduction 0.8, "
        "intensity 2.5"
    )
    assert summarise([{"t": 0, "caustics": automatic}], _MANIFEST)[("scene", "caustics")] == (
        "off, 500000 photons x 20 iterations, automatic initial radius, radius reduction 0.8, "
        "intensity 2.5"
    )


def test_a_caustics_intensity_change_is_a_change():
    # The brightness is the field the model changes for "make the caustics stronger" (menger#66).
    from core.snapshot_facts import summarise

    base = {"enabled": True, "photonsPerIteration": 1000, "iterations": 2,
            "initialRadius": None, "radiusReduction": 0.7, "intensity": 1.0}
    brighter = dict(base, intensity=3.0)

    assert summarise([{"t": 0, "caustics": base}], _MANIFEST) != summarise(
        [{"t": 0, "caustics": brighter}], _MANIFEST)


def test_a_render_field_the_snapshot_lacks_counts_as_its_default():
    # A same-major result may carry fewer keys than this agent knows: a missing key is no change.
    from core.snapshot_facts import summarise

    snapshot = [{"t": 0, "render": {"antialiasing": True}}]

    assert summarise(snapshot, _MANIFEST)[("scene", "render settings")] == "antialiasing true"
    assert ("scene", "render settings") not in summarise([{"t": 0, "render": {}}], _MANIFEST)


def test_summarise_omits_default_render_settings():
    from core.snapshot_facts import summarise

    snapshot = [{"t": 0, "render": _render()}]

    assert ("scene", "render settings") not in summarise(snapshot, _MANIFEST)


def test_a_kept_procedural_under_a_new_colour_is_a_finding():
    # Session 4, 4.9 (F89): the sponge turned green but kept xyz_rgb_local, which replaces the
    # colour. A colour request; a glow request is the conflict rule 21 keeps (session 6, msa#51).
    result = check_turn(
        _load("t4-015")["snapshots"],
        _load("t4-016")["snapshots"],
        [],
        "make the 24-cell orange and the sponge green",
        _MANIFEST,
    )

    assert len(result.findings) == 1
    assert "proceduralType 11 (xyz_rgb_local)" in result.findings[0]
    assert "replaces the new colour" in result.findings[0]


def test_a_glow_over_a_replacing_pattern_keeps_the_pattern():
    # Session 6 (msa#51): F89's "drop it" made the model resolve the glow-vs-xyz_rgb_local
    # conflict by dropping the colouring; rule 21 keeps it and marks the glow NOT DONE.
    before, after = _load("t4-015")["snapshots"], _load("t4-016")["snapshots"]
    prompt = "make the 24-cell glow orange and the sponge glow green"

    assert check_turn(before, after, [], prompt, _MANIFEST).findings == []

    dropped = [dict(s, objects=[dict(o, proceduralType=0) for o in s["objects"]]) for s in after]
    findings = check_turn(before, dropped, [], prompt, _MANIFEST).findings
    assert len(findings) == 1
    assert "dropped its proceduralType 11 (xyz_rgb_local)" in findings[0]
    assert "NOT DONE" in findings[0]
    assert check_turn(before, dropped, [], "make it green", _MANIFEST).findings == []


def test_no_procedural_finding_when_the_request_asks_for_the_pattern():
    result = check_turn(
        _load("t4-015")["snapshots"],
        _load("t4-016")["snapshots"],
        [],
        "make it green but keep the xyz colouring",
        _MANIFEST,
    )

    assert result.findings == []


def test_camera_jumps_between_legs_are_findings():
    # Session 4, 8b turn 10: the legs did not join at 7.5 s and 10.5 s.
    data = _load("8b-010")
    result = camera_path_check(data["cameraPath"], data["snapshots"], "fly through the tunnel")

    assert any("jumps at t = 7.55 s, 10.55 s" in f for f in result.findings)


def test_looking_away_from_the_motion_is_a_finding_when_asked_to_look_ahead():
    # Session 4, 8b turn 3: the look direction was 90 degrees off during the turn.
    data = _load("8b-003")
    result = camera_path_check(
        data["cameraPath"], data["snapshots"], "fly the turn; look along the flight direction"
    )

    assert any("4.8-6.4 s" in f and "tangent" in f for f in result.findings)


def test_looking_away_is_only_a_warning_without_a_look_ahead_request():
    data = _load("8b-003")
    result = camera_path_check(data["cameraPath"], data["snapshots"], "fly through the tunnel")

    assert not any("degrees away" in f for f in result.findings)
    assert any("degrees away" in w for w in result.warnings)


def test_a_correct_flight_has_no_camera_findings():
    # Session 4, 8b turn 4 fixed the look direction (constant speed, no jumps).
    data = _load("8b-004")
    result = camera_path_check(
        data["cameraPath"], data["snapshots"], "fly through; look along the flight direction"
    )

    assert result.findings == []


def test_an_orbit_is_not_checked_like_a_flight():
    data = _load("task2-001")

    assert camera_path_check(data["cameraPath"], data["snapshots"], "slower").findings == []


def test_a_refactor_that_keeps_the_values_is_no_unrequested_change():
    # Session 4, 8a turn 5: moving the projection into a local val gave "also changed the
    # Tesseract's 4D projection to projection".
    snapshots = _load("8a-004")["snapshots"]

    assert unrequested_changes(snapshots, snapshots, "add a sponge", _MANIFEST) == []


def test_an_unasked_camera_move_is_reported_with_values():
    warnings = unrequested_changes(
        _load("8b-004")["snapshots"], _load("8b-010")["snapshots"], "make it 12 s long", _MANIFEST
    )

    assert any(w.startswith("also changed camera position:") for w in warnings)


def test_material_name_ignores_tint_and_emission():
    glass = next(m for m in _MANIFEST["materials"] if m["name"] == "Glass")
    tinted = {**glass, "color": [0.8, 0.06, 0.12, 0.05], "emission": 0.35}

    assert material_name(tinted, _MANIFEST) == (
        "Glass, colour (0.8, 0.06, 0.12), alpha 0.05, emission 0.35"
    )


def test_a_metal_of_another_colour_is_not_named_gold():
    # Seen in the nightly recorded eval (menger#78): every metal shares Gold's non-colour values,
    # so Material.metal(Color(0.75f, 0.76f, 0.78f)) was called "Gold" (menger-scene-agent#66).
    gold = next(m for m in _MANIFEST["materials"] if m["name"] == "Gold")
    silvery = {**gold, "color": [0.75, 0.76, 0.78, 1.0]}

    assert material_name(silvery, _MANIFEST) == (
        "custom material, colour (0.75, 0.76, 0.78), alpha 1"
    )


def test_the_real_gold_colour_is_named_gold():
    gold = next(m for m in _MANIFEST["materials"] if m["name"] == "Gold")

    assert material_name(gold, _MANIFEST) == "Gold, colour (1, 0.84, 0), alpha 1"


def test_the_colour_tolerance_is_inclusive_and_per_component():
    gold = next(m for m in _MANIFEST["materials"] if m["name"] == "Gold")
    r, g, b, a = gold["color"]
    inside = {**gold, "color": [r - 0.0199, g + 0.0199, b + 0.0199, a]}
    outside = {**gold, "color": [r, g - 0.0201, b, a]}

    assert material_name(inside, _MANIFEST).startswith("Gold, ")
    assert material_name(outside, _MANIFEST).startswith("custom material, ")


def test_a_snapshot_material_without_colour_is_white_and_so_no_metal_preset():
    gold = next(m for m in _MANIFEST["materials"] if m["name"] == "Gold")
    colourless = {k: v for k, v in gold.items() if k != "color"}

    assert material_name(colourless, _MANIFEST) == "custom material, colour (1, 1, 1), alpha 1"


def test_a_manifest_preset_without_colour_is_never_a_metal_match():
    # A 4.1 manifest is refused on load; were one to get here, a metal must not be named from
    # non-colour values alone (that is the bug of msa#66).
    gold = next(m for m in _MANIFEST["materials"] if m["name"] == "Gold")
    old_manifest = {"materials": [{k: v for k, v in gold.items() if k != "color"}]}

    assert material_name(gold, old_manifest).startswith("custom material, ")


def test_a_metal_preset_is_found_by_its_colour_among_the_metals():
    copper = next(m for m in _MANIFEST["materials"] if m["name"] == "Copper")

    assert material_name(copper, _MANIFEST).startswith("Copper, colour ")


def test_unasked_size_and_edge_choices_are_noted():
    after = [
        {
            "objects": [
                {
                    "objectType": "sponge",
                    "pos": [0, 0, 0],
                    "size": 2.5,
                    "proceduralType": 0,
                    # The preset itself, colour included: a metal is Copper only in Copper's
                    # colour (msa#66); the hand-picked (1, 0.5, 0.2) was never Copper's.
                    "edgeMaterial": next(
                        m for m in _MANIFEST["materials"] if m["name"] == "Copper"
                    ),
                }
            ]
        }
    ]

    result = check_turn([], after, [], "a menger sponge level 2", _MANIFEST)

    assert result.notes == [
        "chose for the sponge, unasked: size 2.5 (default 1), Copper edges -- "
        "say if you want otherwise"
    ]


# --- Result schema 1.2.0 (review 2026-10-14, menger#92): DSL names and planes ---------------


def _snap(objects: list[dict], planes: list[dict]) -> list[dict]:
    return [
        {
            "t": 0,
            "camera": {"position": [0, 0, 5], "lookAt": [0, 0, 0]},
            "objects": objects,
            "lights": [],
            "planes": planes,
        }
    ]


_SPONGE = {
    "objectType": "sponge",
    "dslType": "Sponge",
    "pos": [0, 0, 0],
    "size": 1,
    "level": 2,
    "proceduralType": 0,
}
_FLOOR = {
    "axis": "Y",
    "positive": True,
    "value": -1,
    "color": [0.5, 0.5, 0.5, 1],
    "checkerColor": None,
    "material": None,
}


def test_a_plane_change_is_reported():
    # The Tier 2 live run: a plane made blue was missing from Changed:, and the readback
    # claimed it "was already blue".
    blue = dict(_FLOOR, color=[0.2, 0.4, 0.9, 1])
    changes = snapshot_changes(_snap([_SPONGE], [_FLOOR]), _snap([_SPONGE], [blue]), _MANIFEST)
    assert changes == ["plane colour: (0.5, 0.5, 0.5, 1) -> (0.2, 0.4, 0.9, 1)"]


def test_an_object_without_a_dsl_name_is_named_by_its_object_type():
    # A snapshot from an image older than result schema 1.2.0 (what the fixtures were before
    # 2026-11-28).
    older = {k: v for k, v in _SPONGE.items() if k != "dslType"}
    changes = snapshot_changes(_snap([older], []), _snap([dict(older, level=3)], []), _MANIFEST)
    assert changes == ["sponge level: 2 -> 3"]


def test_objects_are_named_as_the_dsl_names_them_and_a_subtype_change_still_shows():
    recursive = dict(_SPONGE, objectType="sponge-recursive-ias")
    changes = snapshot_changes(_snap([_SPONGE], []), _snap([recursive], []), _MANIFEST)
    assert changes == ["Sponge subtype: sponge -> sponge-recursive-ias"]


_TESSERACT = {"objectType": "tesseract", "dslType": "Tesseract", "pos": [0, 0, 0], "size": 1}


def test_a_scaled_object_has_a_per_axis_scale_fact_with_the_manifests_axis_letters():
    # menger manifest 3.0.0 / result 2.0.0: the object's `scale` replaces `projection.wScale`.
    scaled = dict(_TESSERACT, scale=[1, 1, 1, 0.5])
    hexeract = dict(_TESSERACT, dslType="Hypercube", scale=[1, 1, 1, 1, 0.25, 1])

    assert summarise(_snap([scaled], []), _MANIFEST)[("Tesseract", "scale")] == "x 1, y 1, z 1, w 0.5"
    assert (summarise(_snap([hexeract], []), _MANIFEST)[("Hypercube", "scale")]
            == "x 1, y 1, z 1, w 1, v 0.25, u 1")
    # A scene without a scale is all ones, so the change reads "1 -> 0.5", never "none".
    assert snapshot_changes(_snap([_TESSERACT], []), _snap([scaled], []), _MANIFEST) == [
        "Tesseract scale: x 1, y 1, z 1, w 1 -> x 1, y 1, z 1, w 0.5"]


def test_an_unscaled_object_has_no_scale_fact():
    all_ones = dict(_TESSERACT, scale=[1, 1, 1, 1])

    assert ("Tesseract", "scale") not in summarise(_snap([_TESSERACT], []), _MANIFEST)
    assert ("Tesseract", "scale") not in summarise(_snap([all_ones], []), _MANIFEST)
    assert snapshot_changes(_snap([_TESSERACT], []), _snap([all_ones], []), _MANIFEST) == []


def test_the_axis_letters_come_from_the_manifest_with_a_fallback():
    from core.snapshot_facts import axis_letters

    assert axis_letters(_MANIFEST) == tuple("xyzwvuts")
    assert axis_letters({"conventions": ["The axes are a b c d e."]}) == tuple("abcde")
    assert axis_letters({}) == tuple("xyzwvuts")


def test_scale_is_its_own_kind_of_change_a_rotation_request_does_not_cover():
    before = _snap([dict(_TESSERACT, scale=[1, 1, 1, 0.25])], [])
    after = _snap([dict(_TESSERACT, scale=[1, 1, 1, 0.5])], [])
    reported = ["also changed Tesseract scale: x 1, y 1, z 1, w 0.25 -> x 1, y 1, z 1, w 0.5"]

    assert unrequested_changes(before, after, "make it blue", _MANIFEST) == reported
    assert unrequested_changes(before, after, "rotate it a little", _MANIFEST) == reported
    for request in ("extrude it", "flatten the tesseract", "stretch it along w",
                    "scale it down", "fold it into a cube", "let it collapse"):
        assert unrequested_changes(before, after, request, _MANIFEST) == [], request


def test_a_scale_added_or_dropped_is_an_unrequested_change_against_all_ones():
    unscaled = _snap([_TESSERACT], [])
    scaled = _snap([dict(_TESSERACT, scale=[1, 1, 1, 0.5])], [])

    assert unrequested_changes(unscaled, scaled, "make it blue", _MANIFEST) == [
        "also changed Tesseract scale: x 1, y 1, z 1, w 1 -> x 1, y 1, z 1, w 0.5"]
    assert unrequested_changes(scaled, unscaled, "make it blue", _MANIFEST) == [
        "also changed Tesseract scale: x 1, y 1, z 1, w 0.5 -> x 1, y 1, z 1, w 1"]
    assert unrequested_changes(scaled, unscaled, "extrude it", _MANIFEST) == []


def test_an_animated_scale_keeps_its_all_ones_end_in_the_summary():
    def at(t, scale):
        return {"t": t, "objects": [dict(_TESSERACT, scale=scale)], "planes": []}

    summary = summarise([at(0, [1, 1, 1, 0]), at(1, [1, 1, 1, 1])], _MANIFEST)

    assert summary[("Tesseract", "scale")] == (
        "animated from x 1, y 1, z 1, w 0 to x 1, y 1, z 1, w 1")


def test_the_axis_letters_skip_a_convention_that_is_not_text():
    from core.snapshot_facts import axis_letters

    manifest = {"conventions": [None, {"a": 1}, "The axes are p q r s."]}

    assert axis_letters(manifest) == tuple("pqrs")


def test_a_scale_text_never_drops_a_factor():
    from core.snapshot_facts import scale_text

    assert scale_text([1, 2, 3], ("a",)) == "a 1, y 2, z 3"
    assert scale_text([1] * 10).endswith("s 1, 9 1, 10 1")


def test_same_material_between_4d_objects_names_missing_edge_tubes():
    # Session 5 (F120, msa#53): the 24-cell got the sponge's Film but not its edge tubes.
    from core.snapshot_facts import same_material_edge_findings

    projection = {"eyeW": 3, "screenW": 1.5, "rotXW": 0, "rotYW": 10, "rotZW": 0}
    after = [{"t": 0, "objects": [
        {"objectType": "tesseract-sponge", "dslType": "TesseractSponge",
         "edgeRadius": 0.005, "edgeMaterial": None, "projection": projection},
        {"objectType": "sphere", "dslType": "Sphere", "edgeRadius": None, "projection": None},
        {"objectType": "24-cell", "dslType": "Icositetrachoron", "edgeRadius": None,
         "projection": projection},
    ]}]
    prompt = "make the 24-cell the same size and material as the sponge"

    findings = same_material_edge_findings(after, prompt)

    assert len(findings) == 1
    assert findings[0].startswith("Icositetrachoron: ") and "edgeRadius 0.005" in findings[0]
    assert same_material_edge_findings(after, "make the 24-cell bigger") == []


# --- "keep them like that": the scene still gives the shown 4D values at the window's t -----


def _rotation(t: float, rot_xw: float, rot_yw: float = 10.0) -> dict:
    projection = {"rotXW": rot_xw, "rotYW": rot_yw, "rotZW": 0, "eyeW": 3}
    return {"t": t, "objects": [{"dslType": "TesseractSponge", "projection": projection}]}


def test_keeping_the_view_finds_a_value_the_scene_no_longer_gives_at_the_windows_t():
    # Session 6 follow-up (msa#49), session 62661e2e: paused at t = 5.04, the window showed
    # rotXW 145.44 and rotYW 25 (the file's 181.44 and 10 plus -36 / +15). The kept scene shifted
    # rotXW correctly but left rotYW unset, whose default is 10.
    from core.snapshot_facts import kept_view_findings

    shown = [("TesseractSponge", {"rotXW": 145.44, "rotYW": 25.0, "rotZW": 0.0, "eyeW": 3.0})]
    kept = [_rotation(5.0, 144.0), _rotation(5.4167, 159.0)]

    findings = kept_view_findings(5.04, shown, kept)

    assert len(findings) == 1
    assert "rotYW 25 at t = 5.04 s, but the scene now gives 10" in findings[0]
    assert "add 15 to TesseractSponge's rotYW" in findings[0]
    # Session 155a99f8: the other way round, rotXW left unshifted by the window's -36.
    unshifted = [_rotation(4.5833, 165.0, 25.0), _rotation(5.0, 180.0, 25.0)]
    shown_e = [("TesseractSponge", {"rotXW": 132.48, "rotYW": 25.0, "rotZW": 0.0, "eyeW": 3.0})]
    assert "add -36 to TesseractSponge's rotXW" in kept_view_findings(4.68, shown_e, unshifted)[0]
    right = [_rotation(5.0, 144.0, 25.0), _rotation(5.4167, 159.0, 25.0)]
    assert kept_view_findings(5.04, shown, right) == []
    # A full turn later is the same view.
    assert kept_view_findings(5.04, shown, [_rotation(5.04, 505.44, 25.0)]) == []


def _scaled_at(t: float, scale, projection=None) -> dict:
    return {"t": t, "objects": [{"dslType": "Hypercube", "projection": projection, "scale": scale}]}


def test_keeping_the_view_checks_a_shown_scale_per_axis():
    from core.snapshot_facts import kept_view_findings

    shown = [("Hypercube", {"scale": [1.0, 1.0, 1.0, 1.0, 0.3]})]
    same = [_scaled_at(2.0, [1, 1, 1, 1, 0.3]), _scaled_at(3.0, [1, 1, 1, 1, 0.3])]
    nearly = [_scaled_at(2.0, [1, 1, 1, 1, 0.305])]
    changed = [_scaled_at(2.0, [1, 1, 1, 1, 0.8])]
    dropped = [_scaled_at(2.0, None)]

    assert kept_view_findings(2.0, shown, same) == []
    assert kept_view_findings(2.0, shown, nearly) == []
    (finding,) = kept_view_findings(2.0, shown, changed)
    assert "Hypercube: the window showed scale x 1, y 1, z 1, w 1, v 0.3 at t = 2 s" in finding
    assert "the scene now gives x 1, y 1, z 1, w 1, v 0.8 there" in finding
    (finding,) = kept_view_findings(2.0, shown, dropped)
    assert "the scene now gives x 1, y 1, z 1, w 1, v 1 there" in finding
    # The manifest's letters, and a scale the window did not show but the scene now has.
    unshown = [("Hypercube", {})]
    (finding,) = kept_view_findings(2.0, unshown, changed, axes=tuple("abcde"))
    assert "the window showed scale a 1, b 1, c 1, d 1, e 1 " in finding
    assert kept_view_findings(2.0, unshown, dropped) == []


def test_keeping_the_view_does_not_raise_on_a_scale_next_to_rotations():
    from core.snapshot_facts import kept_view_findings

    projection = {"rotXW": 0, "rotYW": 10, "rotZW": 0, "eyeW": 3}
    shown = [("Tesseract", {"rotXW": 0.0, "rotYW": 10.0, "rotZW": 0.0, "eyeW": 3.0,
                            "scale": [1.0, 1.0, 1.0, 0.5]})]
    after = [_scaled_at(1.0, [1, 1, 1, 0.5], projection)]
    after[0]["objects"][0]["dslType"] = "Tesseract"

    assert kept_view_findings(1.0, shown, after) == []


def test_a_scaled_object_without_a_projection_is_a_shown_view():
    from core.snapshot_facts import projections_at

    snapshots = [_scaled_at(0.0, [1, 1, 1, 1, 0.0]), _scaled_at(2.0, [1, 1, 1, 1, 1.0]),
                 {"t": 3.0, "objects": [{"dslType": "Hypercube", "projection": None}]}]

    values, interpolated = projections_at(snapshots, 1.0)

    assert values == [("Hypercube", {"scale": [1.0, 1.0, 1.0, 1.0, 0.5]})]
    assert interpolated
    # Identity at both ends of the sampled range: nothing to show.
    assert projections_at(snapshots[2:], 3.0) == ([], False)


def test_a_scale_of_another_length_is_the_newer_scale_not_an_interpolation():
    from core.snapshot_facts import projections_at

    snapshots = [_scaled_at(0.0, [1, 1, 1, 0.0]), _scaled_at(2.0, [1, 1, 1, 1, 0.5])]

    values, _ = projections_at(snapshots, 1.0)

    assert values == [("Hypercube", {"scale": [1.0, 1.0, 1.0, 1.0, 0.5]})]


def test_only_a_request_to_keep_the_view_is_checked_against_the_window():
    from core.snapshot_facts import asks_to_keep_view

    assert asks_to_keep_view("ok, keep them like that for further prompts")
    assert asks_to_keep_view("leave it as it is")
    assert not asks_to_keep_view("keep it gold and spin it faster")
    assert not asks_to_keep_view("rotate it 45 degrees about xy")
    assert not asks_to_keep_view("make it glass")
