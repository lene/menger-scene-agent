"""The `expect` keys that read the validator's evaluated scene (evals/snapshot_expect.py, msa#57).

Each passing scene is a model's real answer from the DeepSeek live run of 2026-12-11 that a
literal regex on its text rejected although it is right, with the validator's real result for it
(`menger-scene-validator:s38-w11`, tests/fixtures/eval_snapshot_scenes.json). Each failing scene
is the same kind of scene with the one thing the request names changed, validated the same way.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.scene_facts import extract_scene_facts
from evals.recorded import ROOT, _last_snapshots, _turn_problems
from evals.snapshot_expect import snapshot_problems
from gauntlet._scala_text import strip_comments_and_strings

SCENES = json.loads(
    (Path(__file__).parent / "fixtures" / "eval_snapshot_scenes.json").read_text(encoding="utf-8")
)
CASES = ROOT / "evals" / "cases"
SCRIPT = ROOT / "evals" / "script"


def expect_of(directory: Path, name: str, turn: int) -> dict:
    return json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))["turns"][turn - 1][
        "expect"]


def problems(scene_name: str, expect: dict) -> list:
    """What `run_case` finds wrong with an accepted turn, for a fixture scene. No model call is
    made, so the condition on what the call said does not apply."""
    fixture = SCENES[scene_name]
    expect = {key: value for key, value in expect.items() if key != "prompt_contains"}
    return _turn_problems(expect, fixture["scene"], "accepted", questions=0,
                          snapshots=_last_snapshots([fixture["validator"]]))


def test_brighter_caustics_are_read_from_the_caustics_not_from_a_light():
    # A regex on `intensity =` matches any light's; only the snapshot says which one it is.
    expect = expect_of(SCRIPT, "task-3-4-build-up", 20)
    key = {"caustics_intensity_over": expect["caustics_intensity_over"]}
    light = {"dslType": "Directional", "intensity": 3.0}

    def snapshot(caustics):
        return [{"t": 0.0, "objects": [], "lights": [light], "caustics": caustics}]

    assert snapshot_problems(key, snapshot({"intensity": 2.5})) == []
    assert snapshot_problems(key, snapshot({"intensity": 1.0})) != []
    assert snapshot_problems(key, snapshot(None)) != []


def _extrusion(*scales, first=()):
    samples = [*first, *({"dslType": "Tesseract", "scale": [1, 1, 1, e]} for e in scales)]
    return [{"t": float(i), "objects": [o]} for i, o in enumerate(samples)]


def test_an_extrusion_that_shows_the_cube_at_scale_0_is_one():
    # The hand-over the rules ask for: the first sample is a Cube, the Tesseract comes after it.
    # DeepSeek 2026-12-20: "no Tesseract object", 0/3 on scenes that do exactly this.
    key = {"scale_varies_on": expect_of(CASES, "ladder-extrusion", 1)["scale_varies_on"]}
    cube = {"dslType": "Cube"}

    assert snapshot_problems(key, _extrusion(0.5, 1.0, first=[cube])) == []
    assert snapshot_problems(key, _extrusion(1.0, 1.0, first=[cube])) != []  # a cut, no extrusion
    assert snapshot_problems(key, _extrusion(first=[cube, cube])) != []


def test_shells_made_by_a_helper_are_counted():
    # DeepSeek 2026-12-20, 4.14: four glow shells from one `Sphere(` in a helper counted as 1.
    key = {"object_count": expect_of(SCRIPT, "task-3-4-build-up", 18)["object_count"]}
    scene = "object Glow:\n  def shell(r: Float) = Sphere(size = r)\n  val scene = Scene()\n"

    def found(spheres):
        snapshots = [{"t": 0.0, "objects": [{"dslType": "Sphere"}] * spheres}]
        return _turn_problems(key, scene, "accepted", questions=0, snapshots=snapshots)

    assert found(5) == []
    assert found(1) != []
    assert found(9) != []


RISING = "task-8a-rising-dimensionality"
CORRECT = [
    ("penteract_xv45_vals", CASES, "ladder-plane-rotation", 1),
    ("sponge6_vals", CASES, "ladder-hypercube-sponge", 1),
    ("penteract_vals_t4", SCRIPT, RISING, 4),
    ("hexeract_vals_t5", SCRIPT, RISING, 5),
    ("tesseract_neutral_scale", SCRIPT, RISING, 3),
    ("sponge5_plinth_p0p1", SCRIPT, RISING, 7),
    ("sponge5_xw30_val", SCRIPT, RISING, 8),
    ("steel_sponge", CASES, "sponge-materials-and-local-colour", 3),
    ("steel_sponge_2_5", CASES, "sponge-materials-and-local-colour", 4),
    ("animation_minLevel1", CASES, "tesseract-sponge-animation", 2),
    ("animation_baseLevel_slower", SCRIPT, "task-1-2-mvp", 2),
    ("edge_radius_005", SCRIPT, "task-3-4-build-up", 11),
    ("both_objects_turn", SCRIPT, "task-3-4-build-up", 15),
]


@pytest.mark.parametrize("scene,directory,case,turn", CORRECT)
def test_a_correct_scene_in_another_spelling_passes(scene, directory, case, turn):
    assert problems(scene, expect_of(directory, case, turn)) == []


def test_the_penteract_conditions_hold_the_cases_own_scene_to_the_same_values():
    """The conditions are not looser than the scene they replace: the hexeract and a 4-cube are
    not a penteract."""
    expect = expect_of(CASES, "ladder-plane-rotation", 1)
    assert "dimensions" in expect and "contains" not in expect
    for wrong in ("hexeract_vals_t5", "hypercube_4"):
        assert any("dimension" in p for p in problems(wrong, expect)), wrong


@pytest.mark.parametrize("scene", ["penteract_wrong_angle", "penteract_wrong_plane"])
def test_a_penteract_turned_by_the_wrong_amount_or_in_the_wrong_plane_fails(scene):
    found = problems(scene, expect_of(CASES, "ladder-plane-rotation", 1))
    assert any("no turn of 45" in p and "xv plane" in p for p in found), found


def test_a_5d_sponge_turned_30_degrees_in_xw_fails_when_it_is_turned_10():
    found = problems("sponge5_xw10", expect_of(SCRIPT, RISING, 8))
    assert any("no turn of 30" in p and "xw plane" in p for p in found), found


def test_a_plinth_above_the_sponge_is_not_below_it():
    found = problems("sponge5_plinth_above", expect_of(SCRIPT, RISING, 7))
    assert any("is not above" in p for p in found), found


def test_the_plain_tesseract_is_not_an_extrusion_and_the_extrusion_is_not_plain():
    extrusion = expect_of(CASES, "ladder-extrusion", 1)
    assert any("not extruded" in p for p in problems("tesseract_neutral_scale", extrusion))
    case = json.loads((CASES / "ladder-extrusion.json").read_text(encoding="utf-8"))["turns"][0]
    snapshots = _last_snapshots(case["validator"])
    assert snapshot_problems(extrusion, snapshots) == []
    assert snapshot_problems({"scale_neutral": ["Tesseract"]}, snapshots) == [
        "Tesseract is scaled"]


ALUMINIUM = expect_of(CASES, "sponge-materials-and-local-colour", 3)


def test_aluminium_is_a_light_grey_metal_not_gold_or_copper_or_a_plastic():
    assert ALUMINIUM == {"objects": ["Sponge"], "silvery_metal": ["Sponge"]}
    for silvery in ("steel_sponge", "chrome_sponge"):
        assert problems(silvery, ALUMINIUM) == [], silvery
    for other in ("gold_sponge", "copper_sponge", "matte_sponge"):
        assert problems(other, ALUMINIUM) == ["Sponge is not a light grey metal"], other


def test_an_animation_that_starts_at_level_0_does_not_start_at_level_1():
    found = problems("animation_minLevel0", expect_of(CASES, "tesseract-sponge-animation", 2))
    assert any("level" in p and "expected 1 to 1" in p for p in found), found


def test_a_sponge_that_stays_at_level_1_does_not_get_more_intricate():
    """"start it already at level 1" of a sponge that gets more intricate as it turns."""
    expect = expect_of(CASES, "tesseract-sponge-animation", 2)
    assert expect["rises_from"] == {"TesseractSponge": [1, 1]}
    found = problems("animation_constant_level1", expect)
    assert any("does not rise" in p for p in found), found


def test_slower_than_ten_seconds_is_read_from_the_last_sample():
    expect = expect_of(SCRIPT, "task-1-2-mvp", 2)
    assert expect["duration_over"] == 10
    assert problems("animation_baseLevel_slower", expect) == []
    found = problems("animation_baseLevel", expect)  # the DeepSeek scene: durationSeconds = 10f
    assert any("lasts 10" in p for p in found), found
    assert expect_of(CASES, "tesseract-sponge-animation", 2)["duration_over"] == 10


def test_a_rotation_that_turns_one_of_two_objects_does_not_turn_both():
    found = problems("one_object_turns", expect_of(SCRIPT, "task-3-4-build-up", 15))
    assert any("changing rotXW" in p for p in found), found


def test_snapshot_keys_without_snapshots_are_a_problem_not_a_pass():
    found = snapshot_problems({"dimensions": {"Hypercube": 5}, "silvery_metal": ["Sponge"]}, [])
    assert len(found) == 1 and "dimensions, silvery_metal" in found[0] and "--validator" in found[0]


def test_a_scene_without_snapshot_keys_needs_no_snapshots():
    assert snapshot_problems({"objects": ["Sponge"]}, []) == []


def test_levels_read_the_validators_value_where_the_text_has_none():
    """`level = level` with a val: the text facts have no level, the snapshot has 2."""
    scene = SCENES["sponge6_vals"]["scene"]
    assert extract_scene_facts(strip_comments_and_strings(scene)).objects[0].level is None
    assert problems("sponge6_vals", {"levels": {"HypercubeSponge": [2, 2]}}) == []
    assert problems("sponge6_vals", {"levels": {"HypercubeSponge": [3, 3]}}) != []


def test_a_plinth_inside_the_sponge_is_not_below_it():
    """The plinth's top is compared with the object's bottom (pos - size / 2): a plinth whose
    centre is below the sponge's centre but whose top is inside its box does not carry it."""
    above = expect_of(SCRIPT, RISING, 7)
    assert above["above"] == [["HypercubeSponge", "Cylinder"]]
    assert problems("sponge5_plinth_p0p1", above) == []
    found = problems("sponge5_plinth_inside", above)
    assert any("is not above" in p for p in found), found


def test_a_plinth_whose_end_caps_are_not_constants_is_a_problem_not_a_pass():
    found = problems("plinth_non_constant", expect_of(SCRIPT, RISING, 7))
    assert any("Cylinder" in p and "end caps" in p for p in found), found


@pytest.mark.parametrize("key,value", [
    ("scale_neutral", ["Cube"]), ("scale_varies_on", {"Cube": 3}), ("silvery_metal", ["Cube"]),
    ("rises_from", {"Cube": [1, 1]}), ("dimensions", {"Cube": 5}),
])
def test_a_condition_on_a_type_the_scene_lacks_is_a_problem(key, value):
    found = snapshot_problems({key: value}, _last_snapshots([SCENES["steel_sponge"]["validator"]]))
    assert found and "Cube" in found[0], found


def test_the_edge_radius_is_the_radius_not_the_diameter():
    """"thin edges, say 0.01 diameter": the snapshot's `edgeRadius` is 0.005."""
    expect = expect_of(SCRIPT, "task-3-4-build-up", 11)
    assert expect["edge_radius"] == 0.005
    found = problems("edge_radius_01", expect)
    assert any("edge radius" in p for p in found), found
