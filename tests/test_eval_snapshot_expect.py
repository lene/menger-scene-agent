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
    """What `run_case` finds wrong with an accepted turn, for a fixture scene."""
    fixture = SCENES[scene_name]
    return _turn_problems(expect, fixture["scene"], "accepted", questions=0,
                          snapshots=_last_snapshots([fixture["validator"]]))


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
    ("animation_baseLevel", SCRIPT, "task-1-2-mvp", 2),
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


def test_a_sponge_that_is_not_metal_is_not_aluminium():
    found = problems("matte_sponge", expect_of(CASES, "sponge-materials-and-local-colour", 3))
    assert found == ["Sponge material is not metallic"]


def test_an_animation_that_starts_at_level_0_does_not_start_at_level_1():
    found = problems("animation_minLevel0", expect_of(CASES, "tesseract-sponge-animation", 2))
    assert any("starts at level" in p for p in found), found


def test_a_rotation_that_turns_one_of_two_objects_does_not_turn_both():
    found = problems("one_object_turns", expect_of(SCRIPT, "task-3-4-build-up", 15))
    assert any("changing rotXW" in p for p in found), found


def test_snapshot_keys_without_snapshots_are_a_problem_not_a_pass():
    found = snapshot_problems({"dimensions": {"Hypercube": 5}, "metallic": ["Sponge"]}, [])
    assert len(found) == 1 and "dimensions, metallic" in found[0] and "--validator" in found[0]


def test_a_scene_without_snapshot_keys_needs_no_snapshots():
    assert snapshot_problems({"objects": ["Sponge"]}, []) == []


def test_levels_read_the_validators_value_where_the_text_has_none():
    """`level = level` with a val: the text facts have no level, the snapshot has 2."""
    scene = SCENES["sponge6_vals"]["scene"]
    assert extract_scene_facts(strip_comments_and_strings(scene)).objects[0].level is None
    assert problems("sponge6_vals", {"levels": {"HypercubeSponge": [2, 2]}}) == []
    assert problems("sponge6_vals", {"levels": {"HypercubeSponge": [3, 3]}}) != []
