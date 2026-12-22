"""The recorded-response eval (evals/recorded.py, msa#30) as part of the unit suite: every
recorded case must still pass, so a change to the agent that breaks a turn the model once got
right fails the gate."""

from __future__ import annotations

import copy
import json
import sys
from types import SimpleNamespace

import pytest

import core.turn
import evals.recorded as recorded
from adapters.artifacts import load_corpus, load_manifest
from adapters.process_contract import RESULT_SCHEMA_VERSION
from core.ports import ModelText, Usage
from core.turn import REPAIR_FEEDBACK_PREFIX, REPAIR_FEEDBACK_SUFFIX
from evals.recorded import (
    ROOT,
    _turn_problems,
    load_cases,
    main,
    previous_runs,
    ratchet_drops,
    run_case,
)
from evals.snapshot_expect import SNAPSHOT_KEYS
from gauntlet.types import Finding

MANIFEST = load_manifest(ROOT / "reference" / "dsl-manifest.json")
CORPUS = load_corpus(ROOT / "reference" / "dsl-corpus.json")
CASES = load_cases()
# A two-turn sponge case the tests below mutate; picked by id, not by sorted position.
SPONGE = next(c for c in CASES if c["id"] == "luna-answered-material-is-not-asked-again")


def test_there_are_cases():
    assert len(CASES) >= 3


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_recorded_case_passes(case):
    result = run_case(case, MANIFEST, CORPUS)
    assert result.problems == []


def test_a_wrong_expectation_fails():
    case = copy.deepcopy(SPONGE)
    case["turns"][0]["expect"] = {"objects": ["NoSuchType"]}
    assert run_case(case, MANIFEST, CORPUS).problems


def test_an_agent_that_rejects_every_scene_fails_every_case(monkeypatch):
    monkeypatch.setattr(
        core.turn, "_run_local_checks",
        lambda scene: [Finding(stage="lint", message="rejected by the mutation")],
    )
    for case in CASES:
        assert not run_case(case, MANIFEST, CORPUS).passed, case["id"]


# The cases whose answer rests on one generation rule or prompt hint, pinned by `prompt_contains`.
_RULE_CASES = [
    "ladder-hypercube-n", "ladder-hypercube-sponge", "ladder-plane-rotation", "ladder-cylinder",
    "ladder-extrusion", "luna-answered-material-is-not-asked-again",
]
_HINT_CASES = ["ask-where-next-to-is", "colour-by-coordinates-before-the-4d-rotation"]


def test_a_replay_fails_when_the_rule_its_answer_rests_on_is_gone(monkeypatch):
    monkeypatch.setattr(core.generation, "_RULES", "Write a scene.")
    failed = [c["id"] for c in CASES if not run_case(c, MANIFEST, CORPUS).passed]
    assert sorted(failed) == sorted(_RULE_CASES)


def test_a_replay_fails_when_the_hint_its_answer_rests_on_is_gone(monkeypatch):
    monkeypatch.setattr(core.turn, "undirected_placement_hint", lambda prompt: None)
    monkeypatch.setattr(core.turn, "pre_projection_colour_hint", lambda prompt: None)
    failed = [c["id"] for c in CASES if not run_case(c, MANIFEST, CORPUS).passed]
    assert sorted(failed) == sorted(_HINT_CASES)


def test_live_mode_counts_the_questions_the_model_asks():
    from tests.fakes import FakeModelAdapter

    asker = FakeModelAdapter(result="NEEDS_CLARIFICATION: which material?")
    result = run_case(SPONGE, MANIFEST, CORPUS, live=asker)
    assert not result.passed
    assert result.questions[0] == "NEEDS_CLARIFICATION: which material?"


# --- msa#57: conditions per usability-script request ---------------------------------------

_TURN_KEYS = {"prompt", "answer", "answered", "responses", "expect", "validator"}
_EXPECT_KEYS = {
    "questions_at_most", "tag", "message", "objects", "no_objects", "object_count", "materials",
    "lights", "levels", "above", "contains", "not_contains", "min_count", "changed",
    "camera_farther", "dark_background", "repair_feedback_excludes", "prompt_contains",
    *SNAPSHOT_KEYS,
}


@pytest.mark.parametrize("case", load_cases(live=True), ids=lambda c: c["id"])
def test_every_case_uses_only_known_keys(case):
    # A misspelt condition would be ignored silently and the case would pass on nothing.
    for turn in case["turns"]:
        assert set(turn) <= _TURN_KEYS, turn["prompt"]
        assert set(turn.get("expect", {})) <= _EXPECT_KEYS, turn["prompt"]


def test_the_script_cases_are_live_only():
    script = [c for c in load_cases(live=True) if c not in CASES]
    assert len(script) >= 4
    assert all("responses" not in t for c in script for t in c["turns"])


def test_the_8a_exam_has_a_recorded_twin_with_the_same_requests_and_conditions():
    # The live exam (evals/script) carries no responses; its twin in evals/cases replays the same
    # eight requests against recorded scenes, so a change to the agent that breaks a rung of the
    # dimension ladder fails without a model (msa#67). The two must not drift apart.
    cases = {c["id"]: c for c in load_cases() + load_cases(live=True)}
    exam_case = cases["script-task-8a-rising-dimensionality"]
    assert exam_case["twin"] == "ladder-rising-dimensionality"
    exam = exam_case["turns"]
    twin = cases["ladder-rising-dimensionality"]["turns"]
    assert len(exam) == len(twin) == 8
    assert [(t["prompt"], t["expect"]) for t in exam] == [(t["prompt"], t["expect"]) for t in twin]


def test_a_live_run_keeps_the_script_case_and_skips_its_recorded_twin():
    ids = [c["id"] for c in load_cases(live=True)]
    assert "script-task-8a-rising-dimensionality" in ids
    assert "ladder-rising-dimensionality" not in ids
    assert "ladder-rising-dimensionality" in [c["id"] for c in load_cases()]  # replay keeps it


def test_a_live_run_skips_the_replay_only_hostile_cases():
    # A hostile case scripts a compromised model's output to test the agent's guards; a live
    # model answers honestly instead, so live it measures nothing (msa#57 baseline: 0/3 each).
    hostile = [c["id"] for c in load_cases() if c["id"].startswith("hostile-")]
    assert hostile and all(c.get("replay_only") for c in load_cases() if c["id"] in hostile)
    assert not set(hostile) & {c["id"] for c in load_cases(live=True)}


def test_a_named_twin_file_is_still_loaded():
    from evals.recorded import CASES_DIR

    named = load_cases([CASES_DIR / "ladder-rising-dimensionality.json"], live=True)
    assert [c["id"] for c in named] == ["ladder-rising-dimensionality"]


_LOW = "object A:\n  val scene = Scene(camera = Camera(position = (0f, 0f, 4f), lookAt = (0f, 0f, 0f)), objects = List(Sponge(pos = (0f, 0f, 0f), level = 2f), Sphere(pos = (0f, 2f, 0f))))\n"
_FAR = _LOW.replace("(0f, 0f, 4f)", "(0f, 0f, 9f)").replace("level = 2f", "level = 2.5f")


@pytest.mark.parametrize("expect", [
    {"levels": {"Sponge": [2.5, 2.5]}},
    {"no_objects": ["Sphere"]},
    {"object_count": {"Sphere": [2, 3]}},
    {"above": [["Sponge", "Sphere"]]},
    {"min_count": {"Sphere\\(": 2}},
    {"not_contains": ["level = 2f"]},
    {"changed": ["position = \\([^)]*\\)"]},
    {"camera_farther": True},
    {"questions_at_most": 0},
    {"tag": ["unsupported", "unchanged"]},
])
def test_each_condition_can_fail(expect):
    assert _turn_problems(expect, _LOW, "accepted", questions=1, prior=_LOW)


def test_the_conditions_hold_on_a_scene_that_meets_them():
    expect = {"levels": {"Sponge": [2.5, 2.5]}, "above": [["Sphere", "Sponge"]],
              "changed": ["position = \\([^)]*\\)"], "camera_farther": True,
              "object_count": {"Sphere": [1, 1]}, "tag": ["accepted", "unchanged"]}
    assert _turn_problems(expect, _FAR, "accepted", questions=1, prior=_LOW) == []


_REPAIR_PROMPT = (
    "Change request: make it silver\n\nThe scene below is your previous attempt at this "
    f"request; it was {REPAIR_FEEDBACK_PREFIX}sponge: the material/colour changed "
    f"(Matte -> {{name}}) but proceduralType 5 stayed{REPAIR_FEEDBACK_SUFFIX}"
)


def test_a_repair_feedback_that_says_what_it_must_not_fails_the_turn():
    expect = {"repair_feedback_excludes": ["\\bGold\\b"]}
    prompts = [_REPAIR_PROMPT.format(name="Gold, colour (0.75, 0.76, 0.78), alpha 1")]

    assert _turn_problems(expect, _LOW, "accepted", prior=_LOW, prompts=prompts)


def test_a_repair_feedback_without_it_passes_and_other_prompts_are_not_read():
    expect = {"repair_feedback_excludes": ["\\bGold\\b"]}
    prompts = [
        "Create a scene. Presets: Gold, Copper",  # the manifest's own list is no feedback
        _REPAIR_PROMPT.format(name="custom material, colour (0.75, 0.76, 0.78), alpha 1"),
    ]

    assert _turn_problems(expect, _LOW, "accepted", prior=_LOW, prompts=prompts) == []


def test_a_declared_exclusion_with_no_repair_prompt_fails_the_turn():
    # The case would pass on nothing if the turn never asked for a repair.
    expect = {"repair_feedback_excludes": ["\\bGold\\b"]}
    problems = _turn_problems(expect, _LOW, "accepted", prior=_LOW, prompts=["Create a scene."])

    assert any("no repair request" in p for p in problems)


def test_the_repair_request_is_built_from_the_phrases_the_eval_reads():
    request = core.turn.repair_request("make it silver", ["a finding", "another"])

    assert f"{REPAIR_FEEDBACK_PREFIX}a finding; another{REPAIR_FEEDBACK_SUFFIX}" in request


def test_an_answer_is_threaded_when_the_model_asks():
    scene = SPONGE["turns"][0]["responses"]
    case = {"id": "answer", "turns": [{
        "prompt": "a menger sponge level 2", "answer": "yes",
        "responses": ["NEEDS_CLARIFICATION: gold or glass?", *scene],
        "expect": {"objects": ["Sponge"]},
    }]}
    result = run_case(case, MANIFEST, CORPUS)
    assert result.problems == []
    assert result.questions == ["NEEDS_CLARIFICATION: gold or glass?"]


# --- kept live runs, compare, ratchet (msa#57) ---------------------------------------------


def _keep(monkeypatch, tmp_path, stamp, results):
    """Writes one live run of `{case: [passed?, ...]}` as `_write_live_results` would."""
    monkeypatch.setattr(recorded, "LIVE_RESULTS_DIR", tmp_path)
    monkeypatch.setattr(recorded, "selected_provider", lambda: "litellm")
    runs = {case: [recorded.CaseResult(case, [] if ok else ["wrong"]) for ok in oks]
            for case, oks in results.items()}
    return recorded._write_live_results(SimpleNamespace(model_name="vendor/luna"), runs,
                                        stamp=stamp, revision="abc1234")


def test_live_runs_are_kept_per_model_with_a_latest_copy(monkeypatch, tmp_path):
    first = _keep(monkeypatch, tmp_path, "20261023T100000Z", {"a": [True]})
    second = _keep(monkeypatch, tmp_path, "20261023T110000Z", {"a": [False]})
    assert first.parent == tmp_path / "litellm-vendor_luna"
    assert first.name == "20261023T100000Z-abc1234.json" and first.is_file()
    assert (first.parent / "latest.json").read_text() == second.read_text()


def test_compare_prints_each_case_s_rate_and_change(monkeypatch, tmp_path, capsys):
    a = _keep(monkeypatch, tmp_path, "20261023T100000Z", {"a": [True, True], "b": [True]})
    b = _keep(monkeypatch, tmp_path, "20261023T110000Z", {"a": [True, False], "c": [False]})
    assert main(["--compare", str(a), str(b)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out == ["100% ->  50%  -50%  a", "100% ->    -  b", "   - ->   0%  c"]


def test_the_ratchet_flags_a_drop_of_more_than_one_run_s_share(monkeypatch, tmp_path):
    for n, oks in enumerate(([True, True, True], [True, True, False], [True, False, False])):
        _keep(monkeypatch, tmp_path, f"20261023T10000{n}Z", {"a": oks, "b": [True] * 3})
    latest = _keep(monkeypatch, tmp_path, "20261023T100009Z",
                   {"a": [True, False, False], "b": [True, True, False], "new": [False] * 3})
    previous = previous_runs(latest)
    assert [p.name[:16] for p in previous] == [f"20261023T10000{n}Z" for n in range(3)]
    # a: 33% against a best of 100% -- flagged; b: 67% against 100% is one run's share; a case
    # without history has no best.
    assert ratchet_drops(latest, previous) == [
        "a: 1/3 runs, best of the last 3 kept run(s) 100%"]


# --- recorded validator results (menger#78) -------------------------------------------------


def test_every_recorded_case_has_its_validator_results():
    for case in CASES:
        # A turn answered by a question before any model call has no validator call: [].
        assert all("validator" in turn for turn in case["turns"]), case["id"]


def test_the_recorded_validator_results_answer_the_replay():
    case = copy.deepcopy(SPONGE)
    case["turns"][0]["validator"] = [{"exit": 1, "result": {
        "tag": "lint-findings", "messages": [], "schemaVersion": RESULT_SCHEMA_VERSION,
        "findings": [{"invariant": "scene-budget", "message": "over budget"}]}}]
    problems = run_case(case, MANIFEST, CORPUS).problems
    assert any("tag lint_findings" in p for p in problems), problems


def test_a_real_validator_that_answers_differently_is_reported(tmp_path):
    # The stub prints a bare "ok": no snapshots, unlike the recorded results.
    validator = tmp_path / "validator.sh"
    validator.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{recorded.STUB_VALIDATOR}" "$@"\n')
    validator.chmod(0o755)
    problems = run_case(SPONGE, MANIFEST, CORPUS, validator=validator).problems
    assert any("snapshots differs from the recording" in p for p in problems), problems


def test_a_newer_result_schema_version_is_not_drift():
    # menger#113: an additive schema bump changes only schemaVersion in every recorded answer.
    old = {"exit": 0, "result": {"tag": "ok", "messages": [], "schemaVersion": "1.2.0"}}
    new = {"exit": 0, "result": {"tag": "ok", "messages": [], "schemaVersion": "1.3.0"}}

    assert recorded._drift([old], [new]) == []


def test_a_changed_answer_is_still_drift_when_the_schema_version_differs_too():
    old = {"exit": 0, "result": {"tag": "ok", "messages": [], "schemaVersion": "1.2.0"}}
    new = {"exit": 1, "result": {"tag": "lint-findings", "messages": ["over budget"],
                                 "schemaVersion": "1.3.0"}}

    drift = recorded._drift([old], [new])

    assert "validator call 1: tag differs from the recording" in drift
    assert "validator call 1: messages differs from the recording" in drift
    assert not any("schemaVersion" in d for d in drift)


def test_record_writes_the_validator_results_into_the_case(tmp_path):
    case = copy.deepcopy(SPONGE)
    for turn in case["turns"]:
        del turn["validator"]
    path = tmp_path / "case.json"
    path.write_text(json.dumps(case))
    assert main(["--record", str(path)]) == 0
    written = json.loads(path.read_text())
    assert [len(t["validator"]) for t in written["turns"]] == [1] * len(case["turns"])
    assert written["turns"][0]["validator"][0]["result"]["tag"] == "ok"
    assert {k: v for k, v in written.items() if k != "turns"} == {
        k: v for k, v in case.items() if k != "turns"}


# --- token usage and failing scenes of live runs (msa#57) ----------------------------------

USAGE = Usage(input_tokens=100, output_tokens=20, cached_input_tokens=40)


class _UsageAdapter:
    """A live adapter that answers every call with `text` and a fixed usage, as the real
    adapters do since msa#35; `usage=None` answers a plain `str`."""

    model_name = "fake"

    def __init__(self, text, usage=USAGE):
        self.text, self.usage, self.calls = text, usage, 0

    def complete(self, request):
        self.calls += 1
        return ModelText(self.text, self.usage) if self.usage else self.text


def _one_turn(expect, prompt="a menger sponge level 2"):
    return {"id": "live-case", "turns": [{"prompt": prompt, "expect": expect}]}


def _scene_response():
    return SPONGE["turns"][0]["responses"][0]


def test_a_live_run_sums_the_usage_of_its_model_calls():
    adapter = _UsageAdapter(_scene_response())
    result = run_case(_one_turn({}), MANIFEST, CORPUS, live=adapter)
    assert adapter.calls >= 1
    assert result.usage == {
        "calls": adapter.calls, "input_tokens": 100 * adapter.calls,
        "cached_input_tokens": 40 * adapter.calls, "output_tokens": 20 * adapter.calls}


def test_a_model_error_s_usage_is_counted_too():
    from adapters.model import ModelError

    class Failing:
        def complete(self, request):
            return ModelError(kind="call_failed", message="boom", usage=USAGE)

    result = run_case(_one_turn({}), MANIFEST, CORPUS, live=Failing())
    assert result.usage["input_tokens"] == 100 * result.usage["calls"] >= 100


def test_a_response_without_usage_is_a_call_with_no_tokens():
    result = run_case(_one_turn({}), MANIFEST, CORPUS, live=_UsageAdapter("hello", usage=None))
    assert result.usage["calls"] >= 1 and result.usage["input_tokens"] == 0


def test_a_replay_has_no_usage():
    assert run_case(SPONGE, MANIFEST, CORPUS).usage is None


def test_a_failing_turn_keeps_the_scene_the_model_wrote():
    case = _one_turn({"objects": ["NoSuchType"]})
    result = run_case(case, MANIFEST, CORPUS, live=_UsageAdapter(_scene_response()))
    (failure,) = result.failures
    assert failure["turn"] == 1 and failure["prompt"] == "a menger sponge level 2"
    assert "SceneRegistry.register" in failure["scene"] and "reply" not in failure


def test_a_failing_turn_without_a_scene_keeps_the_model_s_reply():
    case = _one_turn({})
    result = run_case(case, MANIFEST, CORPUS, live=_UsageAdapter("I have no idea what you mean."))
    (failure,) = result.failures
    assert failure["reply"] == "I have no idea what you mean." and "scene" not in failure


def test_kept_texts_are_truncated_to_8_kb():
    case = _one_turn({})
    result = run_case(case, MANIFEST, CORPUS, live=_UsageAdapter("x" * 20000))
    assert len(result.failures[0]["reply"]) == recorded.MAX_KEPT_TEXT == 8192


def test_a_passing_live_run_keeps_no_failures():
    result = run_case(_one_turn({"objects": ["Sponge"]}), MANIFEST, CORPUS,
                      live=_UsageAdapter(_scene_response()))
    assert result.passed and result.failures == []


def test_the_kept_results_carry_usage_and_failures_per_run(monkeypatch, tmp_path):
    monkeypatch.setattr(recorded, "LIVE_RESULTS_DIR", tmp_path)
    monkeypatch.setattr(recorded, "selected_provider", lambda: "litellm")
    ok = recorded.CaseResult("a", [], usage={"calls": 2, "input_tokens": 5, "cached_input_tokens": 1,
                                             "output_tokens": 3})
    bad = recorded.CaseResult("a", ["turn 1: wrong"], usage=ok.usage,
                              failures=[{"turn": 1, "prompt": "p", "scene": "s"}])
    path = recorded._write_live_results(SimpleNamespace(model_name="m"), {"a": [ok, bad]},
                                        stamp="20261023T100000Z", revision="abc")
    (entry,) = json.loads(path.read_text())
    assert entry["usage"] == [ok.usage, ok.usage]
    assert entry["failures"] == [[], [{"turn": 1, "prompt": "p", "scene": "s"}]]
    assert entry["passed"] == 1 and entry["runs"] == 2


def test_the_usage_total_line_sums_every_run():
    u = {"calls": 2, "input_tokens": 5, "cached_input_tokens": 1, "output_tokens": 3}
    runs = {"a": [recorded.CaseResult("a", [], usage=u)] * 2, "b": [recorded.CaseResult("b", [], usage=u)]}
    assert recorded.usage_summary(runs) == "usage: 6 calls, 15 input tokens (3 cached), 9 output tokens"


def test_a_live_main_prints_the_usage_total(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(recorded, "LIVE_RESULTS_DIR", tmp_path / "kept")
    monkeypatch.setattr(recorded, "selected_provider", lambda: "litellm")
    monkeypatch.setattr(recorded, "get_model_adapter", lambda: _UsageAdapter(_scene_response()))
    case = tmp_path / "case.json"
    case.write_text(json.dumps(_one_turn({"objects": ["Sponge"]})))
    assert main(["--live", str(case)]) == 0
    assert "usage: 2 calls, 200 input tokens (80 cached), 40 output tokens" in capsys.readouterr().out


def test_a_results_file_from_before_usage_and_failures_still_compares(monkeypatch, tmp_path, capsys):
    old = tmp_path / "20261001T100000Z-old.json"
    old.write_text(json.dumps([{"case": "a", "passed": 3, "runs": 3, "questions": [[], [], []],
                                "problems": [[], [], []]}]))
    new = _keep(monkeypatch, tmp_path, "20261001T110000Z", {"a": [True, False, False]})
    assert main(["--compare", str(old), str(new)]) == 0
    assert capsys.readouterr().out.splitlines() == ["100% ->  33%  -67%  a"]
    assert ratchet_drops(new, [old]) == ["a: 1/3 runs, best of the last 1 kept run(s) 100%"]


def test_a_script_replay_only_case_is_skipped_live():
    metal = "metal-colour-is-not-named-gold"
    assert metal in [c["id"] for c in load_cases()]
    assert metal not in [c["id"] for c in load_cases(live=True)]
