"""Unit tests for core/turn.py's run_turn() -- the turn pipeline orchestration story (20).

One test per I/O & Edge-Case Matrix row, plus the `generation_failed` precondition path
(a real failure mode -- gauntlet.check_*() requires a str -- not itself an enumerated matrix
row). `validate_scene` is monkey-patched directly (Code Map: "run_turn's tests should
monkeypatch validate_scene itself, not subprocess, since story 10 already covers the
subprocess layer") -- this suite never shells out, never touches Docker. `SceneStore` is
real, backed by `tmp_path`, so every assertion about "no scene file remains"/"a fresh ordinal
exists" is a real filesystem check, matching tests/test_scene_store.py's own pattern."""

from __future__ import annotations

import json as _json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import pytest

import core.turn as turn_module
from adapters.model import ModelError, ModelRequest, ModelResult
from adapters.scene_store import SceneStore, SceneStoreError
from core.turn import check_hand_edit, open_items, removed_properties, run_turn
from core.types import (
    EXPECTED_MANIFEST_SCHEMA_VERSION,
    TurnResult,
    ValidationError,
    ValidationResult,
)
from tests.fakes import FakeModelAdapter

VALID_MANIFEST = {
    "schemaVersion": EXPECTED_MANIFEST_SCHEMA_VERSION,
    "objects": [{"name": "Sphere", "fields": []}],
}
VALID_CORPUS = {"schemaVersion": "1.0.0", "scenes": []}

# Trips no local gauntlet check (gauntlet/allowlist.py, resource_bounds.py, clean_code.py,
# lint.py): no imports, no resource-bounded constructor calls, no placeholder text, the
# top-level `object` is the first line, and there's no Camera/object/light for lint.py's
# heuristics to reason about at all.
CLEAN_SCENE_TEXT = "object Simple:\n  val scene = Scene()\n"

# Trips clean_code.py's placeholder-text check (a leftover "TODO") -- deliberately the only
# thing wrong with it, so this scripts exactly one local gauntlet finding.
SCENE_TEXT_WITH_TODO = "object Simple:\n  val scene = Scene() // TODO fix this\n"

_SCRIPT_PATH = "/fake/menger/docker/scene-validator/run-sandboxed.sh"


@dataclass
class _SequencedModelAdapter:
    """Returns a different scripted `ModelResult` per call, in order. Needed only for the
    "ok tag but semantic_readback() fails" row: generate() must succeed (return scene text)
    while the *later* semantic_readback() call on the same adapter fails --
    `FakeModelAdapter`'s single scripted `result` answers every call identically and can't
    express that."""

    results: List[ModelResult]
    requests: List[ModelRequest] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._index = 0

    def complete(self, request: ModelRequest) -> ModelResult:
        self.requests.append(request)
        result = self.results[self._index]
        self._index += 1
        return result


def _make_store(tmp_path) -> SceneStore:
    return SceneStore.create_session(tmp_path, slug="turn-test")


def _staging_path(store: SceneStore):
    return store.session_dir / ".candidate.scala"


def _ordinal_paths(store: SceneStore):
    return sorted(store.session_dir.glob("[0-9]*.scala"))


def _history_entries(store: SceneStore) -> List[dict]:
    import json

    if not store.history_path.exists():
        return []
    return [json.loads(line) for line in store.history_path.read_text(encoding="utf-8").splitlines()]


def _refuse_validate_scene(monkeypatch) -> None:
    """Fails the test loudly if validate_scene() is ever invoked -- used on every path that
    must short-circuit before the renderer is reached."""

    def _boom(*args, **kwargs):
        raise AssertionError("validate_scene() must not be called on this path")

    monkeypatch.setattr(turn_module, "validate_scene", _boom)


# --- Agent-side finding: local gauntlet check trips, renderer never invoked ----------------


def test_local_finding_short_circuits_before_any_renderer_call(tmp_path, monkeypatch):
    _refuse_validate_scene(monkeypatch)
    adapter = FakeModelAdapter(result=SCENE_TEXT_WITH_TODO)
    store = _make_store(tmp_path)

    result = run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH,
        repair_rounds=0,
    )

    assert isinstance(result, TurnResult)
    assert result.tag == "local_finding"
    assert result.findings  # at least the TODO placeholder finding
    assert any("TODO" in f.message for f in result.findings)
    # No scene file -- staging or accepted -- remains on disk afterward.
    assert not _staging_path(store).exists()
    assert _ordinal_paths(store) == []
    entries = _history_entries(store)
    assert len(entries) == 1
    assert entries[0]["outcome"] == "rejected"
    assert entries[0]["ordinal"] is None


# --- Agent-side clean, renderer ok: readback runs, turn is accepted ------------------------


def test_clean_pass_renderer_ok_readback_ok_is_accepted(tmp_path, monkeypatch):
    adapter = FakeModelAdapter(result=CLEAN_SCENE_TEXT)
    store = _make_store(tmp_path)

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        assert script_path == _SCRIPT_PATH
        return ValidationResult(tag="ok", messages=[], findings=[], scene=str(scene_file))

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    result = run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH
    )

    assert result.tag == "accepted"
    assert result.ordinal == 1
    # core/readback.py's semantic_readback() strips the model's raw response -- the scripted
    # FakeModelAdapter result is CLEAN_SCENE_TEXT itself, stripped of its trailing newline.
    assert result.readback_summary == CLEAN_SCENE_TEXT.strip()
    # A fresh ordinal exists in session_dir.
    assert _ordinal_paths(store) == [store.session_dir / "001.scala"]
    # The staging file never survives past run_turn's return.
    assert not _staging_path(store).exists()
    # history.jsonl's new entry includes the readback summary.
    entries = _history_entries(store)
    assert len(entries) == 1
    assert entries[0]["outcome"] == "accepted"
    assert entries[0]["ordinal"] == 1
    assert entries[0]["readback_summary"] == CLEAN_SCENE_TEXT.strip()


# --- Agent-side clean, renderer non-ok: compile_errors / lint_findings / refused -----------


@pytest.mark.parametrize("wire_tag", ["compile_errors", "refused"])
def test_clean_pass_renderer_non_ok_is_rejected_with_tag_and_messages(tmp_path, monkeypatch, wire_tag):
    adapter = FakeModelAdapter(result=CLEAN_SCENE_TEXT)
    store = _make_store(tmp_path)

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        return ValidationResult(tag=wire_tag, messages=["renderer says no"], findings=[])

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    result = run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH
    )

    assert result.tag == wire_tag
    # The fake model returns the same scene for the repair, so a repairable rejection stops at
    # once and says so (session 4, F100); `refused` is never repaired.
    repaired_note = ["The automatic repair returned the same scene, so it was stopped."]
    assert result.messages == ["renderer says no"] + (
        repaired_note if wire_tag == "compile_errors" else []
    )
    assert _ordinal_paths(store) == []
    assert not _staging_path(store).exists()
    entries = _history_entries(store)
    assert entries[-1]["outcome"] == "rejected"
    assert entries[-1]["ordinal"] is None


def test_lint_findings_with_no_messages_still_produces_an_informative_rejection(tmp_path, monkeypatch):
    # story 10's I/O & Edge-Case Matrix: a lint_findings result populates `findings`, not
    # `messages` -- run_turn must still fold the structured findings into a real reason,
    # never record an empty/uninformative rejection.
    adapter = FakeModelAdapter(result=CLEAN_SCENE_TEXT)
    store = _make_store(tmp_path)

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        from core.types import ValidationFinding

        return ValidationResult(
            tag="lint_findings",
            messages=[],
            findings=[ValidationFinding(invariant="frustum", message="object behind camera")],
        )

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    result = run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH
    )

    assert result.tag == "lint_findings"
    assert any("object behind camera" in m for m in result.messages)
    entries = _history_entries(store)
    assert entries[-1]["reason"]  # non-empty -- not silently dropped
    assert "object behind camera" in entries[-1]["reason"]
    assert not _staging_path(store).exists()


def test_a_finding_the_validator_also_lists_in_messages_is_reported_once(tmp_path, monkeypatch):
    # Usability review session 2 (F44): the validator puts every finding both in `messages`
    # ("invariant: message") and in `findings`; the 4.5 rejection printed it twice.
    from core.types import ValidationFinding

    monkeypatch.setattr(
        turn_module,
        "validate_scene",
        lambda *a, **kw: ValidationResult(
            tag="lint_findings",
            messages=["scene-build: 24-cell: Incompatible 4D projection"],
            findings=[ValidationFinding(invariant="scene-build", message="24-cell: Incompatible 4D projection")],
        ),
    )

    result = run_turn(
        "add a 24-cell", None, VALID_MANIFEST, VALID_CORPUS,
        FakeModelAdapter(result=CLEAN_SCENE_TEXT), _make_store(tmp_path), _SCRIPT_PATH,
    )

    # Once, not twice; the fake model's identical repair adds its own note (F100).
    assert result.messages.count("scene-build: 24-cell: Incompatible 4D projection") == 1


# --- validate_scene() returns a ValidationError: timeout/malformed/subprocess_failed -------


def test_validate_scene_error_is_rejected_and_staging_file_is_removed(tmp_path, monkeypatch):
    adapter = FakeModelAdapter(result=CLEAN_SCENE_TEXT)
    store = _make_store(tmp_path)

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        return ValidationError(kind="timeout", message="renderer subprocess timed out")

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    result = run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH
    )

    assert result.tag == "timeout"
    assert result.messages == ["renderer subprocess timed out"]
    assert _ordinal_paths(store) == []
    assert not _staging_path(store).exists()
    entries = _history_entries(store)
    assert entries[-1]["outcome"] == "rejected"
    assert "renderer subprocess timed out" in entries[-1]["reason"]


# --- ok tag but semantic_readback() fails: rejection, never a partial accept ---------------


def test_ok_tag_but_readback_failure_is_rejected_not_partially_accepted(tmp_path, monkeypatch):
    # generate() must succeed; the *second* adapter.complete() call (semantic_readback())
    # must fail -- FakeModelAdapter can't express two different outcomes from one instance.
    adapter = _SequencedModelAdapter(
        results=[CLEAN_SCENE_TEXT, ModelError(kind="call_failed", message="readback model down")]
    )
    store = _make_store(tmp_path)

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        return ValidationResult(tag="ok", messages=[], findings=[], scene=str(scene_file))

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    result = run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH
    )

    assert result.tag == "readback_failed"
    assert result.messages == ["readback model down"]
    assert result.readback_summary is None
    assert result.ordinal is None
    # No ordinal was consumed -- store.accept() must never have been called.
    assert _ordinal_paths(store) == []
    assert not _staging_path(store).exists()
    entries = _history_entries(store)
    assert entries[-1]["outcome"] == "rejected"
    assert "readback model down" in entries[-1]["reason"]


# --- usability review session 2 (F32): a rejected candidate is kept for analysis ----------


def _rejected_file(store: SceneStore) -> str:
    return (store.session_dir / "rejected-001.scala").read_text(encoding="utf-8")


@pytest.mark.parametrize("wire_tag", ["compile_errors", "lint_findings", "refused"])
def test_renderer_rejection_keeps_the_candidate(tmp_path, monkeypatch, wire_tag):
    adapter = FakeModelAdapter(result=CLEAN_SCENE_TEXT)
    store = _make_store(tmp_path)
    monkeypatch.setattr(
        turn_module,
        "validate_scene",
        lambda *a, **kw: ValidationResult(tag=wire_tag, messages=["no"], findings=[]),
    )

    run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH,
        repair_rounds=0,
    )

    assert _history_entries(store)[-1]["file"] == "rejected-001.scala"
    assert _rejected_file(store) == CLEAN_SCENE_TEXT
    assert _ordinal_paths(store) == []
    assert store.current_scene() is None


def test_local_finding_keeps_the_candidate(tmp_path, monkeypatch):
    _refuse_validate_scene(monkeypatch)
    store = _make_store(tmp_path)

    run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS,
        FakeModelAdapter(result=SCENE_TEXT_WITH_TODO), store, _SCRIPT_PATH, repair_rounds=0,
    )

    assert _history_entries(store)[-1]["file"] == "rejected-001.scala"
    assert _rejected_file(store) == SCENE_TEXT_WITH_TODO


def test_validation_error_and_readback_failure_keep_the_candidate(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    monkeypatch.setattr(
        turn_module, "validate_scene", lambda *a, **kw: ValidationError(kind="timeout", message="t")
    )
    run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS,
        FakeModelAdapter(result=CLEAN_SCENE_TEXT), store, _SCRIPT_PATH,
    )
    monkeypatch.setattr(
        turn_module,
        "validate_scene",
        lambda scene_file, *a, **kw: ValidationResult(
            tag="ok", messages=[], findings=[], scene=str(scene_file)
        ),
    )
    run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS,
        _SequencedModelAdapter(results=[CLEAN_SCENE_TEXT, ModelError(kind="call_failed", message="x")]),
        store, _SCRIPT_PATH,
    )

    assert [e["file"] for e in _history_entries(store)] == [
        "rejected-001.scala",
        "rejected-002.scala",
    ]


def test_generation_failure_has_no_candidate_to_keep(tmp_path, monkeypatch):
    _refuse_validate_scene(monkeypatch)
    store = _make_store(tmp_path)

    run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS,
        FakeModelAdapter(result=ModelError(kind="call_failed", message="down")), store, _SCRIPT_PATH,
    )

    assert _history_entries(store)[-1]["file"] is None
    assert list(store.session_dir.glob("rejected-*.scala")) == []


# --- Precondition: generate()/revise() itself fails --------------------------------------


def test_generation_failure_short_circuits_before_any_local_check_or_renderer_call(tmp_path, monkeypatch):
    _refuse_validate_scene(monkeypatch)
    adapter = FakeModelAdapter(result=ModelError(kind="call_failed", message="model unreachable"))
    store = _make_store(tmp_path)

    result = run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH
    )

    assert result.tag == "generation_failed"
    assert result.messages == ["model unreachable"]
    assert _ordinal_paths(store) == []
    assert not _staging_path(store).exists()
    entries = _history_entries(store)
    assert entries[-1]["outcome"] == "rejected"


# --- spec-ai-scene-agent story 15: model-call timeout gets its own distinct TurnTag --------


def test_generation_timeout_maps_to_a_distinct_turn_tag_not_generation_failed(tmp_path, monkeypatch):
    _refuse_validate_scene(monkeypatch)
    adapter = FakeModelAdapter(result=ModelError(kind="timeout", message="model call timed out"))
    store = _make_store(tmp_path)

    result = run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH
    )

    assert result.tag == "generation_timeout"
    assert result.tag != "generation_failed"
    assert result.messages == ["model call timed out"]
    assert _ordinal_paths(store) == []
    assert not _staging_path(store).exists()
    entries = _history_entries(store)
    assert entries[-1]["outcome"] == "rejected"


# --- spec-ai-scene-agent story 18: needs_clarification outcome ----------------------------


def test_needs_clarification_maps_to_its_own_distinct_turn_tag(tmp_path, monkeypatch):
    _refuse_validate_scene(monkeypatch)
    adapter = FakeModelAdapter(
        result=ModelError(
            kind="needs_clarification", message="'fribbly' is not a defined DSL term"
        )
    )
    store = _make_store(tmp_path)

    result = run_turn(
        "make it more fribbly", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH
    )

    assert result.tag == "needs_clarification"
    assert result.tag != "generation_failed"
    assert result.tag != "generation_timeout"
    assert result.messages == ["'fribbly' is not a defined DSL term"]
    # No scene file (staging or accepted) remains on disk; no ordinal consumed.
    assert _ordinal_paths(store) == []
    assert not _staging_path(store).exists()
    entries = _history_entries(store)
    assert entries[-1]["outcome"] == "rejected"
    assert entries[-1]["ordinal"] is None
    assert "'fribbly' is not a defined DSL term" in entries[-1]["reason"]


def test_needs_clarification_via_revise_also_maps_to_the_distinct_turn_tag(tmp_path, monkeypatch):
    _refuse_validate_scene(monkeypatch)
    adapter = FakeModelAdapter(
        result=ModelError(
            kind="needs_clarification", message="redder and greener are contradictory"
        )
    )
    store = _make_store(tmp_path)

    result = run_turn(
        "make it redder and greener",
        "object Prior:\n  val scene = Scene()\n",
        VALID_MANIFEST,
        VALID_CORPUS,
        adapter,
        store,
        _SCRIPT_PATH,
    )

    assert result.tag == "needs_clarification"
    assert result.messages == ["redder and greener are contradictory"]
    assert _ordinal_paths(store) == []
    assert not _staging_path(store).exists()
    entries = _history_entries(store)
    assert entries[-1]["outcome"] == "rejected"


# --- usability review 2026-09 (F16, msa#3): unsupported outcome ----------------------------


def test_unsupported_maps_to_its_own_distinct_turn_tag_not_needs_clarification(tmp_path, monkeypatch):
    _refuse_validate_scene(monkeypatch)
    adapter = FakeModelAdapter(
        result=ModelError(
            kind="unsupported", message="no glow or halo exists -- nearest: an emissive surface"
        )
    )
    store = _make_store(tmp_path)

    result = run_turn(
        "give it a glowing halo", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH
    )

    assert result.tag == "unsupported"
    assert result.tag != "needs_clarification"
    assert result.tag != "generation_failed"
    assert result.messages == ["no glow or halo exists -- nearest: an emissive surface"]
    assert _ordinal_paths(store) == []
    assert not _staging_path(store).exists()
    entries = _history_entries(store)
    assert entries[-1]["outcome"] == "rejected"


def test_generation_timeout_via_revise_maps_to_a_distinct_turn_tag_not_generation_failed(
    tmp_path, monkeypatch
):
    # The existing generation-timeout test only covers the generate()/prior_scene=None path
    # -- mirrors tests/test_generation.py testing both generate() and revise() for the same
    # mapping (core/generation.py's _model_error_to_generation_error is shared by both).
    _refuse_validate_scene(monkeypatch)
    adapter = FakeModelAdapter(result=ModelError(kind="timeout", message="model call timed out"))
    store = _make_store(tmp_path)

    result = run_turn(
        "change it",
        "object Prior:\n  val scene = Scene()\n",
        VALID_MANIFEST,
        VALID_CORPUS,
        adapter,
        store,
        _SCRIPT_PATH,
    )

    assert result.tag == "generation_timeout"
    assert result.tag != "generation_failed"
    assert result.messages == ["model call timed out"]
    assert _ordinal_paths(store) == []
    assert not _staging_path(store).exists()
    entries = _history_entries(store)
    assert entries[-1]["outcome"] == "rejected"


# --- revise() path: prior_scene is not None -------------------------------------------------


def test_prior_scene_present_uses_revise_not_generate(tmp_path, monkeypatch):
    adapter = FakeModelAdapter(result=CLEAN_SCENE_TEXT)
    store = _make_store(tmp_path)

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        return ValidationResult(tag="ok", messages=[], findings=[], scene=str(scene_file))

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    result = run_turn(
        "change it",
        "object Prior:\n  val scene = Scene()\n",
        VALID_MANIFEST,
        VALID_CORPUS,
        adapter,
        store,
        _SCRIPT_PATH,
    )

    assert result.tag == "accepted"
    # revise()'s user prompt carries the prior scene verbatim -- generate()'s does not.
    assert "object Prior" in adapter.requests[0].user_prompt


# --- Patch-level fixes (post-review) --------------------------------------------------------


def test_non_ok_tag_with_empty_messages_and_findings_falls_back_to_tag_string(tmp_path, monkeypatch):
    # A bare "refused" (or any non-"ok" tag) with neither `messages` nor `findings`
    # populated must still leave `TurnResult.messages` non-empty -- the module's own
    # docstring claims `messages` is "always populated with at least one human-readable
    # string on any non-accepted tag."
    adapter = FakeModelAdapter(result=CLEAN_SCENE_TEXT)
    store = _make_store(tmp_path)

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        return ValidationResult(tag="refused", messages=[], findings=[])

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    result = run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH
    )

    assert result.tag == "refused"
    assert result.messages == ["refused"]
    entries = _history_entries(store)
    assert entries[-1]["reason"] == "refused"


def test_run_turn_forwards_a_non_default_timeout_to_validate_scene(tmp_path, monkeypatch):
    adapter = FakeModelAdapter(result=CLEAN_SCENE_TEXT)
    store = _make_store(tmp_path)
    observed = {}

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        observed["timeout"] = timeout
        return ValidationResult(tag="ok", messages=[], findings=[], scene=str(scene_file))

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    run_turn(
        "make a scene",
        None,
        VALID_MANIFEST,
        VALID_CORPUS,
        adapter,
        store,
        _SCRIPT_PATH,
        timeout=42.5,
    )

    assert observed["timeout"] == 42.5


def test_run_turn_forwards_a_non_default_image_to_validate_scene(tmp_path, monkeypatch):
    adapter = FakeModelAdapter(result=CLEAN_SCENE_TEXT)
    store = _make_store(tmp_path)
    observed = {}

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        observed["image"] = image
        return ValidationResult(tag="ok", messages=[], findings=[], scene=str(scene_file))

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    run_turn(
        "make a scene",
        None,
        VALID_MANIFEST,
        VALID_CORPUS,
        adapter,
        store,
        _SCRIPT_PATH,
        image="base64-image-data",
    )

    assert observed["image"] == "base64-image-data"


def test_store_accept_failure_is_reported_as_storage_failed_not_raised(tmp_path, monkeypatch):
    # store.accept() can raise SceneStoreError after exhausting its ordinal-claim retries
    # under contention (documented on SceneStore.accept()) -- run_turn() must never let
    # that propagate.
    adapter = FakeModelAdapter(result=CLEAN_SCENE_TEXT)
    store = _make_store(tmp_path)

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        return ValidationResult(tag="ok", messages=[], findings=[], scene=str(scene_file))

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    def failing_accept(self, scene_text, prompt, readback_summary=None):
        raise SceneStoreError("ordinal-claim retries exhausted")

    monkeypatch.setattr(SceneStore, "accept", failing_accept)

    result = run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH
    )

    assert result.tag == "storage_failed"
    assert any("ordinal-claim retries exhausted" in m for m in result.messages)
    assert result.ordinal is None
    assert _ordinal_paths(store) == []
    assert not _staging_path(store).exists()
    entries = _history_entries(store)
    assert entries[-1]["outcome"] == "rejected"


def test_record_rejected_failure_is_folded_into_messages_not_raised(tmp_path, monkeypatch):
    # store.record_rejected() could itself raise (e.g. an I/O error inside SceneStore) --
    # run_turn() must fold both the original rejection reason and the storage failure into
    # the returned TurnResult's messages, never let the exception propagate.
    _refuse_validate_scene(monkeypatch)
    adapter = FakeModelAdapter(result=SCENE_TEXT_WITH_TODO)
    store = _make_store(tmp_path)

    def failing_record_rejected(self, prompt, reason, scene_text=None):
        raise SceneStoreError("history.jsonl append failed: disk full")

    monkeypatch.setattr(SceneStore, "record_rejected", failing_record_rejected)

    result = run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH
    )

    assert result.tag == "local_finding"
    assert any("TODO" in m for m in result.messages)
    assert any("history.jsonl append failed" in m for m in result.messages)


def test_staging_file_write_failure_is_reported_as_storage_failed_not_raised(tmp_path, monkeypatch):
    # write_text() itself can raise OSError (disk full, permission error) -- run_turn()
    # must not let that propagate uncaught.
    _refuse_validate_scene(monkeypatch)
    adapter = FakeModelAdapter(result=CLEAN_SCENE_TEXT)
    store = _make_store(tmp_path)

    import pathlib

    def failing_write_text(self, data, encoding=None, errors=None, newline=None):
        raise OSError("disk full")

    monkeypatch.setattr(pathlib.Path, "write_text", failing_write_text)

    result = run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH
    )

    assert result.tag == "storage_failed"
    assert any("disk full" in m for m in result.messages)
    assert _ordinal_paths(store) == []


def test_multiple_local_gauntlet_checks_fire_together(tmp_path, monkeypatch):
    # The module's own comment claims findings from all four gauntlet.check_*() stages are
    # "aggregated together ... so a rejected turn's messages/findings report everything
    # wrong with the candidate at once" -- trip clean_code.py's placeholder check and
    # resource_bounds.py's ceiling check simultaneously and confirm both show up.
    _refuse_validate_scene(monkeypatch)
    scene_text = (
        "object Simple:\n"
        "  val scene = Scene(objects = List(Sponge(level = 50f))) // TODO fix this\n"
    )
    adapter = FakeModelAdapter(result=scene_text)
    store = _make_store(tmp_path)

    result = run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH
    )

    assert result.tag == "local_finding"
    stages = {finding.stage for finding in result.findings}
    assert "clean_code" in stages
    assert "resource_bounds" in stages
    assert len(result.findings) >= 2


def test_generation_failure_via_revise_short_circuits_before_any_local_check_or_renderer_call(
    tmp_path, monkeypatch
):
    # The existing generation-failure test only covers the generate()/prior_scene=None path
    # -- this covers the revise() path (prior_scene is not None).
    _refuse_validate_scene(monkeypatch)
    adapter = FakeModelAdapter(result=ModelError(kind="call_failed", message="model unreachable"))
    store = _make_store(tmp_path)

    result = run_turn(
        "change it",
        "object Prior:\n  val scene = Scene()\n",
        VALID_MANIFEST,
        VALID_CORPUS,
        adapter,
        store,
        _SCRIPT_PATH,
    )

    assert result.tag == "generation_failed"
    assert result.messages == ["model unreachable"]
    assert _ordinal_paths(store) == []
    assert not _staging_path(store).exists()
    entries = _history_entries(store)
    assert entries[-1]["outcome"] == "rejected"


def test_staging_file_content_matches_candidate_scene_text_when_validate_scene_is_invoked(
    tmp_path, monkeypatch
):
    # Every existing test only asserts the staging file is gone *after* run_turn returns --
    # this captures its content at the moment validate_scene() is actually invoked.
    adapter = FakeModelAdapter(result=CLEAN_SCENE_TEXT)
    store = _make_store(tmp_path)
    observed_content = {}

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        from pathlib import Path

        observed_content["text"] = Path(scene_file).read_text(encoding="utf-8")
        return ValidationResult(tag="ok", messages=[], findings=[], scene=str(scene_file))

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    run_turn("make a scene", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH)

    assert observed_content["text"] == CLEAN_SCENE_TEXT


# --- Live status line (story 12): on_stage fires at each stage transition, never skipped ---
# and never fired for a stage that's short-circuited past.


def test_on_stage_fires_generating_validating_reading_back_in_order_on_accepted_turn(
    tmp_path, monkeypatch
):
    adapter = FakeModelAdapter(result=CLEAN_SCENE_TEXT)
    store = _make_store(tmp_path)

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        return ValidationResult(tag="ok", messages=[], findings=[], scene=str(scene_file))

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    stages: List[str] = []
    result = run_turn(
        "make a scene",
        None,
        VALID_MANIFEST,
        VALID_CORPUS,
        adapter,
        store,
        _SCRIPT_PATH,
        on_stage=stages.append,
    )

    assert result.tag == "accepted"
    assert stages == ["generating", "validating", "reading back"]


def test_on_stage_fires_generating_only_when_generation_fails(tmp_path, monkeypatch):
    _refuse_validate_scene(monkeypatch)
    adapter = FakeModelAdapter(result=ModelError(kind="call_failed", message="model unreachable"))
    store = _make_store(tmp_path)

    stages: List[str] = []
    result = run_turn(
        "make a scene",
        None,
        VALID_MANIFEST,
        VALID_CORPUS,
        adapter,
        store,
        _SCRIPT_PATH,
        on_stage=stages.append,
    )

    assert result.tag == "generation_failed"
    assert stages == ["generating"]


def test_on_stage_never_fires_reading_back_on_local_finding(tmp_path, monkeypatch):
    _refuse_validate_scene(monkeypatch)
    adapter = FakeModelAdapter(result=SCENE_TEXT_WITH_TODO)
    store = _make_store(tmp_path)

    stages: List[str] = []
    result = run_turn(
        "make a scene",
        None,
        VALID_MANIFEST,
        VALID_CORPUS,
        adapter,
        store,
        _SCRIPT_PATH,
        on_stage=stages.append,
        repair_rounds=0,
    )

    assert result.tag == "local_finding"
    assert stages == ["generating", "validating"]


def test_on_stage_never_fires_reading_back_on_renderer_rejection(tmp_path, monkeypatch):
    adapter = FakeModelAdapter(result=CLEAN_SCENE_TEXT)
    store = _make_store(tmp_path)

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        return ValidationResult(tag="compile_errors", messages=["renderer says no"], findings=[])

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    stages: List[str] = []
    result = run_turn(
        "make a scene",
        None,
        VALID_MANIFEST,
        VALID_CORPUS,
        adapter,
        store,
        _SCRIPT_PATH,
        on_stage=stages.append,
        repair_rounds=0,
    )

    assert result.tag == "compile_errors"
    assert stages == ["generating", "validating"]


def test_on_stage_omitted_is_a_no_op_and_behaves_exactly_as_before(tmp_path, monkeypatch):
    # Boundaries & Constraints: "Defaults to None (a no-op) so every existing caller/test is
    # unaffected without modification." -- no TypeError, no stray output, same TurnResult as
    # every pre-story-12 test already asserts for this exact scenario.
    adapter = FakeModelAdapter(result=CLEAN_SCENE_TEXT)
    store = _make_store(tmp_path)

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        return ValidationResult(tag="ok", messages=[], findings=[], scene=str(scene_file))

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    result = run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH
    )

    assert result.tag == "accepted"
    assert result.ordinal == 1


# --- Patch-level fixes (post-review, story 12) ----------------------------------------------


def test_on_stage_exception_does_not_abort_turn_and_result_is_still_correct(
    tmp_path, monkeypatch
):
    # An on_stage callback's only job is cosmetic reporting -- a raise from it (or from a
    # non-callable value) must never abort a turn that had otherwise succeeded up to that
    # point.
    adapter = FakeModelAdapter(result=CLEAN_SCENE_TEXT)
    store = _make_store(tmp_path)

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        return ValidationResult(tag="ok", messages=[], findings=[], scene=str(scene_file))

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    calls: List[str] = []

    def _raising_on_stage(stage: str) -> None:
        calls.append(stage)
        if len(calls) == 1:
            raise RuntimeError("boom: rendering the status line failed")

    result = run_turn(
        "make a scene",
        None,
        VALID_MANIFEST,
        VALID_CORPUS,
        adapter,
        store,
        _SCRIPT_PATH,
        on_stage=_raising_on_stage,
    )

    assert result.tag == "accepted"
    assert result.ordinal == 1
    assert result.readback_summary == CLEAN_SCENE_TEXT.strip()
    # All three stages were still attempted, despite the first call raising.
    assert calls == ["generating", "validating", "reading back"]


def test_on_stage_sequence_is_exactly_three_stages_on_readback_failure(tmp_path, monkeypatch):
    # Previously untested path: the ReadbackError branch (rejected, not partially accepted)
    # must still fire on_stage for all three stages, in order, never re-fired, never altered.
    adapter = _SequencedModelAdapter(
        results=[CLEAN_SCENE_TEXT, ModelError(kind="call_failed", message="readback model down")]
    )
    store = _make_store(tmp_path)

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        return ValidationResult(tag="ok", messages=[], findings=[], scene=str(scene_file))

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    stages: List[str] = []
    result = run_turn(
        "make a scene",
        None,
        VALID_MANIFEST,
        VALID_CORPUS,
        adapter,
        store,
        _SCRIPT_PATH,
        on_stage=stages.append,
    )

    assert result.tag == "readback_failed"
    assert stages == ["generating", "validating", "reading back"]


def test_on_stage_never_fires_reading_back_on_staging_write_failure(tmp_path, monkeypatch):
    # Two independent reviewers flagged this exact path as untested and a real
    # silent-regression risk: a pure storage failure (the staging file write raises
    # OSError) must never fire "reading back" -- nothing would catch a future reordering
    # of the write/emit calls that made it fire spuriously.
    _refuse_validate_scene(monkeypatch)
    adapter = FakeModelAdapter(result=CLEAN_SCENE_TEXT)
    store = _make_store(tmp_path)

    import pathlib

    def failing_write_text(self, data, encoding=None, errors=None, newline=None):
        raise OSError("disk full")

    monkeypatch.setattr(pathlib.Path, "write_text", failing_write_text)

    stages: List[str] = []
    result = run_turn(
        "make a scene",
        None,
        VALID_MANIFEST,
        VALID_CORPUS,
        adapter,
        store,
        _SCRIPT_PATH,
        on_stage=stages.append,
    )

    assert result.tag == "storage_failed"
    assert stages == ["generating", "validating"]


def test_on_stage_never_fires_reading_back_on_validation_error(tmp_path, monkeypatch):
    # Same reviewers found this branch untested too: validate_scene() returning a
    # ValidationError (not a ValidationResult with a non-"ok" tag -- a structurally
    # distinct rejection path) must also never fire "reading back".
    adapter = FakeModelAdapter(result=CLEAN_SCENE_TEXT)
    store = _make_store(tmp_path)

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        return ValidationError(kind="timeout", message="renderer subprocess timed out")

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    stages: List[str] = []
    result = run_turn(
        "make a scene",
        None,
        VALID_MANIFEST,
        VALID_CORPUS,
        adapter,
        store,
        _SCRIPT_PATH,
        on_stage=stages.append,
    )

    assert result.tag == "timeout"
    assert stages == ["generating", "validating"]


# ============================================================================================
# check_hand_edit() -- story 17: hand-edit fallback, lint-gated and ordinal-assigned
#
# One test per frozen I/O & Edge-Case Matrix row, plus the "accepted edit becomes prior_scene
# for the next turn" row (exercised end to end via a real run_turn() call using revise()).
# ============================================================================================


def _refuse_local_checks(monkeypatch) -> None:
    """Fails the test loudly if _run_local_checks() is ever invoked -- used to prove
    check_hand_edit() never runs the lint gate when disk matches known_scene (or when there
    is nothing to compare)."""

    def _boom(*args, **kwargs):
        raise AssertionError("_run_local_checks() must not be called on this path")

    monkeypatch.setattr(turn_module, "_run_local_checks", _boom)


def test_check_hand_edit_no_prior_scene_and_empty_disk_returns_none(tmp_path, monkeypatch):
    _refuse_local_checks(monkeypatch)
    store = _make_store(tmp_path)

    result = check_hand_edit(store, None)

    assert result is None


def test_check_hand_edit_disk_matches_known_scene_returns_none_no_lint_check(
    tmp_path, monkeypatch
):
    store = _make_store(tmp_path)
    store.accept(CLEAN_SCENE_TEXT, "seed turn")
    _refuse_local_checks(monkeypatch)

    result = check_hand_edit(store, CLEAN_SCENE_TEXT)

    assert result is None


def test_check_hand_edit_clean_edit_is_accepted_under_new_ordinal(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    original_text = "object Old:\n  val scene = Scene()\n"
    store.accept(original_text, "seed turn")
    # Simulate an out-of-band hand edit: overwrite the accepted ordinal file directly on
    # disk, bypassing store.accept() entirely -- exactly what a user's editor would do.
    edited_text = "object New:\n  val scene = Scene()\n"
    (store.session_dir / "001.scala").write_text(edited_text, encoding="utf-8")

    result = check_hand_edit(store, original_text)

    assert isinstance(result, TurnResult)
    assert result.tag == "accepted"
    assert result.ordinal == 2
    # A brand-new ordinal was written -- the edited file itself (001.scala) was never
    # touched/renamed (AD-8: never an in-place mutation).
    assert _ordinal_paths(store) == [
        store.session_dir / "001.scala",
        store.session_dir / "002.scala",
    ]
    assert store.current_scene() == edited_text
    entries = _history_entries(store)
    assert entries[-1]["outcome"] == "accepted"
    assert entries[-1]["ordinal"] == 2
    assert entries[-1]["prompt"] == "<hand-edit>"


def test_check_hand_edit_dirty_edit_is_rejected_naming_the_violation(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    store.accept(CLEAN_SCENE_TEXT, "seed turn")
    (store.session_dir / "001.scala").write_text(SCENE_TEXT_WITH_TODO, encoding="utf-8")

    result = check_hand_edit(store, CLEAN_SCENE_TEXT)

    assert result.tag == "hand_edit_rejected"
    assert result.findings
    assert any("TODO" in f.message for f in result.findings)
    assert any("TODO" in m for m in result.messages)
    # No new ordinal was consumed -- the failing edit is left exactly where the user put it,
    # never promoted, never rewritten.
    assert _ordinal_paths(store) == [store.session_dir / "001.scala"]
    # Review round, patch-level fix: a rejected hand edit now DOES get a history.jsonl entry
    # (matching every other rejection path's audit trail) -- the seed turn's accepted entry,
    # plus one new rejected entry naming the violation via the synthetic hand-edit prompt.
    entries = _history_entries(store)
    assert len(entries) == 2
    assert entries[-1]["outcome"] == "rejected"
    assert entries[-1]["ordinal"] is None
    assert entries[-1]["prompt"] == "<hand-edit>"
    assert "TODO" in entries[-1]["reason"]
    assert result.ordinal is None


def test_check_hand_edit_current_scene_read_failure_is_reported_as_storage_failed_not_raised(
    tmp_path, monkeypatch
):
    # Review round, patch-level fix: check_hand_edit()'s own store.current_scene() read was
    # previously unguarded -- only the later store.accept() call's SceneStoreError was caught.
    # A failure reading current_scene() itself (e.g. the session directory became
    # inaccessible) must also be reported as "storage_failed", never an unhandled
    # SceneStoreError escaping this never-raises function.
    store = _make_store(tmp_path)
    store.accept(CLEAN_SCENE_TEXT, "seed turn")

    def failing_current_scene(self):
        raise SceneStoreError("session directory became inaccessible")

    monkeypatch.setattr(SceneStore, "current_scene", failing_current_scene)

    result = check_hand_edit(store, CLEAN_SCENE_TEXT)

    assert result.tag == "storage_failed"
    assert any("session directory became inaccessible" in m for m in result.messages)
    assert result.ordinal is None


def test_check_hand_edit_accepted_edit_becomes_prior_scene_for_the_next_turn(
    tmp_path, monkeypatch
):
    # I/O & Edge-Case Matrix: "the real turn's run_turn() call uses the newly-accepted
    # content as prior_scene, not the pre-edit value."
    store = _make_store(tmp_path)
    original_text = "object Old:\n  val scene = Scene()\n"
    store.accept(original_text, "seed turn")
    edited_text = "object New:\n  val scene = Scene()\n"
    (store.session_dir / "001.scala").write_text(edited_text, encoding="utf-8")

    hand_edit_result = check_hand_edit(store, original_text)
    assert hand_edit_result.tag == "accepted"

    new_prior_scene = store.current_scene()
    assert new_prior_scene == edited_text

    adapter = FakeModelAdapter(result=CLEAN_SCENE_TEXT)

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        return ValidationResult(tag="ok", messages=[], findings=[], scene=str(scene_file))

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    run_turn(
        "change it", new_prior_scene, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH
    )

    # revise()'s user prompt carries the prior scene verbatim -- proving run_turn() was
    # handed the newly-promoted hand-edited content, not the pre-edit value.
    assert "object New" in adapter.requests[0].user_prompt


def test_check_hand_edit_accept_failure_is_reported_as_storage_failed_not_raised(
    tmp_path, monkeypatch
):
    store = _make_store(tmp_path)
    original_text = "object Old:\n  val scene = Scene()\n"
    store.accept(original_text, "seed turn")
    edited_text = "object New:\n  val scene = Scene()\n"
    (store.session_dir / "001.scala").write_text(edited_text, encoding="utf-8")

    def failing_accept(self, scene_text, prompt, readback_summary=None):
        raise SceneStoreError("ordinal-claim retries exhausted")

    monkeypatch.setattr(SceneStore, "accept", failing_accept)

    result = check_hand_edit(store, original_text)

    assert result.tag == "storage_failed"
    assert any("ordinal-claim retries exhausted" in m for m in result.messages)
    assert result.ordinal is None


# --- usability review 2026-09 (F8): warn on an unrequested move/material change ---------------


def test_accepted_revise_turn_warns_about_a_moved_object_the_request_did_not_ask_for(
    tmp_path, monkeypatch
):
    old_scene = "object Old:\n  val scene = Scene(objects = List(Sphere(pos = Vec3(0f, 0f, 0f))))\n"
    new_scene = "object Old:\n  val scene = Scene(objects = List(Sphere(pos = Vec3(3f, 0f, 0f))))\n"
    adapter = FakeModelAdapter(result=new_scene)
    store = _make_store(tmp_path)

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        return ValidationResult(tag="ok", messages=[], findings=[], scene=str(scene_file))

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    result = run_turn(
        "make it red", old_scene, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH
    )

    assert result.tag == "accepted"
    assert len(result.warnings) == 1
    assert "Sphere" in result.warnings[0]


def test_accepted_turn_warns_when_an_orb_is_hidden_inside_an_opaque_cube(tmp_path, monkeypatch):
    # Usability review 2026-09 (F23) -- runs on generate() too, not just revise(), since
    # occlusion is a property of the current scene, not a before/after diff. A cube, not a
    # sponge: a sponge has holes and never occludes (F78).
    scene = (
        "object Hidden:\n  val scene = Scene(objects = List(\n"
        "    Cube(pos = Vec3(0f, 0f, 0f), size = 5f, material = Some(Material.Chrome)),\n"
        "    Sphere(pos = Vec3(0f, 0f, 0f), size = 0.5f)\n"
        "  ))\n"
    )
    adapter = FakeModelAdapter(result=scene)
    store = _make_store(tmp_path)

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        return ValidationResult(tag="ok", messages=[], findings=[], scene=str(scene_file))

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    result = run_turn(
        "put a small orb in the cube", None, VALID_MANIFEST, VALID_CORPUS, adapter, store,
        _SCRIPT_PATH,
    )

    assert result.tag == "accepted"
    assert len(result.warnings) == 1
    assert "Sphere" in result.warnings[0] and "Cube" in result.warnings[0]


def test_no_occlusion_warning_when_the_containing_object_is_glass(tmp_path, monkeypatch):
    scene = (
        "object NotHidden:\n  val scene = Scene(objects = List(\n"
        "    Sponge(pos = Vec3(0f, 0f, 0f), size = 5f, material = Some(Material.Glass)),\n"
        "    Sphere(pos = Vec3(0f, 0f, 0f), size = 0.5f)\n"
        "  ))\n"
    )
    adapter = FakeModelAdapter(result=scene)
    store = _make_store(tmp_path)

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        return ValidationResult(tag="ok", messages=[], findings=[], scene=str(scene_file))

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    result = run_turn(
        "put a small orb in the glass sponge", None, VALID_MANIFEST, VALID_CORPUS, adapter,
        store, _SCRIPT_PATH,
    )

    assert result.tag == "accepted"
    assert result.warnings == []


def test_accepted_first_turn_has_no_warnings_no_prior_scene_to_diff_against(tmp_path, monkeypatch):
    adapter = FakeModelAdapter(result=CLEAN_SCENE_TEXT)
    store = _make_store(tmp_path)

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        return ValidationResult(tag="ok", messages=[], findings=[], scene=str(scene_file))

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    result = run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH
    )

    assert result.tag == "accepted"
    assert result.warnings == []


# --- usability review 2026-09 (F29): report settings a turn dropped ---------------------------


_COLOURED_SPONGE = (
    "Sponge(level = 2f, color = Some(Color(\"#AAAAAA\")), proceduralType = 8, "
    "proceduralScale = 0.399f)"
)


def test_removed_properties_names_what_the_new_scene_no_longer_sets():
    assert removed_properties(_COLOURED_SPONGE, "Sponge(level = 2f, material = Some(Glass))") == [
        "color",
        "proceduralScale",
        "proceduralType",
    ]


def test_removed_properties_is_empty_for_a_first_scene_or_an_unchanged_one():
    assert removed_properties(None, _COLOURED_SPONGE) == []
    assert removed_properties(_COLOURED_SPONGE, _COLOURED_SPONGE) == []


def test_removed_properties_ignores_comparisons():
    assert removed_properties("if level == 2 then x", "x") == []


def test_a_turn_that_returns_the_current_scene_is_no_change_not_a_new_turn(tmp_path, monkeypatch):
    # F76 (recurrence of F56): "keep them like that" came back as the same file and was shown
    # as an accepted turn with a readback, as if something had been done.
    prior = "object S:\n  val scene = Scene(objects = List(Sphere(size = 1f)))\n"
    adapter = FakeModelAdapter(result=prior.replace("\n  val", "\n\n  val"))
    store = _make_store(tmp_path)

    def fail_validate(*args, **kwargs):
        raise AssertionError("an unchanged scene must not be validated again")

    monkeypatch.setattr(turn_module, "validate_scene", fail_validate)

    result = run_turn(
        "keep them like that", prior, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH,
    )

    assert result.tag == "unchanged"
    assert result.ordinal is None
    assert "no change" in result.messages[0].lower()


def test_removed_properties_ignores_definitions():
    # F75: turning `val scene = ...` into `def scene(t: Float) = ...` is not "removed scene".
    before = "val scene = Scene(objects = List())"
    after = "def scene(t: Float): Scene = Scene(objects = List())"

    assert removed_properties(before, after) == []


def test_accepted_turn_composes_glass_on_a_level_2_tesseract_sponge(tmp_path, monkeypatch):
    # Usability review 2026-09, session 2 (#4c/F55, msa#13): the request names glass, so the
    # turn composes it. The caveat that it would look chaotic went with the sponge's internal
    # walls (menger#202).
    scene = (
        "object GlassSponge:\n  val scene = Scene(objects = List(\n"
        "    TesseractSponge(level = 2f,\n"
        "      material = Some(Material.Glass))\n"
        "  ))\n"
    )
    adapter = FakeModelAdapter(result=scene)
    store = _make_store(tmp_path)

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        return ValidationResult(tag="ok", messages=[], findings=[], scene=str(scene_file))

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)

    result = run_turn(
        "a glass tesseract sponge at level 2", None, VALID_MANIFEST, VALID_CORPUS, adapter,
        store, _SCRIPT_PATH,
    )

    assert result.tag == "accepted"
    assert not any("chaotic" in w for w in result.warnings)


# --- Usability review 2026-09, session 2 (F47, msa#16): bounded, visible self-repair -----
# PRD FR-7 amendment 2026-10-02: at most 2 repair rounds on a compile/lint failure.


@dataclass
class _SequenceAdapter:
    """Returns its scripted results in order (the last one repeats)."""

    results: List[ModelResult]
    requests: List[ModelRequest] = None  # type: ignore[assignment]

    def complete(self, request: ModelRequest) -> ModelResult:
        if self.requests is None:
            self.requests = []
        self.requests.append(request)
        return self.results[min(len(self.requests) - 1, len(self.results) - 1)]


def _validator_sequence(monkeypatch, tags: List[str]) -> None:
    calls = []

    def fake(*a, **kw):
        calls.append(1)
        tag = tags[min(len(calls) - 1, len(tags) - 1)]
        return ValidationResult(tag=tag, messages=[] if tag == "ok" else ["missing ')'"], findings=[])

    monkeypatch.setattr(turn_module, "validate_scene", fake)
    monkeypatch.setattr(turn_module, "semantic_readback", lambda *a, **kw: "a simple scene")


# Distinct repair answers: a repair that returns the same scene ends the loop at once (F100).
def _repaired(i: int) -> str:
    return CLEAN_SCENE_TEXT.replace("Scene()", f"Scene() // repair {i}")


def test_a_compile_error_is_repaired_with_the_error_fed_back(tmp_path, monkeypatch):
    _validator_sequence(monkeypatch, ["compile_errors", "ok"])
    adapter = _SequenceAdapter([CLEAN_SCENE_TEXT, _repaired(1)])
    store = _make_store(tmp_path)
    stages: List[str] = []

    result = run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH,
        on_stage=stages.append, repair_rounds=2,
    )

    assert result.tag == "accepted"
    assert len(adapter.requests) == 2
    assert "missing ')'" in adapter.requests[1].user_prompt
    assert "repairing (compile errors)" in stages
    assert (store.session_dir / "rejected-001.scala").exists()


def test_repair_stops_after_the_bound_and_keeps_every_candidate(tmp_path, monkeypatch):
    _validator_sequence(monkeypatch, ["compile_errors"])
    adapter = _SequenceAdapter([CLEAN_SCENE_TEXT, _repaired(1), _repaired(2)])
    store = _make_store(tmp_path)

    result = run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH,
        repair_rounds=2,
    )

    assert result.tag == "compile_errors"
    assert len(adapter.requests) == 3
    assert [p.name for p in sorted(store.session_dir.glob("rejected-*.scala"))] == [
        "rejected-001.scala", "rejected-002.scala", "rejected-003.scala",
    ]


def test_a_local_finding_is_repaired_too(tmp_path, monkeypatch):
    _validator_sequence(monkeypatch, ["ok"])
    adapter = _SequenceAdapter([SCENE_TEXT_WITH_TODO, CLEAN_SCENE_TEXT])
    store = _make_store(tmp_path)

    result = run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH,
        repair_rounds=2,
    )

    assert result.tag == "accepted"
    assert len(adapter.requests) == 2


def test_a_refusal_is_never_repaired(tmp_path, monkeypatch):
    _validator_sequence(monkeypatch, ["refused"])
    adapter = _SequenceAdapter([CLEAN_SCENE_TEXT])
    store = _make_store(tmp_path)

    result = run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH,
        repair_rounds=2,
    )

    assert result.tag == "refused"
    assert len(adapter.requests) == 1


def test_a_repair_that_changes_a_value_says_so(tmp_path, monkeypatch):
    # F60 (session 3): a repair round clamped a requested level 5.8 to 5 without a word.
    _validator_sequence(monkeypatch, ["compile_errors", "ok"])
    first = "object S:\n  val scene = Scene(objects = List(Sponge(level = 5.8f)))\n"
    repaired = "object S:\n  val scene = Scene(objects = List(Sponge(level = 5f)))\n"
    # 5.8 first trips the local level bound (repair 1 -> 5), then the scripted compile error
    # needs a second, different repair (an identical one ends the loop, F100).
    adapter = _SequenceAdapter([first, repaired, repaired.replace("5f)))", "5f))) // fixed")])
    store = _make_store(tmp_path)

    result = run_turn(
        "make it level 5.8", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH,
        repair_rounds=2,
    )

    assert result.tag == "accepted"
    assert any(
        "repair" in w and "Sponge level: 5.8 -> 5.0" in w and "missing ')'" in w
        for w in result.warnings
    ), result.warnings


def test_a_repair_that_changes_no_fact_adds_no_warning(tmp_path, monkeypatch):
    _validator_sequence(monkeypatch, ["compile_errors", "ok"])
    adapter = _SequenceAdapter([CLEAN_SCENE_TEXT])
    store = _make_store(tmp_path)

    result = run_turn(
        "make a scene", None, VALID_MANIFEST, VALID_CORPUS, adapter, store, _SCRIPT_PATH,
        repair_rounds=2,
    )

    assert not any("repair" in w for w in result.warnings)


def test_parts_the_scene_could_not_do_are_reported_not_hidden_in_a_comment(tmp_path, monkeypatch):
    # F81 (session 3, Task 8a): the shortfall (no extrusion, no 5D type) was only in the doc
    # comment; the REPL printed nothing.
    _validator_sequence(monkeypatch, ["ok"])
    scene = (
        "// NOT DONE: extrusion along w -- nearest: switch to a Tesseract\n"
        "//   NOT DONE:  a penteract (5D) -- nearest: none, the DSL is 4D at most \n"
        + CLEAN_SCENE_TEXT
    )
    adapter = _SequenceAdapter([scene])
    store = _make_store(tmp_path)

    result = run_turn(
        "extrude it into a penteract", None, VALID_MANIFEST, VALID_CORPUS, adapter, store,
        _SCRIPT_PATH,
    )

    assert result.tag == "accepted"
    assert result.not_done == [
        "extrusion along w -- nearest: switch to a Tesseract",
        "a penteract (5D) -- nearest: none, the DSL is 4D at most",
    ]


# --- usability review 2026-10, session 4 (F91): report each warning and Not done once --------

_HIDDEN_ORB_SCENE = (
    "object Hidden:\n  val scene = Scene(objects = List(\n"
    "    Cube(pos = Vec3(0f, 0f, 0f), size = 5f, material = Some(Material.Chrome)),\n"
    "    Sphere(pos = Vec3(0f, 0f, 0f), size = 0.5f)\n"
    "  ))\n"
)


def test_a_scene_warning_the_previous_scene_had_is_counted_not_repeated(tmp_path, monkeypatch):
    # Session 4, 4.14c: the film warning was printed on 8 turns although nothing about it
    # changed.
    _validator_sequence(monkeypatch, ["ok"])
    store = _make_store(tmp_path)

    result = run_turn(
        "make the orb a little bigger", _HIDDEN_ORB_SCENE, VALID_MANIFEST, VALID_CORPUS,
        _SequenceAdapter([_HIDDEN_ORB_SCENE.replace("size = 0.5f", "size = 0.6f")]), store,
        _SCRIPT_PATH,
    )

    assert result.tag == "accepted"
    assert result.warnings == []
    assert result.carried_over == 1


def test_only_new_not_done_parts_are_reported(tmp_path, monkeypatch):
    _validator_sequence(monkeypatch, ["ok"])
    old_line = "// NOT DONE: a glowing orb -- nearest: an emissive sphere\n"
    new_line = "// NOT DONE: bell-curve falloff -- nearest: nested spheres\n"
    store = _make_store(tmp_path)

    result = run_turn(
        "let the glow fall off like a bell curve", old_line + CLEAN_SCENE_TEXT, VALID_MANIFEST,
        VALID_CORPUS, _SequenceAdapter([old_line + new_line + CLEAN_SCENE_TEXT]), store,
        _SCRIPT_PATH,
    )

    assert result.not_done == ["bell-curve falloff -- nearest: nested spheres"]
    assert result.carried_over == 1


def test_a_not_done_line_whose_nearest_material_is_gone_is_removed(tmp_path, monkeypatch):
    # Session 4, 8b: "nearest: Material.Chrome" was reported on nine turns after chrome and
    # steel had both left the scene.
    _validator_sequence(monkeypatch, ["ok"])
    stale = "// NOT DONE: steel material -- nearest: Material.Chrome (a grey metal)\n"
    kept = "// NOT DONE: ruby material -- nearest: Material.Glass tinted red\n"
    scene = stale + kept + (
        "object Gems:\n  val ruby = Material.Glass\n  val scene = Scene()\n"
    )
    store = _make_store(tmp_path)

    result = run_turn(
        "glass, diamond, ruby, gold", None, VALID_MANIFEST, VALID_CORPUS,
        _SequenceAdapter([scene]), store, _SCRIPT_PATH,
    )

    assert result.stale_not_done == ["steel material -- nearest: Material.Chrome (a grey metal)"]
    assert "steel material" not in store.current_scene()


def test_open_items_lists_everything_still_open_for_a_scene():
    scene = "// NOT DONE: a glowing orb -- nearest: an emissive sphere\n" + _HIDDEN_ORB_SCENE

    warnings, not_done = open_items(scene, VALID_MANIFEST)

    assert len(warnings) == 1 and "Sphere" in warnings[0]
    assert not_done == ["a glowing orb -- nearest: an emissive sphere"]


def test_open_items_uses_the_snapshots_alpha_for_the_occlusion_warning():
    # Issue #65: `/open` passed no snapshots, so it still called a translucent sphere opaque.
    scene = (
        "val a = 0.1f + 0.05f\n"
        "Sphere(pos = (0f, 0f, 0f), size = 2f,\n"
        "  material = Some(Material.Matte.copy(color = Color(1f, 0.45f, 0.05f, a))))\n"
        "Icositetrachoron(pos = (0f, 0f, 0f), size = 0.5f)\n"
    )
    snapshot = {"t": 0, "objects": [
        {"dslType": "Sphere", "pos": [0, 0, 0], "size": 2, "color": None,
         "material": {"color": [1, 0.45, 0.05, 0.15]}},
        {"dslType": "Icositetrachoron", "pos": [0, 0, 0], "size": 0.5, "color": None,
         "material": None},
    ]}

    assert len(open_items(scene, VALID_MANIFEST)[0]) == 1
    assert open_items(scene, VALID_MANIFEST, [snapshot])[0] == []


# --- usability review 2026-10, session 4 (F90, F89): evaluated-value changes and checks -------

_SNAPSHOT_FIXTURES = Path(__file__).parent / "fixtures" / "snapshots"
_REAL_MANIFEST = _json.loads(
    (Path(__file__).resolve().parent.parent / "reference" / "dsl-manifest.json").read_text()
)


def _fixture(name: str) -> dict:
    return _json.loads((_SNAPSHOT_FIXTURES / f"{name}.json").read_text())


def _validator_with_snapshots(monkeypatch, *fixtures: str) -> None:
    """Every validation is ok and returns the next fixture's snapshots (the last repeats)."""
    calls = []

    def fake(*a, **kw):
        calls.append(1)
        data = _fixture(fixtures[min(len(calls) - 1, len(fixtures) - 1)])
        return ValidationResult(
            tag="ok", messages=[], findings=[],
            snapshots=data["snapshots"], camera_path=data["cameraPath"],
        )

    monkeypatch.setattr(turn_module, "validate_scene", fake)
    monkeypatch.setattr(turn_module, "semantic_readback", lambda *a, **kw: "a scene")


def test_value_changes_come_from_the_validator_snapshots(tmp_path, monkeypatch):
    # Session 4 Task 2: the readback said "Nothing the facts cover changed".
    store = _make_store(tmp_path)
    prior = "object A:\n  val scene = Scene()\n"
    ordinal = store.accept(prior, "first")
    store.write_snapshots(ordinal, _fixture("task2-001")["snapshots"])
    _validator_with_snapshots(monkeypatch, "task2-002")

    result = run_turn(
        "slower, and start it already at level 1", prior, _REAL_MANIFEST, VALID_CORPUS,
        _SequenceAdapter(["object A:\n  val scene = Scene() // slower\n"]), store, _SCRIPT_PATH,
    )

    assert result.tag == "accepted"
    assert result.changes == [
        "TesseractSponge level: animated from 0.5 to 2 -> animated from 1 to 2",
        "duration: 10 s -> 20 s",
    ]
    assert store.current_snapshots() == _fixture("task2-002")["snapshots"]


def _validator_with_inline_snapshots(monkeypatch, *snapshot_lists: list) -> None:
    calls = []

    def fake(*a, **kw):
        calls.append(1)
        snapshots = snapshot_lists[min(len(calls) - 1, len(snapshot_lists) - 1)]
        return ValidationResult(tag="ok", messages=[], findings=[], snapshots=snapshots,
                                camera_path=[])

    monkeypatch.setattr(turn_module, "validate_scene", fake)
    monkeypatch.setattr(turn_module, "semantic_readback", lambda *a, **kw: "a scene")


def _hypercube_at(t: float, scale) -> dict:
    return {"t": t, "camera": {"position": [0, 0, 5], "lookAt": [0, 0, 0]}, "lights": [],
            "planes": [], "objects": [{"objectType": "n-cube", "dslType": "Hypercube",
                                       "pos": [0, 0, 0], "size": 1, "projection": None,
                                       "scale": scale}]}


def test_keeping_the_view_repairs_a_scene_that_dropped_the_scale_the_window_shows(
    tmp_path, monkeypatch
):
    # menger result 2.0.0: the window shows the object's `scale` (a Hypercube has no
    # Projection4DSpec). "Keep them like that" must give it back at the window's t.
    store = _make_store(tmp_path)
    prior = "object A:\n  val scene = Scene()\n"
    store.write_snapshots(store.accept(prior, "first"), [_hypercube_at(0, [1, 1, 1, 1, 0.5])])
    dropped = [_hypercube_at(0, None), _hypercube_at(4, None)]
    kept = [_hypercube_at(0, [1, 1, 1, 1, 0.5]), _hypercube_at(4, [1, 1, 1, 1, 0.5])]
    _validator_with_inline_snapshots(monkeypatch, dropped, kept)
    adapter = _SequenceAdapter([
        "object A:\n  val scene = Scene() // kept, scale dropped\n",
        "object A:\n  val scene = Scene() // kept, scale back\n",
    ])
    shown = [("Hypercube", {"scale": [1.0, 1.0, 1.0, 1.0, 0.5]})]

    result = run_turn(
        "ok, keep them like that", prior, _REAL_MANIFEST, VALID_CORPUS, adapter, store,
        _SCRIPT_PATH, repair_rounds=2, window_shown=(2.0, shown),
    )

    assert result.tag == "accepted"
    assert len(adapter.requests) == 2
    assert "the window showed scale x 1, y 1, z 1, w 1, v 0.5 at t = 2 s" in (
        adapter.requests[1].user_prompt)
    assert "the scene now gives x 1, y 1, z 1, w 1, v 1 there" in adapter.requests[1].user_prompt


def test_a_scene_check_finding_gets_a_repair_round(tmp_path, monkeypatch):
    # Session 4, 4.9: green under a kept xyz_rgb_local; the repair drops the procedural. A colour
    # request: a glow over the pattern is kept and marked NOT DONE (session 6, msa#51).
    store = _make_store(tmp_path)
    prior = "object A:\n  val scene = Scene()\n"
    store.write_snapshots(store.accept(prior, "first"), _fixture("t4-015")["snapshots"])
    _validator_with_snapshots(monkeypatch, "t4-016", "t4-015")
    adapter = _SequenceAdapter([
        "object A:\n  val scene = Scene() // green\n",
        "object A:\n  val scene = Scene() // green, no procedural\n",
    ])

    result = run_turn(
        "make the sponge green", prior, _REAL_MANIFEST, VALID_CORPUS, adapter, store,
        _SCRIPT_PATH, repair_rounds=2,
    )

    assert result.tag == "accepted"
    assert len(adapter.requests) == 2
    assert "proceduralType 11" in adapter.requests[1].user_prompt


def test_an_unfixed_scene_check_finding_is_a_warning_not_a_rejection(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    prior = "object A:\n  val scene = Scene()\n"
    store.write_snapshots(store.accept(prior, "first"), _fixture("t4-015")["snapshots"])
    _validator_with_snapshots(monkeypatch, "t4-016")
    same = "object A:\n  val scene = Scene() // green\n"

    result = run_turn(
        "make the sponge green", prior, _REAL_MANIFEST, VALID_CORPUS,
        _SequenceAdapter([same]), store, _SCRIPT_PATH, repair_rounds=2,
    )

    assert result.tag == "accepted"
    assert any("proceduralType 11" in w for w in result.warnings)


def test_a_failed_repair_loop_keeps_the_first_attempts_not_done(tmp_path, monkeypatch):
    # Session 4, 8a turn 7: the penteract decline was lost behind the repair's syntax error.
    _validator_sequence(monkeypatch, ["compile_errors"])
    first = "// NOT DONE: a 5D penteract -- nearest: none, the DSL is 4D\n" + CLEAN_SCENE_TEXT
    adapter = _SequenceAdapter([first, _repaired(1), _repaired(2)])

    result = run_turn(
        "extrude it into a penteract", None, VALID_MANIFEST, VALID_CORPUS, adapter,
        _make_store(tmp_path), _SCRIPT_PATH, repair_rounds=2,
    )

    assert result.tag == "compile_errors"
    assert "The first attempt said: Not done: a 5D penteract -- nearest: none, the DSL is 4D" in result.messages


def test_an_unchanged_scene_gets_one_more_round_that_can_decline(tmp_path, monkeypatch):
    # Session 4, 4.3: an impossible request came back unchanged ("No change made ...
    # rephrase it") instead of declined.
    _validator_sequence(monkeypatch, ["ok"])
    prior = CLEAN_SCENE_TEXT
    adapter = _SequenceAdapter([
        prior,
        ModelError(kind="unsupported", message="pre-projection colouring -- nearest: local colouring"),
    ])

    result = run_turn(
        "colour by the 4D coordinates", prior, VALID_MANIFEST, VALID_CORPUS, adapter,
        _make_store(tmp_path), _SCRIPT_PATH,
    )

    assert result.tag == "unsupported"
    assert "unchanged" in adapter.requests[1].user_prompt
    assert result.messages == ["pre-projection colouring -- nearest: local colouring"]


def test_a_reply_that_only_adds_not_done_gets_a_round_to_compose_the_nearest(
    tmp_path, monkeypatch
):
    # Session 5 (F117, sol 8d92cb2f 018): two NOT DONE lines, nothing changed, accepted.
    _validator_sequence(monkeypatch, ["ok"])
    prior = CLEAN_SCENE_TEXT
    marked = "// NOT DONE: a bell-curve glow -- nearest: nested translucent shells\n" + prior
    adapter = _SequenceAdapter([marked, _repaired(1)])

    result = run_turn(
        "make the glow fall off like a bell curve", prior, VALID_MANIFEST, VALID_CORPUS,
        adapter, _make_store(tmp_path), _SCRIPT_PATH,
    )

    assert "Compose the nearest approximation you named" in adapter.requests[1].user_prompt
    assert result.tag == "accepted"


def test_an_unchanged_scene_that_stays_unchanged_says_no_change_made(tmp_path, monkeypatch):
    _validator_sequence(monkeypatch, ["ok"])

    result = run_turn(
        "keep it as it is", CLEAN_SCENE_TEXT, VALID_MANIFEST, VALID_CORPUS,
        _SequenceAdapter([CLEAN_SCENE_TEXT]), _make_store(tmp_path), _SCRIPT_PATH,
    )

    assert result.tag == "unchanged"


def test_a_not_done_line_without_a_nearest_is_a_note_not_a_ticket(tmp_path, monkeypatch):
    # Session 4, 8b turn 2: a glass caveat filed as "Not done", with a nonsense ticket draft.
    _validator_sequence(monkeypatch, ["ok"])
    scene = (
        "// NOT DONE: diamond, glass on this sponge -- glass renders chaotically; requested as asked\n"
        "// NOT DONE: ruby material -- nearest: red-tinted Glass\n" + CLEAN_SCENE_TEXT
    )

    result = run_turn(
        "glass, diamond, ruby", None, VALID_MANIFEST, VALID_CORPUS, _SequenceAdapter([scene]),
        _make_store(tmp_path), _SCRIPT_PATH,
    )

    assert result.not_done == ["ruby material -- nearest: red-tinted Glass"]
    assert any("glass renders chaotically" in n for n in result.notes)


def test_the_windows_state_reaches_the_model_when_the_request_refers_to_it(tmp_path, monkeypatch):
    # Session 4, 4.12: "keep them like that" had nothing to keep.
    _validator_sequence(monkeypatch, ["ok"])
    adapter = _SequenceAdapter([CLEAN_SCENE_TEXT])

    run_turn(
        "ok, keep them like that", None, VALID_MANIFEST, VALID_CORPUS, adapter,
        _make_store(tmp_path), _SCRIPT_PATH, window_state="4D rotation added in the window: rotXW 30",
    )
    asked = adapter.requests[0].user_prompt

    assert "The render window currently shows: 4D rotation added in the window: rotXW 30" in asked


def test_the_windows_state_is_left_out_of_an_unrelated_request(tmp_path, monkeypatch):
    _validator_sequence(monkeypatch, ["ok"])
    adapter = _SequenceAdapter([CLEAN_SCENE_TEXT])

    run_turn(
        "make it glass", None, VALID_MANIFEST, VALID_CORPUS, adapter, _make_store(tmp_path),
        _SCRIPT_PATH, window_state="rotXW 30",
    )

    assert "render window currently shows" not in adapter.requests[0].user_prompt


# Review 2026-10-14 (menger#88): with a validator configured, a hand edit is sandbox-validated.
def _hand_edited_store(tmp_path):
    store = _make_store(tmp_path)
    store.accept("object Old:\n  val scene = Scene()\n", "seed turn")
    (store.session_dir / "001.scala").write_text("object New:\n  val scene = Scene()\n")
    return store


def test_check_hand_edit_runs_the_sandboxed_validator(tmp_path, monkeypatch):
    seen = []

    def fake_validate_scene(scene_file, script_path, image=None, timeout=None):
        seen.append((Path(scene_file).read_text(), script_path))
        return ValidationResult(tag="lint-findings", messages=["scene-budget: over"], findings=[])

    monkeypatch.setattr(turn_module, "validate_scene", fake_validate_scene)
    store = _hand_edited_store(tmp_path)

    result = check_hand_edit(store, "object Old:\n  val scene = Scene()\n", _SCRIPT_PATH)

    assert seen == [("object New:\n  val scene = Scene()\n", _SCRIPT_PATH)]
    assert result.tag == "hand_edit_rejected"
    assert "scene-budget: over" in result.messages[0]
    assert len(_ordinal_paths(store)) == 1  # not promoted
    assert not (store.session_dir / turn_module._STAGING_FILENAME).exists()


def test_check_hand_edit_promotes_when_the_validator_accepts(tmp_path, monkeypatch):
    monkeypatch.setattr(turn_module, "validate_scene", lambda f, s, image=None, timeout=None:
                        ValidationResult(tag="ok", messages=[], findings=[]))
    store = _hand_edited_store(tmp_path)

    result = check_hand_edit(store, "object Old:\n  val scene = Scene()\n", _SCRIPT_PATH)

    assert result.tag == "accepted" and result.ordinal == 2


# --- session 5 (F104, F105, F109): one clarification per request ----------------------------

_STEEL_MANIFEST = {**VALID_MANIFEST, "materials": [{"name": "Chrome"}]}


def _ok_validator(monkeypatch):
    monkeypatch.setattr(turn_module, "validate_scene", lambda f, s, image=None, timeout=None:
                        ValidationResult(tag="ok", messages=[], findings=[], scene=str(f)))


def test_the_material_hint_is_given_on_the_request_but_not_on_its_answer(tmp_path, monkeypatch):
    _ok_validator(monkeypatch)
    asked = _SequencedModelAdapter(["NEEDS_CLARIFICATION: steel how?"])
    run_turn("make it steel", None, _STEEL_MANIFEST, VALID_CORPUS, asked, _make_store(tmp_path),
             _SCRIPT_PATH)
    assert "no preset for. Unless" in asked.requests[0].user_prompt

    answered = _SequencedModelAdapter([CLEAN_SCENE_TEXT, CLEAN_SCENE_TEXT])
    result = run_turn("make it steel\n\nUser's answer: tinted chrome", None, _STEEL_MANIFEST,
                      VALID_CORPUS, answered, _make_store(tmp_path / "b"), _SCRIPT_PATH,
                      answered=True)
    assert result.tag == "accepted"
    assert "no preset for" not in answered.requests[0].user_prompt


def test_an_undirected_placement_hint_is_given_on_the_request_but_not_on_its_answer(
        tmp_path, monkeypatch):
    # msa#13: "add a 24-cell next to the sponge" was placed somewhere, unasked.
    _ok_validator(monkeypatch)
    asked = _SequencedModelAdapter(["NEEDS_CLARIFICATION: which side?"])
    run_turn("add a sphere next to it", None, VALID_MANIFEST, VALID_CORPUS, asked,
             _make_store(tmp_path), _SCRIPT_PATH)
    assert "without saying on which side" in asked.requests[0].user_prompt

    answered = _SequencedModelAdapter([CLEAN_SCENE_TEXT, CLEAN_SCENE_TEXT])
    run_turn("add a sphere next to it\n\nUser's answer: on its left", None, VALID_MANIFEST,
             VALID_CORPUS, answered, _make_store(tmp_path / "b"), _SCRIPT_PATH, answered=True)
    assert "without saying on which side" not in answered.requests[0].user_prompt


def test_stronger_caustics_are_asked_about_before_any_model_call(tmp_path, monkeypatch):
    # Session 4, 4.15b; live 2026-10-27 the model chose "sharper" even with a hint.
    _ok_validator(monkeypatch)
    model = _SequencedModelAdapter([])
    result = run_turn("make the caustics stronger", None, VALID_MANIFEST, VALID_CORPUS, model,
                      _make_store(tmp_path), _SCRIPT_PATH)
    assert result.tag == "needs_clarification"
    assert "sharper and less noisy" in result.messages[0]
    assert model.requests == []

    answered = _SequencedModelAdapter([CLEAN_SCENE_TEXT, CLEAN_SCENE_TEXT])
    result = run_turn("make the caustics stronger\n\nUser's answer: sharper", None,
                      VALID_MANIFEST, VALID_CORPUS, answered, _make_store(tmp_path / "b"),
                      _SCRIPT_PATH, answered=True)
    assert result.tag == "accepted"


def test_a_second_question_after_an_answer_gets_one_round_that_composes(tmp_path, monkeypatch):
    _ok_validator(monkeypatch)
    adapter = _SequencedModelAdapter(
        ["NEEDS_CLARIFICATION: Copper preset or aluminium?", CLEAN_SCENE_TEXT, CLEAN_SCENE_TEXT]
    )
    result = run_turn("make it aluminium\n\nUser's answer: copper", None, VALID_MANIFEST,
                      VALID_CORPUS, adapter, _make_store(tmp_path), _SCRIPT_PATH, answered=True)
    assert result.tag == "accepted"
    assert "the user has already answered" in adapter.requests[1].user_prompt


def test_an_unusable_reply_gets_one_retry_that_names_the_problem(tmp_path, monkeypatch):
    # msa#57, DeepSeek 2026-12-11: five turns died on a broken fence or an `object` past line 60.
    _ok_validator(monkeypatch)
    adapter = _SequencedModelAdapter(
        ["```scala\npackage examples.dsl\n", CLEAN_SCENE_TEXT, CLEAN_SCENE_TEXT]
    )
    stages: List[str] = []
    result = run_turn("a sphere", None, VALID_MANIFEST, VALID_CORPUS, adapter,
                      _make_store(tmp_path), _SCRIPT_PATH, on_stage=stages.append)
    assert result.tag == "accepted"
    retry = adapter.requests[1].user_prompt
    assert "a sphere" in retry and "malformed code fencing" in retry
    assert stages[:2] == ["generating", "repairing (unusable reply)"]


def test_a_second_unusable_reply_fails_the_turn(tmp_path, monkeypatch):
    _refuse_validate_scene(monkeypatch)
    adapter = _SequencedModelAdapter(["```scala\nbroken", "```scala\nbroken again"])
    result = run_turn("a sphere", None, VALID_MANIFEST, VALID_CORPUS, adapter,
                      _make_store(tmp_path), _SCRIPT_PATH)
    assert result.tag == "generation_failed"
    assert len(adapter.requests) == 2


def test_a_failed_model_call_is_not_retried(tmp_path, monkeypatch):
    _refuse_validate_scene(monkeypatch)
    adapter = _SequencedModelAdapter([ModelError(kind="call_failed", message="down")])
    result = run_turn("a sphere", None, VALID_MANIFEST, VALID_CORPUS, adapter,
                      _make_store(tmp_path), _SCRIPT_PATH)
    assert result.tag == "generation_failed"
    assert len(adapter.requests) == 1


def test_a_question_on_a_fresh_request_is_returned_as_is(tmp_path, monkeypatch):
    _ok_validator(monkeypatch)
    adapter = _SequencedModelAdapter(["NEEDS_CLARIFICATION: which axis?"])
    result = run_turn("rotate it", None, VALID_MANIFEST, VALID_CORPUS, adapter,
                      _make_store(tmp_path), _SCRIPT_PATH)
    assert result.tag == "needs_clarification"
    assert len(adapter.requests) == 1


def test_an_unrepairable_budget_finding_asks_for_a_level(tmp_path, monkeypatch):
    monkeypatch.setattr(turn_module, "validate_scene", lambda f, s, image=None, timeout=None:
                        ValidationResult(tag="lint_findings", findings=[], messages=[
                            "scene-budget: scene over budget: 260112384 triangles in total, "
                            "budget 16000000"]))
    result = run_turn("a tesseract sponge level 3.8", None, VALID_MANIFEST, VALID_CORPUS,
                      FakeModelAdapter(result=CLEAN_SCENE_TEXT), _make_store(tmp_path),
                      _SCRIPT_PATH)
    assert result.tag == "lint_findings"
    assert "260112384" in result.messages[0]
    assert "keeps the level you asked for" in result.messages[-1]
    assert "returned the same scene" not in result.messages[-1]


# --- What a failed repair leaves behind (sprint 38 close review) ---------------------------------

_BROKEN = ValidationResult(tag="compile_errors", messages=["Not found: Sfere"], findings=[])


def _turn_with_repairs(tmp_path, monkeypatch, outcomes, replies):
    """A second turn whose validator gives `outcomes` in order and whose model gives `replies`."""
    store = _make_store(tmp_path)
    prior = "object A:\n  val scene = Scene()\n"
    store.write_snapshots(store.accept(prior, "first"), _fixture("t4-015")["snapshots"])
    left = iter(outcomes)
    monkeypatch.setattr(turn_module, "validate_scene", lambda *a, **kw: next(left))
    monkeypatch.setattr(turn_module, "semantic_readback", lambda *a, **kw: "a green sponge")
    adapter = _SequencedModelAdapter(results=replies)
    return store, run_turn("make the sponge green", prior, _REAL_MANIFEST, VALID_CORPUS, adapter,
                           store, _SCRIPT_PATH, repair_rounds=2)


@pytest.mark.parametrize("error, tag", [
    (ModelError(kind="call_failed", message="rate limited"), "compile_errors"),
    (ModelError(kind="timeout", message="no answer in 300 s"), "generation_timeout"),
])
def test_a_failed_repair_call_is_reported_with_the_error_it_was_to_fix(
    tmp_path, monkeypatch, error, tag
):
    _, result = _turn_with_repairs(tmp_path, monkeypatch, [_BROKEN], [CLEAN_SCENE_TEXT, error])

    assert result.tag == tag
    assert any("Not found: Sfere" in m for m in result.messages)
    assert any(error.message in m for m in result.messages)


@pytest.mark.parametrize("reply, tag", [
    ("UNSUPPORTED: no such object; the nearest is a Sphere", "unsupported"),
    ("NEEDS_CLARIFICATION: which sphere?", "needs_clarification"),
])
def test_the_model_s_own_answer_to_a_repair_request_reaches_the_user(
    tmp_path, monkeypatch, reply, tag
):
    _, result = _turn_with_repairs(tmp_path, monkeypatch, [_BROKEN], [CLEAN_SCENE_TEXT, reply])

    assert result.tag == tag
    assert any("sphere" in m.lower() for m in result.messages)


def _green_with_a_finding():
    """A valid scene with a scene-check finding: green under a kept procedural."""
    return ValidationResult(tag="ok", messages=[], findings=[],
                            snapshots=_fixture("t4-016")["snapshots"], camera_path=[])


@pytest.mark.parametrize("second_repair", [
    "object A:\n  val scene = Scene() // still broken\n",
    ModelError(kind="call_failed", message="rate limited"),
])
def test_a_valid_scene_survives_a_repair_that_breaks_it(tmp_path, monkeypatch, second_repair):
    valid = "object A:\n  val scene = Scene() // green\n"
    broken = "object A:\n  val scene = Scene() // broken\n"

    store, result = _turn_with_repairs(
        tmp_path, monkeypatch, [_green_with_a_finding(), _BROKEN, _BROKEN],
        [valid, broken, second_repair],
    )

    assert result.tag == "accepted"
    assert store.current_scene() == valid
    assert any("proceduralType 11" in w for w in result.warnings)
    assert not any("automatic repair changed" in w for w in result.warnings)
