"""Unit tests for cli.py -- the persistent REPL session story (11), extended by story 21
("render window refresh wiring") for the `refresh_render_window()` call site.

One test per I/O & Edge-Case Matrix row. The REPL loop is fed scripted input (not real
stdin, via a monkeypatched `builtins.input`) and asserted on printed output (`capsys`).
`run_turn()` itself is monkeypatched throughout (Tasks & Acceptance: "run_turn() itself
monkeypatched (already covered by tests/test_turn.py -- no need to re-exercise the
pipeline's internals here)"). `get_model_adapter()` is monkeypatched too, so no test
requires real provider credentials -- construction is stubbed, never exercised.
`refresh_render_window()` is likewise monkeypatched in every test where an accepted turn
occurs but the render-window call itself isn't under test, so no test shells out to a real
(nonexistent) launcher binary."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Callable, List, Optional

import pytest

import cli
import repl.formatting as formatting
from adapters import preflight
from adapters.attestation import Attestation
from adapters.model import MissingAPIKeyError
from adapters.render_window import RenderWindowError, RenderWindowResult, WindowEvent
from adapters.scene_store import SceneStore, SceneStoreError
from core.types import (
    EXPECTED_CORPUS_SCHEMA_VERSION,
    EXPECTED_MANIFEST_SCHEMA_VERSION,
    ConsultError,
    TurnResult,
    ValidationResult,
)
from core.vocabulary import DSL_REVISION

_FAKE_RENDER_LAUNCHER = "/fake/menger/docker/scene-validator/run-render-window.sh"


def _scripted_input(lines: List[str]) -> Callable[..., str]:
    """Returns a fake `input()` that yields `lines` in order, then raises `EOFError` --
    the REPL loop's own exit condition, same as a real terminal's Ctrl-D."""
    it = iter(lines)

    def _fake_input(prompt: str = "") -> str:
        try:
            return next(it)
        except StopIteration:
            raise EOFError from None

    return _fake_input


def _file_names(lines: List[str]) -> List[str]:
    """Shortens the session-file paths the REPL prints ("Turn 1: accepted → /tmp/.../001.scala",
    "Candidate kept: /tmp/.../rejected-001.scala") to the file name, so tests can compare
    whole output lines without the random session directory."""
    return [re.sub(r"(→ |kept: )\S*/", r"\1", line) for line in lines]


def _refuse_run_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails the test loudly if run_turn() is ever invoked -- used on every path that must
    short-circuit before the pipeline is reached (mirrors tests/test_turn.py's
    `_refuse_validate_scene` pattern)."""

    def _boom(*args, **kwargs):
        raise AssertionError("run_turn() must not be called on this path")

    monkeypatch.setattr(cli, "run_turn", _boom)


def _stub_model_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Most tests never need a real model adapter (run_turn() is monkeypatched, so nothing
    ever calls `.complete()` on it) -- stub construction so no test requires a real
    provider's API key."""
    monkeypatch.setattr(cli, "get_model_adapter", lambda: object())


def _refuse_model_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails the test loudly if get_model_adapter() is ever invoked -- used to prove a
    startup check happens strictly before model adapter construction."""

    def _boom(*args, **kwargs):
        raise AssertionError("get_model_adapter() must not be called on this path")

    monkeypatch.setattr(cli, "get_model_adapter", _boom)


def _refuse_create_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails the test loudly if a session is ever bootstrapped -- used to prove a startup
    check happens strictly before session creation."""

    def _boom(*args, **kwargs):
        raise AssertionError("SceneStore.create_session() must not be called on this path")

    monkeypatch.setattr(cli.SceneStore, "create_session", _boom)


def _set_render_launcher_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sets `MENGER_RENDER_LAUNCHER` -- story 21's new required startup env var, checked
    alongside `MENGER_SCENE_VALIDATOR_SCRIPT`. Every test that reaches past startup (session
    bootstrap, the REPL loop) needs this set, or it fails at the render-launcher check
    instead of exercising whatever it actually means to test."""
    monkeypatch.setenv("MENGER_RENDER_LAUNCHER", _FAKE_RENDER_LAUNCHER)


def _stub_render_window(monkeypatch: pytest.MonkeyPatch, outcome=None):
    """Stubs `refresh_render_window()` so an accepted-turn test that isn't specifically
    about render-window behavior doesn't shell out to a real (nonexistent) launcher binary.
    Defaults to a successful outcome carrying a plain sentinel in place of a real `Popen`
    handle -- `RenderWindowResult` never inspects it, just threads it through."""
    if outcome is None:
        outcome = RenderWindowResult(process=object())
    calls = []

    def _fake_refresh(*args, **kwargs):
        calls.append((args, kwargs))
        return outcome

    monkeypatch.setattr(cli, "refresh_render_window", _fake_refresh)
    return calls


def _refuse_render_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails the test loudly if refresh_render_window() is ever invoked -- used on every
    path that must never call it (a rejected turn, or a startup path that never reaches the
    loop at all)."""

    def _boom(*args, **kwargs):
        raise AssertionError("refresh_render_window() must not be called on this path")

    monkeypatch.setattr(cli, "refresh_render_window", _boom)


# --- Fresh start, no --session: new session created, loop accepts input immediately -------


def test_fresh_start_creates_new_session_and_prompts_immediately(monkeypatch, tmp_path):
    sessions_dir = tmp_path / "sessions"
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(sessions_dir))
    _stub_model_adapter(monkeypatch)
    _refuse_run_turn(monkeypatch)
    _refuse_render_window(monkeypatch)
    monkeypatch.setattr("builtins.input", _scripted_input([]))

    exit_code = cli.main([])

    assert exit_code == 0
    assert sessions_dir.is_dir()
    created = list(sessions_dir.iterdir())
    assert len(created) == 1
    assert created[0].is_dir()


# --- --session <id>, valid existing dir: history replayed, then loop accepts new input ----


def test_resume_replays_history_then_accepts_new_input(monkeypatch, tmp_path, capsys):
    sessions_dir = tmp_path / "sessions"
    store = SceneStore.create_session(sessions_dir, session_id="resume-test")
    store.record_rejected("first prompt", "local_finding: bad thing")
    store.accept("object Scene:\n  val x = 1\n", "second prompt")
    # Review round, patch-level fix (story 19): a consult entry has its own replay shape --
    # seeded here so replay is actually exercised against a "consult"-outcome history line,
    # not just accepted/rejected ones.
    store.record_consult("where should the light go?", answer="upper-left, warm color")

    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(sessions_dir))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    recorded_calls = []

    def _fake_run_turn(
        prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None
    ):
        recorded_calls.append((prompt, prior_scene, script_path, on_stage))
        return TurnResult(tag="accepted", messages=[], ordinal=2)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr("builtins.input", _scripted_input(["a third prompt"]))

    exit_code = cli.main(["--session", "resume-test"])

    assert exit_code == 0
    captured = capsys.readouterr()
    out_lines = captured.out.splitlines()
    # F50/F38: the replay shows each prompt and a rejection's real tag, not "(rejected)".
    assert out_lines[0] == "> first prompt"
    assert out_lines[1] == "Rejected (local finding): bad thing"
    assert out_lines[2] == "> second prompt"
    assert out_lines[3] == f"Turn 1: accepted → {store.session_dir / '001.scala'}"
    assert out_lines[4] == "Consult: 'where should the light go?' -> upper-left, warm color"
    assert out_lines[5].startswith("Turn 2: accepted")
    assert f"Session: {store.session_dir}" in captured.err.splitlines()

    # The turn issued after replay must see the resumed session's real current scene, not
    # None -- proves resume threads prior_scene through, not just replaying text.
    assert len(recorded_calls) == 1
    prompt, prior_scene, script_path, on_stage = recorded_calls[0]
    assert prompt == "a third prompt"
    assert prior_scene == "object Scene:\n  val x = 1\n"
    assert script_path == "/fake/validator.sh"
    # story 12 ("live status line"): cli.py's run_turn() call site forwards a callback.
    assert on_stage is not None


# --- --session <id>, dir doesn't exist: clear startup error, exits before any turn --------


def test_resume_with_missing_session_dir_exits_cleanly(monkeypatch, tmp_path):
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(sessions_dir))
    # Session bootstrap is now the LAST startup step (AD-15 anti-orphan reordering), so the
    # model adapter *is* constructed before the missing-session-dir check runs -- stub it
    # rather than refusing it.
    _stub_model_adapter(monkeypatch)
    _refuse_run_turn(monkeypatch)
    _refuse_render_window(monkeypatch)

    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--session", "does-not-exist"])

    message = str(exc_info.value)
    assert "does-not-exist" in message
    assert list(sessions_dir.iterdir()) == []


# --- MENGER_SCENE_VALIDATOR_SCRIPT unset: clear startup error, before any turn/model call --


def test_missing_script_path_env_var_exits_before_model_or_session(monkeypatch, tmp_path):
    monkeypatch.delenv("MENGER_SCENE_VALIDATOR_SCRIPT", raising=False)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _refuse_model_adapter(monkeypatch)
    _refuse_create_session(monkeypatch)
    _refuse_run_turn(monkeypatch)
    _refuse_render_window(monkeypatch)

    with pytest.raises(SystemExit) as exc_info:
        cli.main([])

    assert "MENGER_SCENE_VALIDATOR_SCRIPT" in str(exc_info.value)
    assert not (tmp_path / "sessions").exists()


# --- Plain-text input, turn accepted: "Turn N: accepted" printed --------------------------


def test_plain_text_turn_accepted_prints_ordinal_and_tag(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, **kw):
        store_arg.accept("object A:\n  val x = 1\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=5)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr("builtins.input", _scripted_input(["add a sphere"]))

    exit_code = cli.main([])

    assert exit_code == 0
    # story 21: an accepted turn also prints the render-refresh status line, right after
    # the turn result line.
    assert _file_names(capsys.readouterr().out.splitlines()) == [
        "Turn 5: accepted → 001.scala",
        "Render window: refreshed",
    ]


# --- Live status line (story 12): stage lines print, in order, before the result line -----


def test_stage_callback_output_appears_before_final_turn_result_line(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, **kwargs):
        on_stage = kwargs["on_stage"]
        on_stage("generating")
        on_stage("validating")
        on_stage("reading back")
        store_arg.accept("object A:\n  val x = 1\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=1)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr("builtins.input", _scripted_input(["add a sphere"]))

    exit_code = cli.main([])

    assert exit_code == 0
    captured = capsys.readouterr()
    # Patch-level fix (post-review): stage lines are ephemeral progress output and go to
    # stderr (with an explicit flush), never stdout -- stdout stays clean for the actual
    # "Turn N: tag" result line.
    # F50: the session line opens the session, on stderr with the other status lines.
    # Session 3 wish (msa#21): the stages share one line.
    # 2026-10-14: the model in use follows the session line (its provider comes from the
    # environment, so only the prefix is fixed).
    assert captured.err.splitlines()[2:] == ["... generating, validating, reading back"]
    assert captured.err.splitlines()[0].startswith("Session: ")
    assert captured.err.splitlines()[1].startswith("Model: ")
    # story 21: the render-refresh status line follows the turn result line on stdout.
    assert _file_names(captured.out.splitlines()) == [
        "Turn 1: accepted → 001.scala", "Render window: refreshed"
    ]


# --- Plain-text input, turn rejected: "Turn N: <tag>" printed with the tag/reason ----------


def test_plain_text_turn_rejected_prints_tag_and_reason(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    # story 21: a rejected turn must never reach refresh_render_window().
    _refuse_render_window(monkeypatch)
    monkeypatch.setattr(
        cli,
        "run_turn",
        lambda *a, **kw: TurnResult(
            tag="local_finding", messages=["allowlist: disallowed import"], ordinal=None
        ),
    )
    monkeypatch.setattr("builtins.input", _scripted_input(["add something forbidden"]))

    exit_code = cli.main([])

    assert exit_code == 0
    out_lines = capsys.readouterr().out.splitlines()
    # F50: a threaded rejection says what the next line does and how to abandon it.
    assert out_lines == [
        "Rejected (local finding): allowlist: disallowed import",
        "  Your next line continues this request; /drop abandons it.",
    ]


# --- /ask or /question input: real answer_consult() dispatch, run_turn() never called -----
# spec-ai-scene-agent story 19: the stub is gone -- /ask/-question now reaches
# core.consult.answer_consult() for real, prints its result, and logs it via
# store.record_consult(), never run_turn().


def test_ask_and_question_prefixes_reach_answer_consult_not_run_turn(
    monkeypatch, tmp_path, capsys
):
    sessions_dir = tmp_path / "sessions"
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(sessions_dir))
    _stub_model_adapter(monkeypatch)
    _refuse_run_turn(monkeypatch)
    _refuse_render_window(monkeypatch)

    consult_calls = []

    def _fake_answer_consult(question, manifest, corpus, adapter, prior_scene):
        consult_calls.append((question, prior_scene))
        return f"answer to: {question}"

    monkeypatch.setattr(cli, "answer_consult", _fake_answer_consult)
    monkeypatch.setattr(
        "builtins.input",
        _scripted_input(["/ask what does this scene contain?", "/question why is this here?"]),
    )

    exit_code = cli.main([])

    assert exit_code == 0
    out_lines = capsys.readouterr().out.splitlines()
    assert out_lines == [
        "answer to: what does this scene contain?",
        "answer to: why is this here?",
    ]
    assert consult_calls == [
        ("what does this scene contain?", None),
        ("why is this here?", None),
    ]

    # No scene file written, no ordinal consumed, and both consult turns logged with
    # outcome="consult" and ordinal=None.
    session_dirs = list(sessions_dir.iterdir())
    assert len(session_dirs) == 1
    assert list(session_dirs[0].glob("*.scala")) == []
    history_lines = (
        (session_dirs[0] / "history.jsonl").read_text(encoding="utf-8").splitlines()
    )
    entries = [json.loads(line) for line in history_lines]
    assert len(entries) == 2
    assert entries[0]["outcome"] == "consult"
    assert entries[0]["ordinal"] is None
    assert entries[0]["file"] is None
    assert entries[0]["prompt"] == "what does this scene contain?"
    assert entries[0]["answer"] == "answer to: what does this scene contain?"
    assert "error" not in entries[0]
    assert entries[1]["prompt"] == "why is this here?"


def test_consult_turn_model_failure_prints_typed_error_and_logs_it(
    monkeypatch, tmp_path, capsys
):
    sessions_dir = tmp_path / "sessions"
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(sessions_dir))
    _stub_model_adapter(monkeypatch)
    _refuse_run_turn(monkeypatch)
    _refuse_render_window(monkeypatch)

    monkeypatch.setattr(
        cli,
        "answer_consult",
        lambda *a, **kw: ConsultError(kind="model_call_failed", message="model unavailable"),
    )
    monkeypatch.setattr(
        "builtins.input", _scripted_input(["/ask where should the light go?"])
    )

    exit_code = cli.main([])

    assert exit_code == 0
    out_lines = capsys.readouterr().out.splitlines()
    assert out_lines == ["Consult error: model_call_failed - model unavailable"]

    session_dirs = list(sessions_dir.iterdir())
    entry = json.loads(
        (session_dirs[0] / "history.jsonl").read_text(encoding="utf-8").strip()
    )
    assert entry["outcome"] == "consult"
    assert entry["ordinal"] is None
    assert entry["file"] is None
    assert entry["prompt"] == "where should the light go?"
    assert entry["error"] == "model unavailable"
    assert "answer" not in entry


def test_consult_turn_empty_question_never_calls_answer_consult(monkeypatch, tmp_path, capsys):
    # Review-round patch: a bare "/ask" (or "/ask   ") must fail fast rather than sending an
    # empty Question: to the model, which would waste a real, paid model call on nothing.
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _refuse_run_turn(monkeypatch)
    _refuse_render_window(monkeypatch)

    def _refuse_answer_consult(*a, **kw):
        raise AssertionError("answer_consult() must not be called for an empty question")

    monkeypatch.setattr(cli, "answer_consult", _refuse_answer_consult)
    monkeypatch.setattr("builtins.input", _scripted_input(["/ask", "/ask   "]))

    exit_code = cli.main([])

    assert exit_code == 0
    out_lines = capsys.readouterr().out.splitlines()
    assert out_lines == [
        "Consult error: empty question -- type a question after /ask or /question",
        "Consult error: empty question -- type a question after /ask or /question",
    ]


def test_consult_turn_storage_failure_prints_note_and_does_not_crash_the_repl(
    monkeypatch, tmp_path, capsys
):
    # spec-ai-scene-agent story 19, verification-gap review round: no test previously drove
    # _record_consult_safely's SceneStoreError-swallowing branch through the actual REPL loop.
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _refuse_run_turn(monkeypatch)
    _refuse_render_window(monkeypatch)

    monkeypatch.setattr(cli, "answer_consult", lambda *a, **kw: "an answer")

    def _raising_record_consult(self, prompt, answer=None, error=None):
        raise SceneStoreError("disk full")

    monkeypatch.setattr(SceneStore, "record_consult", _raising_record_consult)
    monkeypatch.setattr("builtins.input", _scripted_input(["/ask where should the light go?"]))

    exit_code = cli.main([])

    assert exit_code == 0
    out_lines = capsys.readouterr().out.splitlines()
    assert out_lines[0] == "an answer"
    assert any("Consult history: storage_failed" in line for line in out_lines)
    assert any("disk full" in line for line in out_lines)


def test_consult_turn_sees_the_sessions_existing_scene_as_prior_scene(
    monkeypatch, tmp_path, capsys
):
    # blind-hunter review round: every existing consult CLI test starts from a fresh
    # session, so prior_scene was only ever asserted None -- this confirms the real CLI
    # wiring (not just core.consult's own unit tests) threads an existing scene through.
    sessions_dir = tmp_path / "sessions"
    store = SceneStore.create_session(sessions_dir, session_id="has-a-scene")
    store.accept("object Sponge:\n  val x = 1\n", "make a sponge")

    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(sessions_dir))
    _stub_model_adapter(monkeypatch)
    _refuse_run_turn(monkeypatch)
    _refuse_render_window(monkeypatch)

    seen_prior_scenes = []

    def _fake_answer_consult(question, manifest, corpus, adapter, prior_scene):
        seen_prior_scenes.append(prior_scene)
        return "an answer"

    monkeypatch.setattr(cli, "answer_consult", _fake_answer_consult)
    monkeypatch.setattr(
        "builtins.input", _scripted_input(["/ask where should the light go?"])
    )

    exit_code = cli.main(["--session", "has-a-scene"])

    assert exit_code == 0
    assert seen_prior_scenes == ["object Sponge:\n  val x = 1\n"]


# --- --session <id> path-escape validation: clear startup error, before session bootstrap -


@pytest.mark.parametrize(
    "bad_session_id",
    ["", "   ", "/etc/passwd", "../escape", "foo/../../escape"],
)
def test_invalid_session_id_exits_before_any_bootstrap(monkeypatch, tmp_path, bad_session_id):
    sessions_dir = tmp_path / "sessions"
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(sessions_dir))
    _refuse_model_adapter(monkeypatch)
    _refuse_create_session(monkeypatch)
    _refuse_run_turn(monkeypatch)
    _refuse_render_window(monkeypatch)

    with pytest.raises(SystemExit):
        cli.main(["--session", bad_session_id])

    assert not sessions_dir.exists()


# --- MENGER_SCENE_VALIDATOR_SCRIPT set to whitespace only: same as unset --------------------


def test_whitespace_only_script_path_env_var_is_treated_as_unset(monkeypatch, tmp_path):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "   ")
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _refuse_model_adapter(monkeypatch)
    _refuse_create_session(monkeypatch)
    _refuse_run_turn(monkeypatch)
    _refuse_render_window(monkeypatch)

    with pytest.raises(SystemExit) as exc_info:
        cli.main([])

    assert "MENGER_SCENE_VALIDATOR_SCRIPT" in str(exc_info.value)


# --- get_model_adapter() failure: clear startup error, session never bootstrapped ----------


def test_model_adapter_construction_failure_exits_cleanly(monkeypatch, tmp_path):
    sessions_dir = tmp_path / "sessions"
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(sessions_dir))

    def _boom():
        raise MissingAPIKeyError("ANTHROPIC_API_KEY is not set")

    monkeypatch.setattr(cli, "get_model_adapter", _boom)
    _refuse_create_session(monkeypatch)
    _refuse_run_turn(monkeypatch)
    _refuse_render_window(monkeypatch)

    with pytest.raises(SystemExit) as exc_info:
        cli.main([])

    assert "ANTHROPIC_API_KEY" in str(exc_info.value)
    assert not sessions_dir.exists()


# --- Staleness pre-flight (story 14): stale manifest/corpus exits before the model adapter -
# --- is constructed or a session directory is created; a valid pair passes silently --------


_VALID_MANIFEST = {"schemaVersion": EXPECTED_MANIFEST_SCHEMA_VERSION, "objects": []}
_VALID_CORPUS = {"schemaVersion": EXPECTED_CORPUS_SCHEMA_VERSION, "scenes": []}


def test_stale_manifest_exits_before_model_adapter_construction(monkeypatch, tmp_path):
    sessions_dir = tmp_path / "sessions"
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(sessions_dir))
    monkeypatch.setattr(
        cli, "load_manifest", lambda path: {"schemaVersion": "0.9.0", "objects": []}
    )
    monkeypatch.setattr(cli, "load_corpus", lambda path: dict(_VALID_CORPUS))
    _refuse_model_adapter(monkeypatch)
    _refuse_create_session(monkeypatch)
    _refuse_run_turn(monkeypatch)
    _refuse_render_window(monkeypatch)

    with pytest.raises(SystemExit) as exc_info:
        cli.main([])

    message = str(exc_info.value)
    assert "schemaVersion" in message
    assert "0.9.0" in message
    assert not sessions_dir.exists()


def test_stale_corpus_exits_before_model_adapter_construction(monkeypatch, tmp_path):
    sessions_dir = tmp_path / "sessions"
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(sessions_dir))
    monkeypatch.setattr(cli, "load_manifest", lambda path: dict(_VALID_MANIFEST))
    monkeypatch.setattr(
        cli, "load_corpus", lambda path: {"schemaVersion": "0.1.0", "scenes": []}
    )
    _refuse_model_adapter(monkeypatch)
    _refuse_create_session(monkeypatch)
    _refuse_run_turn(monkeypatch)
    _refuse_render_window(monkeypatch)

    with pytest.raises(SystemExit) as exc_info:
        cli.main([])

    message = str(exc_info.value)
    assert "schemaVersion" in message
    assert "0.1.0" in message
    assert not sessions_dir.exists()


def test_valid_manifest_and_corpus_preflight_passes_silently(monkeypatch, tmp_path, capsys):
    sessions_dir = tmp_path / "sessions"
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(sessions_dir))
    monkeypatch.setattr(cli, "load_manifest", lambda path: dict(_VALID_MANIFEST))
    monkeypatch.setattr(cli, "load_corpus", lambda path: dict(_VALID_CORPUS))
    _stub_model_adapter(monkeypatch)
    _refuse_run_turn(monkeypatch)
    _refuse_render_window(monkeypatch)
    monkeypatch.setattr("builtins.input", _scripted_input([]))

    exit_code = cli.main([])

    assert exit_code == 0
    assert sessions_dir.is_dir()
    assert capsys.readouterr().out == ""


# --- _sessions_base_dir() default (MENGER_AGENT_SESSIONS_DIR unset): "./sessions" ----------


def test_sessions_base_dir_defaults_to_relative_sessions_dir(monkeypatch):
    monkeypatch.delenv("MENGER_AGENT_SESSIONS_DIR", raising=False)

    assert cli._sessions_base_dir() == Path("./sessions")


# --- Blank/whitespace-only input line: no output, run_turn() never called -----------------


def test_blank_input_line_produces_no_output_and_skips_run_turn(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _refuse_run_turn(monkeypatch)
    _refuse_render_window(monkeypatch)
    monkeypatch.setattr("builtins.input", _scripted_input(["   "]))

    exit_code = cli.main([])

    assert exit_code == 0
    assert capsys.readouterr().out == ""


# --- Fresh session (no --session): _replay_history() is never invoked ---------------------


def test_replay_history_skipped_on_fresh_session(monkeypatch, tmp_path):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    replay_calls = []
    monkeypatch.setattr(cli, "_replay_history", lambda store: replay_calls.append(store))
    monkeypatch.setattr(
        cli, "run_turn", lambda *a, **kw: TurnResult(tag="accepted", messages=[], ordinal=1)
    )
    monkeypatch.setattr("builtins.input", _scripted_input(["hello"]))

    exit_code = cli.main([])

    assert exit_code == 0
    assert replay_calls == []


# --- Malformed history.jsonl line: skipped with a warning, replay continues ---------------


def test_resume_with_malformed_history_line_skips_with_warning(monkeypatch, tmp_path, capsys):
    sessions_dir = tmp_path / "sessions"
    store = SceneStore.create_session(sessions_dir, session_id="bad-history")
    with open(store.history_path, "a", encoding="utf-8") as f:
        f.write("not valid json at all\n")
    store.record_rejected("prompt", "local_finding: bad thing")

    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(sessions_dir))
    _stub_model_adapter(monkeypatch)
    _refuse_run_turn(monkeypatch)
    _refuse_render_window(monkeypatch)
    monkeypatch.setattr("builtins.input", _scripted_input([]))

    exit_code = cli.main(["--session", "bad-history"])

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Rejected (local finding): bad thing" in captured.out
    assert "malformed" in captured.err.lower()


@pytest.mark.parametrize("bad_entry", [
    {"outcome": "rejected", "prompt": "p", "file": 123, "reason": "local_finding: x"},
    {"outcome": "rejected", "prompt": "p", "reason": ["local_finding: x"]},
    {"outcome": "accepted", "prompt": "p", "file": "../../etc/passwd", "ordinal": 1},
    {"outcome": "accepted", "prompt": "p", "file": "/etc/passwd", "ordinal": 1},
    {"outcome": "rejected", "prompt": "p", "file": "..", "reason": "local_finding: x"},
    {"outcome": "accepted", "prompt": "p", "file": "001.scala", "ordinal": "1"},
    {"outcome": "deleted-everything", "prompt": "p"},
])
def test_resume_skips_a_history_entry_of_the_wrong_shape(monkeypatch, tmp_path, capsys, bad_entry):
    # menger#88: a session directory can come from someone else; resume must neither crash on
    # nor print a path out of it.
    sessions_dir = tmp_path / "sessions"
    store = SceneStore.create_session(sessions_dir, session_id="forged-history")
    with open(store.history_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(bad_entry) + "\n")
    store.record_rejected("prompt", "local_finding: bad thing")

    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(sessions_dir))
    _stub_model_adapter(monkeypatch)
    _refuse_run_turn(monkeypatch)
    _refuse_render_window(monkeypatch)
    monkeypatch.setattr("builtins.input", _scripted_input([]))

    assert cli.main(["--session", "forged-history"]) == 0
    captured = capsys.readouterr()
    assert "Rejected (local finding): bad thing" in captured.out
    assert "skipping history.jsonl line" in captured.err
    assert "/etc/passwd" not in captured.out


# --- run_turn() raises: "Turn error: ..." printed, loop continues instead of dying --------


def test_run_turn_exception_prints_turn_error_and_continues(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    # An exception from run_turn() never produces a TurnResult at all, so there is no
    # "accepted" tag to trigger a render-window refresh -- refuse the call to prove it.
    _refuse_render_window(monkeypatch)

    def _boom(*args, **kwargs):
        raise RuntimeError("model backend unreachable")

    monkeypatch.setattr(cli, "run_turn", _boom)
    monkeypatch.setattr("builtins.input", _scripted_input(["add a sphere"]))

    exit_code = cli.main([])

    assert exit_code == 0
    assert "Turn error: model backend unreachable" in capsys.readouterr().out


# --- Fresh session, first turn: prior_scene=None is passed into run_turn() ----------------


def test_fresh_session_first_turn_receives_prior_scene_none(monkeypatch, tmp_path):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    recorded_prior_scenes = []

    def _fake_run_turn(
        prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None
    ):
        recorded_prior_scenes.append(prior_scene)
        return TurnResult(tag="accepted", messages=[], ordinal=1)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr("builtins.input", _scripted_input(["hello"]))

    exit_code = cli.main([])

    assert exit_code == 0
    assert recorded_prior_scenes == [None]


# --- prior_scene is refreshed after an accepted turn, for the *next* run_turn() call ------


def test_prior_scene_refreshed_after_accepted_turn(monkeypatch, tmp_path):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    accepted_scene = "object Scene:\n  val y = 2\n"
    recorded_calls = []

    def _fake_run_turn(
        prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None
    ):
        recorded_calls.append((prompt, prior_scene))
        if len(recorded_calls) == 1:
            # Stub also performs the real acceptance side effect so
            # store.current_scene() actually changes, same as the real pipeline would.
            store_arg.accept(accepted_scene, prompt)
            return TurnResult(tag="accepted", messages=[], ordinal=1)
        return TurnResult(tag="accepted", messages=[], ordinal=2)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr(
        "builtins.input", _scripted_input(["first prompt", "second prompt"])
    )

    exit_code = cli.main([])

    assert exit_code == 0
    assert len(recorded_calls) == 2
    assert recorded_calls[0][1] is None
    assert recorded_calls[1][1] == accepted_scene


# --- story 21: MENGER_RENDER_LAUNCHER unset -- clear startup error, before any bootstrap --


def test_missing_render_launcher_env_var_exits_before_model_or_session(monkeypatch, tmp_path):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    monkeypatch.delenv("MENGER_RENDER_LAUNCHER", raising=False)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _refuse_model_adapter(monkeypatch)
    _refuse_create_session(monkeypatch)
    _refuse_run_turn(monkeypatch)
    _refuse_render_window(monkeypatch)

    with pytest.raises(SystemExit) as exc_info:
        cli.main([])

    assert "MENGER_RENDER_LAUNCHER" in str(exc_info.value)
    assert not (tmp_path / "sessions").exists()


def test_whitespace_only_render_launcher_env_var_is_treated_as_unset(monkeypatch, tmp_path):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    monkeypatch.setenv("MENGER_RENDER_LAUNCHER", "   ")
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _refuse_model_adapter(monkeypatch)
    _refuse_create_session(monkeypatch)
    _refuse_run_turn(monkeypatch)
    _refuse_render_window(monkeypatch)

    with pytest.raises(SystemExit) as exc_info:
        cli.main([])

    assert "MENGER_RENDER_LAUNCHER" in str(exc_info.value)


# --- msa#58: the sandbox is attested by the launchers, never trusted by file name -----------

_GOOD_ATTESTATION = {
    "sandbox": "docker", "network": "none", "rootfs": "read-only",
    "image": "menger-scene-validator:latest", "image_digest": "sha256:" + "b" * 64,
}


def _launcher(path: Path, attestation: Optional[dict]) -> str:
    """An executable script that prints `attestation` for `--attest` (nothing when None)."""
    body = f"echo '{json.dumps(attestation)}'" if attestation is not None else ":"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)
    return str(path)


def _real_preflight_env(monkeypatch, tmp_path, validator, render):
    """Both launchers set, for a test marked `real_preflight`: the real file check and
    attestation, fitting images."""
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", validator)
    monkeypatch.setenv("MENGER_RENDER_LAUNCHER", render)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    monkeypatch.delenv("MENGER_AGENT_UNSANDBOXED", raising=False)
    monkeypatch.delenv("MENGER_AGENT_HOST_RENDER", raising=False)
    monkeypatch.setattr(preflight, "image_labels", lambda image: {
        preflight.VERSION_LABEL: "0.9.1", preflight.DSL_REVISION_LABEL: DSL_REVISION, "id": "x"})
    _stub_model_adapter(monkeypatch)
    monkeypatch.setattr("builtins.input", _scripted_input([]))


def _session_json(tmp_path) -> dict:
    (session_dir,) = (tmp_path / "sessions").iterdir()
    return json.loads((session_dir / "session.json").read_text())


@pytest.mark.real_preflight
def test_a_script_named_like_the_contained_launcher_that_attests_nothing_is_refused(
    monkeypatch, tmp_path
):
    validator = _launcher(tmp_path / "validator.sh", _GOOD_ATTESTATION)
    render = _launcher(tmp_path / "docker/scene-validator/run-render-window.sh", None)
    _real_preflight_env(monkeypatch, tmp_path, validator, render)
    _refuse_model_adapter(monkeypatch)
    _refuse_create_session(monkeypatch)

    with pytest.raises(SystemExit) as exc_info:
        cli.main([])

    message = str(exc_info.value)
    assert "render sandbox" in message and "does not attest" in message
    assert "MENGER_AGENT_UNSANDBOXED=1" in message
    assert not (tmp_path / "sessions").exists()


@pytest.mark.real_preflight
def test_a_validator_script_that_attests_nothing_is_refused_too(monkeypatch, tmp_path):
    validator = _launcher(tmp_path / "run-sandboxed.sh", None)
    render = _launcher(tmp_path / "w.sh", {**_GOOD_ATTESTATION, "image": "menger-render-window:x"})
    _real_preflight_env(monkeypatch, tmp_path, validator, render)
    _refuse_create_session(monkeypatch)

    with pytest.raises(SystemExit) as exc_info:
        cli.main([])

    assert "validator sandbox" in str(exc_info.value)


@pytest.mark.real_preflight
def test_launchers_of_any_name_that_attest_start_and_the_session_records_the_digests(
    monkeypatch, tmp_path
):
    validator = _launcher(tmp_path / "anything.sh", _GOOD_ATTESTATION)
    render = _launcher(
        tmp_path / "other-name", {**_GOOD_ATTESTATION, "image": "menger-render-window:x",
                                   "image_digest": "sha256:" + "c" * 64},
    )
    _real_preflight_env(monkeypatch, tmp_path, validator, render)

    assert cli.main([]) == 0

    sandbox = _session_json(tmp_path)["sandbox"]
    assert sandbox["unsandboxed"] is False
    assert sandbox["attestations"]["validator"]["image_digest"] == "sha256:" + "b" * 64
    assert sandbox["attestations"]["render"]["image_digest"] == "sha256:" + "c" * 64
    assert sandbox["digest_changes"] == []


@pytest.mark.real_preflight
def test_the_opt_out_starts_without_attestation_warns_and_is_recorded(
    monkeypatch, tmp_path, capsys
):
    validator = _launcher(tmp_path / "scene-validator", None)
    render = _launcher(tmp_path / "menger-app", None)
    _real_preflight_env(monkeypatch, tmp_path, validator, render)
    monkeypatch.setenv("MENGER_AGENT_UNSANDBOXED", "1")

    assert cli.main([]) == 0

    assert "MENGER_AGENT_UNSANDBOXED=1" in capsys.readouterr().err
    sandbox = _session_json(tmp_path)["sandbox"]
    assert sandbox["unsandboxed"] is True
    assert sandbox["attestations"] == {}


@pytest.mark.real_preflight
def test_the_opt_out_warns_on_every_start_not_only_the_first(monkeypatch, tmp_path, capsys):
    validator = _launcher(tmp_path / "scene-validator", None)
    render = _launcher(tmp_path / "menger-app", None)
    _real_preflight_env(monkeypatch, tmp_path, validator, render)
    monkeypatch.setenv("MENGER_AGENT_UNSANDBOXED", "1")

    cli.main([])
    first = capsys.readouterr().err
    cli.main([])
    second = capsys.readouterr().err

    assert "WARNING" in first and "WARNING" in second


@pytest.mark.real_preflight
@pytest.mark.parametrize("value", ["0", "true", "yes", ""])
def test_only_exactly_one_opts_out(monkeypatch, tmp_path, value):
    validator = _launcher(tmp_path / "scene-validator", None)
    render = _launcher(tmp_path / "menger-app", None)
    _real_preflight_env(monkeypatch, tmp_path, validator, render)
    monkeypatch.setenv("MENGER_AGENT_UNSANDBOXED", value)

    with pytest.raises(SystemExit):
        cli.main([])


@pytest.mark.real_preflight
def test_the_old_host_render_opt_in_is_rejected_with_a_hint_to_the_new_name(
    monkeypatch, tmp_path
):
    validator = _launcher(tmp_path / "v.sh", _GOOD_ATTESTATION)
    render = _launcher(tmp_path / "menger-app", None)
    _real_preflight_env(monkeypatch, tmp_path, validator, render)
    monkeypatch.setenv("MENGER_AGENT_HOST_RENDER", "1")
    _refuse_create_session(monkeypatch)

    with pytest.raises(SystemExit) as exc_info:
        cli.main([])

    assert "MENGER_AGENT_UNSANDBOXED=1" in str(exc_info.value)
    assert "MENGER_AGENT_HOST_RENDER" in str(exc_info.value)
    assert not (tmp_path / "sessions").exists()


def test_the_preflight_runs_on_a_normal_start_and_a_failing_one_stops_it(monkeypatch, tmp_path):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    monkeypatch.setattr(preflight, "image_labels", lambda image: None)  # the image is gone
    _refuse_model_adapter(monkeypatch)
    _refuse_create_session(monkeypatch)

    with pytest.raises(SystemExit) as exc_info:
        cli.main([])

    assert "preflight failed" in str(exc_info.value)
    assert "FAIL validator image" in str(exc_info.value)


def test_an_image_digest_that_differs_from_the_last_session_warns_and_is_recorded(
    monkeypatch, tmp_path, capsys
):
    sessions = tmp_path / "sessions"
    earlier = sessions / "earlier"
    earlier.mkdir(parents=True)
    old_digest = "sha256:" + "0" * 64
    (earlier / "session.json").write_text(json.dumps({
        "created": "2026-11-01T00:00:00.000+00:00",
        "sandbox": {"attestations": {"validator": {**_GOOD_ATTESTATION, "image_digest": old_digest}}},
    }))
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(sessions))
    _stub_model_adapter(monkeypatch)
    monkeypatch.setattr("builtins.input", _scripted_input([]))

    assert cli.main([]) == 0   # warned, not refused

    assert "earlier" in capsys.readouterr().err
    (new_dir,) = [d for d in sessions.iterdir() if d.name != "earlier"]
    (change,) = json.loads((new_dir / "session.json").read_text())["sandbox"]["digest_changes"]
    assert change["launcher"] == "validator" and change["was"] == old_digest


def _start_session(monkeypatch, tmp_path, *argv: str) -> None:
    """One `cli.main` run against the fake attested sandbox of conftest.py."""
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    monkeypatch.setattr("builtins.input", _scripted_input([]))
    assert cli.main(list(argv)) == 0


def _attest_with_digest(monkeypatch, digest: str) -> None:
    monkeypatch.setattr(preflight, "attest_launcher", lambda launcher: Attestation(
        "docker", "none", "read-only", "img:1", "sha256:" + digest * 64))


def test_a_resumed_unsandboxed_run_is_recorded_and_the_creation_record_is_kept(
    monkeypatch, tmp_path
):
    _start_session(monkeypatch, tmp_path)
    (session_dir,) = (tmp_path / "sessions").iterdir()
    monkeypatch.setenv("MENGER_AGENT_UNSANDBOXED", "1")

    _start_session(monkeypatch, tmp_path, "--session", session_dir.name)

    data = json.loads((session_dir / "session.json").read_text())
    assert data["sandbox"]["unsandboxed"] is False          # how the session was created
    (resumed,) = data["sandbox_runs"]                        # what the resumed run was
    assert resumed["unsandboxed"] is True and resumed["attestations"] == {}
    assert resumed["ts"]


def test_a_digest_change_found_on_a_resume_is_recorded_and_warned_once(
    monkeypatch, tmp_path, capsys
):
    _attest_with_digest(monkeypatch, "1")
    _start_session(monkeypatch, tmp_path)
    (session_dir,) = (tmp_path / "sessions").iterdir()
    capsys.readouterr()

    _attest_with_digest(monkeypatch, "2")                   # the image was rebuilt
    _start_session(monkeypatch, tmp_path, "--session", session_dir.name)
    assert session_dir.name in capsys.readouterr().err       # warned
    _start_session(monkeypatch, tmp_path, "--session", session_dir.name)
    assert "is not the one of session" not in capsys.readouterr().err   # not again

    runs = json.loads((session_dir / "session.json").read_text())["sandbox_runs"]
    assert [len(run["digest_changes"]) for run in runs] == [2, 0]   # validator and render
    assert runs[0]["digest_changes"][0]["now"] == "sha256:" + "2" * 64
    assert runs[1]["attestations"]["validator"]["image_digest"] == "sha256:" + "2" * 64

    _attest_with_digest(monkeypatch, "3")                   # rebuilt again: a new warning
    _start_session(monkeypatch, tmp_path, "--session", session_dir.name)
    assert "is not the one of session" in capsys.readouterr().err


def test_an_unsandboxed_resume_does_not_forget_the_digests_of_the_run_before(
    monkeypatch, tmp_path, capsys
):
    _attest_with_digest(monkeypatch, "1")
    _start_session(monkeypatch, tmp_path)
    (session_dir,) = (tmp_path / "sessions").iterdir()
    monkeypatch.setenv("MENGER_AGENT_UNSANDBOXED", "1")
    _start_session(monkeypatch, tmp_path, "--session", session_dir.name)
    monkeypatch.delenv("MENGER_AGENT_UNSANDBOXED")
    capsys.readouterr()

    _attest_with_digest(monkeypatch, "2")
    _start_session(monkeypatch, tmp_path, "--session", session_dir.name)

    assert "is not the one of session" in capsys.readouterr().err


# --- story 21: an accepted turn calls refresh_render_window() with the just-accepted -------
# --- file's path and the previously tracked render_process --------------------------------


def test_accepted_turn_calls_refresh_render_window_with_scene_path_and_no_prior_process(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    render_calls = _stub_render_window(monkeypatch)

    def _fake_run_turn(
        prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None
    ):
        store_arg.accept("object A:\n  val x = 1\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=1)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr("builtins.input", _scripted_input(["add a sphere"]))

    exit_code = cli.main([])

    assert exit_code == 0
    assert len(render_calls) == 1
    args, kwargs = render_calls[0]
    scene_file, launcher_path = args
    # F5: the launcher is invoked against the stable render-window path, synced from the
    # just-accepted ordinal (001.scala) -- not the ordinal file itself (see
    # sync_render_window_scene()/render_window_scene_path()).
    assert Path(scene_file).name == "current.scala"
    assert Path(scene_file).read_text() == "object A:\n  val x = 1\n"
    assert launcher_path == _FAKE_RENDER_LAUNCHER
    assert kwargs["previous_process"] is None


def test_second_accepted_turn_passes_the_tracked_render_process_as_previous(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)

    first_handle = object()
    outcomes = iter([RenderWindowResult(process=first_handle), RenderWindowResult(process=object())])
    render_calls = []
    # Each call returns a distinct outcome so the *second* call's previous_process can be
    # asserted against the *first* call's returned handle.
    monkeypatch.setattr(
        cli,
        "refresh_render_window",
        lambda *a, **kw: (render_calls.append((a, kw)), next(outcomes))[1],
    )

    def _fake_run_turn(
        prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None
    ):
        store_arg.accept(f"object A:\n  val x = {len(render_calls)}\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=len(render_calls) + 1)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr(
        "builtins.input", _scripted_input(["first prompt", "second prompt"])
    )

    exit_code = cli.main([])

    assert exit_code == 0
    assert len(render_calls) == 2
    assert render_calls[0][1]["previous_process"] is None
    assert render_calls[1][1]["previous_process"] is first_handle


class _FakeStillRunningProcess:
    """A process handle whose `.poll()` reports "still running" (`None`), unlike the plain
    `object()` sentinel most render-window tests use -- needed to exercise F5's skip-relaunch
    path, which checks `previous_process.poll()` before deciding whether to call
    `refresh_render_window()` at all."""

    def poll(self) -> Optional[int]:
        return None


def test_second_accepted_turn_skips_relaunch_when_the_window_is_still_running(
    monkeypatch, tmp_path
):
    """F5 (usability review 2026-09): once a render window is confirmed running, a later
    accepted turn only needs to sync the stable scene path menger watches
    (`sync_render_window_scene()`) -- it must not tear the window down and relaunch it, since
    menger's own file watcher picks up the change in place."""
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)

    handle = _FakeStillRunningProcess()
    render_calls = _stub_render_window(monkeypatch, outcome=RenderWindowResult(process=handle))

    def _fake_run_turn(
        prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None
    ):
        store_arg.accept(f"object A:\n  val x = {len(render_calls)}\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=len(render_calls) + 1)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr(
        "builtins.input", _scripted_input(["first prompt", "second prompt"])
    )

    exit_code = cli.main([])

    assert exit_code == 0
    # refresh_render_window() (terminate + relaunch) only fires once -- for the first turn,
    # when there is no running window yet.
    assert len(render_calls) == 1
    args, _kwargs = render_calls[0]
    scene_file, _launcher_path = args
    window_path = Path(scene_file)
    assert window_path.name == "current.scala"
    # The second turn's content still reached the window's watched path via the sync alone.
    assert window_path.read_text() == "object A:\n  val x = 1\n"


def test_render_window_failure_resets_render_process_to_none_and_prints_status(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)

    failure = RenderWindowError(kind="refused", message="another session holds the lock")
    success = RenderWindowResult(process=object())
    # Third call's outcome doesn't matter for this test beyond proving it was invoked with
    # previous_process=None -- reuse `success`.
    outcomes = iter([success, failure, success])
    render_calls = []
    monkeypatch.setattr(
        cli,
        "refresh_render_window",
        lambda *a, **kw: (render_calls.append((a, kw)), next(outcomes))[1],
    )

    def _fake_run_turn(
        prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None
    ):
        store_arg.accept(f"object A:\n  val x = {len(render_calls)}\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=len(render_calls) + 1)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr(
        "builtins.input", _scripted_input(["first prompt", "second prompt", "third prompt"])
    )

    exit_code = cli.main([])

    assert exit_code == 0
    assert len(render_calls) == 3
    # The second call's previous_process must be the FIRST call's successful handle, even
    # though the second call itself then fails -- render_process is always overwritten with
    # the new call's own outcome, never left stale.
    assert render_calls[1][1]["previous_process"] is success.process
    # The THIRD call's previous_process must be None -- proving the second call's failure
    # really did reset render_process to None, rather than leaving the (now-invalid) first
    # handle tracked.
    assert render_calls[2][1]["previous_process"] is None
    out_lines = capsys.readouterr().out.splitlines()
    assert "Render window: refused - another session holds the lock" in out_lines


# --- story 21: a rejected turn never calls refresh_render_window(), render_process untouched


def test_rejected_turn_between_two_accepted_turns_does_not_touch_render_process(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)

    first_handle = object()
    render_calls = []

    def _fake_refresh(scene_file, launcher_path, previous_process=None, **kw):
        render_calls.append(previous_process)
        return RenderWindowResult(process=first_handle)

    monkeypatch.setattr(cli, "refresh_render_window", _fake_refresh)

    responses = iter(
        [
            TurnResult(tag="accepted", messages=[], ordinal=1),
            TurnResult(tag="local_finding", messages=["disallowed import"], ordinal=None),
            TurnResult(tag="accepted", messages=[], ordinal=2),
        ]
    )

    def _fake_run_turn(
        prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None
    ):
        result = next(responses)
        if result.tag == "accepted":
            store_arg.accept(f"object A:\n  val x = {result.ordinal}\n", prompt)
        return result

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr(
        "builtins.input", _scripted_input(["first", "rejected one", "second"])
    )

    exit_code = cli.main([])

    assert exit_code == 0
    # Only the two accepted turns ever reach refresh_render_window() -- the rejected one in
    # between is skipped entirely, and the second accepted call's previous_process is still
    # the handle from the first (proving the untouched render_process survived the
    # rejection unchanged).
    assert render_calls == [None, first_handle]


# --- Patch-level fix (post-review, story 21): a render-refresh failure must not kill the ---
# --- REPL, matching the existing run_turn() exception guard -------------------------------


def test_render_refresh_exception_prints_error_and_repl_continues(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)

    def _boom(*args, **kwargs):
        raise RuntimeError("render launcher path is a directory, not a file")

    monkeypatch.setattr(cli, "refresh_render_window", _boom)

    calls = []

    def _fake_run_turn(
        prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None
    ):
        calls.append(prompt)
        store_arg.accept(f"object A:\n  val x = {len(calls)}\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=len(calls))

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr("builtins.input", _scripted_input(["first prompt", "second prompt"]))

    exit_code = cli.main([])

    assert exit_code == 0
    out_lines = capsys.readouterr().out.splitlines()
    # Both turns still ran to completion (the REPL survived the first render-refresh
    # exception) -- proving one bad render refresh doesn't abort the session.
    assert "Turn 1: accepted → 001.scala" in _file_names(out_lines)
    assert "Turn 2: accepted → 002.scala" in _file_names(out_lines)
    assert any(line.startswith("Render window: error - ") for line in out_lines)


# --- story 17: hand-edit fallback -- checked once per loop iteration, before /ask/run_turn -


def test_hand_edit_accepted_refreshes_render_window_and_updates_prior_scene(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    render_calls = _stub_render_window(monkeypatch)
    _refuse_run_turn(monkeypatch)

    known_scenes_seen = []

    def _fake_check_hand_edit(store_arg, known_scene, script_path=None):
        known_scenes_seen.append(known_scene)
        if len(known_scenes_seen) == 1:
            store_arg.accept("object HandEdited:\n  val x = 1\n", "<hand-edit>")
            return TurnResult(tag="accepted", messages=[], ordinal=1)
        return None

    monkeypatch.setattr(cli, "check_hand_edit", _fake_check_hand_edit)
    monkeypatch.setattr("builtins.input", _scripted_input(["", ""]))

    exit_code = cli.main([])

    assert exit_code == 0
    # The second iteration's check_hand_edit() call receives the newly-accepted content as
    # known_scene -- proving the CLI's tracked prior_scene really advanced.
    assert known_scenes_seen == [None, "object HandEdited:\n  val x = 1\n"]
    assert len(render_calls) == 1
    out_lines = capsys.readouterr().out.splitlines()
    assert any("Hand edit: accepted" in line for line in out_lines)
    assert "Render window: refreshed" in out_lines


def test_hand_edit_rejected_does_not_refresh_render_window_or_change_prior_scene(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _refuse_render_window(monkeypatch)
    _refuse_run_turn(monkeypatch)

    known_scenes_seen = []

    def _fake_check_hand_edit(store_arg, known_scene, script_path=None):
        known_scenes_seen.append(known_scene)
        return TurnResult(
            tag="hand_edit_rejected",
            messages=["allowlist: disallowed import"],
            findings=[],
        )

    monkeypatch.setattr(cli, "check_hand_edit", _fake_check_hand_edit)
    monkeypatch.setattr("builtins.input", _scripted_input(["", ""]))

    exit_code = cli.main([])

    assert exit_code == 0
    # Both iterations see prior_scene unchanged (None) -- a rejected hand edit never
    # advances the CLI's tracked known_scene/prior_scene.
    assert known_scenes_seen == [None, None]
    out_lines = capsys.readouterr().out.splitlines()
    assert any("hand_edit_rejected" in line for line in out_lines)
    assert any("allowlist: disallowed import" in line for line in out_lines)
    assert not any("Render window" in line for line in out_lines)


def test_no_hand_edit_detected_produces_no_output_and_normal_turn_proceeds(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    hand_edit_calls = []

    def _fake_check_hand_edit(store_arg, known_scene, script_path=None):
        hand_edit_calls.append(known_scene)
        return None

    monkeypatch.setattr(cli, "check_hand_edit", _fake_check_hand_edit)

    def _fake_run_turn(
        prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, **kw
    ):
        store_arg.accept("object A:\n  val x = 1\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=1)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr("builtins.input", _scripted_input(["add a sphere"]))

    exit_code = cli.main([])

    assert exit_code == 0
    assert hand_edit_calls == [None]
    out_lines = capsys.readouterr().out.splitlines()
    # No hand-edit-related output at all -- just the normal turn result and render refresh,
    # exactly as story 21 left it (no behavior change when no external edit occurred).
    assert not any("hand edit" in line.lower() for line in out_lines)
    assert _file_names(out_lines) == ["Turn 1: accepted → 001.scala", "Render window: refreshed"]


def test_check_hand_edit_is_called_every_loop_iteration(monkeypatch, tmp_path):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    call_count = 0

    def _fake_check_hand_edit(store_arg, known_scene, script_path=None):
        nonlocal call_count
        call_count += 1
        return None

    monkeypatch.setattr(cli, "check_hand_edit", _fake_check_hand_edit)
    monkeypatch.setattr(
        cli, "run_turn", lambda *a, **kw: TurnResult(tag="local_finding", messages=["x"])
    )
    monkeypatch.setattr(
        "builtins.input", _scripted_input(["/ask something", "", "a real prompt"])
    )

    exit_code = cli.main([])

    assert exit_code == 0
    # Called once per iteration -- including the /ask (consult-turn) and blank-line
    # iterations, which never reach run_turn() at all.
    assert call_count == 3


def test_hand_edit_check_exception_prints_error_and_repl_continues(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    def _boom(*args, **kwargs):
        raise RuntimeError("session directory vanished")

    monkeypatch.setattr(cli, "check_hand_edit", _boom)

    def _fake_run_turn(
        prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, **kw
    ):
        store_arg.accept("object A:\n  val x = 1\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=1)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr("builtins.input", _scripted_input(["add a sphere"]))

    exit_code = cli.main([])

    assert exit_code == 0
    out_lines = capsys.readouterr().out.splitlines()
    assert "Hand edit check error: session directory vanished" in out_lines
    # The REPL survived the exception and still ran the real turn.
    assert "Turn 1: accepted → 001.scala" in _file_names(out_lines)


# --- Patch-level fixes (post-review, story 17) ---------------------------------------------
# --- Test gaps three parallel automated reviewers corroborated ------------------------------


def test_hand_edit_storage_failure_does_not_refresh_render_window_or_change_prior_scene(
    monkeypatch, tmp_path, capsys
):
    # No test previously drove the "storage_failed" tag through the actual cli.py REPL loop
    # (only tests/test_turn.py exercised check_hand_edit() directly for this) -- simulates
    # check_hand_edit() itself failing with a storage error (standing in for its underlying
    # store.accept() call exhausting its ordinal-claim retries) and confirms prior_scene/
    # render_process are left untouched, exactly like the hand_edit_rejected case, and the
    # render window is never refreshed.
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _refuse_render_window(monkeypatch)
    _refuse_run_turn(monkeypatch)

    known_scenes_seen = []

    def _fake_check_hand_edit(store_arg, known_scene, script_path=None):
        known_scenes_seen.append(known_scene)
        return TurnResult(
            tag="storage_failed",
            messages=["ordinal-claim retries exhausted"],
        )

    monkeypatch.setattr(cli, "check_hand_edit", _fake_check_hand_edit)
    monkeypatch.setattr("builtins.input", _scripted_input(["", ""]))

    exit_code = cli.main([])

    assert exit_code == 0
    # Both iterations see known_scene/prior_scene unchanged (None) -- a storage failure never
    # advances the CLI's tracked value, same as a hand_edit_rejected tag.
    assert known_scenes_seen == [None, None]
    out_lines = capsys.readouterr().out.splitlines()
    assert any("Hand edit: storage_failed" in line for line in out_lines)
    assert any("ordinal-claim retries exhausted" in line for line in out_lines)
    assert not any("Render window" in line for line in out_lines)


def test_hand_edit_render_refresh_exception_prints_error_and_repl_continues(
    monkeypatch, tmp_path, capsys
):
    # No test previously exercised a render-window exception specifically on the
    # hand-edit-accepted path through the shared _accept_and_refresh_render() helper -- the
    # existing exception-safety test (test_render_refresh_exception_prints_error_and_repl_
    # continues) only covers the normal run_turn()-accepted path, even though both paths now
    # share this helper.
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)

    def _boom(*args, **kwargs):
        raise RuntimeError("render launcher path is a directory, not a file")

    monkeypatch.setattr(cli, "refresh_render_window", _boom)

    def _fake_check_hand_edit(store_arg, known_scene, script_path=None):
        if known_scene is None:
            store_arg.accept("object HandEdited:\n  val x = 1\n", "<hand-edit>")
            return TurnResult(tag="accepted", messages=[], ordinal=1)
        return None

    monkeypatch.setattr(cli, "check_hand_edit", _fake_check_hand_edit)

    def _fake_run_turn(
        prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, **kw
    ):
        store_arg.accept("object B:\n  val x = 2\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=2)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr("builtins.input", _scripted_input(["add a sphere"]))

    exit_code = cli.main([])

    assert exit_code == 0
    out_lines = capsys.readouterr().out.splitlines()
    # The hand-edit-accepted path's own render-refresh call raised -- proving the REPL
    # survived it via _accept_and_refresh_render()'s own guard, the same way the existing
    # test already proves for the normal run_turn()-accepted path.
    assert any(line.startswith("Render window: error - ") for line in out_lines)
    assert any("Hand edit: accepted" in line for line in out_lines)
    # The real prompt this same iteration still ran to completion afterward.
    assert "Turn 2: accepted → 002.scala" in _file_names(out_lines)


def test_hand_edit_accepted_and_same_iterations_real_prompt_see_it_as_prior_scene_end_to_end(
    monkeypatch, tmp_path
):
    # The cli.py module docstring describes "an accepted hand edit and a real prompt
    # processed in the same loop iteration, with the latter seeing the former's
    # freshly-promoted content as prior_scene" as supported behavior, but this was only ever
    # tested at the core/turn.py level (calling run_turn() directly) -- never end to end
    # through cli.main(). This scripts the scenario through main() itself: check_hand_edit()
    # is NOT mocked (only run_turn() is, matching every other test in this module), so the
    # real detection-and-promotion logic runs; the fake input() simulates a hand edit landing
    # on disk immediately before the user's real prompt is submitted, both within the same
    # loop iteration.
    sessions_dir = tmp_path / "sessions"
    store = SceneStore.create_session(sessions_dir, session_id="hand-edit-e2e")
    original_text = "object Old:\n  val scene = Scene()\n"
    store.accept(original_text, "seed turn")
    edited_text = "object New:\n  val scene = Scene()\n"

    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(sessions_dir))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    call_count = [0]

    def _fake_input(prompt: str = "") -> str:
        call_count[0] += 1
        if call_count[0] == 1:
            # Simulates the user hand-editing the scene file in their editor, then typing a
            # real prompt and hitting enter -- both land within this single input() call, so
            # the loop iteration that follows sees the edit AND processes the real prompt.
            (store.session_dir / "001.scala").write_text(edited_text, encoding="utf-8")
            return "a real prompt"
        raise EOFError

    monkeypatch.setattr("builtins.input", _fake_input)

    recorded_calls = []

    def _fake_run_turn(
        prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None
    ):
        recorded_calls.append((prompt, prior_scene))
        return TurnResult(tag="accepted", messages=[], ordinal=3)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    # Since review 2026-10-14 (menger#88) the real check_hand_edit() also runs the sandboxed
    # validator on the edit; this scenario is about an edit that passes it.
    validated = []

    def _fake_validate(scene_file, script_path, image=None, timeout=None):
        validated.append(script_path)
        return ValidationResult(tag="ok", messages=[], findings=[])

    monkeypatch.setattr("core.turn.validate_scene", _fake_validate)

    exit_code = cli.main(["--session", "hand-edit-e2e"])

    assert exit_code == 0
    assert validated == ["/fake/validator.sh"]
    assert len(recorded_calls) == 1
    prompt, prior_scene = recorded_calls[0]
    assert prompt == "a real prompt"
    # The real prompt's run_turn() call received the hand-edit-promoted content as
    # prior_scene, not the pre-edit value -- proving the wiring, not just core/turn.py's own
    # already-tested internals.
    assert prior_scene == edited_text
    # The hand edit really was promoted under a brand-new ordinal (002.scala), never an
    # in-place rewrite of 001.scala.
    assert (store.session_dir / "002.scala").read_text(encoding="utf-8") == edited_text


# --- story 22: /retry command and its confirmation-gate semantics (PRD FR7) ----------------
# One test per I/O & Edge-Case Matrix row, driven through cli.main() like every other
# dispatch branch in this file.


def test_retry_with_no_prior_timeout_reports_nothing_to_retry(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _refuse_run_turn(monkeypatch)
    _refuse_render_window(monkeypatch)
    monkeypatch.setattr("builtins.input", _scripted_input(["/retry"]))

    exit_code = cli.main([])

    assert exit_code == 0
    out_lines = capsys.readouterr().out.splitlines()
    assert out_lines == ["Retry: nothing to retry -- no failed request to resend."]


def test_first_retry_after_timeout_with_unchanged_scene_arms_gate_without_resending(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _refuse_render_window(monkeypatch)

    call_log = []

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None):
        call_log.append(prompt)
        return TurnResult(tag="generation_timeout", messages=["model hung"])

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr("builtins.input", _scripted_input(["timeout prompt", "/retry"]))

    exit_code = cli.main([])

    assert exit_code == 0
    # The first /retry must NOT call run_turn() again -- only the original prompt's own
    # failed attempt is in the log.
    assert call_log == ["timeout prompt"]
    out_lines = capsys.readouterr().out.splitlines()
    assert out_lines == [
        "Rejected (generation timeout): model hung",
        "Retry: nothing has changed since the last generation_timeout. Type /retry "
        "again to resend the identical prompt.",
    ]


def test_second_retry_with_still_unchanged_scene_resends_exactly_once(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    call_log = []

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None):
        call_log.append(prompt)
        if len(call_log) == 1:
            return TurnResult(tag="generation_timeout", messages=["model hung"])
        store_arg.accept("object A:\n  val x = 1\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=1)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr(
        "builtins.input", _scripted_input(["timeout prompt", "/retry", "/retry"])
    )

    exit_code = cli.main([])

    assert exit_code == 0
    # The resend must reuse the exact same remembered prompt -- not the literal "/retry"
    # text -- and must happen only once (on the SECOND /retry, not the first).
    assert call_log == ["timeout prompt", "timeout prompt"]
    out_lines = _file_names(capsys.readouterr().out.splitlines())
    assert out_lines == [
        "Rejected (generation timeout): model hung",
        "Retry: nothing has changed since the last generation_timeout. Type /retry "
        "again to resend the identical prompt.",
        "Retry: resending: timeout prompt",
        "Turn 1: accepted → 001.scala",
        "Render window: refreshed",
    ]


def test_retry_with_scene_changed_via_hand_edit_resends_immediately_no_gate(
    monkeypatch, tmp_path, capsys
):
    # The frozen I/O & Edge-Case Matrix names both triggers for "scene changed since the
    # failure" -- "a hand edit OR another accepted turn" -- and check_hand_edit() never
    # goes through run_turn()/_execute_turn() at all, so this is a distinct code path from
    # test_retry_with_scene_changed_since_failure_resends_immediately_no_gate above.
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    run_turn_calls = []

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None):
        run_turn_calls.append(prompt)
        if len(run_turn_calls) == 1:
            return TurnResult(tag="generation_timeout", messages=["model hung"])
        # Second call: the /retry resend of the original failed prompt.
        store_arg.accept("object C:\n  val x = 3\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=2)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)

    hand_edit_calls = []

    def _fake_check_hand_edit(store_arg, known_scene, script_path=None):
        hand_edit_calls.append(known_scene)
        if len(hand_edit_calls) == 2:
            store_arg.accept("object HandEdited:\n  val x = 1\n", "<hand-edit>")
            return TurnResult(tag="accepted", messages=[], ordinal=1)
        return None

    monkeypatch.setattr(cli, "check_hand_edit", _fake_check_hand_edit)
    monkeypatch.setattr(
        "builtins.input", _scripted_input(["timeout prompt", "", "/retry"])
    )

    exit_code = cli.main([])

    assert exit_code == 0
    # The hand edit (detected on the second loop iteration) changed the tracked scene --
    # the single /retry on the third iteration resends the ORIGINAL failed prompt right
    # away, no confirmation-gate message in between.
    assert run_turn_calls == ["timeout prompt", "timeout prompt"]
    out_lines = capsys.readouterr().out.splitlines()
    assert not any("nothing has changed" in line for line in out_lines)
    assert "Turn 2: accepted → 002.scala" in _file_names(out_lines)


def test_retry_with_scene_changed_since_failure_resends_immediately_no_gate(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    call_log = []

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None):
        call_log.append(prompt)
        idx = len(call_log)
        if idx == 1:
            return TurnResult(tag="generation_timeout", messages=["model hung"])
        if idx == 2:
            store_arg.accept("object A:\n  val x = 1\n", prompt)
            return TurnResult(tag="accepted", messages=[], ordinal=1)
        # idx == 3: the /retry resend of the original failed prompt.
        store_arg.accept("object B:\n  val x = 2\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=2)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr(
        "builtins.input",
        _scripted_input(["timeout prompt", "unrelated accepted prompt", "/retry"]),
    )

    exit_code = cli.main([])

    assert exit_code == 0
    # An intervening accepted turn changed the scene -- the single /retry resends the
    # ORIGINAL failed prompt right away, no confirmation-gate message in between.
    assert call_log == ["timeout prompt", "unrelated accepted prompt", "timeout prompt"]
    out_lines = _file_names(capsys.readouterr().out.splitlines())
    assert out_lines == [
        "Rejected (generation timeout): model hung",
        "Turn 1: accepted → 001.scala",
        "Render window: refreshed",
        "Retry: resending: timeout prompt",
        "Turn 2: accepted → 002.scala",
        "Render window: refreshed",
    ]
    assert not any("nothing has changed" in line for line in out_lines)


def test_retry_resend_that_times_out_again_resets_an_unarmed_gate(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _refuse_render_window(monkeypatch)

    call_log = []

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None):
        call_log.append(prompt)
        return TurnResult(tag="generation_timeout", messages=["model hung again"])

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr(
        "builtins.input",
        _scripted_input(["timeout prompt", "/retry", "/retry", "/retry"]),
    )

    exit_code = cli.main([])

    assert exit_code == 0
    # Only two run_turn() calls total: the original failing prompt, and the one resend
    # triggered by the SECOND /retry. The fourth input ("/retry" again) must NOT resend a
    # third time -- a fresh, un-armed retry state replaced the old one when the resend
    # itself timed out again, so it must be re-confirmed from scratch.
    assert call_log == ["timeout prompt", "timeout prompt"]
    out_lines = capsys.readouterr().out.splitlines()
    arm_message = (
        "Retry: nothing has changed since the last generation_timeout. Type /retry "
        "again to resend the identical prompt."
    )
    assert out_lines == [
        "Rejected (generation timeout): model hung again",
        arm_message,
        "Retry: resending: timeout prompt",
        "Rejected (generation timeout): model hung again",
        arm_message,
    ]


# --- Story 22 review round: gaps two independent reviewers (blind-hunter, verification-gap)
# corroborated, plus one edge-case-hunter reject-adjacent gap worth locking down anyway --------


def test_retry_resend_that_raises_leaves_retry_state_untouched(monkeypatch, tmp_path, capsys):
    # blind-hunter + verification-gap, independently corroborated: an untyped exception
    # during a /retry resend must not silently clear the pending retry -- the user should
    # still be able to /retry again rather than being told "nothing to retry".
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _refuse_render_window(monkeypatch)

    call_log = []

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None):
        call_log.append(prompt)
        if len(call_log) == 1:
            return TurnResult(tag="generation_timeout", messages=["model hung"])
        if len(call_log) == 2:
            raise RuntimeError("transient network blip")
        return TurnResult(tag="generation_timeout", messages=["model hung"])

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr(
        "builtins.input", _scripted_input(["timeout prompt", "/retry", "/retry", "/retry"])
    )

    exit_code = cli.main([])

    assert exit_code == 0
    # Sequence: 1) fails with a timeout, arming the gate. 2) first /retry only arms/confirms
    # (no run_turn call). 3) second /retry resends -- run_turn RAISES this time. 4) a third
    # /retry must still see the pending retry_state (not wiped by the exception) and resend
    # again, rather than reporting "nothing to retry".
    assert call_log == ["timeout prompt", "timeout prompt", "timeout prompt"]
    out_lines = capsys.readouterr().out.splitlines()
    assert not any("nothing to retry" in line for line in out_lines)
    assert any("Turn error: transient network blip" in line for line in out_lines)


def test_normal_turn_exception_does_not_clear_a_pending_retry_state(
    monkeypatch, tmp_path, capsys
):
    # verifies the main-loop guard itself: an unrelated prompt's run_turn() raising (result is
    # None) must leave an existing pending retry_state untouched, exactly like any other
    # non-generation_timeout tag would.
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _refuse_render_window(monkeypatch)

    call_log = []

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None):
        call_log.append(prompt)
        if len(call_log) == 1:
            return TurnResult(tag="generation_timeout", messages=["model hung"])
        if len(call_log) == 2:
            raise RuntimeError("unrelated turn's own failure")
        return TurnResult(tag="accepted", messages=[], ordinal=1)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr(
        "builtins.input",
        _scripted_input(["timeout prompt", "an unrelated prompt", "/retry", "/retry"]),
    )

    exit_code = cli.main([])

    assert exit_code == 0
    # The gate is still unconfirmed after the unrelated prompt's own exception (retry_state
    # untouched) -- the first post-exception /retry only arms it, the second resends
    # "timeout prompt". Either way, retry_state survived the exception in between.
    assert call_log == ["timeout prompt", "an unrelated prompt", "timeout prompt"]
    out_lines = capsys.readouterr().out.splitlines()
    assert not any("nothing to retry" in line for line in out_lines)


def test_retry_resend_landing_on_a_non_timeout_rejection_can_be_retried_again(
    monkeypatch, tmp_path, capsys
):
    # A resend that lands on some other rejection tag resolves the timeout gate; that
    # rejection is itself retryable, without a gate (session 3, F71).
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _refuse_render_window(monkeypatch)

    call_log = []

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None):
        call_log.append(prompt)
        if len(call_log) == 1:
            return TurnResult(tag="generation_timeout", messages=["model hung"])
        if len(call_log) <= 3:
            return TurnResult(tag="local_finding", messages=["allowlist: disallowed import"])
        raise AssertionError("must not be called a fourth time")

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr(
        "builtins.input", _scripted_input(["timeout prompt", "/retry", "/retry", "/retry"])
    )

    exit_code = cli.main([])

    assert exit_code == 0
    # 1) timeout, arms gate. 2) first /retry only confirms. 3) second /retry resends -- lands
    # on local_finding. 4) third /retry resends that at once, no gate.
    assert call_log == ["timeout prompt", "timeout prompt", "timeout prompt"]


def test_retry_after_a_rejection_resends_the_request_at_once(monkeypatch, tmp_path, capsys):
    # Session 3, F71: "/retry" after a rejection said "no prior generation_timeout", although
    # it is the natural word for "try that again".
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    call_log = []

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None):
        call_log.append(prompt)
        if len(call_log) == 1:
            return TurnResult(tag="compile_errors", messages=["Not found: Icositetrachoron"])
        store_arg.accept("object A:\n  val x = 1\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=1)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr(
        "builtins.input", _scripted_input(["add a 24-cell above the sponge", "/retry", "/retry"])
    )

    assert cli.main([]) == 0

    assert call_log == ["add a 24-cell above the sponge"] * 2
    out = capsys.readouterr().out
    assert "Retry: resending: add a 24-cell above the sponge" in out
    assert out.splitlines()[-1] == "Retry: nothing to retry -- no failed request to resend."


def test_double_retry_after_a_successful_resend_reports_nothing_to_retry(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    call_log = []

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None):
        call_log.append(prompt)
        if len(call_log) == 1:
            return TurnResult(tag="generation_timeout", messages=["model hung"])
        store_arg.accept("object A:\n  val x = 1\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=1)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr(
        "builtins.input", _scripted_input(["timeout prompt", "/retry", "/retry", "/retry"])
    )

    exit_code = cli.main([])

    assert exit_code == 0
    # The resend (second /retry) succeeds. A THIRD /retry immediately after must not
    # re-resend the now-resolved prompt.
    assert call_log == ["timeout prompt", "timeout prompt"]
    out_lines = capsys.readouterr().out.splitlines()
    assert out_lines[-1] == "Retry: nothing to retry -- no failed request to resend."


def test_clarification_answer_is_threaded_into_the_original_request(
    monkeypatch, tmp_path, capsys
):
    # Reproduces the reported bug: a needs_clarification followed by a terse answer must
    # not send that answer to the model alone -- it must be merged with the original
    # request and the model's own stated reason.
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    call_log = []
    answered_log = []

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None, answered=False, **_kw):
        call_log.append(prompt)
        answered_log.append(answered)
        if len(call_log) == 1:
            return TurnResult(
                tag="needs_clarification",
                messages=["unspecified rotation axis (X, Y, or Z)"],
            )
        store_arg.accept("object A:\n  val x = 1\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=1)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr(
        "builtins.input", _scripted_input(["rotate the cube by 90 degrees", "z"])
    )

    exit_code = cli.main([])

    assert exit_code == 0
    assert call_log[0] == "rotate the cube by 90 degrees"
    merged = call_log[1]
    # The merged prompt must contain the original request, the model's stated reason, and
    # the user's terse answer -- not just "z" alone.
    assert "rotate the cube by 90 degrees" in merged
    assert "unspecified rotation axis (X, Y, or Z)" in merged
    assert "User's answer: z\n" in merged
    # Session 5 (F105): the answer is binding, and run_turn knows it was an answer.
    assert "Do not respond NEEDS_CLARIFICATION again" in merged
    assert answered_log == [False, True]
    out_lines = _file_names(capsys.readouterr().out.splitlines())
    assert out_lines == [
        "Rejected (needs clarification): unspecified rotation axis (X, Y, or Z)",
        "  Your next line continues this request; /drop abandons it.",
        "Turn 1: accepted → 001.scala",
        "Render window: refreshed",
    ]


def test_unsupported_rejection_passes_the_declined_request_as_context_only(
    monkeypatch, tmp_path, capsys
):
    # Usability review 2026-09 (F16, msa#3): unlike needs_clarification, an "unsupported"
    # rejection's follow-up line is NOT merged into the original request -- nothing about the
    # next line resolves "the DSL cannot do this." But session 3 (F77) lost what the follow-up
    # referred to ("the emissive sphere in the centre" -- of the sponge, as the declined
    # request said), so the declined request goes along as context, the follow-up being the
    # request.
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    call_log = []

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None):
        call_log.append(prompt)
        if len(call_log) == 1:
            return TurnResult(
                tag="unsupported",
                messages=["no glow or halo exists -- nearest: an emissive surface"],
            )
        store_arg.accept("object A:\n  val x = 1\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=1)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr(
        "builtins.input", _scripted_input(["give it a glowing halo", "make a red cube instead"])
    )

    exit_code = cli.main([])

    assert exit_code == 0
    assert call_log[0] == "give it a glowing halo"
    assert call_log[1].startswith("make a red cube instead")
    assert "declined" in call_log[1]
    assert "give it a glowing halo" in call_log[1]
    assert "nearest: an emissive surface" in call_log[1]


def test_two_consecutive_clarification_rounds_compound_both_reasons(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    call_log = []

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None, **_kw):
        call_log.append(prompt)
        idx = len(call_log)
        if idx == 1:
            return TurnResult(tag="needs_clarification", messages=["which axis?"])
        if idx == 2:
            return TurnResult(tag="needs_clarification", messages=["which direction?"])
        store_arg.accept("object A:\n  val x = 1\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=1)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr("builtins.input", _scripted_input(["rotate it", "z", "clockwise"]))

    exit_code = cli.main([])

    assert exit_code == 0
    third_prompt = call_log[2]
    # The third call must carry the ENTIRE compounded history -- original request, both
    # clarification rounds' reasons, and both of the user's answers -- not just the latest.
    assert "rotate it" in third_prompt
    assert "which axis?" in third_prompt
    assert "z" in third_prompt
    assert "which direction?" in third_prompt
    assert "User's answer: clockwise\n" in third_prompt


def test_clarification_state_clears_on_any_other_outcome_so_the_next_line_is_sent_raw(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    call_log = []

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None, **_kw):
        call_log.append(prompt)
        idx = len(call_log)
        if idx == 1:
            return TurnResult(tag="needs_clarification", messages=["which axis?"])
        if idx == 2:
            # Resolves the clarification, but NOT via acceptance -- an infrastructure
            # failure, which says nothing about the request. clarification_state must clear.
            # (Was compile_errors; since usability review F4 a gauntlet rejection threads
            # the next line into the rejected request instead -- see the tests below.)
            return TurnResult(
                tag="subprocess_failed", messages=["validator process exited unexpectedly"]
            )
        # Third call: a brand-new, unrelated prompt -- must be sent completely raw, with
        # no trace of the earlier (now-resolved) clarification round.
        store_arg.accept("object B:\n  val x = 2\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=1)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr(
        "builtins.input",
        _scripted_input(["rotate it", "z", "a completely unrelated new prompt"]),
    )

    exit_code = cli.main([])

    assert exit_code == 0
    assert call_log[2] == "a completely unrelated new prompt"


# --- usability review 2026-09 (F4): a follow-up to a rejected turn keeps the request ---------


def _run_rejection_then_follow_up(monkeypatch, tmp_path, rejection_tag):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)
    call_log = []

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None):
        call_log.append(prompt)
        if len(call_log) == 1:
            return TurnResult(tag=rejection_tag, messages=["common-sphere: vertices not on a sphere"])
        store_arg.accept("object A:\n  val x = 1\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=1)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr(
        "builtins.input",
        _scripted_input(
            ["a glass tesseract sponge, dark background", "start at level 0 and grow from there"]
        ),
    )
    assert cli.main([]) == 0
    return call_log


def test_follow_up_to_a_rejected_turn_is_threaded_into_the_rejected_request(
    monkeypatch, tmp_path
):
    call_log = _run_rejection_then_follow_up(monkeypatch, tmp_path, "lint_findings")

    merged = call_log[1]
    assert merged.startswith("a glass tesseract sponge, dark background")
    assert "rejected: lint_findings: common-sphere: vertices not on a sphere" in merged
    assert merged.endswith("keep everything else it asked for: start at level 0 and grow from there")


def test_accepted_turn_names_the_settings_it_removed(monkeypatch, tmp_path, capsys):
    # Usability review 2026-09 (F29): a repair turn silently deleted the xyz colouring.
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None):
        store_arg.accept("object A:\n  val x = 1\n", prompt)
        return TurnResult(
            tag="accepted", messages=[], ordinal=1, removed_properties=["proceduralType"]
        )

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr("builtins.input", _scripted_input(["make it glass"]))

    assert cli.main([]) == 0
    assert "  Note: this turn removed proceduralType" in capsys.readouterr().out.splitlines()


def test_accepted_turn_warns_about_an_unrequested_change(monkeypatch, tmp_path, capsys):
    # Usability review 2026-09 (F8): a revise turn silently moved the sponge.
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None):
        store_arg.accept("object A:\n  val x = 1\n", prompt)
        return TurnResult(
            tag="accepted",
            messages=[],
            ordinal=1,
            warnings=["also moved the Sponge from (0.0, 0.0, 0.0) to (3.0, 0.0, 0.0)"],
        )

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr("builtins.input", _scripted_input(["make it glass"]))

    assert cli.main([]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "  Warning: also moved the Sponge from (0.0, 0.0, 0.0) to (3.0, 0.0, 0.0)" in lines


def test_follow_up_to_an_infrastructure_failure_is_sent_alone(monkeypatch, tmp_path):
    call_log = _run_rejection_then_follow_up(monkeypatch, tmp_path, "subprocess_failed")

    assert call_log[1] == "start at level 0 and grow from there"


# --- usability review 2026-09: the window never outlives the REPL (W4) and a crashed ----------
# --- window is reported in the REPL instead of only in render.stderr.log (F12) ----------------


class _FakeWindow:
    """A render-window process handle: running until `exit_code` is set or it is terminated."""

    def __init__(self) -> None:
        self.exit_code: Optional[int] = None
        self.terminated = False

    def poll(self) -> Optional[int]:
        return self.exit_code

    def terminate(self) -> None:
        self.terminated = True
        self.exit_code = -15

    def wait(self, timeout: Optional[float] = None) -> int:
        return self.exit_code if self.exit_code is not None else 0

    def kill(self) -> None:
        self.exit_code = -9


def _accept_every_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_run_turn(
        prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None
    ):
        store_arg.accept("object A:\n  val x = 1\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=1)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)


def test_repl_exit_closes_the_render_window(monkeypatch, tmp_path):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    window = _FakeWindow()
    _stub_render_window(monkeypatch, RenderWindowResult(process=window))
    _accept_every_turn(monkeypatch)
    monkeypatch.setattr("builtins.input", _scripted_input(["add a sphere"]))

    exit_code = cli.main([])

    assert exit_code == 0
    assert window.terminated is True


def test_crashed_render_window_is_reported_once(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    window = _FakeWindow()

    def _crashing_refresh(scene_file, *args, **kwargs):
        Path(scene_file).parent.joinpath("render.stderr.log").write_text(
            "Error: OptiX rendering hit an unrecoverable CUDA error, restart required\n"
        )
        window.exit_code = 1
        return RenderWindowResult(process=window)

    monkeypatch.setattr(cli, "refresh_render_window", _crashing_refresh)
    _accept_every_turn(monkeypatch)
    monkeypatch.setattr("builtins.input", _scripted_input(["add a sphere", "", ""]))

    exit_code = cli.main([])

    assert exit_code == 0
    crash_lines = [
        line
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("Render window: crashed")
    ]
    assert crash_lines == [
        "Render window: crashed - exit 1: Error: OptiX rendering hit an unrecoverable CUDA "
        "error, restart required"
    ]
    # A crashed window is no longer tracked, so REPL exit doesn't try to close it again.
    assert window.terminated is False


def test_frame_build_failures_are_reported_once_each(monkeypatch, tmp_path, capsys):
    # Usability review 2026-09, F44 (menger#54): a frame that fails to build leaves the last
    # good frame on screen; the REPL now says so instead of the window looking frozen.
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    window = _FakeWindow()
    logs = []

    # The window reports failed frames as `frame_failed` events (menger#82), not log lines.
    def _event(detail):
        return json.dumps({"v": 1, "kind": "frame_failed", "detail": detail, "time": "t"}) + "\n"

    def _failing_refresh(scene_file, *args, **kwargs):
        events = Path(str(scene_file) + ".events.jsonl")
        events.write_text(_event("t=0.5: boom"))
        logs.append(events)
        return RenderWindowResult(process=window)

    lines = iter(["add a sphere", "", ""])

    def _input(prompt=""):
        line = next(lines, None)
        if line is None:
            raise EOFError
        if logs and line == "" and "rotation" not in logs[0].read_text():
            with logs[0].open("a") as f:
                f.write(_event("rebuild after 4D rotation: bad"))
        return line

    monkeypatch.setattr(cli, "refresh_render_window", _failing_refresh)
    _accept_every_turn(monkeypatch)
    monkeypatch.setattr("builtins.input", _input)

    assert cli.main([]) == 0

    reported = [
        line for line in capsys.readouterr().out.splitlines() if "failed to build" in line
    ]
    assert reported == [
        "Render window: frame failed to build - t=0.5: boom",
        "Render window: frame failed to build - rebuild after 4D rotation: bad",
    ]


# --- Usability review 2026-09, session 2: REPL output layout (F50/F38), /drop (F48), Ctrl-C (F51)


def _repl_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)


def test_accepted_turn_shows_file_readback_and_warnings_on_own_lines(
    monkeypatch, tmp_path, capsys
):
    _repl_env(monkeypatch, tmp_path)

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, **kw):
        store_arg.accept("object A:\n  val x = 1\n", prompt)
        return TurnResult(
            tag="accepted", messages=[], ordinal=1,
            readback_summary="A wooden cube at the origin.",
            warnings=["camera moved"],
        )

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr("builtins.input", _scripted_input(["make it from wood"]))

    assert cli.main([]) == 0
    assert _file_names(capsys.readouterr().out.splitlines()) == [
        "Turn 1: accepted → 001.scala",
        "  Readback: A wooden cube at the origin.",
        "  Warning: camera moved",
        "Render window: refreshed",
    ]


def test_rejected_turn_names_the_kept_candidate(monkeypatch, tmp_path, capsys):
    _repl_env(monkeypatch, tmp_path)

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, **kw):
        store_arg.record_rejected(prompt, "compile_errors: boom", scene_text="object Bad\n")
        return TurnResult(tag="compile_errors", messages=["boom"])

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr("builtins.input", _scripted_input(["add a broken thing"]))

    assert cli.main([]) == 0
    assert _file_names(capsys.readouterr().out.splitlines()) == [
        "Rejected (compile errors): boom",
        "  Candidate kept: rejected-001.scala",
        "  Your next line continues this request; /drop abandons it.",
    ]


def test_rejection_without_a_candidate_does_not_name_an_older_one(monkeypatch, tmp_path, capsys):
    _repl_env(monkeypatch, tmp_path)
    calls = []

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, **kw):
        calls.append(prompt)
        if len(calls) == 1:
            store_arg.record_rejected(prompt, "compile_errors: boom", scene_text="object Bad\n")
            return TurnResult(tag="compile_errors", messages=["boom"])
        return TurnResult(tag="generation_timeout", messages=["model hung"])

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr("builtins.input", _scripted_input(["first", "/drop", "second"]))

    assert cli.main([]) == 0
    out = _file_names(capsys.readouterr().out.splitlines())
    assert out.count("  Candidate kept: rejected-001.scala") == 1
    assert out[-1] == "Rejected (generation timeout): model hung"


def test_drop_abandons_the_pending_request(monkeypatch, tmp_path, capsys):
    _repl_env(monkeypatch, tmp_path)
    sent = []
    prompts = []
    lines = iter(["rotate the cube", "/drop", "add a sphere"])

    def _fake_input(prompt=""):
        prompts.append(prompt)
        try:
            return next(lines)
        except StopIteration:
            raise EOFError from None

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, **kw):
        sent.append(prompt)
        if len(sent) == 1:
            return TurnResult(tag="needs_clarification", messages=["which axis?"])
        store_arg.accept("object A:\n  val x = 1\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=1)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr("builtins.input", _fake_input)

    assert cli.main([]) == 0
    # The line after /drop is sent alone, not merged into the abandoned request.
    assert sent == ["rotate the cube", "add a sphere"]
    # The prompt shows the threading while a request is pending, and not after /drop.
    assert prompts[:3] == ["> ", "(continuing) > ", "> "]
    assert "Dropped the pending request; your next line starts a new one." in (
        capsys.readouterr().out.splitlines()
    )


def test_drop_with_nothing_pending_says_so(monkeypatch, tmp_path, capsys):
    _repl_env(monkeypatch, tmp_path)
    _refuse_run_turn(monkeypatch)
    monkeypatch.setattr("builtins.input", _scripted_input(["/drop"]))

    assert cli.main([]) == 0
    assert capsys.readouterr().out.splitlines() == ["Drop: no pending request."]


@pytest.mark.parametrize("command", ["/exit", "/quit", "  /exit  "])
def test_exit_ends_the_session_without_a_model_call(monkeypatch, tmp_path, capsys, command):
    # Session 5 (F107): "/exit" was sent to the model as a request.
    _repl_env(monkeypatch, tmp_path)
    _refuse_run_turn(monkeypatch)
    monkeypatch.setattr("builtins.input", _scripted_input([command, "a red sphere"]))

    assert cli.main([]) == 0
    assert capsys.readouterr().out == ""


def test_ctrl_c_during_a_turn_abandons_the_turn_not_the_repl(monkeypatch, tmp_path, capsys):
    _repl_env(monkeypatch, tmp_path)
    sent = []

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, **kw):
        sent.append(prompt)
        if len(sent) == 1:
            raise KeyboardInterrupt
        store_arg.accept("object A:\n  val x = 1\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=1)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr("builtins.input", _scripted_input(["slow request", "next request"]))

    assert cli.main([]) == 0
    assert sent == ["slow request", "next request"]
    assert _file_names(capsys.readouterr().out.splitlines()) == [
        "Turn interrupted (Ctrl-C).",
        "Turn 1: accepted → 001.scala",
        "Render window: refreshed",
    ]


def test_ctrl_c_during_a_consult_abandons_the_question(monkeypatch, tmp_path, capsys):
    _repl_env(monkeypatch, tmp_path)
    _refuse_run_turn(monkeypatch)

    def _interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "answer_consult", _interrupted)
    monkeypatch.setattr("builtins.input", _scripted_input(["/ask where is the light?"]))

    assert cli.main([]) == 0
    assert capsys.readouterr().out.splitlines() == ["Consult interrupted (Ctrl-C)."]


def test_unsupported_rejection_writes_a_ticket_draft_and_says_where(
    monkeypatch, tmp_path, capsys
):
    # Usability review 2026-09, session 2 (F49, msa#17): adapters/tickets.py existed but was
    # never used; an "unsupported" decline now leaves a draft for the separate filing script.
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None):
        return TurnResult(
            tag="unsupported",
            messages=["no glow or halo exists -- nearest: an emissive surface"],
        )

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr("builtins.input", _scripted_input(["give it a glowing halo"]))

    assert cli.main([]) == 0

    draft_lines = [line for line in capsys.readouterr().out.splitlines() if "Ticket draft:" in line]
    assert len(draft_lines) == 1
    draft = draft_lines[0].split("Ticket draft: ", 1)[1]
    text = open(draft, encoding="utf-8").read()
    assert "no glow or halo exists" in text
    assert "an emissive surface" in text
    assert "give it a glowing halo" in text


def test_help_documents_drop_ticket_drafts_and_self_repair(capsys):
    # Usability session 3 prep: --help predated the session-2 fixes. It must name /drop (F48),
    # the ticket draft an "unsupported" decline writes (F49) and the bounded repair rounds (F47).
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "/drop" in text
    assert "ticket draft" in text
    assert "repairing" in text


# --- usability review 2026-10, session 3: F57/F61 render window status from what it says -----


class _LiveWindow:
    """A running window process stand-in."""

    def poll(self):
        return None


def _after_reload(event):
    window = _LiveWindow()
    returned = cli._after_reload(event, Path("/s/current.scala"), "/fake/launcher", window)
    return window, returned


def test_a_confirmed_reload_prints_reloaded_and_keeps_tracking_the_window(capsys):
    window, returned = _after_reload(WindowEvent("reloaded"))

    assert capsys.readouterr().out.strip() == "Render window: reloaded"
    assert returned is window


def test_a_window_without_a_log_keeps_the_old_reloaded_wording(capsys):
    _after_reload(WindowEvent("unavailable"))

    assert capsys.readouterr().out.strip() == "Render window: reloaded"


def test_a_failed_reload_says_so_and_names_the_reason(capsys):
    window, returned = _after_reload(WindowEvent("reload_failed", "compile error"))

    out = capsys.readouterr().out
    assert "Render window: reload failed - compile error" in out
    assert "keeps the previous scene" in out
    assert returned is window


def test_a_reload_nobody_confirmed_is_not_called_reloaded(capsys):
    window, returned = _after_reload(None)

    out = capsys.readouterr().out
    assert "reloaded" not in out.replace("not confirmed the reload", "")
    assert "has not confirmed the reload" in out
    assert returned is window


def test_a_window_still_on_its_cold_first_frame_is_not_called_unconfirmed(capsys):
    # msa#64: the first frame takes ~35 s (OptiX cold start); the window had said frame_slow/up.
    window, returned = _after_reload(WindowEvent("rendering"))

    out = capsys.readouterr().out
    assert "still rendering its first frame" in out
    assert "will say when the reload is shown" in out
    assert "has not confirmed" not in out
    assert returned is window


def test_a_window_that_died_on_the_reload_is_reported_as_crashed(monkeypatch, capsys):
    monkeypatch.setattr(cli, "crash_report", lambda process, scene: "exit 0: Failed to create")

    _, returned = _after_reload(WindowEvent("startup_failed", "Failed to create"))

    assert "Render window: crashed - exit 0: Failed to create" in capsys.readouterr().out
    assert returned is None


def test_a_scene_kind_change_restarts_the_window(monkeypatch, capsys):
    fresh = _LiveWindow()
    monkeypatch.setattr(
        cli, "refresh_render_window", lambda *a, **kw: RenderWindowResult(process=fresh)
    )
    monkeypatch.setattr(cli, "wait_for_window_event", lambda *a, **kw: WindowEvent("up"))

    _, returned = _after_reload(WindowEvent("kind_changed"))

    assert (
        "Render window: refreshed (the scene changed between static and animated)"
        in capsys.readouterr().out
    )
    assert returned is fresh


def test_a_launched_window_that_cannot_build_its_first_scene_is_reported_as_crashed(
    monkeypatch, capsys
):
    monkeypatch.setattr(
        cli, "refresh_render_window", lambda *a, **kw: RenderWindowResult(process=_LiveWindow())
    )
    monkeypatch.setattr(
        cli,
        "wait_for_window_event",
        lambda *a, **kw: WindowEvent("startup_failed", "preview scene: level out of range"),
    )
    monkeypatch.setattr(cli, "crash_report", lambda process, scene: None)

    returned = cli._launch_window(Path("/s/current.scala"), "/fake/launcher", None)

    assert "Render window: crashed - preview scene: level out of range" in capsys.readouterr().out
    assert returned is None


def test_a_launched_window_that_comes_up_is_refreshed(monkeypatch, capsys):
    window = _LiveWindow()
    monkeypatch.setattr(
        cli, "refresh_render_window", lambda *a, **kw: RenderWindowResult(process=window)
    )
    monkeypatch.setattr(cli, "wait_for_window_event", lambda *a, **kw: WindowEvent("up"))

    returned = cli._launch_window(Path("/s/current.scala"), "/fake/launcher", None)

    assert capsys.readouterr().out.strip() == "Render window: refreshed"
    assert returned is window


def test_an_unchanged_turn_is_not_shown_as_a_rejection():
    # F76: live and on resume, "No change made: ..." stands alone, not "Rejected (unchanged)".
    result = TurnResult(tag="unchanged", messages=["No change made: same scene."])

    assert formatting._format_turn_result(result) == "No change made: same scene."
    entry = {"outcome": "rejected", "reason": "unchanged: No change made: same scene."}
    assert cli._format_history_entry(entry) == "No change made: same scene."


def test_a_budget_finding_is_labelled_over_budget():
    # Session 5 (F109, msa#48): it was shown as "Rejected (lint findings)".
    result = TurnResult(tag="lint_findings", messages=["scene-budget: 260112384 triangles", "Lower it?"])
    assert formatting._format_turn_result(result).startswith("Rejected (over budget):")
    other = TurnResult(tag="lint_findings", messages=["camera-inside: the camera is inside"])
    assert formatting._format_turn_result(other).startswith("Rejected (lint findings)")


def test_every_over_budget_rejection_asks_for_a_level_once():
    # Session 6 (msa#48): a repair that changed the scene ended with the totals and no question.
    from core.turn import BUDGET_QUESTION

    plain = TurnResult(tag="lint_findings", messages=["scene-budget: 50331648 triangles"])
    assert formatting._format_turn_result(plain).count(BUDGET_QUESTION) == 1
    asked = TurnResult(tag="lint_findings",
                       messages=["scene-budget: 50331648 triangles", f"Over. {BUDGET_QUESTION}"])
    assert formatting._format_turn_result(asked).count(BUDGET_QUESTION) == 1


def test_not_done_parts_are_printed():
    result = TurnResult(
        tag="accepted", messages=[], ordinal=2, readback_summary="a tesseract",
        not_done=["extrusion along w -- nearest: a Tesseract"],
    )

    assert "\n  Not done: extrusion along w -- nearest: a Tesseract" in formatting._format_turn_result(result)


def test_carried_over_and_removed_not_done_lines_are_printed_once_each():
    # Usability review 2026-10, session 4 (F91): earlier items are counted, not repeated.
    result = TurnResult(
        tag="accepted", messages=[], ordinal=3, readback_summary="a sponge",
        stale_not_done=["steel -- nearest: Material.Chrome"], carried_over=2,
    )

    text = formatting._format_turn_result(result)

    assert "\n  Note: removed the outdated Not done line: steel -- nearest: Material.Chrome" in text
    assert "\n  (2 earlier warning(s) / Not done item(s) still apply)" in text
    assert "Warning:" not in text


def test_value_changes_and_unasked_choices_are_printed():
    # Session 4 (F90, F93): the change list comes from evaluated values, not the readback.
    result = TurnResult(
        tag="accepted", messages=[], ordinal=2, readback_summary="a sponge",
        changes=["duration: 10 s -> 20 s"], notes=["chose for the sponge, unasked: size 2.5"],
    )
    nothing = TurnResult(tag="accepted", messages=[], ordinal=3, changes=[])

    assert "\n  Changed: duration: 10 s -> 20 s\n  Note: chose for the sponge, unasked: size 2.5" in (
        formatting._format_turn_result(result)
    )
    assert "\n  Changed: no value (only code layout or comments)" in formatting._format_turn_result(nothing)
    assert "Changed:" not in formatting._format_turn_result(TurnResult(tag="accepted", messages=[], ordinal=1))


def test_open_lists_the_current_scenes_warnings_and_not_done(monkeypatch, tmp_path, capsys):
    # Session 4: with each item printed once, /open shows them all again on demand.
    _repl_env(monkeypatch, tmp_path)
    _refuse_run_turn(monkeypatch)
    monkeypatch.setattr(cli, "open_items", lambda scene, manifest, snapshots: (
        ["glass on a TesseractSponge renders chaotically"], ["a glowing orb -- nearest: a sphere"]
    ))
    monkeypatch.setattr(cli.SceneStore, "current_scene", lambda self: "object A:\n  val x = 1\n")
    monkeypatch.setattr("builtins.input", _scripted_input(["/open"]))

    assert cli.main([]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "Open for the current scene:",
        "  Warning: glass on a TesseractSponge renders chaotically",
        "  Not done: a glowing orb -- nearest: a sphere",
    ]


def test_a_cut_off_line_is_asked_about_and_joined_with_the_next(monkeypatch, tmp_path, capsys):
    # Session 4, 8b: a copy-paste split "... cycles steel," from "  glass, diamond, ruby,
    # gold"; the agent invented the rest. Now it asks, without a model call, and joins.
    _repl_env(monkeypatch, tmp_path)
    sent = []

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, **kw):
        sent.append(prompt)
        store_arg.accept("object A:\n  val x = 1\n", prompt)
        return TurnResult(tag="accepted", messages=[], ordinal=1)

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr(
        "builtins.input", _scripted_input(["the material cycles steel,", "glass and gold"])
    )

    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert 'looks cut off after "the material cycles steel,"' in out
    assert len(sent) == 1
    assert sent[0].startswith("the material cycles steel,") and "glass and gold" in sent[0]


def test_open_without_a_scene_says_so(monkeypatch, tmp_path, capsys):
    _repl_env(monkeypatch, tmp_path)
    _refuse_run_turn(monkeypatch)
    monkeypatch.setattr("builtins.input", _scripted_input(["/open"]))

    assert cli.main([]) == 0
    assert capsys.readouterr().out.splitlines() == ["Open: no scene yet."]


def test_a_not_done_part_of_an_accepted_turn_writes_a_ticket_draft(monkeypatch, tmp_path, capsys):
    # F81: a part the scene could not do gets a ticket draft, like a full decline (F49).
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _stub_render_window(monkeypatch)

    def _fake_run_turn(prompt, prior_scene, manifest, corpus, adapter, store_arg, script_path, on_stage=None):
        return TurnResult(
            tag="accepted", messages=[], ordinal=1, readback_summary="a tesseract",
            not_done=["no 5D penteract -- nearest: a Tesseract"],
        )

    monkeypatch.setattr(cli, "run_turn", _fake_run_turn)
    monkeypatch.setattr("builtins.input", _scripted_input(["extrude it into a penteract"]))

    assert cli.main([]) == 0

    out = capsys.readouterr().out
    assert "Not done: no 5D penteract -- nearest: a Tesseract" in out
    draft = next(line for line in out.splitlines() if "Ticket draft:" in line)
    draft = draft.split("Ticket draft: ", 1)[1]
    assert "no 5D penteract" in open(draft, encoding="utf-8").read()


def test_a_rejection_puts_reasons_and_the_nearest_on_their_own_lines():
    # Session 3, F80b: "Rejected (unsupported): ... -- nearest: ..." was one very long line.
    unsupported = TurnResult(
        tag="unsupported", messages=["no glow or halo exists -- nearest: an emissive surface"]
    )
    compile_failure = TurnResult(
        tag="compile_errors",
        messages=["Compilation of 'a.scala' failed:\nline 3: Not found: X", "lint: too dark"],
    )

    assert formatting._format_turn_result(unsupported) == (
        "Rejected (unsupported):\n  no glow or halo exists\n  Nearest: an emissive surface"
    )
    assert formatting._format_turn_result(compile_failure) == (
        "Rejected (compile errors):\n  Compilation of 'a.scala' failed:\n  line 3: Not found: X"
        "\n  lint: too dark"
    )
    assert formatting._format_turn_result(TurnResult(tag="local_finding", messages=["bad thing"])) == (
        "Rejected (local finding): bad thing"
    )


def test_long_lines_wrap_at_words_under_their_label_on_a_terminal(monkeypatch):
    # Session 4 (F103): "multiline output is printed all on one line with random word breaks".
    monkeypatch.setattr(formatting.sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(
        formatting.shutil, "get_terminal_size", lambda *a: os.terminal_size((40, 24))
    )
    text = "  Readback: a level-2 glass sponge with a dark background and two lights"

    wrapped = formatting._wrap_for_terminal(text).splitlines()

    assert all(len(line) <= 40 for line in wrapped)
    assert wrapped[1].startswith(" " * len("  Readback: ")) and wrapped[1].strip()
    assert " ".join(w.strip() for w in wrapped).replace("Readback:  ", "Readback: ") == text.strip()


def test_output_is_not_wrapped_off_a_terminal(monkeypatch):
    monkeypatch.setattr(formatting.sys.stdout, "isatty", lambda: False, raising=False)
    text = "  Readback: " + "word " * 40

    assert formatting._wrap_for_terminal(text) == text


def test_the_window_watcher_reports_a_crash_while_waiting_once(monkeypatch, tmp_path, capsys):
    # Session 4, 3.6 (F88): the window ran out of memory minutes after the turn, unreported.
    import time

    class _Crashed:
        pid = 4242

        def poll(self):
            return 1

    store = SceneStore.create_session(tmp_path)
    store.accept("object A:\n  val x = 1\n", "first")
    monkeypatch.setattr(cli, "crash_report", lambda process, path: "java.lang.OutOfMemoryError")
    watcher = cli._WindowWatcher(store, poll_seconds=0.01)
    process = _Crashed()

    watcher.watch(process)
    time.sleep(0.2)
    watcher.stop()

    assert capsys.readouterr().out.count("Render window: crashed - java.lang.OutOfMemoryError") == 1
    assert watcher.already_reported(process)
    assert cli._report_render_crash(store, process, watcher) is None
    assert "crashed" not in capsys.readouterr().out


def test_main_wires_the_real_validator_into_the_turn_port(monkeypatch, tmp_path):
    # Review 2026-10-14 (msa#34): core no longer imports the validator adapter; main() is where
    # it is chosen. Unwired, every turn would report "no scene validator configured".
    import core.turn
    from adapters.scene_validator import validate_scene

    monkeypatch.setattr(core.turn, "validate_scene", core.turn._no_validator)
    monkeypatch.setenv("MENGER_SCENE_VALIDATOR_SCRIPT", "/fake/validator.sh")
    _set_render_launcher_env(monkeypatch)
    monkeypatch.setenv("MENGER_AGENT_SESSIONS_DIR", str(tmp_path / "sessions"))
    _stub_model_adapter(monkeypatch)
    _refuse_run_turn(monkeypatch)
    monkeypatch.setattr("builtins.input", _scripted_input([]))

    assert cli.main([]) == 0
    assert core.turn.validate_scene is validate_scene
