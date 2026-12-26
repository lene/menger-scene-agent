"""Token usage per session (msa#35): recorded per call in model-calls.jsonl, totalled by the
recording adapter, shown by `/usage`, and capped by MENGER_AGENT_SESSION_INPUT_TOKENS -- a turn
over the cap is refused before any model call."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Optional

import pytest

import cli
from adapters.model import ModelError, ModelRequest
from adapters.provenance import RecordingModelAdapter
from adapters.scene_store import SceneStore
from core.ports import ModelText, Usage
from core.types import TurnResult
from repl.session import COMMANDS, TurnState, _consult, command_for, execute_turn
from repl.usage import (
    DEFAULT_SESSION_INPUT_TOKENS,
    SESSION_INPUT_TOKENS_ENV,
    session_input_limit,
)

_REQUEST = ModelRequest(system_prompt="s", user_prompt="u")


class _Fake:
    def __init__(self, *results):
        self.results = list(results)

    def complete(self, request):
        return self.results.pop(0)


def _recorder(tmp_path, *results, limit: Optional[int] = None) -> RecordingModelAdapter:
    return RecordingModelAdapter(_Fake(*results), tmp_path / "model-calls.jsonl", limit)


def _entries(tmp_path) -> list:
    return [json.loads(line) for line in (tmp_path / "model-calls.jsonl").read_text().splitlines()]


# --- recording -------------------------------------------------------------------------------


def test_each_call_records_its_usage_and_the_session_totals_them(tmp_path):
    recorder = _recorder(
        tmp_path,
        ModelText("one", Usage(1000, 50, 800, 100)),
        ModelError(kind="invalid_output", message="truncated", usage=Usage(1000, 16000, 1000)),
        "no usage reported",
    )

    for _ in range(3):
        recorder.complete(_REQUEST)

    first, second, third = _entries(tmp_path)
    assert first["usage"] == {
        "input_tokens": 1000, "output_tokens": 50, "cached_input_tokens": 800,
        "cache_write_tokens": 100,
    }
    assert second["usage"]["output_tokens"] == 16000 and "error" in second
    assert "usage" not in third
    assert recorder.session_usage == Usage(2000, 16050, 1800, 100)


def test_a_resumed_session_starts_from_what_the_earlier_runs_used(tmp_path):
    _recorder(tmp_path, ModelText("one", Usage(1000, 50))).complete(_REQUEST)
    with open(tmp_path / "model-calls.jsonl", "a", encoding="utf-8") as f:
        f.write("not json\n")  # a torn write must not lose the rest

    resumed = _recorder(tmp_path, ModelText("two", Usage(500, 5)))
    resumed.complete(_REQUEST)

    assert resumed.session_usage == Usage(1500, 55)


# --- /usage ----------------------------------------------------------------------------------


def _ctx(adapter: Any, tmp_path) -> Any:
    return SimpleNamespace(manifest={}, corpus={}, adapter=adapter,
                           store=SceneStore.create_session(tmp_path / "s"), script_path=None,
                           render_launcher_path="menger-app")


def test_usage_command_shows_the_session_total_and_the_cap(tmp_path, capsys):
    recorder = _recorder(tmp_path, ModelText("one", Usage(1234567, 890, 1000000, 5000)), limit=5000000)
    recorder.complete(_REQUEST)

    assert "/usage" in COMMANDS
    command_for("/usage")(_ctx(recorder, tmp_path), None, TurnState(prior_scene=None), "/usage")

    out = capsys.readouterr().out
    assert "1,234,567 input tokens" in out and "1,000,000 cached" in out
    assert "890 output" in out
    assert "5,000,000" in out and SESSION_INPUT_TOKENS_ENV in out


def test_usage_command_without_a_recording_adapter_says_so(tmp_path, capsys):
    command_for("/usage")(_ctx(object(), tmp_path), None, TurnState(prior_scene=None), "/usage")

    assert "No token usage recorded" in capsys.readouterr().out


# --- the cap ---------------------------------------------------------------------------------


def _over_the_cap(tmp_path) -> RecordingModelAdapter:
    recorder = _recorder(tmp_path, ModelText("one", Usage(5000, 10, 4000)), limit=5000)
    recorder.complete(_REQUEST)
    return recorder


def test_a_turn_over_the_cap_is_refused_before_any_model_call(tmp_path, capsys):
    def run_turn(*args, **kwargs):
        raise AssertionError("a model call was made")

    ports = SimpleNamespace(run_turn=run_turn)

    result = execute_turn(_ctx(_over_the_cap(tmp_path), tmp_path), ports, TurnState(prior_scene=None), "x")

    assert result is None
    out = capsys.readouterr().out
    assert "5,000 input tokens" in out and SESSION_INPUT_TOKENS_ENV in out


def test_an_ask_over_the_cap_is_refused_before_any_model_call(tmp_path, capsys):
    def answer_consult(*args, **kwargs):
        raise AssertionError("a model call was made")

    _consult(_ctx(_over_the_cap(tmp_path), tmp_path), SimpleNamespace(answer_consult=answer_consult),
             TurnState(prior_scene=None), "/ask why?")

    assert SESSION_INPUT_TOKENS_ENV in capsys.readouterr().out


def test_a_turn_under_the_cap_runs(tmp_path):
    recorder = _recorder(tmp_path, ModelText("one", Usage(4999, 10)), limit=5000)
    recorder.complete(_REQUEST)
    ran: list = []

    def run_turn(*args, **kwargs):
        ran.append(True)
        return TurnResult(tag="unchanged", messages=["No change made."])

    execute_turn(_ctx(recorder, tmp_path), SimpleNamespace(run_turn=run_turn), TurnState(prior_scene=None), "x")

    assert ran


def test_no_cap_means_no_refusal(tmp_path):
    recorder = _recorder(tmp_path, ModelText("one", Usage(10**9, 10)), limit=None)
    recorder.complete(_REQUEST)
    ran: list = []

    def run_turn(*args, **kwargs):
        ran.append(True)
        return TurnResult(tag="unchanged", messages=["No change made."])

    execute_turn(_ctx(recorder, tmp_path), SimpleNamespace(run_turn=run_turn), TurnState(prior_scene=None), "x")

    assert ran


# --- the cap's configuration -----------------------------------------------------------------


def test_the_cap_defaults_to_twenty_million_input_tokens():
    assert DEFAULT_SESSION_INPUT_TOKENS == 20_000_000
    assert session_input_limit({}) == 20_000_000


def test_the_cap_comes_from_the_environment():
    assert session_input_limit({SESSION_INPUT_TOKENS_ENV: " 12345 "}) == 12345
    assert session_input_limit({SESSION_INPUT_TOKENS_ENV: ""}) == DEFAULT_SESSION_INPUT_TOKENS


@pytest.mark.parametrize("bad", ["abc", "0", "-5", "1.5"])
def test_a_bad_cap_is_an_error_naming_the_variable(bad):
    with pytest.raises(ValueError, match=SESSION_INPUT_TOKENS_ENV):
        session_input_limit({SESSION_INPUT_TOKENS_ENV: bad})


def test_the_cli_reads_the_cap_and_exits_on_a_bad_one():
    assert cli._session_input_limit_or_exit({SESSION_INPUT_TOKENS_ENV: "777"}) == 777
    with pytest.raises(SystemExit, match=SESSION_INPUT_TOKENS_ENV):
        cli._session_input_limit_or_exit({SESSION_INPUT_TOKENS_ENV: "many"})
