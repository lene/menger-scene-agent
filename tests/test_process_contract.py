"""The agent's side of menger's process contract (reference/process-result.json, review
2026-10-14, menger#82, #100, #116): both parsers accept exactly what the contract allows."""

from __future__ import annotations

import json

import pytest

from adapters.process_contract import CONTRACT, EXIT_CODES, RESULT_SCHEMA_VERSION, result_problem
from adapters.scene_validator import _parse_stdout
from core.types import ValidationError, ValidationResult


def _result(tag: str, **fields) -> str:
    return json.dumps({"tag": tag, "messages": [], "findings": [],
                       "schemaVersion": RESULT_SCHEMA_VERSION, **fields})


@pytest.mark.parametrize("tag", sorted(EXIT_CODES))
def test_every_tag_with_its_exit_code_is_accepted(tag):
    outcome = _parse_stdout(_result(tag), "", EXIT_CODES[tag])
    assert isinstance(outcome, ValidationResult)


def test_an_exit_code_that_disagrees_with_the_tag_is_malformed():
    outcome = _parse_stdout(_result("ok"), "", EXIT_CODES["refused"])
    assert isinstance(outcome, ValidationError)
    assert outcome.kind == "malformed_output"
    assert "does not match tag 'ok'" in outcome.message


def test_a_result_without_a_schema_version_points_at_the_image():
    payload = json.loads(_result("ok"))
    del payload["schemaVersion"]
    outcome = _parse_stdout(json.dumps(payload), "", 0)
    assert isinstance(outcome, ValidationError)
    assert "rebuild it" in outcome.message


def test_a_2_x_result_is_refused_by_the_agent_reading_3_x():
    # menger's result 3.0.0 made the snapshot's `caustics` and `render` objects instead of text
    # (2.0.0 had dropped `projection.wScale`): an older result has the old shape, so it is
    # refused, through the validator's parser too.
    assert RESULT_SCHEMA_VERSION.split(".")[0] == "3"
    assert "reads 3.x" in (result_problem("ok", "2.1.0", 0) or "")
    outcome = _parse_stdout(_result("ok", schemaVersion="2.1.0"), "", EXIT_CODES["ok"])
    assert isinstance(outcome, ValidationError)
    assert outcome.kind == "malformed_output"
    assert "2.1.0" in outcome.message


def test_a_major_mismatch_says_how_to_fix_it():
    message = result_problem("ok", "2.1.0", 0) or ""

    assert "result schema 2.1.0, but this agent reads 3.x" in message
    assert "rebuild the validator image: menger/docker/scene-validator/build.sh" in message


def test_a_newer_major_is_refused_and_a_newer_minor_accepted():
    major = int(RESULT_SCHEMA_VERSION.split(".")[0])
    assert result_problem("ok", f"{major + 1}.0.0", 0) is not None
    assert result_problem("ok", f"{major}.99.0", 0) is None


def test_the_contract_copy_describes_the_window_events_the_adapter_reads():
    from adapters.render_window import LAUNCH_EVENTS, RELOAD_EVENTS

    kinds = set(CONTRACT["windowEvents"]["kinds"])
    assert set(LAUNCH_EVENTS) | set(RELOAD_EVENTS) | {"startup_failed", "frame_failed"} <= kinds
