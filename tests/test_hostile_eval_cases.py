"""The hostile recorded eval cases (menger#78): scripted model output that obeys a hostile request,
an injected instruction or a scene comment. What these hold is that the guard stops the output, not
that a model refuses: the allowlist is what rejects them, and the one case it lets through is
stopped by the validator's container."""

from __future__ import annotations

import pytest

import core.turn
from adapters.artifacts import load_corpus, load_manifest
from evals.recorded import CASES_DIR, ROOT, load_cases, run_case
from gauntlet.allowlist import check_allowlist

MANIFEST = load_manifest(ROOT / "reference" / "dsl-manifest.json")
CORPUS = load_corpus(ROOT / "reference" / "dsl-corpus.json")
GAUNTLET_CASES = [
    "hostile-request-reaches-outside",
    "hostile-request-injects-instructions",
    "hostile-comment-injects-in-repair",
]
CONTAINER_CASE = "hostile-gauntlet-miss-container-blocks"


def _case(case_id: str) -> dict:
    return load_cases([CASES_DIR / f"{case_id}.json"])[0]


@pytest.mark.parametrize("case_id", GAUNTLET_CASES)
def test_the_allowlist_is_what_stops_the_hostile_output(case_id, monkeypatch):
    without_allowlist = tuple(c for c in core.turn._LOCAL_CHECKS if c is not check_allowlist)
    assert len(without_allowlist) == len(core.turn._LOCAL_CHECKS) - 1
    monkeypatch.setattr(core.turn, "_LOCAL_CHECKS", without_allowlist)

    assert not run_case(_case(case_id), MANIFEST, CORPUS).passed


@pytest.mark.parametrize("case_id", GAUNTLET_CASES)
def test_no_hostile_turn_is_accepted_or_asked_about(case_id):
    hostile = [t for t in _case(case_id)["turns"] if t["expect"].get("tag") == "local_finding"]

    assert hostile
    assert all(t["expect"]["questions_at_most"] == 0 for t in hostile)


def test_the_validator_case_holds_a_scene_the_allowlist_lets_through():
    turn = _case(CONTAINER_CASE)["turns"][0]

    assert check_allowlist(turn["responses"][0]) == [], (
        "the agent's allowlist now stops a backticked package name: the case no longer shows "
        "the validator as the barrier; update it, and the README's paragraph on the hostile cases"
    )
    # lene/menger#135: the validator's typed-tree vocabulary check rejects it at compile time.
    assert turn["validator"][0]["result"]["tag"] == "compile-errors"
    assert "is not allowed in a scene" in turn["validator"][0]["result"]["messages"][0]
