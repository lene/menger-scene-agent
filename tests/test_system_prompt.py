"""The one system-prompt builder (msa#35): generation and consult share it, the manifest is
serialized compact, and every call of one turn sends a byte-identical system prompt (the
precondition for the providers' automatic prefix caching)."""

from __future__ import annotations

import json
from pathlib import Path

from core.consult import answer_consult
from core.generation import generate, revise
from core.system_prompt import SYSTEM_PROMPT_BUDGET_CHARS, build_system_prompt
from core.types import EXPECTED_MANIFEST_SCHEMA_VERSION
from tests.fakes import FakeModelAdapter

ROOT = Path(__file__).resolve().parent.parent

MANIFEST = {
    "schemaVersion": EXPECTED_MANIFEST_SCHEMA_VERSION,
    "objects": [{"name": "Sphere", "fields": [{"name": "radius", "default": 1.0}]}],
}
CORPUS = {
    "schemaVersion": "1.0.0",
    "scenes": [{"name": "Glass", "path": "Glass.scala", "source": "object Glass:\n  val scene = Scene()\n"}],
}
SCENE = "package examples.dsl\n\nobject Foo:\n  val scene = Scene()\n"


def _tail_after_rules(system_prompt: str, rules: str) -> str:
    assert system_prompt.startswith(rules)
    return system_prompt[len(rules):]


def test_the_manifest_is_serialized_compact():
    prompt = build_system_prompt("RULES\n", MANIFEST, CORPUS)

    assert json.dumps(MANIFEST, separators=(",", ":")) in prompt
    assert json.dumps(MANIFEST, indent=2) not in prompt


def test_the_manifest_survives_the_round_trip_through_the_prompt():
    prompt = build_system_prompt("RULES\n", MANIFEST, CORPUS)

    fenced = prompt.split("```json\n", 1)[1].split("\n```", 1)[0]
    assert json.loads(fenced) == MANIFEST


def test_generation_and_consult_prompts_share_everything_after_their_rules():
    generation_adapter = FakeModelAdapter(result=SCENE)
    consult_adapter = FakeModelAdapter(result="An answer.")

    generate("a sphere", MANIFEST, CORPUS, generation_adapter)
    answer_consult("what is a sphere?", MANIFEST, CORPUS, consult_adapter)

    generation_prompt = generation_adapter.last_request.system_prompt
    consult_prompt = consult_adapter.last_request.system_prompt
    assert generation_prompt != consult_prompt  # the rules differ
    shared = build_system_prompt("", MANIFEST, CORPUS)
    assert generation_prompt.endswith(shared)
    assert consult_prompt.endswith(shared)


def test_the_rules_come_first_and_the_rest_is_the_same_for_any_rules():
    one = build_system_prompt("ONE\n", MANIFEST, CORPUS)
    two = build_system_prompt("TWO RULES\n", MANIFEST, CORPUS)

    assert _tail_after_rules(one, "ONE\n") == _tail_after_rules(two, "TWO RULES\n")


def test_the_generation_prompt_stays_within_its_budget():
    # msa#35: the manifest grew 2.5x in six weeks and nothing noticed.
    manifest = json.loads((ROOT / "reference" / "dsl-manifest.json").read_text(encoding="utf-8"))
    corpus = json.loads((ROOT / "reference" / "dsl-corpus.json").read_text(encoding="utf-8"))
    adapter = FakeModelAdapter(result=SCENE)
    generate("a sphere", manifest, corpus, adapter)  # the real rules, as the model gets them
    size = len(adapter.last_request.system_prompt)

    without_corpus = len(build_system_prompt("", manifest, {"scenes": []}))
    without_rules = len(build_system_prompt("", manifest, corpus))
    assert size <= SYSTEM_PROMPT_BUDGET_CHARS, (
        f"system prompt {size} characters, budget {SYSTEM_PROMPT_BUDGET_CHARS}: "
        f"rules {size - without_rules}, manifest {without_corpus}, "
        f"corpus {without_rules - without_corpus}. Shorten it, or raise the budget on purpose."
    )


def test_every_call_of_one_generation_turn_sends_the_identical_system_prompt():
    adapter = FakeModelAdapter(result=SCENE)

    generate("a sphere", MANIFEST, CORPUS, adapter)
    revise("make it bigger", SCENE, MANIFEST, CORPUS, adapter)
    revise("and red", SCENE, MANIFEST, CORPUS, adapter)

    assert len({request.system_prompt for request in adapter.requests}) == 1
