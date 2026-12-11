"""Token usage and prompt caching at the adapter boundary (msa#35). The usage objects are the
SDKs' own types, so a renamed field fails here rather than silently reading as zero."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

from anthropic.types.beta import BetaUsage
from google.genai import types as genai_types
from openai.types import CompletionUsage
from openai.types.completion_usage import PromptTokensDetails

from adapters.gemini_model import GeminiModelAdapter
from adapters.model import AnthropicModelAdapter, ModelError, ModelRequest
from adapters.openai_compatible_model import OpenAICompatibleModelAdapter
from core.ports import ModelText, Usage

_REQUEST = ModelRequest(system_prompt="SYSTEM PROMPT", user_prompt="user")
_KEY = "test-key-not-a-real-credential"


# --- Usage ---------------------------------------------------------------------------------


def test_usages_add_field_by_field():
    total = Usage(10, 2, 8, 1) + Usage(5, 3, 0, 0)

    assert total == Usage(input_tokens=15, output_tokens=5, cached_input_tokens=8, cache_write_tokens=1)


def test_a_model_text_is_a_str_that_carries_its_usage():
    text = ModelText("hello", Usage(1, 2))

    assert text == "hello" and isinstance(text, str)
    assert text.usage == Usage(1, 2)


# --- Anthropic -----------------------------------------------------------------------------


def _anthropic(create_fn) -> AnthropicModelAdapter:
    adapter = AnthropicModelAdapter(api_key=_KEY)
    cast(Any, adapter)._client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create_fn)))
    return adapter


def _anthropic_response(usage: Any, stop_reason: str = "end_turn") -> Any:
    return SimpleNamespace(
        stop_reason=stop_reason, stop_details=None, usage=usage,
        content=[SimpleNamespace(type="text", text="object Foo")],
    )


def test_anthropic_sends_the_system_prompt_as_one_cacheable_block():
    sent: dict = {}

    def create(**kwargs):
        sent.update(kwargs)
        return _anthropic_response(BetaUsage(input_tokens=1, output_tokens=1))

    _anthropic(create).complete(_REQUEST)

    assert sent["system"] == [
        {"type": "text", "text": "SYSTEM PROMPT", "cache_control": {"type": "ephemeral"}}
    ]


def test_anthropic_input_tokens_are_fresh_plus_cache_read_plus_cache_written():
    usage = BetaUsage(
        input_tokens=100, output_tokens=40, cache_read_input_tokens=7000,
        cache_creation_input_tokens=300,
    )

    result = _anthropic(lambda **_: _anthropic_response(usage)).complete(_REQUEST)

    assert result == "object Foo"
    assert result.usage == Usage(
        input_tokens=7400, output_tokens=40, cached_input_tokens=7000, cache_write_tokens=300
    )


def test_anthropic_without_cache_fields_counts_only_fresh_input():
    usage = BetaUsage(input_tokens=100, output_tokens=40)

    result = _anthropic(lambda **_: _anthropic_response(usage)).complete(_REQUEST)

    assert result.usage == Usage(input_tokens=100, output_tokens=40)


def test_anthropic_a_failed_response_still_reports_what_it_cost():
    usage = BetaUsage(input_tokens=100, output_tokens=16000)

    result = _anthropic(lambda **_: _anthropic_response(usage, "max_tokens")).complete(_REQUEST)

    assert isinstance(result, ModelError) and result.kind == "invalid_output"
    assert result.usage == Usage(input_tokens=100, output_tokens=16000)


def test_anthropic_a_response_without_usage_has_none():
    response = SimpleNamespace(
        stop_reason="end_turn", stop_details=None,
        content=[SimpleNamespace(type="text", text="object Foo")],
    )

    result = _anthropic(lambda **_: response).complete(_REQUEST)

    assert result == "object Foo" and result.usage is None


# --- OpenAI-compatible ---------------------------------------------------------------------


def _openai(create_fn) -> OpenAICompatibleModelAdapter:
    adapter = OpenAICompatibleModelAdapter(provider="deepseek", api_key=_KEY)
    cast(Any, adapter)._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_fn)))
    return adapter


def _chat_response(usage: Any, finish_reason: str = "stop") -> Any:
    return SimpleNamespace(
        usage=usage,
        choices=[SimpleNamespace(finish_reason=finish_reason, message=SimpleNamespace(content="object Foo"))],
    )


def test_openai_usage_reads_prompt_completion_and_cached_tokens():
    usage = CompletionUsage(
        prompt_tokens=7400, completion_tokens=40, total_tokens=7440,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=7000),
    )

    result = _openai(lambda **_: _chat_response(usage)).complete(_REQUEST)

    assert result.usage == Usage(input_tokens=7400, output_tokens=40, cached_input_tokens=7000)


def test_openai_usage_without_prompt_details_has_no_cached_tokens():
    usage = CompletionUsage(prompt_tokens=100, completion_tokens=5, total_tokens=105)

    result = _openai(lambda **_: _chat_response(usage)).complete(_REQUEST)

    assert result.usage == Usage(input_tokens=100, output_tokens=5)


def test_openai_a_response_without_usage_has_none():
    result = _openai(lambda **_: _chat_response(None)).complete(_REQUEST)

    assert result == "object Foo" and result.usage is None


def test_openai_a_truncated_response_still_reports_what_it_cost():
    usage = CompletionUsage(prompt_tokens=100, completion_tokens=16000, total_tokens=16100)

    result = _openai(lambda **_: _chat_response(usage, "length")).complete(_REQUEST)

    assert isinstance(result, ModelError)
    assert result.usage == Usage(input_tokens=100, output_tokens=16000)


def test_openai_two_calls_of_one_turn_send_the_identical_system_text_first():
    sent: list = []

    def create(**kwargs):
        sent.append(kwargs["messages"])
        return _chat_response(None)

    adapter = _openai(create)
    adapter.complete(ModelRequest(system_prompt="SYSTEM PROMPT", user_prompt="first"))
    adapter.complete(ModelRequest(system_prompt="SYSTEM PROMPT", user_prompt="second, longer"))

    assert sent[0][0] == sent[1][0] == {"role": "system", "content": "SYSTEM PROMPT"}


# --- Gemini --------------------------------------------------------------------------------


def _gemini(generate_fn) -> GeminiModelAdapter:
    adapter = GeminiModelAdapter(api_key=_KEY)
    cast(Any, adapter)._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_fn))
    return adapter


def _gemini_response(usage: Any, finish_reason: str = "STOP") -> Any:
    return SimpleNamespace(
        text="object Foo", usage_metadata=usage,
        candidates=[SimpleNamespace(finish_reason=finish_reason)],
        prompt_feedback=SimpleNamespace(block_reason=None),
    )


def test_gemini_usage_reads_prompt_candidates_and_cached_tokens():
    usage = genai_types.GenerateContentResponseUsageMetadata(
        prompt_token_count=7400, candidates_token_count=40, cached_content_token_count=7000
    )

    result = _gemini(lambda **_: _gemini_response(usage)).complete(_REQUEST)

    assert result.usage == Usage(input_tokens=7400, output_tokens=40, cached_input_tokens=7000)


def test_gemini_thinking_tokens_are_billed_as_output():
    usage = genai_types.GenerateContentResponseUsageMetadata(
        prompt_token_count=100, candidates_token_count=40, thoughts_token_count=500
    )

    result = _gemini(lambda **_: _gemini_response(usage)).complete(_REQUEST)

    assert result.usage == Usage(input_tokens=100, output_tokens=540)


def test_gemini_a_response_without_usage_metadata_has_none():
    result = _gemini(lambda **_: _gemini_response(None)).complete(_REQUEST)

    assert result == "object Foo" and result.usage is None


def test_gemini_a_truncated_response_still_reports_what_it_cost():
    usage = genai_types.GenerateContentResponseUsageMetadata(
        prompt_token_count=100, candidates_token_count=16000
    )

    result = _gemini(lambda **_: _gemini_response(usage, "MAX_TOKENS")).complete(_REQUEST)

    assert isinstance(result, ModelError)
    assert result.usage == Usage(input_tokens=100, output_tokens=16000)


def test_gemini_two_calls_of_one_turn_send_the_identical_system_instruction():
    sent: list = []

    def generate(**kwargs):
        sent.append(kwargs["config"].system_instruction)
        return _gemini_response(None)

    adapter = _gemini(generate)
    adapter.complete(ModelRequest(system_prompt="SYSTEM PROMPT", user_prompt="first"))
    adapter.complete(ModelRequest(system_prompt="SYSTEM PROMPT", user_prompt="second, longer"))

    assert sent == ["SYSTEM PROMPT", "SYSTEM PROMPT"]
