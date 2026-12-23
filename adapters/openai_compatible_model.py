"""One `ModelAdapter` implementation shared by every OpenAI-chat-completions-compatible
vendor -- DeepSeek, OpenAI/ChatGPT itself, and Kimi (Moonshot AI) all document themselves as
compatible with the OpenAI request/response shape and `finish_reason` vocabulary (`stop`/
`length`/`content_filter`/`tool_calls`), so one class parametrized by `base_url` + an
env-var name + a default model id serves all three -- a fourth OpenAI-compatible vendor is a
new `_ProviderSpec` table entry, not a new class (see `adapters/model_factory.py` for where
that table gets wired into provider selection).

AD-1 (generalized, see `adapters/model.py`'s `MissingAPIKeyError`): each vendor's credential
lives ONLY here, read from that vendor's own environment variable, never hardcoded, never
logged. `core/` never imports this module -- it depends only on `adapters.model.ModelAdapter`.

Uses the official `openai` Python SDK pointed at each vendor's own `base_url`, which is the
integration path each of these vendors documents for third-party OpenAI-SDK compatibility.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from adapters.model import (
    MissingAPIKeyError,
    ModelError,
    ModelRequest,
    ModelResult,
    UnknownProviderError,
)
from adapters.model_common import (
    MAX_OUTPUT_TOKENS,
    call_error,
    check_timeout,
    count,
    empty_response,
    truncated,
    unparseable,
    with_usage,
)
from core.ports import Usage

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletion


@dataclass(frozen=True)
class _ProviderSpec:
    name: str
    base_url: str
    api_key_env: str
    default_model: str
    # Read the base URL from this environment variable instead (a self-hosted proxy).
    base_url_env: Optional[str] = None
    # OpenAI's reasoning models (gpt-5) refuse `max_tokens`; the compatible vendors take only that.
    output_limit_param: str = "max_tokens"


# Default model ids are each vendor's current flagship chat model as of this writing --
# confirm against that vendor's own docs before relying on them long-term; a caller can
# always override via the `model` constructor argument regardless.
_PROVIDERS: dict[str, _ProviderSpec] = {
    "deepseek": _ProviderSpec("DeepSeek", "https://api.deepseek.com", "DEEPSEEK_API_KEY", "deepseek-chat"),
    "openai": _ProviderSpec("OpenAI", "https://api.openai.com/v1", "OPENAI_API_KEY", "gpt-5",
                            output_limit_param="max_completion_tokens"),
    "kimi": _ProviderSpec("Kimi/Moonshot", "https://api.moonshot.ai/v1", "MOONSHOT_API_KEY", "kimi-k2"),
    # A LiteLLM proxy: no fixed URL, its model names are the proxy's own (default decided by
    # user 2026-10-14).
    "litellm": _ProviderSpec(
        "LiteLLM", "", "LITELLM_API_KEY", "claude-sonnet-5.5", base_url_env="LITELLM_BASE_URL"
    ),
}


class OpenAICompatibleModelAdapter:
    """The `ModelAdapter` shared by every OpenAI-compatible vendor in `_PROVIDERS`. This is
    the only place in the repo that reads any of these vendors' API keys or imports `openai`
    (AD-1).

    `complete()` returns the model's raw response text verbatim (stripped, non-empty), or a
    typed `ModelError` -- it does NOT apply `extract_scene_text` (see
    `adapters/model.py`'s `AnthropicModelAdapter` docstring for the story-6 bug this would
    reintroduce). `core/generation.py`'s `generate()`/`revise()` apply `extract_scene_text`
    themselves, on the raw text this method returns.
    """

    def __init__(
        self,
        provider: str,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> None:
        spec = _PROVIDERS.get(provider)
        if spec is None:
            raise UnknownProviderError(
                f"Unknown OpenAI-compatible provider '{provider}' -- valid values: "
                f"{', '.join(sorted(_PROVIDERS))}"
            )
        key = api_key if api_key is not None else os.environ.get(spec.api_key_env)
        if not key:
            raise MissingAPIKeyError(
                f"{spec.api_key_env} is not set -- the {spec.name} model adapter refuses to "
                "construct without it, before making any network call."
            )
        base_url = (
            (os.environ.get(spec.base_url_env) or "").strip() if spec.base_url_env else spec.base_url
        )
        if not base_url:
            # Not a key, but the same construction-time failure the CLI already reports cleanly.
            raise MissingAPIKeyError(
                f"{spec.base_url_env} is not set -- the {spec.name} model adapter needs the "
                "proxy's base URL (e.g. https://<host>/v1), before making any network call."
            )
        # A programmer-error precondition, not a modeled runtime outcome (mirrors
        # `adapters/render_window.py`'s `grace_period <= 0` check): a zero, negative, NaN, or
        # infinite timeout would otherwise be forwarded straight to the SDK client unchecked.
        check_timeout(timeout)
        import openai  # imported lazily: keeps the SDK out of every module that merely

        # imports this file's type annotations without ever constructing this adapter.
        # `timeout` is only forwarded when explicitly set -- passing `timeout=None` to the
        # SDK client disables its own default timeout rather than leaving it alone (see
        # `adapters/model.py`'s `AnthropicModelAdapter.__init__` for the same reasoning).
        client_kwargs: dict[str, object] = {"api_key": key, "base_url": base_url}
        if timeout is not None:
            client_kwargs["timeout"] = timeout
        self._client = openai.OpenAI(**client_kwargs)
        self._model = model or spec.default_model
        self._provider_name = spec.name
        # Any: the SDK's overloads cannot match a keyword whose name is only known at runtime.
        self._output_limit: dict[str, Any] = {spec.output_limit_param: MAX_OUTPUT_TOKENS}

    @property
    def model_name(self) -> str:
        """The model this adapter calls, for the CLI's startup line."""
        return self._model

    def complete(self, request: ModelRequest) -> ModelResult:
        import openai

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                **self._output_limit,
                messages=[
                    {"role": "system", "content": request.system_prompt},
                    {"role": "user", "content": request.user_prompt},
                ],
            )
        except openai.APITimeoutError as e:
            # Must come before `APIConnectionError` below -- `APITimeoutError` is a subclass
            # of it, so the broader except would otherwise shadow this one and every timeout
            # would be misreported as a generic network error.
            return call_error("timeout", f"{self._provider_name} API call timed out", e)
        except openai.APIConnectionError as e:
            return call_error("call_failed", f"Network error calling {self._provider_name} API", e)
        except openai.RateLimitError as e:
            return call_error("call_failed", f"{self._provider_name} API rate limited", e)
        except openai.APIStatusError as e:
            return call_error("call_failed", f"{self._provider_name} API returned an error", e)
        except Exception as e:  # noqa: BLE001 -- never let a raw exception escape the adapter
            return call_error("call_failed", f"{self._provider_name} API call failed", e)

        return with_usage(self._interpret(response), _usage_of(response))

    @staticmethod
    def _interpret(response: ChatCompletion) -> ModelResult:
        try:
            choice = response.choices[0]
            finish_reason = choice.finish_reason
            if finish_reason == "content_filter":
                return ModelError(
                    kind="invalid_output",
                    message=f"Model refused the request: finish_reason={finish_reason}",
                )
            if finish_reason == "length":
                return truncated()
            if finish_reason == "tool_calls":
                # This adapter never sends `tools=`, so a tool-call finish reason is an
                # unexpected response shape, not a case to silently accept.
                return ModelError(
                    kind="invalid_output",
                    message="Model returned a tool call, but no tools were offered",
                )

            raw_text = (choice.message.content or "").strip()
        except Exception as e:  # noqa: BLE001 -- malformed/unexpected response shape
            return unparseable(e)

        if not raw_text:
            return empty_response()
        return raw_text


def _usage_of(response: ChatCompletion) -> Optional[Usage]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    details = getattr(usage, "prompt_tokens_details", None)
    return Usage(
        input_tokens=count(getattr(usage, "prompt_tokens", None)),
        output_tokens=count(getattr(usage, "completion_tokens", None)),
        cached_input_tokens=count(getattr(details, "cached_tokens", None)),
    )
