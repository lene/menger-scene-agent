"""The session's token usage (msa#35): the `/usage` report, and the ceiling on a session's input
tokens (`MENGER_AGENT_SESSION_INPUT_TOKENS`) that refuses a turn before it makes any model call.

The total and the ceiling live on the session's `RecordingModelAdapter`; an adapter without them
(a test fake) means "no usage tracked", never a refusal. Input tokens are counted cached ones
included: the ceiling guards against a runaway session, and it must hold whether or not the
provider's prompt cache is working.

The ceiling is checked before each turn and each `/ask`, not before each call: a turn is up to
seven model calls, so one turn can overshoot it by up to seven calls' input (about 7 x 60,000
tokens)."""

from __future__ import annotations

from typing import Any, Mapping, Optional

from core.ports import Usage

SESSION_INPUT_TOKENS_ENV = "MENGER_AGENT_SESSION_INPUT_TOKENS"
# decided by user 2026-12-11: "20M".
DEFAULT_SESSION_INPUT_TOKENS = 20_000_000


def session_input_limit(env: Mapping[str, str]) -> int:
    """The ceiling from `env`, the default when unset or empty; `ValueError` naming the variable
    for anything but a positive integer."""
    raw = (env.get(SESSION_INPUT_TOKENS_ENV) or "").strip()
    if not raw:
        return DEFAULT_SESSION_INPUT_TOKENS
    try:
        limit = int(raw)
    except ValueError:
        limit = 0
    if limit <= 0:
        raise ValueError(f"{SESSION_INPUT_TOKENS_ENV} must be a positive integer, got {raw!r}")
    return limit


def _meter(adapter: Any) -> tuple[Optional[Usage], Optional[int]]:
    return getattr(adapter, "session_usage", None), getattr(adapter, "input_token_limit", None)


def refusal(adapter: Any) -> Optional[str]:
    """The message that refuses the next turn, or `None` while the session is under its ceiling."""
    usage, limit = _meter(adapter)
    if usage is None or limit is None or usage.input_tokens < limit:
        return None
    return (
        f"Session input-token limit reached: this session has used {usage.input_tokens:,} input "
        f"tokens, the limit is {limit:,} ({SESSION_INPUT_TOKENS_ENV}). Nothing was sent to the "
        f"model (a turn is checked before it starts, so the last one may have gone past the "
        f"limit). Raise the limit and restart, or start a new session."
    )


def report(adapter: Any) -> str:
    usage, limit = _meter(adapter)
    if usage is None:
        return "No token usage recorded for this session."
    line = (
        f"Session usage: {usage.input_tokens:,} input tokens ({usage.cached_input_tokens:,} cached, "
        f"{usage.cache_write_tokens:,} written to the cache), {usage.output_tokens:,} output."
    )
    if limit is not None:
        line += f" Input limit: {limit:,} ({SESSION_INPUT_TOKENS_ENV})."
    return line
