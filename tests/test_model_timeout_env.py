"""The model-call timeout (msa#35): MENGER_AGENT_MODEL_TIMEOUT_SECONDS, default 180, reaches
every SDK client's constructor. An unset timeout used to leave the SDKs' own defaults (minutes)."""

from __future__ import annotations

from typing import Any, cast

import pytest

from adapters.model_factory import (
    DEFAULT_TIMEOUT_SECONDS,
    TIMEOUT_ENV_VAR,
    get_model_adapter,
)


@pytest.fixture(autouse=True)
def _keys(monkeypatch):
    monkeypatch.delenv(TIMEOUT_ENV_VAR, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-a-real-credential")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-a-real-credential")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-a-real-credential")


def _client_timeout(provider: str):
    client = cast(Any, get_model_adapter(provider=provider))._client
    if provider == "gemini":
        return client._api_client._http_options.timeout / 1000  # milliseconds in the SDK
    return client.timeout


@pytest.mark.parametrize("provider", ["anthropic", "openai", "gemini"])
def test_the_default_timeout_reaches_each_sdk_client(provider):
    assert DEFAULT_TIMEOUT_SECONDS == 180
    assert _client_timeout(provider) == 180


@pytest.mark.parametrize("provider", ["anthropic", "openai", "gemini"])
def test_the_environment_variable_reaches_each_sdk_client(provider, monkeypatch):
    monkeypatch.setenv(TIMEOUT_ENV_VAR, "42.5")

    assert _client_timeout(provider) == 42.5


def test_an_explicit_timeout_beats_the_environment(monkeypatch):
    monkeypatch.setenv(TIMEOUT_ENV_VAR, "42.5")

    assert cast(Any, get_model_adapter(provider="anthropic", timeout=7.5))._client.timeout == 7.5


@pytest.mark.parametrize("bad", ["soon", "0", "-1", "nan", "inf"])
def test_a_bad_timeout_is_an_error_naming_the_variable(bad, monkeypatch):
    monkeypatch.setenv(TIMEOUT_ENV_VAR, bad)

    with pytest.raises(ValueError, match=TIMEOUT_ENV_VAR):
        get_model_adapter(provider="anthropic")
