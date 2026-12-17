from __future__ import annotations

import json

import pytest
from canonarc.extractors import JsonCompletionClient, TokenUsage

from counterarc.core.llm_client import LLMClient, build_llm_client


def test_stub_client_conforms_and_tracks_usage_per_stage() -> None:
    client = LLMClient("stub")
    assert isinstance(client, JsonCompletionClient)
    with client.stage("planning"):
        content, usage = client.call_json_api("hello", system_prompt="be terse")
    assert json.loads(content)["deterministic"] is True
    assert isinstance(usage, TokenUsage)
    assert usage.api_calls == 1
    assert usage.total_tokens > 0
    assert "planning" in client.usage_by_stage
    assert client.usage_by_stage["planning"].api_calls == 1
    assert client.total_usage.api_calls == 1


def test_stub_responder_is_configurable() -> None:
    client = build_llm_client(
        "stub",
        stub_responder=lambda prompt, system: {"speech": prompt[:5]},
    )
    content, _usage = client.call_json_api("abcdef")
    assert json.loads(content) == {"speech": "abcde"}


def test_unknown_provider_fails_loudly() -> None:
    with pytest.raises(ValueError, match="Unknown LLM provider"):
        LLMClient("does-not-exist")
