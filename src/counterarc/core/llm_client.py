"""Multi-provider JSON completion client with deterministic offline mode.

The live providers delegate to ``canonarc.extractors.OpenAICompatibleExtractor``
so CounterArc does not duplicate HTTP, retry, or usage-accounting logic. The
``stub`` provider is fully deterministic and is the default for CI.

The client satisfies ``canonarc.extractors.JsonCompletionClient`` and adds
per-stage :class:`~canonarc.extractors.TokenUsage` accounting.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any, Literal

from canonarc.embedders import OllamaEmbedder, OpenAICompatibleEmbedder
from canonarc.extractors import OpenAICompatibleExtractor, TokenUsage

Provider = Literal["deepseek", "gemini", "lmstudio", "openai", "stub"]

StubResponder = Callable[[str, str | None], str | dict[str, Any]]

_PROVIDER_ALIASES: dict[str, Provider] = {
    "deepseek": "deepseek",
    "gemini": "gemini",
    "google": "gemini",
    "lmstudio": "lmstudio",
    "lm-studio": "lmstudio",
    "openai": "openai",
    "stub": "stub",
    "offline": "stub",
    "deterministic": "stub",
}


class LLMClient:
    """Clean provider facade with per-stage token accounting."""

    def __init__(
        self,
        provider: str = "stub",
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        timeout: float = 120.0,
        stub_responder: StubResponder | None = None,
        dotenv_path: str = ".env",
    ) -> None:
        normalized = _PROVIDER_ALIASES.get(provider.strip().lower())
        if normalized is None:
            raise ValueError(
                f"Unknown LLM provider {provider!r}; expected one of "
                "deepseek, gemini, lmstudio, openai, stub."
            )
        self.provider: Provider = normalized
        self.temperature = float(temperature)
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.stub_responder = stub_responder
        self.current_stage = "default"
        self.usage_by_stage: dict[str, TokenUsage] = {}
        self.total_usage = TokenUsage()
        self._extractor: OpenAICompatibleExtractor | None = None

        if normalized == "stub":
            self.model = model or "stub-json"
            return

        effort_kwargs: dict[str, Any] = (
            {"reasoning_effort": reasoning_effort}
            if reasoning_effort is not None
            else {}
        )
        if normalized == "deepseek":
            self._extractor = OpenAICompatibleExtractor.from_deepseek(
                model=model,
                api_key=api_key,
                base_url=base_url,
                temperature=self.temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                dotenv_path=dotenv_path,
                **effort_kwargs,
            )
        elif normalized == "gemini":
            self._extractor = OpenAICompatibleExtractor.from_gemini(
                model=model,
                api_key=api_key,
                base_url=base_url,
                temperature=self.temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                dotenv_path=dotenv_path,
                **effort_kwargs,
            )
        elif normalized == "lmstudio":
            self._extractor = OpenAICompatibleExtractor.from_lmstudio(
                model=model,
                api_key=api_key,
                base_url=base_url,
                temperature=self.temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                dotenv_path=dotenv_path,
                **effort_kwargs,
            )
        else:
            resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
            self._extractor = OpenAICompatibleExtractor(
                model=model or "gpt-4o-mini",
                api_key=resolved_key,
                base_url=base_url or "https://api.openai.com/v1",
                temperature=self.temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                **effort_kwargs,
            )
        self.model = self._extractor.model
        self.reasoning_effort = getattr(self._extractor, "reasoning_effort", reasoning_effort)

    @property
    def is_stub(self) -> bool:
        return self.provider == "stub"

    @contextmanager
    def stage(self, name: str):
        """Tag completions made inside this context with a logical stage."""
        previous = self.current_stage
        self.current_stage = str(name)
        try:
            yield self
        finally:
            self.current_stage = previous

    def _account(self, usage: TokenUsage) -> None:
        stage_usage = self.usage_by_stage.setdefault(self.current_stage, TokenUsage())
        stage_usage.add(usage)
        self.total_usage.add(usage)

    def call_json_api(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> tuple[str, TokenUsage]:
        """Return ``(json_text, usage)`` using the selected provider."""
        if self._extractor is None:
            started = time.perf_counter()
            if self.stub_responder is not None:
                payload = self.stub_responder(prompt, system_prompt)
                content = payload if isinstance(payload, str) else json.dumps(payload, sort_keys=True)
            else:
                content = json.dumps({"ok": True, "deterministic": True}, sort_keys=True)
            prompt_tokens = max(1, len(prompt) // 4)
            completion_tokens = max(1, len(content) // 4)
            usage = TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                api_calls=1,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
            )
            self._account(usage)
            return content, usage

        effective_max_tokens = self.max_tokens if max_tokens is None else max_tokens
        content, usage = self._extractor.call_json_api(
            prompt,
            system_prompt=system_prompt,
            max_tokens=effective_max_tokens,
            temperature=self.temperature if temperature is None else temperature,
        )
        self._account(usage)
        return content, usage


def build_llm_client(provider: str = "stub", **kwargs: Any) -> LLMClient:
    """Convenience constructor used by the CLI and tests."""

    return LLMClient(provider, **kwargs)


def build_embedder(
    spec: str | None,
    *,
    default_provider: str = "lmstudio",
    base_url: str | None = None,
) -> Any | None:
    """Builds a canonarc neural embedder from a spec like ``text-embedding-nomic-embed-text-v1.5``."""
    if not spec or not str(spec).strip():
        return None
    raw = str(spec).strip()
    lowered = raw.lower()
    if lowered in {"none", "offline", "offline-ngram", "ngram", "default", "stub"}:
        return None
    provider = default_provider.strip().lower()
    model = raw
    for prefix, mapped in (
        ("lmstudio:", "lmstudio"),
        ("lm-studio:", "lmstudio"),
        ("local:", "lmstudio"),
        ("openai:", "openai"),
        ("ollama:", "ollama"),
    ):
        if lowered.startswith(prefix):
            provider = mapped
            model = raw[len(prefix) :].strip()
            break
    if provider == "ollama":
        return OllamaEmbedder(
            model=model,
            base_url=base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    if provider == "openai":
        return OpenAICompatibleEmbedder(
            model=model,
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url=base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
    return OpenAICompatibleEmbedder(
        model=model,
        api_key=os.environ.get("LMSTUDIO_API_KEY", "lm-studio"),
        base_url=base_url or os.environ.get("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"),
    )


__all__ = ["LLMClient", "Provider", "StubResponder", "build_embedder", "build_llm_client"]
