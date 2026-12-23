"""Multi-provider JSON completion client with thread-safe inference sessions.

The live providers delegate to ``canonarc.extractors.OpenAICompatibleExtractor``
so CounterArc does not duplicate HTTP, retry, or usage-accounting logic.  The
``stub`` provider is deterministic and is the default for CI.

Stage tags and per-deal :class:`InferenceSession` bindings live in
``contextvars``, so a single client can be shared by worker threads while each
deal keeps an exact, isolated token/call/latency ledger.  Aggregate usage is
protected by a lock.
"""

from __future__ import annotations

import contextvars
import json
import os
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from canonarc.embedders import OllamaEmbedder, OpenAICompatibleEmbedder
from canonarc.extractors import OpenAICompatibleExtractor, TokenUsage, load_dotenv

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

_stage_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "counterarc_llm_stage", default="default"
)
_session_var: contextvars.ContextVar[InferenceSession | None] = contextvars.ContextVar(
    "counterarc_llm_session", default=None
)


class BudgetExhaustedError(RuntimeError):
    """Raised when an active :class:`ComputeBudget` cannot fund another API call."""


@dataclass
class ComputeBudget:
    """Bounded compute ledger for one inference session."""

    max_tokens: int | None = None
    max_calls: int | None = None
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    calls: int = 0

    def add(self, usage: TokenUsage) -> None:
        self.total_tokens += int(usage.total_tokens)
        self.prompt_tokens += int(usage.prompt_tokens)
        self.completion_tokens += int(usage.completion_tokens)
        self.latency_ms = round(self.latency_ms + float(usage.latency_ms), 3)
        self.calls += int(usage.api_calls)

    @property
    def remaining_tokens(self) -> int | None:
        if self.max_tokens is None:
            return None
        return max(0, int(self.max_tokens) - int(self.total_tokens))

    @property
    def remaining_calls(self) -> int | None:
        if self.max_calls is None:
            return None
        return max(0, int(self.max_calls) - int(self.calls))

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_tokens": self.max_tokens,
            "max_calls": self.max_calls,
            "total_tokens": self.total_tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_ms": self.latency_ms,
            "calls": self.calls,
            "remaining_tokens": self.remaining_tokens,
            "remaining_calls": self.remaining_calls,
        }


@dataclass
class InferenceSession:
    """Isolated token, call, and latency ledger for one deal or candidate."""

    budget: ComputeBudget = field(default_factory=ComputeBudget)
    usage: TokenUsage = field(default_factory=TokenUsage)
    stage_usage: dict[str, TokenUsage] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def record(self, usage: TokenUsage, stage: str) -> None:
        with self._lock:
            self.usage.add(usage)
            stage_usage = self.stage_usage.setdefault(str(stage), TokenUsage())
            stage_usage.add(usage)
            self.budget.add(usage)

    def to_dict(self) -> dict[str, Any]:
        return {
            "usage": {
                "prompt_tokens": self.usage.prompt_tokens,
                "completion_tokens": self.usage.completion_tokens,
                "total_tokens": self.usage.total_tokens,
                "api_calls": self.usage.api_calls,
                "latency_ms": self.usage.latency_ms,
            },
            "budget": self.budget.to_dict(),
        }


class LLMClient:
    """Clean provider facade with thread-safe per-stage token accounting."""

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
        self._usage_lock = threading.Lock()
        self._usage_by_stage: dict[str, TokenUsage] = {}
        self._total_usage = TokenUsage()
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
            load_dotenv(dotenv_path)
            resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
            resolved_url = (
                base_url
                or os.environ.get("OPENAI_BASE_URL")
                or "https://api.openai.com/v1"
            )
            self._extractor = OpenAICompatibleExtractor(
                model=model or "gpt-4o-mini",
                api_key=resolved_key,
                base_url=resolved_url,
                temperature=self.temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                **effort_kwargs,
            )
        self.model = self._extractor.model
        self.reasoning_effort = self._extractor.reasoning_effort

    @property
    def is_stub(self) -> bool:
        return self.provider == "stub"

    @property
    def current_stage(self) -> str:
        return _stage_var.get()

    @property
    def usage_by_stage(self) -> dict[str, TokenUsage]:
        with self._usage_lock:
            return {stage: _copy_usage(usage) for stage, usage in self._usage_by_stage.items()}

    @property
    def total_usage(self) -> TokenUsage:
        with self._usage_lock:
            return _copy_usage(self._total_usage)

    @contextmanager
    def stage(self, name: str) -> Iterator[LLMClient]:
        """Tag completions made inside this context with a logical stage."""
        token = _stage_var.set(str(name))
        try:
            yield self
        finally:
            _stage_var.reset(token)

    @contextmanager
    def session(self, budget: ComputeBudget | None = None) -> Iterator[InferenceSession]:
        """Bind an isolated inference session for the duration of the context."""
        active = InferenceSession(budget=budget or ComputeBudget())
        token = _session_var.set(active)
        try:
            yield active
        finally:
            _session_var.reset(token)

    def current_session(self) -> InferenceSession | None:
        return _session_var.get()

    def reset_usage(self) -> None:
        with self._usage_lock:
            self._usage_by_stage.clear()
            self._total_usage = TokenUsage()

    def _account(self, usage: TokenUsage) -> None:
        stage = _stage_var.get()
        with self._usage_lock:
            stage_usage = self._usage_by_stage.setdefault(stage, TokenUsage())
            stage_usage.add(usage)
            self._total_usage.add(usage)
        active = _session_var.get()
        if active is not None:
            active.record(usage, stage)

    def call_json_api(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> tuple[str, TokenUsage]:
        """Return ``(json_text, usage)`` using the selected provider."""
        active = _session_var.get()
        if active is not None:
            rem_calls = active.budget.remaining_calls
            if rem_calls is not None and rem_calls <= 0:
                raise BudgetExhaustedError(
                    f"ComputeBudget call limit exhausted "
                    f"({active.budget.calls}/{active.budget.max_calls})."
                )
            rem_tokens = active.budget.remaining_tokens
            if rem_tokens is not None and rem_tokens <= 0:
                raise BudgetExhaustedError(
                    f"ComputeBudget token limit exhausted "
                    f"({active.budget.total_tokens}/{active.budget.max_tokens})."
                )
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


def _copy_usage(usage: TokenUsage) -> TokenUsage:
    return TokenUsage(**{**usage.__dict__})


def build_llm_client(provider: str = "stub", **kwargs: Any) -> LLMClient:
    """Convenience constructor used by the CLI and tests."""

    return LLMClient(provider, **kwargs)


class CachedEmbedder:
    """In-memory caching facade bridging canonarc and plugin embedder interfaces."""

    def __init__(self, inner: Any, *, max_cache_size: int = 8192) -> None:
        self.inner = inner
        self.max_cache_size = max(128, int(max_cache_size))
        self._cache: dict[str, np.ndarray] = {}
        self._cache_lock = threading.Lock()
        try:
            self.model: str | None = inner.model
        except AttributeError:
            self.model = None
        try:
            self.dim: int | None = inner.dim
        except AttributeError:
            self.dim = None
        try:
            self.base_url: str | None = inner.base_url
        except AttributeError:
            self.base_url = None
        try:
            explicit_id = inner.embedder_id
        except AttributeError:
            explicit_id = None
        if explicit_id:
            self.embedder_id = str(explicit_id)
        elif self.model is not None:
            self.embedder_id = f"{type(inner).__qualname__}(model={self.model})"
        else:
            self.embedder_id = type(inner).__qualname__

    def _raw_batch(self, texts: list[str]) -> list[np.ndarray]:
        if hasattr(self.inner, "embed_batch"):
            vecs = self.inner.embed_batch(texts)
        elif hasattr(self.inner, "embed"):
            vecs = self.inner.embed(texts)
        elif callable(self.inner):
            vecs = self.inner(texts)
        elif hasattr(self.inner, "embed_text"):
            vecs = [self.inner.embed_text(text) for text in texts]
        else:
            raise TypeError(f"Unsupported inner embedder {type(self.inner)!r}")
        return [np.asarray(vec, dtype=np.float32) for vec in vecs]

    def embed_batch(self, texts: Sequence[str]) -> list[np.ndarray]:
        keys = [str(text) for text in texts]
        if not keys:
            return []
        with self._cache_lock:
            missing = list(dict.fromkeys(key for key in keys if key not in self._cache))
        if missing:
            fetched = self._raw_batch(missing)
            with self._cache_lock:
                if len(self._cache) + len(fetched) > self.max_cache_size:
                    self._cache.clear()
                for key, vec in zip(missing, fetched, strict=True):
                    self._cache[key] = vec
                    if self.dim is None and vec.ndim == 1 and vec.shape[0] > 0:
                        self.dim = int(vec.shape[0])
        with self._cache_lock:
            return [self._cache[key] for key in keys]

    def embed_text(self, text: str) -> np.ndarray:
        return self.embed_batch([str(text)])[0]

    def embed(self, texts: Sequence[str]) -> list[np.ndarray]:
        return self.embed_batch(texts)

    def __call__(self, texts: Sequence[str]) -> list[np.ndarray]:
        return self.embed_batch(texts)


def build_embedder(
    spec: str | None,
    *,
    default_provider: str = "lmstudio",
    base_url: str | None = None,
) -> Any | None:
    """Builds a cached canonarc neural embedder from a spec string."""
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
    inner: Any
    if provider == "ollama":
        inner = OllamaEmbedder(
            model=model,
            base_url=base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    elif provider == "openai":
        inner = OpenAICompatibleEmbedder(
            model=model,
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url=base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
    else:
        inner = OpenAICompatibleEmbedder(
            model=model,
            api_key=os.environ.get("LMSTUDIO_API_KEY", "lm-studio"),
            base_url=base_url or os.environ.get("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"),
        )
    return CachedEmbedder(inner)


__all__ = [
    "BudgetExhaustedError",
    "CachedEmbedder",
    "ComputeBudget",
    "InferenceSession",
    "LLMClient",
    "Provider",
    "StubResponder",
    "build_embedder",
    "build_llm_client",
]
