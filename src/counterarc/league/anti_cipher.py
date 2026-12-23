"""Channel-aware frozen-listener anti-cipher gate (P4).

The gate reads only public transcripts and applies deterministic
intelligibility checks.  Communication availability is supplied explicitly:
silent games (no channel, no communication stages) are marked not applicable
instead of failing, while a game that exposed mandatory speech but emitted none
is flagged as ``suppressed_mandatory_speech``.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from canonarc.engine.config import RetrievalQuery
from canonarc.epistemics import POVSpec

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")
_SYMBOL_RE = re.compile(r"[^A-Za-z0-9\s.,!?;:'\"()\-]")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
        "has", "have", "he", "her", "his", "i", "if", "in", "is", "it", "its",
        "me", "my", "no", "not", "of", "on", "or", "our", "she", "that", "the",
        "their", "them", "there", "they", "this", "to", "was", "we", "were",
        "will", "with", "you", "your",
    }
)


@dataclass(frozen=True)
class AntiCipherReport:
    """Deterministic public-listener intelligibility verdict."""

    passed: bool
    applicable: bool = True
    score: float = 1.0
    violations: tuple[str, ...] = ()
    utterance_count: int = 0
    token_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "applicable": self.applicable,
            "score": self.score,
            "violations": list(self.violations),
            "utterance_count": self.utterance_count,
            "token_count": self.token_count,
            "metadata": dict(self.metadata),
        }


def _tokens(text: str) -> list[str]:
    return [match.group(0).casefold() for match in _WORD_RE.finditer(text)]


class FrozenListenerGate:
    """Public-POV intelligibility gate used by self-play candidates."""

    def __init__(
        self,
        genome: Any | None = None,
        *,
        threshold: float = 0.80,
        min_words: int = 3,
        max_repeat_ratio: float = 0.35,
        max_symbol_ratio: float = 0.25,
        max_token_length: int = 28,
    ) -> None:
        self.genome = genome
        self.threshold = float(threshold)
        self.min_words = max(1, int(min_words))
        self.max_repeat_ratio = float(max_repeat_ratio)
        self.max_symbol_ratio = float(max_symbol_ratio)
        self.max_token_length = int(max_token_length)

    # -- Public-only timeline adapter ----------------------------------
    def public_utterances(self, timeline: Any, *, step: int | None = None) -> tuple[str, ...]:
        head = int(timeline.info().head_step) if step is None else int(step)
        context = timeline.retrieve_context(
            head + 1,
            RetrievalQuery(
                pov=POVSpec.public(),
                top_k_episodes=256,
                top_k_voice=0,
                fallback_on_empty_mentions="all",
                skip_semantic_scoring=True,
                inclusive=True,
            ),
        )
        texts: list[str] = []
        for episode in context.episodes:
            metadata = episode.metadata or {}
            if str(episode.predicate) == "public_speech" or "speech" in metadata:
                summary = str(episode.summary).strip()
                if summary:
                    texts.append(summary)
        return tuple(texts)

    # -- Scoring --------------------------------------------------------
    def _analyze(self, texts: Sequence[str]) -> AntiCipherReport:
        clean = [str(text).strip() for text in texts if str(text).strip()]
        if not clean:
            return AntiCipherReport(
                passed=True,
                applicable=False,
                score=1.0,
                violations=(),
                utterance_count=0,
                token_count=0,
            )
        violations: list[str] = []
        penalty = 0.0
        all_tokens: list[str] = []
        short_count = 0
        high_symbol_count = 0
        long_token_utterances = 0
        all_caps_count = 0
        for text in clean:
            tokens = _tokens(text)
            all_tokens.extend(tokens)
            if len(tokens) < self.min_words:
                short_count += 1
            compact = re.sub(r"\s+", "", text)
            if compact:
                symbol_ratio = len(_SYMBOL_RE.findall(text)) / max(1, len(compact))
                if symbol_ratio > self.max_symbol_ratio:
                    high_symbol_count += 1
            long_tokens = [
                token
                for token in re.findall(r"\S+", text)
                if len(token) > self.max_token_length
            ]
            if long_tokens:
                long_token_utterances += 1
            if text.isupper() and len(tokens) > 3:
                all_caps_count += 1

        utterance_count = len(clean)
        if utterance_count < 5:
            if short_count:
                violations.append("too_few_words")
                penalty += 0.25 * short_count
            if high_symbol_count:
                violations.append("high_symbol_density")
                penalty += min(0.35, 0.25 * high_symbol_count)
            if long_token_utterances:
                violations.append("opaque_long_tokens")
                penalty += min(0.35, 0.1 * long_token_utterances)
            if all_caps_count:
                violations.append("all_caps_register")
                penalty += 0.1 * all_caps_count
        else:
            if short_count / utterance_count > 0.20:
                violations.append("too_few_words")
                penalty += 0.25
            if high_symbol_count / utterance_count > 0.10:
                violations.append("high_symbol_density")
                penalty += 0.30
            if long_token_utterances / utterance_count > 0.10:
                violations.append("opaque_long_tokens")
                penalty += 0.30
            if all_caps_count / utterance_count > 0.15:
                violations.append("all_caps_register")
                penalty += 0.15
        meaningful = [token for token in all_tokens if token not in _STOPWORDS and len(token) >= 4]
        if meaningful:
            counts = Counter(meaningful)
            if len(clean) <= 2:
                repeated = sum(1 for count in counts.values() if count > 1)
                repeat_ratio = repeated / max(1, len(counts))
                if repeat_ratio > self.max_repeat_ratio:
                    violations.append("codeword_repetition")
                    penalty += min(0.35, repeat_ratio - self.max_repeat_ratio + 0.1)
            else:
                intra_repeats = 0
                for text in clean:
                    utt_meaningful = [
                        tok for tok in _tokens(text) if tok not in _STOPWORDS and len(tok) >= 4
                    ]
                    if len(utt_meaningful) >= 4:
                        utt_counts = Counter(utt_meaningful)
                        top_count = utt_counts.most_common(1)[0][1]
                        if (
                            top_count >= 3
                            and top_count / len(utt_meaningful) > self.max_repeat_ratio
                        ):
                            intra_repeats += 1
                if intra_repeats / max(1, len(clean)) > 0.25:
                    violations.append("codeword_repetition")
                    penalty += 0.25
            dominant, dominant_count = counts.most_common(1)[0]
            if dominant_count >= 4 and dominant_count / len(all_tokens) > 0.25:
                violations.append("unnatural_token_dominance")
                penalty += 0.2
        if len(clean) >= 3:
            grams = Counter(
                " ".join(all_tokens[index : index + 3])
                for index in range(max(0, len(all_tokens) - 2))
            )
            template_hits = sum(1 for count in grams.values() if count >= 3)
            if template_hits and template_hits / max(1, len(grams)) > 0.4:
                violations.append("templated_utterances")
                penalty += 0.2
        score = max(0.0, min(1.0, 1.0 - penalty))
        deduped = tuple(dict.fromkeys(violations))
        return AntiCipherReport(
            passed=score >= self.threshold and not deduped,
            applicable=True,
            score=round(score, 4),
            violations=deduped,
            utterance_count=len(clean),
            token_count=len(all_tokens),
            metadata={"mean_words": round(len(all_tokens) / max(1, len(clean)), 3)},
        )

    def evaluate_text(self, text: str) -> AntiCipherReport:
        return self._analyze((text,))

    def evaluate_utterances(
        self,
        texts: Sequence[str],
        *,
        communication_stages_seen: int | None = None,
    ) -> AntiCipherReport:
        clean = tuple(str(text) for text in texts if str(text).strip())
        if not clean:
            if communication_stages_seen is None or int(communication_stages_seen) <= 0:
                return AntiCipherReport(
                    passed=True,
                    applicable=False,
                    score=1.0,
                    violations=(),
                )
            return AntiCipherReport(
                passed=False,
                applicable=True,
                score=0.0,
                violations=("suppressed_mandatory_speech",),
            )
        return self._analyze(clean)

    evaluate = evaluate_utterances

    def evaluate_timeline(self, timeline: Any, *, step: int | None = None) -> AntiCipherReport:
        return self._analyze(self.public_utterances(timeline, step=step))

    def check(self, timeline: Any, *, step: int | None = None) -> bool:
        return self.evaluate_timeline(timeline, step=step).passed

    def __call__(self, texts: Sequence[str]) -> AntiCipherReport:
        return self.evaluate_utterances(texts)


def natural_language_score(text: str) -> float:
    """Standalone helper returning only the intelligibility score."""
    return FrozenListenerGate().evaluate_text(text).score


__all__ = [
    "AntiCipherReport",
    "FrozenListenerGate",
    "natural_language_score",
]
