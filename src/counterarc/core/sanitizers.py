"""Typed deterministic sentence-filtering sanitizer base class.

Typed strictly against ``canonarc.models.VerificationScorecard`` and
``VerificationIssue`` with zero ``getattr`` reflection.  Domain plugins inherit
from :class:`SentenceFilteringSanitizer` and override ``rewrite_sentence`` or
``post_filter_repair`` when domain invariants (such as Avalon roster rewrites
or Decrypto 3-clue broadcasts) require in-place repair.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from canonarc.models import VerificationIssue, VerificationScorecard

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    """Splits normalized text into non-empty sentences."""
    clean = " ".join(str(text or "").split())
    if not clean:
        return []
    return [part.strip() for part in _SENTENCE_RE.split(clean) if part.strip()]


def contains_term_bounded(text: str, term: str) -> bool:
    """Case-insensitive word-boundary check for ``term`` inside ``text``."""
    clean = str(term or "").strip()
    if not clean:
        return False
    return (
        re.search(
            rf"(?<![A-Za-z0-9_]){re.escape(clean)}(?![A-Za-z0-9_])",
            text,
            flags=re.IGNORECASE,
        )
        is not None
    )


def issue_sentence_indices(
    sentences: Sequence[str], issue: VerificationIssue
) -> set[int]:
    """Indexes sentences referenced by ``issue.span`` or ``issue.evidence['snippet']``."""
    marked: set[int] = set()
    needles: list[str] = []
    if issue.span and issue.span.strip():
        needles.append(" ".join(issue.span.split()).casefold())
    raw_snippet = issue.evidence.get("snippet")
    if isinstance(raw_snippet, str) and raw_snippet.strip():
        needles.append(" ".join(raw_snippet.split()).casefold())
    if not needles or not sentences:
        return marked

    lowered_sentences = [" ".join(sentence.split()).casefold() for sentence in sentences]
    ranges: list[tuple[int, int]] = []
    cursor = 0
    for lowered in lowered_sentences:
        end = cursor + len(lowered)
        ranges.append((cursor, end))
        cursor = end + 1
    joined = " ".join(lowered_sentences)

    for needle in needles:
        if not needle:
            continue
        for index, lowered in enumerate(lowered_sentences):
            if needle in lowered:
                marked.add(index)
        pos = joined.find(needle)
        while pos != -1:
            match_end = pos + len(needle)
            for index, (s_start, s_end) in enumerate(ranges):
                if s_start < match_end and s_end > pos:
                    marked.add(index)
            pos = joined.find(needle, pos + 1)
    return marked


class SentenceFilteringSanitizer:
    """Deterministic, reflection-free last-line repair hook for verified speech."""

    def __init__(
        self,
        *,
        fallback_sentence: str = "I will follow the public record.",
        secret_patterns: Sequence[re.Pattern[str]] = (),
        forbidden_phrases: Sequence[str] = (),
        forbidden_terms: Sequence[str] = (),
    ) -> None:
        self.fallback_sentence = str(fallback_sentence)
        self.secret_patterns = tuple(secret_patterns)
        self.forbidden_phrases = tuple(
            str(phrase).casefold() for phrase in forbidden_phrases if str(phrase).strip()
        )
        self.forbidden_terms = tuple(
            str(term).strip() for term in forbidden_terms if str(term).strip()
        )

    def is_forbidden_sentence(self, sentence: str) -> bool:
        """Returns True if ``sentence`` matches any secret pattern, phrase, or term."""
        lowered = sentence.casefold()
        if any(phrase in lowered for phrase in self.forbidden_phrases):
            return True
        if any(contains_term_bounded(sentence, term) for term in self.forbidden_terms):
            return True
        return any(pattern.search(sentence) is not None for pattern in self.secret_patterns)

    def rewrite_sentence(
        self,
        sentence: str,
        *,
        issue: VerificationIssue | None = None,  # noqa: ARG002
    ) -> str | None:
        """Optional hook to rewrite a flagged sentence in-place instead of dropping it."""
        return None

    def post_filter_repair(
        self,
        original_text: str,  # noqa: ARG002
        kept_text: str,
        *,
        removed_any: bool,  # noqa: ARG002
        forbidden_spans: frozenset[str],
    ) -> str:
        """Optional hook invoked after sentence filtering to preserve domain invariants."""
        clean = kept_text.strip()
        if not clean:
            return self.fallback_sentence
        norm_clean = " ".join(clean.split()).casefold()
        for span in forbidden_spans:
            norm_span = " ".join(span.split()).casefold()
            if norm_span and norm_span in norm_clean:
                return self.fallback_sentence
        return clean

    def sanitize_unconditional(self, draft_text: str) -> str:
        """Deterministically scrubs secrets/forbidden phrases without a scorecard."""
        sentences = split_sentences(draft_text)
        kept: list[str] = []
        removed_any = False
        for sentence in sentences:
            if self.is_forbidden_sentence(sentence):
                removed_any = True
                continue
            rewritten = self.rewrite_sentence(sentence, issue=None)
            if rewritten is not None:
                if rewritten.strip() and not self.is_forbidden_sentence(rewritten):
                    kept.append(rewritten.strip())
                else:
                    removed_any = True
                continue
            kept.append(sentence)
        return self.post_filter_repair(
            draft_text,
            " ".join(kept),
            removed_any=removed_any,
            forbidden_spans=frozenset(),
        )

    def __call__(
        self,
        context: Any,  # noqa: ARG002
        draft_text: str,
        scorecard: VerificationScorecard | None,
    ) -> str:
        """Repairs ``draft_text`` using error issues in ``scorecard`` plus static rules."""
        if scorecard is None:
            return self.sanitize_unconditional(draft_text)
        error_issues = [
            issue for issue in scorecard.issues if issue.severity == "error"
        ]
        if not error_issues:
            return self.sanitize_unconditional(draft_text)

        sentences = split_sentences(draft_text)
        issues_by_sentence: dict[int, list[VerificationIssue]] = {}
        forbidden_spans: set[str] = set()
        for issue in error_issues:
            if issue.span and issue.span.strip():
                forbidden_spans.add(issue.span.strip())
            raw_snippet = issue.evidence.get("snippet")
            if isinstance(raw_snippet, str) and raw_snippet.strip():
                forbidden_spans.add(raw_snippet.strip())
            matched = issue_sentence_indices(sentences, issue)
            target_indices = matched if matched else set(range(len(sentences)))
            for idx in target_indices:
                issues_by_sentence.setdefault(idx, []).append(issue)

        kept: list[str] = []
        removed_any = False
        for idx, sentence in enumerate(sentences):
            if self.is_forbidden_sentence(sentence):
                removed_any = True
                continue
            sentence_issues = issues_by_sentence.get(idx, ())
            if sentence_issues:
                rewritten: str | None = None
                for issue in sentence_issues:
                    candidate = self.rewrite_sentence(sentence, issue=issue)
                    if candidate is not None:
                        rewritten = candidate
                        break
                if rewritten is not None and rewritten.strip() and not self.is_forbidden_sentence(
                    rewritten
                ):
                    kept.append(rewritten.strip())
                else:
                    removed_any = True
                continue
            rewritten = self.rewrite_sentence(sentence, issue=None)
            if rewritten is not None:
                if rewritten.strip() and not self.is_forbidden_sentence(rewritten):
                    kept.append(rewritten.strip())
                else:
                    removed_any = True
                continue
            kept.append(sentence)

        return self.post_filter_repair(
            draft_text,
            " ".join(kept),
            removed_any=removed_any,
            forbidden_spans=frozenset(forbidden_spans),
        )


__all__ = [
    "SentenceFilteringSanitizer",
    "contains_term_bounded",
    "issue_sentence_indices",
    "split_sentences",
]
