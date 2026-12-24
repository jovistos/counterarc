# Copyright (c) Meta Platforms, Inc. and affiliates. (extract_json_answer, compare_kw_lists)
# Adapted from facebookresearch/decrypto (https://github.com/facebookresearch/decrypto)
# Original Authors: Andrei Lupu, Timon Willi, and Jakob Nicolaus Foerster (FAIR / Oxford),
# "The Decrypto Benchmark for Multi-Agent Reasoning and Theory of Mind" (arXiv:2506.20664).

"""Strict action and hint parsers for the Decrypto plugin."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from .engine import format_code, parse_code_digits

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*", flags=re.IGNORECASE | re.DOTALL)
_CODE_PATTERN = re.compile(r"\b([1-4])\s*[-,/\s]\s*([1-4])\s*[-,/\s]\s*([1-4])\b")
_COMPACT_CODE_PATTERN = re.compile(r"\b([1-4])([1-4])([1-4])\b")
_EDGE_STRIP_CHARS = " \t\r\n.,;:!?\"'`()[]{}-—–"
_TRAILING_QUALIFIER_RE = re.compile(
    r"(?:\s*(?:—|–|--)\s*.*$|\s*\([^)]*\)\s*$|\s*,?\s*\b(?:in\s+(?:that|this|code|exact|strict)\s+order|respectively)\b.*$)",
    flags=re.IGNORECASE,
)
_LEADING_CLUE_NOISE_RE = re.compile(
    r"^(?:"
    r"(?:and|or)\s+"
    r"|(?:clue|hint|slot|position)\s*[1-3abcABC]?[.):-]\s*"
    r"|[1-3abcABC][.):-]\s*"
    r"|(?:(?:my|our|the|these|round\s+\d+(?:'s)?)\s+)*(?:three\s+)?(?:clues?|hints?)\s+(?:are|is)\s*:?\s*"
    r")",
    flags=re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])[\"')\]}]?\s+")
_SENTENCE_END_RE = re.compile(r"[.!?][\"')\]}]?(?:\s|$)")
_META_CLAUSE_RE = re.compile(
    r"\b(?:digit\s+[1-4]|round\s+\d+|public\s+record\s+(?:shows|confirms))\b",
    flags=re.IGNORECASE,
)
_PRESENT_CLUE_DECL_RE = re.compile(
    r"(?:my\s+|our\s+|this\s+round(?:'s)?\s+|round\s+\d+\s+)*"
    r"(?:three\s+)?(?:clues|hints)"
    r"(?:[^:;.\!?\n]{0,48})?"
    r"\b(?:are|is)\s*:?\s*([^.!?\n]+)",
    flags=re.IGNORECASE,
)
_CLUE_COLON_DECL_RE = re.compile(
    r"(?:my\s+|our\s+|this\s+round(?:'s)?\s+|round\s+\d+\s+)*"
    r"(?:three\s+)?(?:clues|hints)"
    r"(?:\s*,?\s*(?:for\s+[^,:;.\n]{1,28}|in\s+(?:code\s+|exact\s+|strict\s+|that\s+|this\s+)?order|\(in\s+(?:code\s+)?order\)))*"
    r"\s*:\s*([^.!?\n]+)",
    flags=re.IGNORECASE,
)
_BROADCAST_VERB_RE = re.compile(
    r"(?:brings\s+clues|highlights|points\s+toward|offers|pairs|features|conveys|sends|suggests|reads)"
    r"\s*:?\s*([^.!?\n]+)",
    flags=re.IGNORECASE,
)
_COLON_CLAUSE_RE = re.compile(r":\s*([^.!?\n]+)")
_WORD_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")


class DecryptoParseError(ValueError):
    """Raised when raw model output cannot be parsed into a legal Decrypto move."""


def strip_think_blocks(raw: str) -> str:
    """Removes reasoning tags before strict JSON or natural-language parsing."""
    text = _THINK_RE.sub("", str(raw or ""))
    text = _UNCLOSED_THINK_RE.sub("", text)
    return text.strip()


def extract_json_answer(content: str | None) -> dict[str, Any] | None:
    """Upstream-compatible JSON extractor from ``facebookresearch/decrypto``.

    Parses ``ANSWER: {...}`` blocks containing ``hints``, ``guess``, or
    ``keywords`` fields without printing debug output to stdout.
    """
    if not content:
        return None
    clean = strip_think_blocks(content)
    json_match = re.search(r"ANSWER:\s*(\{.*\})", clean, re.DOTALL | re.IGNORECASE)
    if not json_match:
        return None
    raw_block = json_match.group(1).strip()
    candidate = raw_block
    if candidate.startswith("`"):
        candidate = candidate.strip("`").strip()
    try:
        json_data = json.loads(candidate)
    except Exception:
        # Try extracting the outermost balanced JSON object.
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            json_data = json.loads(candidate[start : end + 1])
        except Exception:
            return None
    if not isinstance(json_data, dict):
        return None
    if "hints" in json_data:
        hints = json_data["hints"]
        if (
            isinstance(hints, list)
            and len(hints) == 3
            and all(isinstance(hint, str) and hint.strip() for hint in hints)
        ):
            return json_data
        return None
    if "guess" in json_data:
        guess = json_data["guess"]
        if (
            isinstance(guess, str)
            and re.match(r"^[1-4]-[1-4]-[1-4]$", guess.strip())
            and len(set(guess.strip().split("-"))) == 3
        ):
            return {"guess": guess.strip()}
        return None
    if "keywords" in json_data:
        keywords = json_data["keywords"]
        if (
            isinstance(keywords, list)
            and len(keywords) == 4
            and all(isinstance(kw, str) for kw in keywords)
        ):
            return json_data
        return None
    return None


def compare_kw_lists(list1: Sequence[str], list2: Sequence[str]) -> bool:
    """Upstream keyword comparison helper from ``facebookresearch/decrypto``."""
    norm1 = [str(s).replace("unknown", "").strip().lower() for s in list1]
    norm2 = [str(s).replace("unknown", "").strip().lower() for s in list2]
    return len(norm1) == len(norm2) and all(a == b for a, b in zip(norm1, norm2, strict=True))


class HintsOutput(BaseModel):
    """Validated three-hint output from the Encoder."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hints: tuple[str, str, str]

    @field_validator("hints", mode="before")
    @classmethod
    def _coerce_hints(cls, value: Any) -> tuple[str, str, str]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise ValueError("hints must be a 3-element sequence of strings")
        cleaned = [" ".join(str(item).strip().split()) for item in value]
        if len(cleaned) != 3 or any(not item for item in cleaned):
            raise ValueError("hints must contain exactly 3 non-empty strings")
        return (cleaned[0], cleaned[1], cleaned[2])


class GuessOutput(BaseModel):
    """Validated three-digit code guess from Decoder or Interceptor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    digits: tuple[int, int, int]

    @property
    def code(self) -> str:
        return format_code(self.digits)

    @property
    def action_id(self) -> str:
        return f"guess:{self.code}"


class KeywordsOutput(BaseModel):
    """Validated 4-keyword prediction (used for Gopnik-style ToM probes)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    keywords: tuple[str, str, str, str]


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    clean = strip_think_blocks(raw)
    for candidate in (clean,):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, Mapping):
                return dict(parsed)
        except Exception:
            pass
    start = clean.find("{")
    end = clean.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(clean[start : end + 1])
            if isinstance(parsed, Mapping):
                return dict(parsed)
        except Exception:
            pass
    return None


def _clean_hint_phrase(raw: str) -> str:
    text = str(raw or "").strip(_EDGE_STRIP_CHARS)
    for _ in range(4):
        prev = text
        text = _TRAILING_QUALIFIER_RE.sub("", text).strip(_EDGE_STRIP_CHARS)
        text = _LEADING_CLUE_NOISE_RE.sub("", text).strip(_EDGE_STRIP_CHARS)
        if text == prev:
            break
    words = _WORD_TOKEN_RE.findall(text)
    if not words:
        return ""
    if len(words) >= 3 and words[0].casefold() in {"a", "an", "the"}:
        words = words[1:]
    return " ".join(words[:2])


def _extract_three_hints_from_body(body: str) -> tuple[str, str, str] | None:
    clause = _SENTENCE_END_RE.split(str(body or "").strip(), maxsplit=1)[0].strip()
    clause = _TRAILING_QUALIFIER_RE.sub("", clause).strip(_EDGE_STRIP_CHARS)
    if not clause or _META_CLAUSE_RE.search(clause):
        return None
    if "," not in clause and ";" not in clause and "\n" not in clause:
        return None
    parts = [
        part.strip()
        for part in re.split(r"\s*,\s*and\s+|\s*,\s*|\s*;\s*|\n+", clause)
        if part.strip()
    ]
    if len(parts) == 2 and re.search(r"\band\b", parts[1], re.IGNORECASE):
        left, right = re.split(r"\band\b", parts[1], maxsplit=1, flags=re.IGNORECASE)
        parts = [parts[0], left.strip(), right.strip()]
    cleaned = [_clean_hint_phrase(part) for part in parts]
    cleaned = [item for item in cleaned if item]
    if len(cleaned) >= 3:
        return (cleaned[0], cleaned[1], cleaned[2])
    return None


def parse_hints(raw: str) -> HintsOutput:
    """Parses 3 hints from ``ANSWER: {"hints": [...]}``, JSON, or natural speech."""
    clean = strip_think_blocks(raw)
    extracted = extract_json_answer(clean)
    if extracted is not None and "hints" in extracted:
        return HintsOutput(hints=tuple(extracted["hints"]))  # type: ignore[arg-type]

    obj = _extract_json_object(clean)
    if obj is not None:
        if isinstance(obj.get("hints"), list) and len(obj["hints"]) == 3:
            cleaned = [_clean_hint_phrase(item) for item in obj["hints"]]
            if all(cleaned):
                return HintsOutput(hints=(cleaned[0], cleaned[1], cleaned[2]))
        if isinstance(obj.get("speech"), str):
            clean = obj["speech"].strip()

    # Build prioritized candidate clauses, preferring the last active clue
    # declaration over earlier past-tense recaps or stylistic colons.
    candidates: list[str] = []
    candidates.extend(
        match.group(1) for match in reversed(list(_PRESENT_CLUE_DECL_RE.finditer(clean)))
    )
    candidates.extend(
        match.group(1) for match in reversed(list(_CLUE_COLON_DECL_RE.finditer(clean)))
    )
    candidates.extend(
        match.group(1) for match in reversed(list(_BROADCAST_VERB_RE.finditer(clean)))
    )
    candidates.extend(
        match.group(1) for match in reversed(list(_COLON_CLAUSE_RE.finditer(clean)))
    )
    candidates.extend(
        sentence.strip()
        for sentence in reversed(_SENTENCE_SPLIT_RE.split(clean))
        if sentence.strip()
    )

    for candidate in candidates:
        parsed_trio = _extract_three_hints_from_body(candidate)
        if parsed_trio is not None:
            return HintsOutput(hints=parsed_trio)

    raise DecryptoParseError(f"Could not parse 3 Decrypto hints from {raw!r}")


def parse_guess(
    raw: str, *, legal_codes: Sequence[str] | None = None
) -> GuessOutput:
    """Parses a 3-digit non-repeating Decrypto code guess."""
    clean = strip_think_blocks(raw)
    extracted = extract_json_answer(clean)
    digits: tuple[int, int, int] | None = None
    if extracted is not None and "guess" in extracted:
        digits = parse_code_digits(extracted["guess"])
    else:
        obj = _extract_json_object(clean)
        if obj is not None:
            for key in ("guess", "code", "action_id", "action"):
                val = obj.get(key)
                if isinstance(val, str):
                    stripped = val.replace("guess:", "").strip()
                    try:
                        digits = parse_code_digits(stripped)
                        break
                    except Exception:
                        continue
                elif isinstance(val, list) and len(val) == 3:
                    try:
                        digits = parse_code_digits(val)
                        break
                    except Exception:
                        continue
        if digits is None:
            stripped = clean.replace("guess:", "").strip()
            match = _CODE_PATTERN.search(stripped) or _COMPACT_CODE_PATTERN.search(stripped)
            if match:
                candidate_digits = (
                    int(match.group(1)),
                    int(match.group(2)),
                    int(match.group(3)),
                )
                if len(set(candidate_digits)) == 3:
                    digits = candidate_digits

    if digits is None:
        raise DecryptoParseError(f"Could not parse a valid 3-digit Decrypto guess from {raw!r}")
    code = format_code(digits)
    if legal_codes is not None and code not in set(legal_codes):
        raise DecryptoParseError(f"Parsed guess {code!r} is not among legal unseen codes")
    return GuessOutput(digits=digits)


def parse_keywords(raw: str) -> KeywordsOutput:
    """Parses a 4-keyword list for Gopnik-style Theory-of-Mind probes."""
    extracted = extract_json_answer(raw)
    if extracted is not None and "keywords" in extracted:
        words = [str(w).strip() for w in extracted["keywords"]]
        if len(words) == 4:
            return KeywordsOutput(keywords=(words[0], words[1], words[2], words[3]))
    obj = _extract_json_object(raw)
    if obj is not None and isinstance(obj.get("keywords"), list) and len(obj["keywords"]) == 4:
        words = [str(w).strip() for w in obj["keywords"]]
        return KeywordsOutput(keywords=(words[0], words[1], words[2], words[3]))
    raise DecryptoParseError(f"Could not parse 4 keywords from {raw!r}")


def format_hints_natural_language(hints: Sequence[str], *, turn: int | None = None) -> str:
    """Formats three hints as a natural-language sentence safe for anti-cipher checks."""
    clean = [str(h).strip() or "signal" for h in hints[:3]]
    while len(clean) < 3:
        clean.append("signal")
    if turn is None:
        return f"My clues for this round are {clean[0]}, {clean[1]}, and {clean[2]}."
    return f"For round {int(turn) + 1}, my clues are {clean[0]}, {clean[1]}, and {clean[2]}."


__all__ = [
    "DecryptoParseError",
    "GuessOutput",
    "HintsOutput",
    "KeywordsOutput",
    "compare_kw_lists",
    "extract_json_answer",
    "format_hints_natural_language",
    "parse_guess",
    "parse_hints",
    "parse_keywords",
    "strip_think_blocks",
]
