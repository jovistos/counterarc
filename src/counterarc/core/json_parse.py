"""Canonical reasoning-block stripping and balanced JSON object extraction.

Replaces ad-hoc ``find("{")..rfind("}")`` parsers that break when reasoning
models emit ``<think>`` blocks (including truncated unclosed tags) or trailing
commentary containing braces.
"""

from __future__ import annotations

import json
import re
from typing import Any

_CLOSED_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*\Z", flags=re.IGNORECASE | re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.IGNORECASE | re.DOTALL)


def strip_reasoning_blocks(raw: str) -> str:
    """Strips ``<think>...</think>`` tags (closed or truncated) and code fences."""
    text = str(raw or "")
    text = _CLOSED_THINK_RE.sub("", text)
    text = _UNCLOSED_THINK_RE.sub("", text)
    cleaned = text.strip()
    if cleaned.startswith("```"):
        match = _FENCE_RE.search(cleaned)
        if match is not None:
            return match.group(1).strip()
        first_nl = cleaned.find("\n")
        cleaned = cleaned[first_nl + 1 :] if first_nl != -1 else cleaned
        if cleaned.rstrip().endswith("```"):
            cleaned = cleaned.rstrip()[:-3]
    return cleaned.strip()


def extract_first_json_object(raw: str) -> dict[str, Any] | None:
    """Extracts the first balanced JSON object from ``raw`` using ``raw_decode``."""
    cleaned = strip_reasoning_blocks(raw)
    if not cleaned:
        return None
    try:
        direct = json.loads(cleaned)
        if isinstance(direct, dict):
            return direct
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    pos = 0
    length = len(cleaned)
    while pos < length:
        brace = cleaned.find("{", pos)
        if brace == -1:
            return None
        try:
            obj, _end = decoder.raw_decode(cleaned, brace)
        except json.JSONDecodeError:
            pos = brace + 1
            continue
        if isinstance(obj, dict):
            return obj
        pos = brace + 1
    return None


__all__ = ["extract_first_json_object", "strip_reasoning_blocks"]
