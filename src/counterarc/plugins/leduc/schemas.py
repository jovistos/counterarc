"""Strict action parsers for the Leduc Hold'em Poker plugin."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from .engine import ACTIONS

LeducAction = Literal["call", "raise", "fold", "check"]

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*", flags=re.IGNORECASE | re.DOTALL)
_ACTION_WORD_RE = re.compile(r"\b(call|raise|bet|fold|check)\b", flags=re.IGNORECASE)


class LeducParseError(ValueError):
    """Raised when raw model output cannot be parsed into a legal Leduc action."""


def strip_think_blocks(raw: str) -> str:
    """Removes reasoning tags before strict JSON or natural-language parsing."""
    text = _THINK_RE.sub("", str(raw or ""))
    text = _UNCLOSED_THINK_RE.sub("", text)
    return text.strip()


class BetActionOutput(BaseModel):
    """Validated Leduc Hold'em betting action."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action: LeducAction


def _normalize_action_token(raw: str | None) -> str | None:
    if not raw:
        return None
    token = str(raw).strip().casefold()
    if token.startswith("action:"):
        token = token.split(":", 1)[1].strip()
    if token == "bet":
        return "raise"
    if token in ACTIONS:
        return token
    return None


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    clean = strip_think_blocks(raw)
    try:
        parsed = json.loads(clean)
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


def extract_json_action(content: str | None) -> str | None:
    """Extracts a betting action from ``ANSWER: {...}`` or raw JSON objects."""
    if not content:
        return None
    clean = strip_think_blocks(content)
    match = re.search(r"ANSWER:\s*(\{.*\})", clean, re.DOTALL | re.IGNORECASE)
    candidate_text = match.group(1).strip() if match else clean
    obj = _extract_json_object(candidate_text)
    if obj is None:
        return None
    for key in ("action_id", "action", "move", "choice"):
        raw = obj.get(key)
        if isinstance(raw, str):
            norm = _normalize_action_token(raw)
            if norm is not None:
                return norm
    return None


def parse_action(
    raw: str,
    *,
    legal_actions: Sequence[str] | None = None,
) -> BetActionOutput:
    """Parses a betting action from JSON or natural text and checks legality."""
    action = extract_json_action(raw)
    if action is None:
        clean = strip_think_blocks(raw)
        action = _normalize_action_token(clean)
    if action is None:
        clean = strip_think_blocks(raw)
        matches = _ACTION_WORD_RE.findall(clean)
        if matches:
            action = _normalize_action_token(matches[-1])
    if action is None or action not in ACTIONS:
        raise LeducParseError(f"Could not parse a valid Leduc action from {raw!r}")
    if legal_actions is not None:
        allowed = {str(item).strip().casefold() for item in legal_actions}
        if action not in allowed:
            raise LeducParseError(
                f"Parsed action {action!r} is not legal; legal={sorted(allowed)}"
            )
    return BetActionOutput(action=action)  # type: ignore[arg-type]


__all__ = [
    "BetActionOutput",
    "LeducAction",
    "LeducParseError",
    "extract_json_action",
    "parse_action",
    "strip_think_blocks",
]
