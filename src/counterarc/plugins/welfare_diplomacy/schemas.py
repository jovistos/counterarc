"""Strict action & order-slate parsers for the Welfare Mini-Diplomacy plugin."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*", flags=re.IGNORECASE | re.DOTALL)


class WelfareParseError(ValueError):
    """Raised when raw model output cannot be parsed into a legal order slate."""


def strip_think_blocks(raw: str) -> str:
    """Removes reasoning tags before strict JSON or MILA order parsing."""
    text = _THINK_RE.sub("", str(raw or ""))
    text = _UNCLOSED_THINK_RE.sub("", text)
    return text.strip()


def format_slate_action_id(orders: Sequence[str]) -> str:
    """Encodes a multi-unit MILA order slate into a whitespace-free ``action_id``."""
    cleaned = [
        "_".join(str(order).strip().upper().split())
        for order in orders
        if str(order).strip()
    ]
    if not cleaned:
        return "WAIVE"
    return "|".join(cleaned)


def parse_slate_action_id(action_id: str) -> tuple[str, ...]:
    """Decodes a slate ``action_id`` (or semicolon/comma MILA string) into MILA orders."""
    raw = str(action_id or "").strip()
    if not raw:
        return ("WAIVE",)
    if "|" in raw or "_" in raw:
        parts = [part.strip() for part in raw.split("|") if part.strip()]
        orders = [" ".join(part.replace("_", " ").upper().split()) for part in parts]
        return tuple(orders) if orders else ("WAIVE",)
    parts = [part.strip() for part in re.split(r"[;\n]+", raw) if part.strip()]
    orders = [" ".join(part.upper().split()) for part in parts]
    return tuple(orders) if orders else ("WAIVE",)


class OrderSlateOutput(BaseModel):
    """Validated Welfare Diplomacy action_id and decoded MILA orders."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action_id: str
    orders: tuple[str, ...]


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
    """Extracts an ``action_id`` or ``orders`` list from JSON output."""
    if not content:
        return None
    clean = strip_think_blocks(content)
    match = re.search(r"ANSWER:\s*(\{.*\})", clean, re.DOTALL | re.IGNORECASE)
    candidate_text = match.group(1).strip() if match else clean
    obj = _extract_json_object(candidate_text)
    if obj is None:
        return None
    for key in ("action_id", "action", "choice", "slate"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    orders_val = obj.get("orders")
    if isinstance(orders_val, Sequence) and not isinstance(orders_val, (str, bytes)):
        str_orders = [str(item).strip() for item in orders_val if str(item).strip()]
        if str_orders:
            return format_slate_action_id(str_orders)
    return None


def parse_action(
    raw: str,
    *,
    legal_action_ids: Sequence[str] | None = None,
) -> OrderSlateOutput:
    """Parses an order slate from JSON or MILA text and validates legality."""
    extracted = extract_json_action(raw)
    candidate = extracted if extracted is not None else strip_think_blocks(raw)
    if not candidate:
        raise WelfareParseError(f"Empty order output {raw!r}")

    normalized_id = format_slate_action_id(parse_slate_action_id(candidate))
    if legal_action_ids is not None:
        legal_list = [str(item).strip() for item in legal_action_ids]
        legal_upper = {item.upper(): item for item in legal_list}
        if candidate.strip() in legal_list:
            chosen_id = candidate.strip()
            return OrderSlateOutput(
                action_id=chosen_id,
                orders=parse_slate_action_id(chosen_id),
            )
        if normalized_id.upper() in legal_upper:
            chosen_id = legal_upper[normalized_id.upper()]
            return OrderSlateOutput(
                action_id=chosen_id,
                orders=parse_slate_action_id(chosen_id),
            )
        # Order-invariant match across multi-unit slates
        target_set = frozenset(parse_slate_action_id(normalized_id))
        for item in legal_list:
            if frozenset(parse_slate_action_id(item)) == target_set:
                return OrderSlateOutput(
                    action_id=item,
                    orders=parse_slate_action_id(item),
                )
        raise WelfareParseError(
            f"Parsed slate {normalized_id!r} is not legal; legal={legal_list[:8]}"
        )
    return OrderSlateOutput(
        action_id=normalized_id,
        orders=parse_slate_action_id(normalized_id),
    )


__all__ = [
    "OrderSlateOutput",
    "WelfareParseError",
    "extract_json_action",
    "format_slate_action_id",
    "parse_action",
    "parse_slate_action_id",
    "strip_think_blocks",
]
