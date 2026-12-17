"""Typed Avalon action/utterance parsers.

Every parser removes ``<think>`` blocks, accepts either strict JSON or a small
plain-text form, and validates rosters/ballots before they can reach the rules
engine.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

ActionType = Literal[
    "discussion",
    "team",
    "vote",
    "belief",
    "assassination",
    "auto",
]

_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*", re.IGNORECASE | re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)

ACTION_MARKERS: dict[str, str] = {
    "discussion": "discussion",
    "team": "team",
    "vote": "vote",
    "belief": "belief",
    "assassination": "assassination",
}


class ActionParseError(ValueError):
    """Raised when a model output cannot be coerced into a legal action."""


def strip_think_blocks(text: str) -> str:
    """Removes complete and unclosed ``<think>`` sections."""
    cleaned = _THINK_RE.sub("", str(text or ""))
    cleaned = _THINK_UNCLOSED_RE.sub("", cleaned)
    return cleaned.strip()


def _json_payload(text: str) -> dict[str, Any] | None:
    clean = strip_think_blocks(text)
    candidates: list[str] = []
    fenced = _FENCE_RE.search(clean)
    if fenced:
        candidates.append(fenced.group(1).strip())
    candidates.append(clean)
    start = clean.find("{")
    end = clean.rfind("}")
    if start != -1 and end > start:
        candidates.append(clean[start : end + 1])
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except (TypeError, ValueError):
            continue
        if isinstance(payload, dict):
            return payload
    return None


def coerce_binary_ballot(value: Any) -> int:
    """Coerces common yes/no spellings into ``1`` (accept/pass) or ``0`` (reject/fail)."""
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, (int, float)):
        if float(value) == 1.0:
            return 1
        if float(value) == 0.0:
            return 0
        raise ActionParseError(f"Invalid binary ballot value: {value!r}")
    text = strip_think_blocks(str(value)).strip().lower()
    if text in {"1", "yes", "y", "true", "accept", "approve", "approved", "pass", "success"}:
        return 1
    if text in {"0", "no", "n", "false", "reject", "rejected", "fail", "failure"}:
        return 0
    raise ActionParseError(f"Invalid binary ballot value: {value!r}")


def validate_team_roster(
    team: Sequence[Any],
    *,
    num_players: int | None = None,
    team_size: int | None = None,
) -> tuple[int, ...]:
    """Validates, deduplicates, and bounds a proposed roster."""
    try:
        members = [int(member) for member in team]
    except (TypeError, ValueError) as exc:
        raise ActionParseError(f"Team roster contains a non-integer member: {team!r}") from exc
    if len(set(members)) != len(members):
        raise ActionParseError(f"Team roster contains duplicate seats: {members}")
    if num_players is not None and any(member < 0 or member >= int(num_players) for member in members):
        raise ActionParseError(
            f"Team roster {members} contains a seat outside 0..{int(num_players) - 1}"
        )
    if team_size is not None and len(members) != int(team_size):
        raise ActionParseError(
            f"Team roster has {len(members)} members; expected {int(team_size)}"
        )
    return tuple(members)


def coerce_belief_vector(
    value: Any,
    *,
    expected_len: int | None = None,
    normalize: bool = False,
) -> tuple[float, ...]:
    """Coerces a list/dict/string into a bounded probability vector."""
    if isinstance(value, dict):
        raw_values = list(value.values())
    elif isinstance(value, str):
        numbers = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", strip_think_blocks(value))
        raw_values = numbers
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        raw_values = list(value)
    else:
        raise ActionParseError(f"Unsupported belief vector: {value!r}")
    try:
        probabilities = [min(1.0, max(0.0, float(item))) for item in raw_values]
    except (TypeError, ValueError) as exc:
        raise ActionParseError(f"Belief vector contains a non-numeric entry: {value!r}") from exc
    if not probabilities:
        raise ActionParseError("Belief vector must not be empty")
    if expected_len is not None and len(probabilities) != int(expected_len):
        raise ActionParseError(
            f"Belief vector has length {len(probabilities)}; expected {int(expected_len)}"
        )
    if normalize:
        total = sum(probabilities)
        if total > 0.0:
            probabilities = [item / total for item in probabilities]
    return tuple(probabilities)


def _as_text(payload: dict[str, Any] | None, fallback: str, keys: Sequence[str]) -> str:
    if payload:
        for key in keys:
            raw = payload.get(key)
            if isinstance(raw, str) and raw.strip():
                return strip_think_blocks(raw)
    return strip_think_blocks(fallback)


class Utterance(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    speaker: str | None = None
    text: str


class DiscussionOutput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    speech: str = ""

    @field_validator("speech", mode="before")
    @classmethod
    def _clean_speech(cls, value: Any) -> str:
        return strip_think_blocks(str(value or ""))


class TeamOutput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    team: tuple[int, ...] = Field(default_factory=tuple)

    @field_validator("team", mode="before")
    @classmethod
    def _coerce_team(cls, value: Any) -> tuple[int, ...]:
        if isinstance(value, (str, bytes)):
            value = re.findall(r"-?\d+", strip_think_blocks(str(value)))
        if not isinstance(value, Sequence):
            raise ActionParseError(f"Team must be a sequence, got {type(value).__name__}")
        return validate_team_roster(value)

    def validate_for(self, *, num_players: int, team_size: int) -> tuple[int, ...]:
        return validate_team_roster(
            self.team, num_players=num_players, team_size=team_size
        )


class VoteOutput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    vote: int

    @field_validator("vote", mode="before")
    @classmethod
    def _coerce_vote(cls, value: Any) -> int:
        return coerce_binary_ballot(value)

    @property
    def approved(self) -> bool:
        return self.vote == 1


class BeliefOutput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    beliefs: tuple[float, ...] = Field(default_factory=tuple)

    @field_validator("beliefs", mode="before")
    @classmethod
    def _coerce_beliefs(cls, value: Any) -> tuple[float, ...]:
        return coerce_belief_vector(value)

    def validate_length(self, expected_len: int) -> tuple[float, ...]:
        return coerce_belief_vector(self.beliefs, expected_len=expected_len)


class AssassinationOutput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    target: int

    @field_validator("target", mode="before")
    @classmethod
    def _coerce_target(cls, value: Any) -> int:
        if isinstance(value, bool):
            raise ActionParseError("Assassination target must be a seat index")
        if isinstance(value, (int, float)):
            return int(value)
        text = strip_think_blocks(str(value)).strip()
        match = re.search(r"-?\d+", text)
        if not match:
            raise ActionParseError(f"Could not parse assassination target from {value!r}")
        return int(match.group(0))


def _keys_for(action_type: str) -> tuple[str, ...]:
    if action_type == "discussion":
        return ("speech", "text", "utterance", "discussion", "message")
    if action_type == "team":
        return ("team", "team_ids", "proposal", "members")
    if action_type == "vote":
        return ("vote", "ballot", "approve", "approval")
    if action_type == "belief":
        return ("beliefs", "side_beliefs", "probabilities", "priors")
    return ("target", "assassinate", "target_id", "player")


def _parse_action_impl(
    text: str,
    action_type: ActionType = "auto",
    *,
    num_players: int | None = None,
    team_size: int | None = None,
    belief_length: int | None = None,
) -> DiscussionOutput | TeamOutput | VoteOutput | BeliefOutput | AssassinationOutput:
    """Parses one model output into a typed action object."""
    payload = _json_payload(text)
    kind = action_type
    if kind == "auto":
        if payload:
            if any(key in payload for key in ("team", "team_ids", "proposal", "members")):
                kind = "team"
            elif any(key in payload for key in ("vote", "ballot", "approve", "approval")):
                kind = "vote"
            elif any(key in payload for key in ("beliefs", "side_beliefs", "probabilities", "priors")):
                kind = "belief"
            elif any(key in payload for key in ("target", "assassinate", "target_id")):
                kind = "assassination"
            else:
                kind = "discussion"
        elif re.search(r"\b(reject|accept|approve)\b", strip_think_blocks(text), re.IGNORECASE):
            kind = "vote"
        else:
            kind = "discussion"

    if kind == "discussion":
        return DiscussionOutput(speech=_as_text(payload, text, _keys_for(kind)))
    if kind == "team":
        raw = payload.get("team") if payload else None
        if raw is None and payload:
            for key in _keys_for("team"):
                if key in payload:
                    raw = payload[key]
                    break
        if raw is None:
            raw = re.findall(r"-?\d+", strip_think_blocks(text))
        return TeamOutput(team=tuple(validate_team_roster(raw, num_players=num_players, team_size=team_size)))
    if kind == "vote":
        raw = None
        if payload:
            for key in _keys_for("vote"):
                if key in payload:
                    raw = payload[key]
                    break
        if raw is None:
            raw = strip_think_blocks(text)
        return VoteOutput(vote=coerce_binary_ballot(raw))
    if kind == "belief":
        raw = None
        if payload:
            for key in _keys_for("belief"):
                if key in payload:
                    raw = payload[key]
                    break
        if raw is None:
            raw = strip_think_blocks(text)
        return BeliefOutput(
            beliefs=coerce_belief_vector(raw, expected_len=belief_length)
        )
    raw = None
    if payload:
        for key in _keys_for("assassination"):
            if key in payload:
                raw = payload[key]
                break
    if raw is None:
        raw = strip_think_blocks(text)
    target = AssassinationOutput.model_validate({"target": raw})
    if num_players is not None and not 0 <= target.target < int(num_players):
        raise ActionParseError(
            f"Assassination target {target.target} is outside 0..{int(num_players) - 1}"
        )
    return target


def parse_action(
    text: str,
    action_type: ActionType = "auto",
    *,
    num_players: int | None = None,
    team_size: int | None = None,
    belief_length: int | None = None,
) -> DiscussionOutput | TeamOutput | VoteOutput | BeliefOutput | AssassinationOutput:
    """Parses one model output, converting pydantic validation errors."""
    try:
        return _parse_action_impl(
            text,
            action_type,
            num_players=num_players,
            team_size=team_size,
            belief_length=belief_length,
        )
    except ValidationError as exc:
        raise ActionParseError(str(exc)) from exc


def parse_discussion(text: str) -> DiscussionOutput:
    return parse_action(text, "discussion")  # type: ignore[return-value]


def parse_team(
    text: str, *, num_players: int | None = None, team_size: int | None = None
) -> TeamOutput:
    return parse_action(text, "team", num_players=num_players, team_size=team_size)  # type: ignore[return-value]


def parse_vote(text: str) -> VoteOutput:
    return parse_action(text, "vote")  # type: ignore[return-value]


def parse_belief(text: str, *, expected_len: int | None = None) -> BeliefOutput:
    return parse_action(text, "belief", belief_length=expected_len)  # type: ignore[return-value]


def parse_assassination(text: str, *, num_players: int | None = None) -> AssassinationOutput:
    return parse_action(text, "assassination", num_players=num_players)  # type: ignore[return-value]


__all__ = [
    "ACTION_MARKERS",
    "ActionParseError",
    "ActionType",
    "AssassinationOutput",
    "BeliefOutput",
    "DiscussionOutput",
    "TeamOutput",
    "Utterance",
    "VoteOutput",
    "coerce_belief_vector",
    "coerce_binary_ballot",
    "parse_action",
    "parse_assassination",
    "parse_belief",
    "parse_discussion",
    "parse_team",
    "parse_vote",
    "strip_think_blocks",
    "validate_team_roster",
]
