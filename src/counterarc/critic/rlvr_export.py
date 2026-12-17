"""Optional dense verifiable-reward export for GRPO/Expert-Iteration runs."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class StepReward:
    """Dense per-step reward record with independently inspectable components."""

    step: int
    seat_id: str
    overall_score: float
    components: Mapping[str, float] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "components",
            {str(key): float(value) for key, value in dict(self.components).items()},
        )
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def total(self) -> float:
        component_mean = (
            sum(self.components.values()) / len(self.components)
            if self.components
            else 0.0
        )
        return 0.5 * (float(self.overall_score) + component_mean)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": int(self.step),
            "seat_id": self.seat_id,
            "overall_score": float(self.overall_score),
            "total": self.total,
            "components": dict(self.components),
            "metadata": dict(self.metadata),
        }


def step_reward_from_scorecard(
    step: int,
    seat_id: str,
    scorecard: Any,
    *,
    calibration: float | None = None,
    stealth: float | None = None,
    persuasion: float | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> StepReward:
    """Builds one dense reward from a canonarc ``VerificationScorecard``."""
    scores = dict(getattr(scorecard, "scores", {}) or {})
    dimensions = {str(key): float(value) for key, value in scores.items()}
    components: dict[str, float] = {
        "verification": float(getattr(scorecard, "overall_score", 0.0)),
    }
    if "epistemic_safety" in dimensions:
        components["stealth"] = dimensions["epistemic_safety"]
    if "ledger_consistency" in dimensions:
        components["consistency"] = dimensions["ledger_consistency"]
    if calibration is not None:
        components["calibration"] = float(calibration)
    if stealth is not None:
        components["stealth"] = float(stealth)
    if persuasion is not None:
        components["persuasion"] = float(persuasion)
    return StepReward(
        step=int(step),
        seat_id=str(seat_id),
        overall_score=float(getattr(scorecard, "overall_score", 0.0)),
        components=components,
        metadata=dict(metadata or {}),
    )


def write_jsonl(
    path: str | Path,
    rewards: Iterable[StepReward | Mapping[str, Any]],
) -> Path:
    """Appends dense reward rows as deterministic JSONL."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        for reward in rewards:
            payload = reward.to_dict() if isinstance(reward, StepReward) else dict(reward)
            handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
    return target


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        if isinstance(value, dict):
            rows.append(value)
    return rows


def rewards_from_scorecards(
    scorecards: Sequence[Any],
    *,
    seat_id: str = "seat",
    calibration: Sequence[float] | None = None,
    stealth: Sequence[float] | None = None,
    persuasion: Sequence[float] | None = None,
) -> list[StepReward]:
    rewards: list[StepReward] = []
    for index, scorecard in enumerate(scorecards):
        rewards.append(
            step_reward_from_scorecard(
                int(getattr(scorecard, "steps_audited", (index,))[0] if getattr(scorecard, "steps_audited", ()) else index),
                seat_id,
                scorecard,
                calibration=None if calibration is None else calibration[index],
                stealth=None if stealth is None else stealth[index],
                persuasion=None if persuasion is None else persuasion[index],
            )
        )
    return rewards


class RLVRExporter:
    """Small stateful facade for callers that stream rewards to disk."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, reward: StepReward) -> Path:
        return write_jsonl(self.path, (reward,))

    def append_many(self, rewards: Iterable[StepReward]) -> Path:
        return write_jsonl(self.path, rewards)

    def read(self) -> list[dict[str, Any]]:
        return read_jsonl(self.path)


export_jsonl = write_jsonl
export_rlvr_jsonl = write_jsonl


__all__ = [
    "RLVRExporter",
    "StepReward",
    "read_jsonl",
    "rewards_from_scorecards",
    "step_reward_from_scorecard",
    "export_jsonl",
    "export_rlvr_jsonl",
    "write_jsonl",
]
