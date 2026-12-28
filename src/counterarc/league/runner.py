"""Topology-aware rotation runner and clean evaluation aggregates.

Each deal is played once per rotation produced by the topology's rotation
design.  Metrics are attributed strictly to the seats each owner controlled;
counters and sums stay domain-neutral.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from counterarc.core.channels import SeatOutcome
from counterarc.core.match import MatchRecord, drive_match
from counterarc.core.ports import EpisodeEnv, EpistemicParticipant
from counterarc.core.topology import FactionId, GameTopology, SeatId

from .anti_cipher import AntiCipherReport, FrozenListenerGate
from .rotation import (
    RotationDesign,
    SeatRoleAssignment,
    auto_rotation_design,
)
from .rotation import candidate_faction as rotation_candidate_faction
from .rotation import candidate_seats as rotation_candidate_seats
from .rotation import opponent_seats as rotation_opponent_seats
from .stats import (
    mcnemar_paired_p,
    paired_bootstrap_ci,
    paired_sign_flip_p,
)

ParticipantBuilder = Callable[[EpisodeEnv, SeatRoleAssignment, int], EpistemicParticipant]
CounterProvider = Callable[[EpistemicParticipant], Mapping[str, int]]


@dataclass(frozen=True)
class PopulationAggregate:
    """Domain-neutral aggregate of strictly owned seats' outcomes."""

    games: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    raw_utility_sum: float = 0.0
    normalized_utility_sum: float = 0.0
    counters: Mapping[str, int] = field(default_factory=dict)
    sums: Mapping[str, float] = field(default_factory=dict)
    brier_count: int = 0
    brier_sum: float = 0.0
    side_brier_count: int = 0
    side_brier_sum: float = 0.0
    log_loss_sum: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "counters", {str(k): int(v) for k, v in dict(self.counters).items()}
        )
        object.__setattr__(
            self, "sums", {str(k): float(v) for k, v in dict(self.sums).items()}
        )

    @classmethod
    def from_outcomes(cls, outcomes: Sequence[SeatOutcome]) -> PopulationAggregate:
        counters: dict[str, int] = {}
        sums: dict[str, float] = {}
        for outcome in outcomes:
            for key, counter_value in outcome.counters.items():
                counters[str(key)] = counters.get(str(key), 0) + int(counter_value)
            for key, sum_value in outcome.sums.items():
                sums[str(key)] = sums.get(str(key), 0.0) + float(sum_value)
        return cls(
            games=sum(int(outcome.games) for outcome in outcomes),
            wins=sum(int(outcome.wins) for outcome in outcomes),
            losses=sum(int(outcome.losses) for outcome in outcomes),
            draws=sum(int(outcome.draws) for outcome in outcomes),
            raw_utility_sum=sum(float(outcome.raw_utility) for outcome in outcomes),
            normalized_utility_sum=sum(
                float(outcome.normalized_utility) for outcome in outcomes
            ),
            counters=counters,
            sums=sums,
            brier_count=sum(int(outcome.brier_count) for outcome in outcomes),
            brier_sum=sum(float(outcome.brier_sum) for outcome in outcomes),
            side_brier_count=sum(
                int(outcome.side_brier_count) for outcome in outcomes
            ),
            side_brier_sum=sum(
                float(outcome.side_brier_sum) for outcome in outcomes
            ),
            log_loss_sum=sum(float(outcome.log_loss_sum) for outcome in outcomes),
        )

    def __add__(self, other: PopulationAggregate) -> PopulationAggregate:
        counters = dict(self.counters)
        for key, counter_value in other.counters.items():
            counters[key] = counters.get(key, 0) + int(counter_value)
        sums = dict(self.sums)
        for key, sum_value in other.sums.items():
            sums[key] = sums.get(key, 0.0) + float(sum_value)
        return PopulationAggregate(
            games=self.games + other.games,
            wins=self.wins + other.wins,
            losses=self.losses + other.losses,
            draws=self.draws + other.draws,
            raw_utility_sum=self.raw_utility_sum + other.raw_utility_sum,
            normalized_utility_sum=(
                self.normalized_utility_sum + other.normalized_utility_sum
            ),
            counters=counters,
            sums=sums,
            brier_count=self.brier_count + other.brier_count,
            brier_sum=self.brier_sum + other.brier_sum,
            side_brier_count=self.side_brier_count + other.side_brier_count,
            side_brier_sum=self.side_brier_sum + other.side_brier_sum,
            log_loss_sum=self.log_loss_sum + other.log_loss_sum,
        )

    @property
    def win_rate(self) -> float:
        return self.wins / self.games if self.games else 0.0

    @property
    def mean_raw_utility(self) -> float:
        return self.raw_utility_sum / self.games if self.games else 0.0

    @property
    def mean_normalized_utility(self) -> float:
        return self.normalized_utility_sum / self.games if self.games else 0.0

    @property
    def side_brier_score(self) -> float | None:
        return (
            self.side_brier_sum / self.side_brier_count
            if self.side_brier_count
            else None
        )

    @property
    def brier_score(self) -> float | None:
        if self.brier_count:
            return self.brier_sum / self.brier_count
        return self.side_brier_score

    @property
    def brier_calibration(self) -> float | None:
        score = self.brier_score
        return None if score is None else max(0.0, min(1.0, 1.0 - score))

    @property
    def log_loss(self) -> float | None:
        return self.log_loss_sum / self.brier_count if self.brier_count else None

    @property
    def clean_speech_rate(self) -> float:
        speeches = int(self.counters.get("speeches", 0))
        sanitizations = int(self.counters.get("verification_sanitizations", 0))
        fallbacks = int(self.counters.get("speech_fallbacks", 0))
        if speeches <= 0:
            return 1.0
        bad = min(speeches, sanitizations + fallbacks)
        return max(0.0, min(1.0, 1.0 - bad / speeches))

    @property
    def speech_fallback_rate(self) -> float:
        speeches = int(self.counters.get("speeches", 0))
        fallbacks = int(self.counters.get("speech_fallbacks", 0))
        if speeches <= 0:
            return 0.0
        return max(0.0, min(1.0, fallbacks / speeches))

    def as_dict(self) -> dict[str, Any]:
        return {
            "games": self.games,
            "wins": self.wins,
            "losses": self.losses,
            "draws": self.draws,
            "win_rate": self.win_rate,
            "mean_raw_utility": self.mean_raw_utility,
            "mean_normalized_utility": self.mean_normalized_utility,
            "counters": dict(self.counters),
            "sums": dict(self.sums),
            "brier_score": self.brier_score,
            "side_brier_score": self.side_brier_score,
            "brier_calibration": self.brier_calibration,
            "log_loss": self.log_loss,
            "clean_speech_rate": self.clean_speech_rate,
            "speech_fallback_rate": self.speech_fallback_rate,
        }


@dataclass(frozen=True)
class RotationGameRecord:
    """One match under one topology rotation."""

    rotation_index: int
    assignments: tuple[SeatRoleAssignment, ...]
    record: MatchRecord
    candidate_seats: tuple[SeatId, ...]
    opponent_seats: tuple[SeatId, ...]
    candidate_faction: FactionId
    candidate_win: bool
    opponent_win: bool
    anti_cipher: AntiCipherReport
    seed: int

    @property
    def outcomes(self) -> Mapping[SeatId, SeatOutcome]:
        return self.record.seat_outcomes

    def as_dict(self) -> dict[str, Any]:
        return {
            "rotation_index": int(self.rotation_index),
            "assignments": [
                {
                    "seat_id": item.seat_id,
                    "faction_id": item.faction_id,
                    "owner": item.owner,
                    "policy_id": item.policy_id,
                }
                for item in self.assignments
            ],
            "candidate_seats": list(self.candidate_seats),
            "opponent_seats": list(self.opponent_seats),
            "candidate_faction": self.candidate_faction,
            "candidate_win": bool(self.candidate_win),
            "opponent_win": bool(self.opponent_win),
            "utterances": int(self.anti_cipher.utterance_count),
            "anti_cipher": self.anti_cipher.as_dict(),
            "candidate_outcomes": {
                seat: self.record.seat_outcomes[seat].model_dump()
                for seat in self.candidate_seats
                if seat in self.record.seat_outcomes
            },
            "opponent_outcomes": {
                seat: self.record.seat_outcomes[seat].model_dump()
                for seat in self.opponent_seats
                if seat in self.record.seat_outcomes
            },
            "seed": int(self.seed),
        }


@dataclass(frozen=True)
class DealEvaluationResult:
    """All rotations of one preset's deal."""

    deal_id: str
    preset: Mapping[str, Any]
    topology: GameTopology
    rotations: tuple[RotationGameRecord, ...]
    candidate: PopulationAggregate
    opponent: PopulationAggregate
    candidate_by_faction: Mapping[FactionId, PopulationAggregate]
    utility_delta: float
    anti_cipher: AntiCipherReport
    opponent_by_faction: Mapping[FactionId, PopulationAggregate] = field(
        default_factory=dict
    )
    preset_index: int = 0
    opponent_policy_id: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "deal_id": self.deal_id,
            "preset": dict(self.preset),
            "topology": self.topology.model_dump(),
            "rotations": [rotation.as_dict() for rotation in self.rotations],
            "candidate": self.candidate.as_dict(),
            "opponent": self.opponent.as_dict(),
            "candidate_by_faction": {
                str(faction): aggregate.as_dict()
                for faction, aggregate in self.candidate_by_faction.items()
            },
            "opponent_by_faction": {
                str(faction): aggregate.as_dict()
                for faction, aggregate in self.opponent_by_faction.items()
            },
            "utility_delta": float(self.utility_delta),
            "anti_cipher": self.anti_cipher.as_dict(),
            "preset_index": int(self.preset_index),
            "opponent_policy_id": str(self.opponent_policy_id),
        }


@dataclass(frozen=True)
class EvaluationSummary:
    """Aggregate evaluation over all deals in a cross-play or PSRO step."""

    candidate: PopulationAggregate
    opponent: PopulationAggregate
    candidate_by_faction: Mapping[FactionId, PopulationAggregate]
    mcnemar_p: float
    sign_flip_p: float
    utility_delta_ci: tuple[float, float, float]
    anti_cipher_passed: bool
    anti_cipher_score: float
    anti_cipher_violations: tuple[str, ...]
    anti_cipher_applicable: bool = False
    deals: tuple[DealEvaluationResult, ...] = ()
    opponent_by_faction: Mapping[FactionId, PopulationAggregate] = field(
        default_factory=dict
    )
    tokens_per_deal: float = 0.0
    wall_time_s_per_deal: float = 0.0

    @property
    def utility_delta(self) -> float:
        return float(self.utility_delta_ci[0])

    @property
    def efficiency_neg_log_tokens(self) -> float:
        return -math.log(max(1.0, float(self.tokens_per_deal)))

    def with_cost_metrics(
        self,
        *,
        tokens_per_deal: float,
        wall_time_s_per_deal: float,
    ) -> EvaluationSummary:
        return replace(
            self,
            tokens_per_deal=max(0.0, float(tokens_per_deal)),
            wall_time_s_per_deal=max(0.0, float(wall_time_s_per_deal)),
        )

    @classmethod
    def from_deals(cls, deals: Sequence[DealEvaluationResult]) -> EvaluationSummary:
        clean = tuple(deals)
        candidate = PopulationAggregate()
        opponent = PopulationAggregate()
        by_faction: dict[str, PopulationAggregate] = {}
        opponent_by_faction: dict[str, PopulationAggregate] = {}
        candidate_wins: list[float] = []
        opponent_wins: list[float] = []
        deltas: list[float] = []
        applicable_reports: list[AntiCipherReport] = []
        for deal in clean:
            candidate = candidate + deal.candidate
            opponent = opponent + deal.opponent
            for faction, aggregate in deal.candidate_by_faction.items():
                current = by_faction.get(str(faction))
                by_faction[str(faction)] = (
                    aggregate if current is None else current + aggregate
                )
            for faction, aggregate in deal.opponent_by_faction.items():
                current = opponent_by_faction.get(str(faction))
                opponent_by_faction[str(faction)] = (
                    aggregate if current is None else current + aggregate
                )
            deltas.append(float(deal.utility_delta))
            if deal.anti_cipher.applicable:
                applicable_reports.append(deal.anti_cipher)
            candidate_wins.append(
                float(sum(1 for rotation in deal.rotations if rotation.candidate_win))
            )
            opponent_wins.append(
                float(sum(1 for rotation in deal.rotations if rotation.opponent_win))
            )
        if applicable_reports:
            anti_passed = all(report.passed for report in applicable_reports)
            anti_score = sum(report.score for report in applicable_reports) / len(
                applicable_reports
            )
            violations = tuple(
                dict.fromkeys(
                    violation
                    for report in applicable_reports
                    for violation in report.violations
                )
            )
            anti_applicable = True
        else:
            anti_passed = True
            anti_score = 1.0
            violations = ()
            anti_applicable = False
        return cls(
            candidate=candidate,
            opponent=opponent,
            candidate_by_faction=by_faction,
            mcnemar_p=mcnemar_paired_p(candidate_wins, opponent_wins),
            sign_flip_p=paired_sign_flip_p(deltas),
            utility_delta_ci=paired_bootstrap_ci(deltas),
            anti_cipher_passed=anti_passed,
            anti_cipher_score=float(anti_score),
            anti_cipher_violations=violations,
            anti_cipher_applicable=anti_applicable,
            deals=clean,
            opponent_by_faction=opponent_by_faction,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate.as_dict(),
            "opponent": self.opponent.as_dict(),
            "candidate_by_faction": {
                str(faction): aggregate.as_dict()
                for faction, aggregate in self.candidate_by_faction.items()
            },
            "opponent_by_faction": {
                str(faction): aggregate.as_dict()
                for faction, aggregate in self.opponent_by_faction.items()
            },
            "mcnemar_p": float(self.mcnemar_p),
            "sign_flip_p": float(self.sign_flip_p),
            "utility_delta_ci": list(self.utility_delta_ci),
            "anti_cipher": {
                "passed": bool(self.anti_cipher_passed),
                "applicable": bool(self.anti_cipher_applicable),
                "score": float(self.anti_cipher_score),
                "violations": list(self.anti_cipher_violations),
            },
            "tokens_per_deal": float(self.tokens_per_deal),
            "wall_time_s_per_deal": float(self.wall_time_s_per_deal),
            "efficiency_neg_log_tokens": float(self.efficiency_neg_log_tokens),
            "deals": [deal.as_dict() for deal in self.deals],
        }


def _combine_anti_cipher(reports: Sequence[AntiCipherReport]) -> AntiCipherReport:
    applicable = [report for report in reports if report.applicable]
    if not applicable:
        return AntiCipherReport(
            passed=True, applicable=False, score=1.0, violations=()
        )
    violations = tuple(
        dict.fromkeys(
            violation for report in applicable for violation in report.violations
        )
    )
    return AntiCipherReport(
        passed=all(report.passed for report in applicable),
        applicable=True,
        score=sum(report.score for report in applicable) / len(applicable),
        violations=violations,
        utterance_count=sum(report.utterance_count for report in applicable),
        token_count=sum(report.token_count for report in applicable),
        metadata={"reports": len(applicable)},
    )


class DuplicateMatchRunner:
    """Runs one preset through all rotations and aggregates clean outcomes."""

    def __init__(
        self,
        *,
        env_factory: Callable[[Mapping[str, Any], int], EpisodeEnv],
        participant_builder: ParticipantBuilder,
        rotation_design: RotationDesign | None = None,
        anti_cipher_gate: FrozenListenerGate | None = None,
        counter_provider: CounterProvider | None = None,
        base_seed: int = 0,
        max_stages: int = 2_000,
        max_parallel_actors: int = 1,
    ) -> None:
        self.env_factory = env_factory
        self.participant_builder = participant_builder
        self.rotation_design = rotation_design
        self.anti_cipher_gate = anti_cipher_gate or FrozenListenerGate()
        self.counter_provider = counter_provider
        self.base_seed = int(base_seed)
        self.max_stages = int(max_stages)
        self.max_parallel_actors = max(1, int(max_parallel_actors))

    def deal_seed(self, deal_index: int) -> int:
        return self.base_seed * 100_003 + int(deal_index) * 997

    def _merge_agent_counters(
        self,
        outcomes: Mapping[str, SeatOutcome],
        agents: Mapping[str, EpistemicParticipant],
    ) -> dict[str, SeatOutcome]:
        merged = dict(outcomes)
        if self.counter_provider is None:
            return merged
        for seat, agent in agents.items():
            extra = self.counter_provider(agent)
            if not extra:
                continue
            outcome = merged.get(str(seat))
            if outcome is None:
                continue
            counters = dict(outcome.counters)
            for key, value in extra.items():
                if key in counters:
                    continue
                try:
                    counters[str(key)] = int(value)
                except (TypeError, ValueError):
                    continue
            merged[str(seat)] = outcome.model_copy(update={"counters": counters})
        return merged

    def run_deal(
        self,
        preset: Mapping[str, Any],
        *,
        deal_id: str,
        deal_index: int,
        candidate_policy_id: str = "candidate",
        opponent_policy_id: str = "opponent",
    ) -> DealEvaluationResult:
        seed = self.deal_seed(deal_index)
        probe_env = self.env_factory(preset, seed)
        topology = probe_env.topology()
        design = self.rotation_design or auto_rotation_design(topology)
        rotations = design.rotations(
            topology,
            candidate_policy_id=str(candidate_policy_id),
            opponent_policy_id=str(opponent_policy_id),
        )
        records: list[RotationGameRecord] = []
        candidate_by_faction: dict[str, PopulationAggregate] = {}
        opponent_by_faction: dict[str, PopulationAggregate] = {}
        for rotation_index, assignments in enumerate(rotations):
            rotation_seed = seed + rotation_index * 7919
            env = self.env_factory(preset, rotation_seed)
            participants = tuple(env.participants())
            assignment_seats = tuple(assignment.seat_id for assignment in assignments)
            if set(participants) != set(assignment_seats):
                raise ValueError(
                    "rotation assignments do not match environment participants: "
                    f"{sorted(assignment_seats)} != {sorted(participants)}"
                )
            agents = {
                assignment.seat_id: self.participant_builder(
                    env, assignment, rotation_seed
                )
                for assignment in assignments
            }
            record = drive_match(
                env,
                agents,
                max_stages=self.max_stages,
                max_parallel_actors=self.max_parallel_actors,
            )
            merged_outcomes = self._merge_agent_counters(
                record.seat_outcomes, agents
            )
            record = replace(record, seat_outcomes=merged_outcomes)
            candidate_seats = rotation_candidate_seats(assignments)
            opponent_seats = rotation_opponent_seats(assignments)
            public_texts = tuple(
                text
                for seat in candidate_seats
                for text in record.public_utterances_by_seat.get(seat, ())
            )
            if record.group_utterances_by_seat:
                group_texts = tuple(
                    text
                    for seat in candidate_seats
                    for text in record.group_utterances_by_seat.get(seat, ())
                )
            else:
                public_set_by_seat = {
                    seat: set(record.public_utterances_by_seat.get(seat, ()))
                    for seat in candidate_seats
                }
                group_texts = tuple(
                    text
                    for seat in candidate_seats
                    for text in record.utterances_by_seat.get(seat, ())
                    if text not in public_set_by_seat[seat]
                )
            cand_speeches = sum(
                int(merged_outcomes[seat].counters.get("speeches", 0))
                for seat in candidate_seats
                if seat in merged_outcomes
            )
            cand_fallbacks = sum(
                int(merged_outcomes[seat].counters.get("speech_fallbacks", 0))
                for seat in candidate_seats
                if seat in merged_outcomes
            )
            fallback_rate: float | None = (
                cand_fallbacks / float(cand_speeches) if cand_speeches > 0 else None
            )
            mandatory_stages = sum(
                int(record.mandatory_comm_stages_by_seat.get(seat, 0))
                for seat in candidate_seats
            )
            anti_cipher = self.anti_cipher_gate.evaluate_utterances(
                public_texts,
                group_texts=group_texts,
                communication_stages_seen=mandatory_stages,
                speech_fallback_rate=fallback_rate,
            )
            cand_outcomes = [
                merged_outcomes[seat]
                for seat in candidate_seats
                if seat in merged_outcomes
            ]
            opp_outcomes = [
                merged_outcomes[seat]
                for seat in opponent_seats
                if seat in merged_outcomes
            ]
            # Normalize N-faction win comparison by seat mean so 3p/4p games do
            # not inflate opponent_win via any(N-1 seats won).
            cand_win_rate = (
                sum(float(o.wins > 0) for o in cand_outcomes) / float(len(cand_outcomes))
                if cand_outcomes
                else 0.0
            )
            opp_win_rate = (
                sum(float(o.wins > 0) for o in opp_outcomes) / float(len(opp_outcomes))
                if opp_outcomes
                else 0.0
            )
            candidate_win = cand_win_rate > opp_win_rate
            opponent_win = opp_win_rate > cand_win_rate
            faction = rotation_candidate_faction(assignments)
            rotation_record = RotationGameRecord(
                rotation_index=rotation_index,
                assignments=assignments,
                record=record,
                candidate_seats=candidate_seats,
                opponent_seats=opponent_seats,
                candidate_faction=faction,
                candidate_win=bool(candidate_win),
                opponent_win=bool(opponent_win),
                anti_cipher=anti_cipher,
                seed=rotation_seed,
            )
            records.append(rotation_record)
            candidate_factions = {
                topology.faction_of(seat)
                for seat in candidate_seats
                if seat in merged_outcomes
            }
            for cand_faction in sorted(candidate_factions):
                aggregate = PopulationAggregate.from_outcomes(
                    [
                        merged_outcomes[seat]
                        for seat in candidate_seats
                        if seat in merged_outcomes
                        and topology.faction_of(seat) == cand_faction
                    ]
                )
                current = candidate_by_faction.get(cand_faction)
                candidate_by_faction[cand_faction] = (
                    aggregate if current is None else current + aggregate
                )
            if len(candidate_factions) <= 1:
                opponent_aggregate = PopulationAggregate.from_outcomes(
                    [
                        merged_outcomes[seat]
                        for seat in opponent_seats
                        if seat in merged_outcomes
                    ]
                )
                current_opponent = opponent_by_faction.get(faction)
                opponent_by_faction[faction] = (
                    opponent_aggregate
                    if current_opponent is None
                    else current_opponent + opponent_aggregate
                )
            else:
                opponent_factions = {
                    topology.faction_of(seat)
                    for seat in opponent_seats
                    if seat in merged_outcomes
                }
                for opp_faction in sorted(opponent_factions):
                    opponent_aggregate = PopulationAggregate.from_outcomes(
                        [
                            merged_outcomes[seat]
                            for seat in opponent_seats
                            if seat in merged_outcomes
                            and topology.faction_of(seat) == opp_faction
                        ]
                    )
                    current_opponent = opponent_by_faction.get(opp_faction)
                    opponent_by_faction[opp_faction] = (
                        opponent_aggregate
                        if current_opponent is None
                        else current_opponent + opponent_aggregate
                    )

        candidate_outcomes: list[SeatOutcome] = []
        opponent_outcomes: list[SeatOutcome] = []
        for rotation_record in records:
            for seat in rotation_record.candidate_seats:
                if seat in rotation_record.record.seat_outcomes:
                    candidate_outcomes.append(
                        rotation_record.record.seat_outcomes[seat]
                    )
            for seat in rotation_record.opponent_seats:
                if seat in rotation_record.record.seat_outcomes:
                    opponent_outcomes.append(
                        rotation_record.record.seat_outcomes[seat]
                    )
        candidate = PopulationAggregate.from_outcomes(candidate_outcomes)
        opponent = PopulationAggregate.from_outcomes(opponent_outcomes)
        return DealEvaluationResult(
            deal_id=str(deal_id),
            preset=dict(preset),
            topology=topology,
            rotations=tuple(records),
            candidate=candidate,
            opponent=opponent,
            candidate_by_faction=candidate_by_faction,
            opponent_by_faction=opponent_by_faction,
            utility_delta=(
                candidate.mean_normalized_utility - opponent.mean_normalized_utility
            ),
            anti_cipher=_combine_anti_cipher(
                [rotation_record.anti_cipher for rotation_record in records]
            ),
            preset_index=int(deal_index),
            opponent_policy_id=str(opponent_policy_id),
        )

    def run(
        self,
        presets: Sequence[Mapping[str, Any]],
        *,
        candidate_policy_id: str = "candidate",
        opponent_policy_id: str = "opponent",
    ) -> EvaluationSummary:
        deals: list[DealEvaluationResult] = []
        for deal_index, preset in enumerate(presets):
            deals.append(
                self.run_deal(
                    preset,
                    deal_id=f"deal_{deal_index:04d}",
                    deal_index=deal_index,
                    candidate_policy_id=candidate_policy_id,
                    opponent_policy_id=opponent_policy_id,
                )
            )
        return EvaluationSummary.from_deals(deals)


__all__ = [
    "CounterProvider",
    "DealEvaluationResult",
    "DuplicateMatchRunner",
    "EvaluationSummary",
    "ParticipantBuilder",
    "PopulationAggregate",
    "RotationGameRecord",
]
