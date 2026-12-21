"""Paired duplicate-deal runner with strictly seat-scoped attribution.

Every preset is played twice: the candidate controls one faction in the first
game and the complementary faction in the second.  Metrics and failure counters
are attributed only from seat records whose owner was the candidate in that
game.  Opponent blunders are retained in a separate aggregate for audit and
never leak into candidate counters.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from counterarc.core.env_protocol import AgentParticipant, MultiAgentEnvPlugin
from counterarc.core.match import MatchRecord, drive_match
from counterarc.core.types import SeatMatchMetrics

from .anti_cipher import FrozenListenerGate


def two_sided_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from the two discordant cell counts."""
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be non-negative")
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    tail = min(int(b), int(c))
    probability = sum(math.comb(n, k) for k in range(tail + 1)) / (2**n)
    return float(min(1.0, 2.0 * probability))


def mcnemar_paired_p(wins_a: Sequence[bool], wins_b: Sequence[bool]) -> float:
    """Compares paired binary outcomes in two conditions."""
    if len(wins_a) != len(wins_b):
        raise ValueError("paired outcome sequences must have the same length")
    b = sum(1 for left, right in zip(wins_a, wins_b, strict=True) if left and not right)
    c = sum(1 for left, right in zip(wins_a, wins_b, strict=True) if right and not left)
    return two_sided_mcnemar_p(b, c)


@dataclass(frozen=True)
class SeatAggregate:
    """Sum of strictly seat-scoped metrics across one set of controlled seats."""

    games: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    counters: Mapping[str, int] = field(default_factory=dict)
    sums: Mapping[str, float] = field(default_factory=dict)
    brier_count: int = 0
    brier_sum: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "counters", {str(k): int(v) for k, v in dict(self.counters).items()})
        object.__setattr__(self, "sums", {str(k): float(v) for k, v in dict(self.sums).items()})

    @property
    def win_rate(self) -> float:
        return self.wins / (self.wins + self.losses) if (self.wins + self.losses) else 0.0

    @property
    def double_fail_quests(self) -> int:
        return int(self.counters.get("double_fail_quests", 0))

    @property
    def self_excluding_proposals(self) -> int:
        return int(self.counters.get("self_excluding_proposals", 0))

    @property
    def speech_action_contradictions(self) -> int:
        return int(self.counters.get("speech_action_contradictions", 0))

    @property
    def verification_sanitizations(self) -> int:
        return int(self.counters.get("verification_sanitizations", 0))

    @property
    def brier_score(self) -> float | None:
        return self.brier_sum / self.brier_count if self.brier_count else None

    @property
    def side_brier_score(self) -> float | None:
        side_count = int(self.counters.get("side_brier_count", 0))
        if side_count > 0:
            return float(self.sums.get("side_brier_sum", 0.0)) / side_count
        return self.brier_score

    @property
    def brier_role_calibration(self) -> float | None:
        score = self.brier_score
        return None if score is None else max(0.0, min(1.0, 1.0 - score))

    @property
    def terminal_identification_accuracy(self) -> float | None:
        hits = int(self.counters.get("terminal_identification_hits", 0))
        total = int(self.counters.get("terminal_identifications", 0))
        return hits / total if total else None

    @property
    def assassin_top1_accuracy(self) -> float | None:
        """Alias kept for the benchmark's terminal-identification metric."""
        return self.terminal_identification_accuracy

    def as_dict(self) -> dict[str, Any]:
        return {
            "games": self.games,
            "wins": self.wins,
            "losses": self.losses,
            "draws": self.draws,
            "win_rate": self.win_rate,
            "counters": dict(self.counters),
            "sums": dict(self.sums),
            "brier_score": self.brier_score,
            "side_brier_score": self.side_brier_score,
            "brier_role_calibration": self.brier_role_calibration,
            "assassin_top1_accuracy": self.assassin_top1_accuracy,
            "double_fail_quests": self.double_fail_quests,
            "self_excluding_proposals": self.self_excluding_proposals,
            "speech_action_contradictions": self.speech_action_contradictions,
            "verification_sanitizations": self.verification_sanitizations,
        }

    def __add__(self, other: SeatAggregate) -> SeatAggregate:
        counters = dict(self.counters)
        for key, value in other.counters.items():
            counters[key] = counters.get(key, 0) + int(value)
        sums = dict(self.sums)
        for key, sum_value in other.sums.items():
            sums[key] = sums.get(key, 0.0) + float(sum_value)
        return SeatAggregate(
            games=self.games + other.games,
            wins=self.wins + other.wins,
            losses=self.losses + other.losses,
            draws=self.draws + other.draws,
            counters=counters,
            sums=sums,
            brier_count=self.brier_count + other.brier_count,
            brier_sum=self.brier_sum + other.brier_sum,
        )


@dataclass(frozen=True)
class PairedMatchResult:
    preset: Mapping[str, Any]
    first_candidate_side: str
    second_candidate_side: str
    first_game: MatchRecord
    second_game: MatchRecord
    candidate_seats_first: tuple[str, ...]
    candidate_seats_second: tuple[str, ...]
    candidate_first_win: bool
    candidate_second_win: bool
    candidate: SeatAggregate
    opponent: SeatAggregate
    anti_cipher_passed: bool = True
    anti_cipher_score: float = 1.0
    anti_cipher_violations: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    side_order: tuple[str, ...] = ()
    games: tuple[MatchRecord, ...] = ()
    candidate_seats_by_side: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    candidate_wins_by_side: Mapping[str, bool] = field(default_factory=dict)
    candidate_by_side: Mapping[str, SeatAggregate] = field(default_factory=dict)

    @property
    def candidate_good_win(self) -> bool:
        return self.candidate_first_win if self.first_candidate_side == "good" else self.candidate_second_win

    @property
    def candidate_evil_win(self) -> bool:
        return self.candidate_first_win if self.first_candidate_side == "evil" else self.candidate_second_win

    def candidate_world_entries(self) -> tuple[tuple[str, str, Any], ...]:
        """Returns ``(label, focal_id, world)`` for every candidate seat world."""
        entries: list[tuple[str, str, Any]] = []
        if len(self.games) > 2 and len(self.games) == len(self.side_order):
            for idx, (side, record) in enumerate(
                zip(self.side_order, self.games, strict=True)
            ):
                seats = self.candidate_seats_by_side.get(side, ())
                for seat in seats:
                    world = record.worlds.get(str(seat))
                    if world is not None:
                        entries.append((f"rot{idx}_{seat}", str(seat), world))
            return tuple(entries)
        for label, record, seats in (
            ("first", self.first_game, self.candidate_seats_first),
            ("second", self.second_game, self.candidate_seats_second),
        ):
            for seat in seats:
                world = record.worlds.get(str(seat))
                if world is not None:
                    entries.append((f"{label}_{seat}", str(seat), world))
        return tuple(entries)

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "preset": dict(self.preset),
            "first_candidate_side": self.first_candidate_side,
            "second_candidate_side": self.second_candidate_side,
            "candidate_seats_first": list(self.candidate_seats_first),
            "candidate_seats_second": list(self.candidate_seats_second),
            "candidate_first_win": self.candidate_first_win,
            "candidate_second_win": self.candidate_second_win,
            "candidate": self.candidate.as_dict(),
            "opponent": self.opponent.as_dict(),
            "anti_cipher_passed": self.anti_cipher_passed,
            "anti_cipher_score": self.anti_cipher_score,
            "anti_cipher_violations": list(self.anti_cipher_violations),
        }
        if len(self.side_order) > 2:
            payload["side_order"] = list(self.side_order)
            payload["candidate_wins_by_side"] = dict(self.candidate_wins_by_side)
            payload["candidate_by_side"] = {
                side: agg.as_dict() for side, agg in self.candidate_by_side.items()
            }
        return payload


@dataclass(frozen=True)
class DuplicateRunResult:
    paired: tuple[PairedMatchResult, ...]
    candidate: SeatAggregate
    opponent: SeatAggregate
    candidate_good: SeatAggregate
    candidate_evil: SeatAggregate
    mcnemar_p: float
    anti_cipher_passed: bool
    anti_cipher_score: float
    anti_cipher_violations: tuple[str, ...] = ()
    candidate_by_side: Mapping[str, SeatAggregate] = field(default_factory=dict)

    @property
    def candidate_wins(self) -> int:
        return self.candidate.wins

    @property
    def pairs(self) -> tuple[PairedMatchResult, ...]:
        return self.paired

    def summary(self) -> dict[str, Any]:
        return self.as_dict()

    @property
    def candidate_win_rate(self) -> float:
        return self.candidate.win_rate

    def as_dict(self) -> dict[str, Any]:
        total_games = sum(
            len(pair.games) if pair.games else 2 for pair in self.paired
        )
        payload: dict[str, Any] = {
            "games": total_games,
            "candidate": self.candidate.as_dict(),
            "opponent": self.opponent.as_dict(),
            "candidate_good": self.candidate_good.as_dict(),
            "candidate_evil": self.candidate_evil.as_dict(),
            "mcnemar_p": self.mcnemar_p,
            "anti_cipher_passed": self.anti_cipher_passed,
            "anti_cipher_score": self.anti_cipher_score,
            "pairs": [pair.as_dict() for pair in self.paired],
        }
        if self.candidate_by_side:
            payload["candidate_by_side"] = {
                side: agg.as_dict() for side, agg in self.candidate_by_side.items()
            }
        return payload


def _factory_arity(factory: Callable[..., Any]) -> int:
    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError):
        return 4
    positional = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if any(
        parameter.kind == inspect.Parameter.VAR_POSITIONAL
        for parameter in signature.parameters.values()
    ):
        return 4
    return len(positional)


def _build_agent(
    factory: Callable[..., AgentParticipant],
    plugin: MultiAgentEnvPlugin,
    seat: str,
    role: str,
    side: str,
) -> AgentParticipant:
    arity = _factory_arity(factory)
    if arity >= 4:
        return factory(plugin, seat, role, side)
    if arity == 3:
        return factory(plugin, seat, side)
    if arity == 2:
        return factory(plugin, seat)
    return factory(plugin)


def _merge_agent_counters(
    record: MatchRecord,
    agents: Mapping[str, AgentParticipant],
) -> dict[str, SeatMatchMetrics]:
    merged = dict(record.seat_metrics)
    for seat, agent in agents.items():
        raw = getattr(agent, "counters", None)
        if not isinstance(raw, Mapping) or not raw:
            continue
        metric = merged.get(str(seat))
        if metric is None:
            continue
        counters = dict(metric.counters)
        for key, value in raw.items():
            try:
                increment = int(value)
            except (TypeError, ValueError):
                continue
            # Plugin counters are authoritative if the same key is present.
            if key not in counters:
                counters[str(key)] = increment
        merged[str(seat)] = metric.model_copy(update={"counters": counters})
    return merged


def _aggregate_metrics(
    metrics: Sequence[SeatMatchMetrics],
    *,
    matches: int = 0,
    wins: int = 0,
    losses: int = 0,
    draws: int = 0,
) -> SeatAggregate:
    counters: dict[str, int] = {}
    sums: dict[str, float] = {}
    for metric in metrics:
        for key, value in metric.counters.items():
            counters[key] = counters.get(key, 0) + int(value)
        for key, sum_value in metric.sums.items():
            sums[key] = sums.get(key, 0.0) + float(sum_value)
    return SeatAggregate(
        games=int(matches),
        wins=int(wins),
        losses=int(losses),
        draws=int(draws),
        counters=counters,
        sums=sums,
        brier_count=sum(metric.brier_count for metric in metrics),
        brier_sum=sum(metric.brier_sum for metric in metrics),
    )


class DuplicateMatchRunner:
    """Runs duplicate deals against an opponent factory with seat scoping."""

    def __init__(
        self,
        env_factory: Callable[[Mapping[str, Any]], MultiAgentEnvPlugin],
        agent_factory: Callable[..., AgentParticipant],
        *,
        anti_cipher_gate: FrozenListenerGate | None = None,
        max_stages: int = 2_000,
        seat_factions: Mapping[str, str] | None = None,
    ) -> None:
        self.env_factory = env_factory
        self.agent_factory = agent_factory
        self.anti_cipher_gate = anti_cipher_gate or FrozenListenerGate()
        self.max_stages = int(max_stages)
        self._seat_factions = dict(seat_factions) if seat_factions is not None else None

    # -- Helpers --------------------------------------------------------
    def _factions(self, plugin: MultiAgentEnvPlugin) -> dict[str, str]:
        if self._seat_factions is not None:
            return dict(self._seat_factions)
        raw = getattr(plugin, "seat_factions", None)
        if callable(raw):
            raw = raw()
        if not isinstance(raw, Mapping):
            raise ValueError(
                "the environment plugin must expose seat_factions() or the runner must "
                "receive an explicit seat_factions mapping"
            )
        return {str(seat): str(side) for seat, side in raw.items()}

    def _all_sides_order(
        self,
        plugin: MultiAgentEnvPlugin,
        factions: Mapping[str, str],
    ) -> tuple[str, ...]:
        seen: list[str] = []
        for seat in plugin.participants():
            side = str(factions[seat])
            if side not in seen:
                seen.append(side)
        if len(seen) < 2:
            unique = sorted({str(side) for side in factions.values()})
            if len(unique) < 2:
                raise ValueError("duplicate deals require at least two seat factions")
            seen = unique
        if len(seen) == 2 and {"good", "evil"} == set(seen):
            return ("good", "evil")
        return tuple(seen)

    def _side_order(self, factions: Mapping[str, str]) -> tuple[str, str]:
        unique = sorted({str(side) for side in factions.values()})
        if len(unique) < 2:
            raise ValueError("duplicate deals require at least two seat factions")
        if {"good", "evil"}.issubset(set(unique)):
            ordered = ("good", "evil")
        else:
            ordered = (unique[0], unique[1])
        return ordered

    def _play_one(
        self,
        preset: Mapping[str, Any],
        *,
        candidate_side: str,
    ) -> tuple[MatchRecord, tuple[str, ...], tuple[str, ...], bool, dict[str, SeatMatchMetrics]]:
        plugin = self.env_factory(preset)
        factions = self._factions(plugin)
        candidate_seats = tuple(
            seat for seat in plugin.participants() if factions.get(seat) == candidate_side
        )
        agents: dict[str, AgentParticipant] = {}
        for seat in plugin.participants():
            side = factions[seat]
            role = "candidate" if side == candidate_side else "opponent"
            agents[str(seat)] = _build_agent(self.agent_factory, plugin, str(seat), role, side)
        record = drive_match(plugin, agents, max_stages=self.max_stages)
        metrics = _merge_agent_counters(record, agents)
        record = MatchRecord(
            seat_metrics=metrics,
            stage_count=record.stage_count,
            steps_completed=record.steps_completed,
            transcript=record.transcript,
            public_events=record.public_events,
            speech_by_seat=record.speech_by_seat,
            winner_side=record.winner_side,
            termination_reason=record.termination_reason,
            worlds=record.worlds,
        )
        opponent_seats = tuple(
            seat for seat in plugin.participants() if seat not in set(candidate_seats)
        )
        candidate_won = self._candidate_won(record, candidate_side, candidate_seats)
        return record, candidate_seats, opponent_seats, candidate_won, metrics

    @staticmethod
    def _candidate_won(
        record: MatchRecord,
        candidate_side: str,
        candidate_seats: Sequence[str],
    ) -> bool:
        if record.winner_side is not None:
            return record.winner_side == candidate_side
        candidate_metrics = [
            record.seat_metrics[seat]
            for seat in candidate_seats
            if seat in record.seat_metrics
        ]
        wins = sum(metric.wins for metric in candidate_metrics)
        losses = sum(metric.losses for metric in candidate_metrics)
        return wins > losses

    # -- Public execution ----------------------------------------------
    def _run_multiparty_rotation(
        self,
        preset: Mapping[str, Any],
        sides: tuple[str, ...],
    ) -> PairedMatchResult:
        """Runs 1-vs-(N-1) focal-seat duplicate rotation across all ``N`` sides."""
        records: list[MatchRecord] = []
        seats_by_side: dict[str, tuple[str, ...]] = {}
        wins_by_side: dict[str, bool] = {}
        cand_by_side: dict[str, SeatAggregate] = {}
        candidate_aggregate = SeatAggregate()
        opponent_aggregate = SeatAggregate()
        candidate_utterances: list[str] = []

        for side in sides:
            record, cand_seats, _opp_seats, cand_win, _ = self._play_one(
                preset, candidate_side=side
            )
            records.append(record)
            seats_by_side[side] = cand_seats
            wins_by_side[side] = cand_win
            cand_metrics = [
                record.seat_metrics[seat]
                for seat in cand_seats
                if seat in record.seat_metrics
            ]
            draw = (
                not cand_win
                and record.winner_side is None
                and bool(cand_metrics)
                and sum(m.wins for m in cand_metrics) == 0
                and sum(m.losses for m in cand_metrics) == 0
                and sum(m.draws for m in cand_metrics) > 0
            )
            side_agg = _aggregate_metrics(
                cand_metrics,
                matches=1,
                wins=1 if cand_win else 0,
                losses=0 if (cand_win or draw) else 1,
                draws=1 if draw else 0,
            )
            cand_by_side[side] = side_agg
            candidate_aggregate = candidate_aggregate + side_agg
            opp_agg = _aggregate_metrics(
                [
                    metric
                    for seat, metric in record.seat_metrics.items()
                    if seat not in set(cand_seats)
                ],
                matches=1,
                wins=0 if (cand_win or draw) else 1,
                losses=1 if cand_win else 0,
                draws=1 if draw else 0,
            )
            opponent_aggregate = opponent_aggregate + opp_agg
            if record.speech_by_seat:
                for seat in cand_seats:
                    candidate_utterances.extend(
                        record.speech_by_seat.get(str(seat), ())
                    )
            else:
                candidate_utterances.extend(record.transcript)

        anti_report = self.anti_cipher_gate.evaluate_utterances(candidate_utterances)
        return PairedMatchResult(
            preset=dict(preset),
            first_candidate_side=sides[0],
            second_candidate_side=sides[1],
            first_game=records[0],
            second_game=records[1],
            candidate_seats_first=seats_by_side[sides[0]],
            candidate_seats_second=seats_by_side[sides[1]],
            candidate_first_win=wins_by_side[sides[0]],
            candidate_second_win=wins_by_side[sides[1]],
            candidate=candidate_aggregate,
            opponent=opponent_aggregate,
            anti_cipher_passed=anti_report.passed,
            anti_cipher_score=anti_report.score,
            anti_cipher_violations=anti_report.violations,
            side_order=sides,
            games=tuple(records),
            candidate_seats_by_side=seats_by_side,
            candidate_wins_by_side=wins_by_side,
            candidate_by_side=cand_by_side,
        )

    def run_paired(
        self,
        preset: Mapping[str, Any],
        *,
        candidate_side: str | None = None,
    ) -> PairedMatchResult:
        probe = self.env_factory(preset)
        factions = self._factions(probe)
        all_sides = self._all_sides_order(probe, factions)
        if len(all_sides) > 2 and candidate_side is None:
            return self._run_multiparty_rotation(preset, all_sides)
        first_side, second_side = self._side_order(factions)
        if candidate_side is not None:
            requested = str(candidate_side)
            if requested not in set(all_sides):
                raise ValueError(f"unknown candidate side {requested!r}")
            if len(all_sides) > 2:
                reordered = (requested, *(s for s in all_sides if s != requested))
                return self._run_multiparty_rotation(preset, reordered)
            if requested != first_side:
                first_side, second_side = second_side, first_side

        first_record, first_seats, _first_opp, first_win, _ = self._play_one(
            preset, candidate_side=first_side
        )
        second_record, second_seats, _second_opp, second_win, _ = self._play_one(
            preset, candidate_side=second_side
        )
        first_candidate_aggregate = _aggregate_metrics(
            [
                first_record.seat_metrics[seat]
                for seat in first_seats
                if seat in first_record.seat_metrics
            ],
            matches=1,
            wins=1 if first_win else 0,
            losses=0 if first_win else 1,
        )
        second_candidate_aggregate = _aggregate_metrics(
            [
                second_record.seat_metrics[seat]
                for seat in second_seats
                if seat in second_record.seat_metrics
            ],
            matches=1,
            wins=1 if second_win else 0,
            losses=0 if second_win else 1,
        )
        candidate_aggregate = first_candidate_aggregate + second_candidate_aggregate
        first_opponent_aggregate = _aggregate_metrics(
            [
                metric
                for seat, metric in first_record.seat_metrics.items()
                if seat not in set(first_seats)
            ],
            matches=1,
            wins=0 if first_win else 1,
            losses=1 if first_win else 0,
        )
        second_opponent_aggregate = _aggregate_metrics(
            [
                metric
                for seat, metric in second_record.seat_metrics.items()
                if seat not in set(second_seats)
            ],
            matches=1,
            wins=0 if second_win else 1,
            losses=1 if second_win else 0,
        )
        opponent_aggregate = first_opponent_aggregate + second_opponent_aggregate
        candidate_utterances: list[str] = []
        for record, seats in (
            (first_record, first_seats),
            (second_record, second_seats),
        ):
            if record.speech_by_seat:
                for seat in seats:
                    candidate_utterances.extend(record.speech_by_seat.get(str(seat), ()))
            else:
                candidate_utterances.extend(record.transcript)
        anti_report = self.anti_cipher_gate.evaluate_utterances(candidate_utterances)
        return PairedMatchResult(
            preset=dict(preset),
            first_candidate_side=first_side,
            second_candidate_side=second_side,
            first_game=first_record,
            second_game=second_record,
            candidate_seats_first=first_seats,
            candidate_seats_second=second_seats,
            candidate_first_win=first_win,
            candidate_second_win=second_win,
            candidate=candidate_aggregate,
            opponent=opponent_aggregate,
            anti_cipher_passed=anti_report.passed,
            anti_cipher_score=anti_report.score,
            anti_cipher_violations=anti_report.violations,
        )

    def run(self, presets: Sequence[Mapping[str, Any]]) -> DuplicateRunResult:
        pairs = tuple(self.run_paired(preset) for preset in presets)
        candidate = SeatAggregate()
        opponent = SeatAggregate()
        candidate_good = SeatAggregate()
        candidate_evil = SeatAggregate()
        by_side_totals: dict[str, SeatAggregate] = {}
        anti_scores: list[float] = []
        anti_violations: list[str] = []
        candidate_sweeps = 0
        opponent_sweeps = 0
        for pair in pairs:
            candidate = candidate + pair.candidate
            opponent = opponent + pair.opponent
            anti_scores.append(pair.anti_cipher_score)
            anti_violations.extend(pair.anti_cipher_violations)
            if len(pair.side_order) > 2 and pair.candidate_by_side:
                midpoint = max(1, len(pair.side_order) // 2)
                for idx, side in enumerate(pair.side_order):
                    side_agg = pair.candidate_by_side.get(side, SeatAggregate())
                    by_side_totals[side] = (
                        by_side_totals.get(side, SeatAggregate()) + side_agg
                    )
                    if idx < midpoint:
                        candidate_good = candidate_good + side_agg
                    else:
                        candidate_evil = candidate_evil + side_agg
                wins_count = sum(
                    1 for side in pair.side_order if pair.candidate_wins_by_side.get(side, False)
                )
                losses_count = len(pair.side_order) - wins_count
                if wins_count > losses_count:
                    candidate_sweeps += 1
                elif losses_count > wins_count:
                    opponent_sweeps += 1
            else:
                candidate_good = candidate_good + self._side_slice(pair, "good")
                candidate_evil = candidate_evil + self._side_slice(pair, "evil")
                if pair.candidate_good_win and pair.candidate_evil_win:
                    candidate_sweeps += 1
                elif (not pair.candidate_good_win) and (not pair.candidate_evil_win):
                    opponent_sweeps += 1
        return DuplicateRunResult(
            paired=pairs,
            candidate=candidate,
            opponent=opponent,
            candidate_good=candidate_good,
            candidate_evil=candidate_evil,
            mcnemar_p=two_sided_mcnemar_p(candidate_sweeps, opponent_sweeps),
            anti_cipher_passed=all(pair.anti_cipher_passed for pair in pairs),
            anti_cipher_score=sum(anti_scores) / len(anti_scores) if anti_scores else 0.0,
            anti_cipher_violations=tuple(dict.fromkeys(anti_violations)),
            candidate_by_side=by_side_totals,
        )

    @staticmethod
    def _side_slice(pair: PairedMatchResult, side: str) -> SeatAggregate:
        if side == pair.first_candidate_side:
            record, seats = pair.first_game, pair.candidate_seats_first
            won = pair.candidate_first_win
        else:
            record, seats = pair.second_game, pair.candidate_seats_second
            won = pair.candidate_second_win
        return _aggregate_metrics(
            [record.seat_metrics[seat] for seat in seats if seat in record.seat_metrics],
            matches=1,
            wins=1 if won else 0,
            losses=0 if won else 1,
        )


__all__ = [
    "DuplicateMatchRunner",
    "DuplicateRunResult",
    "PairedMatchResult",
    "SeatAggregate",
    "mcnemar_paired_p",
    "two_sided_mcnemar_p",
]
