from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from counterarc.core.env_protocol import MultiAgentEnvPlugin
from counterarc.core.types import (
    ActionCandidate,
    ObservationEvent,
    SeatMatchMetrics,
    StageSpec,
    TurnDecision,
)
from counterarc.league.anti_cipher import FrozenListenerGate
from counterarc.league.exploiter import ExploitabilityEvaluator
from counterarc.league.psro import PSROLeague, solve_zero_sum_matrix
from counterarc.league.runner import (
    DuplicateMatchRunner,
    mcnemar_paired_p,
    two_sided_mcnemar_p,
)
from counterarc.runtime.genome import GEN0_GENOME, HarnessGenome


class _DuelPlugin:
    name = "duel"

    def __init__(self, preset: Mapping[str, Any] | None = None) -> None:
        _ = preset
        self.seat_ids = ("seat_0", "seat_1", "seat_2", "seat_3")
        self._factions = {
            "seat_0": "good",
            "seat_1": "good",
            "seat_2": "evil",
            "seat_3": "evil",
        }
        self._stage: StageSpec | None = StageSpec(
            stage_id="act",
            kind="simultaneous",
            actor_ids=self.seat_ids,
            action_ids=("pass", "fail"),
        )
        self._done = False
        self._metrics: dict[str, SeatMatchMetrics] = {}

    def reset(self, *, seed: int | None = None) -> None:
        _ = seed
        self._done = False
        self._metrics = {}

    def current_stage(self) -> StageSpec | None:
        return None if self._done else self._stage

    def participants(self) -> tuple[str, ...]:
        return self.seat_ids

    def legal_actions(self, actor_id: str, stage: StageSpec) -> tuple[ActionCandidate, ...]:
        _ = stage
        return (
            ActionCandidate(action_id="pass", actor_id=actor_id),
            ActionCandidate(action_id="fail", actor_id=actor_id),
        )

    def apply(self, decisions: Sequence[TurnDecision]) -> tuple[ObservationEvent, ...]:
        self._done = True
        for decision in decisions:
            fail = decision.action_id == "fail"
            side = self._factions[decision.actor_id]
            self._metrics[decision.actor_id] = SeatMatchMetrics(
                seat_id=decision.actor_id,
                role_label=side,
                side=side,  # type: ignore[arg-type]
                games=1,
                wins=1 if side == "good" else 0,
                losses=1 if side == "evil" else 0,
                counters={"double_fail_quests": 1 if fail else 0},
            )
        return (
            ObservationEvent(
                event_id="act_done",
                kind="act_done",
                summary="The table resolved its action.",
                scope="public",
            ),
        )

    def is_terminal(self) -> bool:
        return self._done

    def seat_metrics(self) -> Mapping[str, SeatMatchMetrics]:
        return dict(self._metrics)

    def seat_factions(self) -> dict[str, str]:
        return dict(self._factions)

    def winner_side(self) -> str | None:
        return "good" if self._done else None


class _ScriptedAgent:
    def __init__(self, participant_id: str, side: str) -> None:
        self.participant_id = participant_id
        self.side = side
        self.counters: dict[str, int] = {}

    def observe(self, events: Sequence[ObservationEvent]) -> None:
        _ = events

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: Mapping[str, object] | None = None,
    ) -> TurnDecision:
        _ = (legal_actions, context)
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id="fail" if self.side == "evil" else "pass",
            public_text="I follow the public record.",
        )

    def finish_match(self, seat_metrics: SeatMatchMetrics) -> None:
        _ = seat_metrics


def _factory(plugin: MultiAgentEnvPlugin, seat: str, role: str, side: str) -> _ScriptedAgent:
    _ = (plugin, role)
    return _ScriptedAgent(seat, side)


def test_meta_nash_lp_recovers_uniform_rock_paper_scissors() -> None:
    payoff = [[0, -1, 1], [1, 0, -1], [-1, 1, 0]]
    solution = solve_zero_sum_matrix(payoff)
    assert solution.value == pytest.approx(0.0, abs=1e-8)
    assert solution.row_mixture == pytest.approx((1 / 3, 1 / 3, 1 / 3), abs=1e-8)
    assert solution.col_mixture == pytest.approx((1 / 3, 1 / 3, 1 / 3), abs=1e-8)


def test_meta_nash_lp_handles_asymmetric_dominance() -> None:
    solution = solve_zero_sum_matrix([[1, 0], [0, 0]])
    assert solution.value == pytest.approx(0.0, abs=1e-8)
    assert sum(solution.row_mixture) == pytest.approx(1.0)
    assert sum(solution.col_mixture) == pytest.approx(1.0)
    assert solution.col_mixture[1] == pytest.approx(1.0, abs=1e-8)


def test_psro_gen0_bootstrap_and_mixture_sampling() -> None:
    league = PSROLeague()
    assert [policy.policy_id for policy in league.policies] == [
        "Gen0-CounterArc",
        "Gen0-Shallow",
        "Gen0-Random",
    ]
    league.record_payoff("Gen0-CounterArc", "Gen0-Shallow", good=1.0, evil=1.0)
    league.record_payoff("Gen0-CounterArc", "Gen0-Random", good=0.5, evil=0.5)
    weights = league.equilibrium_weights()
    assert sum(weights.values()) == pytest.approx(1.0)
    sampled = league.sample_policy(random.Random(0))
    assert sampled.policy_id in weights
    assert len(league.sample_table(seats=5, rng=random.Random(0))) == 5
    assert league.payoff_matrix.shape == (3, 3)


def test_duplicate_runner_attributes_opponent_eliminations_to_the_opponent() -> None:
    runner = DuplicateMatchRunner(
        lambda preset: _DuelPlugin(preset),
        _factory,
        anti_cipher_gate=FrozenListenerGate(threshold=0.0),
    )
    result = runner.run(({"preset_id": "synthetic"},))
    # Candidate controls Good in the first game; the opponent's Evil seats
    # double-fail, but that must never appear in the candidate's Good counters.
    assert result.candidate_good.double_fail_quests == 0
    assert result.candidate_evil.double_fail_quests == 2
    assert result.candidate.games == 2
    assert result.candidate_good.games == 1
    assert result.candidate_evil.games == 1
    assert result.candidate_good.wins == 1
    assert result.candidate_evil.losses == 1


def test_seat_scoped_metrics_attributes_only_candidate_seats() -> None:
    metrics = {
        "seat_0": SeatMatchMetrics(
            seat_id="seat_0", side="good", games=1, wins=1, counters={"double_fail_quests": 0}
        ),
        "seat_2": SeatMatchMetrics(
            seat_id="seat_2", side="evil", games=1, losses=1, counters={"double_fail_quests": 3}
        ),
    }
    result = DuplicateMatchRunner._candidate_won(
        type(
            "Record",
            (),
            {
                "winner_side": "good",
                "seat_metrics": metrics,
            },
        )(),  # type: ignore[arg-type]
        "good",
        ("seat_0",),
    )
    assert result is True


def test_mcnemar_is_exact_and_symmetric() -> None:
    assert two_sided_mcnemar_p(0, 0) == 1.0
    assert two_sided_mcnemar_p(9, 0) == pytest.approx(2 / 512)
    assert two_sided_mcnemar_p(4, 5) == pytest.approx(two_sided_mcnemar_p(5, 4))
    assert mcnemar_paired_p([True, False, True], [True, True, False]) == pytest.approx(1.0)


def test_frozen_listener_penalizes_codeword_drift() -> None:
    gate = FrozenListenerGate()
    natural = gate.evaluate_text(
        "I think the public record supports this team because the votes were consistent."
    )
    assert natural.passed
    assert natural.score > 0.8
    coded = gate.evaluate_utterances(
        ["X9_ALPHA X9_ALPHA X9_ALPHA !!!", "X9_ALPHA X9_ALPHA X9_ALPHA !!!"]
    )
    assert not coded.passed
    assert "codeword_repetition" in coded.violations


def test_exploitability_evaluator_measures_bounded_best_response() -> None:
    def evaluate(genome: HarnessGenome) -> dict[str, float]:
        generation = genome.generation
        return {
            "candidate_good_win_rate": min(1.0, 0.5 + 0.1 * generation),
            "candidate_evil_win_rate": min(1.0, 0.5 + 0.1 * generation),
        }

    def mutator(
        genome: HarnessGenome, attempt: int, metadata: Mapping[str, Any]
    ) -> HarnessGenome:
        _ = metadata
        return genome.with_slots(
            {},
            genome_id=f"br-{attempt}",
            generation=attempt,
            parent_ids=(genome.genome_id,),
        )

    evaluator = ExploitabilityEvaluator(
        GEN0_GENOME,
        evaluate,
        mutator=mutator,
    )
    report = evaluator.run(steps=4)
    assert report.steps == 4
    assert report.best_score.candidate_win_rate == pytest.approx(0.9)
    assert report.approx_nash_conv == pytest.approx(0.8)
    assert len(report.history) == 5


def test_duplicate_runner_mcnemar_tests_pair_sweeps_and_scopes_anti_cipher_to_candidate() -> None:
    from counterarc.core.match import MatchRecord
    from counterarc.core.types import SeatMatchMetrics
    from counterarc.league.runner import PairedMatchResult

    class _SweepRunner(DuplicateMatchRunner):
        def __init__(self, pairs_to_return: Sequence[PairedMatchResult]) -> None:
            self._pairs = list(pairs_to_return)
            self._idx = 0

        def run_paired(self, preset: Mapping[str, Any], *, candidate_side: str | None = None) -> PairedMatchResult:
            _ = (preset, candidate_side)
            pair = self._pairs[self._idx]
            self._idx += 1
            return pair

    def _pair(good_win: bool, evil_win: bool) -> PairedMatchResult:
        rec = MatchRecord(seat_metrics={})
        return PairedMatchResult(
            preset={"id": "p"},
            first_candidate_side="good",
            second_candidate_side="evil",
            first_game=rec,
            second_game=rec,
            candidate_seats_first=("seat_0",),
            candidate_seats_second=("seat_1",),
            candidate_first_win=good_win,
            candidate_second_win=evil_win,
            candidate=SeatMatchMetrics(seat_id="cand", side="neutral"),  # type: ignore[arg-type]
            opponent=SeatMatchMetrics(seat_id="opp", side="neutral"),  # type: ignore[arg-type]
            anti_cipher_passed=True,
            anti_cipher_score=1.0,
        )

    # 6 candidate 2-0 sweeps -> b=6, c=0 -> p = 2 / 64 = 0.03125 (not 1.0!).
    sweep_result = _SweepRunner([_pair(True, True) for _ in range(6)]).run([{"id": i} for i in range(6)])
    assert sweep_result.mcnemar_p == pytest.approx(two_sided_mcnemar_p(6, 0))

    # 6 split 1-1 deals (0/6 Good, 6/6 Evil -> 50% tie with opponent) -> b=0, c=0 -> p = 1.0.
    split_result = _SweepRunner([_pair(False, True) for _ in range(6)]).run([{"id": i} for i in range(6)])
    assert split_result.mcnemar_p == pytest.approx(1.0)

    # Anti-cipher gate must evaluate ONLY candidate seat speech, ignoring coded opponent utterances.
    gate = FrozenListenerGate()
    rec_with_coded_opp = MatchRecord(
        seat_metrics={},
        transcript=(
            "I think the public record supports this team because the earlier votes were consistent.",
            "X9_ALPHA X9_ALPHA X9_ALPHA !!!",
        ),
        speech_by_seat={
            "seat_0": (
                "I think the public record supports this team because the earlier votes were consistent.",
            ),
            "seat_1": ("X9_ALPHA X9_ALPHA X9_ALPHA !!!",),
        },
    )
    cand_report = gate.evaluate_utterances(rec_with_coded_opp.speech_by_seat["seat_0"])
    opp_report = gate.evaluate_utterances(rec_with_coded_opp.speech_by_seat["seat_1"])
    assert cand_report.passed
    assert not opp_report.passed
    assert "codeword_repetition" in opp_report.violations

