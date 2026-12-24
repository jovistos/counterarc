from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import pytest

from counterarc.core.calibration import (
    CalibrationEvaluator,
    GroundTruthTarget,
)
from counterarc.core.channels import SeatOutcome, StageSpec, TurnDecision
from counterarc.core.epistemic_ir import ActionCandidate, EpistemicSeed, ObservationEvent
from counterarc.core.match import drive_match
from counterarc.core.ports import BaseParticipantMixin, TurnContext
from counterarc.core.qbr import QuantalLikelihoodSynthesizer
from counterarc.core.topology import GameTopology


class FakeBeliefView:
    def __init__(self, focal_id: str, marginals: dict[str, dict[str, float]]) -> None:
        self.focal_id = focal_id
        self._marginals = marginals

    def marginals(self, space: str = "focal") -> dict[str, dict[str, float]]:
        _ = space
        return {entity: dict(values) for entity, values in self._marginals.items()}

    def group_marginals(self, target_labels: Any, *, space: str = "focal") -> dict[str, float]:
        _ = (target_labels, space)
        return {}

    def prob_subset_count(
        self,
        entities: Sequence[str],
        target_labels: Any,
        *,
        min_count: int = 0,
        max_count: int | None = None,
        space: str = "focal",
    ) -> float:
        _ = (entities, target_labels, min_count, max_count, space)
        return 0.0

    def entropies(self) -> dict[str, float]:
        return {"public": 0.0, "focal": 0.0}


def test_quantal_likelihood_synthesizer_softmax_and_renormalization() -> None:
    synthesizer = QuantalLikelihoodSynthesizer()
    utilities = {
        "raise": {"strong": 1.0, "weak": 0.0},
        "fold": {"strong": 0.0, "weak": 1.0},
    }
    likelihoods = synthesizer.synthesize_likelihoods(
        utilities, precision=1.0, floor=1e-3
    )
    assert set(likelihoods) == {"raise", "fold"}
    for label in ("strong", "weak"):
        assert math.isclose(
            likelihoods["raise"][label] + likelihoods["fold"][label],
            1.0,
            rel_tol=0.0,
            abs_tol=1e-9,
        )
    assert likelihoods["raise"]["strong"] > likelihoods["fold"]["strong"]
    assert likelihoods["fold"]["weak"] > likelihoods["raise"]["weak"]
    assert all(value >= 1e-3 for per_label in likelihoods.values() for value in per_label.values())


def test_quantal_likelihood_synthesizer_uniform_precision_and_floor() -> None:
    synthesizer = QuantalLikelihoodSynthesizer()
    utilities = {"a": {"x": 1.0}, "b": {"x": 0.0}}
    uniform = synthesizer.synthesize_likelihoods(utilities, precision=0.0)
    assert math.isclose(uniform["a"]["x"], 0.5, abs_tol=1e-9)
    assert math.isclose(uniform["b"]["x"], 0.5, abs_tol=1e-9)
    floored = synthesizer.synthesize_likelihoods(
        utilities, precision=8.0, floor=0.2
    )
    unfloored = synthesizer.synthesize_likelihoods(
        utilities, precision=8.0, floor=1e-12
    )
    assert math.isclose(floored["a"]["x"] + floored["b"]["x"], 1.0, abs_tol=1e-9)
    assert all(value > 0.0 for value in (floored["a"]["x"], floored["b"]["x"]))
    assert min(floored["a"]["x"], floored["b"]["x"]) > min(
        unfloored["a"]["x"], unfloored["b"]["x"]
    )
    assert synthesizer.synthesize_likelihoods({}) == {}


def test_calibration_proper_scores_and_ece() -> None:
    evaluator = CalibrationEvaluator()
    view = FakeBeliefView("p0", {"p1": {"alpha": 0.8, "beta": 0.2}})
    points = evaluator.evaluate_step(
        3,
        view,
        (GroundTruthTarget(entity_id="p1", true_labels=frozenset({"alpha"})),),
    )
    assert len(points) == 1
    point = points[0]
    assert point.step == 3
    assert point.seat_id == "p0"
    assert math.isclose(point.brier_error, 0.04, abs_tol=1e-12)
    assert math.isclose(point.log_loss, -math.log(0.8), abs_tol=1e-12)
    summary = evaluator.summary("p0")
    assert summary.brier_count == 1
    assert math.isclose(summary.brier_sum, 0.04, abs_tol=1e-12)
    assert math.isclose(summary.log_loss_sum, -math.log(0.8), abs_tol=1e-12)
    assert math.isclose(summary.ece, 0.2, abs_tol=1e-12)
    assert evaluator.points_for("p0") == (point,)


def test_calibration_excludes_self_observer_and_supports_group_targets() -> None:
    evaluator = CalibrationEvaluator()
    view = FakeBeliefView(
        "p0",
        {
            "p0": {"alpha": 1.0, "beta": 0.0},
            "p1": {"alpha": 0.5, "beta": 0.5},
        },
    )
    points = evaluator.evaluate_step(
        0,
        view,
        (
            GroundTruthTarget(entity_id="p0", true_labels=frozenset({"alpha"})),
            GroundTruthTarget(entity_id="p1", true_labels=frozenset({"alpha", "beta"})),
        ),
    )
    assert len(points) == 1
    assert math.isclose(points[0].brier_error, 0.0, abs_tol=1e-12)
    assert math.isclose(points[0].log_loss, 0.0, abs_tol=1e-12)
    assert evaluator.summary("p0").brier_count == 1


def test_calibration_multiclass_one_over_k_and_disjoint_vocab_skip() -> None:
    evaluator = CalibrationEvaluator()
    uniform_4 = FakeBeliefView(
        "p0",
        {"p1": {"r0": 0.25, "r1": 0.25, "r2": 0.25, "r3": 0.25}},
    )
    points = evaluator.evaluate_step(
        1,
        uniform_4,
        (GroundTruthTarget(entity_id="p1", true_labels=frozenset({"r0"})),),
    )
    assert len(points) == 1
    # 1/4 * ((0.75^2) + 3 * (0.25^2)) = 0.75 / 4 = 0.1875
    assert math.isclose(points[0].brier_error, 0.1875, abs_tol=1e-12)

    binary_view = FakeBeliefView("p0", {"p1": {"side_a": 0.8, "side_b": 0.2}})
    # Disjoint fine-grained target vocabulary must be skipped cleanly.
    skipped = evaluator.evaluate_step(
        2,
        binary_view,
        (GroundTruthTarget(entity_id="p1", true_labels=frozenset({"r0"})),),
    )
    assert skipped == ()
    # Coarse target overlapping binary vocabulary computes exact binary Side Brier.
    coarse = evaluator.evaluate_step(
        3,
        binary_view,
        (
            GroundTruthTarget(
                entity_id="p1", true_labels=frozenset({"r0", "r1", "side_a"})
            ),
        ),
    )
    assert len(coarse) == 1
    assert math.isclose(coarse[0].brier_error, 0.04, abs_tol=1e-12)


class _ChanceParticipant(BaseParticipantMixin):
    def __init__(self, seat_id: str) -> None:
        self.participant_id = seat_id
        self.seeds: list[EpistemicSeed] = []
        self.events: list[ObservationEvent] = []
        self.finished: list[SeatOutcome] = []

    def initialize_epistemics(self, seed: EpistemicSeed) -> None:
        self.seeds.append(seed)

    def observe(self, events: Sequence[ObservationEvent]) -> None:
        self.events.extend(events)

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: TurnContext,
    ) -> TurnDecision:
        _ = context
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id=legal_actions[0].action_id,
        )

    def finish_match(self, outcome: SeatOutcome) -> None:
        self.finished.append(outcome)


class _ChanceEnv:
    name = "chance_toy"

    def __init__(self) -> None:
        self._stage_index = 0
        self._done = False

    def reset(self, *, seed: int | None = None) -> None:
        _ = seed
        self._stage_index = 0
        self._done = False

    def topology(self) -> GameTopology:
        return GameTopology(
            payoff_kind="zero_sum",
            factions=("a", "b"),
            seat_factions={"p0": "a", "p1": "b"},
        )

    def participants(self) -> tuple[str, ...]:
        return ("p0", "p1")

    def epistemic_seed(self, seat_id: str) -> EpistemicSeed:
        _ = seat_id
        return EpistemicSeed()

    def initial_observations(self) -> tuple[ObservationEvent, ...]:
        return ()

    def current_stage(self) -> StageSpec | None:
        if self._done:
            return None
        if self._stage_index == 0:
            return StageSpec(stage_id="chance", step=0, kind="chance", modality="chance")
        if self._stage_index == 1:
            return StageSpec(
                stage_id="action",
                step=1,
                kind="sequential",
                actor_ids=("p0",),
                action_ids=("x",),
            )
        return None

    def legal_actions(
        self, actor_id: str, stage: StageSpec, *, belief_view: Any | None = None
    ) -> tuple[ActionCandidate, ...]:
        _ = (stage, belief_view)
        return (ActionCandidate(action_id="x", actor_id=actor_id, label="X"),)

    def sanitizer_for(self, actor_id: str, stage: StageSpec) -> Any | None:
        _ = (actor_id, stage)
        return None

    def advance_chance(self, stage: StageSpec) -> tuple[ObservationEvent, ...]:
        _ = stage
        self._stage_index = 1
        return (
            ObservationEvent(
                event_id="chance_event",
                step=0,
                kind="chance",
                summary="nature revealed a private card",
                scope="public",
            ),
        )

    def apply(self, decisions: Sequence[TurnDecision]) -> tuple[ObservationEvent, ...]:
        _ = decisions
        self._stage_index = 2
        self._done = True
        return ()

    def is_terminal(self) -> bool:
        return self._done

    def ground_truth_labels(self) -> dict[str, str]:
        return {"p0": "a", "p1": "b"}

    def seat_outcomes(self) -> dict[str, SeatOutcome]:
        return {
            "p0": SeatOutcome(seat_id="p0", faction_id="a", wins=1, games=1),
            "p1": SeatOutcome(seat_id="p1", faction_id="b", losses=1, games=1),
        }


def test_drive_match_handles_chance_stages_and_initializes_epistemics() -> None:
    env = _ChanceEnv()
    agents = {"p0": _ChanceParticipant("p0"), "p1": _ChanceParticipant("p1")}
    record = drive_match(env, agents, record_calibration=False)
    assert record.stage_count == 2
    assert record.steps_completed == 2
    assert len(agents["p0"].seeds) == 1
    assert [event.event_id for event in agents["p0"].events] == ["chance_event"]
    assert agents["p0"].finished[0].wins == 1


def test_drive_match_rejects_illegal_decision() -> None:
    from counterarc.core.match import drive_match as drive

    class _BadParticipant(_ChanceParticipant):
        def decide(self, stage, legal_actions, *, context):
            _ = (stage, legal_actions, context)
            return TurnDecision(
                actor_id=self.participant_id,
                stage_id="action",
                action_id="not_legal",
            )

    env = _ChanceEnv()
    with pytest.raises(ValueError, match="illegal action"):
        drive(
            env,
            {"p0": _BadParticipant("p0"), "p1": _Opportunistic("p1")},
            record_calibration=False,
        )


class _Opportunistic(_ChanceParticipant):
    pass
