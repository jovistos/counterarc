"""Shared toy environment and package fixtures for v2 tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from canonarc.tom import ConstraintSpace

from counterarc.core.channels import (
    ChannelSpec,
    SeatOutcome,
    StageSpec,
    TurnDecision,
    UtteranceSubmission,
)
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ActionLikelihoodOp,
    CommitmentObservedOp,
    EpistemicSeed,
    ObservationEvent,
)
from counterarc.core.genome import HarnessGenome
from counterarc.core.llm import LLMClient
from counterarc.core.ports import (
    BaseParticipantMixin,
    EpisodeEnv,
    EpistemicParticipant,
    TurnContext,
)
from counterarc.core.topology import GameTopology
from counterarc.runtime.schema import GEN0_GENOME
from counterarc.suite.evaluator import MatchEvaluator
from counterarc.suite.package import (
    EnvironmentPackage,
    OpponentBuildContext,
    OpponentSpec,
)


class ToyEnv:
    """Two-seat team-zero-sum game with optional public discussion."""

    name = "toy"

    def __init__(self, preset: Mapping[str, Any] | None = None, *, seed: int = 0) -> None:
        self.preset = dict(preset or {})
        self.seed = int(seed)
        self.seat_ids = ("s0", "s1")
        self.talk = bool(self.preset.get("talk", False))
        self.public_space = ConstraintSpace.from_label_counts(
            self.seat_ids, {"alpha": 1, "beta": 1}
        )
        self._stage_index = 0
        self._picked: dict[str, str] = {}
        self._done = False
        self._step = 0

    def reset(self, *, seed: int | None = None) -> None:
        self.seed = self.seed if seed is None else int(seed)
        self._stage_index = 0
        self._picked = {}
        self._done = False
        self._step = 0

    def topology(self) -> GameTopology:
        return GameTopology(
            payoff_kind="team_zero_sum",
            factions=("alpha", "beta"),
            seat_factions={"s0": "alpha", "s1": "beta"},
            utility_unit="win_share",
        )

    def participants(self) -> tuple[str, ...]:
        return self.seat_ids

    def epistemic_seed(self, seat_id: str) -> EpistemicSeed:
        return EpistemicSeed(
            public_space=self.public_space,
            focal_space=self.public_space.copy(),
            fact_predicates=(),
        )

    def initial_observations(self) -> tuple[ObservationEvent, ...]:
        return ()

    def current_stage(self) -> StageSpec | None:
        if self._done:
            return None
        if self.talk:
            if self._stage_index == 0:
                return StageSpec(
                    stage_id="discussion",
                    step=self._step,
                    kind="simultaneous",
                    modality="communication",
                    actor_ids=self.seat_ids,
                    action_ids=("speak",),
                    channel=ChannelSpec(
                        channel_id="discussion", scope="public", mandatory=True
                    ),
                    stimulus="Address the table.",
                )
            action_index = self._stage_index - 1
        else:
            action_index = self._stage_index
        if action_index < 0 or action_index >= len(self.seat_ids):
            return None
        actor = self.seat_ids[action_index]
        return StageSpec(
            stage_id=f"action_{action_index}",
            step=self._step,
            kind="sequential",
            modality="action",
            actor_ids=(actor,),
            action_ids=("a", "b"),
            stimulus=f"{actor} chooses a or b.",
        )

    def legal_actions(
        self,
        actor_id: str,
        stage: StageSpec,
        *,
        belief_view: Any | None = None,
    ) -> tuple[ActionCandidate, ...]:
        if stage.channel is not None:
            return (
                ActionCandidate(
                    action_id="speak",
                    actor_id=actor_id,
                    label="Speak",
                    signaling_preview=ActionLikelihoodOp(
                        actor_id=actor_id,
                        action="speak",
                        legal_actions=("speak",),
                        domain_context={"phase": "discussion"},
                    ),
                    domain_features={"phase": "discussion"},
                ),
            )
        return tuple(
            ActionCandidate(
                action_id=action_id,
                actor_id=actor_id,
                label=action_id.upper(),
                signaling_preview=ActionLikelihoodOp(
                    actor_id=actor_id,
                    action=action_id,
                    legal_actions=("a", "b"),
                    public_label_likelihoods={
                        "alpha": 0.7 if action_id == "a" else 0.3,
                        "beta": 0.3 if action_id == "a" else 0.7,
                    },
                    domain_context={"phase": "action"},
                ),
                commitment_effects=(),
                domain_features={"phase": "action"},
            )
            for action_id in ("a", "b")
        )

    def sanitizer_for(self, actor_id: str, stage: StageSpec) -> Any | None:
        _ = (actor_id, stage)
        return None

    def communication_goals(
        self,
        actor_id: str,
        stage: StageSpec,
        *,
        belief_view: Any | None = None,
    ) -> tuple[Any, ...]:
        _ = (actor_id, stage, belief_view)
        return ()

    def advance_chance(self, stage: StageSpec) -> tuple[ObservationEvent, ...]:
        _ = stage
        return ()

    def apply(self, decisions: Sequence[TurnDecision]) -> tuple[ObservationEvent, ...]:
        events: list[ObservationEvent] = []
        stage = self.current_stage()
        if stage is not None and stage.channel is not None:
            for decision in decisions:
                if decision.utterance is None:
                    continue
                events.append(
                    ObservationEvent(
                        event_id=f"talk_{self._step}_{decision.actor_id}",
                        step=self._step,
                        kind="public_speech",
                        actor_id=decision.actor_id,
                        summary=decision.utterance.text,
                        channel_id=decision.utterance.channel_id,
                        utterance_text=decision.utterance.text,
                        epistemic_ops=(
                            CommitmentObservedOp(
                                actor_id=decision.actor_id,
                                commitments=decision.utterance.speech_acts,
                            ),
                        ),
                    )
                )
        else:
            for decision in decisions:
                self._picked[decision.actor_id] = str(decision.action_id)
                events.append(
                    ObservationEvent(
                        event_id=f"action_{self._step}_{decision.actor_id}",
                        step=self._step,
                        actor_id=decision.actor_id,
                        summary=f"{decision.actor_id} chose {decision.action_id}",
                        epistemic_ops=(
                            ActionLikelihoodOp(
                                actor_id=decision.actor_id,
                                action=str(decision.action_id),
                                legal_actions=("a", "b"),
                                public_label_likelihoods={
                                    "alpha": 0.7 if decision.action_id == "a" else 0.3,
                                    "beta": 0.3 if decision.action_id == "a" else 0.7,
                                },
                            ),
                        ),
                    )
                )
        self._stage_index += 1
        self._step += 1
        total = len(self.seat_ids) + (1 if self.talk else 0)
        if self._stage_index >= total:
            self._done = True
        return tuple(events)

    def is_terminal(self) -> bool:
        return self._done

    def ground_truth_labels(self) -> Mapping[str, str]:
        return {"s0": "alpha", "s1": "beta"}

    def seat_outcomes(self) -> Mapping[str, SeatOutcome]:
        alpha_wins = self._picked.get("s0", "a") == "a"
        alpha = SeatOutcome(
            seat_id="s0",
            faction_id="alpha",
            raw_utility=1.0 if alpha_wins else 0.0,
            normalized_utility=1.0 if alpha_wins else 0.0,
            wins=1 if alpha_wins else 0,
            losses=0 if alpha_wins else 1,
            games=1,
        )
        beta = SeatOutcome(
            seat_id="s1",
            faction_id="beta",
            raw_utility=0.0 if alpha_wins else 1.0,
            normalized_utility=0.0 if alpha_wins else 1.0,
            wins=0 if alpha_wins else 1,
            losses=1 if alpha_wins else 0,
            games=1,
        )
        return {"s0": alpha, "s1": beta}


class ToyNaiveParticipant(BaseParticipantMixin):
    """Deterministic anchor that follows the first legal action and speaks on channels."""

    def __init__(self, seat_id: str, *, seed: int = 0) -> None:
        self.participant_id = str(seat_id)
        self.seed = int(seed)

    def observe(self, events: Sequence[ObservationEvent]) -> None:
        _ = events

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: TurnContext,
    ) -> TurnDecision:
        _ = context
        action_id = legal_actions[0].action_id if legal_actions else ""
        utterance = None
        if stage.channel is not None:
            utterance = UtteranceSubmission(
                text="I follow the public record.",
                channel_id=stage.channel.channel_id,
            )
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id=action_id,
            utterance=utterance,
        )


def build_toy_package() -> EnvironmentPackage:
    def env_factory(preset: Mapping[str, Any], seed: int) -> ToyEnv:
        return ToyEnv(preset, seed=seed)

    def load_presets(name: str, count: int | None, seed: int) -> list[dict[str, Any]]:
        _ = seed
        talk = str(name).lower() in {"talk", "talk_train"}
        presets = [{"id": index, "talk": talk} for index in range(4)]
        return presets if count is None else presets[: int(count)]

    def build_naive(
        env: EpisodeEnv, seat: str, context: OpponentBuildContext
    ) -> EpistemicParticipant:
        _ = env
        return ToyNaiveParticipant(seat, seed=context.seed)

    def build_counterarc(
        env: EpisodeEnv, seat: str, context: OpponentBuildContext
    ) -> EpistemicParticipant:
        if context.participant_factory is None:
            raise RuntimeError("no participant factory")
        return context.participant_factory(env, seat, context)

    def objectives(deal: Any) -> tuple[float, dict[str, float]]:
        candidate = deal.candidate
        by_faction = deal.candidate_by_faction
        alpha = by_faction.get("alpha")
        beta = by_faction.get("beta")
        values = {
            "Alpha_WR": float(alpha.win_rate) if alpha is not None else 0.0,
            "Beta_WR": float(beta.win_rate) if beta is not None else 0.0,
            "Candidate_WR": float(candidate.win_rate),
            "Candidate_Utility": float(candidate.mean_normalized_utility),
            "Calibration": (
                float(candidate.brier_calibration)
                if candidate.brier_calibration is not None
                else 0.0
            ),
            "Clean_Speech": float(candidate.clean_speech_rate),
        }
        primary = sum(values.values()) / max(1, len(values))
        return primary, values

    return EnvironmentPackage(
        name="toy",
        description="Toy two-seat environment for infrastructure tests.",
        domain_brief="Toy environment used to exercise the v2 contracts.",
        env_factory=env_factory,
        load_presets=load_presets,
        default_presets=lambda count, seed: load_presets("train", count, seed),
        opponents={
            "naive": OpponentSpec(
                name="naive",
                description="Deterministic first-action anchor.",
                builder=build_naive,
            ),
            "counterarc": OpponentSpec(
                name="counterarc",
                description="Gen-0 CounterArc agent.",
                builder=build_counterarc,
                requires_llm=True,
            ),
        },
        default_opponent="naive",
        psro_anchor_opponents=("naive",),
        extract_objectives=objectives,
        supports_communication=lambda presets: any(
            bool(preset.get("talk", False)) for preset in presets
        ),
    )


@pytest.fixture()
def toy_package() -> EnvironmentPackage:
    return build_toy_package()


@pytest.fixture()
def toy_suite(toy_package: EnvironmentPackage) -> MatchEvaluator:
    return MatchEvaluator(toy_package, seed=0)


@pytest.fixture()
def toy_env() -> ToyEnv:
    return ToyEnv({"id": 0, "talk": False}, seed=0)


@pytest.fixture()
def tiny_genome() -> HarnessGenome:
    return GEN0_GENOME


@pytest.fixture()
def stub_client() -> LLMClient:
    return LLMClient("stub")
