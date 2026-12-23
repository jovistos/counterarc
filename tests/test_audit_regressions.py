"""Regression coverage for the CounterArc v2 audit findings."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from conftest import ToyEnv, build_toy_package
from counterarc.core.channels import (
    ChannelSpec,
    SeatOutcome,
    StageSpec,
    TurnDecision,
    UtteranceSubmission,
)
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    EpistemicSeed,
    ObservationEvent,
    QuotaCoordinationSpec,
)
from counterarc.core.genome_schema import GEN0_GENOME, HarnessGenome
from counterarc.core.llm import LLMClient
from counterarc.core.match import MatchRecord, drive_match
from counterarc.core.ports import TurnContext
from counterarc.league.runner import DuplicateMatchRunner
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.coordinator import SymmetryCoordinator
from counterarc.runtime.memory import WorldMemoryAdapter
from counterarc.suite.harness import BenchmarkSuite
from counterarc.suite.package import OpponentSpec


def _coordinator(
    seat: str,
    seats: tuple[str, ...],
    *,
    group: tuple[str, ...],
) -> SymmetryCoordinator:
    memory = WorldMemoryAdapter(seat, seat_ids=seats)
    memory.ingest_event(
        ObservationEvent(
            event_id=f"group_{seat}",
            step=0,
            scope="group",
            group_members=group,
            summary="Coordination group common knowledge.",
        )
    )
    return SymmetryCoordinator(
        seat,
        timeline=memory.timeline,
        seat_order={member: index for index, member in enumerate(seats)},
    )


def test_coordination_secret_requires_group_membership_not_public_team() -> None:
    seats = ("seat_0", "seat_1", "seat_2")
    spec = QuotaCoordinationSpec(
        active_count=1,
        eligible_actors=("seat_0", "seat_1"),
        active_action="fail",
        passive_action="pass",
    )
    public_only = SymmetryCoordinator(
        "seat_0", seat_order={seat: index for index, seat in enumerate(seats)}
    )
    assert public_only.resolve_action(
        spec, legal_action_ids=("fail", "pass")
    ) is None

    # The group contains S0 and S2, but the public team contains S0 and S1.
    # Intersecting the two leaves fewer than two common-knowledge actors.
    disjoint = _coordinator(
        "seat_0", seats, group=("seat_0", "seat_2")
    )
    assert disjoint.active_groups() == (frozenset({"seat_0", "seat_2"}),)
    assert disjoint.resolve_action(
        spec, legal_action_ids=("fail", "pass")
    ) is None

    aligned = _coordinator(
        "seat_0", seats, group=("seat_0", "seat_1")
    )
    assert aligned.resolve_action(
        spec, legal_action_ids=("fail", "pass")
    ) in {"fail", "pass"}


class _SpeechParticipant:
    def __init__(self, seat: str) -> None:
        self.participant_id = seat

    def initialize_epistemics(self, seed: EpistemicSeed) -> None:
        _ = seed

    def observe(self, events: Sequence[ObservationEvent]) -> None:
        _ = events

    def belief_view(self) -> None:
        return None

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: TurnContext,
    ) -> TurnDecision:
        _ = (legal_actions, context)
        channel = stage.channel
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id="speak",
            utterance=UtteranceSubmission(
                text="RAW-SECRET",
                channel_id=channel.channel_id if channel is not None else "public",
            ),
        )

    def finish_match(self, outcome: SeatOutcome) -> None:
        _ = outcome

    def exported_world(self) -> None:
        return None

    def cognitive_trace(self) -> None:
        return None


class _SpeechEnv:
    """One communication stage that emits a canonical event text."""

    name = "speech"

    def __init__(self, scope: str, *, event_text: str = "SANITIZED") -> None:
        self.scope = scope
        self.event_text = event_text
        self._done = False
        self._stage = StageSpec(
            stage_id="speech_stage",
            step=0,
            kind="sequential",
            modality="communication",
            actor_ids=("s0",),
            action_ids=("speak",),
            channel=ChannelSpec(
                channel_id="discussion",
                scope=scope,  # type: ignore[arg-type]
                recipients=("s0", "s1") if scope == "group" else (),
                mandatory=True,
            ),
            terminal=False,
        )

    def participants(self) -> tuple[str, ...]:
        return ("s0", "s1")

    def epistemic_seed(self, seat_id: str) -> EpistemicSeed:
        _ = seat_id
        return EpistemicSeed()

    def initial_observations(self) -> tuple[ObservationEvent, ...]:
        return ()

    def current_stage(self) -> StageSpec | None:
        return None if self._done else self._stage

    def legal_actions(
        self,
        actor_id: str,
        stage: StageSpec,
        *,
        belief_view: Any | None = None,
    ) -> tuple[ActionCandidate, ...]:
        _ = (actor_id, stage, belief_view)
        return (ActionCandidate(action_id="speak", label="Speak"),)

    def sanitizer_for(self, actor_id: str, stage: StageSpec) -> None:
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

    def apply(
        self, decisions: Sequence[TurnDecision]
    ) -> tuple[ObservationEvent, ...]:
        _ = decisions
        self._done = True
        return (
            ObservationEvent(
                event_id="speech_event",
                step=0,
                kind="public_speech" if self.scope == "public" else "group_speech",
                actor_id="s0",
                summary=self.event_text,
                scope=self.scope,  # type: ignore[arg-type]
                group_members=("s0", "s1") if self.scope == "group" else (),
                channel_id="discussion",
                utterance_text=self.event_text,
            ),
        )

    def advance_chance(self, stage: StageSpec) -> tuple[ObservationEvent, ...]:
        _ = stage
        return ()

    def is_terminal(self) -> bool:
        return self._done

    def ground_truth_labels(self) -> Mapping[str, str]:
        return {}

    def seat_outcomes(self) -> Mapping[str, SeatOutcome]:
        return {
            "s0": SeatOutcome(
                seat_id="s0", faction_id="alpha", raw_utility=1.0, normalized_utility=1.0
            ),
            "s1": SeatOutcome(
                seat_id="s1", faction_id="beta", raw_utility=0.0, normalized_utility=0.0
            ),
        }


def test_plugin_event_is_authoritative_and_group_speech_stays_private() -> None:
    public_env = _SpeechEnv("public")
    public_record = drive_match(
        public_env,  # type: ignore[arg-type]
        {"s0": _SpeechParticipant("s0"), "s1": _SpeechParticipant("s1")},  # type: ignore[arg-type]
    )
    assert public_record.transcript == ("SANITIZED",)
    assert public_record.utterances_by_seat["s0"] == ("SANITIZED",)
    assert public_record.public_utterances_by_seat["s0"] == ("SANITIZED",)
    assert "RAW-SECRET" not in public_record.transcript
    assert public_record.mandatory_comm_stages_by_seat == {"s0": 1, "s1": 0}

    group_env = _SpeechEnv("group", event_text="PRIVATE")
    group_record = drive_match(
        group_env,  # type: ignore[arg-type]
        {"s0": _SpeechParticipant("s0"), "s1": _SpeechParticipant("s1")},  # type: ignore[arg-type]
    )
    assert group_record.transcript == ()
    assert group_record.public_utterances_by_seat["s0"] == ()
    assert group_record.utterances_by_seat["s0"] == ("PRIVATE",)


class _TopologyEnv:
    name = "topology"

    def __init__(self) -> None:
        self._topology = ToyEnv({"id": 0}, seed=0).topology()

    def participants(self) -> tuple[str, ...]:
        return ("s0", "s1")

    def topology(self) -> Any:
        return self._topology


class _NoopBuilder:
    def __call__(self, env: Any, assignment: Any, seed: int) -> Any:
        _ = (env, seed)
        return _SpeechParticipant(assignment.seat_id)


def _runner_record(
    *,
    utterances: dict[str, tuple[str, ...]],
    public: dict[str, tuple[str, ...]],
    mandatory: dict[str, int],
) -> MatchRecord:
    return MatchRecord(
        seat_outcomes={
            "s0": SeatOutcome(
                seat_id="s0", faction_id="alpha", raw_utility=1.0, normalized_utility=1.0
            ),
            "s1": SeatOutcome(
                seat_id="s1", faction_id="beta", raw_utility=0.0, normalized_utility=0.0
            ),
        },
        utterances_by_seat=utterances,
        public_utterances_by_seat=public,
        communication_stages_seen=1,
        mandatory_comm_stages_by_seat=mandatory,
    )


def test_runner_anticipher_gate_uses_candidate_public_speech_only(
    monkeypatch: Any,
) -> None:
    import counterarc.league.runner as runner_module

    record = _runner_record(
        utterances={
            "s0": ("I follow the public record.",),
            "s1": ("S1 says something else entirely.",),
        },
        public={
            "s0": ("I follow the public record.",),
            "s1": ("S1 says something else entirely.",),
        },
        mandatory={"s0": 1, "s1": 1},
    )
    monkeypatch.setattr(
        runner_module, "drive_match", lambda env, agents, **kwargs: record
    )
    runner = DuplicateMatchRunner(
        env_factory=lambda preset, seed: _TopologyEnv(),
        participant_builder=_NoopBuilder(),
        base_seed=0,
    )
    deal = runner.run_deal(
        {"id": 0}, deal_id="deal_0000", deal_index=0
    )
    for rotation in deal.rotations:
        assert rotation.anti_cipher.utterance_count == 1
        assert rotation.candidate_seats
        assert rotation.anti_cipher.utterance_count == len(
            rotation.record.public_utterances_by_seat[rotation.candidate_seats[0]]
        )

    private_record = _runner_record(
        utterances={"s0": ("private note",), "s1": ("public opponent speech",)},
        public={"s0": (), "s1": ("public opponent speech",)},
        mandatory={"s0": 1, "s1": 1},
    )
    monkeypatch.setattr(
        runner_module, "drive_match", lambda env, agents, **kwargs: private_record
    )
    private_deal = runner.run_deal(
        {"id": 0}, deal_id="deal_0001", deal_index=0
    )
    alpha_rotation = next(
        rotation
        for rotation in private_deal.rotations
        if rotation.candidate_faction == "alpha"
    )
    assert "suppressed_mandatory_speech" in alpha_rotation.anti_cipher.violations
    assert "group:too_few_words" in alpha_rotation.anti_cipher.violations
    assert alpha_rotation.anti_cipher.passed is False


def test_exploitability_evaluates_against_the_frozen_target(monkeypatch: Any) -> None:
    suite = BenchmarkSuite(build_toy_package(), seed=0)
    seen_opponents: list[HarnessGenome | None] = []
    original = suite.run_crossplay

    def wrapped(
        genome: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
        **kwargs: Any,
    ) -> Any:
        seen_opponents.append(kwargs.get("opponent_genome"))
        return original(genome, presets, **kwargs)

    monkeypatch.setattr(suite, "run_crossplay", wrapped)
    target = HarnessGenome(genome_id="frozen-target", slots=GEN0_GENOME.slots)

    def mutator(genome: HarnessGenome, index: int) -> HarnessGenome:
        return genome.with_slots(
            {"strategic_playbook.md": f"mutant variant {index}"},
            genome_id=f"mutant_{index}",
            generation=genome.generation + 1,
            parent_ids=(genome.genome_id,),
        )

    report = suite.run_exploitability(
        target,
        [{"id": 0, "talk": False}],
        steps=1,
        mutator=mutator,
    )
    assert len(seen_opponents) == 2
    assert all(opponent is target for opponent in seen_opponents)
    assert report.best_genome_by_faction
    assert report.best_response_genome is not None
    assert report.best_response_genome.genome_id in {
        "frozen-target",
        "mutant_0",
    }


def test_psro_batch_groups_opponents_per_preset_and_uses_safe_world_keys() -> None:
    package = build_toy_package()
    naive = package.opponents["naive"]
    extra_opponents = {
        **package.opponents,
        "anchor_a": OpponentSpec(
            name="anchor_a", description="Anchor A", builder=naive.builder
        ),
        "anchor_b": OpponentSpec(
            name="anchor_b", description="Anchor B", builder=naive.builder
        ),
    }
    psro_package = replace(
        package,
        opponents=extra_opponents,
        psro_anchor_opponents=("naive", "anchor_a", "anchor_b"),
    )
    suite = BenchmarkSuite(psro_package, seed=0)
    batch = suite.evaluate_batch(
        GEN0_GENOME,
        [{"id": 0, "talk": False}],
        mode="psro",
    )
    assert len(batch.scenarios) == 1
    metadata = batch.scenarios[0].metadata
    assert sorted(metadata["opponent_policy_ids"]) == [
        "anchor_a",
        "anchor_b",
        "naive",
    ]
    assert len(metadata["deal_ids"]) == 3
    assert all(":" not in key for key in batch.worlds)
    assert len(batch.worlds) == len(set(batch.worlds))
    for world_entry in batch.worlds.values():
        world, _timeline = world_entry
        world.close()


def test_single_allowed_action_skips_action_llm_and_reuses_planning(
    monkeypatch: Any,
) -> None:
    calls = {"llm": 0}

    def responder(prompt: str, system: str | None) -> Mapping[str, Any]:
        _ = (prompt, system)
        calls["llm"] += 1
        return {"speech": "I follow the public record."}

    env = ToyEnv({"id": 0, "talk": True}, seed=0)
    agent = CounterArcAgent(
        "s0",
        seat_ids=env.participants(),
        client=LLMClient("stub", stub_responder=responder),
    )
    agent.initialize_epistemics(env.epistemic_seed("s0"))
    try:
        stage = env.current_stage()
        assert stage is not None and stage.channel is not None
        legal = env.legal_actions("s0", stage)
        selection = agent.selector.select(
            stage,
            legal,
            TurnContext(step=stage.step, participants=env.participants()),
        )
        assert selection.action_id == "speak"
        assert selection.used_llm is False
        assert calls["llm"] == 0

        assert agent.planner is not None
        original_evaluate = agent.planner.evaluate
        planner_calls = {"count": 0}

        def counted(*args: Any, **kwargs: Any) -> Any:
            planner_calls["count"] += 1
            return original_evaluate(*args, **kwargs)

        monkeypatch.setattr(agent.planner, "evaluate", counted)

        class _Context:
            step = stage.step
            participants = env.participants()
            sanitizer = None
            preferred_action_id = None
            speech_draft_override = None

        decision = agent.decide(
            stage,
            legal,
            context=_Context(),  # type: ignore[arg-type]
        )
        assert decision.utterance is not None
        assert planner_calls["count"] == 1
    finally:
        world = agent.exported_world()
        if world is not None:
            world.close()


def test_profile_table_design_assigns_distinct_n_policy_profiles() -> None:
    from counterarc.core.topology import GameTopology
    from counterarc.league.rotation import ProfileTableDesign, candidate_seats

    topology = GameTopology(
        payoff_kind="general_sum",
        factions=("A", "B", "C"),
        seat_factions={"s0": "A", "s1": "B", "s2": "C"},
    )
    design = ProfileTableDesign(
        [
            {"s0": "pivot", "s1": "opp_a", "s2": "opp_b"},
            {"A": "opp_c", "B": "pivot", "C": "opp_d"},
        ]
    )
    rotations = design.rotations(
        topology,
        candidate_policy_id="pivot",
        opponent_policy_id="unused",
    )
    assert len(rotations) == 2
    assert [assignment.policy_id for assignment in rotations[0]] == [
        "pivot",
        "opp_a",
        "opp_b",
    ]
    assert candidate_seats(rotations[1]) == ("s1",)
    assert [assignment.policy_id for assignment in rotations[1]] == [
        "opp_c",
        "pivot",
        "opp_d",
    ]
