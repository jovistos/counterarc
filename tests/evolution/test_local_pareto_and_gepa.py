from __future__ import annotations

import sys
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from counterarc.archive.proposer import MetaHarnessProposer
from counterarc.archive.store import TraceArchive
from counterarc.core.channels import (
    ChannelSpec,
    ObservationScope,
    SeatOutcome,
    StageSpec,
    TurnDecision,
    UtteranceSubmission,
)
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    EpistemicSeed,
    ObservationEvent,
)
from counterarc.core.genome import (
    HarnessGenome,
    ReflectiveCase,
)
from counterarc.core.llm import LLMClient
from counterarc.core.match import drive_match, observations_for_seat
from counterarc.core.ports import TurnContext
from counterarc.core.topology import GameTopology
from counterarc.optimizers.gepa_backend import GepaEvolutionBackend
from counterarc.optimizers.local_pareto import (
    LocalParetoBackend,
    pareto_front,
)
from counterarc.optimizers.protocol import (
    BatchEvalResult,
    OptimizationConfig,
    OptimizationResult,
    ScenarioResult,
)
from counterarc.plugins.leduc.env import LeducEnvPlugin
from counterarc.plugins.welfare_diplomacy.env import WelfareDiplomacyEnvPlugin
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.schema import DEFAULT_COGNITIVE_SCHEMA, GEN0_GENOME


def test_gepa_six_slot_budget_and_interleaved_ordering(monkeypatch: pytest.MonkeyPatch) -> None:
    gepa = types.ModuleType("gepa")
    api = types.ModuleType("gepa.api")
    core = types.ModuleType("gepa.core")
    adapter_module = types.ModuleType("gepa.core.adapter")
    captured: dict[str, Any] = {}

    def fake_optimize(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return SimpleNamespace(
            candidates=[kwargs["seed_candidate"]],
            val_aggregate_scores=[0.5],
            parents=[[]],
            val_aggregate_subscores=[{"score": 0.5}],
            total_metric_calls=1,
        )

    api.optimize = fake_optimize  # type: ignore[attr-defined]
    core.adapter = adapter_module  # type: ignore[attr-defined]
    gepa.api = api  # type: ignore[attr-defined]
    gepa.core = core  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gepa", gepa)
    monkeypatch.setitem(sys.modules, "gepa.api", api)
    monkeypatch.setitem(sys.modules, "gepa.core", core)
    monkeypatch.setitem(sys.modules, "gepa.core.adapter", adapter_module)

    backend = GepaEvolutionBackend(
        MetaHarnessProposer(schema=DEFAULT_COGNITIVE_SCHEMA),
        schema=DEFAULT_COGNITIVE_SCHEMA,
    )
    backend.optimize(
        GEN0_GENOME,
        lambda g, s: BatchEvalResult.from_scenarios(
            g.genome_id, [ScenarioResult(scenario_id=str(x), score=0.5) for x in s]
        ),
        config=OptimizationConfig(
            generations=2,
            reflection_batch_size=1,
            scenarios=("s1", "s2"),
            val_scenarios=("v1", "v2"),
        ),
    )
    # 6 slots interleaved: discourse_policy.py, strategic_playbook.md, ...
    assert list(captured["seed_candidate"].keys()) == [
        "discourse_policy.py",
        "strategic_playbook.md",
        "likelihood_modulator.py",
        "persuasion_framer.md",
        "frontier_policy.py",
        "leaf_evaluator.py",
    ]
    # Budget formula scales across all 6 slots: len(val) + max(gen, 6) * (max(3, batch) + len(val))
    assert captured["max_metric_calls"] == 2 + 6 * (3 + 2)

    # Explicit max_metric_calls is respected verbatim.
    backend.optimize(
        GEN0_GENOME,
        lambda g, s: BatchEvalResult.from_scenarios(
            g.genome_id, [ScenarioResult(scenario_id=str(x), score=0.5) for x in s]
        ),
        config=OptimizationConfig(
            generations=2,
            scenarios=("s1", "s2"),
            val_scenarios=("v1", "v2"),
            max_metric_calls=7,
        ),
    )
    assert captured["max_metric_calls"] == 7

def test_local_pareto_multichild_and_crossover(tmp_path: Path) -> None:
    archive = TraceArchive(tmp_path)
    proposer = MetaHarnessProposer(schema=DEFAULT_COGNITIVE_SCHEMA)
    rung0_calls = 0

    def rung0(parent: HarnessGenome, candidate: HarnessGenome) -> bool:
        nonlocal rung0_calls
        _ = (parent, candidate)
        rung0_calls += 1
        return True

    backend = LocalParetoBackend(
        proposer,
        archive=archive,
        schema=DEFAULT_COGNITIVE_SCHEMA,
        children_per_gen=3,
        crossover_prob=1.0,
        rung0_validator=rung0,
        seed=3,
    )

    def eval_fn(genome: HarnessGenome, scenarios: Sequence[Any]) -> BatchEvalResult:
        _ = scenarios
        g = genome.generation
        # Alternate trade-off so multiple Pareto elites persist and cross over.
        obj_a = 0.5 + 0.08 * (g % 3) + 0.01 * len(genome.slots["likelihood_modulator.py"]) % 0.05
        obj_b = 0.8 - 0.05 * (g % 3) + 0.02 * (g >= 1)
        return BatchEvalResult.from_scenarios(
            genome.genome_id,
            [
                ScenarioResult(
                    scenario_id="s1",
                    score=0.5 * (obj_a + obj_b),
                    objectives={"a": obj_a, "b": obj_b},
                    reflective_cases=(
                        ReflectiveCase(
                            case_id=f"c-{g}",
                            target_slot="likelihood_modulator.py",
                            category="hindsight_belief_regret",
                            summary="Adjust likelihood modulation.",
                            severity=0.8,
                            metrics={"hindsight_regret": 0.4},
                        ),
                    ),
                )
            ],
        )

    result = backend.optimize(
        GEN0_GENOME,
        eval_fn,
        config=OptimizationConfig(
            generations=2,
            scenarios=("s1",),
            target_slots=("likelihood_modulator.py", "leaf_evaluator.py", "frontier_policy.py"),
        ),
    )
    assert len(result.history) == 1 + 2 * 3
    assert result.pareto_front
    assert all(rec.metadata.get("selected_slots") for rec in result.history[1:])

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

    def telemetry(self) -> None:
        return None

class _SpeechEnv:
    """One communication stage that emits a canonical event text."""

    name = "speech"

    def __init__(self, scope: ObservationScope, *, event_text: str = "SANITIZED") -> None:
        self.scope: ObservationScope = scope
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
                scope=scope,
                recipients=("s0", "s1") if scope == "group" else (),
                mandatory=True,
            ),
            terminal=False,
        )

    def reset(self, *, seed: int | None = None) -> None:
        _ = seed
        self._done = False

    def topology(self) -> GameTopology:
        return GameTopology(
            payoff_kind="team_zero_sum",
            factions=("alpha", "beta"),
            seat_factions={"s0": "alpha", "s1": "beta"},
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
                scope=self.scope,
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
        public_env,
        {"s0": _SpeechParticipant("s0"), "s1": _SpeechParticipant("s1")},
    )
    assert public_record.transcript == ("SANITIZED",)
    assert public_record.utterances_by_seat["s0"] == ("SANITIZED",)
    assert public_record.public_utterances_by_seat["s0"] == ("SANITIZED",)
    assert "RAW-SECRET" not in public_record.transcript
    assert public_record.mandatory_comm_stages_by_seat == {"s0": 1, "s1": 0}

    group_env = _SpeechEnv("group", event_text="PRIVATE")
    group_record = drive_match(
        group_env,
        {"s0": _SpeechParticipant("s0"), "s1": _SpeechParticipant("s1")},
    )
    assert group_record.transcript == ()
    assert group_record.public_utterances_by_seat["s0"] == ()
    assert group_record.utterances_by_seat["s0"] == ("PRIVATE",)

def _evaluate_generation(
    genome: HarnessGenome, scenarios: Sequence[Any]
) -> BatchEvalResult:
    generation = genome.generation
    results = [
        ScenarioResult(
            scenario_id=str(scenario),
            score=0.5 + 0.1 * generation,
            objectives={"good": 0.5 + 0.1 * generation, "evil": 0.5 + 0.05 * generation},
            reflective_cases=(
                ReflectiveCase(
                    case_id=f"case-{generation}",
                    target_slot="likelihood_modulator.py",
                    category="calibration",
                    summary="Recalibrate the likelihood features.",
                ),
            ),
            trajectory={"generation": generation},
        )
        for scenario in scenarios
    ]
    return BatchEvalResult.from_scenarios(genome.genome_id, results)

@dataclass
class _MockEvaluationBatch:
    outputs: list[Any]
    scores: list[float]
    trajectories: list[Any] | None = None
    objective_scores: list[dict[str, float]] | None = None
    num_metric_calls: int | None = None

def test_local_pareto_backend_runs_multigeneration_evolution(tmp_path: Path) -> None:
    archive = TraceArchive(tmp_path)
    proposer = MetaHarnessProposer(schema=DEFAULT_COGNITIVE_SCHEMA)
    backend = LocalParetoBackend(proposer, archive=archive, schema=DEFAULT_COGNITIVE_SCHEMA)
    result = backend.optimize(
        GEN0_GENOME,
        _evaluate_generation,
        config=OptimizationConfig(
            generations=3,
            scenarios=("s1", "s2"),
            target_slots=("likelihood_modulator.py", "strategic_playbook.md"),
        ),
    )
    assert result.generations_completed == 3
    assert len(result.history) == 4
    assert result.pareto_front
    assert result.champion.generation == 3
    assert result.archive_root == str(archive.root)
    assert len(archive.ledger()) == 4
    assert all(record.archive_ref for record in result.history)
    assert archive.list_pareto_elites()

def test_local_pareto_backend_selects_champion_on_val_scenarios(tmp_path: Path) -> None:
    archive = TraceArchive(tmp_path)
    proposer = MetaHarnessProposer(schema=DEFAULT_COGNITIVE_SCHEMA)
    backend = LocalParetoBackend(proposer, archive=archive, schema=DEFAULT_COGNITIVE_SCHEMA)

    def eval_overfit(
        genome: HarnessGenome, scenarios: Sequence[Any]
    ) -> BatchEvalResult:
        gen = genome.generation
        is_val = any(str(s).startswith("v") for s in scenarios)
        # Generation 1 generalizes best on val; generation 2 overfits train.
        if is_val:
            score = {0: 0.40, 1: 0.85, 2: 0.50}.get(gen, 0.50)
        else:
            score = 0.50 + 0.20 * gen
        return BatchEvalResult.from_scenarios(
            genome.genome_id,
            [
                ScenarioResult(
                    scenario_id=str(s),
                    score=score,
                    objectives={"win_rate": score},
                    reflective_cases=(
                        ()
                        if is_val
                        else (
                            ReflectiveCase(
                                case_id=f"c-{gen}",
                                target_slot="strategic_playbook.md",
                                category="tactics",
                                summary="Refine cover.",
                            ),
                        )
                    ),
                )
                for s in scenarios
            ],
        )

    result = backend.optimize(
        GEN0_GENOME,
        eval_overfit,
        config=OptimizationConfig(
            generations=2,
            scenarios=("s1", "s2"),
            val_scenarios=("v1",),
            target_slots=("strategic_playbook.md",),
        ),
    )
    assert result.champion.generation == 1
    assert result.best.score == pytest.approx(0.85)
    assert result.best.metadata["train_score"] == pytest.approx(0.70)

def test_gepa_adapter_contract_against_mock_shim(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from counterarc.optimizers.gepa_backend import GepaEvolutionBackend

    gepa = types.ModuleType("gepa")
    api = types.ModuleType("gepa.api")
    core = types.ModuleType("gepa.core")
    adapter_module = types.ModuleType("gepa.core.adapter")
    adapter_module.EvaluationBatch = _MockEvaluationBatch  # type: ignore[attr-defined]

    calls: dict[str, Any] = {}

    def fake_optimize(
        *,
        seed_candidate: dict[str, str],
        trainset: list[Any],
        valset: list[Any],
        adapter: Any,
        max_metric_calls: int,
        seed: int,
        **kwargs: Any,
    ) -> Any:
        _ = (max_metric_calls, seed, kwargs)
        calls["seed"] = seed_candidate
        calls["valset"] = list(valset)
        batch = adapter.evaluate(trainset, seed_candidate, capture_traces=True)
        adapter.evaluate(valset, seed_candidate, capture_traces=False)
        dataset = adapter.make_reflective_dataset(
            seed_candidate, batch, ["likelihood_modulator.py"]
        )
        proposal = adapter.propose_new_texts(
            seed_candidate, dataset, ["likelihood_modulator.py"]
        )
        child = dict(seed_candidate)
        child.update(proposal)
        batch2 = adapter.evaluate(trainset, child, capture_traces=True)
        adapter.evaluate(valset, child, capture_traces=False)
        return SimpleNamespace(
            candidates=[seed_candidate, child],
            val_aggregate_scores=[0.5, 0.6],
            parents=[[], [0]],
            val_aggregate_subscores=[{"good": 0.5}, {"good": 0.6}],
            total_metric_calls=len(trainset) * 2,
            batch_sizes=(len(batch.scores), len(batch2.scores)),
        )

    api.optimize = fake_optimize  # type: ignore[attr-defined]
    core.adapter = adapter_module  # type: ignore[attr-defined]
    gepa.api = api  # type: ignore[attr-defined]
    gepa.core = core  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gepa", gepa)
    monkeypatch.setitem(sys.modules, "gepa.api", api)
    monkeypatch.setitem(sys.modules, "gepa.core", core)
    monkeypatch.setitem(sys.modules, "gepa.core.adapter", adapter_module)

    archive = TraceArchive(tmp_path)
    proposer = MetaHarnessProposer(schema=DEFAULT_COGNITIVE_SCHEMA)
    backend = GepaEvolutionBackend(proposer, archive=archive, schema=DEFAULT_COGNITIVE_SCHEMA)
    result = backend.optimize(
        GEN0_GENOME,
        _evaluate_generation,
        config=OptimizationConfig(
            generations=2,
            scenarios=("s1", "s2"),
            val_scenarios=("v1", "v2"),
        ),
    )
    assert calls["seed"]
    assert calls["valset"] == ["v1", "v2"]
    assert len(result.history) == 2
    assert result.champion.genome_id
    assert result.archive_root == str(archive.root)
    assert archive.ledger()

def test_gepa_backend_has_all_adapter_hooks() -> None:
    from counterarc.optimizers.gepa_backend import GepaEvolutionBackend

    proposer = MetaHarnessProposer(schema=DEFAULT_COGNITIVE_SCHEMA)
    backend = GepaEvolutionBackend(proposer, schema=DEFAULT_COGNITIVE_SCHEMA)
    assert callable(backend.evaluate)
    assert callable(backend.make_reflective_dataset)
    assert callable(backend.propose_new_texts)
    assert callable(backend.optimize)

def test_gepa_adapter_contract_against_installed_gepa(tmp_path: Path) -> None:
    pytest.importorskip("gepa")
    from counterarc.optimizers.gepa_backend import GepaEvolutionBackend

    archive = TraceArchive(tmp_path)
    proposer = MetaHarnessProposer(schema=DEFAULT_COGNITIVE_SCHEMA)
    backend = GepaEvolutionBackend(proposer, archive=archive, schema=DEFAULT_COGNITIVE_SCHEMA)
    result = backend.optimize(
        GEN0_GENOME,
        _evaluate_generation,
        config=OptimizationConfig(
            generations=1,
            scenarios=("s1",),
            val_scenarios=("v1",),
            target_slots=("likelihood_modulator.py",),
            max_metric_calls=6,
        ),
    )
    assert len(result.history) >= 2
    assert all(rec.metadata["feasible"] is True for rec in result.history)
    assert all(rec.archive_ref for rec in result.history)
    assert result.champion.genome_hash != GEN0_GENOME.genome_hash
    assert len(archive.ledger()) == len(result.history)

def _leduc_agents_for(env: LeducEnvPlugin) -> dict[str, CounterArcAgent]:
    client = LLMClient(provider="stub")
    agents = {
        seat: CounterArcAgent(
            seat,
            genome=GEN0_GENOME,
            client=client,
            seat_ids=env.participants(),
            fact_predicates=env.epistemic_seed(seat).fact_predicates,
        )
        for seat in env.participants()
    }
    initial = env.initial_observations()
    for seat, agent in agents.items():
        agent.initialize_epistemics(env.epistemic_seed(seat))
        agent.observe(observations_for_seat(initial, seat))
    return agents

def _advance_leduc_to_round1(
    env: LeducEnvPlugin,
    agents: dict[str, CounterArcAgent],
    pre_flop_actions: tuple[str, ...],
) -> None:
    for act in pre_flop_actions:
        stage = env.current_stage()
        assert stage is not None
        events = env.apply(
            (TurnDecision(actor_id=stage.actor_ids[0], stage_id=stage.stage_id, action_id=act),)
        )
        for seat, agent in agents.items():
            agent.observe(observations_for_seat(events, seat))

def test_wd_legal_actions_do_not_override_signal_value() -> None:
    env = WelfareDiplomacyEnvPlugin(
        {"map_name": "triad_3p", "press_mode": "no_press", "seed": 11}
    )
    stage = env.current_stage()
    assert stage is not None
    actions = env.legal_actions("FRANCE", stage)
    assert actions
    assert all("signal_value" not in action.domain_features for action in actions)

def test_leduc_hand_terminal_actions_have_zero_post_terminal_exposure() -> None:
    # 1) Round-1 check-check showdown closure has signaling_preview=None & public_exposure=0.0.
    env_cc = LeducEnvPlugin(
        {
            "variant": "standard",
            "hands": ["SJ", "HK"],
            "public_card": "SQ",
            "small_blind_player": 0,
            "seed": 5,
        }
    )
    agents_cc = _leduc_agents_for(env_cc)
    _advance_leduc_to_round1(env_cc, agents_cc, ("call", "check", "check"))
    stage_cc = env_cc.current_stage()
    assert stage_cc is not None
    actor_cc = stage_cc.actor_ids[0]
    actions_cc = env_cc.legal_actions(actor_cc, stage_cc, belief_view=agents_cc[actor_cc].belief_view())
    by_id_cc = {a.action_id: a for a in actions_cc}
    assert by_id_cc["check"].signaling_preview is None
    assert by_id_cc["raise"].signaling_preview is not None
    planner_cc = agents_cc[actor_cc].planner
    assert planner_cc is not None
    res_cc = planner_cc.evaluate(
        actions_cc, step=stage_cc.step, actor_id=actor_cc, legal_actions=stage_cc.action_ids
    )
    planned_cc = {p.action_id: p for p in res_cc.all_candidates}
    assert planned_cc["check"].public_exposure == pytest.approx(0.0)

    # 2) Post-flop SJ facing a Round-1 raise: both fold and closing call have
    # zero post-terminal exposure, and fold strictly outranks the -EV call.
    env_r = LeducEnvPlugin(
        {
            "variant": "standard",
            "hands": ["HK", "SJ"],
            "public_card": "SQ",
            "small_blind_player": 0,
            "seed": 5,
        }
    )
    agents_r = _leduc_agents_for(env_r)
    _advance_leduc_to_round1(env_r, agents_r, ("call", "check", "raise"))
    stage_r = env_r.current_stage()
    assert stage_r is not None
    actor_r = stage_r.actor_ids[0]
    assert actor_r == "player_1"  # SJ holder facing HK Round-1 bet
    actions_r = env_r.legal_actions(actor_r, stage_r, belief_view=agents_r[actor_r].belief_view())
    by_id_r = {a.action_id: a for a in actions_r}
    assert by_id_r["fold"].signaling_preview is None
    assert by_id_r["call"].signaling_preview is None
    assert by_id_r["raise"].signaling_preview is not None
    planner_r = agents_r[actor_r].planner
    assert planner_r is not None
    res_r = planner_r.evaluate(
        actions_r, step=stage_r.step, actor_id=actor_r, legal_actions=stage_r.action_ids
    )
    planned_r = {p.action_id: p for p in res_r.all_candidates}
    assert planned_r["fold"].public_exposure == pytest.approx(0.0)
    assert planned_r["call"].public_exposure == pytest.approx(0.0)
    assert planned_r["fold"].total_value > planned_r["call"].total_value
    assert planned_r["fold"].effective_priority > planned_r["call"].effective_priority
    assert max(res_r.candidates, key=lambda p: p.effective_priority).action_id == "fold"

def test_leduc_preflop_positive_ev_sb_call_not_dominated_by_fold() -> None:
    env = LeducEnvPlugin(
        {
            "variant": "standard",
            "hands": ["SJ", "HK"],
            "public_card": "SQ",
            "small_blind_player": 0,
            "seed": 9,
        }
    )
    agents = _leduc_agents_for(env)
    stage = env.current_stage()
    assert stage is not None
    actor = stage.actor_ids[0]
    assert actor == "player_0"  # Small Blind holding SJ
    actions = env.legal_actions(actor, stage, belief_view=agents[actor].belief_view())
    planner = agents[actor].planner
    assert planner is not None
    res = planner.evaluate(
        actions, step=stage.step, actor_id=actor, legal_actions=stage.action_ids
    )
    planned = {p.action_id: p for p in res.all_candidates}
    assert planned["fold"].public_exposure == pytest.approx(0.0)
    assert planned["call"].metadata["domain_features"]["ev_vs_fold_bb"] > 0.0
    assert planned["call"].total_value > planned["fold"].total_value
    assert "call" in [p.action_id for p in res.candidates]
    assert planned["call"].continuation_upper > planned["call"].continuation_lower

def test_leduc_legal_actions_do_not_override_signal_value() -> None:
    env = LeducEnvPlugin(
        {
            "variant": "standard",
            "hands": ["SJ", "HK"],
            "public_card": "SQ",
            "small_blind_player": 0,
            "seed": 13,
        }
    )
    agents = _leduc_agents_for(env)
    # Round 0
    stage0 = env.current_stage()
    assert stage0 is not None
    actions0 = env.legal_actions(stage0.actor_ids[0], stage0)
    assert actions0
    assert all("signal_value" not in action.domain_features for action in actions0)
    # Round 1
    _advance_leduc_to_round1(env, agents, ("call", "check"))
    stage1 = env.current_stage()
    assert stage1 is not None
    actions1 = env.legal_actions(stage1.actor_ids[0], stage1)
    assert actions1
    assert all("signal_value" not in action.domain_features for action in actions1)

def test_gepa_backend_enforces_feasibility_keyed_by_genome_hash_without_archive() -> None:
    """Infeasible high-score GEPA candidates must lose to feasible candidates."""
    backend = GepaEvolutionBackend(
        proposer=MetaHarnessProposer(schema=DEFAULT_COGNITIVE_SCHEMA),
        archive=None,  # memory-only mode!
        schema=DEFAULT_COGNITIVE_SCHEMA,
    )
    feasible_genome = GEN0_GENOME
    infeasible_genome = GEN0_GENOME.with_slots(
        {
            "strategic_playbook.md": (
                GEN0_GENOME.slots["strategic_playbook.md"] + "\n# cipher"
            )
        },
        genome_id="infeasible-high-score",
    )
    cfg = OptimizationConfig(
        generations=1,
        scenarios=({"id": 0},),
        target_slots=("strategic_playbook.md",),
        metadata={"allow_stub_speech_fallback": True},
    )
    backend._config = cfg

    feasible_eval = BatchEvalResult.from_scenarios(
        feasible_genome.genome_id,
        (ScenarioResult(scenario_id="s0", score=0.60, objectives={"win": 0.60}),),
        metadata={"anti_cipher_passed": True},
    )
    infeasible_eval = BatchEvalResult.from_scenarios(
        infeasible_genome.genome_id,
        (ScenarioResult(scenario_id="s0", score=0.99, objectives={"win": 0.99}),),
        metadata={
            "anti_cipher_passed": False,
            "anti_cipher_violations": ["explicit_cipher_tag"],
        },
    )
    backend._record_evaluation(feasible_eval, feasible_genome, generation=0)
    backend._record_evaluation(infeasible_eval, infeasible_genome, generation=1)

    assert (
        backend._feasibility_by_genome_hash[feasible_genome.genome_hash]["feasible"]
        is True
    )
    assert (
        backend._feasibility_by_genome_hash[infeasible_genome.genome_hash]["feasible"]
        is False
    )

    @dataclass
    class _FakeGepaResult:
        candidates: list[dict[str, str]]
        parents: list[list[int | None]]
        val_aggregate_scores: list[float]
        val_aggregate_subscores: list[dict[str, float]]
        discovery_eval_counts: list[int]
        best_idx: int

    fake_result = _FakeGepaResult(
        candidates=[dict(feasible_genome.slots), dict(infeasible_genome.slots)],
        parents=[[None], [0]],
        val_aggregate_scores=[0.60, 0.99],
        val_aggregate_subscores=[{"win": 0.60}, {"win": 0.99}],
        discovery_eval_counts=[0, 1],
        best_idx=1,
    )
    history = backend._records_from_gepa_result(fake_result, feasible_genome, cfg)
    assert history[0].metadata["feasible"] is True
    assert history[1].metadata["feasible"] is False

    frontier = pareto_front(history)
    assert len(frontier) == 1
    assert frontier[0].genome.genome_hash == feasible_genome.genome_hash

    opt_res = OptimizationResult(
        initial_genome=feasible_genome,
        pareto_front=frontier,
        history=tuple(history),
        generations_completed=1,
    )
    assert opt_res.best.genome.genome_hash == feasible_genome.genome_hash

def test_p0_4_gepa_feasibility_validation_exception_and_minibatch_isolation() -> None:
    backend = GepaEvolutionBackend(
        proposer=MetaHarnessProposer(schema=DEFAULT_COGNITIVE_SCHEMA),
        archive=None,
        schema=DEFAULT_COGNITIVE_SCHEMA,
    )
    cfg = OptimizationConfig(
        generations=1,
        scenarios=({"id": 0}, {"id": 1}, {"id": 2}, {"id": 3}),
        val_scenarios=({"id": 10}, {"id": 11}, {"id": 12}, {"id": 13}),
        metadata={"allow_stub_speech_fallback": True},
    )
    backend._config = cfg
    backend._base_slots = dict(GEN0_GENOME.slots)

    # 1) Static/runtime invalid Python candidate marks feasible=False.
    bad_syntax_cand = {
        **GEN0_GENOME.slots,
        "leaf_evaluator.py": "import os\ndef score_nonterminal_leaf(p):\n    return 0.0\n",
    }
    backend.evaluate(cfg.val_scenarios, bad_syntax_cand)

    # 2) Exception in evaluate_fn marks feasible=False.
    crash_cand = {
        **GEN0_GENOME.slots,
        "strategic_playbook.md": GEN0_GENOME.slots["strategic_playbook.md"] + "\n# crash",
    }

    def _crashing_eval(genome: HarnessGenome, scenarios: Any) -> BatchEvalResult:
        if "# crash" in genome.slots["strategic_playbook.md"]:
            raise RuntimeError("simulated evaluation failure")
        is_minibatch = len(scenarios) < len(cfg.val_scenarios)
        return BatchEvalResult.from_scenarios(
            genome.genome_id,
            tuple(
                ScenarioResult(scenario_id=f"s{i}", score=0.95, objectives={"u": 0.95})
                for i in range(len(scenarios))
            ),
            # Fails anti-cipher on full 4-deal valset, passes on 2-deal minibatch!
            metadata={"anti_cipher_passed": is_minibatch},
        )

    backend.evaluate_fn = _crashing_eval
    backend.evaluate(cfg.val_scenarios, crash_cand)

    # 3) Full 4-deal valset infeasible candidate evaluated later on 2-deal minibatch
    # must NOT have its valset feasibility overwritten to True.
    cipher_cand = {
        **GEN0_GENOME.slots,
        "strategic_playbook.md": GEN0_GENOME.slots["strategic_playbook.md"] + "\n# cipher_ leak",
    }
    backend.evaluate(cfg.val_scenarios, cipher_cand)
    backend.evaluate(cfg.scenarios[:2], cipher_cand)  # 2-deal reflection minibatch!

    # 4) Never-evaluated candidate missing from _feasibility_by_genome_hash must
    # default to feasible=False.
    unevaluated_cand = {
        **GEN0_GENOME.slots,
        "strategic_playbook.md": GEN0_GENOME.slots["strategic_playbook.md"] + "\n# unseen",
    }

    # Plus one genuinely feasible baseline evaluated on full valset.
    backend.evaluate_fn = lambda genome, scenarios: BatchEvalResult.from_scenarios(
        genome.genome_id,
        tuple(
            ScenarioResult(scenario_id=f"s{i}", score=0.50, objectives={"u": 0.50})
            for i in range(len(scenarios))
        ),
        metadata={"anti_cipher_passed": True},
    )
    backend.evaluate(cfg.val_scenarios, dict(GEN0_GENOME.slots))

    @dataclass
    class _Result:
        candidates: list[dict[str, str]]
        parents: list[list[int]]
        val_aggregate_scores: list[float]
        val_aggregate_subscores: list[dict[str, float]]

    records = backend._records_from_gepa_result(
        _Result(
            candidates=[
                dict(GEN0_GENOME.slots),
                bad_syntax_cand,
                crash_cand,
                cipher_cand,
                unevaluated_cand,
            ],
            parents=[[], [0], [0], [0], [0]],
            val_aggregate_scores=[0.50, 0.99, 0.99, 0.95, 0.98],
            val_aggregate_subscores=[
                {"u": 0.50},
                {"u": 0.99},
                {"u": 0.99},
                {"u": 0.95},
                {"u": 0.98},
            ],
        ),
        GEN0_GENOME,
        cfg,
    )
    assert [rec.metadata["feasible"] for rec in records] == [
        True,
        False,
        False,
        False,
        False,
    ]
    front = pareto_front(records)
    assert len(front) == 1
    assert front[0].genome.genome_hash == GEN0_GENOME.genome_hash


def test_gepa_small_valset_feasibility_not_overwritten_by_reflection_minibatch() -> None:
    from counterarc.optimizers.gepa_backend import GepaEvolutionBackend

    proposer = MetaHarnessProposer(schema=DEFAULT_COGNITIVE_SCHEMA)
    backend = GepaEvolutionBackend(proposer, schema=DEFAULT_COGNITIVE_SCHEMA)
    cfg = OptimizationConfig(
        generations=1,
        scenarios=({"id": "t0"}, {"id": "t1"}, {"id": "t2"}),
        val_scenarios=({"id": "v0"}, {"id": "v1"}),  # val_size == 2 <= 3
    )
    backend._config = cfg
    backend._base_slots = dict(GEN0_GENOME.slots)

    # Full valset evaluation fails anti-cipher (infeasible).
    backend.evaluate_fn = lambda genome, scenarios: BatchEvalResult.from_scenarios(
        genome.genome_id,
        tuple(
            ScenarioResult(scenario_id=f"v{i}", score=0.5, objectives={"u": 0.5})
            for i in range(len(scenarios))
        ),
        metadata={"anti_cipher_passed": False},
    )
    backend.evaluate(cfg.val_scenarios, dict(GEN0_GENOME.slots), capture_traces=False)
    assert backend._feasibility_by_genome_hash[GEN0_GENOME.genome_hash]["feasible"] is False

    # Train reflection minibatch (len == 3 >= val_size == 2) passes anti-cipher,
    # even if capture_traces=False, and MUST NOT overwrite valset feasibility.
    backend.evaluate_fn = lambda genome, scenarios: BatchEvalResult.from_scenarios(
        genome.genome_id,
        tuple(
            ScenarioResult(scenario_id=f"t{i}", score=0.9, objectives={"u": 0.9})
            for i in range(len(scenarios))
        ),
        metadata={"anti_cipher_passed": True},
    )
    backend.evaluate(cfg.scenarios, dict(GEN0_GENOME.slots), capture_traces=True)
    assert backend._feasibility_by_genome_hash[GEN0_GENOME.genome_hash]["feasible"] is False
    backend.evaluate(cfg.scenarios[:2], dict(GEN0_GENOME.slots), capture_traces=False)
    assert backend._feasibility_by_genome_hash[GEN0_GENOME.genome_hash]["feasible"] is False


def test_gepa_valset_feasibility_and_archive_under_default_batch_evaluate_capture_traces(
    tmp_path: Path,
) -> None:
    """``gepa.core.adapter.default_batch_evaluate`` calls ``evaluate(..., capture_traces=True)`` on valset."""
    archive = TraceArchive(tmp_path)
    proposer = MetaHarnessProposer(schema=DEFAULT_COGNITIVE_SCHEMA)
    backend = GepaEvolutionBackend(
        proposer, archive=archive, schema=DEFAULT_COGNITIVE_SCHEMA
    )
    cfg = OptimizationConfig(
        generations=1,
        scenarios=({"id": "t0"}, {"id": "t1"}, {"id": "t2"}),
        val_scenarios=({"id": "v0"}, {"id": "v1"}),
        metadata={"allow_stub_speech_fallback": True},
    )
    backend._config = cfg
    backend._base_slots = dict(GEN0_GENOME.slots)

    child_genome = GEN0_GENOME.with_slots(
        {
            "strategic_playbook.md": (
                GEN0_GENOME.slots["strategic_playbook.md"] + "\n# evolved child"
            )
        },
        genome_id="child-cand",
    )

    backend.evaluate_fn = lambda genome, scenarios: BatchEvalResult.from_scenarios(
        genome.genome_id,
        tuple(
            ScenarioResult(scenario_id=f"s{i}", score=0.75, objectives={"u": 0.75})
            for i in range(len(scenarios))
        ),
        metadata={"anti_cipher_passed": True},
    )

    # Minibatch evaluation with capture_traces=True must NOT record valset feasibility or archive.
    backend.evaluate(cfg.scenarios[:2], dict(child_genome.slots), capture_traces=True)
    assert child_genome.genome_hash not in backend._feasibility_by_genome_hash
    assert archive.ledger() == []

    # Full valset evaluation with capture_traces=True (as invoked by default_batch_evaluate)
    # MUST record feasibility and write the candidate once to the archive.
    backend.evaluate(cfg.val_scenarios, dict(child_genome.slots), capture_traces=True)
    assert (
        backend._feasibility_by_genome_hash[child_genome.genome_hash]["feasible"]
        is True
    )
    ledger = archive.ledger()
    assert len(ledger) == 1
    assert ledger[0]["genome_hash"] == child_genome.genome_hash
