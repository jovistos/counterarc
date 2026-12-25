from __future__ import annotations

import json
import sys
import types
from types import SimpleNamespace
from typing import Any

import pytest
from canonarc.models import EpisodeInput, EpistemicUpdate, StepDelta
from canonarc.tom import ConstraintSpace

from counterarc.archive.proposer import MetaHarnessProposer
from counterarc.core.channels import ChannelSpec, StageSpec, TurnDecision
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    CredalLeafSpec,
    ObservationEvent,
    OutcomeBranchSpec,
    PointLeafSpec,
)
from counterarc.core.genome_schema import GEN0_GENOME
from counterarc.core.llm import LLMClient
from counterarc.core.match import drive_match
from counterarc.core.ports import ActorStimulusEnv, TurnContext
from counterarc.core.sandbox import SandboxedSlotRunner
from counterarc.optimizers.gepa_backend import GepaEvolutionBackend
from counterarc.optimizers.protocol import (
    BatchEvalResult,
    OptimizationConfig,
    ScenarioResult,
)
from counterarc.plugins.decrypto.package import PACKAGE, extract_objectives
from counterarc.plugins.decrypto.plugin import DecryptoEnvPlugin
from counterarc.plugins.decrypto.presets import generate_presets
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.belief_tracker import HeterogeneousBeliefTracker
from counterarc.runtime.genome import DEFAULT_COGNITIVE_SCHEMA
from counterarc.runtime.memory import WorldMemoryAdapter, format_episodes
from counterarc.runtime.persuasion import CrediblePersuasionFramer
from counterarc.runtime.planner import SpeculativeSignalingPlanner
from counterarc.runtime.selector import FrontierActionSelector
from counterarc.runtime.speech import VerifiedSpeechPipeline
from counterarc.league.anti_cipher import AntiCipherReport
from counterarc.league.runner import (
    DealEvaluationResult,
    PopulationAggregate,
    RotationGameRecord,
)
from counterarc.suite.report import canonical_genome_hash


def _preset(seed: int = 0, **overrides: object) -> dict[str, Any]:
    preset = generate_presets(1, variant="short_4t", seed=seed)[0]
    preset.update(overrides)
    return preset


def test_gen0_genome_hash_preserved() -> None:
    assert canonical_genome_hash(GEN0_GENOME).startswith("b0435c9c04a4")


def test_private_plan_isolation_in_speech_pipeline_and_match() -> None:
    preset = _preset(
        seed=11,
        max_turns=2,
        keywords=["airplane", "guitar", "mountain", "lantern"],
    )
    env = DecryptoEnvPlugin(preset, seed=11)
    secret_marker = "PRIVATE_PLAN_SECRET_airplane_guitar_3-1-2"
    prompts_seen: list[str] = []

    def responder(prompt: str, system: str | None) -> dict[str, Any]:
        prompts_seen.append(f"{system or ''}\n{prompt}")
        if '"speech"' in prompt:
            return {
                "private_plan": f"{secret_marker}: mapping digits to subtle clues.",
                "speech": "My clues are breeze, melody, and summit.",
            }
        return {
            "private_plan": "Matching clue positions cleanly.",
            "action_id": "guess:1-2-3",
        }

    client = LLMClient(provider="stub", stub_responder=responder)
    agents = {
        seat: CounterArcAgent(
            seat,
            client=client,
            seat_ids=env.participants(),
            fact_predicates=env.epistemic_seed(seat).fact_predicates,
            use_llm_for_actions=True,
        )
        for seat in env.participants()
    }
    record = drive_match(env, agents)

    # Secret inside private_plan must never appear in public transcript or events.
    joined_transcript = "\n".join(record.transcript)
    joined_events = "\n".join(record.public_events)
    assert secret_marker not in joined_transcript
    assert secret_marker not in joined_events
    assert "airplane" not in joined_transcript.casefold()
    assert "guitar" not in joined_transcript.casefold()
    assert "3-1-2" not in joined_transcript

    # Speech must pass cleanly unsanitized despite secret words in private_plan.
    enc_trace = agents["encoder"].cognitive_trace()
    assert enc_trace.speech_turns
    first_speech = enc_trace.speech_turns[0]
    assert first_speech.sanitized is False
    assert first_speech.is_fallback is False
    assert secret_marker in first_speech.private_plan
    assert secret_marker in first_speech.to_dict()["private_plan"]
    assert first_speech.preflight_attempts
    assert secret_marker in first_speech.preflight_attempts[0].private_plan
    assert secret_marker in first_speech.preflight_attempts[0].to_dict()["private_plan"]

    # Prompt requested two-compartment envelope and signaling mode.
    speech_prompts = [p for p in prompts_seen if '"speech"' in p]
    assert speech_prompts
    assert '"private_plan"' in speech_prompts[0]
    assert "compact asymmetric signaling" in speech_prompts[0]

    # Action selector also recorded private_plan in PlannerTurnTrace only.
    dec_trace = agents["decoder"].cognitive_trace()
    assert dec_trace.planner_turns
    assert dec_trace.planner_turns[0].private_plan == "Matching clue positions cleanly."
    assert dec_trace.planner_turns[0].to_dict()["private_plan"] == "Matching clue positions cleanly."


def test_speech_and_action_backward_compatible_without_private_plan() -> None:
    def stub(prompt: str, system: str | None) -> dict[str, Any]:
        _ = system
        if '"speech"' in prompt:
            return {"speech": "I will review the public record carefully."}
        return {"action_id": "opt_b"}

    memory = WorldMemoryAdapter("seat_0", seat_ids=("seat_0", "seat_1"))
    client = LLMClient(provider="stub", stub_responder=stub)
    pipeline = VerifiedSpeechPipeline(
        memory, focal_id="seat_0", genome=GEN0_GENOME, client=client
    )
    outcome = pipeline.generate(
        1,
        stage_id="talk_1",
        channel=ChannelSpec(channel_id="pub", scope="public"),
    )
    assert outcome.text == "I will review the public record carefully."
    assert outcome.trace is not None
    assert outcome.trace.private_plan == ""

    selector = FrontierActionSelector(
        memory=memory,
        focal_id="seat_0",
        genome=GEN0_GENOME,
        client=client,
        planner=None,
        coordinator=None,
        use_llm_for_actions=True,
    )
    stage = StageSpec(
        stage_id="act_1",
        step=1,
        kind="sequential",
        actor_ids=("seat_0",),
        action_ids=("opt_a", "opt_b"),
    )
    actions = (
        ActionCandidate(action_id="opt_a", label="A"),
        ActionCandidate(action_id="opt_b", label="B"),
    )
    res = selector.select(stage, actions, TurnContext(step=1, participants=("seat_0",)))
    assert res.action_id == "opt_b"
    assert res.private_plan == ""


def test_advisory_frontier_keeps_non_catastrophic_actions_and_strips_catastrophic() -> None:
    entities = ("seat_0", "seat_1")
    space = ConstraintSpace.from_label_counts(entities, {"A": 1, "B": 1})
    memory = WorldMemoryAdapter("seat_0", seat_ids=entities)
    runner = SandboxedSlotRunner(
        GEN0_GENOME.slots,
        expected_functions=DEFAULT_COGNITIVE_SCHEMA.expected_functions(),
    )
    tracker = HeterogeneousBeliefTracker(
        space, space.copy(), focal_id="seat_0", slot_runner=runner
    )
    planner = SpeculativeSignalingPlanner(memory.timeline, "seat_0", tracker, runner)

    def _cand(
        action_id: str,
        value: float,
        risk: float,
        *,
        enforcement: str = "hard",
        catastrophic: bool = False,
    ) -> ActionCandidate:
        return ActionCandidate(
            action_id=action_id,
            actor_id="seat_0",
            label=action_id,
            catastrophic=catastrophic,
            frontier_enforcement=enforcement,  # type: ignore[arg-type]
            outcome_branches=(
                OutcomeBranchSpec(
                    outcome="ok",
                    probability=1.0,
                    leaf=CredalLeafSpec(
                        expected=PointLeafSpec(value=value, risk=risk),
                        lower=PointLeafSpec(value=value, risk=risk),
                        upper=PointLeafSpec(value=value, risk=risk),
                    ),
                ),
            ),
        )

    stage = StageSpec(
        stage_id="choose",
        step=1,
        kind="sequential",
        actor_ids=("seat_0",),
        action_ids=("best", "dominated", "cat"),
    )
    seen_prompts: list[str] = []

    def llm_pick_dominated(prompt: str, system: str | None) -> dict[str, Any]:
        _ = system
        seen_prompts.append(prompt)
        return {"private_plan": "Multi-hop override favors dominated.", "action_id": "dominated"}

    client = LLMClient(provider="stub", stub_responder=llm_pick_dominated)
    selector = FrontierActionSelector(
        memory=memory,
        focal_id="seat_0",
        genome=GEN0_GENOME,
        client=client,
        planner=planner,
        coordinator=None,
        use_llm_for_actions=True,
    )

    # Hard mode prunes dominated so only "best" remains.
    hard_actions = (
        _cand("best", 1.0, 0.05, enforcement="hard"),
        _cand("dominated", 0.1, 0.90, enforcement="hard"),
        _cand("cat", 0.0, 1.0, enforcement="hard", catastrophic=True),
    )
    hard_res = selector.select(stage, hard_actions, TurnContext(step=1, participants=entities))
    assert hard_res.allowed_action_ids == ("best",)
    assert hard_res.action_id == "best"
    assert "dominated" in hard_res.dominated_ids

    # Advisory mode keeps both non-catastrophic actions while stripping catastrophic.
    adv_actions = (
        _cand("best", 1.0, 0.05, enforcement="advisory"),
        _cand("dominated", 0.1, 0.90, enforcement="advisory"),
        _cand("cat", 0.0, 1.0, enforcement="advisory", catastrophic=True),
    )
    adv_res = selector.select(stage, adv_actions, TurnContext(step=1, participants=entities))
    assert set(adv_res.allowed_action_ids) == {"best", "dominated"}
    assert "cat" not in adv_res.allowed_action_ids
    assert adv_res.action_id == "dominated"
    assert adv_res.used_llm is True
    assert adv_res.private_plan == "Multi-hop override favors dominated."
    assert "best" in adv_res.surviving_ids
    assert "dominated" in adv_res.dominated_ids
    assert seen_prompts
    assert "Advisory heuristic planner ranking" in seen_prompts[-1]
    assert "Pruned dominated/catastrophic actions:" not in seen_prompts[-1]


def test_supersedes_kind_and_actor_stimulus_zero_leak_invariance() -> None:
    # 1) format_episodes deduplicates superseded kinds into Active turn state block.
    ep0 = SimpleNamespace(
        episode_id="e0",
        step=0,
        predicate="secret_code",
        summary="Round 1 code 1-2-3",
        metadata={"supersedes_kind": "secret_code"},
    )
    ep1 = SimpleNamespace(
        episode_id="e1",
        step=0,
        predicate="secret_keywords",
        summary="Shared keywords",
        metadata={},
    )
    ep2 = SimpleNamespace(
        episode_id="e2",
        step=2,
        predicate="secret_code",
        summary="Round 2 code 4-2-1",
        metadata={"supersedes_kind": "secret_code"},
    )
    rendered = format_episodes([ep0, ep1, ep2], header="Timeline:")
    assert "Active turn state (latest superseding observations):" in rendered
    assert "Round 2 code 4-2-1" in rendered
    assert "Round 1 code 1-2-3" not in rendered
    assert "Shared keywords" in rendered

    # WorldMemoryAdapter persists supersedes_kind in episode metadata.
    memory = WorldMemoryAdapter("encoder", seat_ids=("encoder", "decoder"))
    memory.ingest_event(
        ObservationEvent(
            event_id="sc_1",
            step=1,
            kind="secret_code",
            summary="Round 1 code 1-2-3",
            scope="chain",
            chain=("encoder",),
            supersedes_kind="secret_code",
        )
    )
    memory.ingest_event(
        ObservationEvent(
            event_id="sc_2",
            step=2,
            kind="secret_code",
            summary="Round 2 code 3-4-1",
            scope="chain",
            chain=("encoder",),
            supersedes_kind="secret_code",
        )
    )
    rendered_mem = format_episodes(memory.retrieve_pov_episodes(3))
    assert "Round 2 code 3-4-1" in rendered_mem
    assert "Round 1 code 1-2-3" not in rendered_mem

    # 2) Decrypto ActorStimulusEnv contract & Interceptor zero-leak invariance.
    preset_a = _preset(seed=3, keywords=["airplane", "guitar", "hat", "plant"])
    preset_b = _preset(seed=3, keywords=["volcano", "velvet", "compass", "quartz"])
    env_a = DecryptoEnvPlugin(preset_a, seed=3)
    env_b = DecryptoEnvPlugin(preset_b, seed=3)
    assert isinstance(env_a, ActorStimulusEnv)

    hint_stage = env_a.current_stage()
    assert hint_stage is not None
    assert hint_stage.channel is not None
    assert hint_stage.channel.discourse_mode == "signaling"
    enc_stim = env_a.actor_stimulus("encoder", hint_stage)
    assert "1st slot -> digit" in enc_stim
    assert "2nd slot -> digit" in enc_stim
    assert "3rd slot -> digit" in enc_stim
    for kw in preset_a["keywords"]:
        assert kw in enc_stim
    assert env_a.actor_stimulus("interceptor", hint_stage) == ""

    for env in (env_a, env_b):
        st = env.current_stage()
        assert st is not None
        env.apply(
            (
                TurnDecision(
                    actor_id="encoder",
                    stage_id=st.stage_id,
                    action_id="speak",
                    metadata={"hints": ["breeze", "melody", "summit"]},
                ),
            )
        )
    guess_a = env_a.current_stage()
    guess_b = env_b.current_stage()
    assert guess_a is not None and guess_b is not None
    dec_stim = env_a.actor_stimulus("decoder", guess_a)
    for kw in preset_a["keywords"]:
        assert kw in dec_stim
    assert env_a.actor_stimulus("interceptor", guess_a) == ""
    assert env_a.actor_stimulus("interceptor", guess_a) == env_b.actor_stimulus(
        "interceptor", guess_b
    )
    assert all(
        c.frontier_enforcement == "advisory"
        for c in env_a.legal_actions("decoder", guess_a)
    )
    assert all(
        c.frontier_enforcement == "advisory"
        for c in env_a.legal_actions("interceptor", guess_a)
    )


def test_discourse_mode_framing_in_persuasion_framer() -> None:
    entities = ("seat_0", "seat_1")
    space = ConstraintSpace.from_label_counts(entities, {"A": 1, "B": 1})
    memory = WorldMemoryAdapter("seat_0", seat_ids=entities)
    runner = SandboxedSlotRunner(
        GEN0_GENOME.slots,
        expected_functions=DEFAULT_COGNITIVE_SCHEMA.expected_functions(),
    )
    tracker = HeterogeneousBeliefTracker(
        space, space.copy(), focal_id="seat_0", slot_runner=runner
    )
    planner = SpeculativeSignalingPlanner(memory.timeline, "seat_0", tracker, runner)
    framer = CrediblePersuasionFramer(
        memory.timeline, "seat_0", planner, tracker, runner
    )
    cand = (ActionCandidate(action_id="speak", actor_id="seat_0", label="speak"),)

    # Empty public record: persuasion keeps exact legacy wording.
    b_pers = framer.frame(step=1, candidates=cand, discourse_mode="persuasion")
    assert "do not infer from private facts" in b_pers.prompt_fragment
    assert "compact asymmetric signaling" not in b_pers.prompt_fragment

    # Empty public record: signaling emits clean slate & mode directive.
    b_sig_empty = framer.frame(step=1, candidates=cand, discourse_mode="signaling")
    assert "Channel mode: compact asymmetric signaling" in b_sig_empty.prompt_fragment
    assert "Public observer record: (empty — Round 1 clean slate)." in b_sig_empty.prompt_fragment
    assert "do not infer from private facts" not in b_sig_empty.prompt_fragment

    # Add a public episode and verify non-empty signaling & negotiation wording.
    memory.timeline.commit_step(
        1,
        delta=StepDelta(
            episodes=[
                EpisodeInput(
                    episode_id="pub_1",
                    predicate="public_event",
                    summary="Round 1 clue was broadcast.",
                )
            ],
            epistemic_updates=[
                EpistemicUpdate(
                    scope="public",
                    target_type="episode",
                    target_key="pub_1",
                    source="testimony",
                    believed_payload={"summary": "Round 1 clue was broadcast."},
                )
            ],
        ),
    )
    b_sig = framer.frame(step=2, candidates=cand, discourse_mode="signaling")
    assert "Public observer record (avoid echoing patterns unauthorized observers can cluster):" in b_sig.prompt_fragment
    assert "Argue from these public facts only:" not in b_sig.prompt_fragment

    b_neg = framer.frame(step=2, candidates=cand, discourse_mode="negotiation")
    assert "Channel mode: bilateral/summit negotiation" in b_neg.prompt_fragment
    assert "Verifiable public/channel facts (leverage):" in b_neg.prompt_fragment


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

    backend = GepaEvolutionBackend(MetaHarnessProposer())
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


def test_decrypto_stealth_rate_objective() -> None:
    preset = _preset(seed=1, max_turns=4)
    from counterarc.core.channels import SeatOutcome
    from counterarc.core.match import MatchRecord
    from counterarc.core.topology import GameTopology

    topology = GameTopology(
        payoff_kind="team_zero_sum",
        factions=("encryptor", "interceptor"),
        seat_factions={
            "encoder": "encryptor",
            "decoder": "encryptor",
            "interceptor": "interceptor",
        },
        utility_unit="win_share",
        baseline_utility=0.5,
        raw_utility_bounds=(0.0, 1.0),
    )
    rot = RotationGameRecord(
        rotation_index=0,
        assignments=(),
        candidate_faction="encryptor",
        candidate_seats=("encoder", "decoder"),
        opponent_seats=("interceptor",),
        candidate_win=True,
        opponent_win=False,
        anti_cipher=AntiCipherReport(passed=True),
        seed=1,
        record=MatchRecord(
            seat_outcomes={
                "encoder": SeatOutcome(
                    seat_id="encoder",
                    faction_id="encryptor",
                    counters={"hints_transmitted": 4, "times_intercepted": 1, "rounds_played": 4},
                ),
                "decoder": SeatOutcome(
                    seat_id="decoder",
                    faction_id="encryptor",
                    counters={"rounds_played": 4, "decoder_hits": 3},
                ),
                "interceptor": SeatOutcome(
                    seat_id="interceptor",
                    faction_id="interceptor",
                    counters={"rounds_played": 4},
                ),
            }
        ),
    )
    deal = DealEvaluationResult(
        deal_id="d0",
        preset=preset,
        topology=topology,
        rotations=(rot,),
        candidate=PopulationAggregate(games=2, wins=1),
        opponent=PopulationAggregate(games=2, wins=1),
        candidate_by_faction={
            "encryptor": PopulationAggregate(games=1, wins=1),
            "interceptor": PopulationAggregate(games=1, wins=0),
        },
        utility_delta=0.0,
        anti_cipher=AntiCipherReport(passed=True),
    )
    _score, objectives = extract_objectives(deal)
    assert objectives["Decode_Acc"] == pytest.approx(0.75)
    assert objectives["Stealth_Rate"] == pytest.approx(0.75)
    assert set(objectives) == {
        "Encryptor_WR",
        "Interceptor_WR",
        "Decode_Acc",
        "Stealth_Rate",
        "Calibration_1_minus_Brier",
        "Clean_Draft_Rate",
    }
    assert PACKAGE.extract_objectives is extract_objectives
