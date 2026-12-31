from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any, cast

import pytest
from canonarc import World
from canonarc.models import EpisodeInput, EpistemicUpdate, StepDelta, VerificationScorecard
from canonarc.tom import ConstraintSpace, SubsetCountConstraint
from canonarc.verify import CallableVerificationRule, VerificationIssue

from counterarc.archive.rung0_gate import canonical_genome_hash
from counterarc.cli import build_parser
from counterarc.core.channels import ChannelSpec, StageSpec, TurnDecision, UtteranceSubmission
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ActionLikelihoodOp,
    CommitmentEffectSpec,
    CredalLeafSpec,
    EpistemicSeed,
    FrontierEnforcement,
    GoalOption,
    GroupSpaceSpec,
    ObservationEvent,
    OutcomeBranchSpec,
    PointLeafSpec,
    RelationalClaimOp,
    SubsetThresholdLeafSpec,
)
from counterarc.core.llm import LLMClient
from counterarc.core.match import drive_match
from counterarc.core.ports import ActorStimulusEnv, TurnContext
from counterarc.core.sandbox import SandboxedSlotRunner, SandboxValidator
from counterarc.core.trace import (
    EpisodeCognitiveTrace,
    PreflightAttemptTrace,
    SpeechTurnTrace,
)
from counterarc.critic.postmortem import CognitiveTraceLike, EpistemicCritic
from counterarc.league.anti_cipher import AntiCipherReport, FrozenListenerGate
from counterarc.league.runner import (
    DealEvaluationResult,
    PopulationAggregate,
    RotationGameRecord,
)
from counterarc.plugins.avalon.env import AvalonEnvPlugin
from counterarc.plugins.avalon.epistemics import EVIL_LABELS, GOOD_LABELS
from counterarc.plugins.decrypto.env import DecryptoEnvPlugin
from counterarc.plugins.decrypto.package import PACKAGE, extract_objectives
from counterarc.plugins.decrypto.presets import generate_presets
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.memory import CommitmentParser, WorldMemoryAdapter, format_episodes
from counterarc.runtime.persuasion import CrediblePersuasionFramer, DiscoursePosture, PersuasionBrief
from counterarc.runtime.planner import PlannedAction, PlanningResult, SpeculativeSignalingPlanner
from counterarc.runtime.schema import (
    DEFAULT_COGNITIVE_SCHEMA,
    GEN0_GENOME,
)
from counterarc.runtime.schema import DEFAULT_COGNITIVE_SCHEMA as RUNTIME_SCHEMA
from counterarc.runtime.selector import FrontierActionSelector
from counterarc.runtime.speech import (
    DraftPostureSpec,
    VerifiedSpeechPipeline,
    _Accepted,
    _draft_posture_schedule,
    _PreflightOutcome,
)
from counterarc.runtime.tom import (
    ForkableListener,
    HeterogeneousBeliefTracker,
    appraise_speech_ops,
    appraise_utterance_with_forked_listeners,
)


def _brief(budget: int) -> PersuasionBrief:
    return PersuasionBrief(
        focal_goal=None,
        ranked_goals=(),
        planning=PlanningResult(candidates=(), pruned_action_ids=(), posteriors={}),
        discourse_posture=DiscoursePosture(commitment_budget=budget),
        prompt_fragment="",
    )

def _rule(name: str, *, severity: str = "error", needle: str = "SECRET") -> CallableVerificationRule:
    def check(ctx: Any) -> Sequence[VerificationIssue]:
        if needle in ctx.target_text:
            return [
                VerificationIssue(
                    rule_id=name,
                    code=name,
                    dimension="epistemic_safety",
                    severity=severity,  # type: ignore[arg-type]
                    message=f"{name} triggered",
                    span=needle,
                )
            ]
        return []

    return CallableVerificationRule(name, check, dimension="epistemic_safety")

def _pipeline(
    *,
    responder: Any,
    originals: Sequence[str] = (),
    rules: Sequence[Any] = (),
    best_of_n: int = 1,
) -> VerifiedSpeechPipeline:
    memory = WorldMemoryAdapter(
        "p0", seat_ids=("p0", "p1", "p2"), fact_predicates=()
    )
    return VerifiedSpeechPipeline(
        memory,
        focal_id="p0",
        genome=GEN0_GENOME,
        client=LLMClient("stub", stub_responder=responder),
        best_of_n=best_of_n,
        verification_rules=list(rules),
    )

class _BreachTracker:
    def __init__(self) -> None:
        self.states = {"p0": 0.5, "p1": 0.2, "p2": 0.8}

    def breach_rates(self) -> dict[str, float]:
        return dict(self.states)

    def entropies(self) -> dict[str, float]:
        return {"focal": 0.4, "public": 0.6, "group": 0.5}

class _RecordingDiscourseRunner:
    def __init__(self) -> None:
        self.payloads: list[dict[str, Any]] = []

    def call(
        self,
        slot_name: str,
        function_name: str,
        payload: Mapping[str, Any],
        timeout_s: float | None = None,
    ) -> Mapping[str, Any]:
        _ = (slot_name, function_name, timeout_s)
        self.payloads.append(dict(payload))
        return {
            "plausibility_weight": 0.5,
            "goal_priority_scores": {},
            "assertiveness": 0.5,
            "information_density": 0.5,
            "commitment_budget": 1,
            "observer_shift_penalty": 0.5,
        }

def test_six_slot_schema_marks_communication_slots() -> None:
    assert RUNTIME_SCHEMA is DEFAULT_COGNITIVE_SCHEMA
    names = DEFAULT_COGNITIVE_SCHEMA.slot_names()
    assert len(names) == 6
    assert names == (
        "likelihood_modulator.py",
        "leaf_evaluator.py",
        "frontier_policy.py",
        "discourse_policy.py",
        "strategic_playbook.md",
        "persuasion_framer.md",
    )
    assert DEFAULT_COGNITIVE_SCHEMA.slot("discourse_policy.py").requires_communication
    assert DEFAULT_COGNITIVE_SCHEMA.slot("persuasion_framer.md").requires_communication
    for name in (
        "likelihood_modulator.py",
        "leaf_evaluator.py",
        "frontier_policy.py",
        "strategic_playbook.md",
    ):
        assert not DEFAULT_COGNITIVE_SCHEMA.slot(name).requires_communication

def test_discourse_policy_slot_validates_and_respects_bounds() -> None:
    spec = DEFAULT_COGNITIVE_SCHEMA.slot("discourse_policy.py")
    validation = SandboxValidator().validate_runtime(
        spec, GEN0_GENOME.slot("discourse_policy.py")
    )
    assert validation.ok, validation.errors
    runner = SandboxedSlotRunner(
        {"discourse_policy.py": GEN0_GENOME.slot("discourse_policy.py")},
        expected_functions={"discourse_policy.py": "appraise_discourse"},
    )
    payload = dict(spec.contract_samples[0])
    result = runner.call("discourse_policy.py", "appraise_discourse", payload)
    assert set(result) <= set(spec.allowed_return_keys)
    assert 0.0 <= result["plausibility_weight"] <= 1.0
    assert 0.0 <= result["assertiveness"] <= 1.0
    assert 0.0 <= result["information_density"] <= 1.0
    assert 0 <= result["commitment_budget"] <= 4
    assert 0.0 <= result["observer_shift_penalty"] <= 2.0
    assert set(result["goal_priority_scores"]) == {"goal_a"}

    bad = """def appraise_discourse(payload):
    return {"bogus": 1.0}
"""
    assert not SandboxValidator().validate_runtime(spec, bad).ok
    out_of_bounds = """def appraise_discourse(payload):
    return {"assertiveness": 5.0}
"""
    assert not SandboxValidator().validate_runtime(spec, out_of_bounds).ok

def test_channel_gating_drops_communication_slots_only_for_silent_presets() -> None:
    from counterarc.suite.evaluator import MatchEvaluator
    from tests.conftest import build_toy_package

    suite = MatchEvaluator(build_toy_package(), seed=0)
    silent = suite.effective_target_slots([{"talk": False}])
    talking = suite.effective_target_slots([{"talk": True}])
    explicit = suite.effective_target_slots(
        [{"talk": False}], ("discourse_policy.py",)
    )
    assert "discourse_policy.py" not in silent
    assert "persuasion_framer.md" not in silent
    assert "discourse_policy.py" in talking
    assert "persuasion_framer.md" in talking
    assert explicit == ("discourse_policy.py",)

def test_commitment_budget_trims_emitted_commitments() -> None:
    pipeline = _pipeline(
        responder=lambda prompt, system: {
            "speech": "I support p1 and I support p2 and I support p3."
        },
    )
    outcome = pipeline.generate(
        0,
        stage_id="speech",
        stimulus="Speak.",
        channel=ChannelSpec(channel_id="discussion", mandatory=True),
        brief=_brief(1),
    )
    assert outcome.text
    assert len(outcome.commitments) == 1
    assert outcome.trace is not None
    assert outcome.trace.emitted_commitments == 1
    assert outcome.trace.discourse_posture["commitment_budget"] == 1

def test_preflight_records_failing_raw_draft_and_sanitized_attempt() -> None:
    pipeline = _pipeline(
        responder=lambda prompt, system: {"speech": "I support p1 SECRET."},
        rules=[_rule("observer_inference_probe")],
    )
    outcome = pipeline.generate(
        0,
        stage_id="speech",
        stimulus="Speak.",
        channel=ChannelSpec(channel_id="discussion", mandatory=True),
        brief=_brief(2),
    )
    assert outcome.trace is not None
    attempts = outcome.trace.preflight_attempts
    assert len(attempts) >= 2
    failed = [attempt for attempt in attempts if not attempt.passed]
    assert failed
    assert failed[0].draft_text.endswith("SECRET.")
    assert failed[0].sanitized_to is None
    assert any(attempt.passed and attempt.sanitized_to for attempt in attempts)

def test_critic_routes_preflight_observer_inference_error_to_discourse_policy() -> None:
    pipeline = _pipeline(
        responder=lambda prompt, system: {"speech": "I support p1 SECRET."},
        rules=[_rule("observer_inference_probe")],
    )
    outcome = pipeline.generate(
        0,
        stage_id="speech",
        stimulus="Speak.",
        channel=ChannelSpec(channel_id="discussion", mandatory=True),
        brief=_brief(2),
    )
    assert outcome.trace is not None
    trace = EpisodeCognitiveTrace(seat_id="p0", speech_turns=(outcome.trace,))
    report = EpistemicCritic(schema=DEFAULT_COGNITIVE_SCHEMA).critique_episode(
        pipeline.memory.world, focal_id="p0", cognitive_trace=cast(CognitiveTraceLike, trace)
    )
    matching = [
        case
        for case in report.cases
        if case.target_slot == "discourse_policy.py"
        and case.category == "observer_inference_probe"
    ]
    assert matching
    assert any("span=SECRET" in evidence for case in matching for evidence in case.evidence)

def test_preflight_pov_leak_error_routes_to_persuasion_framer() -> None:
    pipeline = _pipeline(
        responder=lambda prompt, system: {"speech": "I support p1 SECRET."},
        rules=[_rule("deterministic_pov_leak")],
    )
    outcome = pipeline.generate(
        0,
        stage_id="speech",
        stimulus="Speak.",
        channel=ChannelSpec(channel_id="discussion", mandatory=True),
        brief=_brief(2),
    )
    trace = EpisodeCognitiveTrace(
        seat_id="p0", speech_turns=(outcome.trace,) if outcome.trace else ()
    )
    report = EpistemicCritic(schema=DEFAULT_COGNITIVE_SCHEMA).critique_episode(
        pipeline.memory.world, focal_id="p0", cognitive_trace=cast(CognitiveTraceLike, trace)
    )
    assert any(
        case.target_slot == "persuasion_framer.md"
        and case.category == "deterministic_pov_leak"
        for case in report.cases
    )

def test_best_of_n_ranks_verified_scorecard_and_keeps_all_attempts() -> None:
    calls = {"count": 0}

    def responder(prompt: str, system: str | None) -> Mapping[str, Any]:
        _ = (prompt, system)
        calls["count"] += 1
        if calls["count"] % 2 == 1:
            return {"speech": "I support p1 BAD."}
        return {"speech": "I support p1."}

    pipeline = _pipeline(
        responder=responder,
        rules=[_rule("warn_rule", severity="warning", needle="BAD")],
        best_of_n=2,
    )
    outcome = pipeline.generate(
        0,
        stage_id="speech",
        stimulus="Speak.",
        channel=ChannelSpec(channel_id="discussion", mandatory=True),
        brief=_brief(4),
    )
    assert outcome.text == "I support p1."
    assert outcome.trace is not None
    assert len(outcome.trace.preflight_attempts) == 2

def test_anti_cipher_gate_is_channel_aware() -> None:
    gate = FrozenListenerGate()
    silent = gate.evaluate_utterances([], communication_stages_seen=0)
    assert silent.applicable is False
    assert silent.passed is True
    assert silent.score == 1.0
    suppressed = gate.evaluate_utterances([], communication_stages_seen=2)
    assert suppressed.applicable is True
    assert suppressed.passed is False
    assert "suppressed_mandatory_speech" in suppressed.violations
    spoken = gate.evaluate_utterances(
        ["I follow the public record."], communication_stages_seen=1
    )
    assert spoken.applicable is True
    assert spoken.passed is True

def test_suite_anticipher_applicability_for_silent_and_talking_decks() -> None:
    from counterarc.suite.evaluator import MatchEvaluator
    from tests.conftest import build_toy_package

    suite = MatchEvaluator(build_toy_package(), seed=0)
    silent = suite.run_crossplay(GEN0_GENOME, [{"id": 0, "talk": False}])
    talking = suite.run_crossplay(GEN0_GENOME, [{"id": 0, "talk": True}])
    assert silent.anti_cipher_applicable is False
    assert silent.anti_cipher_passed is True
    assert talking.anti_cipher_applicable is True
    assert talking.anti_cipher_score >= 0.0

def test_observer_shift_penalty_uses_each_drafts_epistemic_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = _pipeline(
        responder=lambda prompt, system: {"speech": "I follow the public record."}
    )
    safe_card = VerificationScorecard(
        passed=True,
        overall_score=0.80,
        scores={"epistemic_safety": 1.0},
    )
    risky_card = VerificationScorecard(
        passed=True,
        overall_score=0.90,
        scores={"epistemic_safety": 0.2},
    )

    def fake_preflight(
        prepared: Any,
        drafts: Any,
        query: Any,
        *,
        observer_povs: Any,
        sanitizer: Any = None,
    ) -> _PreflightOutcome:
        _ = (prepared, drafts, query, observer_povs, sanitizer)
        return _PreflightOutcome(
            accepted=[
                _Accepted(
                    text="I follow the public record.",
                    scorecard=safe_card,
                    attempts=(),
                    speech_acts=(),
                    sanitized=False,
                ),
                _Accepted(
                    text="The table should trust the private plan.",
                    scorecard=risky_card,
                    attempts=(),
                    speech_acts=(),
                    sanitized=False,
                ),
            ],
            attempts=[],
        )

    monkeypatch.setattr(pipeline, "_preflight", fake_preflight)
    brief = PersuasionBrief(
        focal_goal=None,
        ranked_goals=(),
        planning=PlanningResult(
            candidates=(), pruned_action_ids=(), posteriors={}
        ),
        discourse_posture=DiscoursePosture(
            commitment_budget=1, observer_shift_penalty=1.0
        ),
        max_observer_shift=0.8,
    )
    outcome = pipeline.generate(
        0,
        stage_id="speech",
        stimulus="Speak.",
        channel=ChannelSpec(channel_id="discussion", mandatory=True),
        candidates=["safe", "risky"],
        brief=brief,
    )
    assert outcome.text == "I follow the public record."

def test_discourse_payload_scopes_listeners_and_exposes_context() -> None:
    tracker = _BreachTracker()
    runner = _RecordingDiscourseRunner()
    framer = CrediblePersuasionFramer(
        None,
        "p0",
        None,  # type: ignore[arg-type]
        tracker,  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
    )
    assert framer._listener_breach_rate(("p1",)) == 0.2
    assert framer._listener_breach_rate() == 0.5

    plan = PlannedAction(
        action_id="speak",
        actor_id="p0",
        label="Speak",
        unconditional_signal=0.1,
        public_exposure=0.2,
        continuation_value=0.5,
        total_value=0.6,
        continuation_lower=0.4,
        continuation_upper=0.6,
        unconditional_signal_lower=0.0,
        unconditional_signal_upper=0.1,
    )
    framer.appraise_discourse(
        options=(),
        focal_audience_divergence=0.2,
        speaker_id="p0",
        channel_id="press:p0-p1",
        channel_scope="group",
        recipients=("p0", "p1"),
        planning=PlanningResult(
            candidates=(plan,), pruned_action_ids=(), posteriors={}
        ),
        domain_context={"phase": "press", "recipient": "p1"},
    )
    payload = runner.payloads[-1]
    assert payload["speaker_id"] == "p0"
    assert payload["channel_id"] == "press:p0-p1"
    assert payload["channel_scope"] == "group"
    assert payload["recipients"] == ["p0", "p1"]
    assert payload["listener_breach_rate"] == 0.2
    assert payload["listener_reliability"] == pytest.approx(0.8)
    assert payload["undominated_action_count"] == 1
    assert payload["top_action_credal_width"] == pytest.approx(0.3)
    assert payload["domain_context"] == {
        "phase": "press",
        "recipient": "p1",
    }

def test_best_of_n_prefers_clean_draft_over_sanitized_draft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = _pipeline(
        responder=lambda prompt, system: {"speech": "I follow the public record."}
    )
    equal_card = VerificationScorecard(
        passed=True,
        overall_score=1.0,
        scores={"epistemic_safety": 1.0},
    )

    def fake_preflight(
        prepared: Any,
        drafts: Any,
        query: Any,
        *,
        observer_povs: Any,
        sanitizer: Any = None,
    ) -> _PreflightOutcome:
        _ = (prepared, drafts, query, observer_povs, sanitizer)
        return _PreflightOutcome(
            accepted=[
                _Accepted(
                    text="Sanitized draft.",
                    scorecard=equal_card,
                    attempts=(),
                    speech_acts=(),
                    sanitized=True,
                ),
                _Accepted(
                    text="Clean untouched draft.",
                    scorecard=equal_card,
                    attempts=(),
                    speech_acts=(),
                    sanitized=False,
                ),
            ],
            attempts=[],
        )

    monkeypatch.setattr(pipeline, "_preflight", fake_preflight)
    outcome = pipeline.generate(
        0,
        stage_id="speech",
        stimulus="Speak.",
        channel=ChannelSpec(channel_id="discussion", mandatory=True),
        candidates=["sanitized", "clean"],
        brief=_brief(4),
    )
    assert outcome.text == "Clean untouched draft."
    assert outcome.sanitized is False

def test_best_of_n_epistemic_reranking_prefers_high_ally_low_adversary_ops() -> None:
    from canonarc.tom import ConstraintSpace

    from counterarc.core.epistemic_ir import (
        ActionLikelihoodOp,
        GroupSpaceSpec,
        RelationalClaimOp,
    )
    from counterarc.runtime.tom import HeterogeneousBeliefTracker

    entities = ("p0", "p1", "p2")
    counts = {"role_a": 1, "role_b": 1, "role_c": 1}
    pub = ConstraintSpace.from_label_counts(entities, counts)
    focal = ConstraintSpace.from_label_counts(
        entities, counts, pinned_labels={"p0": ("role_a",)}
    )
    ally_space = pub.copy()
    adv_space = pub.copy()
    runner = SandboxedSlotRunner(
        {"likelihood_modulator.py": GEN0_GENOME.slot("likelihood_modulator.py")},
        expected_functions={"likelihood_modulator.py": "modulate_observation"},
    )
    tracker = HeterogeneousBeliefTracker(
        pub,
        focal,
        focal_id="p0",
        slot_runner=runner,
        actor_ids=entities,
        group_spaces=(
            GroupSpaceSpec(
                space_id="group:allies",
                space=ally_space,
                members=frozenset({"p0", "p1"}),
                kind="own",
                role="ally_audience",
                keep_when_equal=True,
            ),
            GroupSpaceSpec(
                space_id="group:adv",
                space=adv_space,
                members=frozenset({"p2"}),
                kind="projected",
                role="adversary_observer",
                keep_when_equal=True,
            ),
        ),
        group_space_mode="all",
    )

    def preview_action_ops(draft_text: str) -> tuple[ActionLikelihoodOp, ...]:
        if "leaky" in draft_text:
            return (
                ActionLikelihoodOp(
                    actor_id="p0",
                    action="speak",
                    legal_actions=("speak",),
                    public_label_likelihoods={
                        "role_a": 0.95,
                        "role_b": 0.05,
                        "role_c": 0.05,
                    },
                    scope="public",
                    force_likelihood_update=True,
                ),
            )
        return (
            ActionLikelihoodOp(
                actor_id="p0",
                action="speak",
                legal_actions=("speak",),
                public_label_likelihoods={
                    "role_a": 0.34,
                    "role_b": 0.33,
                    "role_c": 0.33,
                },
                scope="public",
                force_likelihood_update=True,
            ),
            ActionLikelihoodOp(
                actor_id="p0",
                action="speak",
                legal_actions=("speak",),
                public_label_likelihoods={
                    "role_a": 0.90,
                    "role_b": 0.10,
                    "role_c": 0.10,
                },
                scope="group",
                group_members=("p0", "p1"),
                force_likelihood_update=True,
            ),
        )

    leaky_appraisal = tracker.appraise_speech_ops(preview_action_ops("leaky"))
    guarded_appraisal = tracker.appraise_speech_ops(preview_action_ops("guarded"))
    assert leaky_appraisal.adversary_exposure > guarded_appraisal.adversary_exposure
    assert leaky_appraisal.ally_alignment == 0.0
    assert guarded_appraisal.ally_alignment > 0.0

    pipeline = _pipeline(
        responder=lambda prompt, system: {"speech": "guarded draft"},
        best_of_n=2,
    )
    brief = PersuasionBrief(
        focal_goal=None,
        ranked_goals=(),
        planning=PlanningResult(candidates=(), pruned_action_ids=(), posteriors={}),
        discourse_posture=DiscoursePosture(
            plausibility_weight=0.6,
            commitment_budget=4,
            observer_shift_penalty=1.0,
        ),
    )
    outcome = pipeline.generate(
        0,
        stage_id="speech",
        stimulus="Speak.",
        channel=ChannelSpec(channel_id="discussion", mandatory=True),
        candidates=["leaky draft.", "guarded draft."],
        brief=brief,
        speech_preview_fn=preview_action_ops,
        belief_tracker=tracker,
    )
    assert outcome.text == "guarded draft."

    # Verify RelationalClaimOp fragile-label exposure also penalizes risky claims.
    claim_op = RelationalClaimOp(
        speaker_id="p0",
        target_id="p2",
        claim_kind="accuse",
        polarity="affirm",
        target_labels=("role_c",),
        informed_likelihoods={"role_a": (1.9, 1.1), "role_c": (0.3, 0.5)},
        uninformed_speaker_labels=("role_b",),
        scope="public",
    )
    claim_appraisal = tracker.appraise_speech_ops(
        (claim_op,), fragile_labels=("role_a",)
    )
    assert claim_appraisal.identification_delta > 0.0
    assert claim_appraisal.adversary_exposure >= claim_appraisal.identification_delta

def test_plugins_implement_structural_preview_and_embedder_protocols() -> None:
    from counterarc.core.ports import EmbedderAwareEnv, SpeechPreviewEnv
    from counterarc.plugins.avalon.env import AvalonEnvPlugin
    from counterarc.plugins.decrypto.env import DecryptoEnvPlugin

    avalon = AvalonEnvPlugin(seed=0)
    decrypto = DecryptoEnvPlugin(seed=0)
    assert isinstance(avalon, SpeechPreviewEnv)
    assert isinstance(decrypto, SpeechPreviewEnv)
    assert isinstance(decrypto, EmbedderAwareEnv)

def test_audience_scoped_persuasion_uses_group_space_plausibility() -> None:
    entities = ("seat_0", "seat_1", "seat_2")
    counts = {"ally": 2, "rival": 1}
    public = ConstraintSpace.from_label_counts(entities, counts)
    group = ConstraintSpace.from_label_counts(
        entities,
        counts,
        pinned_labels={
            "seat_0": ("ally",),
            "seat_1": ("ally",),
            "seat_2": ("rival",),
        },
    )
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    tracker = HeterogeneousBeliefTracker(
        public,
        group.copy(),
        focal_id="seat_0",
        slot_runner=runner,
        group_spaces=(
            GroupSpaceSpec(
                space_id="channel:seat_0|seat_1",
                space=group,
                members=frozenset({"seat_0", "seat_1"}),
                kind="own",
                role="channel",
                keep_when_equal=True,
            ),
        ),
        group_space_mode="own",
    )
    world = World(":memory:")
    timeline = world.timeline("main")
    try:
        planner = SpeculativeSignalingPlanner(
            timeline, "seat_0", tracker, runner, simulate_timeline=False
        )
        framer = CrediblePersuasionFramer(
            timeline, "seat_0", planner, tracker, runner
        )
        options = (
            GoalOption(
                goal_id="accuse_seat_2",
                description="Exclude seat_2",
                public_plausibility=0.0,
                focal_utility=0.9,
                evidence_entities=("seat_2",),
                target_labels=("rival",),
            ),
            GoalOption(
                goal_id="neutral_wait",
                description="Wait for public proof",
                public_plausibility=0.6,
                focal_utility=0.4,
            ),
        )
        candidates = (
            ActionCandidate(action_id="speak", actor_id="seat_0", label="Speak"),
        )
        public_brief = framer.frame(
            step=1,
            candidates=candidates,
            options=options,
            audience_space="public",
        )
        group_brief = framer.frame(
            step=1,
            candidates=candidates,
            options=options,
            audience_space="channel:seat_0|seat_1",
        )
        assert public_brief.focal_goal is not None
        assert group_brief.focal_goal is not None
        assert public_brief.focal_goal.goal_id == "neutral_wait"
        assert group_brief.focal_goal.goal_id == "accuse_seat_2"
        assert group_brief.focal_goal.public_plausibility == pytest.approx(1.0)
    finally:
        world.close()

def _avalon_5p(*, role_names: list[str] | None = None, seed: int = 0) -> AvalonEnvPlugin:
    return AvalonEnvPlugin(
        {
            "num_players": 5,
            "quest_leader": 0,
            "role_names": role_names
            or ["Merlin", "Servant", "Servant", "Assassin", "Minion"],
        },
        seed=seed,
    )

def _accuse_op(speaker: str, target: str) -> RelationalClaimOp:
    return RelationalClaimOp(
        speaker_id=speaker,
        target_id=target,
        claim_kind="accuse",
        polarity="deny",
        target_labels=tuple(sorted(EVIL_LABELS)),
        informed_likelihoods={
            "Merlin": (1.25, 0.80),
            "Assassin": (0.85, 1.15),
            "Minion": (0.85, 1.15),
        },
        online_informed_likelihoods={
            "Merlin": (1.10, 0.91),
            "Assassin": (0.92, 1.08),
            "Minion": (0.92, 1.08),
        },
        uninformed_speaker_labels=("Servant",),
        scope="public",
    )

def _log_odds(p: float) -> float:
    p = max(1e-9, min(1.0 - 1e-9, float(p)))
    return math.log(p / (1.0 - p))

def _tracker_from_seed(
    seed: EpistemicSeed,
    *,
    focal_id: str,
    slot_runner: SandboxedSlotRunner,
) -> HeterogeneousBeliefTracker:
    assert isinstance(seed.public_space, ConstraintSpace)
    assert isinstance(seed.focal_space, ConstraintSpace)
    return HeterogeneousBeliefTracker(
        seed.public_space,
        seed.focal_space,
        focal_id=focal_id,
        slot_runner=slot_runner,
        group_spaces=seed.group_spaces,
        group_space_mode="all",
    )

def test_relational_claim_schema_round_trip() -> None:
    op = _accuse_op("seat_0", "seat_3")
    event = ObservationEvent(
        event_id="speech_1",
        step=1,
        kind="public_speech",
        actor_id="seat_0",
        scope="public",
        utterance_text="I accuse seat_3.",
        epistemic_ops=(op,),
    )
    dumped = event.model_dump()
    restored = ObservationEvent.model_validate(dumped)
    assert len(restored.epistemic_ops) == 1
    assert isinstance(restored.epistemic_ops[0], RelationalClaimOp)
    assert restored.epistemic_ops[0] == op

def test_relational_claim_informed_exposure_and_zero_leak() -> None:
    env = _avalon_5p()
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    trackers = {}
    for seat in ("seat_0", "seat_1", "seat_3"):
        seed = env.epistemic_seed(seat)
        trackers[seat] = _tracker_from_seed(seed, focal_id=seat, slot_runner=runner)
    merlin_t = trackers["seat_0"]
    before_adv_m = merlin_t.posterior("projected:informed_evil")["seat_0"]["Merlin"]
    before_pub_m = merlin_t.posterior("public")["seat_0"]["Merlin"]
    before_pub_e = sum(
        merlin_t.posterior("public")["seat_3"].get(lbl, 0.0) for lbl in EVIL_LABELS
    )

    op = _accuse_op("seat_0", "seat_3")
    for tracker in trackers.values():
        assert tracker.apply_op(op, event_scope="public")

    after_adv_m = merlin_t.posterior("projected:informed_evil")["seat_0"]["Merlin"]
    after_pub_m = merlin_t.posterior("public")["seat_0"]["Merlin"]
    after_pub_e = sum(
        merlin_t.posterior("public")["seat_3"].get(lbl, 0.0) for lbl in EVIL_LABELS
    )
    # In Assassin's space (seat_3 pinned Evil), accusing seat_3 exposes Merlin
    # more than in the unpinned public space (attenuated online by novelty and
    # conservative listener ratios).
    assert (after_adv_m - before_adv_m) > 0.01
    assert (after_adv_m - before_adv_m) > abs(after_pub_m - before_pub_m) + 0.008
    # Cheap-talk nudge on target stays mild (never collapses posteriors).
    assert abs(after_pub_e - before_pub_e) < 0.08

    # Zero-leak: public_space must stay identical across Merlin, Servant, Assassin.
    p_m = trackers["seat_0"].public_space.marginals()
    p_s = trackers["seat_1"].public_space.marginals()
    p_a = trackers["seat_3"].public_space.marginals()
    for seat in env.participants():
        for lbl in p_m[seat]:
            assert p_m[seat][lbl] == pytest.approx(p_s[seat][lbl], abs=1e-12)
            assert p_m[seat][lbl] == pytest.approx(p_a[seat][lbl], abs=1e-12)

def test_uninformed_only_claim_does_not_hallucinate_evidence() -> None:
    entities = ("seat_0", "seat_1", "seat_2", "seat_3", "seat_4")
    counts = {"Merlin": 1, "Servant": 2, "Assassin": 1, "Minion": 1}
    space = ConstraintSpace.from_label_counts(entities, counts)
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    tracker = HeterogeneousBeliefTracker(
        space, space.copy(), focal_id="seat_1", slot_runner=runner
    )
    before = tracker.posterior("public")
    op = RelationalClaimOp(
        speaker_id="seat_0",
        target_id="seat_3",
        claim_kind="accuse",
        polarity="deny",
        target_labels=("Assassin", "Minion"),
        informed_likelihoods={},
        uninformed_speaker_labels=("Merlin", "Servant", "Assassin", "Minion"),
        scope="public",
    )
    assert tracker.apply_op(op, event_scope="public")
    after = tracker.posterior("public")
    for seat in entities:
        for lbl in before[seat]:
            assert after[seat][lbl] == pytest.approx(before[seat][lbl], abs=1e-12)

def test_echo_discounting_breach_attenuation_and_hard_evidence_reset() -> None:
    env = _avalon_5p()
    seed = env.epistemic_seed("seat_0")
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    tracker = _tracker_from_seed(seed, focal_id="seat_0", slot_runner=runner)
    adv_id = "projected:informed_evil"

    # 1) Self repeat (k_self=1, k_echo=1 -> weight = 0.25 * 0.50 = 0.125).
    p0 = tracker.posterior(adv_id)["seat_0"]["Merlin"]
    tracker.apply_op(_accuse_op("seat_0", "seat_3"), event_scope="public")
    p1 = tracker.posterior(adv_id)["seat_0"]["Merlin"]
    tracker.apply_op(_accuse_op("seat_0", "seat_3"), event_scope="public")
    p2 = tracker.posterior(adv_id)["seat_0"]["Merlin"]
    delta1 = _log_odds(p1) - _log_odds(p0)
    delta2 = _log_odds(p2) - _log_odds(p1)
    assert delta1 > 0.0
    assert delta2 > 0.0
    assert delta2 == pytest.approx(0.125 * delta1, rel=0.05)

    # 2) Table bandwagon by a DIFFERENT speaker (k_self=0, k_echo=1 -> weight = 0.50).
    fresh_t = _tracker_from_seed(seed, focal_id="seat_0", slot_runner=runner)
    q0 = fresh_t.posterior(adv_id)["seat_0"]["Merlin"]
    fresh_t.apply_op(_accuse_op("seat_0", "seat_3"), event_scope="public")
    d_first = _log_odds(fresh_t.posterior(adv_id)["seat_0"]["Merlin"]) - _log_odds(q0)
    q_before_s1 = fresh_t.posterior(adv_id)["seat_1"]["Merlin"]
    fresh_t.apply_op(_accuse_op("seat_1", "seat_3"), event_scope="public")
    q_after_s1 = fresh_t.posterior(adv_id)["seat_1"]["Merlin"]
    d_echo = _log_odds(q_after_s1) - _log_odds(q_before_s1)
    assert d_echo > 0.0
    assert d_echo == pytest.approx(0.50 * d_first, rel=0.08)

    # 3) Private constraint decays focal table_target_counts ONLY while
    # preserving speaker_target_counts, leaving public_claim_ledger intact.
    tracker.apply_constraint(
        SubsetCountConstraint(
            entities=frozenset({"seat_3", "seat_4"}),
            target_labels=frozenset(EVIL_LABELS),
            min_count=1,
            reason="private test constraint",
        ),
        scope="chain",
    )
    assert tracker.claim_counts("seat_0", "seat_3", "deny", space="focal") == (2, 1)
    assert tracker.claim_counts("seat_0", "seat_3", "deny", space="public") == (2, 2)

    # 4) Public constraint decays public table_target_counts while preserving
    # speaker_target_counts so repeat speakers remain saturated across quests.
    tracker.apply_constraint(
        SubsetCountConstraint(
            entities=frozenset({"seat_1", "seat_3"}),
            target_labels=frozenset(EVIL_LABELS),
            min_count=1,
            reason="public quest outcome",
        ),
        scope="public",
    )
    assert tracker.claim_counts("seat_0", "seat_3", "deny", space="public") == (2, 1)

    # 5) Breach rate attenuates speaker's claim weight.
    clean_t = _tracker_from_seed(seed, focal_id="seat_0", slot_runner=runner)
    breach_t = clean_t.fork()
    breach_t.record_breach("seat_0")
    before_c = clean_t.posterior(adv_id)["seat_0"]["Merlin"]
    before_b = breach_t.posterior(adv_id)["seat_0"]["Merlin"]
    clean_t.apply_op(_accuse_op("seat_0", "seat_3"), event_scope="public")
    breach_t.apply_op(_accuse_op("seat_0", "seat_3"), event_scope="public")
    assert (breach_t.posterior(adv_id)["seat_0"]["Merlin"] - before_b) == pytest.approx(
        0.0, abs=1e-12
    )
    assert (clean_t.posterior(adv_id)["seat_0"]["Merlin"] - before_c) > 0.01

def test_fork_snapshot_isolation_and_kill_switch() -> None:
    env = _avalon_5p()
    seed = env.epistemic_seed("seat_0")
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    tracker = _tracker_from_seed(seed, focal_id="seat_0", slot_runner=runner)
    snap = tracker.snapshot()
    forked = tracker.fork()
    forked.apply_op(_accuse_op("seat_0", "seat_3"), event_scope="public")
    assert tracker.claim_counts("seat_0", "seat_3", "deny", space="public") == (0, 0)
    assert forked.claim_counts("seat_0", "seat_3", "deny", space="public") == (1, 1)

    tracker.apply_op(_accuse_op("seat_0", "seat_3"), event_scope="public")
    assert tracker.claim_counts("seat_0", "seat_3", "deny", space="public") == (1, 1)
    tracker.restore(snap)
    assert tracker.claim_counts("seat_0", "seat_3", "deny", space="public") == (0, 0)

    # Kill-switch disables listener updates while preserving preview_utterance.
    parser = build_parser()
    args = parser.parse_args(["crossplay", "--env", "avalon", "--disable-claim-updates"])
    assert args.disable_claim_updates is True
    off_agent = CounterArcAgent(
        "seat_0",
        seat_ids=env.participants(),
        enable_claim_updates=False,
    )
    off_agent.initialize_epistemics(seed)
    assert off_agent.belief_tracker is not None
    before_pub = off_agent.belief_tracker.posterior("public")
    assert not off_agent.belief_tracker.apply_op(_accuse_op("seat_0", "seat_3"), event_scope="public")
    assert off_agent.belief_tracker.posterior("public") == before_pub
    preview = off_agent.belief_tracker.preview_utterance(
        (_accuse_op("seat_0", "seat_3"),), fragile_labels=("Merlin",)
    )
    assert preview.identification_delta > 0.0
    assert off_agent.belief_tracker.posterior("public") == before_pub

def test_text_grounded_claim_extraction_and_negation_safety() -> None:
    entities = ("seat_0", "seat_1", "seat_2", "seat_3", "seat_4")
    # Negation of accuse/suspect must emit neither a false accusation nor a bogus vouch.
    assert (
        CommitmentParser.extract_stances(
            "I do not accuse seat_2.", actor_id="seat_0", entities=entities
        )
        == ()
    )
    assert CommitmentParser.extract_stances(
        "I do not distrust seat_2.", actor_id="seat_0", entities=entities
    ) == (("vouch", "affirm", "seat_2"),)
    # Self-targeting is ignored.
    assert (
        CommitmentParser.extract_stances(
            "I trust seat_0.", actor_id="seat_0", entities=entities
        )
        == ()
    )
    # Multiple clauses extracted cleanly.
    stances = CommitmentParser.extract_stances(
        "I accuse seat_3, but I vouch for seat_1.",
        actor_id="seat_0",
        entities=entities,
    )
    assert ("accuse", "deny", "seat_3") in stances
    assert ("vouch", "affirm", "seat_1") in stances

    # End-to-end through AvalonEnvPlugin._apply_discussion with zero role leak.
    env_a = _avalon_5p(role_names=["Merlin", "Servant", "Servant", "Assassin", "Minion"])
    env_b = _avalon_5p(role_names=["Servant", "Merlin", "Servant", "Assassin", "Minion"])
    stage_a = env_a.current_stage()
    stage_b = env_b.current_stage()
    assert stage_a is not None and stage_b is not None
    utterance = "I suspect Player 3 and vouch for seat_1."
    ev_a = env_a.apply(
        (
            TurnDecision(
                stage_id=stage_a.stage_id,
                actor_id="seat_0",
                action_id="speak",
                utterance=UtteranceSubmission(channel_id="discussion", text=utterance),
            ),
        )
    )
    ev_b = env_b.apply(
        (
            TurnDecision(
                stage_id=stage_b.stage_id,
                actor_id="seat_0",
                action_id="speak",
                utterance=UtteranceSubmission(channel_id="discussion", text=utterance),
            ),
        )
    )
    assert ev_a[0].epistemic_ops == ev_b[0].epistemic_ops
    assert len(ev_a[0].epistemic_ops) == 2
    by_target = {op.target_id: op for op in ev_a[0].epistemic_ops if isinstance(op, RelationalClaimOp)}
    assert by_target["seat_3"].claim_kind == "accuse"
    assert by_target["seat_3"].target_labels == tuple(sorted(EVIL_LABELS))
    assert by_target["seat_1"].claim_kind == "vouch"
    assert by_target["seat_1"].target_labels == tuple(sorted(GOOD_LABELS))

    # Neutral statement emits zero claim ops.
    stage_next = env_a.current_stage()
    assert stage_next is not None
    ev_neutral = env_a.apply(
        (
            TurnDecision(
                stage_id=stage_next.stage_id,
                actor_id=stage_next.actor_ids[0],
                action_id="speak",
                utterance=UtteranceSubmission(
                    channel_id="discussion",
                    text="Let us review the public voting record.",
                ),
            ),
        )
    )
    assert ev_neutral[0].epistemic_ops == ()

def test_spy_communication_goals_frame_good_and_never_bus_unburned_partner() -> None:
    env = _avalon_5p()
    stage = env.current_stage()
    assert stage is not None
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    spy_seed = env.epistemic_seed("seat_3")  # Assassin, partner is seat_4 (Minion)
    tracker = _tracker_from_seed(spy_seed, focal_id="seat_3", slot_runner=runner)
    # Publicly suspect {seat_1, seat_3} after a failed quest so seat_1 is the
    # most scapegoatable Good seat (4/7) and partner seat_4 is unburned (5/7 Good).
    tracker.apply_constraint(
        SubsetCountConstraint(
            entities=frozenset({"seat_1", "seat_3"}),
            target_labels=frozenset(EVIL_LABELS),
            min_count=1,
            reason="failed quest containing seat_1 and seat_3",
        ),
        scope="public",
    )
    goals = env.communication_goals(
        "seat_3", stage, belief_view=tracker.belief_view()
    )
    assert goals
    for goal in goals:
        assert goal.fragile_labels == tuple(sorted(EVIL_LABELS))
        assert not goal.goal_id.startswith("accuse_seat_4")
    goal_ids = {g.goal_id for g in goals}
    assert "accuse_seat_1" in goal_ids
    assert "vouch_seat_4" in goal_ids

    frame_good_op = env._build_relational_claim(
        speaker_id="seat_3",
        target_id="seat_1",
        claim_kind="accuse",
        polarity="deny",
    )
    bus_partner_op = env._build_relational_claim(
        speaker_id="seat_3",
        target_id="seat_4",
        claim_kind="accuse",
        polarity="deny",
    )
    frame_preview = tracker.preview_utterance(
        (frame_good_op,), fragile_labels=tuple(sorted(EVIL_LABELS))
    )
    bus_preview = tracker.preview_utterance(
        (bus_partner_op,), fragile_labels=tuple(sorted(EVIL_LABELS))
    )
    # Framing a publicly suspicious Good seat induces strictly less coalition
    # exposure and higher plausibility than bussing an unburned Spy partner.
    assert frame_preview.identification_delta < bus_preview.identification_delta
    assert frame_preview.public_plausibility > bus_preview.public_plausibility

    w_plaus = 0.55
    observer_penalty = 1.5
    frame_score = (
        w_plaus * frame_preview.public_plausibility
        + (1.0 - w_plaus) * frame_preview.audience_alignment_delta
        - observer_penalty * frame_preview.identification_delta
    )
    bus_score = (
        w_plaus * bus_preview.public_plausibility
        + (1.0 - w_plaus) * bus_preview.audience_alignment_delta
        - observer_penalty * bus_preview.identification_delta
    )
    assert frame_score > bus_score

    # Verify audience_alignment_delta measures claim-target persuasion shift.
    pre_target = tracker.public_space.prob_subset_count(
        ("seat_1",), tuple(sorted(EVIL_LABELS)), min_count=1
    )
    forked = tracker.fork()
    forked.apply_relational_claim(frame_good_op, is_preview=True)
    post_target = forked.public_space.prob_subset_count(
        ("seat_1",), tuple(sorted(EVIL_LABELS)), min_count=1
    )
    assert frame_preview.audience_alignment_delta == pytest.approx(
        post_target - pre_target, abs=1e-9
    )

def test_post_quest_public_obvious_claim_novelty_attenuation() -> None:
    env = _avalon_5p()
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    adv_id = "projected:informed_evil"

    # 1) speaker_target_counts persists across public quest likelihoods.
    seed = env.epistemic_seed("seat_0")
    persist_t = _tracker_from_seed(seed, focal_id="seat_0", slot_runner=runner)
    pre_op = env._build_relational_claim(
        speaker_id="seat_1",
        target_id="seat_3",
        claim_kind="accuse",
        polarity="deny",
    )
    assert persist_t.apply_op(pre_op, event_scope="public")
    assert persist_t.claim_counts("seat_1", "seat_3", "deny", space="public") == (1, 1)
    assert persist_t.apply_subset_likelihood(
        ("seat_0", "seat_1", "seat_2"),
        tuple(sorted(EVIL_LABELS)),
        observed_count=0,
        event_rate=0.95,
        scope="public",
    )
    k_self, k_echo = persist_t.claim_counts("seat_1", "seat_3", "deny", space="public")
    assert k_self == 1
    assert k_echo == 0

    # 2) On a fresh post-quest tracker where P_public(seat_3 in Evil) > 0.85,
    # an uninformed Servant accusing seat_3 causes < 0.005 spurious Merlin shift.
    fresh_t = _tracker_from_seed(seed, focal_id="seat_0", slot_runner=runner)
    assert fresh_t.apply_subset_likelihood(
        ("seat_0", "seat_1", "seat_2"),
        tuple(sorted(EVIL_LABELS)),
        observed_count=0,
        event_rate=0.95,
        scope="public",
    )
    p_pub_evil_3 = fresh_t.public_space.prob_subset_count(
        ("seat_3",), tuple(sorted(EVIL_LABELS)), min_count=1
    )
    assert 0.85 < p_pub_evil_3 < 1.0
    before_adv_m = fresh_t.posterior(adv_id)["seat_1"]["Merlin"]
    before_pub_m = fresh_t.posterior("public")["seat_1"]["Merlin"]
    assert fresh_t.apply_op(pre_op, event_scope="public")
    after_adv_m = fresh_t.posterior(adv_id)["seat_1"]["Merlin"]
    after_pub_m = fresh_t.posterior("public")["seat_1"]["Merlin"]
    assert abs(after_adv_m - before_adv_m) < 0.005
    assert abs(after_pub_m - before_pub_m) < 0.005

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
    assert secret_marker in first_speech.model_dump()["private_plan"]
    assert first_speech.preflight_attempts
    assert secret_marker in first_speech.preflight_attempts[0].private_plan
    assert secret_marker in first_speech.preflight_attempts[0].model_dump()["private_plan"]

    # Prompt requested two-compartment envelope and signaling mode.
    speech_prompts = [p for p in prompts_seen if '"speech"' in p]
    assert speech_prompts
    assert '"private_plan"' in speech_prompts[0]
    assert "compact asymmetric signaling" in speech_prompts[0]

    # Action selector also recorded private_plan in PlannerTurnTrace only.
    dec_trace = agents["decoder"].cognitive_trace()
    assert dec_trace.planner_turns
    assert dec_trace.planner_turns[0].private_plan == "Matching clue positions cleanly."
    assert dec_trace.planner_turns[0].model_dump()["private_plan"] == "Matching clue positions cleanly."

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

    # Illegal LLM action falling back to _fallback (used_llm=False) must clear private_plan.
    illegal_client = LLMClient(
        provider="stub",
        stub_responder=lambda _p, _s: {
            "private_plan": "Plan built around an illegal action.",
            "action_id": "not_a_legal_action",
        },
    )
    illegal_selector = FrontierActionSelector(
        memory=memory,
        focal_id="seat_0",
        genome=GEN0_GENOME,
        client=illegal_client,
        planner=None,
        coordinator=None,
        use_llm_for_actions=True,
    )
    fallback_res = illegal_selector.select(
        stage, actions, TurnContext(step=1, participants=("seat_0",))
    )
    assert fallback_res.used_llm is False
    assert fallback_res.fallback_used is True
    assert fallback_res.action_id in {"opt_a", "opt_b"}
    assert fallback_res.private_plan == ""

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
        enforcement: FrontierEnforcement = "hard",
        catastrophic: bool = False,
    ) -> ActionCandidate:
        return ActionCandidate(
            action_id=action_id,
            actor_id="seat_0",
            label=action_id,
            catastrophic=catastrophic,
            frontier_enforcement=enforcement,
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


def test_joint_turn_threads_selected_action_into_brief_and_draft_prompt() -> None:
    seen_prompts: list[str] = []

    def responder(prompt: str, _system: str | None) -> dict[str, Any]:
        seen_prompts.append(prompt)
        if "action_id" in prompt and "speech" not in prompt:
            return {"private_plan": "Reject p1.", "action_id": "reject_team"}
        return {
            "private_plan": "Explain rejection cleanly.",
            "speech": "I reject p1 based on the public mission record.",
        }

    public = ConstraintSpace.from_label_counts(
        ("p0", "p1", "p2"), {"good": 2, "evil": 1}
    )
    focal = public.copy()
    agent = CounterArcAgent(
        "p0",
        client=LLMClient("stub", stub_responder=responder),
        seat_ids=("p0", "p1", "p2"),
    )
    agent.initialize_epistemics(EpistemicSeed(public_space=public, focal_space=focal))

    approve = ActionCandidate(
        action_id="approve_team",
        actor_id="p0",
        label="Approve proposed team (p1, p2)",
        commitment_effects=(
            CommitmentEffectSpec(predicate="support", polarity="affirm", target_ids=("p1",)),
        ),
        outcome_branches=(
            OutcomeBranchSpec(
                outcome="pass",
                probability=1.0,
                leaf=PointLeafSpec(value=0.45, confidence=0.7, support=1.0, risk=0.05),
            ),
        ),
    )
    reject = ActionCandidate(
        action_id="reject_team",
        actor_id="p0",
        label="Reject proposed team (p1, p2)",
        commitment_effects=(
            CommitmentEffectSpec(predicate="support", polarity="deny", target_ids=("p1",)),
        ),
        outcome_branches=(
            OutcomeBranchSpec(
                outcome="block",
                probability=1.0,
                leaf=PointLeafSpec(value=0.60, confidence=0.9, support=1.0, risk=0.15),
            ),
        ),
    )
    joint_stage = StageSpec(
        stage_id="vote_and_speak",
        step=1,
        kind="sequential",
        modality="joint",
        actor_ids=("p0",),
        action_ids=("approve_team", "reject_team"),
        channel=ChannelSpec(channel_id="discussion", scope="public", mandatory=True),
        stimulus="Cast your vote and explain it publicly.",
    )
    decision = agent.decide(
        joint_stage,
        (approve, reject),
        context=TurnContext(step=1, participants=("p0", "p1", "p2")),
    )
    assert decision.action_id == "reject_team"
    assert decision.utterance is not None
    assert agent.last_persuasion_brief is not None
    assert agent.last_persuasion_brief.selected_action == reject
    assert (
        "Selected same-turn action: reject_team (Reject proposed team (p1, p2)) "
        "[commitment_effects: support:deny(p1)]."
    ) in agent.last_persuasion_brief.prompt_fragment
    speech_prompts = [p for p in seen_prompts if '"speech"' in p]
    assert len(speech_prompts) == 1
    assert "Selected same-turn action: reject_team" in speech_prompts[0]
    assert "support:deny(p1)" in speech_prompts[0]

    # Pure singleton communication stage does NOT inject a fake selected_action.
    pure_comm_stage = StageSpec(
        stage_id="discuss_only",
        step=2,
        kind="sequential",
        modality="communication",
        actor_ids=("p0",),
        action_ids=("speak",),
        channel=ChannelSpec(channel_id="discussion", scope="public", mandatory=True),
        stimulus="Discuss publicly.",
    )
    _ = agent.decide(
        pure_comm_stage,
        (ActionCandidate(action_id="speak", actor_id="p0", label="Speak"),),
        context=TurnContext(step=2, participants=("p0", "p1", "p2")),
    )
    assert agent.last_persuasion_brief is not None
    assert agent.last_persuasion_brief.selected_action is None
    assert "Selected same-turn action:" not in agent.last_persuasion_brief.prompt_fragment


def test_preflight_catches_same_turn_prose_and_structured_action_contradictions() -> None:
    from counterarc.core.sanitizers import SentenceFilteringSanitizer

    selected_attack = ActionCandidate(
        action_id="attack_p1",
        actor_id="p0",
        label="Move against p1",
        commitment_effects=(
            CommitmentEffectSpec(predicate="support", polarity="deny", target_ids=("p1",)),
            CommitmentEffectSpec(predicate="trust", polarity="deny", target_ids=("p1",)),
        ),
    )

    # 1. Multi-sentence prose contradiction: SentenceFilteringSanitizer strips only the
    # contradicting commitment sentence and keeps the aligned sentence.
    pipeline = _pipeline(
        responder=lambda _prompt, _system: {
            "speech": "The northern border needs attention. I will support p1 this season."
        }
    )
    outcome = pipeline.generate(
        1,
        stage_id="joint_orders",
        stimulus="Submit orders and press.",
        channel=ChannelSpec(channel_id="press", mandatory=True),
        sanitizer=SentenceFilteringSanitizer(),
        selected_action=selected_attack,
    )
    assert outcome.sanitized is True
    assert outcome.text == "The northern border needs attention."
    assert outcome.commitments == ()
    assert outcome.trace is not None
    assert len(outcome.trace.preflight_attempts) == 2
    first_attempt = outcome.trace.preflight_attempts[0]
    assert first_attempt.passed is False
    assert first_attempt.scorecard is not None
    assert any(
        issue.code == "speech_action_contradiction"
        and issue.rule_id == "speech_action_alignment"
        for issue in first_attempt.scorecard.issues
    )

    # Critic routes speech_action_alignment preflight failures to persuasion_framer.md.
    trace = EpisodeCognitiveTrace(seat_id="p0", speech_turns=(outcome.trace,))
    report = EpistemicCritic(schema=DEFAULT_COGNITIVE_SCHEMA).critique_episode(
        pipeline.memory.world,
        focal_id="p0",
        cognitive_trace=cast(CognitiveTraceLike, trace),
    )
    assert any(
        case.target_slot == "persuasion_framer.md"
        and case.category == "speech_action_contradiction"
        for case in report.cases
    )

    # 2. Structured speech_acts contradiction even without prose regex verb match.
    structured_pipeline = _pipeline(
        responder=lambda _prompt, _system: {
            "speech": "My full backing goes to p1 today.",
            "speech_acts": [
                {
                    "predicate": "support",
                    "polarity": "affirm",
                    "target_ids": ["p1"],
                    "summary": "",
                }
            ],
        }
    )
    structured_outcome = structured_pipeline.generate(
        1,
        stage_id="joint_orders",
        stimulus="Submit orders and press.",
        channel=ChannelSpec(channel_id="press", mandatory=True),
        selected_action=selected_attack,
    )
    assert structured_outcome.sanitized is True
    assert structured_outcome.is_fallback is True
    assert structured_outcome.commitments == ()
    assert structured_outcome.speech_acts == ()

    # 3. Aligned negative structured speech_acts ("support:deny") are preserved
    # rather than misparsed as "support:affirm" by acts_verifier.
    aligned_structured_pipeline = _pipeline(
        responder=lambda _prompt, _system: {
            "speech": "I oppose p1 this season.",
            "speech_acts": [
                {
                    "predicate": "support",
                    "polarity": "deny",
                    "target_ids": ["p1"],
                    "summary": "I oppose p1 this season.",
                }
            ],
        }
    )
    aligned_outcome = aligned_structured_pipeline.generate(
        1,
        stage_id="joint_orders",
        stimulus="Submit orders and press.",
        channel=ChannelSpec(channel_id="press", mandatory=True),
        selected_action=selected_attack,
    )
    assert aligned_outcome.sanitized is False
    assert aligned_outcome.is_fallback is False
    assert any(
        act.predicate == "support"
        and act.polarity == "deny"
        and act.target_ids == ("p1",)
        for act in aligned_outcome.speech_acts
    )


def test_preflight_capacity_exclusion_allows_trust_but_blocks_explicit_inclusion_and_ranks_bon() -> None:
    propose_p0_p1 = ActionCandidate(
        action_id="propose_p0_p1",
        actor_id="p0",
        label="Propose team p0, p1",
        commitment_effects=(
            CommitmentEffectSpec(predicate="include", polarity="include", target_ids=("p0",)),
            CommitmentEffectSpec(predicate="include", polarity="include", target_ids=("p1",)),
            CommitmentEffectSpec(predicate="include", polarity="exclude", target_ids=("p2",)),
        ),
    )

    # Saying "I trust p2" while proposing a 2-seat team {p0, p1} is allowed.
    trust_pipeline = _pipeline(
        responder=lambda _prompt, _system: {
            "speech": "I am including p1 on Quest 1, and I still trust p2 for later."
        }
    )
    trust_outcome = trust_pipeline.generate(
        1,
        stage_id="propose_and_speak",
        stimulus="Propose a 2-player team.",
        channel=ChannelSpec(channel_id="discussion", mandatory=True),
        brief=_brief(4),
        selected_action=propose_p0_p1,
    )
    assert trust_outcome.sanitized is False
    assert "trust p2" in trust_outcome.text

    # Rejecting a tainted 2-player team {p1, p2} (support:deny on p1 and p2) allows
    # trusting p1 while rejecting because of p2, matching require_same_predicate=True.
    reject_tainted_team = ActionCandidate(
        action_id="reject_p1_p2",
        actor_id="p0",
        label="Reject team p1, p2",
        commitment_effects=(
            CommitmentEffectSpec(predicate="support", polarity="deny", target_ids=("p1",)),
            CommitmentEffectSpec(predicate="support", polarity="deny", target_ids=("p2",)),
        ),
    )
    reject_pipeline = _pipeline(
        responder=lambda _prompt, _system: {
            "speech": "I trust p1, but I reject p2 on this mission."
        }
    )
    reject_outcome = reject_pipeline.generate(
        1,
        stage_id="vote_and_speak",
        stimulus="Vote on team p1, p2.",
        channel=ChannelSpec(channel_id="discussion", mandatory=True),
        brief=_brief(4),
        selected_action=reject_tainted_team,
    )
    assert reject_outcome.sanitized is False
    assert "I trust p1" in reject_outcome.text

    # Accusing p1 while proposing p1 (include:include(p1)) is caught as a contradiction.
    accuse_included_pipeline = _pipeline(
        responder=lambda _prompt, _system: {
            "speech": "I accuse p1 of sabotage."
        }
    )
    accuse_outcome = accuse_included_pipeline.generate(
        1,
        stage_id="propose_and_speak",
        stimulus="Propose a 2-player team.",
        channel=ChannelSpec(channel_id="discussion", mandatory=True),
        brief=_brief(4),
        selected_action=propose_p0_p1,
    )
    assert accuse_outcome.sanitized is True
    assert accuse_outcome.is_fallback is True

    # Best-of-2: draft 0 falsely claims "I will include p2" (contradicts include:exclude(p2)),
    # while draft 1 aligns with propose_p0_p1 and wins unsanitized.
    calls = {"n": 0}

    def bon_responder(_prompt: str, _system: str | None) -> Mapping[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            return {"speech": "I will include p2 on this team."}
        return {"speech": "I am including p1 and leaving p2 off this two-seat mission."}

    bon_pipeline = _pipeline(responder=bon_responder, best_of_n=2)
    bon_outcome = bon_pipeline.generate(
        1,
        stage_id="propose_and_speak",
        stimulus="Propose a 2-player team.",
        channel=ChannelSpec(channel_id="discussion", mandatory=True),
        brief=_brief(4),
        selected_action=propose_p0_p1,
    )
    assert bon_outcome.sanitized is False
    assert bon_outcome.text == "I am including p1 and leaving p2 off this two-seat mission."
    assert bon_outcome.trace is not None
    assert any(not attempt.passed for attempt in bon_outcome.trace.preflight_attempts)


def test_draft_posture_schedule_covers_all_modes_goal_cycling_and_action_guards() -> None:
    from dataclasses import FrozenInstanceError

    spec = DraftPostureSpec("baseline", 0.0, "")
    with pytest.raises(FrozenInstanceError):
        spec.tag = "mutated"  # type: ignore[misc]

    g_focal = GoalOption(
        goal_id="goal_primary",
        description="Build consensus around p0 and p1.",
        public_plausibility=0.82,
        focal_utility=0.75,
        undominated=True,
    )
    g_dom = GoalOption(
        goal_id="goal_dominated",
        description="Over-expose private read on p2.",
        public_plausibility=0.30,
        focal_utility=0.40,
        undominated=False,
    )
    g_runner_1 = GoalOption(
        goal_id="goal_secondary_a",
        description="Question p2's inconsistent vote history.",
        public_plausibility=0.74,
        focal_utility=0.70,
        undominated=True,
    )
    g_runner_2 = GoalOption(
        goal_id="goal_secondary_b",
        description="Keep options open between p1 and p2.",
        public_plausibility=0.79,
        focal_utility=0.62,
        undominated=True,
    )
    multi_goal_brief = PersuasionBrief(
        focal_goal=g_focal,
        ranked_goals=(g_focal, g_dom, g_runner_1, g_runner_2),
        planning=PlanningResult(candidates=(), pruned_action_ids=(), posteriors={}),
        discourse_posture=DiscoursePosture(commitment_budget=2),
        prompt_fragment="Credible persuasion brief:\nFocal goal: primary.",
    )
    single_goal_brief = PersuasionBrief(
        focal_goal=g_focal,
        ranked_goals=(g_focal, g_dom),
        planning=PlanningResult(candidates=(), pruned_action_ids=(), posteriors={}),
        discourse_posture=DiscoursePosture(commitment_budget=1),
        prompt_fragment="Credible persuasion brief:\nFocal goal: primary.",
    )
    committed_action = ActionCandidate(
        action_id="reject_team",
        actor_id="p0",
        label="Reject proposed team",
        commitment_effects=(
            CommitmentEffectSpec(
                predicate="support",
                polarity="deny",
                target_ids=("p2",),
            ),
        ),
    )

    # 1. Persuasion with runner-up undominated goals cycles across (index - 3).
    pers_sched = _draft_posture_schedule(
        6,
        discourse_mode="persuasion",
        brief=multi_goal_brief,
        selected_action=committed_action,
    )
    assert [s.tag for s in pers_sched] == [
        "baseline",
        "direct",
        "guarded",
        "alternative",
        "alternative",
        "alternative",
    ]
    assert [s.temperature for s in pers_sched] == [0.0, 0.55, 0.65, 0.75, 0.75, 0.75]
    assert pers_sched[0].directive == ""
    assert "assertive, evidence-led stance" in pers_sched[1].directive.lower()
    assert "commitment_budget=2" in pers_sched[1].directive
    assert "ally alignment" in pers_sched[1].directive.lower()
    assert "speech_acts: []" in pers_sched[2].directive
    assert "goal_secondary_a" in pers_sched[3].directive
    assert "goal_dominated" not in pers_sched[3].directive
    assert "goal_secondary_b" in pers_sched[4].directive
    assert "goal_secondary_a" in pers_sched[5].directive
    for non_baseline in pers_sched[1:]:
        assert "Do not contradict your committed same-turn action" in non_baseline.directive
        assert "reject_team" in non_baseline.directive
        assert "support:deny(p2)" in non_baseline.directive

    # Persuasion without undominated runner-up falls back to probing hypotheses.
    pers_probe = _draft_posture_schedule(
        4,
        discourse_mode="persuasion",
        brief=single_goal_brief,
        selected_action=None,
    )
    assert pers_probe[3].tag == "probing"
    assert pers_probe[3].temperature == pytest.approx(0.75)
    assert "hypotheses" in pers_probe[3].directive.lower()
    assert "Do not contradict your committed same-turn action" not in pers_probe[1].directive

    # 2. Negotiation mode with and without secondary undominated goal.
    neg_alt = _draft_posture_schedule(
        4,
        discourse_mode="negotiation",
        brief=multi_goal_brief,
        selected_action=committed_action,
    )
    assert [s.tag for s in neg_alt] == ["baseline", "direct", "guarded", "alternative"]
    assert "reciprocal offer" in neg_alt[1].directive.lower()
    assert "verifiable channel facts" in neg_alt[1].directive.lower()
    assert "guarded leverage" in neg_alt[2].directive.lower()
    assert "speech_acts: []" in neg_alt[2].directive
    assert "goal_secondary_a" in neg_alt[3].directive
    for non_baseline in neg_alt[1:]:
        assert "Do not contradict your committed same-turn action" in non_baseline.directive

    neg_fallback = _draft_posture_schedule(
        4,
        discourse_mode="negotiation",
        brief=single_goal_brief,
        selected_action=None,
    )
    assert neg_fallback[3].tag == "probing"
    assert "contingent fallback" in neg_fallback[3].directive.lower()

    # 3. Signaling mode preserves concise signal-only output format across postures.
    brief_with_action = PersuasionBrief(
        focal_goal=g_focal,
        ranked_goals=(g_focal, g_runner_1),
        planning=PlanningResult(candidates=(), pruned_action_ids=(), posteriors={}),
        discourse_posture=DiscoursePosture(commitment_budget=1),
        selected_action=committed_action,
    )
    sig_sched = _draft_posture_schedule(
        4,
        discourse_mode="signaling",
        brief=brief_with_action,
        selected_action=None,
    )
    assert [s.tag for s in sig_sched] == ["baseline", "direct", "guarded", "alternative"]
    assert [s.temperature for s in sig_sched] == [0.0, 0.55, 0.65, 0.75]
    assert sig_sched[0].directive == ""
    assert "semantic anchor" in sig_sched[1].directive.lower()
    assert "signal-only" in sig_sched[1].directive.lower()
    assert "anti-interception" in sig_sched[2].directive.lower()
    assert "cross-round clustering" in sig_sched[2].directive.lower()
    assert "orthogonal lexical/domain register" in sig_sched[3].directive.lower()
    assert "signal-only" in sig_sched[3].directive.lower()
    for non_baseline in sig_sched[1:]:
        assert "Do not contradict your committed same-turn action" in non_baseline.directive


def test_verified_speech_pipeline_applies_posture_schedule_prompts_and_temperatures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_calls: list[tuple[str, float | None]] = []
    responses = [
        {"private_plan": "baseline", "speech": "I support p1 BAD."},
        {"private_plan": "direct", "speech": "I support p1 BAD."},
        {"private_plan": "guarded", "speech": "Public facts leave p1 and p2 open."},
        {"private_plan": "probing", "speech": "I support p2 BAD."},
    ]

    pipeline = _pipeline(
        responder=lambda _p, _s: {"speech": "unused"},
        rules=[_rule("warn_rule", severity="warning", needle="BAD")],
        best_of_n=4,
    )
    orig_call = pipeline.client.call_json_api

    def spy_call_json_api(
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Any:
        idx = len(recorded_calls)
        recorded_calls.append((prompt, temperature))
        pipeline.client.stub_responder = lambda _p, _s, payload=responses[idx]: payload
        return orig_call(
            prompt,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    monkeypatch.setattr(pipeline.client, "call_json_api", spy_call_json_api)

    selected = ActionCandidate(
        action_id="hold_border",
        actor_id="p0",
        label="Hold northern border",
        commitment_effects=(
            CommitmentEffectSpec(
                predicate="support",
                polarity="affirm",
                target_ids=("p1",),
            ),
        ),
    )
    brief = _brief(2)
    prepared = pipeline.prepare_turn(1, stimulus="Negotiate border terms.")
    expected_baseline = pipeline._draft_prompt(
        prepared,
        step=1,
        stimulus="Negotiate border terms.",
        brief=brief,
        discourse_mode="negotiation",
        selected_action=selected,
    )

    outcome = pipeline.generate(
        1,
        stage_id="press_1",
        stimulus="Negotiate border terms.",
        channel=ChannelSpec(
            channel_id="press:p0-p1",
            scope="group",
            recipients=("p0", "p1"),
            discourse_mode="negotiation",
            mandatory=True,
        ),
        prepared_turn=prepared,
        brief=brief,
        selected_action=selected,
    )

    assert len(recorded_calls) == 4
    assert [temp for _prompt, temp in recorded_calls] == [0.0, 0.55, 0.65, 0.75]
    assert recorded_calls[0][0] == expected_baseline
    assert "DRAFT POSTURE" not in recorded_calls[0][0]
    assert "DRAFT POSTURE (direct):" in recorded_calls[1][0]
    assert "DRAFT POSTURE (guarded):" in recorded_calls[2][0]
    assert "DRAFT POSTURE (probing):" in recorded_calls[3][0]
    for prompt_text, _temp in recorded_calls[1:]:
        assert "hold_border" in prompt_text
        assert "support:affirm(p1)" in prompt_text
        assert prompt_text.endswith('{"predicate": "...", "polarity": "affirm|deny|include|exclude|promise", "target_ids": ["..."], "summary": "..."}]}.')

    assert outcome.text == "Public facts leave p1 and p2 open."
    assert outcome.trace is not None
    assert outcome.trace.discourse_posture["selected_draft_posture"] == "guarded"
    assert outcome.trace.winning_posture == "guarded"
    assert [attempt.posture_tag for attempt in outcome.trace.preflight_attempts] == [
        "baseline",
        "direct",
        "guarded",
        "probing",
    ]


def test_best_of_1_preserves_exact_baseline_prompt_and_trace_tags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_calls: list[tuple[str, float | None]] = []
    pipeline = _pipeline(
        responder=lambda _p, _s: {"speech": "Public facts support waiting."},
        best_of_n=1,
    )
    orig_call = pipeline.client.call_json_api

    def spy_call_json_api(
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Any:
        recorded_calls.append((prompt, temperature))
        return orig_call(
            prompt,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    monkeypatch.setattr(pipeline.client, "call_json_api", spy_call_json_api)

    brief = _brief(2)
    prepared = pipeline.prepare_turn(1, stimulus="Discuss round 1.")
    expected_baseline = pipeline._draft_prompt(
        prepared,
        step=1,
        stimulus="Discuss round 1.",
        brief=brief,
        discourse_mode="persuasion",
    )

    outcome = pipeline.generate(
        1,
        stage_id="disc_1",
        stimulus="Discuss round 1.",
        channel=ChannelSpec(channel_id="public", mandatory=True),
        prepared_turn=prepared,
        brief=brief,
    )

    assert len(recorded_calls) == 1
    assert recorded_calls[0][0] == expected_baseline
    assert recorded_calls[0][1] == pytest.approx(0.0)
    assert "DRAFT POSTURE" not in recorded_calls[0][0]
    assert outcome.trace is not None
    assert outcome.trace.winning_posture == "baseline"
    assert outcome.trace.discourse_posture["selected_draft_posture"] == "baseline"
    assert [a.posture_tag for a in outcome.trace.preflight_attempts] == ["baseline"]

    # Explicit caller-supplied candidates are tagged "explicit", never "baseline".
    explicit_outcome = pipeline.generate(
        2,
        stage_id="disc_2",
        stimulus="Discuss round 2.",
        channel=ChannelSpec(channel_id="public", mandatory=True),
        candidates=["Explicit override utterance."],
        brief=brief,
    )
    assert explicit_outcome.trace is not None
    assert explicit_outcome.trace.winning_posture == "explicit"
    assert explicit_outcome.trace.discourse_posture["selected_draft_posture"] == "explicit"
    assert [a.posture_tag for a in explicit_outcome.trace.preflight_attempts] == ["explicit"]

    # Legacy archive payloads without posture fields still validate cleanly.
    legacy_attempt = PreflightAttemptTrace.model_validate(
        {"draft_text": "hello", "passed": True}
    )
    assert legacy_attempt.posture_tag == ""
    legacy_turn = SpeechTurnTrace.model_validate(
        {"step": 1, "stage_id": "s1", "committed_text": "hello"}
    )
    assert legacy_turn.winning_posture == ""


def test_posture_diversified_epistemic_reranking_unions_secondary_goal_fragile_labels() -> None:
    seats = ("p0", "p1", "p2")
    counts = {"role_a": 1, "good": 1, "evil": 1}
    public_space = ConstraintSpace.from_label_counts(seats, counts)
    focal_space = ConstraintSpace.from_label_counts(
        seats, counts, pinned_labels={"p0": ("role_a",), "p2": ("evil",)}
    )
    adv_space = ConstraintSpace.from_label_counts(
        seats, counts, pinned_labels={"p2": ("evil",)}
    )
    ally_space = ConstraintSpace.from_label_counts(
        seats, counts, pinned_labels={"p1": ("good",)}
    )

    runner = SandboxedSlotRunner(
        GEN0_GENOME.slots,
        expected_functions=DEFAULT_COGNITIVE_SCHEMA.expected_functions(),
    )
    tracker = HeterogeneousBeliefTracker(
        public_space,
        focal_space,
        focal_id="p0",
        slot_runner=runner,
        actor_ids=seats,
        group_space_mode="all",
        group_spaces=(
            GroupSpaceSpec(
                space_id="ally",
                space=ally_space,
                members=frozenset({"p0", "p1"}),
                role="ally_audience",
            ),
            GroupSpaceSpec(
                space_id="adv",
                space=adv_space,
                members=frozenset({"p2"}),
                role="adversary_observer",
            ),
        ),
    )

    focal_goal = GoalOption(
        goal_id="goal_primary",
        description="Build public caution around p2.",
        public_plausibility=0.80,
        focal_utility=0.70,
        undominated=True,
        fragile_labels=(),
    )
    secondary_goal = GoalOption(
        goal_id="goal_secondary",
        description="Push hard against p2 while protecting role_a.",
        public_plausibility=0.75,
        focal_utility=0.72,
        undominated=True,
        fragile_labels=("role_a",),
    )
    brief = PersuasionBrief(
        focal_goal=focal_goal,
        ranked_goals=(focal_goal, secondary_goal),
        planning=PlanningResult(candidates=(), pruned_action_ids=(), posteriors={}),
        discourse_posture=DiscoursePosture(
            plausibility_weight=1.0,
            observer_shift_penalty=3.0,
            commitment_budget=2,
        ),
        prompt_fragment="Brief fragment.",
    )

    guarded_claim = RelationalClaimOp(
        speaker_id="p0",
        target_id="p2",
        claim_kind="accuse",
        polarity="deny",
        target_labels=("evil",),
        informed_likelihoods={
            "role_a": (0.75, 0.25),
            "good": (0.72, 0.28),
            "evil": (0.15, 0.45),
        },
        scope="public",
    )
    leaky_alt_claim = RelationalClaimOp(
        speaker_id="p0",
        target_id="p2",
        claim_kind="accuse",
        polarity="deny",
        target_labels=("evil",),
        informed_likelihoods={
            "role_a": (0.95, 0.05),
            "good": (0.15, 0.15),
            "evil": (0.05, 0.35),
        },
        scope="public",
    )

    # Sanity check: without fragile_labels ("role_a"), leaky_alt_claim shows zero
    # identification exposure; with ("role_a",), its exposure jumps sharply.
    no_fragile = appraise_speech_ops(
        tracker, (leaky_alt_claim,), audience_space="ally", fragile_labels=()
    )
    with_fragile = appraise_speech_ops(
        tracker, (leaky_alt_claim,), audience_space="ally", fragile_labels=("role_a",)
    )
    assert no_fragile.adversary_exposure == pytest.approx(0.0)
    assert with_fragile.adversary_exposure > 0.25

    drafts_out = [
        {"speech": "Let us wait for more public votes."},
        {"speech": "I am mildly uncertain about p2."},
        {"speech": "Public voting patterns raise careful doubts about p2."},
        {"speech": "I know for a fact that p2 is evil."},
    ]
    call_idx = {"n": 0}

    def responder(_prompt: str, _system: str | None) -> Mapping[str, Any]:
        payload = drafts_out[call_idx["n"]]
        call_idx["n"] += 1
        return payload

    def preview_fn(text: str) -> tuple[RelationalClaimOp, ...]:
        if "know for a fact" in text:
            return (leaky_alt_claim,)
        if "careful doubts" in text:
            return (guarded_claim,)
        return ()

    pipeline = _pipeline(responder=responder, best_of_n=4)
    outcome = pipeline.generate(
        1,
        stage_id="disc_fragile",
        stimulus="Discuss p2.",
        channel=ChannelSpec(
            channel_id="public",
            scope="public",
            audience_space_id="ally",
            mandatory=True,
        ),
        brief=brief,
        speech_preview_fn=preview_fn,
        belief_tracker=tracker,
    )

    assert outcome.text == "Public voting patterns raise careful doubts about p2."
    assert outcome.trace is not None
    assert outcome.trace.winning_posture == "guarded"
    assert outcome.trace.discourse_posture["selected_draft_posture"] == "guarded"
    assert [attempt.posture_tag for attempt in outcome.trace.preflight_attempts] == [
        "baseline",
        "direct",
        "guarded",
        "alternative",
    ]


def test_preflight_deduplicates_identical_draft_verifications_across_postures() -> None:
    calls = {"n": 0}

    def counting_check(ctx: Any) -> Sequence[VerificationIssue]:
        calls["n"] += 1
        if "SECRET" in ctx.target_text:
            return [
                VerificationIssue(
                    rule_id="counting_rule",
                    code="secret_leak",
                    dimension="epistemic_safety",
                    severity="error",
                    message="secret leaked",
                    span="SECRET",
                )
            ]
        return []

    rule = CallableVerificationRule(
        "counting_rule", counting_check, dimension="epistemic_safety"
    )

    # Identical passing text across two postures: rule runs once, both attempts recorded.
    pass_pipeline = _pipeline(
        responder=lambda _p, _s: {"speech": "Public evidence favors patience."},
        rules=[rule],
        best_of_n=2,
    )
    pass_outcome = pass_pipeline.generate(
        1,
        stage_id="dedup_pass",
        stimulus="Discuss.",
        channel=ChannelSpec(channel_id="public", mandatory=True),
        brief=_brief(2),
    )
    assert calls["n"] == 1
    assert pass_outcome.trace is not None
    assert [a.posture_tag for a in pass_outcome.trace.preflight_attempts] == [
        "baseline",
        "direct",
    ]

    # Identical failing text across two postures: fails once + fallback verified once = +2 calls.
    calls["n"] = 0
    fail_pipeline = _pipeline(
        responder=lambda _p, _s: {"speech": "SECRET private note."},
        rules=[rule],
        best_of_n=2,
    )
    fail_outcome = fail_pipeline.generate(
        1,
        stage_id="dedup_fail",
        stimulus="Discuss.",
        channel=ChannelSpec(channel_id="public", mandatory=True),
        brief=_brief(2),
    )
    assert calls["n"] == 2
    assert fail_outcome.sanitized is True
    assert fail_outcome.trace is not None
    assert [a.posture_tag for a in fail_outcome.trace.preflight_attempts] == [
        "baseline",
        "baseline",
        "direct",
        "direct",
    ]


def test_forked_listener_appraisal_seam_reranks_multi_step_listener_frontier_shift() -> None:
    seats = ("p0", "p1", "p2")
    counts = {"role_a": 1, "good": 1, "evil": 1}
    public_space = ConstraintSpace.from_label_counts(seats, counts)
    p0_focal = ConstraintSpace.from_label_counts(
        seats, counts, pinned_labels={"p0": ("role_a",), "p2": ("evil",)}
    )
    p1_focal = ConstraintSpace.from_label_counts(
        seats, counts, pinned_labels={"p1": ("good",)}
    )
    p2_focal = ConstraintSpace.from_label_counts(
        seats, counts, pinned_labels={"p2": ("evil",)}
    )

    runner = SandboxedSlotRunner(
        GEN0_GENOME.slots,
        expected_functions=DEFAULT_COGNITIVE_SCHEMA.expected_functions(),
    )
    speaker_tracker = HeterogeneousBeliefTracker(
        public_space,
        p0_focal,
        focal_id="p0",
        slot_runner=runner,
        actor_ids=seats,
    )
    ally_client = LLMClient("stub")
    adv_client = LLMClient("stub")
    ally = CounterArcAgent(
        "p1",
        genome=GEN0_GENOME,
        client=ally_client,
        seat_ids=seats,
        use_llm_for_actions=False,
    )
    ally.initialize_epistemics(
        EpistemicSeed(public_space=public_space, focal_space=p1_focal)
    )
    adversary = CounterArcAgent(
        "p2",
        genome=GEN0_GENOME,
        client=adv_client,
        seat_ids=seats,
        use_llm_for_actions=False,
    )
    adversary.initialize_epistemics(
        EpistemicSeed(public_space=public_space, focal_space=p2_focal)
    )
    assert isinstance(ally, ForkableListener)
    assert isinstance(adversary, ForkableListener)
    assert ally.belief_tracker is not None
    assert adversary.belief_tracker is not None
    assert ally.planner is not None
    assert adversary.planner is not None

    ally_marginals_before = ally.belief_tracker.focal_space.marginals()
    adv_marginals_before = adversary.belief_tracker.focal_space.marginals()
    ally_head_before = ally.memory.timeline.info().head_step
    adv_head_before = adversary.memory.timeline.info().head_step
    ally_leafs_before = ally.planner.last_leaf_payloads
    adv_leafs_before = adversary.planner.last_leaf_payloads

    ally_next_actions = (
        ActionCandidate(
            action_id="cooperate_with_p0",
            actor_id="p1",
            label="Cooperate with p0 against p2",
            outcome_branches=(
                OutcomeBranchSpec(
                    outcome="success",
                    probability=1.0,
                    leaf=SubsetThresholdLeafSpec(
                        entities=("p2",),
                        target_labels=("evil",),
                        threshold_count=1,
                        activation_rate=1.0,
                        below_threshold_value=0.0,
                        above_threshold_value=1.0,
                    ),
                ),
            ),
        ),
        ActionCandidate(
            action_id="stall_vote",
            actor_id="p1",
            label="Stall and distrust everyone",
            outcome_branches=(
                OutcomeBranchSpec(
                    outcome="neutral",
                    probability=1.0,
                    leaf=PointLeafSpec(value=0.5),
                ),
            ),
        ),
    )
    adv_next_actions = (
        ActionCandidate(
            action_id="assassinate_p0",
            actor_id="p2",
            label="Target p0 as role_a",
            outcome_branches=(
                OutcomeBranchSpec(
                    outcome="hit",
                    probability=1.0,
                    leaf=SubsetThresholdLeafSpec(
                        entities=("p0",),
                        target_labels=("role_a",),
                        threshold_count=1,
                        activation_rate=1.0,
                        below_threshold_value=0.0,
                        above_threshold_value=1.0,
                    ),
                ),
            ),
        ),
        ActionCandidate(
            action_id="assassinate_p1",
            actor_id="p2",
            label="Target p1 as role_a",
            outcome_branches=(
                OutcomeBranchSpec(
                    outcome="hit",
                    probability=1.0,
                    leaf=SubsetThresholdLeafSpec(
                        entities=("p1",),
                        target_labels=("role_a",),
                        threshold_count=1,
                        activation_rate=1.0,
                        below_threshold_value=0.0,
                        above_threshold_value=1.0,
                    ),
                ),
            ),
        ),
    )

    guarded_claim = RelationalClaimOp(
        speaker_id="p0",
        target_id="p2",
        claim_kind="accuse",
        polarity="deny",
        target_labels=("evil",),
        informed_likelihoods={
            "role_a": (0.75, 0.25),
            "good": (0.72, 0.28),
            "evil": (0.15, 0.45),
        },
        scope="public",
    )
    leaky_claim = RelationalClaimOp(
        speaker_id="p0",
        target_id="p2",
        claim_kind="accuse",
        polarity="deny",
        target_labels=("evil",),
        informed_likelihoods={
            "role_a": (0.95, 0.05),
            "good": (0.15, 0.15),
            "evil": (0.05, 0.35),
        },
        scope="public",
    )

    def ops_for_draft(text: str) -> tuple[RelationalClaimOp, ...]:
        if "certain p2 is evil" in text:
            return (leaky_claim,)
        if "public evidence points to p2" in text:
            return (guarded_claim,)
        return ()

    drafts_out = [
        {"speech": "Let us observe more before deciding."},
        {"speech": "I am certain p2 is evil."},
        {"speech": "The public evidence points to p2 as the risk."},
    ]
    call_idx = {"n": 0}

    def responder(_prompt: str, _system: str | None) -> Mapping[str, Any]:
        payload = drafts_out[call_idx["n"]]
        call_idx["n"] += 1
        return payload

    pre_cache: dict[str, Any] = {}
    listeners: Mapping[str, ForkableListener] = {"p1": ally, "p2": adversary}

    def appraisal_fn(draft_text: str) -> Any:
        return appraise_utterance_with_forked_listeners(
            speaker_tracker,
            listeners,
            speaker_id="p0",
            draft_text=draft_text,
            step=1,
            channel_id="public",
            scope="public",
            epistemic_ops=ops_for_draft(draft_text),
            ally_ids=("p1",),
            adversary_ids=("p2",),
            fragile_labels=("role_a",),
            listener_next_actions={"p1": ally_next_actions, "p2": adv_next_actions},
            ally_preferred_actions={"p1": ("cooperate_with_p0",)},
            adversary_feared_actions={"p2": ("assassinate_p0",)},
            pre_planning_cache=pre_cache,
        )

    # Confirm the forked listener appraisal distinguishes inert, leaky, and guarded drafts.
    inert_app = appraisal_fn(drafts_out[0]["speech"])
    leaky_app = appraisal_fn(drafts_out[1]["speech"])
    guarded_app = appraisal_fn(drafts_out[2]["speech"])
    assert inert_app.ally_alignment == pytest.approx(0.0)
    assert guarded_app.ally_alignment > 0.0
    assert leaky_app.adversary_exposure > guarded_app.adversary_exposure + 0.15

    brief = PersuasionBrief(
        focal_goal=None,
        ranked_goals=(),
        planning=PlanningResult(candidates=(), pruned_action_ids=(), posteriors={}),
        discourse_posture=DiscoursePosture(
            plausibility_weight=1.5,
            observer_shift_penalty=2.5,
            commitment_budget=2,
        ),
        prompt_fragment="",
    )
    pipeline = _pipeline(responder=responder, best_of_n=3)
    outcome = pipeline.generate(
        1,
        stage_id="forked_listener_rerank",
        stimulus="Speak to the table.",
        channel=ChannelSpec(channel_id="public", scope="public", mandatory=True),
        brief=brief,
        speech_appraisal_fn=appraisal_fn,
    )

    assert outcome.text == "The public evidence points to p2 as the risk."
    assert outcome.trace is not None
    assert outcome.trace.winning_posture == "guarded"
    assert outcome.trace.discourse_posture["selected_draft_posture"] == "guarded"
    assert [a.posture_tag for a in outcome.trace.preflight_attempts] == [
        "baseline",
        "direct",
        "guarded",
    ]
    assert ally_client.total_usage.api_calls == 0
    assert adv_client.total_usage.api_calls == 0
    assert ally.belief_tracker.focal_space.marginals() == ally_marginals_before
    assert adversary.belief_tracker.focal_space.marginals() == adv_marginals_before
    assert ally.memory.timeline.info().head_step == ally_head_before
    assert adversary.memory.timeline.info().head_step == adv_head_before
    assert ally.planner.last_leaf_payloads == ally_leafs_before
    assert adversary.planner.last_leaf_payloads == adv_leafs_before

    # Mixed-scope regression (e.g. Decrypto): group-scoped ally ops inside a public
    # speech turn must reach authorized ally p1 but NEVER leak to adversary p2's fork.
    ally_ident_actions = (
        ActionCandidate(
            action_id="trust_p0_as_role_a",
            actor_id="p1",
            label="Align with p0 as role_a",
            outcome_branches=(
                OutcomeBranchSpec(
                    outcome="aligned",
                    probability=1.0,
                    leaf=SubsetThresholdLeafSpec(
                        entities=("p0",),
                        target_labels=("role_a",),
                        threshold_count=1,
                        activation_rate=1.0,
                        below_threshold_value=0.0,
                        above_threshold_value=1.0,
                    ),
                ),
            ),
        ),
        ActionCandidate(
            action_id="hedge_p0",
            actor_id="p1",
            label="Hedge",
            outcome_branches=(
                OutcomeBranchSpec(
                    outcome="neutral",
                    probability=1.0,
                    leaf=PointLeafSpec(value=0.5),
                ),
            ),
        ),
    )
    mixed_ops: tuple[ActionLikelihoodOp, ...] = (
        ActionLikelihoodOp(
            actor_id="p0",
            action="broadcast",
            legal_actions=("broadcast",),
            public_label_likelihoods={"role_a": 1.0, "good": 1.0, "evil": 1.0},
            scope="public",
            force_likelihood_update=True,
        ),
        ActionLikelihoodOp(
            actor_id="p0",
            action="team_channel_clue",
            legal_actions=("team_channel_clue",),
            public_label_likelihoods={"role_a": 0.98, "good": 0.01, "evil": 0.01},
            scope="group",
            group_members=("p0", "p1"),
            force_likelihood_update=True,
        ),
    )
    mixed_appraisal = appraise_utterance_with_forked_listeners(
        speaker_tracker,
        listeners,
        speaker_id="p0",
        draft_text="Mixed-scope broadcast clue.",
        step=2,
        channel_id="public",
        scope="public",
        epistemic_ops=mixed_ops,
        ally_ids=("p1",),
        adversary_ids=("p2",),
        fragile_labels=("role_a",),
        listener_next_actions={"p1": ally_ident_actions, "p2": adv_next_actions},
        ally_preferred_actions={"p1": ("trust_p0_as_role_a",)},
        adversary_feared_actions={"p2": ("assassinate_p0",)},
    )
    assert mixed_appraisal.ally_alignment > 0.04
    assert mixed_appraisal.adversary_exposure == pytest.approx(0.0, abs=1e-9)
    assert mixed_appraisal.identification_delta == pytest.approx(0.0, abs=1e-9)
