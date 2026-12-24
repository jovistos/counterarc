from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from canonarc.models import VerificationScorecard
from canonarc.verify.models import CallableVerificationRule, VerificationIssue

from counterarc.core.channels import ChannelSpec
from counterarc.core.genome_schema import (
    DEFAULT_COGNITIVE_SCHEMA,
    GEN0_GENOME,
)
from counterarc.core.llm import LLMClient
from counterarc.core.sandbox import SandboxedSlotRunner, SandboxValidator
from counterarc.critic.postmortem import EpistemicCritic
from counterarc.league.anti_cipher import FrozenListenerGate
from counterarc.runtime.genome import DEFAULT_COGNITIVE_SCHEMA as RUNTIME_SCHEMA
from counterarc.runtime.memory import WorldMemoryAdapter
from counterarc.runtime.persuasion import (
    CrediblePersuasionFramer,
    DiscoursePosture,
    PersuasionBrief,
)
from counterarc.runtime.planner import PlannedAction, PlanningResult
from counterarc.runtime.speech import (
    VerifiedSpeechPipeline,
    _Accepted,
    _PreflightOutcome,
)
from counterarc.runtime.trace import EpisodeCognitiveTrace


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
    from conftest import build_toy_package
    from counterarc.suite.harness import BenchmarkSuite

    suite = BenchmarkSuite(build_toy_package(), seed=0)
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
    report = EpistemicCritic().critique_episode(
        pipeline.memory.world, focal_id="p0", cognitive_trace=trace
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
    report = EpistemicCritic().critique_episode(
        pipeline.memory.world, focal_id="p0", cognitive_trace=trace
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
    from conftest import build_toy_package
    from counterarc.suite.harness import BenchmarkSuite

    suite = BenchmarkSuite(build_toy_package(), seed=0)
    silent = suite.run_crossplay(GEN0_GENOME, [{"id": 0, "talk": False}])
    talking = suite.run_crossplay(GEN0_GENOME, [{"id": 0, "talk": True}])
    assert silent.anti_cipher_applicable is False
    assert silent.anti_cipher_passed is True
    assert talking.anti_cipher_applicable is True
    assert talking.anti_cipher_score >= 0.0


def test_observer_shift_penalty_uses_each_drafts_epistemic_safety(
    monkeypatch: Any,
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
    ) -> _PreflightOutcome:
        _ = (prepared, drafts, query, observer_povs)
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
    monkeypatch: Any,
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
    ) -> _PreflightOutcome:
        _ = (prepared, drafts, query, observer_povs)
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
    from counterarc.runtime.belief_tracker import HeterogeneousBeliefTracker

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
    from counterarc.plugins.avalon.plugin import AvalonEnvPlugin
    from counterarc.plugins.decrypto.plugin import DecryptoEnvPlugin

    avalon = AvalonEnvPlugin(seed=0)
    decrypto = DecryptoEnvPlugin(seed=0)
    assert isinstance(avalon, SpeechPreviewEnv)
    assert isinstance(decrypto, SpeechPreviewEnv)
    assert isinstance(decrypto, EmbedderAwareEnv)
