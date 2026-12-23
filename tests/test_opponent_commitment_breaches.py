from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from canonarc.tom import ConstraintSpace

from counterarc.core.epistemic_ir import (
    ActionLikelihoodOp,
    CommitmentEffectSpec,
    CommitmentObservedOp,
    ObservationEvent,
)
from counterarc.core.genome_schema import (
    DEFAULT_COGNITIVE_SCHEMA,
    GEN0_GENOME,
)
from counterarc.core.sandbox import SandboxedSlotRunner, SandboxValidator
from counterarc.runtime.belief_tracker import HeterogeneousBeliefTracker
from counterarc.runtime.memory import WorldMemoryAdapter


def _memory() -> WorldMemoryAdapter:
    return WorldMemoryAdapter(
        "p0", seat_ids=("p0", "p1", "p2"), fact_predicates=()
    )


def _commitment_event(
    *,
    step: int = 0,
    scope: str = "public",
    channel_id: str | None = None,
    actor_id: str = "p1",
    text: str = "p1 will protect p2.",
    event_id: str = "commit_0",
) -> ObservationEvent:
    return ObservationEvent(
        event_id=event_id,
        step=step,
        actor_id=actor_id,
        summary=text,
        utterance_text=text,
        scope=scope,  # type: ignore[arg-type]
        group_members=("p1", "p2") if scope == "group" else (),
        channel_id=channel_id,
    )


def _breach_action_event(
    *,
    step: int = 2,
    actor_id: str = "p1",
    event_id: str = "act_2",
    channel_scope: str | None = None,
) -> ObservationEvent:
    return ObservationEvent(
        event_id=event_id,
        step=step,
        actor_id=actor_id,
        summary=f"{actor_id} attacks p2.",
        channel_id=channel_scope,
        epistemic_ops=(
            ActionLikelihoodOp(
                actor_id=actor_id,
                action="attack",
                legal_actions=("attack", "aid"),
                commitment_effects=(
                    CommitmentEffectSpec(
                        predicate="protect",
                        polarity="deny",
                        target_ids=("p2",),
                    ),
                ),
            ),
        ),
    )


def test_public_promise_breach_is_detected_without_intervening_episode() -> None:
    memory = _memory()
    assert memory.ingest_event(_commitment_event()) == ()
    assert any(
        record.predicate == "protect"
        and record.polarity == "affirm"
        and "p2" in record.target_ids
        for record in memory.commitments
    )
    breaches = memory.ingest_event(_breach_action_event())
    assert len(breaches) == 1
    assert breaches[0].actor_id == "p1"
    assert breaches[0].step == 2
    assert breaches[0].predicate == "protect"
    assert breaches[0].target_ids == ("p2",)


def test_intervening_justifying_episode_suppresses_breach() -> None:
    memory = _memory()
    memory.ingest_event(_commitment_event())
    memory.ingest_event(
        ObservationEvent(
            event_id="justify_1",
            step=1,
            actor_id="p2",
            summary="p2 attacks p1.",
            scope="public",
        )
    )
    assert memory.ingest_event(_breach_action_event()) == ()


def test_cross_channel_promise_breach_is_detected() -> None:
    memory = _memory()
    memory.ingest_event(
        _commitment_event(
            scope="group",
            channel_id="press:p1-p2",
            event_id="group_commit",
        )
    )
    breaches = memory.ingest_event(_breach_action_event())
    assert len(breaches) == 1
    assert breaches[0].channel_scope == "press:p1-p2"


def test_structured_commitment_observed_op_is_recorded() -> None:
    from counterarc.core.channels import SpeechActSpec

    memory = _memory()
    memory.ingest_event(
        ObservationEvent(
            event_id="structured_0",
            step=0,
            actor_id="p1",
            summary="p1 announces structured support.",
            epistemic_ops=(
                CommitmentObservedOp(
                    actor_id="p1",
                    commitments=(
                        SpeechActSpec(
                            predicate="protect",
                            polarity="affirm",
                            target_ids=("p2",),
                            summary="p1 protects p2",
                        ),
                    ),
                ),
            ),
        )
    )
    assert any(
        record.predicate == "protect" and record.actor_id == "p1"
        for record in memory.commitments
    )
    assert len(memory.ingest_event(_breach_action_event())) == 1


def test_self_contradiction_detection_uses_memory_commitments_and_behaviors() -> None:
    memory = _memory()
    memory.ingest_event(_commitment_event(actor_id="p0", event_id="self_commit"))
    assert memory.ingest_event(_breach_action_event(actor_id="p0")) == ()
    contradictions = memory.detect_self_contradictions()
    assert contradictions
    assert contradictions[0].actor_id == "p0"


class _RecordingRunner:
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
            "evidence_sharpness": 1.0,
            "strategic_bias": 1.0,
            "noise_blend": 0.0,
            "mixture_decay": 0.0,
        }


def _tracker(runner: Any) -> HeterogeneousBeliefTracker:
    space = ConstraintSpace.from_label_counts(
        ("p0", "p1", "p2"), {"trust": 2, "enemy": 1}
    )
    return HeterogeneousBeliefTracker(
        space.copy(),
        space.copy(),
        focal_id="p0",
        slot_runner=runner,
        actor_ids=("p0", "p1", "p2"),
    )


def test_tracker_modulation_payload_exposes_breach_telemetry() -> None:
    runner = _RecordingRunner()
    tracker = _tracker(runner)
    tracker.record_breach("p1")
    tracker.apply_op(
        ActionLikelihoodOp(
            actor_id="p1",
            action="aid",
            legal_actions=("aid", "attack"),
            public_label_likelihoods={"trust": 0.7, "enemy": 0.3},
        ),
        event_scope="public",
        recent_breach_actors=frozenset({"p1"}),
    )
    assert tracker.breach_rates()["p1"] > 0.0
    assert runner.payloads
    for payload in runner.payloads:
        assert payload["actor_breach_count"] == 1
        assert payload["actor_breach_rate"] > 0.0
        assert payload["broke_recent_commitment"] is True


def test_gen0_likelihood_slot_uses_breach_telemetry_and_validates() -> None:
    spec = DEFAULT_COGNITIVE_SCHEMA.slot("likelihood_modulator.py")
    validation = SandboxValidator().validate_runtime(spec, GEN0_GENOME.slot("likelihood_modulator.py"))
    assert validation.ok, validation.errors
    runner = SandboxedSlotRunner(
        {"likelihood_modulator.py": GEN0_GENOME.slot("likelihood_modulator.py")},
        expected_functions={"likelihood_modulator.py": "modulate_observation"},
    )
    base = dict(spec.contract_samples[0])
    base["broke_recent_commitment"] = False
    base["actor_breach_rate"] = 0.0
    calm = runner.call("likelihood_modulator.py", "modulate_observation", base)
    breached = dict(base)
    breached["broke_recent_commitment"] = True
    breached["actor_breach_rate"] = 0.5
    agitated = runner.call("likelihood_modulator.py", "modulate_observation", breached)
    assert agitated["evidence_sharpness"] > calm["evidence_sharpness"]
    assert agitated["mixture_decay"] > calm["mixture_decay"]


def _affirm_breach_event(*, step: int, event_id: str) -> ObservationEvent:
    return ObservationEvent(
        event_id=event_id,
        step=step,
        actor_id="p1",
        summary="p1 aids p2.",
        epistemic_ops=(
            ActionLikelihoodOp(
                actor_id="p1",
                action="aid",
                legal_actions=("attack", "aid"),
                commitment_effects=(
                    CommitmentEffectSpec(
                        predicate="protect",
                        polarity="affirm",
                        target_ids=("p2",),
                    ),
                ),
            ),
        ),
    )


def test_later_commitment_polarity_supersedes_earlier_polarity() -> None:
    memory = _memory()
    memory.ingest_event(_commitment_event(event_id="affirm_0"))
    memory.ingest_event(
        _commitment_event(
            text="p1 will not protect p2.",
            step=1,
            event_id="deny_1",
        )
    )
    # The action honors the latest (deny) polarity and must not fire the old
    # affirmative promise.
    assert memory.ingest_event(
        _breach_action_event(step=2, event_id="deny_action")
    ) == ()
    # An affirmative action now breaches the still-active denial.
    breaches = memory.ingest_event(
        _affirm_breach_event(step=2, event_id="affirm_action")
    )
    assert len(breaches) == 1
    assert breaches[0].polarity == "deny"
    # The breached commitment is retired, so the same action cannot fire twice.
    assert memory.ingest_event(
        _affirm_breach_event(step=2, event_id="repeat_action")
    ) == ()


def test_breached_commitment_is_consumed_and_not_reported_twice() -> None:
    memory = _memory()
    memory.ingest_event(_commitment_event())
    first = memory.ingest_event(_breach_action_event(step=2, event_id="first"))
    assert len(first) == 1
    second = memory.ingest_event(_breach_action_event(step=2, event_id="second"))
    assert second == ()
