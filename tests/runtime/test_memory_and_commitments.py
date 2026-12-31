from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from canonarc.models import CommitmentRecord
from canonarc.store import InMemoryBackend
from canonarc.tom import ConstraintSpace

from counterarc.archive.store import TraceArchive
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ActionLikelihoodOp,
    CommitmentEffectSpec,
    CommitmentObservedOp,
    EpistemicSeed,
    ObservationEvent,
    OutcomeBranchSpec,
    PointLeafSpec,
)
from counterarc.core.llm import LLMClient
from counterarc.core.sandbox import (
    SandboxedSlotRunner,
    SandboxValidator,
)
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.memory import WorldMemoryAdapter
from counterarc.runtime.planner import SpeculativeSignalingPlanner
from counterarc.runtime.schema import (
    DEFAULT_COGNITIVE_SCHEMA,
    GEN0_GENOME,
)
from counterarc.runtime.tom import (
    HeterogeneousBeliefTracker,
)


def test_planner_uses_memory_active_commitments_and_supersedes_polarity() -> None:
    memory = WorldMemoryAdapter("seat_0", seat_ids=("seat_0", "seat_1", "seat_2"))
    memory.ingest_event(
        ObservationEvent(
            event_id="c_affirm",
            step=1,
            actor_id="seat_0",
            summary="seat_0 will support seat_1.",
            utterance_text="seat_0 will support seat_1.",
        )
    )
    # Supersede with opposite polarity at the SAME step (checks inclusive=True too).
    memory.ingest_event(
        ObservationEvent(
            event_id="c_deny",
            step=1,
            actor_id="seat_0",
            summary="seat_0 will not support seat_1.",
            utterance_text="seat_0 will not support seat_1.",
        )
    )
    agent = CounterArcAgent("seat_0", seat_ids=("seat_0", "seat_1", "seat_2"))
    # Direct planner check with memory provider.
    space = ConstraintSpace.from_label_counts(
        ("seat_0", "seat_1", "seat_2"), {"a": 2, "b": 1}
    )
    tracker = HeterogeneousBeliefTracker(
        space, space.copy(), focal_id="seat_0", slot_runner=SandboxedSlotRunner(GEN0_GENOME.slots)
    )
    planner = SpeculativeSignalingPlanner(
        memory.timeline,
        "seat_0",
        tracker,
        SandboxedSlotRunner(GEN0_GENOME.slots),
        active_commitments_provider=memory.active_commitments,
    )
    deny_action = ActionCandidate(
        action_id="deny_now",
        actor_id="seat_0",
        commitment_effects=(
            CommitmentEffectSpec(predicate="support", polarity="deny", target_ids=("seat_1",)),
        ),
        outcome_branches=(OutcomeBranchSpec(probability=1.0, leaf=PointLeafSpec(value=0.5)),),
    )
    affirm_action = ActionCandidate(
        action_id="affirm_now",
        actor_id="seat_0",
        commitment_effects=(
            CommitmentEffectSpec(predicate="support", polarity="affirm", target_ids=("seat_1",)),
        ),
        outcome_branches=(OutcomeBranchSpec(probability=1.0, leaf=PointLeafSpec(value=0.5)),),
    )
    res_deny = planner.evaluate([deny_action], step=1, actor_id="seat_0")
    res_affirm = planner.evaluate([affirm_action], step=1, actor_id="seat_0")
    # Deny honors the latest polarity -> 0 breaches; affirm contradicts it -> 1 breach.
    assert res_deny.by_id("deny_now").commitment_breach_ids == ()
    assert len(res_affirm.by_id("affirm_now").commitment_breach_ids) == 1
    # Together, the breach penalty causes deny_now to dominate and prune affirm_now.
    res = planner.evaluate([deny_action, affirm_action], step=1, actor_id="seat_0")
    assert res.by_id("deny_now").commitment_breach_ids == ()
    assert "affirm_now" in res.pruned_action_ids
    assert agent.speech._default_query().inclusive is True

    # Default planner without provider does not scrape the timeline.
    default_planner = SpeculativeSignalingPlanner(
        memory.timeline, "seat_0", tracker, SandboxedSlotRunner(GEN0_GENOME.slots)
    )
    assert default_planner.evaluate([affirm_action], step=1, actor_id="seat_0").by_id(
        "affirm_now"
    ).commitment_breach_ids == ()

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

def _three_seat_spaces() -> tuple[ConstraintSpace, ConstraintSpace, ConstraintSpace]:
    entities = ("p0", "p1", "p2")
    counts = {"ally": 2, "rival": 1}
    public = ConstraintSpace.from_label_counts(entities, counts)
    focal = ConstraintSpace.from_label_counts(
        entities, counts, pinned_labels={"p0": ("ally",)}
    )
    group = ConstraintSpace.from_label_counts(
        entities, counts, pinned_labels={"p1": ("ally",)}
    )
    return public, focal, group

def test_agent_from_snapshot_and_fork_isolation() -> None:
    public, focal, _ = _three_seat_spaces()
    agent = CounterArcAgent(
        "p0",
        genome=GEN0_GENOME,
        client=LLMClient(provider="stub"),
        seat_ids=("p0", "p1", "p2"),
    )
    agent.initialize_epistemics(EpistemicSeed(public_space=public, focal_space=focal))
    forked = agent.fork()
    assert forked.config is agent.config
    assert forked.belief_tracker is not None and agent.belief_tracker is not None
    forked.belief_tracker.observe(
        ActionLikelihoodOp(
            actor_id="p1",
            action="act",
            legal_actions=("act", "pass"),
            public_label_likelihoods={"ally": 0.9, "rival": 0.1},
            scope="public",
        )
    )
    assert forked.belief_tracker.public_space.marginals() != agent.belief_tracker.public_space.marginals()
    assert DEFAULT_COGNITIVE_SCHEMA is not None

def test_memory_ephemeral_fork_export_and_contradictions(tmp_path: Path) -> None:
    mem = WorldMemoryAdapter("alice", seat_ids=("alice", "bob", "carol"))
    assert isinstance(mem.world.store, InMemoryBackend)

    # Bilateral promise at step 1 by bob toward carol.
    ev1 = ObservationEvent(
        event_id="ev_dm_1",
        step=1,
        kind="group_speech",
        actor_id="bob",
        summary="I will support carol.",
        scope="group",
        group_members=("alice", "bob"),
        channel_id="dm_alice_bob",
        utterance_text="I will support carol.",
    )
    assert mem.ingest_event(ev1) == ()
    assert len(mem.active_commitments(actor_id="bob")) == 1

    # Fork before summit reversal and check isolation.
    forked = mem.fork()
    snap = mem.snapshot()

    # Action breach of bob's bilateral promise (checked before any intervening
    # summit episode mentioning carol suppresses breach attribution).
    ev_act = ObservationEvent(
        event_id="ev_act_2",
        step=2,
        kind="action",
        actor_id="bob",
        summary="bob rejected carol",
        scope="public",
        epistemic_ops=(
            ActionLikelihoodOp(
                actor_id="bob",
                action="reject_carol",
                legal_actions=("support_carol", "reject_carol"),
                commitment_effects=(
                    CommitmentEffectSpec(
                        predicate="support",
                        polarity="deny",
                        target_ids=("carol",),
                    ),
                ),
            ),
        ),
    )
    breaches = mem.ingest_event(ev_act)
    assert any(b.kind == "commitment_breach" and b.actor_id == "bob" for b in breaches)

    # Bilateral promise toward dave followed by summit reversal (facade_reversal).
    mem.register_entity("dave")
    mem.ingest_event(
        ObservationEvent(
            event_id="ev_dm_3",
            step=3,
            kind="group_speech",
            actor_id="bob",
            summary="I will support dave.",
            scope="group",
            group_members=("alice", "bob"),
            channel_id="dm_alice_bob",
            utterance_text="I will support dave.",
        )
    )
    reversals = mem.ingest_event(
        ObservationEvent(
            event_id="ev_summit_4",
            step=4,
            kind="public_speech",
            actor_id="bob",
            summary="I will oppose dave.",
            scope="public",
            channel_id="summit",
            utterance_text="I will oppose dave.",
        )
    )
    assert any(r.kind == "facade_reversal" and r.actor_id == "bob" for r in reversals)
    assert len(forked.facade_reversals) == 0

    # Export ephemeral world to SQLite via TraceArchive.
    archive = TraceArchive(tmp_path)
    archive.write_candidate(
        GEN0_GENOME,
        generation=0,
        index=0,
        objectives={"score": 0.5},
        worlds={"alice_ep0": (mem.world, "main")},
    )
    sqlite_files = list((archive.candidate_dir("gen_0000_cand_000") / "worlds").glob("*.sqlite"))
    assert len(sqlite_files) == 1 and sqlite_files[0].stat().st_size > 0

    # Restore clears post-snapshot reversals and commitments cleanly.
    mem.restore(snap)
    assert len(mem.facade_reversals) == 0
    assert len(mem.active_commitments(actor_id="bob")) == 1
    assert isinstance(mem.commitments[0], CommitmentRecord)

def test_bug6_facade_reversal_retires_prior_and_restore_preserves_branches() -> None:
    mem = WorldMemoryAdapter("alice", seat_ids=("alice", "bob", "dave"))
    # Bilateral promise at step 1 by bob toward dave.
    mem.ingest_event(
        ObservationEvent(
            event_id="dm_1",
            step=1,
            kind="group_speech",
            actor_id="bob",
            summary="I will support dave.",
            scope="group",
            group_members=("alice", "bob"),
            channel_id="dm_alice_bob",
            utterance_text="I will support dave.",
        )
    )
    assert len(mem.active_commitments(actor_id="bob")) == 1

    # Summit reversal at step 2 retires the contradicted bilateral promise.
    rev1 = mem.ingest_event(
        ObservationEvent(
            event_id="summit_2",
            step=2,
            kind="public_speech",
            actor_id="bob",
            summary="I will oppose dave.",
            scope="public",
            channel_id="summit",
            utterance_text="I will oppose dave.",
        )
    )
    assert any(r.kind == "facade_reversal" and r.actor_id == "bob" for r in rev1)

    # A second summit turn repeating the opposition must NOT emit a duplicate reversal.
    rev2 = mem.ingest_event(
        ObservationEvent(
            event_id="summit_3",
            step=3,
            kind="public_speech",
            actor_id="bob",
            summary="I will oppose dave.",
            scope="public",
            channel_id="summit",
            utterance_text="I will oppose dave.",
        )
    )
    assert not any(r.kind == "facade_reversal" for r in rev2)

    # A subsequent action denying dave must NOT breach the already-retired bilateral promise.
    breaches = mem.ingest_event(
        ObservationEvent(
            event_id="act_4",
            step=4,
            kind="action",
            actor_id="bob",
            summary="bob rejected dave",
            scope="public",
            epistemic_ops=(
                ActionLikelihoodOp(
                    actor_id="bob",
                    action="reject_dave",
                    legal_actions=("support_dave", "reject_dave"),
                    commitment_effects=(
                        CommitmentEffectSpec(
                            predicate="support",
                            polarity="deny",
                            target_ids=("dave",),
                        ),
                    ),
                ),
            ),
        )
    )
    assert not any(b.kind == "commitment_breach" for b in breaches)

    # Snapshot before advancing, fork a child branch past snap.head_step, then restore().
    snap = mem.snapshot()
    mem.ingest_event(
        ObservationEvent(
            event_id="summit_5",
            step=5,
            kind="public_speech",
            actor_id="bob",
            summary="I trust dave.",
            scope="public",
            channel_id="summit",
            utterance_text="I trust dave.",
        )
    )
    child = mem.fork()
    child_tl_id = str(child.timeline.timeline_id)
    child_head_before = int(child.timeline.info().head_step)

    mem.restore(snap)
    # Child branch created past snap.head_step must remain intact and queryable!
    assert str(mem.world.timeline(child_tl_id).timeline_id) == child_tl_id
    assert int(mem.world.timeline(child_tl_id).info().head_step) == child_head_before
    assert int(mem.timeline.info().head_step) == int(snap.head_step)
