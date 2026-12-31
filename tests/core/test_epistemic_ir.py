from __future__ import annotations

import time
from typing import Any

import pytest
from canonarc.tom import BeliefSpace, ConstraintSpace

from counterarc.core.anchors import (
    FlatTranscriptLLMParticipant,
    RandomParticipant,
    ShallowParticipant,
)
from counterarc.core.channels import ChannelSpec, StageSpec
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ActionLikelihoodOp,
    EpistemicSeed,
    GroupSpaceSpec,
    ObservationEvent,
)
from counterarc.core.llm import LLMClient
from counterarc.core.ports import (
    CheckpointableEnv,
    CompositionalActionEnv,
    InfoSetSimulatorEnv,
    ProjectedFrontierEnv,
    TurnContext,
)
from counterarc.core.sanitizers import SentenceFilteringSanitizer


class _DummyBeliefSpace:
    entities = ("p0", "p1")
    labels = ("a", "b")
    conflict_detected = False

    def marginals(self) -> dict[str, dict[str, float]]:
        return {"p0": {"a": 1.0, "b": 0.0}, "p1": {"a": 0.5, "b": 0.5}}

    def group_marginals(self, target_labels: Any) -> dict[str, float]:
        _ = target_labels
        return {"p0": 1.0, "p1": 0.5}

    def prob_subset_count(self, entities: Any, target_labels: Any, *, min_count: int = 0, max_count: int | None = None) -> float:
        _ = (entities, target_labels, min_count, max_count)
        return 0.5

    def entropy(self, *, normalized: bool = True) -> float:
        _ = normalized
        return 0.5

    def apply_log_likelihood(self, *args: Any, **kwargs: Any) -> None:
        _ = (args, kwargs)

    def apply_markov_transition(self, *args: Any, **kwargs: Any) -> bool:
        _ = (args, kwargs)
        return False

    def add_constraint(self, constraint: Any) -> bool:
        _ = constraint
        return False

    def copy(self) -> _DummyBeliefSpace:
        return _DummyBeliefSpace()

def test_epistemic_ir_accepts_belief_space_protocol_and_sub_protocols_runtime_checkable() -> None:
    dummy = _DummyBeliefSpace()
    assert isinstance(dummy, BeliefSpace)
    spec = GroupSpaceSpec.coerce({"space_id": "grp_0", "space": dummy, "members": ("p0", "p1")})
    assert isinstance(spec.space, BeliefSpace)
    seed = EpistemicSeed(public_space=dummy, focal_space=dummy, group_spaces=(spec,))
    assert seed.public_space is dummy

    class _MockExtEnv:
        def projected_frontier(
            self,
            actor_id: str,
            stage: Any,
            *,
            belief_view: Any = None,
            max_candidates: int | None = None,
        ) -> tuple[ActionCandidate, ...]:
            _ = (actor_id, stage, belief_view, max_candidates)
            return ()

        def clone_state(self) -> dict[str, Any]:
            return {}

        def restore_state(self, snapshot: Any) -> None:
            _ = snapshot

        def determinize(
            self,
            actor_id: str,
            world_assignment: Any,
            *,
            seed: int | None = None,
        ) -> _MockExtEnv:
            _ = (actor_id, world_assignment, seed)
            return self

        def action_components(
            self,
            actor_id: str,
            stage: Any,
            *,
            belief_view: Any = None,
        ) -> dict[str, tuple[str, ...]]:
            _ = (actor_id, stage, belief_view)
            return {}

    class _CheckpointOnlyEnv:
        def clone_state(self) -> dict[str, Any]:
            return {}

        def restore_state(self, snapshot: Any) -> None:
            _ = snapshot

    env = _MockExtEnv()
    assert isinstance(env, ProjectedFrontierEnv)
    assert isinstance(env, CheckpointableEnv)
    assert isinstance(env, InfoSetSimulatorEnv)
    assert isinstance(env, CompositionalActionEnv)

    ckpt_only = _CheckpointOnlyEnv()
    assert isinstance(ckpt_only, CheckpointableEnv)
    assert not isinstance(ckpt_only, InfoSetSimulatorEnv)

def test_action_likelihood_op_scope_clamping_and_group_space_copy() -> None:
    op = ActionLikelihoodOp(actor_id="p0", action="act", scope="public")
    clamped_chain = op.clamped_to_envelope("chain")
    assert clamped_chain.scope == "chain"
    assert clamped_chain.group_members == ()

    clamped_group = op.clamped_to_envelope("group", ("p0", "p1"))
    assert clamped_group.scope == "group"
    assert clamped_group.group_members == ("p0", "p1")

    empty_group = ActionLikelihoodOp(
        actor_id="p0", action="act", scope="group", group_members=("", "")
    )
    assert empty_group.scope == "chain"
    assert empty_group.group_members == ()

    # GroupSpaceSpec must preserve defensive space.copy()
    space = ConstraintSpace.from_cartesian_product(("p0", "p1"), ("alpha", "beta"))
    spec = GroupSpaceSpec(space_id="g1", space=space, members=frozenset({"p0", "p1"}))
    space.log_weights[0] = -999.0
    assert isinstance(spec.space, ConstraintSpace)
    assert spec.space.log_weights[0] != pytest.approx(-999.0)

def test_anchors_shallow_random_and_flat_a0_safeguards() -> None:
    stage = StageSpec(
        stage_id="bet",
        step=1,
        kind="sequential",
        modality="joint",
        actor_ids=("p0",),
        action_ids=("fold", "check", "raise"),
        channel=ChannelSpec(channel_id="table", scope="public"),
        stimulus="Choose a betting action.",
    )
    cands = (
        ActionCandidate(action_id="fold", label="EV=-5.0", catastrophic=True),
        ActionCandidate(action_id="raise", label="bayesian_eq=0.91"),
        ActionCandidate(action_id="check", label="EV=+0.5"),
    )
    ctx = TurnContext(step=1, participants=("p0", "p1"), actor_stimulus="Your turn.")

    shallow = ShallowParticipant("p0", preferred_action_ids=("check", "call"))
    assert shallow.decide(stage, cands, context=ctx).action_id == "check"

    rand = RandomParticipant("p0", seed=7)
    for _ in range(10):
        assert rand.decide(stage, cands, context=ctx).action_id != "fold"

    prompts: list[str] = []

    def _responder(prompt: str, _sys: str | None) -> dict[str, Any]:
        prompts.append(prompt)
        return {"action_id": "check", "utterance": "Passing the action."}

    a0 = FlatTranscriptLLMParticipant(
        "p0",
        client=LLMClient(provider="stub", stub_responder=_responder),
        game_rules_header="Simple card game.",
        max_history=4,
    )
    # Manually mark client non-stub-like responder test via stub_responder check?
    # Note: stub client skips LLM in FlatTranscriptLLMParticipant when is_stub=True; verify belief_view & pinning directly.
    seed = EpistemicSeed(
        focal_space=ConstraintSpace.from_cartesian_product(("p0", "p1"), ("a", "b")),
        public_space=ConstraintSpace.from_cartesian_product(("p0", "p1"), ("a", "b")),
    )
    a0.initialize_epistemics(seed)
    assert a0.belief_view() is not None
    a0.observe(
        (
            ObservationEvent(event_id="e0", step=0, kind="secret_seed", scope="chain", chain=("p0",), summary="Private seed info."),
            *(
                ObservationEvent(event_id=f"e{i}", step=i, kind="chat", scope="public", summary=f"msg {i}")
                for i in range(1, 8)
            ),
        )
    )
    rendered = a0._render_history()
    assert "Private seed info." in rendered
    assert "msg 7" in rendered
    assert "msg 1" not in rendered
    dec = a0.decide(stage, cands, context=ctx)
    assert dec.action_id == "check"
    assert dec.utterance is not None
    assert dec.utterance.text == "Passing the action."
    assert prompts and "bayesian_eq" not in prompts[0]
    assert "EV=-5.0" not in prompts[0]
    assert "Private seed info." in prompts[0]

def test_canonarc_c0_constraint_space_copy_isolation_and_speed() -> None:
    entities = ("p0", "p1", "p2", "p3", "p4", "p5", "p6")
    labels = ("cooperative", "defensive", "exploitative")
    space = ConstraintSpace.from_cartesian_product(entities, labels)
    assert len(space.assignments) == 2187

    t0 = time.perf_counter()
    for _ in range(20):
        clone = space.copy()
    elapsed_per_copy_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0
    assert elapsed_per_copy_ms < 1.0

    # Structural sharing keeps immutable matrices shared while isolating weights.
    clone = space.copy()
    assert clone._label_matrix is space._label_matrix
    before = space.log_weights.copy()
    clone.log_weights[0] = -100.0
    clone.conflict_detected = True
    assert space.conflict_detected is False
    assert space.log_weights[0] == pytest.approx(before[0])

def test_p0_2_action_likelihood_clamped_to_envelope_intersects_group_members() -> None:
    wide_op = ActionLikelihoodOp(
        actor_id="p0",
        action="act",
        scope="group",
        group_members=("p0", "p1", "p2"),
    )
    narrowed = wide_op.clamped_to_envelope("group", ("p0", "p1"))
    assert narrowed.scope == "group"
    assert narrowed.group_members == ("p0", "p1")

    disjoint = wide_op.clamped_to_envelope("group", ("p3", "p4"))
    assert disjoint.scope == "chain"
    assert disjoint.group_members == ()

    empty_env_group = wide_op.clamped_to_envelope("group", ())
    assert empty_env_group.scope == "chain"
    assert empty_env_group.group_members == ()

    pub_op = ActionLikelihoodOp(
        actor_id="p0",
        action="act",
        scope="public",
    )
    assert pub_op.clamped_to_envelope("group", ()).scope == "chain"

def test_p0_3_flat_a0_supersedes_pinned_round1_secret_code() -> None:
    seen_prompts: list[str] = []

    def _responder(prompt: str, _sys: str | None) -> dict[str, Any]:
        seen_prompts.append(prompt)
        return {"action_id": "speak", "utterance": "Clue text."}

    a0 = FlatTranscriptLLMParticipant(
        "p0",
        client=LLMClient(provider="stub", stub_responder=_responder),
        max_history=4,
    )
    # Round 1: step 0 pinned keywords + step 0 pinned secret_code.
    a0.observe(
        (
            ObservationEvent(
                event_id="kw_0",
                step=0,
                scope="group",
                group_members=("p0", "p1"),
                kind="secret_keywords",
                summary="Keywords: 1=ANCHOR, 2=BRIDGE, 3=CASTLE, 4=DELTA",
            ),
            ObservationEvent(
                event_id="secret_code_t0_s0",
                step=0,
                scope="chain",
                chain=("p0",),
                kind="secret_code",
                supersedes_kind="secret_code",
                summary="Current secret code: 3-1-4",
            ),
        )
    )
    assert "3-1-4" in a0._render_history()

    # Round 2: new secret_code at step 5 plus > max_history public events.
    a0.observe(
        (
            ObservationEvent(
                event_id="secret_code_t1_s5",
                step=5,
                scope="chain",
                chain=("p0",),
                kind="secret_code",
                supersedes_kind="secret_code",
                summary="Current secret code: 2-4-1",
            ),
            *(
                ObservationEvent(
                    event_id=f"pub_{step}",
                    step=step,
                    scope="public",
                    kind="clue",
                    summary=f"Public clue {step}",
                )
                for step in range(6, 12)
            ),
        )
    )
    rendered = a0._render_history()
    assert "3-1-4" not in rendered
    assert "2-4-1" in rendered
    assert "ANCHOR" in rendered

    stage = StageSpec(
        stage_id="encode",
        step=12,
        kind="sequential",
        modality="communication",
        actor_ids=("p0",),
        action_ids=("speak",),
        channel=ChannelSpec(channel_id="clues", scope="public"),
    )
    a0.decide(
        stage,
        (ActionCandidate(action_id="speak", actor_id="p0"),),
        context=TurnContext(
            participants=("p0", "p1"),
            step=12,
            sanitizer=SentenceFilteringSanitizer(),
        ),
    )
    assert seen_prompts
    assert "3-1-4" not in seen_prompts[-1]
    assert "2-4-1" in seen_prompts[-1]


def test_episode_cognitive_trace_pydantic_round_trip() -> None:
    from counterarc.core.trace import EpisodeCognitiveTrace, PlannerTurnTrace

    trace = EpisodeCognitiveTrace(
        seat_id="p0",
        planner_turns=(
            PlannerTurnTrace(
                step=1,
                stage_id="vote",
                surviving_ids=("approve", "reject"),
                selected_action_id="approve",
                used_llm=True,
                frontier_size=2,
            ),
        ),
    )
    dumped = trace.model_dump()
    assert dumped["llm_selector_invocation_rate"] == pytest.approx(1.0)
    assert dumped["mean_frontier_size"] == pytest.approx(2.0)

    restored = EpisodeCognitiveTrace.model_validate(dumped)
    assert restored == trace
    assert restored.llm_selector_invocation_rate == pytest.approx(1.0)
    assert restored.mean_frontier_size == pytest.approx(2.0)


def test_group_space_spec_and_epistemic_seed_model_copy_isolation_and_deep() -> None:
    base_space = ConstraintSpace.from_cartesian_product(("p0", "p1"), ("A", "B"))
    other_space = ConstraintSpace.from_cartesian_product(("p0", "p1"), ("A", "B"))
    spec = GroupSpaceSpec(
        space_id="team_a",
        space=base_space,
        members=frozenset({"p0", "p1"}),
    )

    # model_copy(update=...) must copy the injected space rather than alias it.
    updated_spec = spec.model_copy(update={"space": other_space})
    other_space.apply_log_likelihood([5.0, 5.0, 0.0, 0.0])
    assert updated_spec.space.marginals()["p0"]["A"] == pytest.approx(0.5)

    # model_copy(deep=True) must not crash on internal MappingProxyType.
    deep_spec = spec.model_copy(deep=True)
    deep_spec.space.apply_log_likelihood([5.0, 5.0, 0.0, 0.0])
    assert spec.space.marginals()["p0"]["A"] == pytest.approx(0.5)

    pub = ConstraintSpace.from_cartesian_product(("p0",), ("A", "B"))
    foc = ConstraintSpace.from_cartesian_product(("p0",), ("A", "B"))
    seed = EpistemicSeed(
        public_space=pub,
        focal_space=foc,
        group_spaces=(spec,),
        fact_predicates=("role",),
    )
    deep_seed = seed.model_copy(deep=True)
    assert deep_seed.public_space is not None
    assert deep_seed.focal_space is not None
    deep_seed.public_space.apply_log_likelihood([5.0, 0.0])
    deep_seed.focal_space.apply_log_likelihood([0.0, 5.0])
    deep_seed.group_spaces[0].space.apply_log_likelihood([5.0, 5.0, 0.0, 0.0])
    assert seed.public_space is not None and seed.public_space.marginals()["p0"]["A"] == pytest.approx(0.5)
    assert seed.focal_space is not None and seed.focal_space.marginals()["p0"]["A"] == pytest.approx(0.5)
    assert seed.group_spaces[0].space.marginals()["p0"]["A"] == pytest.approx(0.5)

    ext = ConstraintSpace.from_cartesian_product(("p0",), ("A", "B"))
    updated_seed = seed.model_copy(update={"public_space": ext})
    ext.apply_log_likelihood([5.0, 0.0])
    assert updated_seed.public_space is not None
    assert updated_seed.public_space.marginals()["p0"]["A"] == pytest.approx(0.5)
