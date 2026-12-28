"""Unit and invariance tests for counterarc v2.2 domain-agnostic core upgrades.

Covers:
- Frozen GEN0 canonical hash preservation
- Phase 1: credal interval bracket formatting and vo_info rendering in selector
- Phase 2: scale-invariant prior-predictive surprisal & public-space zero-leak
- Phase 3: credal tie-set quantal frontier mixing, fork preservation, mixed Leduc policy extraction
- Phase 4: exact mutual-information expected_info_gain (VoI) with anti-regression rules
"""

from __future__ import annotations

import pytest
from canonarc.tom import ConstraintSpace

from counterarc.cli import canonical_genome_hash
from counterarc.core.channels import StageSpec, TurnDecision
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ActionLikelihoodOp,
    CredalLeafSpec,
    OutcomeBranchSpec,
    PointLeafSpec,
    SubsetThresholdLeafSpec,
)
from counterarc.core.genome_schema import DEFAULT_COGNITIVE_SCHEMA, GEN0_GENOME
from counterarc.core.llm import LLMClient
from counterarc.core.ports import TurnContext
from counterarc.core.qbr import quantal_frontier_distribution
from counterarc.core.sandbox import SandboxedSlotRunner
from counterarc.plugins.leduc.nash_eval import extract_leduc_prefix_policy
from counterarc.plugins.leduc.plugin import LeducEnvPlugin
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.belief_tracker import (
    ActionObservation,
    HeterogeneousBeliefTracker,
    _ActionHistoryLedger,
)
from counterarc.runtime.memory import WorldMemoryAdapter
from counterarc.runtime.planner import (
    PlannedAction,
    PlanningResult,
    SpeculativeSignalingPlanner,
)
from counterarc.runtime.selector import FrontierActionSelector


def _make_space(
    entities: tuple[str, ...],
    labels: tuple[str, ...],
    rows: list[list[int]],
    weights: list[float] | None = None,
) -> ConstraintSpace:
    assignments = [
        {entity: labels[col] for entity, col in zip(entities, row, strict=True)}
        for row in rows
    ]
    return ConstraintSpace(
        entities=entities,
        labels=labels,
        assignments=assignments,
        prior_weights=weights,
    )


def _runner() -> SandboxedSlotRunner:
    return SandboxedSlotRunner(
        GEN0_GENOME.slots,
        expected_functions=DEFAULT_COGNITIVE_SCHEMA.expected_functions(),
    )


# ---------------------------------------------------------------------------
# Hard invariant: frozen GEN0 hash
# ---------------------------------------------------------------------------
def test_gen0_canonical_hash_unchanged() -> None:
    assert (
        canonical_genome_hash(GEN0_GENOME)
        == "b0435c9c04a4201939c5a3e461d5e7570576f41ebc85594867fd43178f61a950"
    )


# ---------------------------------------------------------------------------
# Phase 1: credal interval formatting in FrontierActionSelector._planning_text
# ---------------------------------------------------------------------------
def test_selector_planning_text_formats_credal_intervals_and_voi() -> None:
    memory = WorldMemoryAdapter("p0", seat_ids=("p0", "p1"))
    selector = FrontierActionSelector(
        memory=memory,
        focal_id="p0",
        genome=GEN0_GENOME,
        client=LLMClient(provider="stub"),
        planner=None,
        coordinator=None,
        use_llm_for_actions=False,
    )
    wide = PlannedAction(
        action_id="probe",
        actor_id="p0",
        label="Probe",
        unconditional_signal=-0.050,
        unconditional_signal_lower=-0.100,
        unconditional_signal_upper=0.000,
        public_exposure=0.050,
        continuation_value=0.510,
        continuation_lower=0.400,
        continuation_upper=0.620,
        total_value=0.460,
        expected_info_gain=0.123,
    )
    point = PlannedAction(
        action_id="fold",
        actor_id="p0",
        label="Fold",
        unconditional_signal=0.000,
        public_exposure=0.000,
        continuation_value=0.500,
        total_value=0.500,
        expected_info_gain=0.0,
    )
    planning = PlanningResult(
        candidates=(wide, point),
        pruned_action_ids=(),
        posteriors={},
        all_candidates=(wide, point),
    )

    for advisory in (False, True):
        rendered = selector._planning_text(planning, advisory=advisory)
        assert "signal=-0.050 [-0.100, 0.000]" in rendered
        assert "continuation=0.510 [0.400, 0.620]" in rendered
        assert "vo_info=0.123" in rendered
        assert "signal=0.000, continuation=0.500," in rendered
        fold_line = next(line for line in rendered.splitlines() if line.startswith("- fold:"))
        assert "[" not in fold_line
        assert "vo_info=" not in fold_line


# ---------------------------------------------------------------------------
# Phase 2: scale-invariant prior-predictive surprisal + zero-leak
# ---------------------------------------------------------------------------
def test_prior_predictive_surprisal_scale_invariant_and_turn1() -> None:
    space = _make_space(
        entities=("p0", "p1"),
        labels=("alpha", "beta"),
        rows=[[0, 1], [1, 0]],
        weights=[0.9, 0.1],
    )
    tracker = HeterogeneousBeliefTracker(
        space,
        space,
        focal_id="p0",
        slot_runner=_runner(),
        actor_ids=("p0", "p1"),
    )
    ledger = _ActionHistoryLedger()
    obs_1x = ActionObservation(
        actor_id="p0",
        action="bold",
        legal_actions=("bold", "pass"),
        strategic_label_likelihoods={"alpha": 0.05, "beta": 0.80},
    )
    obs_10x = ActionObservation(
        actor_id="p0",
        action="bold",
        legal_actions=("bold", "pass"),
        strategic_label_likelihoods={"alpha": 0.50, "beta": 8.00},
    )
    p1 = tracker._modulation_payload(
        obs_1x,
        tracker.focal_space,
        space_kind="focal",
        observer_id="p0",
        ledger=ledger,
    )
    p10 = tracker._modulation_payload(
        obs_10x,
        tracker.focal_space,
        space_kind="focal",
        observer_id="p0",
        ledger=ledger,
    )
    assert p1["prior_plausibility"] == pytest.approx(p10["prior_plausibility"])
    assert p1["prior_surprise"] == pytest.approx(p10["prior_surprise"])
    assert p1["prior_surprise"] > 0.7
    # Turn-1 (table_total == 0) table_surprise equals prior_surprise.
    assert p1["table_surprise"] == pytest.approx(p1["prior_surprise"])
    assert p1["actor_frequency_excess"] == 0.0


def test_public_modulation_payload_zero_leak_across_focal_secrets() -> None:
    preset_a = {
        "variant": "standard",
        "num_players": 2,
        "hands": ["SJ", "HQ"],
        "public_card": "SK",
        "small_blind_player": 0,
        "seed": 1,
    }
    preset_b = {
        "variant": "standard",
        "num_players": 2,
        "hands": ["SK", "HQ"],
        "public_card": "SJ",
        "small_blind_player": 0,
        "seed": 1,
    }
    env_a = LeducEnvPlugin(preset_a)
    env_b = LeducEnvPlugin(preset_b)
    seed_a = env_a.epistemic_seed("player_0")
    seed_b = env_b.epistemic_seed("player_0")
    assert isinstance(seed_a.public_space, ConstraintSpace)
    assert isinstance(seed_a.focal_space, ConstraintSpace)
    assert isinstance(seed_b.public_space, ConstraintSpace)
    assert isinstance(seed_b.focal_space, ConstraintSpace)

    t_a = HeterogeneousBeliefTracker(
        seed_a.public_space,
        seed_a.focal_space,
        focal_id="player_0",
        slot_runner=_runner(),
        actor_ids=("player_0", "player_1"),
    )
    t_b = HeterogeneousBeliefTracker(
        seed_b.public_space,
        seed_b.focal_space,
        focal_id="player_0",
        slot_runner=_runner(),
        actor_ids=("player_0", "player_1"),
    )
    obs = ActionObservation(
        actor_id="player_0",
        action="raise",
        legal_actions=("fold", "call", "raise"),
        public_label_likelihoods={
            label: 0.7 if label.endswith("K") else 0.3
            for label in seed_a.public_space.labels
        },
    )
    ledger = _ActionHistoryLedger()
    pa = t_a._modulation_payload(
        obs, t_a.public_space, space_kind="public", observer_id="player_0", ledger=ledger
    )
    pb = t_b._modulation_payload(
        obs, t_b.public_space, space_kind="public", observer_id="player_0", ledger=ledger
    )
    assert pa == pb


# ---------------------------------------------------------------------------
# Phase 3: credal tie-set quantal frontier mixing & mixed Leduc policy
# ---------------------------------------------------------------------------
def test_quantal_frontier_distribution_strict_dominance_and_tie_mixing() -> None:
    # Strict dominance: gap > 2 * tau -> exact 1-hot.
    strict = quantal_frontier_distribution(
        {"a": 0.90, "b": 0.60},
        {"a": (0.85, 0.95), "b": (0.55, 0.65)},
        tau=0.045,
        anchor_id="a",
    )
    assert strict == {"a": 1.0}

    # Genuine credal tie: overlapping intervals within tau -> smooth mix.
    mixed = quantal_frontier_distribution(
        {"a": 0.52, "b": 0.50, "c": 0.10},
        {"a": (0.42, 0.62), "b": (0.40, 0.60), "c": (0.05, 0.15)},
        tau=0.045,
        anchor_id="a",
    )
    assert set(mixed.keys()) == {"a", "b"}
    assert sum(mixed.values()) == pytest.approx(1.0)
    assert 0.5 < mixed["a"] < 1.0
    assert 0.0 < mixed["b"] < 0.5
    assert "c" not in mixed


def test_agent_fork_preserves_mix_config_and_reproduces_sample() -> None:
    preset = {
        "variant": "standard",
        "num_players": 2,
        "hands": ["SJ", "HQ"],
        "public_card": "SK",
        "small_blind_player": 0,
        "seed": 7,
    }
    env = LeducEnvPlugin(preset)
    agent = CounterArcAgent(
        "player_0",
        genome=GEN0_GENOME,
        client=LLMClient(provider="stub"),
        seat_ids=env.participants(),
        use_llm_for_actions=False,
        frontier_mix_tau=0.045,
        mix_seed=42,
    )
    agent.initialize_epistemics(env.epistemic_seed("player_0"))
    agent.observe(
        tuple(
            ev
            for ev in env.initial_observations()
            if ev.scope == "public" or "player_0" in ev.group_members
        )
    )
    forked = agent.fork()
    assert forked.frontier_mix_tau == pytest.approx(0.045)
    assert forked.mix_seed == 42

    stage = env.current_stage()
    assert stage is not None
    legal = env.legal_actions("player_0", stage, belief_view=agent.belief_view())
    ctx = TurnContext(step=stage.step, participants=env.participants())
    d1 = agent.decide(stage, legal, context=ctx)
    d2 = forked.decide(stage, legal, context=ctx)
    assert d1.action_id == d2.action_id
    dist = d1.metadata["action_distribution"]
    assert isinstance(dist, dict)
    assert sum(dist.values()) == pytest.approx(1.0)
    assert d1.action_id in dist


def test_extract_leduc_prefix_policy_reads_mixed_action_distribution() -> None:
    class _MixedStubAgent:
        def __init__(self, seat_id: str) -> None:
            self.seat_id = seat_id
            self.client = LLMClient(provider="stub")

        def initialize_epistemics(self, seed: object) -> None:
            _ = seed

        def observe(self, events: object) -> None:
            _ = events

        def belief_view(self) -> None:
            return None

        def decide(
            self,
            stage: StageSpec,
            legal_actions: tuple[ActionCandidate, ...],
            *,
            context: TurnContext,
        ) -> TurnDecision:
            _ = context
            ids = {c.action_id for c in legal_actions}
            if {"call", "raise"}.issubset(ids):
                dist = {"call": 0.4, "raise": 0.6}
                chosen = "raise"
            elif {"fold", "check"}.issubset(ids):
                dist = {"fold": 0.3, "check": 0.7}
                chosen = "check"
            else:
                chosen = legal_actions[0].action_id
                dist = {chosen: 1.0}
            return TurnDecision(
                actor_id=self.seat_id,
                stage_id=stage.stage_id,
                action_id=chosen,
                metadata={"action_distribution": dist},
            )

    policy = extract_leduc_prefix_policy(lambda _env, seat: _MixedStubAgent(seat))
    # Root SB opening infoset has legal actions {"fold", "call", "raise"}.
    root_entry = policy["SB|J|_|"]
    assert root_entry["call"] == pytest.approx(0.4)
    assert root_entry["raise"] == pytest.approx(0.6)
    assert root_entry["fold"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Phase 4: expected_info_gain / VoI anti-regression & zero-leak tests
# ---------------------------------------------------------------------------
def test_expected_info_gain_zero_for_terminal_and_pinned_focal_space() -> None:
    uncertain = _make_space(
        entities=("p0", "p1", "p2"),
        labels=("evil", "good"),
        rows=[[1, 0, 1], [1, 1, 0]],
        weights=[0.5, 0.5],
    )
    pinned = _make_space(
        entities=("p0", "p1", "p2"),
        labels=("evil", "good"),
        rows=[[1, 0, 1]],
        weights=[1.0],
    )
    runner = _runner()
    t_unc = HeterogeneousBeliefTracker(
        uncertain, uncertain, focal_id="p0", slot_runner=runner, actor_ids=("p0", "p1", "p2")
    )
    t_pin = HeterogeneousBeliefTracker(
        uncertain, pinned, focal_id="p0", slot_runner=runner, actor_ids=("p0", "p1", "p2")
    )
    p_unc = SpeculativeSignalingPlanner(None, "p0", t_unc, runner)
    p_pin = SpeculativeSignalingPlanner(None, "p0", t_pin, runner)

    split_leaf = SubsetThresholdLeafSpec(
        entities=("p1",),
        target_labels=("evil",),
        threshold_count=1,
        activation_rate=1.0,
        below_threshold_value=0.8,
        above_threshold_value=0.2,
    )
    split_cand = ActionCandidate(
        action_id="split_test",
        actor_id="p0",
        label="Split test",
        outcome_branches=(OutcomeBranchSpec(outcome="resolve", probability=1.0, leaf=split_leaf),),
    )
    term_cand = ActionCandidate(
        action_id="terminal_test",
        actor_id="p0",
        label="Terminal",
        terminal=True,
        outcome_branches=(
            OutcomeBranchSpec(outcome="end", probability=1.0, terminal=True, leaf=split_leaf),
        ),
    )
    all_term_branches = ActionCandidate(
        action_id="all_term_branches",
        actor_id="p0",
        label="All terminal branches",
        terminal=False,
        outcome_branches=(
            OutcomeBranchSpec(
                outcome="end",
                probability=1.0,
                terminal=True,
                leaf=PointLeafSpec(value=0.5, terminal=True),
            ),
        ),
    )

    res_unc = p_unc.evaluate((split_cand, term_cand, all_term_branches), step=1)
    assert res_unc.by_id("split_test").expected_info_gain > 0.0
    assert (
        res_unc.by_id("split_test").frontier_candidate()["expected_info_gain"]
        == pytest.approx(res_unc.by_id("split_test").expected_info_gain)
    )
    assert res_unc.by_id("terminal_test").expected_info_gain == 0.0
    assert res_unc.by_id("all_term_branches").expected_info_gain == 0.0

    # Pinned focal space (e.g., Merlin) has focal_entropy == 0.0 -> VoI == 0.0.
    res_pin = p_pin.evaluate((split_cand,), step=1)
    assert res_pin.by_id("split_test").expected_info_gain == 0.0


def test_expected_info_gain_breaks_exact_ev_tie() -> None:
    uncertain = _make_space(
        entities=("p0", "p1"),
        labels=("evil", "good"),
        rows=[[1, 0], [1, 1]],
        weights=[0.5, 0.5],
    )
    runner = _runner()
    tracker = HeterogeneousBeliefTracker(
        uncertain, uncertain, focal_id="p0", slot_runner=runner, actor_ids=("p0", "p1")
    )
    planner = SpeculativeSignalingPlanner(None, "p0", tracker, runner, voi_weight=0.04)

    flat_cand = ActionCandidate(
        action_id="flat",
        actor_id="p0",
        label="Flat",
        domain_features={"signal_value": 0.0},
        outcome_branches=(
            OutcomeBranchSpec(
                outcome="stay",
                probability=1.0,
                leaf=CredalLeafSpec(
                    expected=PointLeafSpec(value=0.5),
                    lower=PointLeafSpec(value=0.4),
                    upper=PointLeafSpec(value=0.6),
                ),
            ),
        ),
    )
    probe_cand = ActionCandidate(
        action_id="probe",
        actor_id="p0",
        label="Probe",
        domain_features={"signal_value": 0.0},
        outcome_branches=(
            OutcomeBranchSpec(
                outcome="resp_a",
                probability=0.5,
                leaf=PointLeafSpec(value=0.5),
                observation_op=ActionLikelihoodOp(
                    actor_id="p1",
                    action="resp_a",
                    legal_actions=("resp_a", "resp_b"),
                    public_label_likelihoods={"evil": 0.9, "good": 0.1},
                ),
            ),
            OutcomeBranchSpec(
                outcome="resp_b",
                probability=0.5,
                leaf=PointLeafSpec(value=0.5),
                observation_op=ActionLikelihoodOp(
                    actor_id="p1",
                    action="resp_b",
                    legal_actions=("resp_a", "resp_b"),
                    public_label_likelihoods={"evil": 0.1, "good": 0.9},
                ),
            ),
        ),
    )
    res = planner.evaluate((flat_cand, probe_cand), step=1)
    assert res.by_id("probe").expected_info_gain > 0.0
    assert res.by_id("flat").expected_info_gain == 0.0
    assert res.by_id("probe").effective_priority > res.by_id("flat").effective_priority


def test_leduc_round0_probe_raise_has_positive_voi_and_zero_leak() -> None:
    def _plan_root(opp_card: str) -> PlanningResult:
        env = LeducEnvPlugin(
            {
                "variant": "standard",
                "num_players": 2,
                "hands": ["SJ", opp_card],
                "public_card": "SK",
                "small_blind_player": 0,
                "seed": 0,
            }
        )
        agent = CounterArcAgent(
            "player_0",
            genome=GEN0_GENOME,
            client=LLMClient(provider="stub"),
            seat_ids=env.participants(),
            use_llm_for_actions=False,
        )
        agent.initialize_epistemics(env.epistemic_seed("player_0"))
        agent.observe(
            tuple(
                ev
                for ev in env.initial_observations()
                if ev.scope == "public" or "player_0" in ev.group_members
            )
        )
        stage = env.current_stage()
        assert stage is not None
        legal = env.legal_actions("player_0", stage, belief_view=agent.belief_view())
        assert agent.planner is not None
        return agent.planner.evaluate(legal, step=stage.step, actor_id="player_0")

    res_hq = _plan_root("HQ")
    res_hj = _plan_root("HJ")
    raise_hq = res_hq.by_id("raise")
    raise_hj = res_hj.by_id("raise")
    assert raise_hq.expected_info_gain > 0.0
    assert raise_hq.expected_info_gain == pytest.approx(raise_hj.expected_info_gain)
    assert res_hq.by_id("call").expected_info_gain == 0.0
    assert res_hq.by_id("fold").expected_info_gain == 0.0

    # Round-1 closing call/check must have expected_info_gain == 0.0.
    r1_env = LeducEnvPlugin(
        {
            "variant": "standard",
            "num_players": 2,
            "hands": ["SJ", "HQ"],
            "public_card": "SK",
            "small_blind_player": 0,
            "seed": 0,
        }
    )
    for aid in ("call", "check"):
        st = r1_env.current_stage()
        assert st is not None
        r1_env.apply(
            (TurnDecision(actor_id=str(st.actor_ids[0]), stage_id=st.stage_id, action_id=aid),)
        )
    r1_agent = CounterArcAgent(
        "player_1",
        genome=GEN0_GENOME,
        client=LLMClient(provider="stub"),
        seat_ids=r1_env.participants(),
        use_llm_for_actions=False,
    )
    r1_agent.initialize_epistemics(r1_env.epistemic_seed("player_1"))
    r1_st = r1_env.current_stage()
    assert r1_st is not None
    r1_legal = r1_env.legal_actions("player_1", r1_st, belief_view=r1_agent.belief_view())
    assert r1_agent.planner is not None
    r1_res = r1_agent.planner.evaluate(r1_legal, step=r1_st.step, actor_id="player_1")
    for plan in r1_res.all_candidates:
        assert plan.expected_info_gain == 0.0


# ---------------------------------------------------------------------------
# Audit regression tests (4 edge cases)
# ---------------------------------------------------------------------------
def test_suite_counterarc_agent_uses_per_deal_seed_for_mix_seed() -> None:
    from counterarc.suite.harness import BenchmarkSuite
    from counterarc.suite.registry import PluginRegistry

    package = PluginRegistry().get("leduc")
    suite = BenchmarkSuite(
        package,
        client=LLMClient(provider="stub"),
        seed=0,
        use_llm_for_actions=False,
        frontier_mix_tau=0.045,
    )
    env = LeducEnvPlugin(
        {
            "variant": "standard",
            "num_players": 2,
            "hands": ["SJ", "HQ"],
            "public_card": "SK",
            "small_blind_player": 0,
            "seed": 0,
        }
    )
    a0 = suite._counterarc_agent(env, "player_0", GEN0_GENOME, seed=10)
    a1 = suite._counterarc_agent(env, "player_0", GEN0_GENOME, seed=11)
    assert a0.mix_seed == 10
    assert a1.mix_seed == 11


def test_selector_no_alphabetical_anchor_tilt_without_llm() -> None:
    class _StubTracker:
        def entropies(self) -> dict[str, float]:
            return {"public": 0.5, "focal": 0.5}

        def posterior(self, space: str) -> dict[str, dict[str, float]]:
            _ = space
            return {}

    class _FixedPlanner:
        def __init__(self, planning: PlanningResult) -> None:
            self._planning = planning
            self.tracker = _StubTracker()

        def evaluate(self, *args: object, **kwargs: object) -> PlanningResult:
            _ = (args, kwargs)
            return self._planning

    p_call = PlannedAction(
        action_id="call",
        actor_id="p0",
        label="Call",
        unconditional_signal=0.0,
        public_exposure=0.0,
        continuation_value=0.50,
        continuation_lower=0.40,
        continuation_upper=0.60,
        total_value=0.50,
        priority_score=0.50,
    )
    p_raise = PlannedAction(
        action_id="raise",
        actor_id="p0",
        label="Raise",
        unconditional_signal=0.0,
        public_exposure=0.0,
        continuation_value=0.50,
        continuation_lower=0.40,
        continuation_upper=0.60,
        total_value=0.50,
        priority_score=0.50,
    )
    planning = PlanningResult(
        candidates=(p_call, p_raise),
        pruned_action_ids=(),
        posteriors={},
        all_candidates=(p_call, p_raise),
    )
    selector = FrontierActionSelector(
        memory=WorldMemoryAdapter("p0", seat_ids=("p0", "p1")),
        focal_id="p0",
        genome=GEN0_GENOME,
        client=LLMClient(provider="stub"),
        planner=_FixedPlanner(planning),  # type: ignore[arg-type]
        coordinator=None,
        use_llm_for_actions=False,
        frontier_mix_tau=0.045,
        mix_seed=0,
    )
    stage = StageSpec(stage_id="bet", kind="sequential", step=1, actor_ids=("p0",))
    legal = (
        ActionCandidate(action_id="call", actor_id="p0", label="Call"),
        ActionCandidate(action_id="raise", actor_id="p0", label="Raise"),
    )
    res = selector.select(stage, legal, TurnContext(step=1, participants=("p0", "p1")))
    assert res.used_llm is False
    assert res.action_distribution["call"] == pytest.approx(0.5)
    assert res.action_distribution["raise"] == pytest.approx(0.5)


def test_voi_bonus_not_double_counted_in_total_value_or_frontier_policy() -> None:
    uncertain = _make_space(
        entities=("p0", "p1"),
        labels=("evil", "good"),
        rows=[[1, 0], [1, 1]],
        weights=[0.5, 0.5],
    )
    probe_cand = ActionCandidate(
        action_id="probe",
        actor_id="p0",
        label="Probe",
        domain_features={"signal_value": 0.0},
        outcome_branches=(
            OutcomeBranchSpec(
                outcome="fold_end",
                probability=0.5,
                terminal=True,
                terminal_utility=0.5,
                leaf=PointLeafSpec(value=0.5, terminal=True),
                observation_op=ActionLikelihoodOp(
                    actor_id="p1",
                    action="fold",
                    legal_actions=("fold", "call"),
                    public_label_likelihoods={"evil": 0.9, "good": 0.1},
                ),
            ),
            OutcomeBranchSpec(
                outcome="continue",
                probability=0.5,
                terminal=False,
                leaf=PointLeafSpec(value=0.5),
                observation_op=ActionLikelihoodOp(
                    actor_id="p1",
                    action="call",
                    legal_actions=("fold", "call"),
                    public_label_likelihoods={"evil": 0.1, "good": 0.9},
                ),
            ),
        ),
    )

    # 1. Mixed terminal+nonterminal observation_op branches still yield positive VoI.
    # 2. total_value stays pure (signal + continuation) while GEN0 priority adds voi_bonus once.
    r_gen0 = _runner()
    t_gen0 = HeterogeneousBeliefTracker(
        uncertain, uncertain, focal_id="p0", slot_runner=r_gen0, actor_ids=("p0", "p1")
    )
    p_gen0 = SpeculativeSignalingPlanner(None, "p0", t_gen0, r_gen0, voi_weight=0.04)
    res_gen0 = p_gen0.evaluate((probe_cand,), step=1).by_id("probe")
    focal_ent = float(t_gen0.entropies()["focal"])
    expected_bonus = 0.04 * focal_ent * res_gen0.expected_info_gain
    assert res_gen0.expected_info_gain > 0.0
    assert res_gen0.total_value == pytest.approx(
        res_gen0.unconditional_signal + res_gen0.continuation_value
    )
    assert res_gen0.effective_priority == pytest.approx(res_gen0.total_value + expected_bonus)

    # 3. Evolved frontier_policy referencing expected_info_gain does not get double-counted.
    custom_slots = dict(GEN0_GENOME.slots)
    custom_slots["frontier_policy.py"] = """
def appraise_frontier(payload):
    scores = {
        a["action_id"]: a["total_value"] + 0.02 * a["expected_info_gain"]
        for a in payload["actions"]
    }
    return {
        "credal_conservatism": 0.5,
        "dominance_epsilon": 0.0,
        "pareto_axes": ["signal", "continuation", "safety"],
        "terminal_safety_penalty": 1.0,
        "protect_top_priority": False,
        "priority_scores": scores,
        "soft_veto_ids": [],
    }
"""
    r_custom = SandboxedSlotRunner(
        custom_slots,
        expected_functions=DEFAULT_COGNITIVE_SCHEMA.expected_functions(),
    )
    t_custom = HeterogeneousBeliefTracker(
        uncertain, uncertain, focal_id="p0", slot_runner=r_custom, actor_ids=("p0", "p1")
    )
    p_custom = SpeculativeSignalingPlanner(None, "p0", t_custom, r_custom, voi_weight=0.04)
    res_custom = p_custom.evaluate((probe_cand,), step=1).by_id("probe")
    assert res_custom.effective_priority == pytest.approx(
        res_custom.total_value + 0.02 * res_custom.expected_info_gain
    )

    # 4. Evolved frontier_policy reusing total_value gets voi_bonus exactly once.
    tv_slots = dict(GEN0_GENOME.slots)
    tv_slots["frontier_policy.py"] = """
def appraise_frontier(payload):
    scores = {a["action_id"]: a["total_value"] for a in payload["actions"]}
    return {
        "credal_conservatism": 0.5,
        "dominance_epsilon": 0.0,
        "pareto_axes": ["signal", "continuation", "safety"],
        "terminal_safety_penalty": 1.0,
        "protect_top_priority": False,
        "priority_scores": scores,
        "soft_veto_ids": [],
    }
"""
    r_tv = SandboxedSlotRunner(
        tv_slots,
        expected_functions=DEFAULT_COGNITIVE_SCHEMA.expected_functions(),
    )
    t_tv = HeterogeneousBeliefTracker(
        uncertain, uncertain, focal_id="p0", slot_runner=r_tv, actor_ids=("p0", "p1")
    )
    p_tv = SpeculativeSignalingPlanner(None, "p0", t_tv, r_tv, voi_weight=0.04)
    res_tv = p_tv.evaluate((probe_cand,), step=1).by_id("probe")
    assert res_tv.effective_priority == pytest.approx(res_tv.total_value + expected_bonus)


def test_speech_best_of_n_breaks_ties_away_from_prior_trigrams() -> None:
    from counterarc.core.llm import LLMClient
    from counterarc.runtime.memory import WorldMemoryAdapter
    from counterarc.runtime.speech import VerifiedSpeechPipeline

    memory = WorldMemoryAdapter("p0", seat_ids=("p0", "p1", "p2"))
    pipeline = VerifiedSpeechPipeline(
        memory,
        focal_id="p0",
        genome=GEN0_GENOME,
        client=LLMClient(provider="stub"),
        best_of_n=2,
    )
    prior_text = "We should approve the proposed team of p0 and p1 this round."
    pipeline.generate(1, stage_id="discuss_1", candidates=[prior_text])

    repeated_text = "We should approve the proposed team of p0 and p1 right now."
    fresh_text = "Backing p0 alongside p1 gives our side the cleanest path forward."
    outcome = pipeline.generate(
        2,
        stage_id="discuss_2",
        candidates=[repeated_text, fresh_text],
    )
    assert outcome.text == fresh_text

