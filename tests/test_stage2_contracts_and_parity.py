"""Stage 2 regression and parity tests: 2A fixes, 2B IR/ports, 2C GEN0 PARAMS freeze."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
from canonarc import World
from canonarc.tom import BeliefSpace, ConstraintSpace

from counterarc.archive.proposer import MetaHarnessProposer
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    CommitmentEffectSpec,
    CredalLeafSpec,
    EpistemicSeed,
    GroupSpaceSpec,
    ObservationEvent,
    OutcomeBranchSpec,
    PointLeafSpec,
)
from counterarc.core.genome_schema import (
    DEFAULT_COGNITIVE_SCHEMA,
    FRONTIER_CONTRACT_DOC,
    GEN0_GENOME,
    HARNESS_ARCHITECTURE_OVERVIEW,
    LEAF_CONTRACT_DOC,
    ReflectiveCase,
)
from counterarc.core.llm import BudgetExhaustedError, ComputeBudget, LLMClient
from counterarc.core.ports import (
    CheckpointableEnv,
    CompositionalActionEnv,
    InfoSetSimulatorEnv,
    ProjectedFrontierEnv,
)
from counterarc.core.sandbox import (
    SandboxedSlotRunner,
    SandboxValidator,
    extract_slot_params,
    replace_slot_params,
)
from counterarc.plugins.leduc.plugin import LeducEnvPlugin
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.belief_tracker import ActionObservation, HeterogeneousBeliefTracker
from counterarc.runtime.memory import WorldMemoryAdapter
from counterarc.runtime.planner import SpeculativeSignalingPlanner

# Pre-PARAMS GEN0 slot sources for exact float-identical parity verification.
_PRE_PARAMS_LIKELIHOOD_PY = '''def modulate_observation(payload):
    if payload["is_actor_pinned"]:
        return {"evidence_sharpness": 0.0, "strategic_bias": 1.0, "noise_blend": 0.0}
    rel = payload["actor_reliability"]
    t_rel = payload["table_reliability"]
    diag = clamp(max(payload["likelihood_spread"], payload["likelihood_tv_from_uniform"]), 0.0, 1.0)
    surprise = payload["table_surprise"] * t_rel
    habit = max(0.0, payload["consensus_excess"]) * rel
    echo = 0.18 if (payload["is_repeat_actor"] or payload["is_repeat_table"]) else 0.0
    breach_boost = 0.45 if payload["broke_recent_commitment"] else 0.25 * payload["actor_breach_rate"]
    sharpness = clamp(0.80 + 0.30 * diag + 0.35 * surprise + breach_boost - 0.20 * habit - echo, 0.25, 4.0)
    bias = clamp(1.0 + 0.40 * surprise + 0.35 * breach_boost - 0.25 * habit, 0.25, 4.0)
    noise = clamp(0.10 * (1.0 - rel) + 0.10 * (1.0 - diag) + 0.40 * echo, 0.0, 0.95)
    return {
        "evidence_sharpness": sharpness,
        "strategic_bias": bias,
        "noise_blend": noise,
        "mixture_decay": clamp(0.20 * breach_boost, 0.0, 0.50),
    }
'''

_PRE_PARAMS_LEAF_PY = '''def score_nonterminal_leaf(payload):
    value = payload["value"]
    conf = payload["confidence"]
    sup_w = payload["support_weight"]
    risk = payload["risk"]
    conf_factor = 0.35 + 0.65 * conf
    risk_penalty = risk * (1.15 - 0.15 * conf)
    return value * conf_factor * sup_w - risk_penalty
'''

_PRE_PARAMS_FRONTIER_PY = '''def appraise_frontier(payload):
    actions = payload["actions"]
    uncertainty = clamp(0.5 * (payload["focal_entropy"] + payload["public_entropy"]), 0.0, 1.0)
    conservatism = lerp(0.75, 1.0, uncertainty)
    pessimism = 0.25 * conservatism
    scores = {}
    for action in actions:
        sig = lerp(action["unconditional_signal"], action["signal_lower"], pessimism)
        cont = lerp(action["continuation_value"], action["continuation_lower"], pessimism)
        scores[action["action_id"]] = sig + cont
    return {
        "credal_conservatism": conservatism,
        "dominance_epsilon": 0.0,
        "pareto_axes": ["signal", "continuation", "safety"],
        "terminal_safety_penalty": 1.0,
        "protect_top_priority": False,
        "priority_scores": scores,
        "soft_veto_ids": [],
    }
'''

_PRE_PARAMS_DISCOURSE_PY = '''def appraise_discourse(payload):
    div = clamp(payload["focal_audience_divergence"], 0.0, 1.0)
    f_ent = clamp(payload["focal_entropy"], 0.0, 1.0)
    a_ent = clamp(payload["audience_entropy"], 0.0, 1.0)
    breach = clamp(payload["listener_breach_rate"], 0.0, 1.0)
    plaus_w = clamp(0.55 + 0.25 * div + 0.15 * a_ent - 0.15 * (1.0 - f_ent), 0.0, 1.0)
    assertiveness = clamp(0.70 - 0.35 * div - 0.25 * f_ent, 0.0, 1.0)
    density = clamp(0.65 - 0.30 * div + 0.20 * (1.0 - a_ent), 0.0, 1.0)
    raw_budget = 2.0 - 1.5 * breach - 1.0 * div - 0.8 * f_ent
    budget = int(round(clamp(raw_budget, 0.0, 4.0)))
    shift_pen = clamp(0.40 + 0.80 * div, 0.0, 2.0)
    scores = {}
    for goal in payload["goals"]:
        if goal["undominated"]:
            scores[goal["goal_id"]] = lerp(goal["focal_utility"], goal["public_plausibility"], plaus_w)
    return {
        "plausibility_weight": plaus_w,
        "goal_priority_scores": scores,
        "assertiveness": assertiveness,
        "information_density": density,
        "commitment_budget": budget,
        "observer_shift_penalty": shift_pen,
    }
'''


def _assert_exact_parity(lhs: Any, rhs: Any) -> None:
    if isinstance(lhs, bool) or isinstance(rhs, bool):
        assert type(lhs) is type(rhs) and lhs is rhs
    elif isinstance(lhs, float) or isinstance(rhs, float):
        assert float(lhs) == float(rhs)
    elif isinstance(lhs, int) or isinstance(rhs, int):
        assert type(lhs) is type(rhs) and lhs == rhs
    elif isinstance(lhs, dict):
        assert isinstance(rhs, dict) and lhs.keys() == rhs.keys()
        for key in lhs:
            _assert_exact_parity(lhs[key], rhs[key])
    elif isinstance(lhs, list):
        assert isinstance(rhs, list) and len(lhs) == len(rhs)
        for a, b in zip(lhs, rhs, strict=True):
            _assert_exact_parity(a, b)
    else:
        assert lhs == rhs


# -- 2A: LLM Budget, OpenAI dotenv, Commitments, Leduc talk, Tracker ---
def test_compute_budget_enforces_call_and_token_limits() -> None:
    client = LLMClient("stub")
    call_budget = ComputeBudget(max_calls=1)
    with client.session(call_budget):
        client.call_json_api("first call")
        with pytest.raises(BudgetExhaustedError, match="call limit"):
            client.call_json_api("second call")

    tok_budget = ComputeBudget(max_tokens=5)
    with client.session(tok_budget):
        client.call_json_api("a" * 80)
        with pytest.raises(BudgetExhaustedError, match="token limit"):
            client.call_json_api("should fail")


def test_openai_provider_loads_dotenv_and_base_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENAI_API_KEY=sk-test-dotenv\nOPENAI_BASE_URL=https://example.invalid/v1\n",
        encoding="utf-8",
    )
    client = LLMClient("openai", dotenv_path=str(env_file))
    assert client._extractor is not None
    assert client._extractor.api_key == "sk-test-dotenv"
    assert client._extractor.base_url == "https://example.invalid/v1"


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

    # Fallback (no provider) also supersedes polarity and includes current step.
    fallback_planner = SpeculativeSignalingPlanner(
        memory.timeline, "seat_0", tracker, SandboxedSlotRunner(GEN0_GENOME.slots)
    )
    fb_deny = fallback_planner.evaluate([deny_action], step=1, actor_id="seat_0")
    fb_affirm = fallback_planner.evaluate([affirm_action], step=1, actor_id="seat_0")
    assert fb_deny.by_id("deny_now").commitment_breach_ids == ()
    assert len(fb_affirm.by_id("affirm_now").commitment_breach_ids) == 1


def test_leduc_table_talk_gives_both_players_a_turn_per_round() -> None:
    from counterarc.core.channels import TurnDecision, UtteranceSubmission

    env = LeducEnvPlugin(seed=7, table_talk=True)
    talkers: list[str] = []
    for _ in range(6):
        stage = env.current_stage()
        if stage is None:
            break
        if int(stage.domain_context.get("round", 0)) > 0:
            break
        actor = stage.actor_ids[0]
        if stage.modality == "communication":
            talkers.append(actor)
            env.apply(
                (
                    TurnDecision(
                        actor_id=actor,
                        stage_id=stage.stage_id,
                        action_id="speak",
                        utterance=UtteranceSubmission(
                            text="Checking the pot.", channel_id="table_talk"
                        ),
                    ),
                )
            )
        else:
            action = "check" if "check" in stage.action_ids else "call"
            env.apply(
                (
                    TurnDecision(
                        actor_id=actor,
                        stage_id=stage.stage_id,
                        action_id=action,
                    ),
                )
            )
    assert len(talkers) == 2
    assert set(talkers) == {"player_0", "player_1"}


def test_tracker_breach_rate_clamped_clears_and_l1_uses_public_space() -> None:
    space = ConstraintSpace.from_label_counts(
        ("p0", "p1", "p2"), {"alpha": 2, "beta": 1}
    )
    focal = space.copy()
    focal.apply_entity_likelihoods("p1", {"alpha": 0.99, "beta": 0.01})
    seen_recent: list[bool] = []

    class _SpyRunner:
        def call(self, slot_name: str, fn: str, payload: dict[str, Any], timeout_s: float | None = None):
            _ = (slot_name, fn, timeout_s)
            seen_recent.append(bool(payload.get("broke_recent_commitment")))
            assert 0.0 <= float(payload.get("actor_breach_rate", 0.0)) <= 1.0
            return {"evidence_sharpness": 1.0, "strategic_bias": 1.0, "noise_blend": 0.0}

    tracker = HeterogeneousBeliefTracker(
        space.copy(),
        focal,
        focal_id="p0",
        slot_runner=_SpyRunner(),  # type: ignore[arg-type]
    )
    # Record 2 breaches before any action -> breach_rates() must clamp to 1.0.
    tracker.record_breach("p1")
    tracker.record_breach("p1")
    assert tracker.breach_rates()["p1"] == pytest.approx(1.0)
    # preview_public must ignore transient breach flags and not bump _features_calls.
    before_calls = tracker._features_calls
    obs = ActionObservation(
        actor_id="p1",
        action="act",
        legal_actions=("act", "pass"),
        public_label_likelihoods={"alpha": 0.8, "beta": 0.2},
    )
    tracker.preview_public(obs)
    assert seen_recent[-1] is False
    assert tracker._features_calls == before_calls

    # L1 synthesized component for focal_space must match public_space expectation,
    # NOT private focal_space marginals.
    _l0_f, l1_f, l2_f = tracker._raw_components(obs, tracker.focal_space)
    _l0_p, l1_p, l2_p = tracker._raw_components(obs, tracker.public_space)
    # Same mean_lik derived from public_space: l1 - 0.5*l2 must be identical across spaces!
    diff_f = float(l1_f[0] - 0.5 * l2_f[0])
    diff_p = float(l1_p[0] - 0.5 * l2_p[0])
    assert math.isclose(diff_f, diff_p, rel_tol=0.0, abs_tol=1e-12)

    # observe() consumes and clears transient breach flags.
    tracker.observe(obs)
    assert tracker._recent_breach_actors == set()


# -- 2B: BeliefSpace typing, terminal_utility & sub-protocols ----------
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
        def projected_frontier(self, actor_id: str, stage: Any, *, belief_view: Any = None, max_candidates: int | None = None):
            _ = (actor_id, stage, belief_view, max_candidates)
            return ()

        def clone_state(self) -> dict[str, Any]:
            return {}

        def restore_state(self, snapshot: Any) -> None:
            _ = snapshot

        def determinize(self, actor_id: str, world_assignment: Any, *, seed: int | None = None):
            _ = (actor_id, world_assignment, seed)
            return self

        def action_components(self, actor_id: str, stage: Any, *, belief_view: Any = None):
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


def test_terminal_utility_and_terminal_risk_fold_without_calling_leaf_slot() -> None:
    exploding = GEN0_GENOME.with_slot(
        "leaf_evaluator.py",
        "def score_nonterminal_leaf(payload):\n"
        "    if payload.get('outcome') == 'term_loss':\n"
        "        raise RuntimeError('must not evaluate terminal branch')\n"
        "    return payload['value']\n",
    )
    space = ConstraintSpace.from_label_counts(("p0", "p1"), {"a": 1, "b": 1})
    tracker = HeterogeneousBeliefTracker(
        space, space.copy(), focal_id="p0", slot_runner=SandboxedSlotRunner(exploding.slots)
    )
    world = World(":memory:")
    try:
        planner = SpeculativeSignalingPlanner(
            world.timeline("main"),
            "p0",
            tracker,
            SandboxedSlotRunner(exploding.slots),
        )
        mixed = ActionCandidate(
            action_id="mixed",
            actor_id="p0",
            outcome_branches=(
                OutcomeBranchSpec(
                    outcome="term_loss",
                    probability=0.5,
                    terminal=True,
                    terminal_utility=-0.8,
                    leaf=PointLeafSpec(value=999.0, risk=0.9, confidence=1.0, terminal=True),
                ),
                OutcomeBranchSpec(
                    outcome="keep_going",
                    probability=0.5,
                    terminal=False,
                    leaf=PointLeafSpec(value=1.2, risk=0.1, confidence=0.8),
                ),
            ),
        )
        term_action = ActionCandidate(
            action_id="end_now",
            actor_id="p0",
            terminal=True,
            outcome_branches=(
                OutcomeBranchSpec(
                    outcome="term_loss",
                    probability=1.0,
                    terminal=True,
                    terminal_utility=0.25,
                    leaf=PointLeafSpec(value=999.0, risk=0.6, confidence=0.9, terminal=True),
                ),
            ),
        )
        res = planner.evaluate([mixed, term_action], step=1, actor_id="p0")
        m = res.by_id("mixed")
        assert m.continuation_value == pytest.approx(0.5 * (-0.8) + 0.5 * 1.2)
        assert m.expected_risk == pytest.approx(0.5 * 0.9 + 0.5 * 0.1)
        assert m.expected_confidence == pytest.approx(0.5 * 1.0 + 0.5 * 0.8)
        t = res.by_id("end_now")
        assert t.continuation_value == pytest.approx(0.25)
        assert t.expected_risk == pytest.approx(0.6)
    finally:
        world.close()


# -- 2C: GEN0 PARAMS parity, validation, proposer fallback, SlotSpec ----
def test_gen0_params_outputs_are_float_identical_to_pre_params_gen0() -> None:
    expected_funcs = DEFAULT_COGNITIVE_SCHEMA.expected_functions()
    pre_slots = {
        "likelihood_modulator.py": _PRE_PARAMS_LIKELIHOOD_PY,
        "leaf_evaluator.py": _PRE_PARAMS_LEAF_PY,
        "frontier_policy.py": _PRE_PARAMS_FRONTIER_PY,
        "discourse_policy.py": _PRE_PARAMS_DISCOURSE_PY,
    }
    pre_runner = SandboxedSlotRunner(pre_slots, expected_functions=expected_funcs)
    new_runner = SandboxedSlotRunner(GEN0_GENOME.slots, expected_functions=expected_funcs)
    for slot_name in pre_slots:
        spec = DEFAULT_COGNITIVE_SCHEMA.slot(slot_name)
        assert extract_slot_params(GEN0_GENOME.slot(slot_name)) is not None
        assert spec.entrypoint is not None
        assert spec.contract_samples
        for sample in spec.contract_samples:
            old_out = pre_runner.call(slot_name, spec.entrypoint, sample)
            new_out = new_runner.call(slot_name, spec.entrypoint, sample)
            _assert_exact_parity(new_out, old_out)


def test_sandbox_validates_params_against_param_bounds() -> None:
    validator = SandboxValidator()
    good = (
        "PARAMS = {'a': 0.5}\n"
        "PARAM_BOUNDS = {'a': (0.0, 1.0)}\n"
        "def f(payload):\n    return PARAMS['a']\n"
    )
    assert validator.validate(good, required_functions=("f",)).ok

    oob = (
        "PARAMS = {'a': 1.5}\n"
        "PARAM_BOUNDS = {'a': (0.0, 1.0)}\n"
        "def f(payload):\n    return PARAMS['a']\n"
    )
    res_oob = validator.validate(oob, required_functions=("f",))
    assert not res_oob.ok
    assert any("outside PARAM_BOUNDS" in err for err in res_oob.errors)

    missing_bounds = "PARAMS = {'a': 0.5}\ndef f(payload):\n    return PARAMS['a']\n"
    assert not validator.validate(missing_bounds, required_functions=("f",)).ok

    inverted = (
        "PARAMS = {'a': 0.5}\n"
        "PARAM_BOUNDS = {'a': (1.0, 0.0)}\n"
        "def f(payload):\n    return PARAMS['a']\n"
    )
    assert not validator.validate(inverted, required_functions=("f",)).ok


def test_proposer_offline_fallback_perturbs_params_within_bounds() -> None:
    proposer = MetaHarnessProposer(client=LLMClient("stub"))
    cases = [
        ReflectiveCase(
            case_id="c1",
            target_slot="likelihood_modulator.py",
            category="cal",
            summary="test",
        )
    ]
    proposals = proposer.propose(
        GEN0_GENOME,
        cases=cases,
        target_slots=("likelihood_modulator.py", "leaf_evaluator.py"),
        generation=1,
    )
    assert set(proposals) == {"likelihood_modulator.py", "leaf_evaluator.py"}
    for slot, src in proposals.items():
        old_p = extract_slot_params(GEN0_GENOME.slot(slot))
        new_p = extract_slot_params(src)
        assert old_p is not None and new_p is not None
        assert new_p[0] != old_p[0]
        for key, val in new_p[0].items():
            lo, hi = new_p[1][key]
            assert lo <= val <= hi
        assert SandboxValidator().validate_runtime(DEFAULT_COGNITIVE_SCHEMA.slot(slot), src).ok


def test_frontier_slotspec_reserves_exploration_and_expected_info_gain() -> None:
    frontier_spec = DEFAULT_COGNITIVE_SCHEMA.slot("frontier_policy.py")
    assert "exploration" in frontier_spec.sequence_choices["pareto_axes"]
    assert frontier_spec.contract_samples[0]["actions"][0]["expected_info_gain"] == 0.0
    leaf_spec = DEFAULT_COGNITIVE_SCHEMA.slot("leaf_evaluator.py")
    assert leaf_spec.contract_samples[0]["expected_info_gain"] == 0.0
    out = SandboxedSlotRunner(
        GEN0_GENOME.slots,
        expected_functions=DEFAULT_COGNITIVE_SCHEMA.expected_functions(),
    ).call("frontier_policy.py", "appraise_frontier", frontier_spec.contract_samples[0])
    assert out["pareto_axes"] == ["signal", "continuation", "safety"]


def test_contract_docs_and_overview_match_live_planner_contract() -> None:
    assert "expected_info_gain" in LEAF_CONTRACT_DOC
    assert "terminal_utility" in LEAF_CONTRACT_DOC
    assert "short-circuits all terminal actions/branches to 0.0" not in LEAF_CONTRACT_DOC
    assert "expected_info_gain" in FRONTIER_CONTRACT_DOC
    assert "exploration" in FRONTIER_CONTRACT_DOC
    assert "short-circuits terminal transitions to 0.0" not in HARNESS_ARCHITECTURE_OVERVIEW
    assert "terminal_utility" in HARNESS_ARCHITECTURE_OVERVIEW
    assert "exploration" in HARNESS_ARCHITECTURE_OVERVIEW


def test_extract_and_replace_slot_params_handle_missing_bounds_and_utf8() -> None:
    missing_bound_src = (
        "PARAMS = {'a': 0.5, 'b': 0.2}\n"
        "PARAM_BOUNDS = {'a': (0.0, 1.0)}\n"
        "def f(payload):\n    return PARAMS['a'] + PARAMS['b']\n"
    )
    assert extract_slot_params(missing_bound_src) is None

    utf8_src = (
        "# Heuristic — keep x ≤ 1 × scale\n"
        "PARAMS = {'α': 0.25, 'beta': 0.5}  # note: — ≤ ×\n"
        "PARAM_BOUNDS = {'α': (0.0, 1.0), 'beta': (0.0, 1.0)}\n"
        "def f(payload):\n    return PARAMS['α'] + PARAMS['beta']\n"
    )
    extracted = extract_slot_params(utf8_src)
    assert extracted is not None
    updated = replace_slot_params(utf8_src, {"α": 0.75, "beta": 0.125})
    re_extracted = extract_slot_params(updated)
    assert re_extracted is not None
    assert re_extracted[0] == pytest.approx({"α": 0.75, "beta": 0.125})
    assert "Heuristic — keep x ≤ 1 × scale" in updated
    assert "# note: — ≤ ×" in updated


def test_terminal_credal_leaf_preserves_utility_interval() -> None:
    space = ConstraintSpace.from_label_counts(("p0", "p1"), {"a": 1, "b": 1})
    tracker = HeterogeneousBeliefTracker(
        space, space.copy(), focal_id="p0", slot_runner=SandboxedSlotRunner(GEN0_GENOME.slots)
    )
    world = World(":memory:")
    try:
        planner = SpeculativeSignalingPlanner(
            world.timeline("main"),
            "p0",
            tracker,
            SandboxedSlotRunner(GEN0_GENOME.slots),
        )
        credal_term = CredalLeafSpec(
            lower=PointLeafSpec(value=0.0, risk=0.4, confidence=0.6, terminal=True, terminal_utility=-0.5),
            expected=PointLeafSpec(value=0.0, risk=0.2, confidence=0.8, terminal=True, terminal_utility=0.2),
            upper=PointLeafSpec(value=0.0, risk=0.1, confidence=0.9, terminal=True, terminal_utility=0.8),
        )
        term_action = ActionCandidate(
            action_id="credal_end",
            actor_id="p0",
            terminal=True,
            outcome_branches=(
                OutcomeBranchSpec(
                    outcome="terminal",
                    probability=1.0,
                    terminal=True,
                    leaf=credal_term,
                ),
            ),
        )
        mixed_action = ActionCandidate(
            action_id="credal_mixed",
            actor_id="p0",
            outcome_branches=(
                OutcomeBranchSpec(
                    outcome="terminal",
                    probability=0.5,
                    terminal=True,
                    leaf=credal_term,
                ),
                OutcomeBranchSpec(
                    outcome="continue",
                    probability=0.5,
                    terminal=False,
                    leaf=PointLeafSpec(value=1.0, risk=0.0, confidence=1.0),
                ),
            ),
        )
        res = planner.evaluate([term_action, mixed_action], step=1, actor_id="p0")
        t = res.by_id("credal_end")
        assert t.continuation_value == pytest.approx(0.2)
        assert t.continuation_lower == pytest.approx(-0.5)
        assert t.continuation_upper == pytest.approx(0.8)
        m = res.by_id("credal_mixed")
        assert m.continuation_value == pytest.approx(0.5 * 0.2 + 0.5 * 1.0)
        assert m.continuation_lower == pytest.approx(0.5 * (-0.5) + 0.5 * 1.0)
        assert m.continuation_upper == pytest.approx(0.5 * 0.8 + 0.5 * 1.0)
    finally:
        world.close()
