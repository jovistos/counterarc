from __future__ import annotations

from typing import Any

from counterarc.core.genome import (
    ReflectiveCase,
    SlotRole,
    canonical_changed_slots,
    canonical_genome_hash,
    canonical_slot_hash,
    slot_references_key,
)
from counterarc.core.sandbox import (
    SandboxedSlotRunner,
    _contract_output_error,
    extract_slot_params,
)
from counterarc.runtime.schema import (
    DEFAULT_COGNITIVE_SCHEMA,
    FRONTIER_CONTRACT_DOC,
    GEN0_GENOME,
    HARNESS_ARCHITECTURE_OVERVIEW,
    LEAF_CONTRACT_DOC,
)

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

def test_genome_roles_and_canonical_hash_continuity() -> None:
    assert GEN0_GENOME.genome_hash[:12] == "b0435c9c04a4"
    assert DEFAULT_COGNITIVE_SCHEMA.slot_name_for_role(SlotRole.BELIEF_MODULATOR) == "likelihood_modulator.py"
    assert DEFAULT_COGNITIVE_SCHEMA.slot_name_for_role(SlotRole.PERSUASION_FRAMER) == "persuasion_framer.md"
    assert len(DEFAULT_COGNITIVE_SCHEMA.python_slots(communication_enabled=False)) == 3
    assert len(DEFAULT_COGNITIVE_SCHEMA.markdown_slots(communication_enabled=False)) == 1
    assert DEFAULT_COGNITIVE_SCHEMA.architecture_overview

    case = ReflectiveCase(
        case_id="c1",
        target_role=SlotRole.FRONTIER_POLICY,
        summary="Fix shield.",
    )
    assert case.resolved_slot(DEFAULT_COGNITIVE_SCHEMA) == "frontier_policy.py"

    # Markdown canonical hash ignores HTML comments, # Reflection, and - Reflection lines.
    md = GEN0_GENOME.slots["strategic_playbook.md"]
    noisy = md + "\n<!-- hidden -->\n# Reflection 1: noop\n- Reflection 2: noop\n"
    assert canonical_slot_hash("strategic_playbook.md", noisy, kind="markdown") == canonical_slot_hash(
        "strategic_playbook.md", md, kind="markdown"
    )
    assert canonical_changed_slots(
        GEN0_GENOME.with_slot("strategic_playbook.md", noisy), GEN0_GENOME
    ) == []

def test_gen0_canonical_digest_preserved() -> None:
    expected = "b0435c9c04a4201939c5a3e461d5e7570576f41ebc85594867fd43178f61a950"
    assert canonical_genome_hash(GEN0_GENOME) == expected
    assert GEN0_GENOME.genome_hash == expected


def test_slot_references_key_ignores_comments_and_docstrings() -> None:
    comment_only = (
        "# mentions expected_info_gain in comment\n"
        "def appraise_frontier(payload):\n"
        "    return {'priority_scores': {}}\n"
    )
    docstring_only = (
        '"""Module docstring mentioning expected_info_gain."""\n'
        "def appraise_frontier(payload):\n"
        '    """Function docstring mentioning expected_info_gain."""\n'
        "    return {'priority_scores': {}}\n"
    )
    executable_ref = (
        "def appraise_frontier(payload):\n"
        "    return {'priority_scores': {a['action_id']: a['expected_info_gain'] for a in payload['actions']}}\n"
    )
    assert slot_references_key(comment_only, "expected_info_gain") is False
    assert slot_references_key(docstring_only, "expected_info_gain") is False
    assert slot_references_key(executable_ref, "expected_info_gain") is True
    assert slot_references_key("def broken(:", "expected_info_gain") is False


def test_frontier_handles_voi_schema_and_leaf_branch_probability_contract_doc() -> None:
    frontier_spec = DEFAULT_COGNITIVE_SCHEMA.slot("frontier_policy.py")
    assert "handles_voi" in frontier_spec.allowed_return_keys
    assert "handles_voi" in frontier_spec.bool_keys
    assert "handles_voi" in FRONTIER_CONTRACT_DOC
    assert "must not multiply" in LEAF_CONTRACT_DOC
    assert "branch_probability" in LEAF_CONTRACT_DOC

    assert (
        _contract_output_error(
            frontier_spec,
            {
                "credal_conservatism": 0.5,
                "dominance_epsilon": 0.0,
                "pareto_axes": ["signal", "continuation", "safety"],
                "terminal_safety_penalty": 1.0,
                "protect_top_priority": False,
                "handles_voi": True,
                "priority_scores": {},
                "soft_veto_ids": [],
            },
        )
        is None
    )
    assert (
        _contract_output_error(
            frontier_spec,
            {
                "credal_conservatism": 0.5,
                "handles_voi": 1,
            },
        )
        is not None
    )


def test_slotspec_normalize_payload_covers_all_contract_keys_and_derived_math() -> None:
    from collections.abc import Mapping, Sequence

    for spec in DEFAULT_COGNITIVE_SCHEMA.python_slots(communication_enabled=True):
        assert spec.contract_samples
        sample = spec.contract_samples[0]
        normalized = spec.normalize_payload({})
        assert set(sample.keys()) <= set(normalized.keys())
        for key, value in sample.items():
            if (
                isinstance(value, Sequence)
                and not isinstance(value, (str, bytes))
                and value
                and isinstance(value[0], Mapping)
            ):
                nested = spec.normalize_payload({key: [{}]})
                assert set(value[0].keys()) <= set(nested[key][0].keys())

    # Leaf derived support_weight when omitted.
    leaf_spec = DEFAULT_COGNITIVE_SCHEMA.slot("leaf_evaluator.py")
    norm_leaf = leaf_spec.normalize_payload({"value": 0.5, "support": 0.5})
    assert norm_leaf["support_weight"] == 2.0 * (0.5 / 1.5)
    assert norm_leaf["branch_probability"] == 1.0
    assert norm_leaf["expected_info_gain"] == 0.0

    # Frontier action derived credal bounds, widths, safety_value, total_value, and extra flags.
    frontier_spec = DEFAULT_COGNITIVE_SCHEMA.slot("frontier_policy.py")
    norm_frontier = frontier_spec.normalize_payload(
        {
            "actions": [
                {
                    "action_id": "a_neg",
                    "unconditional_signal": -0.4,
                    "continuation_value": 0.7,
                    "expected_risk": 0.2,
                    "terminal_transition": True,
                    "catastrophic": True,
                }
            ]
        }
    )
    act = norm_frontier["actions"][0]
    assert act["signal_lower"] == -0.4
    assert act["signal_upper"] == -0.4
    assert act["signal_width"] == 0.0
    assert act["continuation_lower"] == 0.7
    assert act["continuation_upper"] == 0.7
    assert act["continuation_width"] == 0.0
    assert act["credal_width"] == 0.0
    assert act["safety_value"] == -1.2
    assert abs(act["total_value"] - 0.3) < 1e-12
    assert act["expected_confidence"] == 1.0
    assert act["expected_info_gain"] == 0.0
    assert act["catastrophic"] is True

    # Likelihood derived prior-predictive surprisal keys when omitted in legacy records.
    mod_spec = DEFAULT_COGNITIVE_SCHEMA.slot("likelihood_modulator.py")
    norm_mod = mod_spec.normalize_payload(
        {
            "labels": ["a", "b"],
            "actor_prior": {"a": 0.5, "b": 0.5},
            "label_likelihoods": {"a": 0.8, "b": 0.2},
        }
    )
    assert abs(norm_mod["expected_action_likelihood"] - 0.5) < 1e-12
    assert abs(norm_mod["prior_plausibility"] - (0.5 / 0.8)) < 1e-12
    assert abs(norm_mod["prior_surprise"] - (1.0 - 0.5 / 0.8)) < 1e-12
    assert norm_mod["actor_frequency_excess"] == 0.0
