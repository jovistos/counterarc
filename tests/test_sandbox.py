from __future__ import annotations

import time

import pytest

from counterarc.core.genome_schema import DEFAULT_COGNITIVE_SCHEMA, GEN0_GENOME
from counterarc.core.sandbox import (
    SandboxedSlotRunner,
    SandboxExecutionError,
    SandboxTimeoutError,
    SandboxValidator,
    SandboxViolation,
    clamp,
    lerp,
    num,
    safe_float,
    saturate,
    signed_saturate,
)


def _spec(name: str):
    return DEFAULT_COGNITIVE_SCHEMA.slot(name)


def test_gen0_slots_validate_and_execute() -> None:
    runner = SandboxedSlotRunner(
        GEN0_GENOME.slots,
        expected_functions=DEFAULT_COGNITIVE_SCHEMA.expected_functions(),
    )
    modulator_payload = {
        "action": "approve",
        "actor_id": "seat_0",
        "observer_id": "seat_0",
        "space_kind": "focal",
        "is_self_actor": True,
        "choice_count": 2,
        "actor_action_count": 2,
        "actor_total_actions": 4,
        "actor_action_share": 0.5,
        "is_novel_for_actor": False,
        "table_action_count": 3,
        "table_action_share": 0.3,
        "last_actor_action": "reject",
        "last_table_action": "approve",
        "likelihood_spread": 0.8,
        "likelihood_tv_from_uniform": 0.6,
        "labels": ["alpha", "beta"],
        "label_likelihoods": {"alpha": 0.6, "beta": 0.4},
        "actor_prior": {"alpha": 0.7, "beta": 0.3},
        "actor_reliability": 0.5,
        "table_reliability": 0.5,
        "is_repeat_actor": True,
        "is_repeat_table": False,
        "table_surprise": 0.1,
        "consensus_excess": 0.2,
        "choice_freedom": 0.25,
        "space_entropy": 0.5,
        "is_actor_pinned": False,
        "actor_breach_count": 0,
        "actor_breach_rate": 0.0,
        "broke_recent_commitment": False,
        "domain_context": {},
    }
    mod = runner.call("likelihood_modulator.py", "modulate_observation", modulator_payload)
    assert mod["evidence_sharpness"] == pytest.approx(0.8575)
    assert mod["strategic_bias"] == pytest.approx(0.995)
    assert mod["noise_blend"] == pytest.approx(0.142)
    assert mod["mixture_decay"] == pytest.approx(0.0)

    pinned = runner.call(
        "likelihood_modulator.py",
        "modulate_observation",
        {**modulator_payload, "is_actor_pinned": True},
    )
    assert pinned["evidence_sharpness"] == pytest.approx(0.0)
    assert pinned["strategic_bias"] == pytest.approx(1.0)
    assert pinned["noise_blend"] == pytest.approx(0.0)

    appraisal = runner.call(
        "frontier_policy.py",
        "appraise_frontier",
        {
            "actions": [
                {
                    "action_id": "a",
                    "unconditional_signal": -0.2,
                    "signal_lower": -0.4,
                    "continuation_value": 1.0,
                    "continuation_lower": 0.8,
                },
                {
                    "action_id": "b",
                    "unconditional_signal": 0.0,
                    "signal_lower": -0.1,
                    "continuation_value": 2.0,
                    "continuation_lower": 1.8,
                },
            ],
            "focal_entropy": 0.2,
            "public_entropy": 0.4,
        },
    )
    assert appraisal["credal_conservatism"] == pytest.approx(0.825)
    assert appraisal["priority_scores"]["b"] > appraisal["priority_scores"]["a"]

    value = runner.call(
        "leaf_evaluator.py",
        "score_nonterminal_leaf",
        {
            "value": 2.0,
            "confidence": 0.5,
            "support": 1.0,
            "support_weight": 1.0,
            "risk": 0.1,
        },
    )
    assert value == pytest.approx(1.2425)

    discourse = runner.call(
        "discourse_policy.py",
        "appraise_discourse",
        dict(_spec("discourse_policy.py").contract_samples[0]),
    )
    assert set(discourse) <= set(_spec("discourse_policy.py").allowed_return_keys)


def test_sandbox_math_prelude_helpers() -> None:
    assert safe_float("2.5") == pytest.approx(2.5)
    assert safe_float(None, 3.0) == pytest.approx(3.0)
    assert safe_float(float("nan"), 4.0) == pytest.approx(4.0)
    assert safe_float(float("inf"), 5.0) == pytest.approx(5.0)
    assert safe_float(True, 2.0) == pytest.approx(2.0)
    assert safe_float(None, float("nan")) == pytest.approx(0.0)
    assert safe_float("bad", 7.0) == pytest.approx(7.0)
    assert clamp(5.0, 10.0, 0.0) == pytest.approx(5.0)
    assert clamp(15.0, 10.0, 0.0) == pytest.approx(10.0)
    assert clamp(float("inf"), -1.0, 2.0) == pytest.approx(2.0)
    assert clamp(float("-inf"), -1.0, 2.0) == pytest.approx(-1.0)
    assert clamp(None, 2.0, 5.0) == pytest.approx(2.0)
    assert num({"x": "2.5"}, "x") == pytest.approx(2.5)
    assert num({"x": float("nan")}, "x", 3.0) == pytest.approx(3.0)
    assert num(["not", "a", "mapping"], "x", 7.0) == pytest.approx(7.0)
    assert num({"x": True}, "x", 2.0) == pytest.approx(2.0)
    assert saturate(0.0) == pytest.approx(0.0)
    assert saturate(1.0, 1.0) == pytest.approx(0.5)
    assert saturate(-3.0) == pytest.approx(0.0)
    assert 0.0 <= saturate(1e9, 1.0) < 1.0
    assert signed_saturate(3.0, 1.0) == pytest.approx(0.75)
    assert signed_saturate(-3.0, 1.0) == pytest.approx(-0.75)
    assert signed_saturate(float("inf")) == pytest.approx(1.0)
    assert lerp(2.0, 10.0, 0.25) == pytest.approx(4.0)
    assert lerp(None, 10.0, 0.5) == pytest.approx(5.0)


@pytest.mark.parametrize(
    "source",
    [
        "import os\ndef modulate_observation(payload):\n    return {}\n",
        "import subprocess\ndef modulate_observation(payload):\n    return {}\n",
        "def modulate_observation(payload):\n    return open('/etc/passwd').read()\n",
        "def modulate_observation(payload):\n    return eval('1+1')\n",
        "def modulate_observation(payload):\n    return exec('1+1')\n",
        "def modulate_observation(payload):\n    return __import__('os')\n",
        "def modulate_observation(payload):\n    return payload._runtime.store\n",
        "def modulate_observation(payload):\n    return payload.timeline.store\n",
        "def modulate_observation(payload):\n    return getattr(payload, 'secret')\n",
        "@staticmethod\ndef modulate_observation(payload):\n    return {}\n",
    ],
)
def test_sandbox_rejects_unsafe_sources(source: str) -> None:
    assert not SandboxValidator().validate(source).ok


def test_runner_rejects_unsafe_slot_at_construction() -> None:
    with pytest.raises(SandboxViolation):
        SandboxedSlotRunner(
            {"likelihood_modulator.py": "import os\ndef modulate_observation(p):\n return {}\n"}
        )


def test_runner_captures_exceptions() -> None:
    code = "def modulate_observation(payload):\n    raise ValueError('boom')\n"
    runner = SandboxedSlotRunner({"likelihood_modulator.py": code})
    with pytest.raises(SandboxExecutionError, match="ValueError: boom"):
        runner.call("likelihood_modulator.py", "modulate_observation", {})


def test_runner_enforces_wall_clock_timeout() -> None:
    code = "def modulate_observation(payload):\n    while True:\n        pass\n"
    runner = SandboxedSlotRunner({"likelihood_modulator.py": code}, timeout_s=0.05)
    started = time.perf_counter()
    with pytest.raises(SandboxTimeoutError):
        runner.call("likelihood_modulator.py", "modulate_observation", {})
    assert time.perf_counter() - started < 1.5


def test_runner_requires_expected_function() -> None:
    with pytest.raises(SandboxViolation, match="modulate_observation"):
        SandboxedSlotRunner(
            {"likelihood_modulator.py": "def wrong(payload):\n    return {}\n"},
            expected_functions={"likelihood_modulator.py": "modulate_observation"},
        )


def test_validate_runtime_catches_nameerror_and_contract_violations() -> None:
    validator = SandboxValidator()
    for name, spec in DEFAULT_COGNITIVE_SCHEMA.slots.items():
        if spec.is_python:
            result = validator.validate_runtime(spec, GEN0_GENOME.slot(name))
            assert result.ok, f"{name} failed runtime validation: {result.errors}"

    frontier = _spec("frontier_policy.py")
    leaf = _spec("leaf_evaluator.py")
    modulator = _spec("likelihood_modulator.py")
    broken_policy = """def appraise_frontier(payload):
    scores = {}
    for cand in list(payload.get("actions") or []):
        aid = cand.get("action_id")
        all_better_or_equal = True
        if all_better__or_equal:
            scores[aid] = 1.0
    return {"priority_scores": scores, "credal_conservatism": 1.0}
"""
    assert validator.validate(broken_policy, required_functions=("appraise_frontier",)).ok
    rt = validator.validate_runtime(frontier, broken_policy)
    assert not rt.ok
    assert any("NameError" in err for err in rt.errors)

    bad_conservatism = """def appraise_frontier(payload):
    return {"credal_conservatism": 2.5, "priority_scores": {}}
"""
    assert not validator.validate_runtime(frontier, bad_conservatism).ok
    nan_leaf = """def score_nonterminal_leaf(payload):
    return float("nan")
"""
    assert not validator.validate_runtime(leaf, nan_leaf).ok
    bad_mod = """def modulate_observation(payload):
    return 1.0
"""
    assert not validator.validate_runtime(modulator, bad_mod).ok

    helper_mod = """def _clamp(val, lo, hi):
    return max(lo, min(hi, float(val)))

def modulate_observation(payload):
    return {"evidence_sharpness": _clamp(1.2, 0.0, 4.0), "strategic_bias": 1.0, "noise_blend": 0.0}
"""
    assert validator.validate_runtime(modulator, helper_mod).ok
    dunder_mod = """def __secret():
    return 1.0

def modulate_observation(payload):
    return {"evidence_sharpness": __secret()}
"""
    assert not validator.validate(dunder_mod, required_functions=("modulate_observation",)).ok


def test_validate_runtime_rejects_unknown_keys_out_of_bounds_and_required_items() -> None:
    validator = SandboxValidator()
    frontier = _spec("frontier_policy.py")
    modulator = _spec("likelihood_modulator.py")
    unknown_modulator_key = """def modulate_observation(payload):
    return {"evidence_sharpness": 1.0, "sharpness": 2.0}
"""
    rt = validator.validate_runtime(modulator, unknown_modulator_key)
    assert not rt.ok
    assert any("unknown return key" in err and "sharpness" in err for err in rt.errors)

    unknown_frontier_key = """def appraise_frontier(payload):
    return {"scores": {"a": 1.0}}
"""
    rt = validator.validate_runtime(frontier, unknown_frontier_key)
    assert not rt.ok
    assert any("unknown return key" in err and "scores" in err for err in rt.errors)

    out_of_bounds = """def modulate_observation(payload):
    return {"strategic_bias": 0.1}
"""
    rt = validator.validate_runtime(modulator, out_of_bounds)
    assert not rt.ok
    out_of_bounds_decay = """def modulate_observation(payload):
    return {"mixture_decay": 0.75}
"""
    rt = validator.validate_runtime(modulator, out_of_bounds_decay)
    assert not rt.ok
    bad_multiplier = """def modulate_observation(payload):
    return {"label_multipliers": {"alpha": 20.0}}
"""
    rt = validator.validate_runtime(modulator, bad_multiplier)
    assert not rt.ok
    missing_continuation = """def appraise_frontier(payload):
    return {"pareto_axes": ["signal", "safety"]}
"""
    rt = validator.validate_runtime(frontier, missing_continuation)
    assert not rt.ok
    assert any("continuation" in err for err in rt.errors)
    bad_axes_type = """def appraise_frontier(payload):
    return {"pareto_axes": "signal"}
"""
    assert not validator.validate_runtime(frontier, bad_axes_type).ok
    bad_priority = """def appraise_frontier(payload):
    return {"priority_scores": {"a": True}}
"""
    assert not validator.validate_runtime(frontier, bad_priority).ok


def test_validate_runtime_smoke_samples_obey_core_telemetry_identities() -> None:
    validator = SandboxValidator()
    identity_modulator = """def modulate_observation(payload):
    def close(left, right):
        return abs(left - right) < 1e-6

    actor_total = payload["actor_total_actions"]
    actor_count = payload["actor_action_count"]
    actor_share = payload["actor_action_share"]
    table_share = payload["table_action_share"]
    choice_count = payload["choice_count"]
    last_actor = payload["last_actor_action"]
    last_table = payload["last_table_action"]

    assert close(actor_share, actor_count / actor_total if actor_total > 0 else 0.0)
    assert payload["is_novel_for_actor"] == (actor_count == 0)
    assert payload["is_repeat_actor"] == (last_actor is not None and last_actor == payload["action"])
    assert payload["is_repeat_table"] == (last_table is not None and last_table == payload["action"])
    assert close(payload["actor_reliability"], actor_total / (actor_total + 3.0))
    table_total = payload["table_action_count"] / table_share if table_share > 0 else 0.0
    t_rel = table_total / (table_total + 6.0)
    assert close(payload["table_reliability"], t_rel)
    actor_prior = payload["actor_prior"]
    labels = payload["labels"]
    ll = payload["label_likelihoods"]
    prior_mass = sum(max(0.0, actor_prior[lbl]) for lbl in labels)
    peak_ll = max(ll[lbl] for lbl in labels)
    expected_ll = sum(max(0.0, actor_prior[lbl]) * ll[lbl] for lbl in labels) / prior_mass
    expected_plaus = min(1.0, max(0.0, expected_ll / max(peak_ll, 1e-12)))
    expected_prior_surprise = 1.0 - expected_plaus
    assert close(payload["expected_action_likelihood"], expected_ll)
    assert close(payload["prior_plausibility"], expected_plaus)
    assert close(payload["prior_surprise"], expected_prior_surprise)
    expected_emp = (1.0 / max(1, choice_count)) - table_share if table_total > 0 and choice_count > 1 else 0.0
    expected_surprise = (1.0 - 0.5 * t_rel) * expected_prior_surprise + (0.5 * t_rel) * expected_emp
    assert abs(payload["table_surprise"] - expected_surprise) < 1e-6
    if choice_count >= 2 and actor_total > 0:
        expected_rate = min(1.0, max(1e-3, expected_ll)) if peak_ll <= 1.0 else (1.0 / max(1, choice_count))
        assert close(payload["actor_frequency_excess"], actor_share - expected_rate)
    else:
        assert close(payload["actor_frequency_excess"], 0.0)
    expected_excess = actor_share - table_share if actor_total > 0 and table_total > 0 else 0.0
    assert abs(payload["consensus_excess"] - expected_excess) < 1e-6
    freedom_n = max(0, choice_count - 1)
    assert close(payload["choice_freedom"], freedom_n / (freedom_n + 3.0))
    assert payload["is_actor_pinned"] == (max(payload["actor_prior"].values()) >= 1.0 - 1e-9)
    labels = payload["labels"]
    values = [payload["label_likelihoods"][label] for label in labels]
    assert close(payload["likelihood_spread"], max(values) - min(values))
    total = sum(values)
    uniform = 1.0 / len(values)
    tv = 0.5 * sum(abs(value / total - uniform) for value in values)
    assert close(payload["likelihood_tv_from_uniform"], min(1.0, max(0.0, tv)))
    assert payload["actor_breach_count"] >= 0
    assert payload["actor_breach_rate"] >= 0.0
    assert isinstance(payload["broke_recent_commitment"], bool)
    return {"evidence_sharpness": 1.0}
"""
    result = validator.validate_runtime(_spec("likelihood_modulator.py"), identity_modulator)
    assert result.ok, result.errors
