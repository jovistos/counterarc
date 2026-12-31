from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import MappingProxyType
from typing import Any

import pytest

from counterarc.core.genome import (
    SlotSpec,
    canonical_genome_hash,
)
from counterarc.core.sandbox import (
    ALLOWED_MODULES,
    BANNED_NAMES,
    SandboxedSlotRunner,
    SandboxExecutionError,
    SandboxTimeoutError,
    SandboxValidation,
    SandboxValidator,
    SandboxViolation,
    bounded_num,
    clamp,
    extract_slot_params,
    lerp,
    num,
    replace_slot_params,
    safe_float,
    saturate,
    signed_saturate,
)
from counterarc.runtime.schema import (
    DEFAULT_COGNITIVE_SCHEMA,
    GEN0_GENOME,
)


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

def _spec(name: str) -> SlotSpec:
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
    assert bounded_num({"x": "2.5"}, "x", 0.0, 5.0) == pytest.approx(2.5)
    assert bounded_num({"x": 12.0}, "x", 0.0, 5.0) == pytest.approx(5.0)
    assert bounded_num({"x": -3.0}, "x", 0.0, 5.0) == pytest.approx(0.0)
    assert bounded_num({"x": 3.0}, "x", 5.0, 1.0) == pytest.approx(3.0)
    assert bounded_num({"x": 8.0}, "x", 5.0, 1.0) == pytest.approx(5.0)
    assert bounded_num({}, "x", 0.0, 5.0, default=2.25) == pytest.approx(2.25)
    assert bounded_num({"x": None}, "x", 0.0, 5.0, default=1.5) == pytest.approx(1.5)
    assert bounded_num({"x": True}, "x", 0.0, 5.0, default=1.5) == pytest.approx(1.5)
    assert bounded_num({"x": float("nan")}, "x", 0.0, 5.0, default=1.5) == pytest.approx(1.5)
    assert bounded_num({"x": float("inf")}, "x", 0.0, 5.0, default=1.5) == pytest.approx(1.5)
    assert bounded_num({"x": float("-inf")}, "x", 0.0, 5.0, default=1.5) == pytest.approx(1.5)
    assert bounded_num({"x": "bad"}, "x", 0.0, 5.0, default=1.5) == pytest.approx(1.5)
    assert bounded_num({}, "x", 0.0, 5.0, default=9.0) == pytest.approx(5.0)
    assert bounded_num({}, "x", 0.0, 5.0, default=-4.0) == pytest.approx(0.0)
    assert bounded_num(["not", "a", "mapping"], "x", 1.0, 4.0, default=2.5) == pytest.approx(2.5)
    assert bounded_num(["not", "a", "mapping"], "x", 1.0, 4.0, default=9.0) == pytest.approx(4.0)
    assert bounded_num(MappingProxyType({"x": 3.5}), "x", 0.0, 5.0) == pytest.approx(3.5)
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

@pytest.mark.parametrize(
    "source",
    [
        "import numpy\ndef modulate_observation(p):\n    return {}\n",
        "from numpy import loadtxt\ndef modulate_observation(p):\n    return {}\n",
        "import re\ndef modulate_observation(p):\n    return {}\n",
        "import json\ndef modulate_observation(p):\n    return {}\n",
        "import itertools\ndef modulate_observation(p):\n    return {}\n",
        "def modulate_observation(p):\n    return format(1, '1000000')\n",
        "def modulate_observation(p):\n    return '{:1000000}'.format('a')\n",
        "def modulate_observation(p):\n    return '{a}'.format_map({'a': 1})\n",
        "def modulate_observation(p):\n    return f\"{'a':1000000}\"\n",
        "def modulate_observation(p):\n    w = 999999\n    return f\"{1:{w}}\"\n",
    ],
)
def test_sandbox_blocks_escaped_modules_and_format_bombs(source: str) -> None:
    assert "numpy" not in ALLOWED_MODULES
    assert "re" not in ALLOWED_MODULES
    assert "json" not in ALLOWED_MODULES
    assert "itertools" not in ALLOWED_MODULES
    assert "format" in BANNED_NAMES
    res = SandboxValidator().validate(source)
    assert not res.ok

def test_sandbox_blocks_comprehension_recursion_and_allocation_bombs() -> None:
    # Comprehension hang
    comp_code = "def f(p):\n    return sum([i for i in range(10**9)])\n"
    runner = SandboxedSlotRunner({"s.py": comp_code}, max_steps=2_000, timeout_s=0.5)
    with pytest.raises(SandboxTimeoutError):
        runner.call("s.py", "f", {})

    # 2^N recursion bomb
    rec_code = "def fib(n):\n    return n if n <= 1 else fib(n-1) + fib(n-2)\ndef f(p):\n    return fib(40)\n"
    runner_rec = SandboxedSlotRunner({"s.py": rec_code}, max_steps=2_000, timeout_s=0.5)
    with pytest.raises(SandboxTimeoutError):
        runner_rec.call("s.py", "f", {})

    # Bigint power bomb: 9**(9**9)
    pow_code = "def f(p):\n    return 9 ** (9 ** 9)\n"
    runner_pow = SandboxedSlotRunner({"s.py": pow_code})
    with pytest.raises(SandboxExecutionError, match="OverflowError"):
        runner_pow.call("s.py", "f", {})

    # Sequence repetition OOM bomb: 'a' * 10**10
    mul_code = "def f(p):\n    return 'a' * (10 ** 10)\n"
    runner_mul = SandboxedSlotRunner({"s.py": mul_code})
    with pytest.raises(SandboxExecutionError, match="MemoryError"):
        runner_mul.call("s.py", "f", {})

    # Left shift bomb: 1 << 10**8
    shift_code = "def f(p):\n    return 1 << (10 ** 8)\n"
    runner_shift = SandboxedSlotRunner({"s.py": shift_code})
    with pytest.raises(SandboxExecutionError, match="OverflowError"):
        runner_shift.call("s.py", "f", {})

    # math.factorial bomb
    fact_code = "import math\ndef f(p):\n    return math.factorial(100000)\n"
    runner_fact = SandboxedSlotRunner({"s.py": fact_code})
    with pytest.raises(SandboxExecutionError, match="ValueError"):
        runner_fact.call("s.py", "f", {})

def test_sandbox_freezes_payload_and_params_across_threads() -> None:
    mutate_payload = "def f(p):\n    p['x'] = 99\n    return {}\n"
    runner1 = SandboxedSlotRunner({"s.py": mutate_payload})
    shared_payload = {"x": 1, "nested": [1, 2, 3]}
    with pytest.raises(SandboxExecutionError, match="TypeError"):
        runner1.call("s.py", "f", shared_payload)
    assert shared_payload == {"x": 1, "nested": [1, 2, 3]}

    mutate_params = (
        "PARAMS = {'a': 1.0}\n"
        "PARAM_BOUNDS = {'a': (0.0, 2.0)}\n"
        "def f(p):\n"
        "    PARAMS['a'] = 99.0\n"
        "    return PARAMS['a']\n"
    )
    runner2 = SandboxedSlotRunner({"s.py": mutate_params})
    with pytest.raises(SandboxExecutionError, match="TypeError"):
        runner2.call("s.py", "f", {})

    # Thread-safe concurrent Tier-A calls on worker threads
    clean_runner = SandboxedSlotRunner(
        GEN0_GENOME.slots,
        expected_functions=DEFAULT_COGNITIVE_SCHEMA.expected_functions(),
    )
    sample = DEFAULT_COGNITIVE_SCHEMA.slot("leaf_evaluator.py").contract_samples[0]

    def _invoke(_idx: int) -> float:
        return float(clean_runner.call("leaf_evaluator.py", "score_nonterminal_leaf", sample))

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_invoke, range(16)))
    assert len(set(results)) == 1

def test_sandbox_tier_b_subprocess_pool_lru_and_timeout() -> None:
    code = "def f(p):\n    return float(p['x']) * 2.0\n"
    runner = SandboxedSlotRunner({"s.py": code}, isolate_process=True, timeout_s=2.0)
    # First call populates LRU cache; second call hits (sha256, fn) cache.
    assert runner.call("s.py", "f", {"x": 3.0}) == pytest.approx(6.0)
    assert runner.call("s.py", "f", {"x": 4.5}) == pytest.approx(9.0)

    hang_code = "def f(p):\n    while True:\n        pass\n"
    hang_runner = SandboxedSlotRunner(
        {"s.py": hang_code},
        isolate_process=True,
        max_steps=5_000,
        timeout_s=0.5,
    )
    t0 = time.perf_counter()
    with pytest.raises(SandboxTimeoutError):
        hang_runner.call("s.py", "f", {})
    assert time.perf_counter() - t0 < 2.0

def test_sandbox_validates_once_and_attributes_slot_name_in_worker_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code = "def modulate_observation(payload):\n    if payload.get('boom'):\n        raise RuntimeError('kaboom')\n    return {'scale': 1.0}\n"
    runner = SandboxedSlotRunner(
        {"likelihood_modulator.py": code},
        expected_functions={"likelihood_modulator.py": "modulate_observation"},
    )
    calls = 0
    original = runner.validator.validate

    def counting_validate(*args: Any, **kwargs: Any) -> SandboxValidation:
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(runner.validator, "validate", counting_validate)
    for _ in range(25):
        assert runner.call("likelihood_modulator.py", "modulate_observation", {}) == {"scale": 1.0}
    assert calls == 0

    captured: list[SandboxExecutionError] = []

    def worker() -> None:
        try:
            runner.call("likelihood_modulator.py", "modulate_observation", {"boom": True})
        except SandboxExecutionError as exc:
            captured.append(exc)

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(timeout=10.0)
    assert len(captured) == 1
    assert captured[0].slot_name == "likelihood_modulator.py"
    assert captured[0].function_name == "modulate_observation"

def test_p0_1_sandbox_blocks_typing_and_statistics_escapes() -> None:
    validator = SandboxValidator()

    # Submodule imports on typing/statistics must fail static validation.
    assert not validator.validate(
        "import typing.io\ndef f(p):\n    return 0.0\n"
    ).ok
    assert not validator.validate(
        "from statistics.math import factorial\ndef f(p):\n    return factorial(5)\n"
    ).ok

    # Runtime module namespaces strip sys/math/get_type_hints and are read-only.
    rce_typing = (
        "import typing\n"
        "def f(p):\n"
        "    return typing.sys.modules['os']\n"
    )
    runner_typing = SandboxedSlotRunner({"s.py": rce_typing})
    with pytest.raises(SandboxExecutionError, match="AttributeError"):
        runner_typing.call("s.py", "f", {})

    eval_hints = (
        "import typing\n"
        "def g(x: '1 + 1'):\n"
        "    return x\n"
        "def f(p):\n"
        "    return typing.get_type_hints(g)\n"
    )
    runner_hints = SandboxedSlotRunner({"s.py": eval_hints})
    with pytest.raises(SandboxExecutionError, match="AttributeError"):
        runner_hints.call("s.py", "f", {})

    unguarded_fact = (
        "import statistics\n"
        "def f(p):\n"
        "    return statistics.math.factorial(2000)\n"
    )
    runner_stats = SandboxedSlotRunner({"s.py": unguarded_fact})
    with pytest.raises(SandboxExecutionError, match="AttributeError"):
        runner_stats.call("s.py", "f", {})

    mutate_mod = (
        "import math\n"
        "def f(p):\n"
        "    math.pi = 0.0\n"
        "    return math.pi\n"
    )
    runner_mut = SandboxedSlotRunner({"s.py": mutate_mod})
    with pytest.raises(SandboxExecutionError, match="TypeError"):
        runner_mut.call("s.py", "f", {})

    # Legitimate imports across all 5 allowed modules still work.
    safe_imports = (
        "import collections\n"
        "import collections.abc as cabc\n"
        "from collections.abc import Mapping\n"
        "from functools import reduce\n"
        "import math\n"
        "import statistics\n"
        "from typing import Any\n"
        "def f(p: Mapping[str, Any]) -> float:\n"
        "    assert isinstance(p, cabc.Mapping)\n"
        "    counts = collections.Counter(['a', 'a', 'b'])\n"
        "    vals = [float(counts['a']), math.sqrt(4.0)]\n"
        "    return float(statistics.mean(vals) + reduce(lambda a, b: a + b, [0.0, 1.0]))\n"
    )
    runner_ok = SandboxedSlotRunner({"s.py": safe_imports})
    assert runner_ok.call("s.py", "f", {"x": 1}) == pytest.approx(3.0)

@pytest.mark.parametrize(
    "source",
    [
        "_ca_tick = int\ndef f(p):\n    return 1.0\n",
        "_ca_pow = lambda a, b: 1\ndef f(p):\n    return 1.0\n",
        "def _ca_iter(xs):\n    return xs\ndef f(p):\n    return 1.0\n",
        "def f(p, _ca_tick=int):\n    return 1.0\n",
        "import math as _ca_tick\ndef f(p):\n    return 1.0\n",
        "from math import sin as _ca_mul\ndef f(p):\n    return 1.0\n",
        "def f(p):\n    try:\n        return 1.0\n    except Exception as _ca_lshift:\n        return 0.0\n",
    ],
)
def test_p0_1_sandbox_blocks_ca_helper_shadowing(source: str) -> None:
    validation = SandboxValidator().validate(source)
    assert not validation.ok
    assert any("_ca_" in err for err in validation.errors)

def test_p0_1_sandbox_guards_subscript_and_slice_augassign() -> None:
    sub_pow = "def f(p):\n    xs = [9]\n    xs[0] **= 999999\n    return xs[0]\n"
    with pytest.raises(SandboxExecutionError, match="OverflowError"):
        SandboxedSlotRunner({"s.py": sub_pow}).call("s.py", "f", {})

    sub_mul = "def f(p):\n    xs = ['a']\n    xs[0] *= 10**9\n    return len(xs[0])\n"
    with pytest.raises(SandboxExecutionError, match="MemoryError"):
        SandboxedSlotRunner({"s.py": sub_mul}).call("s.py", "f", {})

    slice_mul = "def f(p):\n    xs = [1, 2]\n    xs[0:2] *= 10**8\n    return len(xs)\n"
    with pytest.raises(SandboxExecutionError, match="MemoryError"):
        SandboxedSlotRunner({"s.py": slice_mul}).call("s.py", "f", {})

    sub_lshift = "def f(p):\n    xs = [1]\n    xs[0] <<= 10**7\n    return xs[0]\n"
    with pytest.raises(SandboxExecutionError, match="OverflowError"):
        SandboxedSlotRunner({"s.py": sub_lshift}).call("s.py", "f", {})


def test_sandbox_tier_b_ipc_unfreezes_mappingproxy_returns() -> None:
    code = (
        "PARAMS = {'alpha': 1.5}\n"
        "PARAM_BOUNDS = {'alpha': (0.0, 5.0)}\n"
        "def f(payload):\n"
        "    return {\n"
        "        'params': PARAMS,\n"
        "        'label_multipliers': payload['actor_prior'],\n"
        "        'wrapped': [payload['nested'], (PARAMS,)],\n"
        "    }\n"
    )
    payload = {
        "actor_prior": {"A": 0.6, "B": 0.4},
        "nested": {"inner": {"k": 2.0}},
    }
    runner_a = SandboxedSlotRunner({"s.py": code}, isolate_process=False)
    runner_b = SandboxedSlotRunner({"s.py": code}, isolate_process=True, timeout_s=5.0)

    res_a = runner_a.call("s.py", "f", payload)
    res_b = runner_b.call("s.py", "f", payload)

    assert dict(res_b["params"]) == {"alpha": 1.5}
    assert res_b["label_multipliers"] == {"A": 0.6, "B": 0.4}
    assert res_b["wrapped"][0] == {"inner": {"k": 2.0}}
    assert res_b["wrapped"][1][0] == {"alpha": 1.5}
    assert dict(res_a["label_multipliers"]) == res_b["label_multipliers"]


@pytest.mark.parametrize("isolate_process", [False, True])
def test_sandbox_frozen_container_isinstance_and_prelude_types(isolate_process: bool) -> None:
    code = (
        "from typing import Optional, Union\n"
        "def f(payload):\n"
        "    actions = payload.get('actions', [])\n"
        "    if not isinstance(actions, list):\n"
        "        actions = []\n"
        "    first = actions[0] if actions else {}\n"
        "    dom = first.get('domain_features', {})\n"
        "    if not isinstance(dom, dict):\n"
        "        dom = {}\n"
        "    tags = payload.get('tags', set())\n"
        "    return {\n"
        "        'dom_strength': bounded_num(dom, 'strength', 0.0, 1.0, 0.25),\n"
        "        'dom_missing': bounded_num(dom, 'missing', 0.0, 1.0, 2.0),\n"
        "        'actions_is_list': isinstance(actions, list),\n"
        "        'str_is_list': isinstance('approve', list),\n"
        "        'bytes_is_list': isinstance(b'bytes', list),\n"
        "        'tags_is_set': isinstance(tags, set),\n"
        "        'nested_tuple_dict': isinstance(dom, (int, (dict, list))),\n"
        "        'nested_tuple_list': isinstance(actions, (int, (dict, list))),\n"
        "        'nested_tuple_str': isinstance('approve', (int, (dict, list))),\n"
        "        'union_dict': isinstance(dom, dict | None),\n"
        "        'union_none': isinstance(None, dict | None),\n"
        "        'union_int': isinstance(42, dict | None),\n"
        "        'typing_optional_dict': isinstance(dom, Optional[dict]),\n"
        "        'typing_optional_none': isinstance(None, Optional[dict]),\n"
        "        'typing_optional_int': isinstance(42, Optional[dict]),\n"
        "        'typing_union_dict': isinstance(dom, Union[dict, list]),\n"
        "        'typing_union_list': isinstance(actions, Union[dict, list]),\n"
        "        'typing_union_str': isinstance('approve', Union[dict, list]),\n"
        "        'prelude_mapping': isinstance(dom, Mapping),\n"
        "        'prelude_sequence': isinstance(actions, Sequence),\n"
        "    }\n"
    )
    payload = {
        "actions": [{"action_id": "a", "domain_features": {"strength": 0.75}}],
        "tags": {"alpha", "beta"},
    }
    runner = SandboxedSlotRunner({"s.py": code}, isolate_process=isolate_process, timeout_s=5.0)
    res = runner.call("s.py", "f", payload)
    assert res == {
        "dom_strength": pytest.approx(0.75),
        "dom_missing": pytest.approx(1.0),
        "actions_is_list": True,
        "str_is_list": False,
        "bytes_is_list": False,
        "tags_is_set": True,
        "nested_tuple_dict": True,
        "nested_tuple_list": True,
        "nested_tuple_str": False,
        "union_dict": True,
        "union_none": True,
        "union_int": False,
        "typing_optional_dict": True,
        "typing_optional_none": True,
        "typing_optional_int": False,
        "typing_union_dict": True,
        "typing_union_list": True,
        "typing_union_str": False,
        "prelude_mapping": True,
        "prelude_sequence": True,
    }

    explicit_import_code = (
        "from collections.abc import Mapping, Sequence\n"
        "def f(payload):\n"
        "    return isinstance(payload, Mapping) and isinstance(payload['actions'], Sequence)\n"
    )
    explicit_runner = SandboxedSlotRunner(
        {"s.py": explicit_import_code},
        isolate_process=isolate_process,
        timeout_s=5.0,
    )
    assert explicit_runner.call("s.py", "f", payload) is True

    bad_classinfo_code = "def f(payload):\n    return isinstance(payload, 123)\n"
    bad_runner = SandboxedSlotRunner(
        {"s.py": bad_classinfo_code},
        isolate_process=isolate_process,
        timeout_s=5.0,
    )
    with pytest.raises(SandboxExecutionError, match="TypeError"):
        bad_runner.call("s.py", "f", payload)

    assert canonical_genome_hash(GEN0_GENOME).startswith("b0435c9c04a4")
