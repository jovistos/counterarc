from __future__ import annotations

import time

import pytest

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
from counterarc.runtime.genome import GEN0_SLOTS


def test_gen0_slots_validate_and_execute() -> None:
    runner = SandboxedSlotRunner(GEN0_SLOTS)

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
        "labels": ["good", "evil"],
        "label_likelihoods": {"good": 0.6, "evil": 0.4},
        "actor_prior": {"good": 0.7, "evil": 0.3},
        "actor_reliability": 0.5,
        "table_reliability": 0.5,
        "is_repeat_actor": True,
        "is_repeat_table": False,
        "table_surprise": 0.1,
        "consensus_excess": 0.2,
        "choice_freedom": 0.25,
        "space_entropy": 0.5,
        "is_actor_pinned": False,
        "domain_context": {},
    }
    mod = runner.call(
        "likelihood_modulator.py",
        "modulate_observation",
        modulator_payload,
    )
    # 0.80 + 0.30*0.8 + 0.35*(0.1*0.5) - 0.20*(0.2*0.5) - 0.18 = 0.8575
    assert mod["evidence_sharpness"] == pytest.approx(0.8575)
    # 1.0 + 0.40*(0.1*0.5) - 0.25*(0.2*0.5) = 0.995
    assert mod["strategic_bias"] == pytest.approx(0.995)
    # 0.10*(1-0.5) + 0.10*(1-0.8) + 0.40*0.18 = 0.142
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
    # uncertainty = 0.5*(0.2+0.4) = 0.3 -> conservatism = 0.75 + 0.25*0.3 = 0.825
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
    # 2.0*(0.35 + 0.65*0.5)*1.0 - 0.1*(1.15 - 0.15*0.5) = 1.2425
    assert value == pytest.approx(1.2425)


def test_sandbox_math_prelude_helpers() -> None:
    assert safe_float("2.5") == pytest.approx(2.5)
    assert safe_float(None, 3.0) == pytest.approx(3.0)
    assert safe_float(float("nan"), 4.0) == pytest.approx(4.0)
    assert safe_float(float("inf"), 5.0) == pytest.approx(5.0)
    assert safe_float(True, 2.0) == pytest.approx(2.0)
    assert safe_float(None, float("nan")) == pytest.approx(0.0)
    assert safe_float("bad", 7.0) == pytest.approx(7.0)

    # Unordered bounds are sorted before clamping.
    assert clamp(5.0, 10.0, 0.0) == pytest.approx(5.0)
    assert clamp(15.0, 10.0, 0.0) == pytest.approx(10.0)
    assert clamp(float("inf"), -1.0, 2.0) == pytest.approx(2.0)
    assert clamp(float("-inf"), -1.0, 2.0) == pytest.approx(-1.0)
    assert clamp(None, 2.0, 5.0) == pytest.approx(2.0)

    assert num({"x": "2.5"}, "x") == pytest.approx(2.5)
    assert num({"x": float("nan")}, "x", 3.0) == pytest.approx(3.0)
    assert num(["not", "a", "mapping"], "x", 7.0) == pytest.approx(7.0)
    assert num("also-not-mapping", "x", 4.0) == pytest.approx(4.0)
    assert num({"x": True}, "x", 2.0) == pytest.approx(2.0)

    assert saturate(0.0) == pytest.approx(0.0)
    assert saturate(1.0, 1.0) == pytest.approx(0.5)
    assert saturate(-3.0) == pytest.approx(0.0)
    assert saturate(float("inf")) == pytest.approx(1.0)
    assert 0.0 <= saturate(1e9, 1.0) < 1.0

    assert signed_saturate(3.0, 1.0) == pytest.approx(0.75)
    assert signed_saturate(-3.0, 1.0) == pytest.approx(-0.75)
    assert signed_saturate(float("inf")) == pytest.approx(1.0)
    assert signed_saturate(float("-inf")) == pytest.approx(-1.0)
    assert signed_saturate(0.0) == pytest.approx(0.0)

    assert lerp(2.0, 10.0, 0.25) == pytest.approx(4.0)
    assert lerp(2.0, 10.0, 2.0) == pytest.approx(10.0)
    assert lerp(None, 10.0, 0.5) == pytest.approx(5.0)


@pytest.mark.parametrize(
    "source",
    [
        "import os\ndef modulate_observation(payload):\n    return {}\n",
        "import sys\ndef modulate_observation(payload):\n    return {}\n",
        "import subprocess\ndef modulate_observation(payload):\n    return {}\n",
        "def modulate_observation(payload):\n    return open('/etc/passwd').read()\n",
        "def modulate_observation(payload):\n    return eval('1+1')\n",
        "def modulate_observation(payload):\n    return exec('1+1')\n",
        "def modulate_observation(payload):\n    return __import__('os')\n",
        "def modulate_observation(payload):\n    return payload._runtime.store\n",
        "def modulate_observation(payload):\n    return payload.timeline.store\n",
        "def modulate_observation(payload):\n    return getattr(payload, 'secret')\n",
        "def modulate_observation(payload):\n    import arena.engine\n    return {}\n",
        "@staticmethod\ndef modulate_observation(payload):\n    return {}\n",
    ],
)
def test_sandbox_rejects_unsafe_sources(source: str) -> None:
    validator = SandboxValidator()
    assert not validator.validate(source).ok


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
    assert time.perf_counter() - started < 1.0


def test_runner_requires_expected_function() -> None:
    with pytest.raises(SandboxViolation, match="modulate_observation"):
        SandboxedSlotRunner({"likelihood_modulator.py": "def wrong(payload):\n    return {}\n"})


def test_restricted_import_cannot_be_bypassed() -> None:
    # Even if a future gate missed an import statement, the sandboxed namespace
    # rejects roots outside the allow-list.
    runner = SandboxedSlotRunner(
        {"likelihood_modulator.py": "def modulate_observation(payload):\n    return {}\n"},
        expected_functions={"likelihood_modulator.py": "modulate_observation"},
    )
    assert runner.functions() == ("modulate_observation",)


def test_validate_runtime_catches_nameerror_and_contract_violations() -> None:
    validator = SandboxValidator()
    for slot_name, source in GEN0_SLOTS.items():
        if slot_name.endswith(".py"):
            res = validator.validate_runtime(slot_name, source)
            assert res.ok, f"{slot_name} failed runtime validation: {res.errors}"

    broken_policy = """def appraise_frontier(payload):
    scores = {}
    for cand in list(payload.get("actions") or []):
        aid = cand.get("action_id")
        all_better_or_equal = True
        if all_better__or_equal:
            scores[aid] = 1.0
    return {"priority_scores": scores, "credal_conservatism": 1.0}
"""
    # Static validation alone misses NameError...
    assert validator.validate(broken_policy, required_functions=("appraise_frontier",)).ok
    # ...runtime validation catches it immediately!
    rt = validator.validate_runtime("frontier_policy.py", broken_policy)
    assert not rt.ok
    assert any("NameError" in err for err in rt.errors)

    # Out-of-range credal_conservatism is rejected at runtime validation.
    bad_conservatism = """def appraise_frontier(payload):
    return {"credal_conservatism": 2.5, "priority_scores": {}}
"""
    rt_bad_gamma = validator.validate_runtime("frontier_policy.py", bad_conservatism)
    assert not rt_bad_gamma.ok

    # Non-finite leaf score is rejected.
    nan_leaf = """def score_nonterminal_leaf(payload):
    return float("nan")
"""
    rt_nan = validator.validate_runtime("leaf_evaluator.py", nan_leaf)
    assert not rt_nan.ok

    # Non-dict modulator return is rejected.
    bad_mod = """def modulate_observation(payload):
    return 1.0
"""
    rt_mod = validator.validate_runtime("likelihood_modulator.py", bad_mod)
    assert not rt_mod.ok

    # Single-leading-underscore local helper functions are allowed, while dunders stay blocked.
    helper_mod = """def _clamp(val, lo, hi):
    return max(lo, min(hi, float(val)))

def modulate_observation(payload):
    return {"evidence_sharpness": _clamp(1.2, 0.0, 4.0), "strategic_bias": 1.0, "noise_blend": 0.0}
"""
    assert validator.validate_runtime("likelihood_modulator.py", helper_mod).ok

    dunder_mod = """def __secret():
    return 1.0

def modulate_observation(payload):
    return {"evidence_sharpness": __secret()}
"""
    assert not validator.validate(dunder_mod, required_functions=("modulate_observation",)).ok


def test_validate_runtime_rejects_unknown_keys_out_of_bounds_and_missing_continuation() -> None:
    validator = SandboxValidator()

    unknown_modulator_key = """def modulate_observation(payload):
    return {"evidence_sharpness": 1.0, "sharpness": 2.0}
"""
    rt = validator.validate_runtime("likelihood_modulator.py", unknown_modulator_key)
    assert not rt.ok
    assert any("unknown return key" in err and "sharpness" in err for err in rt.errors)

    unknown_frontier_key = """def appraise_frontier(payload):
    return {"scores": {"a": 1.0}}
"""
    rt = validator.validate_runtime("frontier_policy.py", unknown_frontier_key)
    assert not rt.ok
    assert any("unknown return key" in err and "scores" in err for err in rt.errors)

    out_of_bounds = """def modulate_observation(payload):
    return {"strategic_bias": 0.1}
"""
    rt = validator.validate_runtime("likelihood_modulator.py", out_of_bounds)
    assert not rt.ok
    assert any("strategic_bias" in err for err in rt.errors)

    out_of_bounds_decay = """def modulate_observation(payload):
    return {"mixture_decay": 0.75}
"""
    rt = validator.validate_runtime("likelihood_modulator.py", out_of_bounds_decay)
    assert not rt.ok
    assert any("mixture_decay" in err for err in rt.errors)

    bad_multiplier = """def modulate_observation(payload):
    return {"label_multipliers": {"evil": 20.0}}
"""
    rt = validator.validate_runtime("likelihood_modulator.py", bad_multiplier)
    assert not rt.ok
    assert any("label_multipliers" in err for err in rt.errors)

    missing_continuation = """def appraise_frontier(payload):
    return {"pareto_axes": ["signal", "safety"]}
"""
    rt = validator.validate_runtime("frontier_policy.py", missing_continuation)
    assert not rt.ok
    assert any("continuation" in err for err in rt.errors)

    bad_axes_type = """def appraise_frontier(payload):
    return {"pareto_axes": "signal"}
"""
    rt = validator.validate_runtime("frontier_policy.py", bad_axes_type)
    assert not rt.ok
    assert any("pareto_axes" in err for err in rt.errors)

    bad_priority = """def appraise_frontier(payload):
    return {"priority_scores": {"a": True}}
"""
    rt = validator.validate_runtime("frontier_policy.py", bad_priority)
    assert not rt.ok
    assert any("priority_scores" in err for err in rt.errors)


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

    assert close(
        actor_share,
        actor_count / actor_total if actor_total > 0 else 0.0,
    )
    assert payload["is_novel_for_actor"] == (actor_count == 0)
    assert payload["is_repeat_actor"] == (
        last_actor is not None and last_actor == payload["action"]
    )
    assert payload["is_repeat_table"] == (
        last_table is not None and last_table == payload["action"]
    )
    assert close(
        payload["actor_reliability"],
        actor_total / (actor_total + 3.0),
    )
    table_total = (
        payload["table_action_count"] / table_share if table_share > 0 else 0.0
    )
    assert close(
        payload["table_reliability"],
        table_total / (table_total + 6.0),
    )
    expected_surprise = (
        (1.0 / max(1, choice_count)) - table_share if table_total > 0 else 0.0
    )
    assert abs(payload["table_surprise"] - expected_surprise) < 1e-6
    expected_excess = (
        actor_share - table_share
        if actor_total > 0 and table_total > 0
        else 0.0
    )
    assert abs(payload["consensus_excess"] - expected_excess) < 1e-6
    freedom_n = max(0, choice_count - 1)
    assert close(payload["choice_freedom"], freedom_n / (freedom_n + 3.0))
    assert payload["is_actor_pinned"] == (
        max(payload["actor_prior"].values()) >= 1.0 - 1e-9
    )
    labels = payload["labels"]
    values = [payload["label_likelihoods"][label] for label in labels]
    assert close(payload["likelihood_spread"], max(values) - min(values))
    total = sum(values)
    uniform = 1.0 / len(values)
    tv = 0.5 * sum(abs(value / total - uniform) for value in values)
    assert close(
        payload["likelihood_tv_from_uniform"],
        min(1.0, max(0.0, tv)),
    )
    return {"evidence_sharpness": 1.0}
"""
    result = validator.validate_runtime(
        "likelihood_modulator.py", identity_modulator
    )
    assert result.ok, result.errors
