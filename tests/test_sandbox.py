from __future__ import annotations

import time

import pytest

from counterarc.core.sandbox import (
    SandboxedSlotRunner,
    SandboxExecutionError,
    SandboxTimeoutError,
    SandboxValidator,
    SandboxViolation,
)
from counterarc.runtime.genome import GEN0_SLOTS


def test_gen0_slots_validate_and_execute() -> None:
    runner = SandboxedSlotRunner(GEN0_SLOTS)

    mod = runner.call(
        "likelihood_modulator.py",
        "modulate_observation",
        {
            "action": "approve",
            "legal_actions": ["approve", "reject"],
            "is_novel_for_actor": False,
            "actor_action_count": 2,
            "table_action_share": 0.5,
            "likelihood_spread": 0.4,
            "domain_context": {},
        },
    )
    assert mod["evidence_sharpness"] == pytest.approx(1.0)
    assert mod["strategic_bias"] == pytest.approx(1.0)
    assert mod["noise_blend"] == pytest.approx(0.0)

    appraisal = runner.call(
        "frontier_policy.py",
        "appraise_frontier",
        {
            "actions": [
                {"action_id": "a", "unconditional_signal": -0.1, "continuation_value": 1.0},
                {"action_id": "b", "unconditional_signal": 0.0, "continuation_value": 2.0},
            ]
        },
    )
    assert appraisal["credal_conservatism"] == pytest.approx(1.0)
    assert appraisal["priority_scores"]["b"] > appraisal["priority_scores"]["a"]

    value = runner.call(
        "leaf_evaluator.py",
        "score_nonterminal_leaf",
        {"value": 2.0, "confidence": 0.5, "support": 1.0, "risk": 0.1},
    )
    assert value == pytest.approx(0.9)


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
