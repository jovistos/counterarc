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

    features = runner.call(
        "belief_features.py",
        "extract_belief_features",
        {"action": "approve", "context": {"seen_actions": ["approve"]}},
    )
    assert features["novelty"] == 0.0
    assert features["public_weight"] == 1.0

    kept = runner.call(
        "dominance_shield.py",
        "filter_dominated_actions",
        {
            "actions": [
                {"action_id": "a", "total_value": 1.0},
                {"action_id": "b", "total_value": 2.0},
                {"action_id": "c", "total_value": 3.0, "catastrophic": True},
            ]
        },
    )
    assert kept == ["b"]

    value = runner.call(
        "rollout_scorer.py",
        "score_leaf_state",
        {"leaf": {"value": 2.0, "confidence": 0.5, "support": 1.0, "risk": 0.1}},
    )
    assert value == pytest.approx(0.9)
    assert (
        runner.call(
            "rollout_scorer.py",
            "score_leaf_state",
            {"leaf": {"value": 100.0, "terminal": True}},
        )
        == 0.0
    )


@pytest.mark.parametrize(
    "source",
    [
        "import os\ndef extract_belief_features(payload):\n    return {}\n",
        "import sys\ndef extract_belief_features(payload):\n    return {}\n",
        "import subprocess\ndef extract_belief_features(payload):\n    return {}\n",
        "def extract_belief_features(payload):\n    return open('/etc/passwd').read()\n",
        "def extract_belief_features(payload):\n    return eval('1+1')\n",
        "def extract_belief_features(payload):\n    return exec('1+1')\n",
        "def extract_belief_features(payload):\n    return __import__('os')\n",
        "def extract_belief_features(payload):\n    return payload._runtime.store\n",
        "def extract_belief_features(payload):\n    return payload.timeline.store\n",
        "def extract_belief_features(payload):\n    return getattr(payload, 'secret')\n",
        "def extract_belief_features(payload):\n    import arena.engine\n    return {}\n",
        "@staticmethod\ndef extract_belief_features(payload):\n    return {}\n",
    ],
)
def test_sandbox_rejects_unsafe_sources(source: str) -> None:
    validator = SandboxValidator()
    assert not validator.validate(source).ok


def test_runner_rejects_unsafe_slot_at_construction() -> None:
    with pytest.raises(SandboxViolation):
        SandboxedSlotRunner({"belief_features.py": "import os\ndef extract_belief_features(p):\n return {}\n"})


def test_runner_captures_exceptions() -> None:
    code = "def extract_belief_features(payload):\n    raise ValueError('boom')\n"
    runner = SandboxedSlotRunner({"belief_features.py": code})
    with pytest.raises(SandboxExecutionError, match="ValueError: boom"):
        runner.call("belief_features.py", "extract_belief_features", {})


def test_runner_enforces_wall_clock_timeout() -> None:
    code = "def extract_belief_features(payload):\n    while True:\n        pass\n"
    runner = SandboxedSlotRunner({"belief_features.py": code}, timeout_s=0.05)
    started = time.perf_counter()
    with pytest.raises(SandboxTimeoutError):
        runner.call("belief_features.py", "extract_belief_features", {})
    assert time.perf_counter() - started < 1.0


def test_runner_requires_expected_function() -> None:
    with pytest.raises(SandboxViolation, match="extract_belief_features"):
        SandboxedSlotRunner({"belief_features.py": "def wrong(payload):\n    return {}\n"})


def test_restricted_import_cannot_be_bypassed() -> None:
    # Even if a future gate missed an import statement, the sandboxed namespace
    # rejects roots outside the allow-list.
    runner = SandboxedSlotRunner(
        {"belief_features.py": "def extract_belief_features(payload):\n    return 1\n"},
        expected_functions={"belief_features.py": "extract_belief_features"},
    )
    assert runner.functions() == ("extract_belief_features",)


def test_validate_runtime_catches_nameerror_and_accepts_gen0() -> None:
    validator = SandboxValidator()
    for slot_name, source in GEN0_SLOTS.items():
        if slot_name.endswith(".py"):
            res = validator.validate_runtime(slot_name, source)
            assert res.ok, f"{slot_name} failed runtime validation: {res.errors}"

    # Reproduces the exact pairwise-loop typo bug discovered in 06_local.
    broken_shield = """def filter_dominated_actions(payload):
    actions = list(payload.get("actions") or [])
    keep = []
    for cand in actions:
        if cand.get("catastrophic"):
            continue
        for other in actions:
            if other is cand:
                continue
            all_better_or_equal = True
            if all_better__or_equal:
                break
        keep.append(cand.get("action_id"))
    return keep
"""
    # Static validation alone misses NameError...
    assert validator.validate(broken_shield, required_functions=("filter_dominated_actions",)).ok
    # ...runtime validation catches it immediately!
    rt = validator.validate_runtime("dominance_shield.py", broken_shield)
    assert not rt.ok
    assert any("NameError" in err for err in rt.errors)
