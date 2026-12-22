"""AST validation and bounded execution for evolvable genome slots.

Evolved Python slots are untrusted text. They are never imported as modules:
each slot is parsed, checked against a strict allow-list of imports and
builtins, then executed in a namespace with a restricted ``__builtins__`` map.
Calls have a wall-clock budget; on the main thread this uses a POSIX interval
timer, and in worker threads it falls back to an isolated child process that is
terminated on timeout.
"""

from __future__ import annotations

import ast
import builtins
import math
import multiprocessing
import numbers
import signal
import threading
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from types import FrameType
from typing import Any


class SandboxViolation(ValueError):
    """Raised when slot source fails static safety validation."""


class SandboxExecutionError(RuntimeError):
    """Raised when a validated slot function raises or returns unusable data."""


class SandboxTimeoutError(SandboxExecutionError):
    """Raised when a slot function exceeds its wall-clock budget."""


ALLOWED_MODULES: frozenset[str] = frozenset(
    {
        "collections",
        "functools",
        "itertools",
        "json",
        "math",
        "numpy",
        "re",
        "statistics",
        "typing",
    }
)

BANNED_NAMES: frozenset[str] = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "exit",
        "getattr",
        "globals",
        "help",
        "input",
        "locals",
        "memoryview",
        "open",
        "quit",
        "setattr",
        "vars",
    }
)

DEFAULT_EXPECTED_FUNCTIONS: Mapping[str, str] = {
    "likelihood_modulator.py": "modulate_observation",
    "leaf_evaluator.py": "score_nonterminal_leaf",
    "frontier_policy.py": "appraise_frontier",
}

_SAFE_BUILTIN_NAMES: tuple[str, ...] = (
    "abs",
    "all",
    "any",
    "bool",
    "bytes",
    "callable",
    "chr",
    "complex",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "format",
    "frozenset",
    "hash",
    "hex",
    "id",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "object",
    "oct",
    "ord",
    "pow",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
    "AssertionError",
    "Exception",
    "IndexError",
    "KeyError",
    "LookupError",
    "NotImplementedError",
    "RuntimeError",
    "StopIteration",
    "TypeError",
    "ValueError",
    "ZeroDivisionError",
)


def _restricted_import(
    name: str,
    globals_: Mapping[str, Any] | None = None,
    locals_: Mapping[str, Any] | None = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> Any:
    if level != 0:
        raise ImportError("Relative imports are not allowed in sandboxed slots.")
    root = str(name).split(".", 1)[0]
    if root not in ALLOWED_MODULES:
        raise ImportError(f"Import of module {name!r} is not allowed in sandboxed slots.")
    return builtins.__import__(name, globals_, locals_, fromlist, level)  # type: ignore[arg-type]


def safe_float(value: Any, default: Any = 0.0) -> float:
    """Sanitizes a value to a finite float, falling back to a sanitized default."""
    fallback = 0.0
    if not isinstance(default, bool) and default is not None:
        try:
            candidate = float(default)
        except (TypeError, ValueError):
            candidate = 0.0
        if math.isfinite(candidate):
            fallback = candidate
    if isinstance(value, bool) or value is None:
        return fallback
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return fallback
    if not math.isfinite(converted):
        return fallback
    return converted


def clamp(value: Any, lo: Any, hi: Any) -> float:
    """Orders sanitized bounds and clamps ``value`` into the closed interval.

    ``+inf`` maps to the ordered upper bound and ``-inf`` to the lower bound
    before unusable values fall back to the lower bound.
    """
    lo_f, hi_f = sorted((safe_float(lo, 0.0), safe_float(hi, 0.0)))
    if isinstance(value, bool) or value is None:
        return lo_f
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return lo_f
    if math.isnan(converted):
        return lo_f
    if math.isinf(converted):
        return hi_f if converted > 0.0 else lo_f
    return max(lo_f, min(hi_f, converted))


def num(mapping: Any, key: Any, default: Any = 0.0) -> float:
    """Reads one finite float from a mapping with a sanitized default."""
    fallback = safe_float(default, 0.0)
    if not isinstance(mapping, Mapping):
        return fallback
    return safe_float(mapping.get(key, default), default)


def saturate(value: Any, scale: Any = 1.0) -> float:
    """Non-negative saturating transform ``v / (v + s)`` in ``[0.0, 1.0)``."""
    s = max(1e-9, safe_float(scale, 1.0))
    if isinstance(value, bool) or value is None:
        return 0.0
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(converted):
        return 0.0
    if math.isinf(converted):
        return 1.0 if converted > 0.0 else 0.0
    v = max(0.0, converted)
    return min(v / (v + s), math.nextafter(1.0, 0.0))


def signed_saturate(value: Any, scale: Any = 1.0) -> float:
    """Odd saturating transform ``v / (|v| + s)`` in ``(-1.0, 1.0)``."""
    s = max(1e-9, safe_float(scale, 1.0))
    if isinstance(value, bool) or value is None:
        return 0.0
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(converted):
        return 0.0
    if math.isinf(converted):
        return 1.0 if converted > 0.0 else -1.0
    result = converted / (abs(converted) + s)
    if result > 0.0:
        return min(result, math.nextafter(1.0, 0.0))
    if result < 0.0:
        return max(result, math.nextafter(-1.0, 0.0))
    return result


def lerp(low: Any, high: Any, weight: Any) -> float:
    """Linearly interpolates between sanitized endpoints by a clamped weight."""
    lo_f = safe_float(low, 0.0)
    hi_f = safe_float(high, 0.0)
    return lo_f + clamp(weight, 0.0, 1.0) * (hi_f - lo_f)


_MATH_PRELUDE: Mapping[str, Any] = {
    "safe_float": safe_float,
    "clamp": clamp,
    "num": num,
    "saturate": saturate,
    "signed_saturate": signed_saturate,
    "lerp": lerp,
}


def _safe_builtins() -> dict[str, Any]:
    result = {
        name: getattr(builtins, name)
        for name in _SAFE_BUILTIN_NAMES
        if hasattr(builtins, name)
    }
    result["__import__"] = _restricted_import
    result.update(_MATH_PRELUDE)
    return result


@dataclass(frozen=True)
class SandboxValidation:
    ok: bool
    errors: tuple[str, ...] = ()
    functions: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return self.ok


def _bounded_number_error(
    slot_name: str,
    key: str,
    value: Any,
    *,
    lo: float | None = None,
    hi: float | None = None,
) -> str | None:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return f"{slot_name}: {key} must be a finite float, got {value!r}"
    converted = float(value)
    if not math.isfinite(converted):
        return f"{slot_name}: {key} must be a finite float, got {value!r}"
    if lo is not None and converted < lo:
        return f"{slot_name}: {key} must be >= {lo}, got {value!r}"
    if hi is not None and converted > hi:
        return f"{slot_name}: {key} must be <= {hi}, got {value!r}"
    return None


def _unknown_return_key_error(
    slot_name: str, mapping: Mapping[Any, Any], allowed: Collection[str]
) -> str | None:
    allowed_set = set(allowed)
    unknown = [
        repr(key)
        for key in mapping
        if not isinstance(key, str) or key not in allowed_set
    ]
    if not unknown:
        return None
    return (
        f"{slot_name}: unknown return key(s) {', '.join(sorted(unknown))}; "
        f"allowed keys: {', '.join(sorted(allowed_set))}"
    )


class SandboxValidator:
    """Static validator for evolved pure-function Python slots."""

    def __init__(
        self,
        *,
        allowed_modules: frozenset[str] = ALLOWED_MODULES,
        banned_names: frozenset[str] = BANNED_NAMES,
    ) -> None:
        self.allowed_modules = allowed_modules
        self.banned_names = banned_names

    def validate(
        self,
        code: str,
        *,
        required_functions: Sequence[str] = (),
    ) -> SandboxValidation:
        if not isinstance(code, str) or not code.strip():
            return SandboxValidation(ok=False, errors=("slot source must be a non-empty string",))
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return SandboxValidation(ok=False, errors=(f"syntax error at line {exc.lineno}: {exc.msg}",))

        errors: list[str] = []
        functions: list[str] = []
        for node in ast.walk(tree):
            node_name = type(node).__name__
            if isinstance(node, (ast.AsyncFunctionDef, ast.AsyncFor, ast.Await, ast.AsyncWith)):
                errors.append(f"line {getattr(node, 'lineno', '?')}: async constructs are not allowed")
                continue
            if isinstance(node, ast.ClassDef):
                errors.append(f"line {node.lineno}: class definitions are not allowed")
                continue
            if isinstance(node, (ast.Global, ast.Nonlocal)):
                errors.append(f"line {node.lineno}: {node_name} statements are not allowed")
                continue
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root not in self.allowed_modules:
                        errors.append(f"line {node.lineno}: import of {alias.name!r} is not allowed")
                continue
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    errors.append(f"line {node.lineno}: relative imports are not allowed")
                    continue
                module = node.module or ""
                root = module.split(".", 1)[0]
                if root not in self.allowed_modules:
                    errors.append(f"line {node.lineno}: import from {module!r} is not allowed")
                continue
            if isinstance(node, ast.Name):
                if node.id in self.banned_names or node.id.startswith("__"):
                    errors.append(f"line {node.lineno}: use of name {node.id!r} is not allowed")
                continue
            if isinstance(node, ast.Attribute):
                if node.attr.startswith("_") or node.attr in {"store"}:
                    errors.append(
                        f"line {node.lineno}: private attribute {node.attr!r} is not accessible"
                    )
                continue
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in self.banned_names:
                    errors.append(f"line {node.lineno}: call to {node.func.id!r} is not allowed")
                continue
            if isinstance(node, ast.FunctionDef):
                if node.decorator_list:
                    errors.append(f"line {node.lineno}: function decorators are not allowed")
                functions.append(node.name)

        for required in required_functions:
            if required not in functions:
                errors.append(f"required function {required!r} is missing")
        for function_name in functions:
            if function_name.startswith("__"):
                errors.append(f"dunder function {function_name!r} is not allowed")
        return SandboxValidation(
            ok=not errors,
            errors=tuple(errors),
            functions=tuple(functions),
        )

    def validate_or_raise(
        self,
        code: str,
        *,
        required_functions: Sequence[str] = (),
    ) -> SandboxValidation:
        result = self.validate(code, required_functions=required_functions)
        if not result.ok:
            raise SandboxViolation("; ".join(result.errors))
        return result

    def validate_runtime(
        self,
        slot_name: str,
        code: str,
        *,
        timeout_s: float = 0.25,
    ) -> SandboxValidation:
        """Run static validation plus property-based contract smoke checks.

        Catches NameError/KeyError/type/range bugs before an evolved slot enters
        the archive or triggers silent runtime fallbacks during evaluation.
        """
        required = DEFAULT_EXPECTED_FUNCTIONS.get(slot_name)
        validation = self.validate(
            code, required_functions=(required,) if required else ()
        )
        if not validation.ok or required is None:
            return validation

        try:
            runner = SandboxedSlotRunner(
                {slot_name: code},
                expected_functions={slot_name: required},
                timeout_s=timeout_s,
                validator=self,
            )
            if slot_name == "likelihood_modulator.py":
                samples = (
                    {
                        "action": "raise",
                        "actor_id": "p0",
                        "observer_id": "p1",
                        "space_kind": "focal",
                        "is_self_actor": False,
                        "choice_count": 3,
                        "actor_action_count": 0,
                        "actor_total_actions": 0,
                        "actor_action_share": 0.0,
                        "is_novel_for_actor": True,
                        "table_action_count": 0,
                        "table_action_share": 0.0,
                        "last_actor_action": None,
                        "last_table_action": None,
                        "likelihood_spread": 0.40,
                        "likelihood_tv_from_uniform": 0.20,
                        "labels": ["good", "evil"],
                        "label_likelihoods": {"good": 0.70, "evil": 0.30},
                        "actor_prior": {"good": 0.5, "evil": 0.5},
                        "actor_reliability": 0.0,
                        "table_reliability": 0.0,
                        "is_repeat_actor": False,
                        "is_repeat_table": False,
                        "table_surprise": 0.0,
                        "consensus_excess": 0.0,
                        "choice_freedom": 0.4,
                        "space_entropy": 0.85,
                        "is_actor_pinned": False,
                        "domain_context": {"round": 0},
                    },
                    {
                        "action": "call",
                        "actor_id": "p0",
                        "observer_id": "p1",
                        "space_kind": "public",
                        "is_self_actor": False,
                        "choice_count": 3,
                        "actor_action_count": 4,
                        "actor_total_actions": 5,
                        "actor_action_share": 0.8,
                        "is_novel_for_actor": False,
                        "table_action_count": 6,
                        "table_action_share": 0.75,
                        "last_actor_action": "call",
                        "last_table_action": "raise",
                        "likelihood_spread": 0.04,
                        "likelihood_tv_from_uniform": 0.02,
                        "labels": ["good", "evil"],
                        "label_likelihoods": {"good": 0.52, "evil": 0.48},
                        "actor_prior": {"good": 0.6, "evil": 0.4},
                        "actor_reliability": 0.625,
                        "table_reliability": 0.5714285714285714,
                        "is_repeat_actor": True,
                        "is_repeat_table": False,
                        "table_surprise": -0.4166666666666667,
                        "consensus_excess": 0.05,
                        "choice_freedom": 0.4,
                        "space_entropy": 0.62,
                        "is_actor_pinned": False,
                        "domain_context": {"round": 1},
                    },
                    {
                        "action": "approve",
                        "actor_id": "p0",
                        "observer_id": "p0",
                        "space_kind": "focal",
                        "is_self_actor": True,
                        "choice_count": 2,
                        "actor_action_count": 1,
                        "actor_total_actions": 2,
                        "actor_action_share": 0.5,
                        "is_novel_for_actor": False,
                        "table_action_count": 3,
                        "table_action_share": 0.6,
                        "last_actor_action": "reject",
                        "last_table_action": "approve",
                        "likelihood_spread": 0.70,
                        "likelihood_tv_from_uniform": 0.35,
                        "labels": ["good", "evil"],
                        "label_likelihoods": {"good": 0.85, "evil": 0.15},
                        "actor_prior": {"good": 1.0, "evil": 0.0},
                        "actor_reliability": 0.4,
                        "table_reliability": 0.45454545454545453,
                        "is_repeat_actor": False,
                        "is_repeat_table": True,
                        "table_surprise": -0.1,
                        "consensus_excess": -0.1,
                        "choice_freedom": 0.25,
                        "space_entropy": 0.0,
                        "is_actor_pinned": True,
                        "domain_context": {"round": 3, "quest": 2},
                    },
                    {
                        "action": "propose:0,1",
                        "actor_id": "p2",
                        "observer_id": "group:allies",
                        "space_kind": "group",
                        "is_self_actor": False,
                        "choice_count": 6,
                        "actor_action_count": 0,
                        "actor_total_actions": 2,
                        "actor_action_share": 0.0,
                        "is_novel_for_actor": True,
                        "table_action_count": 0,
                        "table_action_share": 0.0,
                        "last_actor_action": "approve",
                        "last_table_action": "approve",
                        "likelihood_spread": 0.20,
                        "likelihood_tv_from_uniform": 0.13333333333333333,
                        "labels": ["good", "evil", "neutral"],
                        "label_likelihoods": {"good": 0.4, "evil": 0.4, "neutral": 0.2},
                        "actor_prior": {"good": 0.3, "evil": 0.2, "neutral": 0.5},
                        "actor_reliability": 0.4,
                        "table_reliability": 0.0,
                        "is_repeat_actor": False,
                        "is_repeat_table": False,
                        "table_surprise": 0.0,
                        "consensus_excess": 0.0,
                        "choice_freedom": 0.625,
                        "space_entropy": 0.93,
                        "is_actor_pinned": False,
                        "domain_context": {"round": 2},
                    },
                )
                likelihood_keys = {
                    "evidence_sharpness",
                    "strategic_bias",
                    "noise_blend",
                    "mixture_decay",
                    "label_multipliers",
                }
                likelihood_bounds = (
                    ("evidence_sharpness", 0.0, 4.0),
                    ("strategic_bias", 0.25, 4.0),
                    ("noise_blend", 0.0, 0.95),
                    ("mixture_decay", 0.0, 0.50),
                )
                for sample in samples:
                    out = runner.call(slot_name, required, sample, timeout_s=timeout_s)
                    if not isinstance(out, Mapping):
                        return SandboxValidation(
                            ok=False,
                            errors=(
                                f"{slot_name}: expected dict return, got {type(out).__name__}",
                            ),
                            functions=validation.functions,
                        )
                    unknown_error = _unknown_return_key_error(
                        slot_name, out, likelihood_keys
                    )
                    if unknown_error is not None:
                        return SandboxValidation(
                            ok=False,
                            errors=(unknown_error,),
                            functions=validation.functions,
                        )
                    for key, lo, hi in likelihood_bounds:
                        if key not in out:
                            continue
                        bound_error = _bounded_number_error(
                            slot_name, key, out[key], lo=lo, hi=hi
                        )
                        if bound_error is not None:
                            return SandboxValidation(
                                ok=False,
                                errors=(bound_error,),
                                functions=validation.functions,
                            )
                    if "label_multipliers" in out:
                        multipliers = out["label_multipliers"]
                        if not isinstance(multipliers, Mapping):
                            return SandboxValidation(
                                ok=False,
                                errors=(
                                    f"{slot_name}: label_multipliers must be a mapping of str -> finite float in [0.10, 10.0], got {type(multipliers).__name__}",
                                ),
                                functions=validation.functions,
                            )
                        for label, multiplier in multipliers.items():
                            if not isinstance(label, str):
                                return SandboxValidation(
                                    ok=False,
                                    errors=(
                                        f"{slot_name}: label_multipliers keys must be str, got {label!r}",
                                    ),
                                    functions=validation.functions,
                                )
                            bound_error = _bounded_number_error(
                                slot_name,
                                f"label_multipliers[{label!r}]",
                                multiplier,
                                lo=0.10,
                                hi=10.0,
                            )
                            if bound_error is not None:
                                return SandboxValidation(
                                    ok=False,
                                    errors=(bound_error,),
                                    functions=validation.functions,
                                )
            elif slot_name == "leaf_evaluator.py":
                for sample_leaf in (
                    {
                        "value": 0.85,
                        "confidence": 0.9,
                        "support": 1.0,
                        "support_weight": 1.0,
                        "risk": 0.1,
                        "outcome": "continue",
                        "branch_probability": 0.6,
                        "action_id": "call",
                        "focal_id": "p0",
                        "domain_features": {"round": 1},
                    },
                    {
                        "value": 0.4,
                        "confidence": 0.35,
                        "support": 0.5,
                        "support_weight": 0.6667,
                        "risk": 0.75,
                        "outcome": "contested",
                        "branch_probability": 0.4,
                        "action_id": "raise",
                        "focal_id": "p0",
                        "domain_features": {},
                    },
                    {
                        "value": 0.0,
                        "confidence": 0.5,
                        "support": 1.0,
                        "support_weight": 1.0,
                        "risk": 0.0,
                        "outcome": "neutral",
                        "branch_probability": 1.0,
                        "action_id": "check",
                        "focal_id": "p0",
                        "domain_features": {},
                    },
                ):
                    out = runner.call(slot_name, required, sample_leaf, timeout_s=timeout_s)
                    if isinstance(out, bool) or not isinstance(out, (int, float)):
                        return SandboxValidation(
                            ok=False,
                            errors=(
                                f"{slot_name}: expected float return, got {type(out).__name__}",
                            ),
                            functions=validation.functions,
                        )
                    if not math.isfinite(float(out)):
                        return SandboxValidation(
                            ok=False,
                            errors=(
                                f"{slot_name}: returned non-finite value {out!r}",
                            ),
                            functions=validation.functions,
                        )
            elif slot_name == "frontier_policy.py":
                sample_frontier = {
                    "actions": [
                        {
                            "action_id": "act_strong",
                            "unconditional_signal": -0.05,
                            "signal_lower": -0.10,
                            "signal_upper": 0.0,
                            "signal_width": 0.10,
                            "public_exposure": 0.05,
                            "ally_bonus": 0.02,
                            "commitment_breaches": 0,
                            "continuation_value": 0.75,
                            "continuation_lower": 0.65,
                            "continuation_upper": 0.85,
                            "continuation_width": 0.20,
                            "credal_width": 0.30,
                            "safety_value": -0.10,
                            "total_value": 0.70,
                            "expected_risk": 0.10,
                            "expected_confidence": 0.90,
                            "terminal_transition": False,
                            "domain_features": {"round": 1},
                        },
                        {
                            "action_id": "act_mid",
                            "unconditional_signal": -0.02,
                            "signal_lower": -0.04,
                            "signal_upper": 0.0,
                            "signal_width": 0.04,
                            "public_exposure": 0.02,
                            "ally_bonus": 0.0,
                            "commitment_breaches": 0,
                            "continuation_value": 0.50,
                            "continuation_lower": 0.40,
                            "continuation_upper": 0.60,
                            "continuation_width": 0.20,
                            "credal_width": 0.24,
                            "safety_value": -0.20,
                            "total_value": 0.48,
                            "expected_risk": 0.20,
                            "expected_confidence": 0.80,
                            "terminal_transition": False,
                            "domain_features": {"round": 1},
                        },
                        {
                            "action_id": "act_risky",
                            "unconditional_signal": -0.35,
                            "signal_lower": -0.50,
                            "signal_upper": -0.20,
                            "signal_width": 0.30,
                            "public_exposure": 0.35,
                            "ally_bonus": 0.0,
                            "commitment_breaches": 1,
                            "continuation_value": 0.20,
                            "continuation_lower": 0.05,
                            "continuation_upper": 0.35,
                            "continuation_width": 0.30,
                            "credal_width": 0.60,
                            "safety_value": -1.70,
                            "total_value": -0.15,
                            "expected_risk": 0.70,
                            "expected_confidence": 0.50,
                            "terminal_transition": True,
                            "domain_features": {"round": 1},
                        },
                    ],
                    "focal_id": "p0",
                    "focal_entropy": 0.45,
                    "public_entropy": 0.75,
                }
                out = runner.call(slot_name, required, sample_frontier, timeout_s=timeout_s)
                if not isinstance(out, Mapping):
                    return SandboxValidation(
                        ok=False,
                        errors=(
                            f"{slot_name}: expected dict return, got {type(out).__name__}",
                        ),
                        functions=validation.functions,
                    )
                frontier_keys = {
                    "credal_conservatism",
                    "dominance_epsilon",
                    "pareto_axes",
                    "terminal_safety_penalty",
                    "protect_top_priority",
                    "priority_scores",
                    "soft_veto_ids",
                }
                unknown_error = _unknown_return_key_error(slot_name, out, frontier_keys)
                if unknown_error is not None:
                    return SandboxValidation(
                        ok=False,
                        errors=(unknown_error,),
                        functions=validation.functions,
                    )
                for key, lo, hi in (
                    ("credal_conservatism", 0.0, 1.0),
                    ("dominance_epsilon", 0.0, 10.0),
                    ("terminal_safety_penalty", 0.0, 2.0),
                ):
                    if key not in out:
                        continue
                    bound_error = _bounded_number_error(
                        slot_name, key, out[key], lo=lo, hi=hi
                    )
                    if bound_error is not None:
                        return SandboxValidation(
                            ok=False,
                            errors=(bound_error,),
                            functions=validation.functions,
                        )
                if "pareto_axes" in out:
                    axes = out["pareto_axes"]
                    if (
                        not isinstance(axes, Collection)
                        or isinstance(axes, (str, bytes))
                    ):
                        return SandboxValidation(
                            ok=False,
                            errors=(
                                f"{slot_name}: pareto_axes must be a non-empty collection of str subset of signal/continuation/safety, got {axes!r}",
                            ),
                            functions=validation.functions,
                        )
                    axis_values = list(axes)
                    if not axis_values:
                        return SandboxValidation(
                            ok=False,
                            errors=(
                                f"{slot_name}: pareto_axes must be non-empty and include 'continuation', got {axes!r}",
                            ),
                            functions=validation.functions,
                        )
                    if not all(isinstance(item, str) for item in axis_values):
                        return SandboxValidation(
                            ok=False,
                            errors=(
                                f"{slot_name}: pareto_axes items must be str, got {axes!r}",
                            ),
                            functions=validation.functions,
                        )
                    if any(
                        item not in {"signal", "continuation", "safety"}
                        for item in axis_values
                    ):
                        return SandboxValidation(
                            ok=False,
                            errors=(
                                f"{slot_name}: pareto_axes must be subset of signal/continuation/safety, got {axes!r}",
                            ),
                            functions=validation.functions,
                        )
                    if "continuation" not in axis_values:
                        return SandboxValidation(
                            ok=False,
                            errors=(
                                f"{slot_name}: pareto_axes must include 'continuation', got {axes!r}",
                            ),
                            functions=validation.functions,
                        )
                if "protect_top_priority" in out and not isinstance(
                    out["protect_top_priority"], bool
                ):
                    return SandboxValidation(
                        ok=False,
                        errors=(
                            f"{slot_name}: protect_top_priority must be bool, got {out['protect_top_priority']!r}",
                        ),
                        functions=validation.functions,
                    )
                if "priority_scores" in out:
                    scores = out["priority_scores"]
                    if not isinstance(scores, Mapping):
                        return SandboxValidation(
                            ok=False,
                            errors=(
                                f"{slot_name}: priority_scores must be a mapping, got {type(scores).__name__}",
                            ),
                            functions=validation.functions,
                        )
                    for k, v in scores.items():
                        if not isinstance(k, str):
                            return SandboxValidation(
                                ok=False,
                                errors=(
                                    f"{slot_name}: priority_scores keys must be str, got {k!r}",
                                ),
                                functions=validation.functions,
                            )
                        bound_error = _bounded_number_error(
                            slot_name, f"priority_scores[{k!r}]", v
                        )
                        if bound_error is not None:
                            return SandboxValidation(
                                ok=False,
                                errors=(bound_error,),
                                functions=validation.functions,
                            )
                if "soft_veto_ids" in out:
                    vetoes = out["soft_veto_ids"]
                    if (
                        not isinstance(vetoes, Collection)
                        or isinstance(vetoes, (str, bytes))
                        or not all(isinstance(item, str) for item in vetoes)
                    ):
                        return SandboxValidation(
                            ok=False,
                            errors=(
                                f"{slot_name}: soft_veto_ids must be a collection of str, got {vetoes!r}",
                            ),
                            functions=validation.functions,
                        )
        except Exception as exc:  # noqa: BLE001 - convert runtime failures to validation error
            return SandboxValidation(
                ok=False,
                errors=(f"runtime validation failed: {type(exc).__name__}: {exc}",),
                functions=validation.functions,
            )
        return validation


def _execute_source(
    code: str,
    function_name: str,
    payload: Any,
) -> Any:
    namespace: dict[str, Any] = {"__builtins__": _safe_builtins(), "__name__": "counterarc_slot"}
    compiled = compile(code, "<counterarc-slot>", "exec")
    exec(compiled, namespace)  # noqa: S102 - AST validation + restricted builtins precede execution
    function = namespace.get(function_name)
    if not callable(function):
        raise SandboxExecutionError(f"slot function {function_name!r} is not callable")
    return function(payload)


def _child_entry(connection: Any, code: str, function_name: str, payload: Any) -> None:
    try:
        result = _execute_source(code, function_name, payload)
        connection.send(("ok", result))
    except BaseException as exc:  # noqa: BLE001 - report all child failures to parent
        connection.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        connection.close()


class _SlotTimeout(Exception):
    pass


class SandboxedSlotRunner:
    """Validates and invokes sandboxed functions from an immutable slot map."""

    def __init__(
        self,
        slots: Mapping[str, str],
        *,
        expected_functions: Mapping[str, str] | None = None,
        timeout_s: float = 1.0,
        validator: SandboxValidator | None = None,
    ) -> None:
        self.slots: dict[str, str] = {str(key): str(value) for key, value in slots.items()}
        self.timeout_s = float(timeout_s)
        self.validator = validator or SandboxValidator()
        self.expected_functions: dict[str, str] = dict(DEFAULT_EXPECTED_FUNCTIONS)
        if expected_functions:
            self.expected_functions.update(expected_functions)
        self._functions: dict[str, tuple[ast.Module | None, Any]] = {}
        self._validated = False
        self.validate_all()

    def validate_all(self) -> None:
        for slot_name, code in self.slots.items():
            if not slot_name.endswith(".py"):
                continue
            required = self.expected_functions.get(slot_name)
            required_functions = (required,) if required else ()
            self.validator.validate_or_raise(code, required_functions=required_functions)
        self._validated = True

    def _validate_slot(self, slot_name: str) -> None:
        code = self._require_slot(slot_name)
        required = self.expected_functions.get(slot_name)
        self.validator.validate_or_raise(code, required_functions=(required,) if required else ())

    def _require_slot(self, slot_name: str) -> str:
        if slot_name not in self.slots:
            raise SandboxExecutionError(f"unknown genome slot {slot_name!r}")
        code = self.slots[slot_name]
        if not slot_name.endswith(".py"):
            raise SandboxExecutionError(f"slot {slot_name!r} is not executable Python")
        return code

    def validate_slot(self, slot_name: str) -> SandboxValidation:
        code = self._require_slot(slot_name)
        required = self.expected_functions.get(slot_name)
        return self.validator.validate(code, required_functions=(required,) if required else ())

    def _load_function(self, slot_name: str, function_name: str) -> Any:
        cache_key = f"{slot_name}:{function_name}"
        if cache_key in self._functions:
            return self._functions[cache_key][1]
        code = self._require_slot(slot_name)
        self._validate_slot(slot_name)
        namespace: dict[str, Any] = {
            "__builtins__": _safe_builtins(),
            "__name__": "counterarc_slot",
        }
        exec(compile(code, f"<counterarc-slot:{slot_name}>", "exec"), namespace)  # noqa: S102
        function = namespace.get(function_name)
        if not callable(function):
            raise SandboxExecutionError(
                f"slot {slot_name!r} does not define callable {function_name!r}"
            )
        self._functions[cache_key] = (None, function)
        return function

    def _call_with_signal_timeout(
        self,
        function: Any,
        payload: Any,
        timeout_s: float,
    ) -> Any:
        def _raise_timeout(signum: int, frame: FrameType | None) -> None:  # noqa: ARG001
            raise _SlotTimeout

        previous_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, _raise_timeout)
        previous_timer = signal.setitimer(signal.ITIMER_REAL, timeout_s)
        try:
            return function(payload)
        except _SlotTimeout as exc:
            raise SandboxTimeoutError(
                f"slot function exceeded {timeout_s:.3f}s wall-clock budget"
            ) from exc
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, previous_handler)
            if previous_timer[0] > 0.0:
                signal.setitimer(signal.ITIMER_REAL, previous_timer[0], previous_timer[1])

    def call(
        self,
        slot_name: str,
        function_name: str,
        payload: Any = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        """Validate and invoke ``function_name`` from ``slot_name``."""
        effective_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        if effective_timeout <= 0.0:
            raise ValueError("timeout_s must be > 0")
        if self._validated:
            self._validate_slot(slot_name)
        else:
            self.validate_all()
        code = self._require_slot(slot_name)

        if threading.current_thread() is threading.main_thread() and hasattr(signal, "setitimer"):
            function = self._load_function(slot_name, function_name)
            try:
                return self._call_with_signal_timeout(function, payload, effective_timeout)
            except SandboxExecutionError:
                raise
            except BaseException as exc:  # noqa: BLE001
                raise SandboxExecutionError(
                    f"slot {slot_name!r} function {function_name!r} failed: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
        return self._call_in_child(code, function_name, payload, effective_timeout)

    def run(
        self,
        slot_name: str,
        function_name: str,
        payload: Any = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        """Alias for :meth:`call`."""
        return self.call(slot_name, function_name, payload, timeout_s=timeout_s)

    def execute(
        self,
        slot_name: str,
        function_name: str,
        payload: Any = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        """Alias for :meth:`call`."""
        return self.call(slot_name, function_name, payload, timeout_s=timeout_s)

    def _call_in_child(
        self,
        code: str,
        function_name: str,
        payload: Any,
        timeout_s: float,
    ) -> Any:
        context: Any
        try:
            context = multiprocessing.get_context("fork")
        except ValueError:
            context = multiprocessing.get_context("spawn")
        parent_connection, child_connection = context.Pipe(duplex=False)
        process = context.Process(
            target=_child_entry,
            args=(child_connection, code, function_name, payload),
            daemon=True,
        )
        process.start()
        child_connection.close()
        try:
            if not parent_connection.poll(timeout_s):
                process.terminate()
                process.join(timeout=1.0)
                raise SandboxTimeoutError(
                    f"slot function exceeded {timeout_s:.3f}s wall-clock budget"
                )
            try:
                status, value = parent_connection.recv()
            except EOFError as exc:
                raise SandboxExecutionError("sandbox child terminated without a result") from exc
            if status == "ok":
                return value
            raise SandboxExecutionError(str(value))
        finally:
            parent_connection.close()
            process.join(timeout=1.0)
            if process.is_alive():
                process.kill()
                process.join(timeout=1.0)

    # A small introspection helper used by the architecture tests and CLI.
    def functions(self) -> tuple[str, ...]:
        return tuple(
            function
            for slot, function in self.expected_functions.items()
            if slot in self.slots and slot.endswith(".py")
        )


__all__ = [
    "ALLOWED_MODULES",
    "BANNED_NAMES",
    "DEFAULT_EXPECTED_FUNCTIONS",
    "SandboxExecutionError",
    "SandboxTimeoutError",
    "SandboxValidation",
    "SandboxValidator",
    "SandboxViolation",
    "SandboxedSlotRunner",
    "clamp",
    "lerp",
    "num",
    "safe_float",
    "saturate",
    "signed_saturate",
]
