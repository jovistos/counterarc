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
import atexit
import builtins
import math
import multiprocessing
import numbers
import queue
import re
import signal
import threading
import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from types import FrameType
from typing import Any

from .genome_schema import SlotSpec


class SandboxViolation(ValueError):
    """Raised when slot source fails static safety validation."""


class SandboxExecutionError(RuntimeError):
    """Raised when a validated slot function raises or returns unusable data."""

    def __init__(
        self,
        message: str,
        *,
        slot_name: str | None = None,
        function_name: str | None = None,
    ) -> None:
        super().__init__(message)
        self.slot_name = slot_name
        self.function_name = function_name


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
        name: builtins.__dict__[name]
        for name in _SAFE_BUILTIN_NAMES
        if name in builtins.__dict__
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


def _collection_contract_error(
    slot_name: str,
    key: str,
    value: Any,
    *,
    choices: Collection[str] | None = None,
    require_ids: bool = False,
    allow_empty: bool = False,
) -> str | None:
    if not isinstance(value, Collection) or isinstance(value, (str, bytes)):
        return f"{slot_name}: {key} must be a non-empty collection, got {value!r}"
    items = list(value)
    if not items and not allow_empty:
        return f"{slot_name}: {key} must be non-empty, got {value!r}"
    for item in items:
        if not isinstance(item, str):
            return f"{slot_name}: {key} items must be str, got {item!r}"
        if choices is not None and item not in choices:
            return (
                f"{slot_name}: {key} item {item!r} is not one of "
                f"{sorted(choices)}"
            )
    if require_ids and not all(item.strip() for item in items):
        return f"{slot_name}: {key} ids must be non-empty strings"
    return None


def _contract_output_error(slot_spec: SlotSpec, output: Any) -> str | None:
    """Validates one returned value against its declarative slot contract."""
    slot_name = slot_spec.name
    if slot_spec.return_kind == "text":
        if not isinstance(output, str):
            return f"{slot_name}: expected text return, got {type(output).__name__}"
        return None
    if slot_spec.return_kind == "float":
        if isinstance(output, bool) or not isinstance(output, numbers.Real):
            return f"{slot_name}: expected float return, got {type(output).__name__}"
        if not math.isfinite(float(output)):
            return f"{slot_name}: returned non-finite value {output!r}"
        return None
    if not isinstance(output, Mapping):
        return f"{slot_name}: expected dict return, got {type(output).__name__}"
    if slot_spec.allowed_return_keys:
        unknown_error = _unknown_return_key_error(
            slot_name, output, slot_spec.allowed_return_keys
        )
        if unknown_error is not None:
            return unknown_error
    for key, value in output.items():
        if not isinstance(key, str):
            return f"{slot_name}: return keys must be str, got {key!r}"
        if key in slot_spec.scalar_bounds:
            low, high = slot_spec.scalar_bounds[key]
            error = _bounded_number_error(slot_name, key, value, lo=low, hi=high)
            if error is not None:
                return error
        if key in slot_spec.int_bounds:
            low_int, high_int = slot_spec.int_bounds[key]
            if isinstance(value, bool) or not isinstance(value, int):
                return f"{slot_name}: {key} must be an int, got {value!r}"
            if value < low_int or value > high_int:
                return (
                    f"{slot_name}: {key} must be in [{low_int}, {high_int}], "
                    f"got {value!r}"
                )
        if key in slot_spec.map_value_bounds:
            if not isinstance(value, Mapping):
                return (
                    f"{slot_name}: {key} must be a mapping of str -> finite float, "
                    f"got {type(value).__name__}"
                )
            low_value, high_value = slot_spec.map_value_bounds[key]
            for item_key, item_value in value.items():
                if not isinstance(item_key, str):
                    return f"{slot_name}: {key} keys must be str, got {item_key!r}"
                error = _bounded_number_error(
                    slot_name,
                    f"{key}[{item_key!r}]",
                    item_value,
                    lo=low_value,
                    hi=high_value,
                )
                if error is not None:
                    return error
        if key in slot_spec.sequence_choices:
            error = _collection_contract_error(
                slot_name,
                key,
                value,
                choices=slot_spec.sequence_choices[key],
            )
            if error is not None:
                return error
        if key in slot_spec.required_sequence_items:
            if not isinstance(value, Collection) or isinstance(value, (str, bytes)):
                return f"{slot_name}: {key} must be a non-empty collection, got {value!r}"
            missing = sorted(
                str(item)
                for item in slot_spec.required_sequence_items[key]
                if item not in {str(entry) for entry in value}
            )
            if missing:
                return f"{slot_name}: {key} must include {missing}, got {value!r}"
        if key in slot_spec.bool_keys and not isinstance(value, bool):
            return f"{slot_name}: {key} must be bool, got {value!r}"
        if key in slot_spec.id_collection_keys:
            error = _collection_contract_error(
                slot_name, key, value, require_ids=True, allow_empty=True
            )
            if error is not None:
                return error
    return None


def _find_top_level_assignment(
    tree: ast.Module, name: str
) -> tuple[ast.Assign | ast.AnnAssign, ast.expr] | None:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return node, node.value
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == name and node.value is not None:
                return node, node.value
    return None


def extract_slot_params(
    code: str,
) -> tuple[dict[str, float], dict[str, tuple[float, float]]] | None:
    """Extracts ``(PARAMS, PARAM_BOUNDS)`` literals from Python slot source, if present."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    params_node = _find_top_level_assignment(tree, "PARAMS")
    bounds_node = _find_top_level_assignment(tree, "PARAM_BOUNDS")
    if params_node is None or bounds_node is None:
        return None
    try:
        raw_params = ast.literal_eval(params_node[1])
        raw_bounds = ast.literal_eval(bounds_node[1])
    except (ValueError, TypeError):
        return None
    if not isinstance(raw_params, Mapping) or not isinstance(raw_bounds, Mapping):
        return None
    params: dict[str, float] = {}
    for key, val in raw_params.items():
        if not isinstance(key, str) or isinstance(val, bool) or not isinstance(val, numbers.Real):
            return None
        fval = float(val)
        if not math.isfinite(fval):
            return None
        params[key] = fval
    bounds: dict[str, tuple[float, float]] = {}
    for key, raw in raw_bounds.items():
        if not isinstance(key, str) or not isinstance(raw, (tuple, list)) or len(raw) != 2:
            return None
        lo, hi = raw
        if (
            isinstance(lo, bool)
            or isinstance(hi, bool)
            or not isinstance(lo, numbers.Real)
            or not isinstance(hi, numbers.Real)
        ):
            return None
        lo_f, hi_f = float(lo), float(hi)
        if not (math.isfinite(lo_f) and math.isfinite(hi_f)) or lo_f > hi_f:
            return None
        bounds[key] = (lo_f, hi_f)
    if not set(params).issubset(bounds):
        return None
    return params, bounds


def replace_slot_params(code: str, new_params: Mapping[str, float]) -> str:
    """Replaces the literal ``PARAMS`` dict in Python slot source with ``new_params``."""
    tree = ast.parse(code)
    found = _find_top_level_assignment(tree, "PARAMS")
    if found is None:
        raise ValueError("slot source does not define a top-level PARAMS dict")
    _stmt, val_node = found
    raw_bytes = code.encode("utf-8")
    raw_lines = re.findall(rb"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+$", raw_bytes)

    def _byte_offset(lineno: int, col: int) -> int:
        return sum(len(raw_lines[i]) for i in range(lineno - 1)) + col

    start = _byte_offset(int(val_node.lineno), int(val_node.col_offset))
    end = _byte_offset(int(val_node.end_lineno or val_node.lineno), int(val_node.end_col_offset or 0))
    items = [f'    "{key}": {float(value):.8g},' for key, value in new_params.items()]
    rendered = ("{\n" + "\n".join(items) + "\n}").encode("utf-8")
    return (raw_bytes[:start] + rendered + raw_bytes[end:]).decode("utf-8")


def validate_params_header(tree: ast.Module) -> list[str]:
    """Validates optional top-level ``PARAMS`` against ``PARAM_BOUNDS``."""
    params_node = _find_top_level_assignment(tree, "PARAMS")
    bounds_node = _find_top_level_assignment(tree, "PARAM_BOUNDS")
    if params_node is None and bounds_node is None:
        return []
    if params_node is None or bounds_node is None:
        return ["PARAMS and PARAM_BOUNDS must both be defined together"]
    try:
        raw_params = ast.literal_eval(params_node[1])
    except (ValueError, TypeError):
        return ["PARAMS must be a literal dict mapping str -> finite float"]
    try:
        raw_bounds = ast.literal_eval(bounds_node[1])
    except (ValueError, TypeError):
        return ["PARAM_BOUNDS must be a literal dict mapping str -> (low, high)"]
    if not isinstance(raw_params, Mapping):
        return ["PARAMS must be a dict mapping str -> finite float"]
    if not isinstance(raw_bounds, Mapping):
        return ["PARAM_BOUNDS must be a dict mapping str -> (low, high)"]
    errors: list[str] = []
    parsed_bounds: dict[str, tuple[float, float]] = {}
    for key, raw in raw_bounds.items():
        if not isinstance(key, str):
            errors.append(f"PARAM_BOUNDS key {key!r} must be str")
            continue
        if not isinstance(raw, (tuple, list)) or len(raw) != 2:
            errors.append(f"PARAM_BOUNDS[{key!r}] must be a (low, high) pair")
            continue
        lo, hi = raw
        if (
            isinstance(lo, bool)
            or isinstance(hi, bool)
            or not isinstance(lo, numbers.Real)
            or not isinstance(hi, numbers.Real)
        ):
            errors.append(f"PARAM_BOUNDS[{key!r}] entries must be finite numbers")
            continue
        lo_f, hi_f = float(lo), float(hi)
        if not (math.isfinite(lo_f) and math.isfinite(hi_f)):
            errors.append(f"PARAM_BOUNDS[{key!r}] entries must be finite numbers")
            continue
        if lo_f > hi_f:
            errors.append(f"PARAM_BOUNDS[{key!r}] has low ({lo_f}) > high ({hi_f})")
            continue
        parsed_bounds[key] = (lo_f, hi_f)
    for key, val in raw_params.items():
        if not isinstance(key, str):
            errors.append(f"PARAMS key {key!r} must be str")
            continue
        if isinstance(val, bool) or not isinstance(val, numbers.Real) or not math.isfinite(float(val)):
            errors.append(f"PARAMS[{key!r}] must be a finite float, got {val!r}")
            continue
        if key not in parsed_bounds:
            errors.append(f"PARAMS[{key!r}] is missing from PARAM_BOUNDS")
            continue
        lo_f, hi_f = parsed_bounds[key]
        fval = float(val)
        if fval < lo_f or fval > hi_f:
            errors.append(
                f"PARAMS[{key!r}]={fval} is outside PARAM_BOUNDS[{key!r}]=({lo_f}, {hi_f})"
            )
    return errors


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
                errors.append(f"line {node.lineno}: async constructs are not allowed")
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
        errors.extend(validate_params_header(tree))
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
        slot_spec: SlotSpec,
        code: str,
        *,
        timeout_s: float = 0.25,
    ) -> SandboxValidation:
        """Run static validation plus the slot's declarative contract samples."""
        if slot_spec.kind != "python":
            if not str(code).strip():
                return SandboxValidation(
                    ok=False, errors=("slot source must be a non-empty string",)
                )
            return SandboxValidation(ok=True)
        required = slot_spec.entrypoint
        validation = self.validate(code, required_functions=(required,) if required else ())
        if not validation.ok or required is None:
            return validation
        try:
            runner = SandboxedSlotRunner(
                {slot_spec.name: code},
                expected_functions={slot_spec.name: required},
                timeout_s=timeout_s,
                validator=self,
            )
            for sample in slot_spec.contract_samples:
                output = runner.call(slot_spec.name, required, sample, timeout_s=timeout_s)
                error = _contract_output_error(slot_spec, output)
                if error is not None:
                    return SandboxValidation(
                        ok=False,
                        errors=(error,),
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


def _persistent_worker_entry(connection: Any) -> None:
    """Long-lived isolated worker loop avoiding per-call threaded fork()."""
    compiled_cache: dict[tuple[str, str], Any] = {}
    try:
        connection.send(("ready", None))
        while True:
            try:
                request = connection.recv()
            except EOFError:
                break
            if request is None:
                break
            slot_name, code, function_name, payload = request
            cache_key = (slot_name, function_name)
            try:
                entry = compiled_cache.get(cache_key)
                if entry is None or entry[0] != code:
                    namespace: dict[str, Any] = {
                        "__builtins__": _safe_builtins(),
                        "__name__": "counterarc_slot",
                    }
                    compiled = compile(code, f"<counterarc-slot:{slot_name}>", "exec")
                    exec(compiled, namespace)  # noqa: S102 - AST validated before dispatch
                    function = namespace.get(function_name)
                    if not callable(function):
                        raise SandboxExecutionError(
                            f"slot {slot_name!r} does not define callable {function_name!r}",
                            slot_name=slot_name,
                            function_name=function_name,
                        )
                    entry = (code, function)
                    compiled_cache[cache_key] = entry
                result = entry[1](payload)
                connection.send(("ok", result))
            except BaseException as exc:  # noqa: BLE001 - isolate all worker errors
                connection.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        try:
            connection.close()
        except OSError:
            pass


class _WorkerHandle:
    """One persistent isolated child process with a duplex pipe."""

    def __init__(self, context: Any) -> None:
        parent_conn, child_conn = context.Pipe(duplex=True)
        self.connection = parent_conn
        self.process = context.Process(
            target=_persistent_worker_entry,
            args=(child_conn,),
            daemon=True,
        )
        self.process.start()
        child_conn.close()
        # Wait for the worker startup handshake separately from any per-call
        # slot execution budget so cold spawns under concurrency never trigger
        # spurious SandboxTimeoutError fallbacks.
        if self.connection.poll(10.0):
            try:
                status, _payload = self.connection.recv()
            except (EOFError, OSError):
                status = "error"
            if status != "ready":
                self.close(force=True)
                raise SandboxExecutionError("sandbox worker failed startup handshake")
        else:
            self.close(force=True)
            raise SandboxTimeoutError("sandbox worker startup handshake timed out")

    def is_alive(self) -> bool:
        return bool(self.process.is_alive())

    def close(self, *, force: bool = False) -> None:
        try:
            if not force and self.process.is_alive():
                try:
                    self.connection.send(None)
                except (BrokenPipeError, EOFError, OSError):
                    pass
        finally:
            try:
                self.connection.close()
            except OSError:
                pass
            if force and self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=0.5)
            else:
                self.process.join(timeout=0.5)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=0.5)


class _SandboxWorkerPool:
    """Lazy, thread-safe pool of forkserver/spawn worker processes."""

    def __init__(self, max_workers: int = 8) -> None:
        self._max_workers = max(1, int(max_workers))
        self._idle: queue.LifoQueue[_WorkerHandle] = queue.LifoQueue()
        self._lock = threading.Lock()
        self._context: Any | None = None

    def _get_context(self) -> Any:
        if self._context is None:
            for method in ("forkserver", "spawn"):
                try:
                    self._context = multiprocessing.get_context(method)
                    break
                except ValueError:
                    continue
            if self._context is None:
                self._context = multiprocessing.get_context()
        return self._context

    def _acquire(self) -> _WorkerHandle:
        while True:
            try:
                worker = self._idle.get_nowait()
            except queue.Empty:
                break
            if worker.is_alive():
                return worker
            worker.close(force=True)
        with self._lock:
            context = self._get_context()
        return _WorkerHandle(context)

    def _release(self, worker: _WorkerHandle) -> None:
        if not worker.is_alive() or self._idle.qsize() >= self._max_workers:
            worker.close()
            return
        self._idle.put(worker)

    def call(
        self,
        slot_name: str,
        code: str,
        function_name: str,
        payload: Any,
        timeout_s: float,
    ) -> Any:
        worker = self._acquire()
        healthy = False
        try:
            worker.connection.send((slot_name, code, function_name, payload))
            if not worker.connection.poll(timeout_s):
                raise SandboxTimeoutError(
                    f"slot {slot_name!r} function {function_name!r} exceeded "
                    f"{timeout_s:.3f}s wall-clock budget",
                    slot_name=slot_name,
                    function_name=function_name,
                )
            try:
                status, value = worker.connection.recv()
            except (EOFError, OSError) as exc:
                raise SandboxExecutionError(
                    f"sandbox child terminated without a result for slot {slot_name!r}",
                    slot_name=slot_name,
                    function_name=function_name,
                ) from exc
            healthy = True
            if status == "ok":
                return value
            raise SandboxExecutionError(
                f"slot {slot_name!r} function {function_name!r} failed: {value}",
                slot_name=slot_name,
                function_name=function_name,
            )
        except SandboxExecutionError:
            raise
        except (BrokenPipeError, EOFError, OSError) as exc:
            raise SandboxExecutionError(
                f"sandbox worker IPC failed for slot {slot_name!r}: {exc}",
                slot_name=slot_name,
                function_name=function_name,
            ) from exc
        finally:
            if healthy:
                self._release(worker)
            else:
                worker.close(force=True)

    def shutdown(self) -> None:
        while True:
            try:
                worker = self._idle.get_nowait()
            except queue.Empty:
                break
            worker.close(force=True)


_GLOBAL_WORKER_POOL = _SandboxWorkerPool()
atexit.register(_GLOBAL_WORKER_POOL.shutdown)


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
        self.expected_functions: dict[str, str] = (
            {str(k): str(v) for k, v in expected_functions.items()} if expected_functions else {}
        )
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
            raise SandboxExecutionError(
                f"unknown genome slot {slot_name!r}",
                slot_name=slot_name,
            )
        code = self.slots[slot_name]
        if not slot_name.endswith(".py"):
            raise SandboxExecutionError(
                f"slot {slot_name!r} is not executable Python",
                slot_name=slot_name,
            )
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
        if not self._validated:
            self._validate_slot(slot_name)
        namespace: dict[str, Any] = {
            "__builtins__": _safe_builtins(),
            "__name__": "counterarc_slot",
        }
        exec(compile(code, f"<counterarc-slot:{slot_name}>", "exec"), namespace)  # noqa: S102
        function = namespace.get(function_name)
        if not callable(function):
            raise SandboxExecutionError(
                f"slot {slot_name!r} does not define callable {function_name!r}",
                slot_name=slot_name,
                function_name=function_name,
            )
        self._functions[cache_key] = (None, function)
        return function

    def _call_with_signal_timeout(
        self,
        function: Any,
        payload: Any,
        timeout_s: float,
        *,
        slot_name: str | None = None,
        function_name: str | None = None,
    ) -> Any:
        def _raise_timeout(signum: int, frame: FrameType | None) -> None:  # noqa: ARG001
            raise _SlotTimeout

        previous_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, _raise_timeout)
        previous_timer = signal.setitimer(signal.ITIMER_REAL, timeout_s)
        started_at = time.monotonic()
        try:
            return function(payload)
        except _SlotTimeout as exc:
            raise SandboxTimeoutError(
                f"slot {slot_name!r} function {function_name!r} exceeded "
                f"{timeout_s:.3f}s wall-clock budget",
                slot_name=slot_name,
                function_name=function_name,
            ) from exc
        finally:
            elapsed = max(0.0, time.monotonic() - started_at)
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, previous_handler)
            if previous_timer[0] > 0.0:
                remaining = max(1e-6, previous_timer[0] - elapsed)
                signal.setitimer(signal.ITIMER_REAL, remaining, previous_timer[1])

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
        if not self._validated:
            self.validate_all()
        code = self._require_slot(slot_name)

        if threading.current_thread() is threading.main_thread() and hasattr(signal, "setitimer"):
            function = self._load_function(slot_name, function_name)
            try:
                return self._call_with_signal_timeout(
                    function,
                    payload,
                    effective_timeout,
                    slot_name=slot_name,
                    function_name=function_name,
                )
            except SandboxExecutionError:
                raise
            except BaseException as exc:  # noqa: BLE001
                raise SandboxExecutionError(
                    f"slot {slot_name!r} function {function_name!r} failed: "
                    f"{type(exc).__name__}: {exc}",
                    slot_name=slot_name,
                    function_name=function_name,
                ) from exc
        return self._call_in_child(slot_name, code, function_name, payload, effective_timeout)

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
        slot_name: str,
        code: str,
        function_name: str,
        payload: Any,
        timeout_s: float,
    ) -> Any:
        return _GLOBAL_WORKER_POOL.call(slot_name, code, function_name, payload, timeout_s)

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
    "SandboxExecutionError",
    "SandboxTimeoutError",
    "SandboxValidation",
    "SandboxValidator",
    "SandboxViolation",
    "SandboxedSlotRunner",
    "clamp",
    "extract_slot_params",
    "lerp",
    "num",
    "replace_slot_params",
    "safe_float",
    "saturate",
    "signed_saturate",
    "validate_params_header",
]
