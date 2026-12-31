"""Two-tier AST-validated and metered sandbox for evolvable genome slots.

Evolved Python slots are untrusted text.  They are never imported as modules:
each slot is parsed, checked against a strict allow-list of pure-math imports
and builtins, instrumented with deterministic loop/call/comprehension step
budgets and magnitude-guarded arithmetic (``**``, ``*``, ``<<``), and executed
against deep-frozen read-only payload views with frozen ``PARAMS`` dicts.

Execution tiers:
- **Tier-A (default, main & worker threads)**: Pure-AST metered in-process
  execution using thread-safe ``ContextVar`` step & wall-clock budgets.
  Eliminates POSIX ``SIGALRM`` load flakiness and per-call IPC overhead.
- **Tier-B (``isolate_process=True``)**: Persistent ``forkserver``/``spawn``
  worker pool with ``RLIMIT_AS`` memory caps and an ``OrderedDict`` LRU cache
  keyed by ``(slot_sha256, function_name)`` for untrusted Rung-0 smoke testing.
"""

from __future__ import annotations

import ast
import atexit
import builtins
import collections as _collections_mod
import collections.abc as _collections_abc_mod
import contextvars
import functools as _functools_mod
import hashlib
import math
import multiprocessing
import numbers
import queue
import re
import statistics as _statistics_mod
import sys
import threading
import time
import types as _types_mod
import typing as _typing_mod
from collections import OrderedDict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, ConfigDict

from .genome import SlotKind, SlotSpec, infer_slot_kind

try:
    import resource as _resource
except ImportError:  # pragma: no cover - non-POSIX fallback
    _resource = None  # type: ignore[assignment]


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
    """Raised when a slot function exceeds its step or wall-clock budget."""


ALLOWED_MODULES: frozenset[str] = frozenset(
    {
        "collections",
        "functools",
        "math",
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
        "format",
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

_BANNED_ATTRIBUTES: frozenset[str] = frozenset({"store", "format", "format_map"})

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

_MAX_COMBINATORIAL_ARG = 1_000
_MAX_INT_BITS = 4_096
_MAX_SEQ_REPEAT_LEN = 100_000
_DEFAULT_MAX_STEPS = 200_000
_WORKER_CACHE_MAXSIZE = 256
_WORKER_MEMORY_HEADROOM_BYTES = 512 * 1024 * 1024

_FORMAT_SPEC_SAFE_RE = re.compile(r"^[+-]?(?:\.(?:[0-9]|1[0-6]))?[dfegGs%]?$")


class _StepBudget:
    """Per-call deterministic step and wall-clock execution budget."""

    __slots__ = ("slot_name", "function_name", "max_steps", "timeout_s", "deadline", "steps")

    def __init__(
        self,
        *,
        slot_name: str,
        function_name: str,
        max_steps: int,
        timeout_s: float,
    ) -> None:
        self.slot_name = slot_name
        self.function_name = function_name
        self.max_steps = max(1, int(max_steps))
        self.timeout_s = float(timeout_s)
        self.deadline = time.monotonic() + self.timeout_s
        self.steps = 0

    def tick(self) -> None:
        self.steps += 1
        if self.steps > self.max_steps:
            raise SandboxTimeoutError(
                f"slot {self.slot_name!r} function {self.function_name!r} exceeded "
                f"step budget ({self.max_steps} steps)",
                slot_name=self.slot_name,
                function_name=self.function_name,
            )
        if (self.steps & 255) == 0 and time.monotonic() > self.deadline:
            raise SandboxTimeoutError(
                f"slot {self.slot_name!r} function {self.function_name!r} exceeded "
                f"{self.timeout_s:.3f}s wall-clock budget",
                slot_name=self.slot_name,
                function_name=self.function_name,
            )

    def iter(self, iterable: Iterable[Any]) -> Iterator[Any]:
        for item in iterable:
            self.tick()
            yield item


_active_budget: contextvars.ContextVar[_StepBudget | None] = contextvars.ContextVar(
    "counterarc_sandbox_budget", default=None
)


def _ca_tick() -> None:
    budget = _active_budget.get()
    if budget is not None:
        budget.tick()


def _ca_iter(iterable: Iterable[Any]) -> Iterator[Any]:
    budget = _active_budget.get()
    if budget is None:
        return iter(iterable)
    return budget.iter(iterable)


def _safe_pow(base: Any, exp: Any, mod: Any = None) -> Any:
    if isinstance(base, int) and not isinstance(base, bool) and isinstance(exp, int) and not isinstance(exp, bool):
        if mod is not None:
            if not isinstance(mod, int) or isinstance(mod, bool):
                raise TypeError("pow() 3rd argument must be int")
            if abs(exp) > 10_000 or mod.bit_length() > _MAX_INT_BITS:
                raise OverflowError("integer pow() exceeds sandbox magnitude limit")
            return pow(base, exp, mod)
        if exp > 1_000:
            if abs(base) > 1:
                raise OverflowError("integer exponent exceeds sandbox limit")
        elif exp > 0 and abs(base) > 1 and exp * base.bit_length() > _MAX_INT_BITS:
            raise OverflowError("integer power exceeds sandbox bit-length limit")
        return base**exp
    if mod is not None:
        return pow(base, exp, mod)
    return base**exp


def _safe_mul(left: Any, right: Any) -> Any:
    if isinstance(left, (str, bytes, bytearray, list, tuple)) and isinstance(right, int):
        if right > 0 and len(left) * right > _MAX_SEQ_REPEAT_LEN:
            raise MemoryError("sequence repetition exceeds sandbox length limit")
    elif isinstance(right, (str, bytes, bytearray, list, tuple)) and isinstance(left, int):
        if left > 0 and len(right) * left > _MAX_SEQ_REPEAT_LEN:
            raise MemoryError("sequence repetition exceeds sandbox length limit")
    elif (
        isinstance(left, int)
        and not isinstance(left, bool)
        and isinstance(right, int)
        and not isinstance(right, bool)
    ):
        if left.bit_length() + right.bit_length() > _MAX_INT_BITS * 2:
            raise OverflowError("integer multiplication exceeds sandbox bit-length limit")
    return left * right


def _safe_lshift(left: Any, right: Any) -> Any:
    if isinstance(left, int) and not isinstance(left, bool) and isinstance(right, int) and not isinstance(right, bool):
        if right > _MAX_INT_BITS or (left != 0 and left.bit_length() + max(0, right) > _MAX_INT_BITS):
            raise OverflowError("bit-shift exceeds sandbox bit-length limit")
    return left << right


def _guarded_factorial(n: int) -> int:
    if not isinstance(n, int) or isinstance(n, bool) or n < 0 or n > _MAX_COMBINATORIAL_ARG:
        raise ValueError(f"math.factorial argument must be in [0, {_MAX_COMBINATORIAL_ARG}]")
    return math.factorial(n)


def _guarded_comb(n: int, k: int) -> int:
    if (
        not isinstance(n, int)
        or isinstance(n, bool)
        or not isinstance(k, int)
        or isinstance(k, bool)
        or n < 0
        or n > _MAX_COMBINATORIAL_ARG
    ):
        raise ValueError(f"math.comb n must be in [0, {_MAX_COMBINATORIAL_ARG}]")
    return math.comb(n, k)


def _guarded_perm(n: int, k: int | None = None) -> int:
    if not isinstance(n, int) or isinstance(n, bool) or n < 0 or n > _MAX_COMBINATORIAL_ARG:
        raise ValueError(f"math.perm n must be in [0, {_MAX_COMBINATORIAL_ARG}]")
    return math.perm(n) if k is None else math.perm(n, k)


class _FrozenModule:
    """Immutable attribute namespace for allow-listed sandbox modules."""

    __name__: str

    def __init__(self, name: str, attrs: Mapping[str, Any]) -> None:
        object.__setattr__(self, "__name__", name)
        for key, value in attrs.items():
            object.__setattr__(self, key, value)

    def __setattr__(self, name: str, value: Any) -> None:
        raise TypeError(f"module {self.__name__!r} is read-only in sandboxed slots")

    def __delattr__(self, name: str) -> None:
        raise TypeError(f"module {self.__name__!r} is read-only in sandboxed slots")


def _build_safe_math_module() -> _FrozenModule:
    attrs = {
        name: value
        for name, value in vars(math).items()
        if not name.startswith("_") and not isinstance(value, _types_mod.ModuleType)
    }
    attrs["factorial"] = _guarded_factorial
    attrs["comb"] = _guarded_comb
    attrs["perm"] = _guarded_perm
    return _FrozenModule("math", attrs)


def _build_safe_export_module(
    name: str,
    raw_module: Any,
    *,
    extra_names: Sequence[str] = (),
    excluded_names: Collection[str] = (),
    extra_attrs: Mapping[str, Any] | None = None,
) -> _FrozenModule:
    module_vars = vars(raw_module)
    exported = list(module_vars.get("__all__", ()))
    for extra in extra_names:
        if extra not in exported:
            exported.append(extra)
    excluded = set(excluded_names)
    attrs: dict[str, Any] = {}
    for attr_name in exported:
        if (
            not isinstance(attr_name, str)
            or attr_name.startswith("_")
            or attr_name in excluded
            or attr_name not in module_vars
        ):
            continue
        val = module_vars[attr_name]
        if isinstance(val, _types_mod.ModuleType):
            continue
        attrs[attr_name] = val
    if extra_attrs:
        attrs.update(extra_attrs)
    return _FrozenModule(name, attrs)


_SAFE_MATH_MODULE = _build_safe_math_module()
_SAFE_COLLECTIONS_ABC_MODULE = _build_safe_export_module(
    "collections.abc", _collections_abc_mod
)
_SAFE_COLLECTIONS_MODULE = _build_safe_export_module(
    "collections",
    _collections_mod,
    extra_attrs={"abc": _SAFE_COLLECTIONS_ABC_MODULE},
)
_SAFE_FUNCTOOLS_MODULE = _build_safe_export_module("functools", _functools_mod)
_SAFE_STATISTICS_MODULE = _build_safe_export_module(
    "statistics",
    _statistics_mod,
    extra_names=("LinearRegression",),
)
_SAFE_TYPING_MODULE = _build_safe_export_module(
    "typing",
    _typing_mod,
    excluded_names=("get_type_hints",),
)

_SAFE_MODULES: Mapping[str, _FrozenModule] = {
    "collections": _SAFE_COLLECTIONS_MODULE,
    "collections.abc": _SAFE_COLLECTIONS_ABC_MODULE,
    "functools": _SAFE_FUNCTOOLS_MODULE,
    "math": _SAFE_MATH_MODULE,
    "statistics": _SAFE_STATISTICS_MODULE,
    "typing": _SAFE_TYPING_MODULE,
}


def _restricted_import(
    name: str,
    globals_: Mapping[str, Any] | None = None,
    locals_: Mapping[str, Any] | None = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> Any:
    _ = (globals_, locals_)
    if level != 0:
        raise ImportError("Relative imports are not allowed in sandboxed slots.")
    clean = str(name)
    root = clean.split(".", 1)[0]
    if root not in ALLOWED_MODULES or clean not in _SAFE_MODULES:
        raise ImportError(f"Import of module {name!r} is not allowed in sandboxed slots.")
    if "." in clean and not fromlist:
        return _SAFE_MODULES[root]
    return _SAFE_MODULES[clean]


def _freeze_payload(value: Any) -> Any:
    """Recursively converts mutable payload containers to read-only views."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_payload(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_payload(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze_payload(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze_payload(item) for item in value)
    return value


def _unfreeze_result(value: Any) -> Any:
    """Recursively converts read-only MappingProxyType views to picklable dicts for IPC."""
    if isinstance(value, MappingProxyType):
        return {k: _unfreeze_result(v) for k, v in value.items()}
    if isinstance(value, dict):
        return {k: _unfreeze_result(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_unfreeze_result(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_unfreeze_result(item) for item in value)
    if isinstance(value, set):
        return {_unfreeze_result(item) for item in value}
    if isinstance(value, frozenset):
        return frozenset(_unfreeze_result(item) for item in value)
    return value


def _freeze_module_params(namespace: dict[str, Any]) -> None:
    """Freezes top-level ``PARAMS`` and ``PARAM_BOUNDS`` dicts post-``exec``."""
    for key in ("PARAMS", "PARAM_BOUNDS"):
        if key in namespace and isinstance(namespace[key], dict):
            namespace[key] = _freeze_payload(namespace[key])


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
    """Orders sanitized bounds and clamps ``value`` into the closed interval."""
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


def bounded_num(
    mapping: Any,
    key: Any,
    lo: Any,
    hi: Any,
    default: Any = 0.0,
) -> float:
    """Reads one finite float from a mapping (with fallback) clamped into ``[lo, hi]``."""
    return clamp(num(mapping, key, default), lo, hi)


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
    "bounded_num": bounded_num,
    "saturate": saturate,
    "signed_saturate": signed_saturate,
    "lerp": lerp,
    "Mapping": Mapping,
    "Sequence": Sequence,
}


def _ca_aug_sub(container: Any, key: Any, op_fn: Any, rhs: Any) -> None:
    container[key] = op_fn(container[key], rhs)


def _normalize_isinstance_classinfo(classinfo: Any) -> Any:
    if classinfo is dict:
        return (dict, Mapping)
    if classinfo is list:
        return (list, tuple)
    if classinfo is set:
        return (set, frozenset)
    if isinstance(classinfo, tuple):
        return tuple(_normalize_isinstance_classinfo(item) for item in classinfo)
    if _typing_mod.get_origin(classinfo) in (_typing_mod.Union, _types_mod.UnionType):
        return tuple(
            _normalize_isinstance_classinfo(item)
            for item in _typing_mod.get_args(classinfo)
        )
    return classinfo


def _sandbox_isinstance(obj: Any, classinfo: Any) -> bool:
    return builtins.isinstance(obj, _normalize_isinstance_classinfo(classinfo))


def _safe_builtins() -> dict[str, Any]:
    result = {
        name: builtins.__dict__[name]
        for name in _SAFE_BUILTIN_NAMES
        if name in builtins.__dict__
    }
    result["__import__"] = _restricted_import
    result["isinstance"] = _sandbox_isinstance
    result["pow"] = _safe_pow
    result["_ca_tick"] = _ca_tick
    result["_ca_iter"] = _ca_iter
    result["_ca_pow"] = _safe_pow
    result["_ca_mul"] = _safe_mul
    result["_ca_lshift"] = _safe_lshift
    result["_ca_aug_sub"] = _ca_aug_sub
    result["_ca_slice"] = builtins.slice
    result.update(_MATH_PRELUDE)
    return result


class _SandboxASTInstrumenter(ast.NodeTransformer):
    """Injects step ticks, comprehension guards, and bounded math ops into a validated AST."""

    def __init__(self) -> None:
        super().__init__()
        self._tmp_counter = 0

    @staticmethod
    def _tick_stmt() -> ast.Expr:
        return ast.Expr(
            value=ast.Call(
                func=ast.Name(id="_ca_tick", ctx=ast.Load()),
                args=[],
                keywords=[],
            )
        )

    @classmethod
    def _slice_to_expr(cls, slc: ast.expr) -> ast.expr:
        if isinstance(slc, ast.Slice):
            return ast.Call(
                func=ast.Name(id="_ca_slice", ctx=ast.Load()),
                args=[
                    slc.lower if slc.lower is not None else ast.Constant(value=None),
                    slc.upper if slc.upper is not None else ast.Constant(value=None),
                    slc.step if slc.step is not None else ast.Constant(value=None),
                ],
                keywords=[],
            )
        if isinstance(slc, ast.Tuple):
            return ast.Tuple(
                elts=[cls._slice_to_expr(elt) for elt in slc.elts],
                ctx=ast.Load(),
            )
        return slc

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body.insert(0, self._tick_stmt())
        return node

    def visit_Lambda(self, node: ast.Lambda) -> ast.AST:
        self.generic_visit(node)
        tick_call = ast.Call(
            func=ast.Name(id="_ca_tick", ctx=ast.Load()),
            args=[],
            keywords=[],
        )
        node.body = ast.Subscript(
            value=ast.Tuple(elts=[tick_call, node.body], ctx=ast.Load()),
            slice=ast.Constant(value=1),
            ctx=ast.Load(),
        )
        return node

    def visit_For(self, node: ast.For) -> ast.AST:
        self.generic_visit(node)
        node.body.insert(0, self._tick_stmt())
        return node

    def visit_While(self, node: ast.While) -> ast.AST:
        self.generic_visit(node)
        node.body.insert(0, self._tick_stmt())
        return node

    def visit_comprehension(self, node: ast.comprehension) -> ast.comprehension:
        self.generic_visit(node)
        node.iter = ast.Call(
            func=ast.Name(id="_ca_iter", ctx=ast.Load()),
            args=[node.iter],
            keywords=[],
        )
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        helper: str | None = None
        if isinstance(node.op, ast.Pow):
            helper = "_ca_pow"
        elif isinstance(node.op, ast.Mult):
            helper = "_ca_mul"
        elif isinstance(node.op, ast.LShift):
            helper = "_ca_lshift"
        if helper is None:
            return node
        return ast.Call(
            func=ast.Name(id=helper, ctx=ast.Load()),
            args=[node.left, node.right],
            keywords=[],
        )

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST | list[ast.stmt]:
        self.generic_visit(node)
        helper: str | None = None
        if isinstance(node.op, ast.Pow):
            helper = "_ca_pow"
        elif isinstance(node.op, ast.Mult):
            helper = "_ca_mul"
        elif isinstance(node.op, ast.LShift):
            helper = "_ca_lshift"
        if helper is None:
            return node
        if isinstance(node.target, ast.Name):
            load_target = ast.Name(id=node.target.id, ctx=ast.Load())
            return ast.Assign(
                targets=[node.target],
                value=ast.Call(
                    func=ast.Name(id=helper, ctx=ast.Load()),
                    args=[load_target, node.value],
                    keywords=[],
                ),
            )
        if isinstance(node.target, ast.Subscript):
            return ast.Expr(
                value=ast.Call(
                    func=ast.Name(id="_ca_aug_sub", ctx=ast.Load()),
                    args=[
                        node.target.value,
                        self._slice_to_expr(node.target.slice),
                        ast.Name(id=helper, ctx=ast.Load()),
                        node.value,
                    ],
                    keywords=[],
                )
            )
        if isinstance(node.target, ast.Attribute):
            tmp_id = f"_ca_t{self._tmp_counter}"
            self._tmp_counter += 1
            return [
                ast.Assign(
                    targets=[ast.Name(id=tmp_id, ctx=ast.Store())],
                    value=node.target.value,
                ),
                ast.Assign(
                    targets=[
                        ast.Attribute(
                            value=ast.Name(id=tmp_id, ctx=ast.Load()),
                            attr=node.target.attr,
                            ctx=ast.Store(),
                        )
                    ],
                    value=ast.Call(
                        func=ast.Name(id=helper, ctx=ast.Load()),
                        args=[
                            ast.Attribute(
                                value=ast.Name(id=tmp_id, ctx=ast.Load()),
                                attr=node.target.attr,
                                ctx=ast.Load(),
                            ),
                            node.value,
                        ],
                        keywords=[],
                    ),
                ),
            ]
        return node


def _compile_instrumented_slot(code: str, slot_name: str) -> Any:
    tree = ast.parse(code, filename=f"<counterarc-slot:{slot_name}>")
    instrumented = _SandboxASTInstrumenter().visit(tree)
    ast.fix_missing_locations(instrumented)
    return compile(instrumented, f"<counterarc-slot:{slot_name}>", "exec")


def _load_slot_function(code: str, slot_name: str, function_name: str) -> Any:
    namespace: dict[str, Any] = {
        "__builtins__": _safe_builtins(),
        "__name__": "counterarc_slot",
    }
    compiled = _compile_instrumented_slot(code, slot_name)
    exec(compiled, namespace)  # noqa: S102 - AST validation + instrumentation precede execution
    _freeze_module_params(namespace)
    function = namespace.get(function_name)
    if not callable(function):
        raise SandboxExecutionError(
            f"slot {slot_name!r} does not define callable {function_name!r}",
            slot_name=slot_name,
            function_name=function_name,
        )
    return function


class SandboxValidation(BaseModel):
    """Static and runtime validation verdict for one slot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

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


def _parse_params_header(
    tree: ast.Module,
) -> tuple[dict[str, float] | None, dict[str, tuple[float, float]] | None, list[str]]:
    """Single canonical AST parser for optional ``PARAMS`` / ``PARAM_BOUNDS`` headers."""
    params_node = _find_top_level_assignment(tree, "PARAMS")
    bounds_node = _find_top_level_assignment(tree, "PARAM_BOUNDS")
    if params_node is None and bounds_node is None:
        return None, None, []
    if params_node is None or bounds_node is None:
        return None, None, ["PARAMS and PARAM_BOUNDS must both be defined together"]
    try:
        raw_params = ast.literal_eval(params_node[1])
    except (ValueError, TypeError):
        return None, None, ["PARAMS must be a literal dict mapping str -> finite float"]
    try:
        raw_bounds = ast.literal_eval(bounds_node[1])
    except (ValueError, TypeError):
        return None, None, ["PARAM_BOUNDS must be a literal dict mapping str -> (low, high)"]
    if not isinstance(raw_params, Mapping):
        return None, None, ["PARAMS must be a dict mapping str -> finite float"]
    if not isinstance(raw_bounds, Mapping):
        return None, None, ["PARAM_BOUNDS must be a dict mapping str -> (low, high)"]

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

    parsed_params: dict[str, float] = {}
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
            continue
        parsed_params[key] = fval

    if errors:
        return None, None, errors
    return parsed_params, parsed_bounds, []


def extract_slot_params(
    code: str,
) -> tuple[dict[str, float], dict[str, tuple[float, float]]] | None:
    """Extracts ``(PARAMS, PARAM_BOUNDS)`` literals from Python slot source, if present."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    params, bounds, errors = _parse_params_header(tree)
    if errors or params is None or bounds is None:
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
    _params, _bounds, errors = _parse_params_header(tree)
    return errors


class SandboxValidator:
    """Static and runtime validator for evolved pure-function Python slots."""

    def __init__(
        self,
        *,
        allowed_modules: frozenset[str] = ALLOWED_MODULES,
        banned_names: frozenset[str] = BANNED_NAMES,
    ) -> None:
        self.allowed_modules = allowed_modules
        self.banned_names = banned_names

    def _is_forbidden_identifier(self, name: str) -> bool:
        return (
            name in self.banned_names
            or name.startswith("__")
            or name.startswith("_ca_")
        )

    def _is_allowed_import_target(self, module_name: str) -> bool:
        root = module_name.split(".", 1)[0]
        if root not in self.allowed_modules:
            return False
        if "." not in module_name:
            return True
        if module_name in self.allowed_modules:
            return True
        return module_name == "collections.abc" and "collections" in self.allowed_modules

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
                    if not self._is_allowed_import_target(alias.name):
                        errors.append(f"line {node.lineno}: import of {alias.name!r} is not allowed")
                    if alias.asname and self._is_forbidden_identifier(alias.asname):
                        errors.append(
                            f"line {node.lineno}: use of name {alias.asname!r} is not allowed"
                        )
                continue
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    errors.append(f"line {node.lineno}: relative imports are not allowed")
                    continue
                module = node.module or ""
                if not self._is_allowed_import_target(module):
                    errors.append(f"line {node.lineno}: import from {module!r} is not allowed")
                for alias in node.names:
                    if alias.asname and self._is_forbidden_identifier(alias.asname):
                        errors.append(
                            f"line {node.lineno}: use of name {alias.asname!r} is not allowed"
                        )
                continue
            if isinstance(node, ast.Name):
                if self._is_forbidden_identifier(node.id):
                    errors.append(f"line {node.lineno}: use of name {node.id!r} is not allowed")
                continue
            if isinstance(node, ast.arg):
                if self._is_forbidden_identifier(node.arg):
                    errors.append(f"line {node.lineno}: use of name {node.arg!r} is not allowed")
                continue
            if isinstance(node, ast.ExceptHandler):
                if node.name and self._is_forbidden_identifier(node.name):
                    errors.append(f"line {node.lineno}: use of name {node.name!r} is not allowed")
                continue
            if isinstance(node, (ast.MatchAs, ast.MatchStar)):
                if node.name and self._is_forbidden_identifier(node.name):
                    errors.append(f"line {node.lineno}: use of name {node.name!r} is not allowed")
                continue
            if isinstance(node, ast.MatchMapping):
                if node.rest and self._is_forbidden_identifier(node.rest):
                    errors.append(f"line {node.lineno}: use of name {node.rest!r} is not allowed")
                continue
            if isinstance(node, ast.Attribute):
                if node.attr.startswith("_") or node.attr in _BANNED_ATTRIBUTES:
                    errors.append(
                        f"line {node.lineno}: attribute {node.attr!r} is not accessible"
                    )
                continue
            if isinstance(node, ast.FormattedValue) and node.format_spec is not None:
                if not isinstance(node.format_spec, ast.JoinedStr):
                    errors.append(f"line {node.lineno}: dynamic format specifier is not allowed")
                else:
                    spec_parts: list[str] = []
                    dynamic_spec = False
                    for part in node.format_spec.values:
                        if isinstance(part, ast.Constant) and isinstance(part.value, str):
                            spec_parts.append(part.value)
                        else:
                            dynamic_spec = True
                            break
                    spec_text = "".join(spec_parts)
                    if dynamic_spec or not _FORMAT_SPEC_SAFE_RE.match(spec_text):
                        errors.append(
                            f"line {node.lineno}: width or dynamic format specifier {spec_text!r} is not allowed"
                        )
                continue
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in self.banned_names:
                    errors.append(f"line {node.lineno}: call to {node.func.id!r} is not allowed")
                continue
            if isinstance(node, ast.FunctionDef):
                if node.decorator_list:
                    errors.append(f"line {node.lineno}: function decorators are not allowed")
                if self._is_forbidden_identifier(node.name):
                    errors.append(f"line {node.lineno}: use of name {node.name!r} is not allowed")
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
        isolate_process: bool = False,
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
                isolate_process=isolate_process,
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


def _current_vm_size_bytes() -> int | None:
    if sys.platform != "linux":
        return None
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmSize:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        return None
    return None


def _apply_worker_memory_limit(headroom_bytes: int = _WORKER_MEMORY_HEADROOM_BYTES) -> None:
    if _resource is None or sys.platform != "linux":
        return
    try:
        soft, hard = _resource.getrlimit(_resource.RLIMIT_AS)
        current_vsz = _current_vm_size_bytes()
        if current_vsz is None:
            return
        target = current_vsz + max(64 * 1024 * 1024, int(headroom_bytes))
        if hard != _resource.RLIM_INFINITY:
            target = min(target, hard)
        if soft == _resource.RLIM_INFINITY or target < soft:
            _resource.setrlimit(_resource.RLIMIT_AS, (target, hard))
    except (OSError, ValueError):
        pass


def _persistent_worker_entry(connection: Any, memory_headroom_bytes: int) -> None:
    """Long-lived isolated worker loop with ``RLIMIT_AS`` cap and ``(sha256, fn)`` LRU cache."""
    _apply_worker_memory_limit(memory_headroom_bytes)
    compiled_cache: OrderedDict[tuple[str, str], Any] = OrderedDict()
    try:
        connection.send(("ready", None))
        while True:
            try:
                request = connection.recv()
            except EOFError:
                break
            if request is None:
                break
            kind = request[0]
            try:
                if kind == "call":
                    _, slot_name, slot_sha, function_name, payload, max_steps, timeout_s = request
                    cache_key = (slot_sha, function_name)
                    function = compiled_cache.get(cache_key)
                    if function is None:
                        connection.send(("cache_miss", None))
                        continue
                    compiled_cache.move_to_end(cache_key)
                elif kind == "load_and_call":
                    _, slot_name, slot_sha, code, function_name, payload, max_steps, timeout_s = request
                    cache_key = (slot_sha, function_name)
                    function = compiled_cache.get(cache_key)
                    if function is None:
                        function = _load_slot_function(code, slot_name, function_name)
                        compiled_cache[cache_key] = function
                        while len(compiled_cache) > _WORKER_CACHE_MAXSIZE:
                            compiled_cache.popitem(last=False)
                    else:
                        compiled_cache.move_to_end(cache_key)
                else:
                    connection.send(("error", f"unknown worker request {kind!r}"))
                    continue

                budget = _StepBudget(
                    slot_name=slot_name,
                    function_name=function_name,
                    max_steps=int(max_steps),
                    timeout_s=float(timeout_s),
                )
                token = _active_budget.set(budget)
                try:
                    result = function(_freeze_payload(payload))
                finally:
                    _active_budget.reset(token)
                connection.send(("ok", _unfreeze_result(result)))
            except SandboxTimeoutError as exc:
                connection.send(("timeout", str(exc)))
            except BaseException as exc:  # noqa: BLE001 - isolate all worker errors
                connection.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        try:
            connection.close()
        except OSError:
            pass


class _WorkerHandle:
    """One persistent isolated child process with a duplex pipe and LRU key index."""

    def __init__(self, context: Any, memory_headroom_bytes: int) -> None:
        parent_conn, child_conn = context.Pipe(duplex=True)
        self.connection = parent_conn
        self.known_keys: OrderedDict[tuple[str, str], None] = OrderedDict()
        self.process = context.Process(
            target=_persistent_worker_entry,
            args=(child_conn, memory_headroom_bytes),
            daemon=True,
        )
        self.process.start()
        child_conn.close()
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

    def remember_key(self, key: tuple[str, str]) -> None:
        self.known_keys[key] = None
        self.known_keys.move_to_end(key)
        while len(self.known_keys) > _WORKER_CACHE_MAXSIZE:
            self.known_keys.popitem(last=False)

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
    """Lazy, thread-safe pool of ``RLIMIT_AS``-capped isolated worker processes."""

    def __init__(
        self,
        max_workers: int = 8,
        memory_headroom_bytes: int = _WORKER_MEMORY_HEADROOM_BYTES,
    ) -> None:
        self._max_workers = max(1, int(max_workers))
        self._memory_headroom_bytes = int(memory_headroom_bytes)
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
        return _WorkerHandle(context, self._memory_headroom_bytes)

    def _release(self, worker: _WorkerHandle) -> None:
        if not worker.is_alive() or self._idle.qsize() >= self._max_workers:
            worker.close()
            return
        self._idle.put(worker)

    def call(
        self,
        slot_name: str,
        slot_sha: str,
        code: str,
        function_name: str,
        payload: Any,
        timeout_s: float,
        max_steps: int = _DEFAULT_MAX_STEPS,
    ) -> Any:
        worker = self._acquire()
        healthy = False
        cache_key = (slot_sha, function_name)
        try:
            if cache_key in worker.known_keys:
                worker.connection.send(
                    ("call", slot_name, slot_sha, function_name, payload, max_steps, timeout_s)
                )
            else:
                worker.connection.send(
                    (
                        "load_and_call",
                        slot_name,
                        slot_sha,
                        code,
                        function_name,
                        payload,
                        max_steps,
                        timeout_s,
                    )
                )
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

            if status == "cache_miss":
                worker.known_keys.pop(cache_key, None)
                worker.connection.send(
                    (
                        "load_and_call",
                        slot_name,
                        slot_sha,
                        code,
                        function_name,
                        payload,
                        max_steps,
                        timeout_s,
                    )
                )
                if not worker.connection.poll(timeout_s):
                    raise SandboxTimeoutError(
                        f"slot {slot_name!r} function {function_name!r} exceeded "
                        f"{timeout_s:.3f}s wall-clock budget",
                        slot_name=slot_name,
                        function_name=function_name,
                    )
                status, value = worker.connection.recv()

            healthy = True
            if status == "ok":
                worker.remember_key(cache_key)
                return value
            if status == "timeout":
                raise SandboxTimeoutError(
                    str(value),
                    slot_name=slot_name,
                    function_name=function_name,
                )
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


class SandboxedSlotRunner:
    """Validates and invokes sandboxed functions from an immutable slot map."""

    def __init__(
        self,
        slots: Mapping[str, str],
        *,
        expected_functions: Mapping[str, str] | None = None,
        slot_kinds: Mapping[str, SlotKind] | None = None,
        timeout_s: float = 1.0,
        max_steps: int = _DEFAULT_MAX_STEPS,
        validator: SandboxValidator | None = None,
        isolate_process: bool = False,
    ) -> None:
        self.slots: dict[str, str] = {str(key): str(value) for key, value in slots.items()}
        self.slot_kinds: dict[str, SlotKind] = {
            str(k): v for k, v in (slot_kinds or {}).items()
        }
        for key in self.slots:
            if key not in self.slot_kinds:
                inferred = infer_slot_kind(key)
                if inferred is not None:
                    self.slot_kinds[key] = inferred
        self._slot_hashes: dict[str, str] = {
            key: hashlib.sha256(val.encode("utf-8")).hexdigest()
            for key, val in self.slots.items()
        }
        self.timeout_s = float(timeout_s)
        self.max_steps = max(1, int(max_steps))
        self.validator = validator or SandboxValidator()
        self.isolate_process = bool(isolate_process)
        self.expected_functions: dict[str, str] = (
            {str(k): str(v) for k, v in expected_functions.items()} if expected_functions else {}
        )
        self._functions: dict[str, Any] = {}
        self._fn_lock = threading.Lock()
        self._validated = False
        self.validate_all()

    def _is_python_slot(self, slot_name: str) -> bool:
        return self.slot_kinds.get(slot_name) == "python"

    def validate_all(self) -> None:
        for slot_name, code in self.slots.items():
            if not self._is_python_slot(slot_name):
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
        if not self._is_python_slot(slot_name):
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
        with self._fn_lock:
            cached = self._functions.get(cache_key)
        if cached is not None:
            return cached
        code = self._require_slot(slot_name)
        if not self._validated:
            self._validate_slot(slot_name)
        function = _load_slot_function(code, slot_name, function_name)
        with self._fn_lock:
            self._functions[cache_key] = function
        return function

    def call(
        self,
        slot_name: str,
        function_name: str,
        payload: Any = None,
        *,
        timeout_s: float | None = None,
        max_steps: int | None = None,
        isolate_process: bool | None = None,
    ) -> Any:
        """Validate and invoke ``function_name`` from ``slot_name``."""
        effective_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        effective_steps = self.max_steps if max_steps is None else max(1, int(max_steps))
        if effective_timeout <= 0.0:
            raise ValueError("timeout_s must be > 0")
        if not self._validated:
            self.validate_all()
        code = self._require_slot(slot_name)
        use_subprocess = self.isolate_process if isolate_process is None else bool(isolate_process)

        if use_subprocess:
            return self._call_in_child(
                slot_name,
                self._slot_hashes[slot_name],
                code,
                function_name,
                payload,
                effective_timeout,
                effective_steps,
            )

        function = self._load_function(slot_name, function_name)
        budget = _StepBudget(
            slot_name=slot_name,
            function_name=function_name,
            max_steps=effective_steps,
            timeout_s=effective_timeout,
        )
        frozen_payload = _freeze_payload(payload)
        token = _active_budget.set(budget)
        try:
            return function(frozen_payload)
        except SandboxExecutionError:
            raise
        except BaseException as exc:  # noqa: BLE001
            raise SandboxExecutionError(
                f"slot {slot_name!r} function {function_name!r} failed: "
                f"{type(exc).__name__}: {exc}",
                slot_name=slot_name,
                function_name=function_name,
            ) from exc
        finally:
            _active_budget.reset(token)

    def _call_in_child(
        self,
        slot_name: str,
        slot_sha: str,
        code: str,
        function_name: str,
        payload: Any,
        timeout_s: float,
        max_steps: int,
    ) -> Any:
        return _GLOBAL_WORKER_POOL.call(
            slot_name,
            slot_sha,
            code,
            function_name,
            payload,
            timeout_s,
            max_steps,
        )

    def functions(self) -> tuple[str, ...]:
        return tuple(
            function
            for slot, function in self.expected_functions.items()
            if slot in self.slots and self._is_python_slot(slot)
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
    "bounded_num",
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
