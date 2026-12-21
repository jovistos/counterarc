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
import signal
import threading
from collections.abc import Mapping, Sequence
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
    "belief_features.py": "extract_belief_features",
    "dominance_shield.py": "filter_dominated_actions",
    "rollout_scorer.py": "score_leaf_state",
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


def _safe_builtins() -> dict[str, Any]:
    result = {
        name: getattr(builtins, name)
        for name in _SAFE_BUILTIN_NAMES
        if hasattr(builtins, name)
    }
    result["__import__"] = _restricted_import
    return result


@dataclass(frozen=True)
class SandboxValidation:
    ok: bool
    errors: tuple[str, ...] = ()
    functions: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return self.ok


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
            if function_name.startswith("_"):
                errors.append(f"private function {function_name!r} is not allowed")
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
        """Run static validation plus a fast dummy-payload runtime smoke check.

        Catches NameError/KeyError/type bugs (such as typos inside pairwise
        loops of ``dominance_shield.py``) before an evolved slot enters the
        archive or triggers silent runtime fallbacks during evaluation.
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
            if slot_name == "belief_features.py":
                for sample in (
                    {
                        "action": "raise",
                        "actor_id": "p0",
                        "focal_id": "p1",
                        "legal_actions": ["call", "raise", "fold"],
                        "context": {"seen_actions": []},
                    },
                    {
                        "action": "call",
                        "actor_id": "p0",
                        "focal_id": "p1",
                        "legal_actions": ["call", "raise", "fold"],
                        "context": {"seen_actions": ["raise", "call"]},
                    },
                ):
                    out = runner.call(slot_name, required, sample, timeout_s=timeout_s)
                    if not isinstance(out, Mapping):
                        return SandboxValidation(
                            ok=False,
                            errors=(f"{slot_name}: expected dict return, got {type(out).__name__}",),
                            functions=validation.functions,
                        )
                    for key in ("public_weight", "strategic_weight"):
                        if key in out:
                            val = float(out[key])
                            if not math.isfinite(val) or val < 0.0:
                                return SandboxValidation(
                                    ok=False,
                                    errors=(f"{slot_name}: {key} must be finite >= 0.0, got {out[key]!r}",),
                                    functions=validation.functions,
                                )
            elif slot_name == "dominance_shield.py":
                sample_shield = {
                    "actions": [
                        {
                            "action_id": "act_a",
                            "total_value": 0.6,
                            "total_value_lower": 0.5,
                            "total_value_upper": 0.7,
                            "unconditional_signal": 0.2,
                            "unconditional_signal_lower": 0.1,
                            "unconditional_signal_upper": 0.3,
                            "continuation_value": 0.4,
                            "continuation_value_lower": 0.3,
                            "continuation_value_upper": 0.5,
                            "terminal_risk": 0.0,
                            "terminal_transition": False,
                            "catastrophic": False,
                        },
                        {
                            "action_id": "act_b",
                            "total_value": 0.4,
                            "total_value_lower": 0.3,
                            "total_value_upper": 0.5,
                            "unconditional_signal": 0.1,
                            "unconditional_signal_lower": 0.0,
                            "unconditional_signal_upper": 0.2,
                            "continuation_value": 0.3,
                            "continuation_value_lower": 0.2,
                            "continuation_value_upper": 0.4,
                            "terminal_risk": 0.0,
                            "terminal_transition": False,
                            "catastrophic": False,
                        },
                        {
                            "action_id": "act_bad",
                            "total_value": 0.1,
                            "total_value_lower": 0.0,
                            "total_value_upper": 0.2,
                            "unconditional_signal": 0.0,
                            "unconditional_signal_lower": 0.0,
                            "unconditional_signal_upper": 0.0,
                            "continuation_value": 0.0,
                            "continuation_value_lower": 0.0,
                            "continuation_value_upper": 0.0,
                            "terminal_risk": -1.0,
                            "terminal_transition": True,
                            "catastrophic": True,
                        },
                    ],
                    "objectives": [
                        "unconditional_signal",
                        "continuation_value",
                        "terminal_risk",
                    ],
                    "focal_id": "p0",
                }
                out = runner.call(slot_name, required, sample_shield, timeout_s=timeout_s)
                if not isinstance(out, Sequence) or isinstance(out, (str, bytes)):
                    return SandboxValidation(
                        ok=False,
                        errors=(f"{slot_name}: expected list[str] return, got {type(out).__name__}",),
                        functions=validation.functions,
                    )
                if not all(isinstance(item, str) for item in out):
                    return SandboxValidation(
                        ok=False,
                        errors=(f"{slot_name}: all returned action ids must be strings",),
                        functions=validation.functions,
                    )
                if "act_bad" in set(out):
                    return SandboxValidation(
                        ok=False,
                        errors=(f"{slot_name}: catastrophic action 'act_bad' was not pruned",),
                        functions=validation.functions,
                    )
            elif slot_name == "rollout_scorer.py":
                for sample_leaf in (
                    {
                        "leaf": {
                            "terminal": False,
                            "value": 0.6,
                            "confidence": 0.8,
                            "support": 1.0,
                            "risk": 0.15,
                        },
                        "branch": {"outcome": "continue", "probability": 0.5},
                        "action": "call",
                        "focal_id": "p0",
                    },
                    {
                        "leaf": {
                            "terminal": True,
                            "value": 1.0,
                            "confidence": 1.0,
                            "support": 1.0,
                            "risk": 0.0,
                        },
                        "branch": {"outcome": "done", "probability": 1.0},
                        "action": "fold",
                        "focal_id": "p0",
                    },
                ):
                    out = runner.call(slot_name, required, sample_leaf, timeout_s=timeout_s)
                    if isinstance(out, bool) or not isinstance(out, (int, float)):
                        return SandboxValidation(
                            ok=False,
                            errors=(f"{slot_name}: expected float return, got {type(out).__name__}",),
                            functions=validation.functions,
                        )
                    if not math.isfinite(float(out)):
                        return SandboxValidation(
                            ok=False,
                            errors=(f"{slot_name}: returned non-finite value {out!r}",),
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
]
