"""Static architecture-boundary tests for CounterArc v2.

These tests fail before an accidental import, domain string, or optional-method
tunnel can become a runtime dependency.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "counterarc"
AVALON_ROOT = SRC / "plugins" / "avalon"
WELFARE_ROOT = SRC / "plugins" / "welfare_diplomacy"
GEPA_ADAPTER = SRC / "optimizers" / "gepa_backend.py"

# Assembled from fragments so this test does not itself contain the literals
# it is meant to keep out of the rest of the source tree.
AVALON_DOMAIN_TERMS = tuple(
    "".join(parts)
    for parts in (
        ("mer", "lin"),
        ("mor", "gana"),
        ("mor", "dred"),
        ("ober", "on"),
        ("perci", "val"),
        ("assa", "ssin"),
        ("quest", "_leader"),
    )
)
AVALON_DOMAIN_RE = re.compile(
    r"\b(" + "|".join(AVALON_DOMAIN_TERMS) + r")\b", re.IGNORECASE
)
WDIP_DOMAIN_TERMS = tuple(
    "".join(parts)
    for parts in (
        ("welfare", "_points"),
        ("root_nash", "_welfare"),
        ("szyk", "man"),
        ("cabinet", "_directive"),
        ("supply", "_centers"),
    )
)
WDIP_DOMAIN_RE = re.compile(
    r"\b(" + "|".join(WDIP_DOMAIN_TERMS) + r")\b", re.IGNORECASE
)
TIMELINE_STORE_RE = re.compile(r"\btimeline\.store\b")

PUBLIC_CANONARC_SUBPACKAGES = frozenset(
    {
        "bible",
        "embedders",
        "engine",
        "epistemics",
        "extractors",
        "hooks",
        "keys",
        "models",
        "observability",
        "policy",
        "presets",
        "store",
        "tom",
        "verify",
        "voice",
        "workflows",
    }
)


def _python_files() -> list[Path]:
    return sorted(path for path in SRC.rglob("*.py") if "__pycache__" not in path.parts)


def _is_avalon(path: Path) -> bool:
    return AVALON_ROOT in path.parents or path == AVALON_ROOT


def _is_welfare(path: Path) -> bool:
    return WELFARE_ROOT in path.parents or path == WELFARE_ROOT


def _module_name(path: Path) -> str:
    rel = path.relative_to(SRC).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return "counterarc" if not parts else "counterarc." + ".".join(parts)


def _package_name(path: Path) -> str:
    if path.name == "__init__.py":
        return _module_name(path)
    return _module_name(path).rpartition(".")[0]


def _resolve_import(node: ast.ImportFrom, package: str) -> tuple[str, ...]:
    if node.level == 0:
        return (node.module or "",)
    package_parts = package.split(".") if package else []
    # ``from .x`` is relative to the current package; level 2 goes one up.
    ascend = max(0, node.level - 1)
    if ascend:
        package_parts = package_parts[: max(0, len(package_parts) - ascend)]
    module = node.module or ""
    resolved = ".".join(part for part in (*package_parts, module) if part)
    return (resolved,)


def _imports(tree: ast.AST, package: str) -> list[str]:
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.extend(_resolve_import(node, package))
    return found


def _matches(module: str, allowed: str) -> bool:
    return module == allowed or module.startswith(allowed + ".")


def _allowed_prefixes(path: Path) -> set[str] | None:
    rel = path.relative_to(SRC).parts
    if len(rel) == 1:
        # The package-root facade re-exports every public layer.
        return None
    top = rel[0]
    if top == "core":
        return {"counterarc.core"}
    if top == "runtime":
        return {"counterarc.core", "counterarc.runtime"}
    if top == "league":
        return {"counterarc.core", "counterarc.league"}
    if top == "critic":
        return {"counterarc.core", "counterarc.critic"}
    if top == "archive":
        return {"counterarc.core", "counterarc.critic", "counterarc.archive"}
    if top == "optimizers":
        name = rel[-1]
        base = {"counterarc.core", "counterarc.archive"}
        if name == "gepa_backend.py":
            return base | {"counterarc.optimizers", "gepa"}
        if name == "protocol.py":
            return base | {"counterarc.optimizers.protocol"}
        if name == "local_pareto.py":
            return base | {"counterarc.optimizers.protocol"}
        return base | {"counterarc.optimizers"}
    if top == "suite":
        return {
            "counterarc.core",
            "counterarc.runtime",
            "counterarc.league",
            "counterarc.critic",
            "counterarc.archive",
            "counterarc.optimizers",
            "counterarc.suite",
        }
    if top == "plugins":
        env = rel[1] if len(rel) > 2 else ""
        own = f"counterarc.plugins.{env}" if env else "counterarc.plugins"
        if rel[-1] == "package.py":
            return {"counterarc.core", "counterarc.suite", own}
        return {"counterarc.core", own}
    if top == "cli.py":
        return {
            "counterarc.core",
            "counterarc.archive",
            "counterarc.optimizers",
            "counterarc.suite",
        }
    return set()


def _getattr_exempt(path: Path) -> bool:
    rel = path.relative_to(SRC).parts
    # Sanitizers are intentionally untouched vendored repairs and use getattr
    # for tolerant scorecard/context access. Every other module is reflection-free.
    return rel[0] == "plugins" and rel[-1] == "sanitizer.py"


def test_strict_five_layer_import_dag() -> None:
    offenders: list[str] = []
    for path in _python_files():
        allowed = _allowed_prefixes(path)
        if allowed is None:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for module in _imports(tree, _package_name(path)):
            if not module.startswith("counterarc"):
                continue
            if not any(_matches(module, prefix) for prefix in allowed):
                offenders.append(
                    f"{path.relative_to(ROOT)} imports {module} (allowed: {sorted(allowed)})"
                )
    assert not offenders, "CounterArc import DAG violation:\n" + "\n".join(offenders)


def test_zero_gepa_imports_outside_adapter() -> None:
    offenders: list[str] = []
    for path in _python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        modules = _imports(tree, _package_name(path))
        if not any(module == "gepa" or module.startswith("gepa.") for module in modules):
            continue
        if path != GEPA_ADAPTER:
            offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, f"gepa imports belong only in {GEPA_ADAPTER}: {offenders}"


def test_zero_avalon_domain_strings_outside_plugin() -> None:
    offenders: list[str] = []
    for path in _python_files():
        if _is_avalon(path):
            continue
        text = path.read_text(encoding="utf-8")
        for match in AVALON_DOMAIN_RE.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            offenders.append(f"{path.relative_to(ROOT)}:{line}: {match.group(0)}")
    assert not offenders, "Avalon domain vocabulary leaked:\n" + "\n".join(offenders)


def test_zero_welfare_diplomacy_domain_strings_outside_plugin() -> None:
    offenders: list[str] = []
    for path in _python_files():
        if _is_welfare(path):
            continue
        text = path.read_text(encoding="utf-8")
        for match in WDIP_DOMAIN_RE.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            offenders.append(f"{path.relative_to(ROOT)}:{line}: {match.group(0)}")
    assert not offenders, "Welfare Diplomacy domain vocabulary leaked:\n" + "\n".join(
        offenders
    )


def test_zero_manichean_label_strings_outside_avalon() -> None:
    offenders: list[str] = []
    for path in _python_files():
        if _is_avalon(path):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value.strip().lower() in {"good", "evil"}:
                    offenders.append(
                        f"{path.relative_to(ROOT)}:{getattr(node, 'lineno', '?')}: {node.value!r}"
                    )
    assert not offenders, "Manichean good/evil labels leaked:\n" + "\n".join(offenders)


def test_zero_getattr_port_tunnels() -> None:
    offenders: list[str] = []
    for path in _python_files():
        if _getattr_exempt(path):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
            ):
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}: getattr(...)")
    assert not offenders, "Optional-method port tunnels found:\n" + "\n".join(offenders)


def test_zero_inspect_signature_port_tunnels() -> None:
    offenders: list[str] = []
    for path in _python_files():
        text = path.read_text(encoding="utf-8")
        if "inspect.signature" in text:
            offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, f"inspect.signature port tunnels found: {offenders}"


def test_zero_private_canonarc_internal_access() -> None:
    offenders: list[str] = []
    for path in _python_files():
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "_runtime":
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}: ._runtime")
        if TIMELINE_STORE_RE.search(text):
            offenders.append(f"{path.relative_to(ROOT)}: timeline.store access")
    assert not offenders, "Private canonarc access found:\n" + "\n".join(offenders)


def test_only_public_canonarc_subpackages_are_imported() -> None:
    offenders: list[str] = []
    for path in _python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for module in _imports(tree, _package_name(path)):
            if not module.startswith("canonarc"):
                continue
            parts = module.split(".")
            if len(parts) == 1:
                continue
            if parts[1].startswith("_") or parts[1] not in PUBLIC_CANONARC_SUBPACKAGES:
                offenders.append(f"{path.relative_to(ROOT)} imports {module}")
    assert not offenders, "Non-public canonarc imports found:\n" + "\n".join(offenders)


def test_runtime_never_imports_environment_plugins() -> None:
    offenders: list[str] = []
    for path in sorted((SRC / "runtime").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for module in _imports(tree, _package_name(path)):
            if module == "counterarc.plugins" or module.startswith("counterarc.plugins."):
                offenders.append(f"{path.relative_to(ROOT)}: {module}")
    assert not offenders, f"runtime must stay environment-agnostic: {offenders}"


def test_public_core_does_not_export_domain_types() -> None:
    import counterarc
    import counterarc.core

    for module in (counterarc, counterarc.core):
        exported = " ".join(str(name) for name in getattr(module, "__all__", ())).lower()
        assert not AVALON_DOMAIN_RE.search(exported)
        assert not WDIP_DOMAIN_RE.search(exported)


@pytest.mark.parametrize(
    "source,expected",
    [
        ("def modulate_observation(payload):\n    return {}\n", True),
        ("import os\ndef modulate_observation(payload):\n    return {}\n", False),
        ("def modulate_observation(payload):\n    return open(payload)\n", False),
    ],
)
def test_validator_smoke(source: str, expected: bool) -> None:
    from counterarc.core.sandbox import SandboxValidator

    result = SandboxValidator().validate(source)
    assert result.ok is expected
