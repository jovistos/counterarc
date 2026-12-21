"""Architecture boundary tests for CounterArc.

These tests are intentionally static: they fail before an accidental import or
domain string can become a runtime dependency.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "counterarc"
AVALON_ROOT = SRC / "plugins" / "avalon"
WDIP_ROOT = SRC / "plugins" / "welfare_diplomacy"
GEPA_ADAPTER = SRC / "optimizers" / "gepa_backend.py"

# Assembled from fragments so this boundary test does not itself contain the
# literals it is meant to keep out of the rest of the source tree.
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
    r"\b(" + "|".join(AVALON_DOMAIN_TERMS) + r")\b",
    re.IGNORECASE,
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
    r"\b(" + "|".join(WDIP_DOMAIN_TERMS) + r")\b",
    re.IGNORECASE,
)
TIMELINE_STORE_RE = re.compile(r"\btimeline\.store\b")


def _python_files() -> list[Path]:
    return sorted(path for path in SRC.rglob("*.py") if "__pycache__" not in path.parts)


def _is_avalon_plugin(path: Path) -> bool:
    return AVALON_ROOT in path.parents or path == AVALON_ROOT


def _import_roots(tree: ast.AST) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                continue
            if node.module:
                roots.add(node.module.split(".", 1)[0])
    return roots


def test_zero_gepa_imports_outside_adapter() -> None:
    offenders: list[str] = []
    adapter_exists = GEPA_ADAPTER.exists()
    for path in _python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        if "gepa" not in _import_roots(tree):
            continue
        if not adapter_exists or path != GEPA_ADAPTER:
            offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, f"gepa imports belong only in {GEPA_ADAPTER}: {offenders}"


def test_zero_avalon_domain_strings_outside_plugin() -> None:
    offenders: list[str] = []
    for path in _python_files():
        if _is_avalon_plugin(path):
            continue
        text = path.read_text(encoding="utf-8")
        for match in AVALON_DOMAIN_RE.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            offenders.append(f"{path.relative_to(ROOT)}:{line}: {match.group(0)}")
    assert not offenders, "Avalon domain vocabulary leaked outside plugins/avalon:\n" + "\n".join(
        offenders
    )


def test_zero_welfare_diplomacy_domain_strings_outside_plugin() -> None:
    offenders: list[str] = []
    for path in _python_files():
        if WDIP_ROOT in path.parents or path == WDIP_ROOT:
            continue
        text = path.read_text(encoding="utf-8")
        for match in WDIP_DOMAIN_RE.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            offenders.append(f"{path.relative_to(ROOT)}:{line}: {match.group(0)}")
    assert (
        not offenders
    ), "Welfare Diplomacy domain vocabulary leaked outside plugins/welfare_diplomacy:\n" + "\n".join(
        offenders
    )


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


def test_runtime_never_imports_environment_plugins() -> None:
    runtime_root = SRC / "runtime"
    offenders: list[str] = []
    for path in sorted(runtime_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "plugins." in alias.name or alias.name.endswith(".plugins"):
                        offenders.append(f"{path.relative_to(ROOT)}: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if "plugins." in module or module.endswith(".plugins"):
                    offenders.append(f"{path.relative_to(ROOT)}: {module}")
    assert not offenders, f"runtime must stay environment-agnostic: {offenders}"


def test_public_core_does_not_export_domain_types() -> None:
    import counterarc

    exported = " ".join(getattr(counterarc, "__all__", ())).lower()
    assert not AVALON_DOMAIN_RE.search(exported)


@pytest.mark.parametrize(
    "source,expected",
    [
        ("def extract_belief_features(payload):\n    return {}\n", True),
        ("import os\ndef extract_belief_features(payload):\n    return {}\n", False),
        ("def extract_belief_features(payload):\n    return open(payload)\n", False),
    ],
)
def test_validator_smoke(source: str, expected: bool) -> None:
    from counterarc.core.sandbox import SandboxValidator

    result = SandboxValidator().validate(source)
    assert result.ok is expected
