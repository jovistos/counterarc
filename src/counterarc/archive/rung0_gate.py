"""Rung-0 Behavioral Equivalence & Trace-Sensitivity Gate (zero LLM tokens).

Rejects AST-identical or payload-inert ``.py`` slot mutations in milliseconds
before any live API tokens are spent evaluating a candidate genome.
"""

from __future__ import annotations

import ast
import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from counterarc.core.genome_schema import DEFAULT_COGNITIVE_SCHEMA, GenomeSchema, HarnessGenome
from counterarc.core.sandbox import SandboxedSlotRunner, SandboxExecutionError


def normalized_python_ast_hash(source: str) -> str:
    """Hash Python source modulo comments, formatting, and docstrings."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return hashlib.sha256(source.encode("utf-8")).hexdigest()
    for node in ast.walk(tree):
        if isinstance(
            node,
            (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
        ):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:] or [ast.Pass()]
    dumped = ast.dump(tree, annotate_fields=True, include_attributes=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


def canonical_slot_hash(slot_name: str, source: str) -> str:
    """Computes a canonical digest for one slot (AST for ``.py``, stripped ws/comments for ``.md``)."""
    text = str(source)
    if slot_name.endswith(".py"):
        return normalized_python_ast_hash(text)
    stripped = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    lines = [
        line
        for line in stripped.splitlines()
        if not line.lstrip().startswith("# Reflection")
    ]
    normalized = " ".join("\n".join(lines).split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def canonical_changed_slots(
    candidate: HarnessGenome,
    baseline: HarnessGenome,
) -> list[str]:
    """Returns slot names whose canonical AST / stripped-comment hash differs."""
    return sorted(
        slot
        for slot in (set(candidate.slots) | set(baseline.slots))
        if canonical_slot_hash(slot, candidate.slots.get(slot, ""))
        != canonical_slot_hash(slot, baseline.slots.get(slot, ""))
    )


def canonical_genome_hash(genome: HarnessGenome) -> str:
    """Computes a canonical digest ignoring Python comments/docstrings and MD comments/ws."""
    hasher = hashlib.sha256()
    for slot_name in sorted(genome.slots):
        digest = canonical_slot_hash(slot_name, str(genome.slots[slot_name]))
        hasher.update(f"{slot_name}:{digest}\n".encode())
    return hasher.hexdigest()


def _outputs_differ(lhs: Any, rhs: Any, *, tol: float = 1e-6) -> bool:
    if isinstance(lhs, bool) or isinstance(rhs, bool):
        return bool(lhs) != bool(rhs)
    if isinstance(lhs, (int, float)) and isinstance(rhs, (int, float)):
        lf, rf = float(lhs), float(rhs)
        if math.isnan(lf) or math.isnan(rf):
            return math.isnan(lf) != math.isnan(rf)
        return abs(lf - rf) >= tol
    if isinstance(lhs, Mapping) and isinstance(rhs, Mapping):
        if set(lhs.keys()) != set(rhs.keys()):
            return True
        return any(_outputs_differ(lhs[k], rhs[k], tol=tol) for k in lhs)
    if isinstance(lhs, (list, tuple)) and isinstance(rhs, (list, tuple)):
        if len(lhs) != len(rhs):
            return True
        return any(_outputs_differ(a, b, tol=tol) for a, b in zip(lhs, rhs, strict=True))
    return lhs != rhs


@dataclass(frozen=True)
class Rung0Result:
    """Outcome of the zero-token behavioral equivalence screen."""

    passed: bool
    reason: str = ""
    canonical_hash: str = ""
    changed_slots: tuple[str, ...] = ()
    inert_slots: tuple[str, ...] = ()
    payload_diffs: Mapping[str, int] = field(default_factory=dict)


class Rung0BehavioralGate:
    """Screens candidate genomes against canonical AST hashes and sample payloads."""

    def __init__(
        self,
        *,
        schema: GenomeSchema = DEFAULT_COGNITIVE_SCHEMA,
        payload_bank: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
        tol: float = 1e-6,
        timeout_s: float = 0.25,
    ) -> None:
        self.schema = schema
        self.payload_bank: dict[str, tuple[Mapping[str, Any], ...]] = {
            str(slot): tuple(dict(p) for p in payloads)
            for slot, payloads in (payload_bank or {}).items()
        }
        self.tol = float(tol)
        self.timeout_s = float(timeout_s)

    def set_payload_bank(
        self,
        payload_bank: Mapping[str, Sequence[Mapping[str, Any]]] | None,
    ) -> None:
        """Replaces the cached payload bank (supports raw or OPE-wrapped entries)."""
        self.payload_bank = {
            str(slot): tuple(dict(p) for p in payloads if isinstance(p, Mapping))
            for slot, payloads in (payload_bank or {}).items()
        }

    def _payloads_for(self, slot_name: str) -> tuple[Mapping[str, Any], ...]:
        banked = self.payload_bank.get(slot_name)
        if banked:
            unwrapped: list[Mapping[str, Any]] = []
            for item in banked:
                inner = item.get("payload")
                if isinstance(inner, Mapping):
                    unwrapped.append(dict(inner))
                else:
                    unwrapped.append(dict(item))
            if unwrapped:
                return tuple(unwrapped)
        spec = self.schema.slot(slot_name)
        return tuple(dict(sample) for sample in spec.contract_samples)

    def check(
        self,
        parent: HarnessGenome,
        candidate: HarnessGenome,
        *,
        seen_hashes: set[str] | None = None,
    ) -> Rung0Result:
        parent_hash = canonical_genome_hash(parent)
        cand_hash = canonical_genome_hash(candidate)
        if cand_hash == parent_hash:
            return Rung0Result(
                passed=False,
                reason="canonical genome hash matches parent (no-op mutation)",
                canonical_hash=cand_hash,
            )
        if seen_hashes is not None and cand_hash in seen_hashes:
            return Rung0Result(
                passed=False,
                reason="canonical genome hash already evaluated in archive",
                canonical_hash=cand_hash,
            )

        changed_py: list[str] = []
        changed_md: list[str] = []
        for slot_name in sorted(candidate.slots):
            cand_text = str(candidate.slots.get(slot_name, ""))
            par_text = str(parent.slots.get(slot_name, ""))
            if slot_name.endswith(".py"):
                if normalized_python_ast_hash(cand_text) != normalized_python_ast_hash(par_text):
                    changed_py.append(slot_name)
            else:
                if " ".join(cand_text.split()) != " ".join(par_text.split()):
                    changed_md.append(slot_name)

        # Markdown-only mutations pass canonical dedup (behavioral diff needs an LLM).
        if not changed_py:
            return Rung0Result(
                passed=bool(changed_md),
                reason="" if changed_md else "no effective slot changes",
                canonical_hash=cand_hash,
                changed_slots=tuple(changed_md),
            )

        parent_runner = SandboxedSlotRunner(
            parent.slots,
            expected_functions=self.schema.expected_functions(),
            timeout_s=self.timeout_s,
        )
        cand_runner = SandboxedSlotRunner(
            candidate.slots,
            expected_functions=self.schema.expected_functions(),
            timeout_s=self.timeout_s,
        )

        payload_diffs: dict[str, int] = {}
        inert_slots: list[str] = []
        for slot_name in changed_py:
            spec = self.schema.slot(slot_name)
            entrypoint = spec.entrypoint
            if not entrypoint:
                continue
            payloads = self._payloads_for(slot_name)
            if not payloads:
                payload_diffs[slot_name] = 0
                continue
            diffs = 0
            for payload in payloads:
                par_out = parent_runner.call(slot_name, entrypoint, payload)
                try:
                    cand_out = cand_runner.call(slot_name, entrypoint, payload)
                except SandboxExecutionError as exc:
                    return Rung0Result(
                        passed=False,
                        reason=f"Rung-0 candidate crashed/timed out in slot {slot_name!r}: {exc}",
                        canonical_hash=cand_hash,
                        changed_slots=tuple((*changed_py, *changed_md)),
                        inert_slots=(slot_name,),
                        payload_diffs=payload_diffs,
                    )
                if _outputs_differ(par_out, cand_out, tol=self.tol):
                    diffs += 1
            payload_diffs[slot_name] = diffs
            if diffs == 0:
                inert_slots.append(slot_name)

        active_py = [slot for slot in changed_py if slot not in inert_slots]
        passed = bool(active_py or changed_md)
        reason = ""
        if not passed:
            reason = (
                f"Rung-0 rejected behaviorally inert Python slot(s): {inert_slots} "
                f"(0 payload diffs across contract/banked inputs)"
            )
        return Rung0Result(
            passed=passed,
            reason=reason,
            canonical_hash=cand_hash,
            changed_slots=tuple((*changed_py, *changed_md)),
            inert_slots=tuple(inert_slots),
            payload_diffs=payload_diffs,
        )


__all__ = [
    "Rung0BehavioralGate",
    "Rung0Result",
    "canonical_changed_slots",
    "canonical_genome_hash",
    "canonical_slot_hash",
]
