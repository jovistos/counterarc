"""Rung-0 Behavioral Equivalence & Trace-Sensitivity Gate (zero LLM tokens).

Rejects AST-identical or payload-inert ``.py`` slot mutations in milliseconds
before any live API tokens are spent evaluating a candidate genome.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from counterarc.core.genome import (
    GenomeSchema,
    HarnessGenome,
    canonical_changed_slots,
    canonical_genome_hash,
    canonical_slot_hash,
    normalized_python_ast_hash,
)
from counterarc.core.sandbox import SandboxedSlotRunner, SandboxExecutionError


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
    return bool(lhs != rhs)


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
        schema: GenomeSchema,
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
        spec = self.schema.slot(slot_name)
        banked = self.payload_bank.get(slot_name)
        if banked:
            unwrapped: list[Mapping[str, Any]] = []
            for item in banked:
                inner = item.get("payload")
                if isinstance(inner, Mapping):
                    unwrapped.append(spec.normalize_payload(inner))
                else:
                    unwrapped.append(spec.normalize_payload(item))
            if unwrapped:
                return tuple(unwrapped)
        return tuple(spec.normalize_payload(sample) for sample in spec.contract_samples)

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
            spec = self.schema.slots.get(slot_name)
            is_py = (
                spec.is_python
                if spec is not None
                else (
                    candidate.slot_kinds.get(slot_name)
                    or parent.slot_kinds.get(slot_name)
                )
                == "python"
            )
            if is_py:
                if normalized_python_ast_hash(cand_text) != normalized_python_ast_hash(par_text):
                    changed_py.append(slot_name)
            else:
                if canonical_slot_hash(
                    slot_name, cand_text, kind="markdown"
                ) != canonical_slot_hash(slot_name, par_text, kind="markdown"):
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
                try:
                    par_out = parent_runner.call(slot_name, entrypoint, payload)
                except SandboxExecutionError:
                    par_out = None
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
                if par_out is None or _outputs_differ(par_out, cand_out, tol=self.tol):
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
