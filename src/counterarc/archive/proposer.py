"""Archive-grounded reflective proposer.

Combines critic cases with bounded read-only inspection of the Meta-Harness
archive and asks an LLM for full replacement slots. Every Python proposal is
validated through ``SandboxValidator`` and ``Rung0BehavioralGate`` before being
returned. Per-call read budgets and archive overrides are strictly call-local
(stateless across concurrent ``propose`` invocations).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from counterarc.core.genome import (
    GenomeSchema,
    HarnessGenome,
    ReflectiveCase,
    SlotSpec,
    normalized_python_ast_hash,
)
from counterarc.core.json_parse import extract_first_json_object
from counterarc.core.ports import ProposalBatch
from counterarc.core.sandbox import (
    SandboxValidator,
    extract_slot_params,
    replace_slot_params,
)

from .rung0_gate import Rung0BehavioralGate
from .store import TraceArchive


@runtime_checkable
class _StubAwareClient(Protocol):
    is_stub: bool


def _truncate(value: str, limit: int) -> str:
    text = str(value)
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 32)] + "\n...[truncated]..."


class _ArchiveReadSession:
    """Per-call bounded read-only archive cursor (keeps proposer stateless)."""

    def __init__(self, archive: TraceArchive | None, max_reads: int) -> None:
        self.archive = archive
        self.max_reads = max(0, int(max_reads))
        self.reads_used = 0

    def _consume(self) -> bool:
        if self.archive is None or self.reads_used >= self.max_reads:
            return False
        self.reads_used += 1
        return True

    def list_pareto_elites(self, *, limit: int = 5) -> list[dict[str, Any]]:
        if not self._consume() or self.archive is None:
            return []
        return self.archive.list_pareto_elites(limit=limit)

    def diff_genomes(self, candidate_a: str, candidate_b: str) -> dict[str, str]:
        if not self._consume() or self.archive is None:
            return {}
        try:
            return self.archive.diff_genomes(candidate_a, candidate_b)
        except (FileNotFoundError, KeyError, ValueError):
            return {}

    def read_failure_turning_points(
        self, candidate_id: str, *, limit: int = 8
    ) -> tuple[dict[str, Any], ...]:
        if not self._consume() or self.archive is None:
            return ()
        return self.archive.read_failure_turning_points(candidate_id, limit=limit)


class MetaHarnessProposer:
    """Stateless reflective mutation proposer with bounded per-call archive inspection."""

    def __init__(
        self,
        client: Any | None = None,
        *,
        schema: GenomeSchema,
        sandbox: SandboxValidator | None = None,
        domain_brief: str | None = None,
        max_attempts: int = 2,
        max_archive_reads: int = 6,
        max_slot_chars: int = 8_000,
        max_case_chars: int = 650,
        max_tokens: int | None = 4096,
        rung0_gate: Rung0BehavioralGate | None = None,
    ) -> None:
        self.client = client
        self.sandbox = sandbox or SandboxValidator()
        self.schema = schema
        self.domain_brief = str(domain_brief).strip() if domain_brief else None
        self.max_attempts = max(1, int(max_attempts))
        self.max_archive_reads = max(0, int(max_archive_reads))
        self.max_slot_chars = int(max_slot_chars)
        self.max_case_chars = int(max_case_chars)
        self.max_tokens = max_tokens
        self._explicit_rung0_gate = rung0_gate
        self._rung0_tol = float(rung0_gate.tol) if rung0_gate is not None else 1e-6
        self._rung0_timeout_s = (
            float(rung0_gate.timeout_s) if rung0_gate is not None else 0.75
        )

    def effective_rung0_gate(
        self, archive: TraceArchive | None = None
    ) -> Rung0BehavioralGate:
        """Builds a fresh per-call Rung-0 gate backed by the latest payload bank."""
        if self._explicit_rung0_gate is not None:
            return self._explicit_rung0_gate
        payload_bank: dict[str, Any] = {}
        if archive is not None:
            try:
                payload_bank = dict(archive.read_payload_bank())
            except (OSError, ValueError):
                payload_bank = {}
        return Rung0BehavioralGate(
            schema=self.schema,
            payload_bank=payload_bank,
            tol=self._rung0_tol,
            timeout_s=self._rung0_timeout_s,
        )

    @property
    def rung0_gate(self) -> Rung0BehavioralGate:
        """Stateless Rung-0 gate view (call ``effective_rung0_gate(archive)`` with an archive)."""
        return self.effective_rung0_gate()

    # -- Signatures and archive memory --------------------------------
    def _signature(
        self,
        genome: HarnessGenome,
        proposals: Mapping[str, str],
        target_slots: Sequence[str],
    ) -> str:
        digest = hashlib.sha1()
        digest.update(genome.genome_hash.encode())
        slots = tuple(sorted(target_slots)) if target_slots else tuple(sorted(proposals))
        for slot in slots:
            digest.update(b"\0")
            digest.update(str(slot).encode())
            digest.update(b"\0")
            digest.update(str(proposals.get(slot, "")).encode())
        return digest.hexdigest()

    def mark_rejected(
        self,
        genome: HarnessGenome,
        updates: Mapping[str, str],
        target_slots: Sequence[str] = (),
        *,
        reason: str = "",
        metadata: Mapping[str, Any] | None = None,
        archive: TraceArchive | None = None,
    ) -> str:
        slots = tuple(target_slots) if target_slots else tuple(sorted(updates))
        signature = self._signature(genome, updates, slots)
        meta = dict(metadata or {})
        if reason and "reason" not in meta:
            meta["reason"] = str(reason)
        if archive is not None:
            archive.record_rejected_diff(signature, metadata=meta)
        return signature

    # -- Prompt builders ------------------------------------------------
    def _archive_context(
        self,
        genome: HarnessGenome,
        session: _ArchiveReadSession,
    ) -> str:
        lines: list[str] = ["READ-ONLY ARCHIVE INSPECTION:"]
        elites = session.list_pareto_elites(limit=4)
        if not elites:
            lines.append("- No archived Pareto elites are available.")
            return "\n".join(lines)
        for entry in elites:
            lines.append(
                "- {cid}: objectives={objectives} score={score}".format(
                    cid=entry.get("candidate_id"),
                    objectives=entry.get("objectives"),
                    score=entry.get("primary_score"),
                )
            )
        top = elites[0]
        active_archive = session.archive
        current_candidate = (
            active_archive.find_candidate_for_genome(genome.genome_id)
            if active_archive is not None
            else None
        )
        try:
            if current_candidate and top.get("candidate_id"):
                diffs = session.diff_genomes(
                    str(current_candidate), str(top.get("candidate_id"))
                )
                for slot, diff in list(diffs.items())[:2]:
                    lines.append(
                        f"- Diff {current_candidate} -> {top.get('candidate_id')} ({slot}):"
                    )
                    lines.append(_truncate(diff, 900))
            target_cid = str(current_candidate or top.get("candidate_id"))
            turning = session.read_failure_turning_points(target_cid, limit=5)
            for case in turning:
                lines.append(
                    f"- Turning case {case.get('case_id')}: "
                    f"{_truncate(str(case.get('summary', '')), 220)}"
                )
            if active_archive is not None:
                try:
                    row = active_archive.candidate_record(target_cid)
                except KeyError:
                    row = None
                if row is not None:
                    meta = dict(row.get("metadata") or {})
                    if (
                        "llm_selector_invocation_rate" in meta
                        or "mean_frontier_size" in meta
                    ):
                        llm_rate = float(meta.get("llm_selector_invocation_rate", 0.0))
                        mean_f = float(meta.get("mean_frontier_size", 0.0))
                        lines.append(
                            f"- Telemetry: llm_selector_invocation_rate={llm_rate:.3f}, "
                            f"mean_frontier_size={mean_f:.2f}"
                        )
        except (FileNotFoundError, KeyError, ValueError):
            pass
        return "\n".join(lines)

    def _cases_by_slot(
        self, cases: Sequence[ReflectiveCase]
    ) -> dict[str, list[ReflectiveCase]]:
        grouped: dict[str, list[ReflectiveCase]] = {}
        for case in cases:
            grouped.setdefault(case.resolved_slot(self.schema), []).append(case)
        return grouped

    def _build_prompt(
        self,
        genome: HarnessGenome,
        cases: Sequence[ReflectiveCase],
        target_slots: Sequence[str],
        generation: int,
        session: _ArchiveReadSession,
    ) -> str:
        grouped = self._cases_by_slot(cases)
        sections: list[str] = [
            f"Generation: {int(generation)}",
            "You are improving an immutable harness genome. Return full replacement",
            "text for each requested component. Do not invent new component names.",
            "Make substantive, causally motivated improvements rather than cosmetic refactors.",
            "For Python slots that define top-level PARAMS and PARAM_BOUNDS dicts, preserve both dicts "
            "and keep every PARAMS value strictly within its PARAM_BOUNDS.",
            "Python slots must remain pure, stateless functions (no I/O, system imports, classes, decorators, "
            "getattr/setattr, dunder __ names, or private attribute access like obj._x) with the required function name:",
            ", ".join(
                f"{slot} -> {self.schema.slot(slot).entrypoint}"
                for slot in target_slots
                if slot in self.schema.slots and self.schema.slot(slot).entrypoint
            )
            or "(markdown components only)",
            "",
            "HARNESS ARCHITECTURE:",
            self.schema.architecture_overview,
        ]
        if self.domain_brief:
            sections.extend(
                [
                    "",
                    "ENVIRONMENT & OBJECTIVE BRIEF:",
                    self.domain_brief,
                ]
            )
        sections.extend(["", "COMPONENT CONTRACTS:"])
        for slot in target_slots:
            if slot in self.schema.slots:
                spec = self.schema.slot(slot)
                if spec.contract_doc:
                    sections.append(f"--- contract for {slot} ---")
                    sections.append(spec.contract_doc)
        sections.extend(["", "CURRENT COMPONENTS:"])
        for slot in target_slots:
            sections.append(f"--- {slot} ---")
            sections.append(_truncate(genome.slots.get(slot, ""), self.max_slot_chars))
        sections.append("")
        sections.append("REFLECTIVE FAILURE CASES:")
        for slot in target_slots:
            slot_cases = grouped.get(slot, [])
            if not slot_cases and cases:
                sections.append(
                    f"--- cases for {slot} (0 direct; showing top {min(4, len(cases))} batch failures) ---"
                )
                slot_cases = sorted(cases, key=lambda item: -item.severity)[:4]
            else:
                sections.append(f"--- cases for {slot} ({len(slot_cases)}) ---")
            for case in slot_cases[:12]:
                sections.append(
                    _truncate(
                        f"[{case.category}] step={case.step} severity={case.severity:.2f} "
                        f"{case.summary}",
                        self.max_case_chars,
                    )
                )
                for evidence in case.evidence[:4]:
                    sections.append("  evidence: " + _truncate(evidence, 520))
        sections.append("")
        sections.append(self._archive_context(genome, session))
        sections.append("")
        sections.append(
            "Return only one JSON object mapping each requested component name to its "
            "complete new text. Preserve every public verification/sandbox constraint."
        )
        return "\n".join(sections)

    # -- LLM call -------------------------------------------------------
    def _call_model(self, prompt: str) -> Mapping[str, Any] | None:
        if self.client is None:
            return None
        try:
            with self.client.stage("proposal"):
                raw_content, _usage = self.client.call_json_api(
                    prompt,
                    system_prompt=(
                        "You are a reflective harness engineer. Improve only the "
                        "requested components and return strict JSON."
                    ),
                    temperature=0.2,
                    max_tokens=self.max_tokens,
                )
        except Exception:  # noqa: BLE001 - fallback mutation must remain available
            return None
        payload = extract_first_json_object(str(raw_content))
        if not isinstance(payload, Mapping):
            return None
        for key in ("proposals", "slots", "updates", "components"):
            nested = payload.get(key)
            if isinstance(nested, Mapping):
                return nested
        return payload

    # -- Deterministic fallback ----------------------------------------
    def _fallback(
        self,
        genome: HarnessGenome,
        cases: Sequence[ReflectiveCase],
        target_slots: Sequence[str],
        generation: int,
    ) -> dict[str, str]:
        grouped = self._cases_by_slot(cases)
        result: dict[str, str] = {}
        for slot in target_slots:
            current = str(genome.slots.get(slot, ""))
            slot_cases = grouped.get(slot, [])
            spec = self.schema.slots.get(slot)
            is_markdown = (
                spec.kind == "markdown"
                if spec is not None
                else genome.slot_kinds.get(slot) == "markdown"
            )
            if is_markdown:
                lesson = (
                    _truncate(slot_cases[0].summary, 180)
                    if slot_cases
                    else "Keep public claims grounded in verifiable evidence."
                )
                result[slot] = (
                    current.rstrip()
                    + f"\n\n- Reflection {int(generation)}: {lesson}\n"
                )
            else:
                extracted = extract_slot_params(current)
                if extracted is not None:
                    params, bounds = extracted
                    gen = max(1, int(generation) + 1)

                    def _vdc(index: int, base: int) -> float:
                        f = 1.0
                        r = 0.0
                        n = index
                        while n > 0:
                            f /= float(base)
                            r += f * float(n % base)
                            n //= base
                        return r

                    primes = (
                        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53
                    )
                    updated_params: dict[str, float] = {}
                    for dim, (key, val) in enumerate(params.items()):
                        lo, hi = bounds[key]
                        span = max(0.0, hi - lo)
                        if span <= 0.0:
                            updated_params[key] = val
                            continue
                        u = _vdc(gen + dim * 7, primes[dim % len(primes)])
                        step = (u - 0.5) * 0.25 * span
                        updated_params[key] = max(lo, min(hi, val + step))
                    candidate = replace_slot_params(current, updated_params)
                    if (
                        candidate != current
                        and normalized_python_ast_hash(candidate)
                        != normalized_python_ast_hash(current)
                    ):
                        result[slot] = candidate
                        continue

                def _bump_float(match: re.Match[str]) -> str:
                    val = float(match.group(0))
                    if val == 0.0:
                        return match.group(0)
                    delta = 0.01 * ((int(generation) % 5) + 1)
                    sign = 1.0 if (int(generation) % 2 == 0) else -1.0
                    updated = val * (1.0 + sign * delta)
                    return f"{updated:.6f}"

                perturbed = re.sub(
                    r"(?<![A-Za-z0-9_])0?\.\d+(?![A-Za-z0-9_])",
                    _bump_float,
                    current,
                    count=1,
                )
                if (
                    perturbed != current
                    and normalized_python_ast_hash(perturbed)
                    != normalized_python_ast_hash(current)
                ):
                    result[slot] = perturbed
        return result

    def _validate_slot(self, slot: str, text: str) -> tuple[bool, tuple[str, ...]]:
        spec: SlotSpec = self.schema.slot(slot)
        if spec.kind == "markdown":
            if text.strip():
                return True, ()
            return False, ("markdown slot must be non-empty",)
        validation = self.sandbox.validate_runtime(spec, text)
        return bool(validation.ok), tuple(validation.errors)

    def _validate(self, slot: str, text: str) -> bool:
        ok, _ = self._validate_slot(slot, text)
        return ok

    def _clean_proposals(
        self,
        genome: HarnessGenome,
        raw: Mapping[str, Any] | None,
        target_slots: Sequence[str],
    ) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
        validation_errors: dict[str, tuple[str, ...]] = {}
        if not raw:
            return {}, validation_errors
        proposals: dict[str, str] = {}
        for slot in target_slots:
            value = raw.get(slot)
            if isinstance(value, Mapping):
                value = value.get("text", value.get("content", ""))
            if not isinstance(value, str):
                continue
            candidate = value.strip("\n")
            current = str(genome.slots.get(slot, ""))
            if not candidate or candidate == current:
                continue
            spec = self.schema.slots.get(slot)
            is_py = (
                spec.is_python
                if spec is not None
                else genome.slot_kinds.get(slot) == "python"
            )
            if (
                is_py
                and normalized_python_ast_hash(candidate)
                == normalized_python_ast_hash(current)
            ):
                validation_errors[slot] = (
                    "no-op Python mutation: normalized AST is identical to parent",
                )
                continue
            ok, errors = self._validate_slot(slot, candidate)
            if ok:
                proposals[slot] = candidate
            elif errors:
                validation_errors[slot] = errors
        return proposals, validation_errors

    # -- Public API -----------------------------------------------------
    def propose(
        self,
        genome: HarnessGenome | Mapping[str, Any],
        cases: Sequence[ReflectiveCase | Mapping[str, Any]] = (),
        target_slots: Sequence[str] | None = None,
        generation: int = 0,
        *,
        metadata: Mapping[str, Any] | None = None,
        archive: TraceArchive | None = None,
    ) -> ProposalBatch:
        """Stateless proposal call returning validated updates plus per-slot errors."""
        session = _ArchiveReadSession(archive, self.max_archive_reads)
        rejected = set(archive.rejected_signatures()) if archive is not None else set()

        gate = self.effective_rung0_gate(archive)

        active_genome = (
            genome
            if isinstance(genome, HarnessGenome)
            else HarnessGenome.model_validate(genome)
        )
        active_slots = (
            tuple(str(slot) for slot in (target_slots or ()))
            or self.schema.slot_names()
        )
        clean_cases = tuple(
            case
            if isinstance(case, ReflectiveCase)
            else ReflectiveCase.model_validate(case)
            for case in cases
        )
        prompt = self._build_prompt(
            active_genome, clean_cases, active_slots, generation, session
        )
        if metadata:
            prompt += "\nCONTEXT: " + _truncate(
                json.dumps(dict(metadata), sort_keys=True), 1200
            )
        accumulated: dict[str, str] = {}
        remaining_slots: tuple[str, ...] = active_slots
        last_errors: dict[str, tuple[str, ...]] = {}
        seen_hashes = archive.seen_hashes() if archive is not None else None

        for attempt in range(self.max_attempts):
            attempt_prompt = prompt
            if last_errors:
                err_lines = [
                    f"- {slot}: {'; '.join(errs)}"
                    for slot, errs in last_errors.items()
                ]
                attempt_prompt = (
                    prompt
                    + "\n\nPREVIOUS ATTEMPT FAILED VALIDATION (fix and return the failed slots):\n"
                    + "\n".join(err_lines)
                )
            raw = self._call_model(attempt_prompt)
            proposals, attempt_errors = self._clean_proposals(
                active_genome, raw, remaining_slots
            )
            last_errors = attempt_errors
            accumulated.update(proposals)
            failed_slots = tuple(
                slot for slot in remaining_slots if slot in last_errors
            )
            if failed_slots and (attempt + 1) < self.max_attempts:
                remaining_slots = failed_slots
                continue
            if not accumulated:
                continue
            signature = self._signature(active_genome, accumulated, active_slots)
            if signature in rejected:
                accumulated.clear()
                remaining_slots = active_slots
                continue
            cand_genome = active_genome.with_slots(
                accumulated,
                genome_id=f"{active_genome.genome_id}-rung0",
                generation=generation + 1,
            )
            rung0 = gate.check(active_genome, cand_genome, seen_hashes=seen_hashes)
            if not rung0.passed:
                for inert in rung0.inert_slots or remaining_slots:
                    last_errors[inert] = (rung0.reason,)
                if (attempt + 1) < self.max_attempts:
                    remaining_slots = tuple(rung0.inert_slots or remaining_slots)
                    for inert in remaining_slots:
                        accumulated.pop(inert, None)
                    continue
                return ProposalBatch(updates={}, validation_errors=last_errors)
            return ProposalBatch(updates=accumulated, validation_errors=last_errors)

        if accumulated:
            return ProposalBatch(updates=accumulated, validation_errors=last_errors)

        # Offline stub fallback only; live LLM failures return empty instead of
        # silently burning evaluation budgets on fake mutations.
        client_is_stub = (
            isinstance(self.client, _StubAwareClient) and bool(self.client.is_stub)
        )
        if self.client is not None and not client_is_stub:
            return ProposalBatch(updates={}, validation_errors=last_errors)

        fallback = self._fallback(active_genome, clean_cases, active_slots, generation)
        fallback = {
            slot: text for slot, text in fallback.items() if self._validate(slot, text)
        }
        signature = self._signature(active_genome, fallback, active_slots)
        if signature in rejected:
            fallback = self._fallback(
                active_genome, clean_cases, active_slots, generation + 1
            )
        final_updates = {
            slot: text
            for slot, text in fallback.items()
            if text != str(active_genome.slots.get(slot, ""))
        }
        return ProposalBatch(updates=final_updates, validation_errors=last_errors)


__all__ = ["MetaHarnessProposer"]
