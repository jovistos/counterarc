"""Archive-grounded reflective proposer.

The proposer combines canonarc/critic cases with bounded read-only inspection of
the Meta-Harness archive and asks an LLM for full replacement slots.  Every
Python proposal is validated through ``SandboxValidator`` before it can be
returned, and a small rejected-diff ledger prevents repeated bad mutations.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from counterarc.core.genome_schema import (
    DEFAULT_COGNITIVE_SCHEMA,
    HARNESS_ARCHITECTURE_OVERVIEW,
    GenomeSchema,
    HarnessGenome,
    ReflectiveCase,
    SlotSpec,
)
from counterarc.core.sandbox import (
    SandboxValidator,
    extract_slot_params,
    replace_slot_params,
)

from .rung0_gate import Rung0BehavioralGate, normalized_python_ast_hash
from .store import TraceArchive


def _truncate(value: str, limit: int) -> str:
    text = str(value)
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 32)] + "\n...[truncated]..."


def _strip_fence(text: str) -> str:
    cleaned = str(text).strip()
    if cleaned.startswith("```"):
        first_newline = cleaned.find("\n")
        cleaned = cleaned[first_newline + 1 :] if first_newline != -1 else cleaned
        if cleaned.rstrip().endswith("```"):
            cleaned = cleaned.rstrip()[:-3]
    return cleaned.strip()


class MetaHarnessProposer:
    """Reflective mutation proposer with read-only archive tools."""

    def __init__(
        self,
        client: Any | None = None,
        *,
        archive: TraceArchive | None = None,
        sandbox: SandboxValidator | None = None,
        schema: GenomeSchema = DEFAULT_COGNITIVE_SCHEMA,
        domain_brief: str | None = None,
        max_attempts: int = 2,
        max_archive_reads: int = 6,
        max_slot_chars: int = 8_000,
        max_case_chars: int = 650,
        max_tokens: int | None = 4096,
        rung0_gate: Rung0BehavioralGate | None = None,
    ) -> None:
        self.client = client
        self.archive = archive
        self.sandbox = sandbox or SandboxValidator()
        self.schema = schema
        self.domain_brief = str(domain_brief).strip() if domain_brief else None
        self.max_attempts = max(1, int(max_attempts))
        self.max_archive_reads = max(0, int(max_archive_reads))
        self.max_slot_chars = int(max_slot_chars)
        self.max_case_chars = int(max_case_chars)
        self.max_tokens = max_tokens
        payload_bank = archive.read_payload_bank() if archive is not None else {}
        self._owns_rung0_gate = rung0_gate is None
        self.rung0_gate = rung0_gate or Rung0BehavioralGate(
            schema=schema, payload_bank=payload_bank
        )
        self._archive_reads = 0
        self._rejected: set[str] = set(archive.rejected_signatures()) if archive is not None else set()
        self.last_validation_errors: dict[str, tuple[str, ...]] = {}
        self._recent_validation_errors: dict[str, tuple[str, ...]] = {}

    # -- Read-only archive tools ---------------------------------------
    def _read_budget(self) -> bool:
        if self.archive is None or self._archive_reads >= self.max_archive_reads:
            return False
        self._archive_reads += 1
        return True

    def list_pareto_elites(self, *, limit: int = 5) -> list[dict[str, Any]]:
        if not self._read_budget() or self.archive is None:
            return []
        return self.archive.list_pareto_elites(limit=limit)

    def diff_genomes(self, candidate_a: str, candidate_b: str) -> dict[str, str]:
        if not self._read_budget() or self.archive is None:
            return {}
        try:
            return self.archive.diff_genomes(candidate_a, candidate_b)
        except (FileNotFoundError, KeyError, ValueError):
            return {}

    def read_failure_turning_points(
        self, candidate_id: str, *, limit: int = 8
    ) -> tuple[dict[str, Any], ...]:
        if not self._read_budget() or self.archive is None:
            return ()
        return self.archive.read_failure_turning_points(candidate_id, limit=limit)

    # -- Signatures and archive memory --------------------------------
    def _signature(
        self,
        genome: HarnessGenome,
        proposals: Mapping[str, str],
        target_slots: Sequence[str],
    ) -> str:
        digest = hashlib.sha1()
        digest.update(genome.content_hash().encode())
        for slot in sorted(target_slots):
            digest.update(b"\0")
            digest.update(str(slot).encode())
            digest.update(b"\0")
            digest.update(str(proposals.get(slot, "")).encode())
        return digest.hexdigest()

    def mark_rejected(
        self,
        genome: HarnessGenome,
        proposals: Mapping[str, str],
        target_slots: Sequence[str],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        signature = self._signature(genome, proposals, target_slots)
        self._rejected.add(signature)
        if self.archive is not None:
            self.archive.record_rejected_diff(signature, metadata=metadata)
        return signature

    # -- Prompt builders ------------------------------------------------
    def _archive_context(self, genome: HarnessGenome) -> str:
        lines: list[str] = ["READ-ONLY ARCHIVE INSPECTION:"]
        elites = self.list_pareto_elites(limit=4)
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
        current_candidate = self._find_archive_candidate(genome.genome_id)
        try:
            if current_candidate and top.get("candidate_id"):
                diffs = self.diff_genomes(
                    str(current_candidate), str(top.get("candidate_id"))
                )
                for slot, diff in list(diffs.items())[:2]:
                    lines.append(f"- Diff {current_candidate} -> {top.get('candidate_id')} ({slot}):")
                    lines.append(_truncate(diff, 900))
            turning = self.read_failure_turning_points(
                str(current_candidate or top.get("candidate_id")), limit=5
            )
            for case in turning:
                lines.append(
                    f"- Turning case {case.get('case_id')}: "
                    f"{_truncate(str(case.get('summary', '')), 220)}"
                )
            for row in self.archive.ledger() if self.archive is not None else ():
                if str(row.get("candidate_id")) != str(current_candidate or top.get("candidate_id")):
                    continue
                meta = dict(row.get("metadata") or {})
                if "llm_selector_invocation_rate" in meta or "mean_frontier_size" in meta:
                    llm_rate = float(meta.get("llm_selector_invocation_rate", 0.0))
                    mean_f = float(meta.get("mean_frontier_size", 0.0))
                    lines.append(
                        f"- Telemetry: llm_selector_invocation_rate={llm_rate:.3f}, "
                        f"mean_frontier_size={mean_f:.2f}"
                    )
                break
        except (FileNotFoundError, KeyError, ValueError):
            pass
        return "\n".join(lines)

    def _find_archive_candidate(self, genome_id: str) -> str | None:
        if self.archive is None:
            return None
        for row in self.archive.ledger():
            if str(row.get("genome_id")) == str(genome_id):
                return str(row.get("candidate_id"))
        return None

    def _cases_by_slot(self, cases: Sequence[ReflectiveCase]) -> dict[str, list[ReflectiveCase]]:
        grouped: dict[str, list[ReflectiveCase]] = {}
        for case in cases:
            grouped.setdefault(case.target_slot, []).append(case)
        return grouped

    def _build_prompt(
        self,
        genome: HarnessGenome,
        cases: Sequence[ReflectiveCase],
        target_slots: Sequence[str],
        generation: int,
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
            HARNESS_ARCHITECTURE_OVERVIEW,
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
                # Surface cross-component failures when this slot had 0 direct tags so the
                # proposer still sees why the genome lost matches in this batch.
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
        sections.append(self._archive_context(genome))
        if self._recent_validation_errors:
            relevant_errs = {
                slot: errs
                for slot, errs in self._recent_validation_errors.items()
                if slot in target_slots and errs
            }
            if relevant_errs:
                sections.append("")
                sections.append("PREVIOUS SANDBOX VALIDATION ERRORS (fix these in your replacement):")
                for slot, errs in relevant_errs.items():
                    sections.append(f"- {slot}: {'; '.join(errs)}")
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
        cleaned = _strip_fence(str(raw_content))
        payload: Any = None
        for candidate in (cleaned, cleaned[cleaned.find("{") : cleaned.rfind("}") + 1]):
            try:
                payload = json.loads(candidate)
            except (TypeError, ValueError):
                continue
            if isinstance(payload, Mapping):
                break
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
            if slot.endswith(".md"):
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
                # Never emit comment-only Python no-ops. Prefer bounded quasi-random
                # (van der Corput / Sobol-style) perturbations over PARAMS when present.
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

                    primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)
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
                    if candidate != current and normalized_python_ast_hash(candidate) != normalized_python_ast_hash(current):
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

                perturbed = re.sub(r"(?<![A-Za-z0-9_])0?\.\d+(?![A-Za-z0-9_])", _bump_float, current, count=1)
                if perturbed != current and normalized_python_ast_hash(perturbed) != normalized_python_ast_hash(current):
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
    ) -> dict[str, str]:
        self.last_validation_errors = {}
        if not raw:
            return {}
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
            if slot.endswith(".py") and normalized_python_ast_hash(candidate) == normalized_python_ast_hash(current):
                self.last_validation_errors[slot] = (
                    "no-op Python mutation: normalized AST is identical to parent",
                )
                continue
            ok, errors = self._validate_slot(slot, candidate)
            if ok:
                proposals[slot] = candidate
                self._recent_validation_errors.pop(slot, None)
            elif errors:
                self.last_validation_errors[slot] = errors
                self._recent_validation_errors[slot] = errors
        return proposals

    # -- Public API -----------------------------------------------------
    def propose(
        self,
        genome: HarnessGenome | Mapping[str, Any],
        cases: Sequence[ReflectiveCase | Mapping[str, Any]] = (),
        target_slots: Sequence[str] | None = None,
        generation: int = 0,
        metadata: Mapping[str, Any] | None = None,
        archive_reader: Any | None = None,
    ) -> dict[str, str]:
        previous_archive = self.archive
        if archive_reader is not None:
            self.archive = archive_reader
            if isinstance(archive_reader, TraceArchive):
                self._rejected.update(
                    str(item) for item in archive_reader.rejected_signatures()
                )
        try:
            return self._propose_impl(
                genome=genome,
                cases=cases,
                target_slots=target_slots,
                generation=generation,
                metadata=metadata,
            )
        finally:
            self.archive = previous_archive

    def _propose_impl(
        self,
        *,
        genome: HarnessGenome | Mapping[str, Any],
        cases: Sequence[ReflectiveCase | Mapping[str, Any]] = (),
        target_slots: Sequence[str] | None = None,
        generation: int = 0,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, str]:
        # Reset archive read budget per propose() invocation so Gen 3+ keeps
        # seeing Pareto elites, diffs, and failure turning points.
        self._archive_reads = 0
        if self._owns_rung0_gate and self.archive is not None:
            try:
                self.rung0_gate.set_payload_bank(self.archive.read_payload_bank())
            except (OSError, ValueError):
                pass
        active_genome = (
            genome if isinstance(genome, HarnessGenome) else HarnessGenome.from_dict(genome)
        )
        active_slots = tuple(str(slot) for slot in (target_slots or ())) or self.schema.slot_names()
        clean_cases = tuple(
            case if isinstance(case, ReflectiveCase) else ReflectiveCase.from_dict(case)
            for case in cases
        )
        prompt = self._build_prompt(active_genome, clean_cases, active_slots, generation)
        if metadata:
            prompt += "\nCONTEXT: " + _truncate(json.dumps(dict(metadata), sort_keys=True), 1200)
        accumulated: dict[str, str] = {}
        remaining_slots: tuple[str, ...] = active_slots
        for _attempt in range(self.max_attempts):
            attempt_prompt = prompt
            if self.last_validation_errors:
                err_lines = [
                    f"- {slot}: {'; '.join(errs)}"
                    for slot, errs in self.last_validation_errors.items()
                ]
                attempt_prompt = (
                    prompt
                    + "\n\nPREVIOUS ATTEMPT FAILED VALIDATION (fix and return the failed slots):\n"
                    + "\n".join(err_lines)
                )
            raw = self._call_model(attempt_prompt)
            proposals = self._clean_proposals(active_genome, raw, remaining_slots)
            accumulated.update(proposals)
            failed_slots = tuple(
                slot for slot in remaining_slots if slot in self.last_validation_errors
            )
            if failed_slots and (_attempt + 1) < self.max_attempts:
                remaining_slots = failed_slots
                continue
            if not accumulated:
                continue
            signature = self._signature(active_genome, accumulated, active_slots)
            if signature in self._rejected:
                accumulated.clear()
                remaining_slots = active_slots
                continue
            cand_genome = active_genome.with_slots(
                accumulated,
                genome_id=f"{active_genome.genome_id}-rung0",
                generation=generation + 1,
            )
            rung0 = self.rung0_gate.check(active_genome, cand_genome)
            if not rung0.passed:
                for inert in (rung0.inert_slots or remaining_slots):
                    self.last_validation_errors[inert] = (rung0.reason,)
                if (_attempt + 1) < self.max_attempts:
                    remaining_slots = tuple(rung0.inert_slots or remaining_slots)
                    for inert in remaining_slots:
                        accumulated.pop(inert, None)
                    continue
                return {}
            return accumulated
        if accumulated:
            return accumulated
        # Offline stub fallback only; live LLM failures return {} instead of
        # silently burning evaluation budgets on fake mutations.
        if self.client is not None:
            try:
                client_is_stub = bool(self.client.is_stub)
            except AttributeError:
                client_is_stub = True
            if not client_is_stub:
                return {}
        fallback = self._fallback(active_genome, clean_cases, active_slots, generation)
        fallback = {
            slot: text
            for slot, text in fallback.items()
            if self._validate(slot, text)
        }
        signature = self._signature(active_genome, fallback, active_slots)
        if signature in self._rejected:
            fallback = self._fallback(
                active_genome, clean_cases, active_slots, generation + 1
            )
        return {
            slot: text
            for slot, text in fallback.items()
            if text != str(active_genome.slots.get(slot, ""))
        }

    # GEPA adapter hook name.
    propose_new_texts = propose


__all__ = ["MetaHarnessProposer"]
