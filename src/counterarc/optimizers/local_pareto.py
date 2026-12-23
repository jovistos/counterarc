"""Zero-dependency local Pareto evolution backend.

This is the offline fallback for users who do not install ``gepa``.  It keeps a
non-dominated archive over multi-objective candidate scores, asks the
Meta-Harness proposer for reflective mutations, validates Python slots, and
writes every evaluated candidate into the filesystem archive when configured.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

from counterarc.core.genome_schema import (
    DEFAULT_COGNITIVE_SCHEMA,
    GenomeSchema,
    HarnessGenome,
    SlotSpec,
)
from counterarc.core.sandbox import SandboxValidator
from counterarc.optimizers.protocol import (
    ArchiveProposer,
    BatchEvalResult,
    CandidateRecord,
    EvaluationFn,
    OptimizationConfig,
    OptimizationResult,
    ReflectiveCase,
    evaluate_batch_feasibility,
)


def _objective_vector(record: CandidateRecord, names: Sequence[str]) -> tuple[float, ...]:
    values = record.objective_scores
    if not names:
        return (float(record.score),)
    return tuple(float(values.get(name, record.score)) for name in names)


def _feasibility_of(record: CandidateRecord) -> tuple[bool, float]:
    feasible = bool(record.metadata.get("feasible", True))
    violation = float(
        dict(record.metadata.get("feasibility", {})).get("total_violation", 0.0)
    )
    return feasible, violation


def _is_pareto_dominated(
    candidate: CandidateRecord,
    others: Sequence[CandidateRecord],
    names: Sequence[str],
) -> bool:
    cand_feasible, cand_violation = _feasibility_of(candidate)
    vector = _objective_vector(candidate, names)
    for other in others:
        if other is candidate:
            continue
        other_feasible, other_violation = _feasibility_of(other)
        # Deb's lexicographic feasibility rules:
        # 1. Any feasible candidate strictly dominates any infeasible one.
        if other_feasible and not cand_feasible:
            return True
        if cand_feasible and not other_feasible:
            continue
        # 2. Between two infeasible candidates, smaller total violation dominates.
        if not cand_feasible and not other_feasible:
            if other_violation < cand_violation - 1e-12:
                return True
            if cand_violation < other_violation - 1e-12:
                continue
        other_vector = _objective_vector(other, names)
        if all(right >= left for left, right in zip(vector, other_vector, strict=True)) and any(
            right > left for left, right in zip(vector, other_vector, strict=True)
        ):
            return True
    return False


def pareto_front(
    records: Sequence[CandidateRecord],
    objective_names: Sequence[str] | None = None,
) -> tuple[CandidateRecord, ...]:
    """Returns the non-dominated candidate set, preserving deterministic order."""
    if not records:
        return ()
    names = tuple(objective_names) if objective_names is not None else tuple(
        sorted({key for record in records for key in record.objective_scores})
    )
    frontier = [
        record
        for record in records
        if not _is_pareto_dominated(record, records, names)
    ]
    frontier.sort(key=lambda record: (-record.score, record.candidate_id))
    return tuple(frontier)


class LocalParetoBackend:
    """Pareto archive plus reflective mutation loop without GEPA."""

    def __init__(
        self,
        proposer: ArchiveProposer,
        *,
        archive: Any | None = None,
        sandbox: SandboxValidator | None = None,
        schema: GenomeSchema = DEFAULT_COGNITIVE_SCHEMA,
        max_cases_per_slot: int | None = None,
        seed: int = 0,
    ) -> None:
        self.proposer = proposer
        self.archive = archive
        self.sandbox = sandbox or SandboxValidator()
        self.schema = schema
        self.max_cases_per_slot = max_cases_per_slot
        self.seed = int(seed)
        self._rng = random.Random(self.seed)
        self._index = self._next_archive_index()
        self._evaluations: dict[str, BatchEvalResult] = {}

    def _next_archive_index(self) -> int:
        if self.archive is None:
            return 0
        indices: list[int] = []
        for row in self.archive.ledger():
            try:
                indices.append(int(row.get("index", 0)))
            except (TypeError, ValueError):
                continue
        return max(indices) + 1 if indices else 0

    def _validate_updates(
        self,
        genome: HarnessGenome,
        proposals: Mapping[str, Any],
        slots: Sequence[str],
    ) -> dict[str, str]:
        clean: dict[str, str] = {}
        for slot in slots:
            if slot not in proposals:
                continue
            text = str(proposals[slot])
            if not text or text == str(genome.slots.get(slot, "")):
                continue
            if slot.endswith(".py"):
                spec: SlotSpec = self.schema.slot(slot)
                validation = self.sandbox.validate_runtime(spec, text)
                if not validation.ok:
                    continue
            clean[slot] = text
        return clean

    def _archive_candidate(
        self,
        record: CandidateRecord,
        evaluation: BatchEvalResult,
    ) -> str | None:
        if self.archive is None:
            return None
        index = self._index
        self._index += 1
        ref = self.archive.write_candidate(
            record.genome,
            generation=record.generation,
            index=index,
            candidate_id=record.candidate_id,
            objectives=record.objective_scores,
            primary_score=record.score,
            metrics_by_faction=evaluation.metrics_by_faction,
            postmortems=evaluation.reflective_cases,
            worlds=evaluation.worlds,
            metadata={"parents": list(record.parent_ids), **dict(record.metadata)},
        )
        return str(ref.directory)

    def _record(
        self,
        genome: HarnessGenome,
        evaluation: BatchEvalResult,
        *,
        generation: int,
        parent_ids: Sequence[str],
        val_evaluation: BatchEvalResult | None = None,
        allow_stub_speech_fallback: bool = False,
    ) -> CandidateRecord:
        scored_eval = val_evaluation if val_evaluation is not None else evaluation
        objectives = dict(scored_eval.aggregate_objectives)
        if not objectives:
            objectives = {"score": float(scored_eval.primary_score)}
        candidate_id = f"gen_{int(generation):04d}_cand_{self._index:03d}"
        if self.archive is None:
            self._index += 1
        meta = dict(evaluation.metadata)
        feasibility = evaluate_batch_feasibility(
            scored_eval,
            allow_stub_speech_fallback=(
                allow_stub_speech_fallback or bool(meta.get("allow_stub_speech_fallback", False))
            ),
        )
        meta["feasibility"] = feasibility.as_dict()
        meta["feasible"] = bool(feasibility.feasible)
        if val_evaluation is not None:
            meta["train_score"] = float(evaluation.primary_score)
            meta["train_objectives"] = dict(evaluation.aggregate_objectives)
            meta["val_score"] = float(val_evaluation.primary_score)
            meta["val_objectives"] = dict(val_evaluation.aggregate_objectives)
        return CandidateRecord(
            candidate_id=candidate_id,
            genome=genome,
            objective_scores=objectives,
            score=float(scored_eval.primary_score),
            generation=int(generation),
            parent_ids=tuple(str(parent) for parent in parent_ids),
            metadata=meta,
        )

    def _select_parent(
        self,
        frontier: Sequence[CandidateRecord],
        generation: int,
    ) -> CandidateRecord:
        if len(frontier) == 1:
            return frontier[0]
        # Deterministic rotation over score-sorted elites avoids the old
        # "always mutate the current mean-best" collapse.
        return frontier[(generation - 1) % len(frontier)]

    def _cases_for(
        self,
        evaluation: BatchEvalResult,
        slots: Sequence[str],
    ) -> tuple[ReflectiveCase, ...]:
        cases = [
            case for case in evaluation.reflective_cases if case.target_slot in set(slots)
        ]
        if not cases:
            return ()
        limit = self.max_cases_per_slot
        if limit is None:
            return tuple(cases)
        grouped: dict[str, int] = {}
        selected: list[ReflectiveCase] = []
        for case in sorted(cases, key=lambda item: (-item.severity, item.step, item.case_id)):
            count = grouped.get(case.target_slot, 0)
            if count >= int(limit):
                continue
            grouped[case.target_slot] = count + 1
            selected.append(case)
        return tuple(selected)

    def optimize(
        self,
        initial_genome: HarnessGenome,
        evaluate: EvaluationFn,
        *,
        config: OptimizationConfig,
    ) -> OptimizationResult:
        archive = self.archive
        if archive is None and config.archive_root:
            from counterarc.archive.store import TraceArchive

            archive = TraceArchive(config.archive_root, run_id=config.run_id)
        if archive is not None and self.archive is None:
            self.archive = archive
            self._index = self._next_archive_index()

        slots = tuple(config.target_slots)
        has_val = bool(config.val_scenarios)
        allow_stub_fb = bool(config.metadata.get("allow_stub_speech_fallback", False))
        initial_eval = evaluate(initial_genome, config.scenarios)
        initial_val = (
            evaluate(initial_genome, config.val_scenarios) if has_val else None
        )
        self._evaluations[initial_genome.genome_id] = initial_eval
        initial_record = self._record(
            initial_genome,
            initial_eval,
            generation=0,
            parent_ids=initial_genome.parent_ids,
            val_evaluation=initial_val,
            allow_stub_speech_fallback=allow_stub_fb,
        )
        initial_ref = self._archive_candidate(initial_record, initial_eval)
        if initial_ref is not None:
            initial_record = CandidateRecord(
                candidate_id=initial_record.candidate_id,
                genome=initial_record.genome,
                objective_scores=initial_record.objective_scores,
                score=initial_record.score,
                generation=initial_record.generation,
                parent_ids=initial_record.parent_ids,
                archive_ref=initial_ref,
                metadata=initial_record.metadata,
            )

        history: list[CandidateRecord] = [initial_record]
        frontier = list(pareto_front(history))
        for generation in range(1, config.generations + 1):
            parent = self._select_parent(tuple(frontier), generation)
            parent_eval = self._evaluations.get(parent.genome.genome_id)
            cases = (
                self._cases_for(parent_eval, slots)
                if parent_eval is not None
                else ()
            )
            try:
                proposed = self.proposer.propose(
                    genome=parent.genome,
                    cases=cases,
                    target_slots=slots,
                    generation=generation,
                )
            except Exception:  # noqa: BLE001 - a bad proposal must not abort evolution
                proposed = {}
            updates = self._validate_updates(parent.genome, proposed, slots)
            if not updates:
                # Persist the rejection signature so the proposer does not
                # repeatedly offer the same broken update.
                try:
                    self.proposer.mark_rejected(  # type: ignore[attr-defined]
                        parent.genome, dict(proposed), slots
                    )
                except AttributeError:
                    pass
                continue
            child = parent.genome.with_slots(
                updates,
                genome_id=f"{parent.genome.genome_id}-g{generation}-c{self._index}",
                generation=generation,
                parent_ids=(parent.genome.genome_id,),
            )
            child_eval = evaluate(child, config.scenarios)
            child_val = (
                evaluate(child, config.val_scenarios) if has_val else None
            )
            self._evaluations[child.genome_id] = child_eval
            child_record = self._record(
                child,
                child_eval,
                generation=generation,
                parent_ids=child.parent_ids,
                val_evaluation=child_val,
                allow_stub_speech_fallback=allow_stub_fb,
            )
            try:
                proposer_errors = self.proposer.last_validation_errors  # type: ignore[attr-defined]
            except AttributeError:
                proposer_errors = None
            if isinstance(proposer_errors, Mapping) and proposer_errors:
                child_record = CandidateRecord(
                    candidate_id=child_record.candidate_id,
                    genome=child_record.genome,
                    objective_scores=child_record.objective_scores,
                    score=child_record.score,
                    generation=child_record.generation,
                    parent_ids=child_record.parent_ids,
                    archive_ref=child_record.archive_ref,
                    metadata={
                        **dict(child_record.metadata),
                        "proposer_validation_errors": {
                            str(k): list(v) for k, v in proposer_errors.items()
                        },
                    },
                )
            child_ref = self._archive_candidate(child_record, child_eval)
            if child_ref is not None:
                child_record = CandidateRecord(
                    candidate_id=child_record.candidate_id,
                    genome=child_record.genome,
                    objective_scores=child_record.objective_scores,
                    score=child_record.score,
                    generation=child_record.generation,
                    parent_ids=child_record.parent_ids,
                    archive_ref=child_ref,
                    metadata=child_record.metadata,
                )
            history.append(child_record)
            frontier = list(pareto_front(history))

        return OptimizationResult(
            initial_genome=initial_genome,
            pareto_front=tuple(frontier),
            history=tuple(history),
            generations_completed=config.generations,
            archive_root=str(archive.root) if archive is not None else None,
            metadata={
                "backend": "local_pareto",
                "objective_names": sorted(
                    {
                        key
                        for record in history
                        for key in record.objective_scores
                    }
                ),
                "archive_candidates": len(history),
            },
        )


__all__ = ["LocalParetoBackend", "pareto_front"]
