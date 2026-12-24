"""Zero-dependency local Pareto evolution backend.

This is the offline fallback for users who do not install ``gepa``.  It keeps a
non-dominated archive over multi-objective candidate scores, asks the
Meta-Harness proposer for reflective mutations, validates Python slots, and
writes every evaluated candidate into the filesystem archive when configured.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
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
    return tuple(
        float(values[name]) if name in values else float("-inf")
        for name in names
    )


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


def _crowding_distances(
    frontier: Sequence[CandidateRecord],
    names: Sequence[str],
) -> list[float]:
    """Computes normalized NSGA-II crowding distances across ``frontier``."""
    n = len(frontier)
    if n <= 2:
        return [1.0] * n
    distances = [0.0] * n
    effective_names = tuple(names) if names else ("__score__",)
    for name in effective_names:
        vals = [
            float(r.score)
            if name == "__score__"
            else float(r.objective_scores.get(name, float("-inf")))
            for r in frontier
        ]
        finite_vals = [v for v in vals if math.isfinite(v)]
        if len(finite_vals) < 2:
            continue
        span = max(finite_vals) - min(finite_vals)
        if span <= 1e-12:
            continue
        order = sorted(range(n), key=lambda idx: vals[idx])
        distances[order[0]] = float("inf")
        distances[order[-1]] = float("inf")
        for pos in range(1, n - 1):
            if math.isinf(distances[order[pos]]):
                continue
            lo = vals[order[pos - 1]]
            hi = vals[order[pos + 1]]
            if math.isfinite(lo) and math.isfinite(hi):
                distances[order[pos]] += (hi - lo) / span
    finite_d = [d for d in distances if math.isfinite(d)]
    cap = (max(finite_d) + 1.0) if finite_d else 2.0
    return [min(cap, d) if math.isfinite(d) else cap for d in distances]


def _slot_regret_weights(
    cases: Sequence[ReflectiveCase],
    slots: Sequence[str],
) -> dict[str, float]:
    """Weights each target slot by accumulated hindsight counterfactual regret."""
    weights = {slot: 0.25 for slot in slots}
    for case in cases:
        if case.target_slot not in weights:
            continue
        boost = 2.0 if str(case.category).startswith("hindsight_") else 1.0
        regret = float(case.metrics.get("hindsight_regret", 0.0) or 0.0)
        weights[case.target_slot] += boost * max(0.2, float(case.severity) + regret)
    return weights


def _select_mutation_mask(
    slots: Sequence[str],
    weights: Mapping[str, float],
    rng: random.Random,
    *,
    max_focus_slots: int = 3,
    min_focus_slots: int = 1,
) -> tuple[str, ...]:
    """Selects a focused 1..max_focus_slots mutation mask weighted by counterfactual regret."""
    clean = tuple(slots)
    if len(clean) <= max_focus_slots:
        return clean
    upper = min(max(1, int(max_focus_slots)), len(clean))
    lower = max(1, min(int(min_focus_slots), upper))
    k = 1 if len(clean) == 1 else rng.randint(lower, upper)
    remaining = list(clean)
    picked: list[str] = []
    for _ in range(k):
        pool_w = [max(1e-6, float(weights.get(s, 0.25))) for s in remaining]
        choice = rng.choices(remaining, weights=pool_w, k=1)[0]
        picked.append(choice)
        remaining.remove(choice)
    return tuple(picked)


class LocalParetoBackend:
    """Pareto archive plus reflective multi-child evolution without GEPA."""

    def __init__(
        self,
        proposer: ArchiveProposer,
        *,
        archive: Any | None = None,
        sandbox: SandboxValidator | None = None,
        schema: GenomeSchema = DEFAULT_COGNITIVE_SCHEMA,
        max_cases_per_slot: int | None = None,
        children_per_gen: int = 1,
        ucb_c: float = 0.35,
        crossover_prob: float = 0.30,
        rung0_validator: Callable[[HarnessGenome], bool] | None = None,
        params_tuner_fn: (
            Callable[[HarnessGenome, Sequence[str], int], HarnessGenome | None] | None
        ) = None,
        race_fn: (
            Callable[[HarnessGenome, HarnessGenome, Sequence[Any]], Any | None] | None
        ) = None,
        on_generation_end: (
            Callable[[int, tuple[CandidateRecord, ...], tuple[CandidateRecord, ...]], None]
            | None
        ) = None,
        seed: int = 0,
    ) -> None:
        self.proposer = proposer
        self.archive = archive
        self.sandbox = sandbox or SandboxValidator()
        self.schema = schema
        self.max_cases_per_slot = max_cases_per_slot
        self.children_per_gen = max(1, min(4, int(children_per_gen)))
        self.ucb_c = float(ucb_c)
        self.crossover_prob = max(0.0, min(1.0, float(crossover_prob)))
        self.rung0_validator = rung0_validator
        self.params_tuner_fn = params_tuner_fn
        self.race_fn = race_fn
        self.on_generation_end = on_generation_end
        self.seed = int(seed)
        self._rng = random.Random(self.seed)
        self._index = self._next_archive_index()
        self._evaluations: dict[str, BatchEvalResult] = {}
        self._parent_counts: dict[str, int] = {}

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
        *,
        errors_out: dict[str, list[str]] | None = None,
    ) -> dict[str, str]:
        clean: dict[str, str] = {}
        for slot in slots:
            if slot not in proposals:
                continue
            text = str(proposals[slot])
            if not text:
                if errors_out is not None:
                    errors_out[slot] = ["empty_proposal"]
                continue
            if text == str(genome.slots.get(slot, "")):
                if errors_out is not None:
                    errors_out[slot] = ["identical_to_parent"]
                continue
            if slot.endswith(".py"):
                spec: SlotSpec = self.schema.slot(slot)
                validation = self.sandbox.validate_runtime(spec, text)
                if not validation.ok:
                    if errors_out is not None:
                        errors_out[slot] = [str(e) for e in validation.errors]
                    continue
            clean[slot] = text
        return clean

    def _record_rejection(
        self,
        parent_genome: HarnessGenome,
        proposals: Mapping[str, str],
        selected_slots: Sequence[str],
        *,
        metadata: Mapping[str, Any],
    ) -> None:
        try:
            self.proposer.mark_rejected(  # type: ignore[attr-defined]
                parent_genome,
                proposals,
                selected_slots,
                metadata=metadata,
            )
            return
        except TypeError:
            self.proposer.mark_rejected(  # type: ignore[attr-defined]
                parent_genome, proposals, selected_slots
            )
            return
        except AttributeError:
            pass
        if self.archive is not None:
            try:
                digest = f"{parent_genome.genome_id}:{','.join(selected_slots)}"
                self.archive.record_rejected_diff(digest, metadata=metadata)
            except AttributeError:
                pass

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
        *,
        objective_names: Sequence[str] = (),
        exclude_ids: Sequence[str] = (),
    ) -> CandidateRecord:
        if len(frontier) == 1:
            return frontier[0]
        excluded = set(exclude_ids)
        pool = [r for r in frontier if r.genome.genome_id not in excluded] or list(frontier)
        if len(pool) == 1:
            return pool[0]
        crowding = _crowding_distances(pool, objective_names)
        scores = [float(r.score) for r in pool]
        lo, hi = min(scores), max(scores)
        span = hi - lo
        total_pulls = max(1, sum(self._parent_counts.values()) + max(1, int(generation)))
        best_idx = 0
        best_priority = float("-inf")
        max_crowd = max(crowding) if crowding else 1.0
        for idx, rec in enumerate(pool):
            gid = rec.genome.genome_id
            pulls = self._parent_counts.get(gid, 0)
            norm_score = ((scores[idx] - lo) / span) if span > 1e-12 else 0.5
            ucb = self.ucb_c * math.sqrt(math.log(total_pulls + 1.0) / float(pulls + 1))
            crowd_bonus = 0.20 * (crowding[idx] / max(1e-9, max_crowd))
            priority = norm_score + ucb + crowd_bonus
            if priority > best_priority:
                best_priority = priority
                best_idx = idx
        chosen = pool[best_idx]
        self._parent_counts[chosen.genome.genome_id] = (
            self._parent_counts.get(chosen.genome.genome_id, 0) + 1
        )
        return chosen

    def _crossover_children(
        self,
        parent_a: CandidateRecord,
        parent_b: CandidateRecord,
        slots: Sequence[str],
        *,
        generation: int,
    ) -> HarnessGenome | None:
        """Slot-wise crossover between complementary Pareto elites with Rung-0 check."""
        diff_slots = [
            slot
            for slot in slots
            if parent_a.genome.slots.get(slot, "") != parent_b.genome.slots.get(slot, "")
        ]
        if len(diff_slots) < 2:
            return None
        take_from_b = set(self._rng.sample(diff_slots, k=max(1, len(diff_slots) // 2)))
        raw_updates = {
            slot: parent_b.genome.slots[slot]
            for slot in take_from_b
            if slot in parent_b.genome.slots
        }
        valid_updates = self._validate_updates(parent_a.genome, raw_updates, slots)
        if not valid_updates:
            return None
        child = parent_a.genome.with_slots(
            valid_updates,
            genome_id=f"{parent_a.genome.genome_id}-x{generation}-c{self._index}",
            generation=generation,
            parent_ids=(parent_a.genome.genome_id, parent_b.genome.genome_id),
        )
        if self.rung0_validator is not None:
            try:
                if not bool(self.rung0_validator(child)):
                    return None
            except Exception:  # noqa: BLE001
                return None
        return child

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
        race_rejections = 0
        raw_children = config.metadata.get("children_per_gen")
        children_per_gen = (
            max(1, min(4, int(raw_children)))
            if raw_children is not None
            else self.children_per_gen
        )
        for generation in range(1, config.generations + 1):
            obj_names = tuple(
                sorted({k for rec in history for k in rec.objective_scores})
            )
            for child_slot in range(children_per_gen):
                parent = self._select_parent(
                    tuple(frontier), generation, objective_names=obj_names
                )
                child: HarnessGenome | None = None
                child_origin = "mutation"
                selected_slots: tuple[str, ...] = slots

                if (
                    child_slot == children_per_gen - 1
                    and len(frontier) >= 2
                    and self._rng.random() < self.crossover_prob
                ):
                    mate = self._select_parent(
                        tuple(frontier),
                        generation,
                        objective_names=obj_names,
                        exclude_ids=(parent.genome.genome_id,),
                    )
                    crossed = self._crossover_children(
                        parent, mate, slots, generation=generation
                    )
                    if crossed is not None:
                        child = crossed
                        child_origin = "crossover"
                        selected_slots = tuple(
                            s
                            for s in slots
                            if crossed.slots.get(s) != parent.genome.slots.get(s)
                        )

                tuner_slot = 0 if children_per_gen == 1 else children_per_gen - 1
                if (
                    child is None
                    and self.params_tuner_fn is not None
                    and child_slot == tuner_slot
                ):
                    try:
                        tuned = self.params_tuner_fn(parent.genome, slots, generation)
                    except Exception:  # noqa: BLE001
                        tuned = None
                    if (
                        tuned is not None
                        and tuned.content_hash() != parent.genome.content_hash()
                    ):
                        if self.rung0_validator is not None:
                            try:
                                if not bool(self.rung0_validator(tuned)):
                                    tuned = None
                            except Exception:  # noqa: BLE001
                                tuned = None
                    else:
                        tuned = None
                    if tuned is not None:
                        child = tuned.with_slots(
                            {},
                            genome_id=f"{parent.genome.genome_id}-g{generation}-pt{self._index}",
                            generation=generation,
                            parent_ids=(parent.genome.genome_id,),
                        )
                        child_origin = "params_tuner"
                        selected_slots = tuple(
                            s
                            for s in slots
                            if child.slots.get(s) != parent.genome.slots.get(s)
                        ) or slots

                if child is None:
                    parent_eval = self._evaluations.get(parent.genome.genome_id)
                    cases = (
                        self._cases_for(parent_eval, slots)
                        if parent_eval is not None
                        else ()
                    )
                    if children_per_gen > 1 and len(slots) > 3:
                        weights = _slot_regret_weights(cases, slots)
                        active_case_slots = {
                            c.target_slot for c in cases if c.target_slot in set(slots)
                        }
                        min_focus = 2 if len(active_case_slots) >= 2 else 1
                        selected_slots = _select_mutation_mask(
                            slots,
                            weights,
                            self._rng,
                            max_focus_slots=3,
                            min_focus_slots=min_focus,
                        )
                    proposal_error: str | None = None
                    try:
                        proposed = self.proposer.propose(
                            genome=parent.genome,
                            cases=cases,
                            target_slots=selected_slots,
                            generation=generation,
                        )
                    except Exception as exc:  # noqa: BLE001 - a bad proposal must not abort evolution
                        proposed = {}
                        proposal_error = f"{type(exc).__name__}: {exc}"
                    sandbox_errors: dict[str, list[str]] = {}
                    updates = self._validate_updates(
                        parent.genome,
                        proposed,
                        selected_slots,
                        errors_out=sandbox_errors,
                    )
                    if not updates:
                        try:
                            proposer_errors = self.proposer.last_validation_errors  # type: ignore[attr-defined]
                        except AttributeError:
                            proposer_errors = None
                        reject_meta: dict[str, Any] = {
                            "reason": "empty_or_invalid_proposal",
                            "generation": int(generation),
                            "child_slot": int(child_slot),
                            "parent_id": parent.genome.genome_id,
                            "origin": child_origin,
                            "selected_slots": list(selected_slots),
                            "proposed_slots": sorted(str(k) for k in proposed.keys()),
                        }
                        if proposal_error:
                            reject_meta["proposal_exception"] = proposal_error
                        if sandbox_errors:
                            reject_meta["sandbox_validation_errors"] = sandbox_errors
                        if isinstance(proposer_errors, Mapping) and proposer_errors:
                            reject_meta["proposer_validation_errors"] = {
                                str(k): list(v) for k, v in proposer_errors.items()
                            }
                        self._record_rejection(
                            parent.genome,
                            {str(k): str(v) for k, v in dict(proposed).items()},
                            selected_slots,
                            metadata=reject_meta,
                        )
                        continue
                    child = parent.genome.with_slots(
                        updates,
                        genome_id=f"{parent.genome.genome_id}-g{generation}-c{self._index}",
                        generation=generation,
                        parent_ids=(parent.genome.genome_id,),
                    )

                race_decision_dict: dict[str, Any] | None = None
                if self.race_fn is not None and len(config.scenarios) >= 4:
                    try:
                        race_decision = self.race_fn(
                            child, parent.genome, config.scenarios
                        )
                    except Exception:  # noqa: BLE001 - racing failure falls back to full eval
                        race_decision = None
                    if race_decision is not None:
                        race_decision_dict = (
                            race_decision.as_dict()
                            if hasattr(race_decision, "as_dict")
                            else dict(race_decision)
                            if isinstance(race_decision, Mapping)
                            else {"status": str(race_decision)}
                        )
                        if str(race_decision_dict.get("status")) == "reject":
                            race_rejections += 1
                            self._record_rejection(
                                parent.genome,
                                {
                                    s: child.slots[s]
                                    for s in selected_slots
                                    if s in child.slots
                                },
                                selected_slots,
                                metadata={
                                    "reason": "paired_race_reject",
                                    "generation": int(generation),
                                    "child_slot": int(child_slot),
                                    "parent_id": parent.genome.genome_id,
                                    "child_id": child.genome_id,
                                    "origin": child_origin,
                                    "selected_slots": list(selected_slots),
                                    "race_decision": race_decision_dict,
                                },
                            )
                            continue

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
                extra_meta: dict[str, Any] = {
                    "origin": child_origin,
                    "selected_slots": list(selected_slots),
                }
                if race_decision_dict is not None:
                    extra_meta["race_decision"] = race_decision_dict
                try:
                    proposer_errors = self.proposer.last_validation_errors  # type: ignore[attr-defined]
                except AttributeError:
                    proposer_errors = None
                if isinstance(proposer_errors, Mapping) and proposer_errors:
                    extra_meta["proposer_validation_errors"] = {
                        str(k): list(v) for k, v in proposer_errors.items()
                    }
                child_record = CandidateRecord(
                    candidate_id=child_record.candidate_id,
                    genome=child_record.genome,
                    objective_scores=child_record.objective_scores,
                    score=child_record.score,
                    generation=child_record.generation,
                    parent_ids=child_record.parent_ids,
                    archive_ref=child_record.archive_ref,
                    metadata={**dict(child_record.metadata), **extra_meta},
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
            if self.on_generation_end is not None:
                self.on_generation_end(generation, tuple(frontier), tuple(history))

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
                "race_rejections": int(race_rejections),
            },
        )


__all__ = ["LocalParetoBackend", "pareto_front"]
