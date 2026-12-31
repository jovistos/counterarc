"""Single-file GEPA adapter and optional evolution backend.

This is the only module in CounterArc that imports ``gepa``.  All other layers
speak the zero-dependency ``EvolutionBackend`` protocol.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from counterarc.archive.store import TraceArchive
from counterarc.core.genome import (
    GenomeSchema,
    HarnessGenome,
    SlotRole,
    SlotSpec,
)
from counterarc.core.ports import GenomeProposer
from counterarc.core.sandbox import SandboxValidator
from counterarc.optimizers.local_pareto import pareto_front
from counterarc.optimizers.protocol import (
    BatchEvalResult,
    CandidateRecord,
    EvaluationFn,
    OptimizationConfig,
    OptimizationResult,
    ReflectiveCase,
    ScenarioResult,
    evaluate_batch_feasibility,
)


@runtime_checkable
class _GepaEvalBatchLike(Protocol):
    trajectories: Sequence[Any] | None


@runtime_checkable
class _GepaOptimizeResultLike(Protocol):
    candidates: Sequence[Any]
    val_aggregate_scores: Sequence[float]
    parents: Sequence[Any]
    val_aggregate_subscores: Sequence[Any] | None
    total_metric_calls: int | None


@runtime_checkable
class _ModelDumpLike(Protocol):
    def model_dump(self, *, mode: str = "json") -> Any: ...


class _FileLogger:
    """Minimal GEPA logger that writes to a file without teeing stdout."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.handle = path.open("a", encoding="utf-8")

    def log(self, message: str = "", *args: Any, **kwargs: Any) -> None:
        text = str(message)
        if args or kwargs:
            text = text.format(*args, **kwargs)
        self.handle.write(text.rstrip() + "\n")
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


@dataclass
class _FallbackEvaluationBatch:
    outputs: list[Any]
    scores: list[float]
    trajectories: list[Any] | None = None
    objective_scores: list[dict[str, float]] | None = None
    num_metric_calls: int | None = None


def _evaluation_batch_type() -> Any:
    try:
        from gepa.core.adapter import EvaluationBatch
    except ImportError:
        return _FallbackEvaluationBatch
    return EvaluationBatch


def _gepa_optimize() -> Any:
    try:
        from gepa.api import optimize
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise RuntimeError(
            "GEPA is not installed. Install the optional extra with: "
            "pip install -e '.[gepa]'"
        ) from exc
    return optimize


def _genome_from_candidate(
    candidate: Mapping[str, Any],
    *,
    base_slots: Mapping[str, str] | None = None,
    slot_order: Sequence[str] = (),
    genome_id: str | None = None,
    generation: int = 0,
) -> HarnessGenome:
    merged: dict[str, str] = {str(k): str(v) for k, v in (base_slots or {}).items()}
    for slot, text in candidate.items():
        merged[str(slot)] = str(text)
    slots = {
        str(slot): str(merged.get(slot, ""))
        for slot in slot_order
        if slot in merged
    }
    for slot, text in merged.items():
        if str(slot) not in slots:
            slots[str(slot)] = str(text)
    clean_id = genome_id or "gepa-" + hashlib.sha256(
        "".join(f"{key}:{value}" for key, value in sorted(slots.items())).encode("utf-8")
    ).hexdigest()[:12]
    return HarnessGenome(
        genome_id=clean_id,
        generation=int(generation),
        parent_ids=(),
        slots=slots,
    )


_INTERLEAVED_ROLE_ORDER: tuple[SlotRole, ...] = (
    SlotRole.DISCOURSE_POLICY,
    SlotRole.STRATEGIC_PLAYBOOK,
    SlotRole.BELIEF_MODULATOR,
    SlotRole.PERSUASION_FRAMER,
    SlotRole.FRONTIER_POLICY,
    SlotRole.LEAF_EVALUATOR,
)


def _normalize_for_identity(value: Any) -> Any:
    if isinstance(value, _ModelDumpLike) and callable(value.model_dump):
        return _normalize_for_identity(value.model_dump(mode="json"))
    if isinstance(value, Mapping):
        return {str(k): _normalize_for_identity(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_for_identity(item) for item in value]
    return value


def _scenario_identity(scenario: Any) -> str:
    try:
        return json.dumps(
            _normalize_for_identity(scenario), sort_keys=True, default=str
        )
    except TypeError:
        return repr(scenario)


def _deterministic_iteration_index(raw_id: Any) -> int:
    if isinstance(raw_id, int) and not isinstance(raw_id, bool):
        return abs(raw_id) % 10_000
    text = str(raw_id).strip()
    if text.isdigit():
        return int(text) % 10_000
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 10_000


class GepaEvolutionBackend:
    """``GEPAAdapter`` bridge plus an ``EvolutionBackend`` implementation."""

    def __init__(
        self,
        proposer: GenomeProposer,
        *,
        schema: GenomeSchema,
        archive: TraceArchive | None = None,
        evaluate: EvaluationFn | None = None,
        sandbox: SandboxValidator | None = None,
        max_metric_calls: int | None = None,
    ) -> None:
        self.proposer = proposer
        self.archive = archive
        self.evaluate_fn = evaluate
        self.sandbox = sandbox or SandboxValidator()
        self.schema = schema
        self.max_metric_calls = max_metric_calls
        self._config: OptimizationConfig | None = None
        self._base_slots: Mapping[str, str] = {}
        self._generation_counter = 0
        self._archive_index = 0
        # Keyed strictly by canonical ``genome.genome_hash`` so feasibility matches
        # between ``evaluate()`` and ``_records_from_gepa_result()`` regardless of
        # GEPA's transient candidate IDs.
        self._feasibility_by_genome_hash: dict[str, dict[str, Any]] = {}
        self._archive_ref_by_genome_hash: dict[str, str] = {}
        if archive is not None:
            indices: list[int] = []
            for row in archive.ledger():
                try:
                    indices.append(int(row.get("index", 0)))
                except (TypeError, ValueError):
                    continue
            self._archive_index = max(indices) + 1 if indices else 0

    def _interleaved_slot_order(self) -> tuple[str, ...]:
        ordered: list[str] = []
        for role in _INTERLEAVED_ROLE_ORDER:
            if not self.schema.has_role(role):
                continue
            spec = self.schema.slot_for_role(role)
            if spec.name not in ordered:
                ordered.append(spec.name)
        for name in self.schema.slot_names():
            if name not in ordered:
                ordered.append(name)
        return tuple(ordered)

    # -- Adapter: evaluate ---------------------------------------------
    def _invalid_batch(self, batch: Sequence[Any], errors: Sequence[str]) -> Any:
        cls = _evaluation_batch_type()
        outputs = [{"error": "; ".join(errors)} for _ in batch]
        scores = [0.0 for _ in batch]
        trajectories = [
            {"error": "; ".join(errors), "reflective_cases": []} for _ in batch
        ]
        return cls(
            outputs=outputs,
            scores=scores,
            trajectories=trajectories,
            objective_scores=[{} for _ in batch],
            num_metric_calls=len(batch),
        )

    def _validate_candidate(self, candidate: Mapping[str, Any]) -> list[str]:
        errors: list[str] = []
        for slot, text in candidate.items():
            slot_name = str(slot)
            if slot_name not in self.schema.slots:
                continue
            spec: SlotSpec = self.schema.slot(slot_name)
            if not spec.is_python:
                continue
            validation = self.sandbox.validate_runtime(spec, str(text))
            if not validation.ok:
                errors.extend(f"{slot_name}: {error}" for error in validation.errors)
        return errors

    def evaluate(
        self,
        batch: Sequence[Any],
        candidate: Mapping[str, Any],
        capture_traces: bool = False,
    ) -> Any:
        cls = _evaluation_batch_type()
        generation = self._generation_counter
        self._generation_counter += 1
        genome = _genome_from_candidate(
            candidate,
            base_slots=self._base_slots,
            slot_order=self.schema.slot_names(),
            generation=generation,
        )
        errors = self._validate_candidate(candidate)
        if errors:
            self._feasibility_by_genome_hash[genome.genome_hash] = {
                "feasible": False,
                "total_violation": 1.0,
                "violations": {"validation_failed": 1.0},
            }
            return self._invalid_batch(batch, errors)
        if self.evaluate_fn is None:
            self._feasibility_by_genome_hash[genome.genome_hash] = {
                "feasible": False,
                "total_violation": 1.0,
                "violations": {"evaluation_error": 1.0},
            }
            return self._invalid_batch(
                batch, ["no evaluation callback configured on GepaEvolutionBackend"]
            )
        try:
            evaluated = self.evaluate_fn(genome, batch)
        except Exception as exc:  # noqa: BLE001 - per-example failures score zero
            self._feasibility_by_genome_hash[genome.genome_hash] = {
                "feasible": False,
                "total_violation": 1.0,
                "violations": {"evaluation_error": 1.0},
            }
            return self._invalid_batch(batch, [f"{type(exc).__name__}: {exc}"])
        scenarios = list(evaluated.scenarios)
        if len(scenarios) != len(batch):
            scenarios = scenarios[: len(batch)]
            while len(scenarios) < len(batch):
                scenarios.append(
                    ScenarioResult(
                        scenario_id=f"missing_{len(scenarios)}",
                        score=0.0,
                        objectives={},
                    )
                )
        outputs = [scenario.model_dump() for scenario in scenarios]
        scores = [float(scenario.score) for scenario in scenarios]
        objective_scores = [dict(scenario.objectives) for scenario in scenarios]
        trajectories: list[dict[str, Any]] | None = None
        if capture_traces:
            trajectories = [
                {
                    "genome_id": genome.genome_id,
                    "scenario": scenario.model_dump(),
                    "reflective_cases": [
                        case.model_dump() for case in scenario.reflective_cases
                    ],
                    "score": float(scenario.score),
                }
                for scenario in scenarios
            ]
        self._record_evaluation(
            evaluated,
            genome,
            generation,
            batch=batch,
            capture_traces=capture_traces,
        )
        return cls(
            outputs=outputs,
            scores=scores,
            trajectories=trajectories,
            objective_scores=objective_scores,
            num_metric_calls=len(scenarios),
        )

    def _is_full_val_eval(
        self,
        evaluated: BatchEvalResult,
        *,
        batch: Sequence[Any] | None = None,
        capture_traces: bool = False,
    ) -> bool:
        if self._config is None:
            return (not capture_traces) and bool(evaluated.scenarios)
        expected_val = self._config.val_scenarios or self._config.scenarios
        if not expected_val:
            return not capture_traces
        if batch is None:
            return (not capture_traces) and (
                len(evaluated.scenarios) >= len(expected_val)
            )
        if len(batch) != len(expected_val) or len(evaluated.scenarios) < len(
            expected_val
        ):
            return False
        batch_ids = tuple(_scenario_identity(item) for item in batch)
        val_ids = tuple(_scenario_identity(item) for item in expected_val)
        train_ids = {_scenario_identity(item) for item in self._config.scenarios}
        if train_ids.isdisjoint(val_ids):
            return Counter(batch_ids) == Counter(val_ids)
        return batch_ids == val_ids

    def _record_evaluation(
        self,
        evaluated: BatchEvalResult,
        genome: HarnessGenome,
        generation: int,
        *,
        batch: Sequence[Any] | None = None,
        capture_traces: bool = False,
    ) -> None:
        allow_stub_fb = bool(
            self._config.metadata.get("allow_stub_speech_fallback", False)
            if self._config is not None
            else False
        )
        feasibility = evaluate_batch_feasibility(
            evaluated, allow_stub_speech_fallback=allow_stub_fb
        )
        is_full_val_eval = self._is_full_val_eval(
            evaluated, batch=batch, capture_traces=capture_traces
        )
        # Record feasibility keyed by canonical genome_hash only on full valset
        # evaluations so trainset reflection minibatches never overwrite valset
        # feasibility (holds even when archive is None).
        if is_full_val_eval:
            self._feasibility_by_genome_hash[genome.genome_hash] = (
                feasibility.model_dump()
            )
        if self.archive is None:
            return
        try:
            eval_log = Path(self.archive.root) / "eval_calls.jsonl"
            eval_log.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "generation": int(generation),
                "genome_id": genome.genome_id,
                "genome_hash": genome.genome_hash,
                "num_scenarios": len(evaluated.scenarios),
                "primary_score": float(evaluated.primary_score),
                "objectives": dict(evaluated.aggregate_objectives),
                "feasible": bool(feasibility.feasible),
                "is_val_eval": bool(is_full_val_eval),
            }
            with eval_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, sort_keys=True) + "\n")
        except OSError:
            pass
        if not is_full_val_eval or genome.genome_hash in self._archive_ref_by_genome_hash:
            return
        objectives = dict(evaluated.aggregate_objectives)
        if not objectives:
            objectives = {"score": float(evaluated.primary_score)}
        try:
            ref = self.archive.write_candidate(
                genome,
                generation=generation,
                index=self._archive_index,
                objectives=objectives,
                primary_score=float(evaluated.primary_score),
                metrics_by_faction=evaluated.metrics_by_faction,
                postmortems=evaluated.reflective_cases,
                worlds=evaluated.worlds,
                metadata={
                    "backend": "gepa",
                    "feasible": bool(feasibility.feasible),
                    "feasibility": feasibility.model_dump(),
                    **dict(evaluated.metadata),
                },
                overwrite=False,
            )
            self._archive_ref_by_genome_hash[genome.genome_hash] = str(
                ref.directory
            )
        except FileExistsError:
            pass
        self._archive_index += 1

    # -- Adapter: reflective dataset -----------------------------------
    def make_reflective_dataset(
        self,
        candidate: Mapping[str, Any],
        eval_batch: Any,
        components_to_update: Sequence[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        all_cases: list[dict[str, Any]] = []
        raw_trajectories = (
            eval_batch.trajectories
            if isinstance(eval_batch, _GepaEvalBatchLike)
            else None
        )
        for trajectory in raw_trajectories or ():
            if not isinstance(trajectory, Mapping):
                continue
            for raw in trajectory.get("reflective_cases", ()) or ():
                if not isinstance(raw, Mapping):
                    continue
                item = dict(raw)
                case_obj = ReflectiveCase.model_validate(item)
                slot = case_obj.resolved_slot(self.schema)
                item["target_slot"] = slot
                grouped.setdefault(slot, []).append(item)
                all_cases.append(item)
        all_cases.sort(key=lambda item: -float(item.get("severity", 0.0)))
        dataset: dict[str, list[dict[str, Any]]] = {}
        for component in components_to_update:
            cases = grouped.get(str(component), [])
            if not cases and all_cases:
                cases = [
                    {**dict(item), "target_slot": str(component)}
                    for item in all_cases[:4]
                ]
            if not cases:
                records = [
                    {
                        "Inputs": {"component": str(component)},
                        "Generated Outputs": {
                            "candidate_text": str(candidate.get(component, ""))[:2000]
                        },
                        "Feedback": "No targeted failure cases were captured for this component.",
                        "target_slot": str(component),
                    }
                ]
                dataset[str(component)] = records
                continue
            records = []
            for case in cases[:8]:
                records.append(
                    {
                        "Inputs": {"component": str(component)},
                        "Generated Outputs": {
                            "candidate_text": str(candidate.get(component, ""))[:2000]
                        },
                        "Feedback": str(case.get("summary", "")),
                        "case": dict(case),
                        "target_slot": str(component),
                    }
                )
            dataset[str(component)] = records
        return dataset

    # -- Adapter: proposal ---------------------------------------------
    def _cases_from_dataset(
        self,
        reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
        components_to_update: Sequence[str],
    ) -> tuple[ReflectiveCase, ...]:
        cases: list[ReflectiveCase] = []
        for component in components_to_update:
            for index, record in enumerate(reflective_dataset.get(str(component), ())):
                raw = record.get("case") if isinstance(record, Mapping) else None
                if isinstance(raw, Mapping):
                    cases.append(ReflectiveCase.model_validate(raw))
                else:
                    feedback = (
                        str(record.get("Feedback", ""))
                        if isinstance(record, Mapping)
                        else ""
                    )
                    cases.append(
                        ReflectiveCase(
                            case_id=f"reflective_{component}_{index}",
                            target_slot=str(component),
                            category="reflective_feedback",
                            summary=feedback,
                        )
                    )
        return tuple(cases)

    def propose_new_texts(
        self,
        candidate: Mapping[str, Any],
        reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
        components_to_update: Sequence[str],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, str]:
        genome = _genome_from_candidate(
            candidate,
            base_slots=self._base_slots,
            slot_order=self.schema.slot_names(),
        )
        cases = self._cases_from_dataset(reflective_dataset, components_to_update)
        generation = 0
        if metadata and "iteration_id" in metadata:
            generation = _deterministic_iteration_index(metadata["iteration_id"])
        batch = self.proposer.propose(
            genome,
            cases=cases,
            target_slots=tuple(str(component) for component in components_to_update),
            generation=generation,
            metadata=metadata,
            archive=self.archive,
        )
        return dict(batch.updates)

    # -- Evolution backend ---------------------------------------------
    def optimize(
        self,
        initial_genome: HarnessGenome,
        evaluate: EvaluationFn,
        *,
        config: OptimizationConfig,
    ) -> OptimizationResult:
        self.evaluate_fn = evaluate
        self._config = config
        self._base_slots = dict(initial_genome.slots)
        self._archive_ref_by_genome_hash = {}
        if not config.scenarios:
            raise ValueError("GEPA optimization requires at least one scenario")
        optimize = _gepa_optimize()
        train = list(config.scenarios)
        val = list(config.val_scenarios) if config.val_scenarios else train
        raw_active_slots = tuple(
            slot
            for slot in (config.target_slots or self.schema.slot_names())
            if slot in initial_genome.slots
        ) or tuple(initial_genome.slots.keys())
        active_set = set(raw_active_slots)
        interleaved = [
            slot for slot in self._interleaved_slot_order() if slot in active_set
        ]
        interleaved.extend(
            slot for slot in raw_active_slots if slot not in interleaved
        )
        active_slots = tuple(interleaved)
        max_calls = config.max_metric_calls or self.max_metric_calls or (
            len(val)
            + max(config.generations, len(active_slots))
            * (max(3, config.reflection_batch_size) + len(val))
        )
        seed_candidate = {slot: initial_genome.slots[slot] for slot in active_slots}
        optimize_kwargs: dict[str, Any] = {
            "seed_candidate": seed_candidate,
            "trainset": train,
            "valset": val,
            "adapter": self,
            "max_metric_calls": max_calls,
            "seed": config.seed,
            "skip_perfect_score": False,
            "display_progress_bar": False,
        }
        logger = None
        if config.archive_root:
            run_dir = Path(config.archive_root).parent / "gepa_state"
            optimize_kwargs["run_dir"] = str(run_dir)
            logger = _FileLogger(run_dir / "counterarc_gepa.log")
            optimize_kwargs["logger"] = logger
        try:
            result = optimize(**optimize_kwargs)
        finally:
            if logger is not None:
                logger.close()
        records = self._records_from_gepa_result(result, initial_genome, config)
        frontier = pareto_front(records) if records else ()
        total_calls = (
            result.total_metric_calls
            if isinstance(result, _GepaOptimizeResultLike)
            else None
        )
        return OptimizationResult(
            initial_genome=initial_genome,
            pareto_front=frontier,
            history=tuple(records),
            generations_completed=config.generations,
            archive_root=str(self.archive.root) if self.archive is not None else None,
            metadata={
                "backend": "gepa",
                "total_metric_calls": total_calls,
                "num_candidates": len(records),
            },
        )

    def _records_from_gepa_result(
        self,
        result: Any,
        initial_genome: HarnessGenome,
        config: OptimizationConfig,
    ) -> list[CandidateRecord]:
        if isinstance(result, _GepaOptimizeResultLike):
            candidates = list(result.candidates or ())
            scores = list(result.val_aggregate_scores or ())
            parents = list(result.parents or ())
            subscores = result.val_aggregate_subscores
        elif isinstance(result, Mapping):
            candidates = list(result.get("candidates") or ())
            scores = list(result.get("val_aggregate_scores") or ())
            parents = list(result.get("parents") or ())
            subscores = result.get("val_aggregate_subscores")
        else:
            candidates = list(result.candidates or ())
            scores = list(result.val_aggregate_scores or ())
            parents = list(result.parents or ())
            subscores = result.val_aggregate_subscores
        if not candidates:
            return []
        records: list[CandidateRecord] = []
        for index, candidate in enumerate(candidates):
            genome = _genome_from_candidate(
                dict(candidate) if isinstance(candidate, Mapping) else {},
                base_slots=initial_genome.slots,
                slot_order=self.schema.slot_names(),
                genome_id=f"gepa-cand-{index:03d}",
                generation=index,
            )
            score = float(scores[index]) if index < len(scores) else 0.0
            objective_scores: dict[str, float] = {"score": score}
            if isinstance(subscores, Sequence) and index < len(subscores):
                raw_objectives = subscores[index]
                if isinstance(raw_objectives, Mapping) and raw_objectives:
                    objective_scores = {
                        str(key): float(value) for key, value in raw_objectives.items()
                    }
            parent_ids: tuple[str, ...] = ()
            if index < len(parents):
                raw_parents = parents[index] or ()
                parent_ids = tuple(
                    f"gepa-cand-{int(parent):03d}"
                    for parent in raw_parents
                    if isinstance(parent, int)
                )
            feas_info = self._feasibility_by_genome_hash.get(
                genome.genome_hash,
                {
                    "feasible": False,
                    "total_violation": 1.0,
                    "violations": {"missing_val_evaluation": 1.0},
                },
            )
            records.append(
                CandidateRecord(
                    candidate_id=f"gepa-cand-{index:03d}",
                    genome=genome,
                    objective_scores=objective_scores,
                    score=score,
                    generation=index,
                    parent_ids=parent_ids,
                    archive_ref=self._archive_ref_by_genome_hash.get(
                        genome.genome_hash
                    ),
                    metadata={
                        "backend": "gepa",
                        "feasible": bool(feas_info.get("feasible", False)),
                        "feasibility": feas_info,
                    },
                )
            )
        _ = config
        return records


__all__ = ["GepaEvolutionBackend"]
