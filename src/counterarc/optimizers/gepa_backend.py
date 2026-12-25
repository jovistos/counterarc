"""Single-file GEPA adapter and optional evolution backend.

This is the only module in CounterArc that imports ``gepa``.  All other layers
speak the zero-dependency ``EvolutionBackend`` protocol.  Upgrading upstream
GEPA therefore requires changes here and nowhere else.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from counterarc.archive.proposer import MetaHarnessProposer
from counterarc.archive.store import TraceArchive
from counterarc.core.genome_schema import (
    DEFAULT_COGNITIVE_SCHEMA,
    GENOME_SLOT_NAMES,
    GenomeSchema,
    HarnessGenome,
    SlotSpec,
)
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
    genome_id: str | None = None,
    generation: int = 0,
) -> HarnessGenome:
    merged: dict[str, str] = {str(k): str(v) for k, v in (base_slots or {}).items()}
    for slot, text in candidate.items():
        merged[str(slot)] = str(text)
    slots = {
        str(slot): str(merged.get(slot, ""))
        for slot in GENOME_SLOT_NAMES
        if slot in merged
    }
    for slot, text in merged.items():
        if str(slot) not in slots:
            slots[str(slot)] = str(text)
    clean_id = genome_id or "gepa-" + hashlib.sha1(
        "".join(f"{key}:{value}" for key, value in sorted(slots.items())).encode()
    ).hexdigest()[:12]
    return HarnessGenome(
        genome_id=clean_id,
        generation=int(generation),
        parent_ids=(),
        slots=slots,
    )


_INTERLEAVED_SLOT_ORDER: tuple[str, ...] = (
    "discourse_policy.py",
    "strategic_playbook.md",
    "likelihood_modulator.py",
    "persuasion_framer.md",
    "frontier_policy.py",
    "leaf_evaluator.py",
)


class GepaEvolutionBackend:
    """``GEPAAdapter`` bridge plus an ``EvolutionBackend`` implementation."""

    def __init__(
        self,
        proposer: MetaHarnessProposer,
        *,
        archive: TraceArchive | None = None,
        evaluate: EvaluationFn | None = None,
        sandbox: SandboxValidator | None = None,
        schema: GenomeSchema = DEFAULT_COGNITIVE_SCHEMA,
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
        self._feasibility_by_genome_id: dict[str, dict[str, Any]] = {}
        if archive is not None:
            indices: list[int] = []
            for row in archive.ledger():
                try:
                    indices.append(int(row.get("index", 0)))
                except (TypeError, ValueError):
                    continue
            self._archive_index = max(indices) + 1 if indices else 0

    # -- Adapter: evaluate ---------------------------------------------
    def _invalid_batch(self, batch: Sequence[Any], errors: Sequence[str]) -> Any:
        cls = _evaluation_batch_type()
        outputs = [{"error": "; ".join(errors)} for _ in batch]
        scores = [0.0 for _ in batch]
        trajectories = [
            {
                "error": "; ".join(errors),
                "reflective_cases": [],
            }
            for _ in batch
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
            if not slot_name.endswith(".py"):
                continue
            if slot_name not in self.schema.slots:
                continue
            spec: SlotSpec = self.schema.slot(slot_name)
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
        errors = self._validate_candidate(candidate)
        if errors:
            return self._invalid_batch(batch, errors)
        if self.evaluate_fn is None:
            return self._invalid_batch(
                batch, ["no evaluation callback configured on GepaEvolutionBackend"]
            )
        generation = self._generation_counter
        self._generation_counter += 1
        genome = _genome_from_candidate(
            candidate,
            base_slots=self._base_slots,
            generation=generation,
        )
        try:
            evaluated = self.evaluate_fn(genome, batch)
        except Exception as exc:  # noqa: BLE001 - per-example failures score zero
            return self._invalid_batch(batch, [f"{type(exc).__name__}: {exc}"])
        scenarios = list(evaluated.scenarios)
        if len(scenarios) != len(batch):
            # Align conservatively; GEPA requires one output/score per input.
            scenarios = scenarios[: len(batch)]
            while len(scenarios) < len(batch):
                scenarios.append(
                    ScenarioResult(
                        scenario_id=f"missing_{len(scenarios)}",
                        score=0.0,
                        objectives={},
                    )
                )
        outputs = [scenario.to_dict() for scenario in scenarios]
        scores = [float(scenario.score) for scenario in scenarios]
        objective_scores = [dict(scenario.objectives) for scenario in scenarios]
        trajectories: list[dict[str, Any]] | None = None
        if capture_traces:
            trajectories = [
                {
                    "genome_id": genome.genome_id,
                    "scenario": scenario.to_dict(),
                    "reflective_cases": [case.to_dict() for case in scenario.reflective_cases],
                    "score": float(scenario.score),
                }
                for scenario in scenarios
            ]
        self._write_archive(evaluated, genome, generation)
        return cls(
            outputs=outputs,
            scores=scores,
            trajectories=trajectories,
            objective_scores=objective_scores,
            num_metric_calls=len(scenarios),
        )

    def _write_archive(
        self, evaluated: BatchEvalResult, genome: HarnessGenome, generation: int
    ) -> None:
        if self.archive is None:
            return
        # Log per-call minibatch evaluations separately in eval_calls.jsonl so
        # noisy 2-deal minibatches do not pollute TraceArchive/ledger.jsonl.
        try:
            eval_log = Path(self.archive.root) / "eval_calls.jsonl"
            eval_log.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "generation": int(generation),
                "genome_id": genome.genome_id,
                "num_scenarios": len(evaluated.scenarios),
                "primary_score": float(evaluated.primary_score),
                "objectives": dict(evaluated.aggregate_objectives),
            }
            with eval_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, sort_keys=True) + "\n")
        except OSError:
            pass
        allow_stub_fb = bool(
            self._config.metadata.get("allow_stub_speech_fallback", False)
            if self._config is not None
            else False
        )
        feasibility = evaluate_batch_feasibility(
            evaluated, allow_stub_speech_fallback=allow_stub_fb
        )
        self._feasibility_by_genome_id[genome.genome_id] = feasibility.as_dict()
        # Never write 2-deal minibatches to TraceArchive/ledger.jsonl even when
        # val_scenarios is omitted (in which case val defaults to trainset).
        val_size = (
            len(self._config.val_scenarios or self._config.scenarios)
            if self._config is not None
            else 0
        )
        if val_size > 0 and len(evaluated.scenarios) < val_size:
            return
        objectives = dict(evaluated.aggregate_objectives)
        if not objectives:
            objectives = {"score": float(evaluated.primary_score)}
        try:
            self.archive.write_candidate(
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
                    "feasibility": feasibility.as_dict(),
                    **dict(evaluated.metadata),
                },
                overwrite=False,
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
        trajectories = eval_batch.trajectories if hasattr(eval_batch, "trajectories") else []
        for trajectory in trajectories:
            if not isinstance(trajectory, Mapping):
                continue
            for raw in trajectory.get("reflective_cases", ()) or ():
                if not isinstance(raw, Mapping):
                    continue
                item = dict(raw)
                slot = str(item.get("target_slot", ""))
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
                # Ensure the reflective proposer always sees the component and
                # why no targeted trace was available.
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
                    case = ReflectiveCase.from_dict(raw)
                    cases.append(case)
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
        genome = _genome_from_candidate(candidate, base_slots=self._base_slots)
        cases = self._cases_from_dataset(reflective_dataset, components_to_update)
        generation = 0
        if metadata and "iteration_id" in metadata:
            generation = abs(hash(str(metadata["iteration_id"]))) % 10_000
        return dict(
            self.proposer.propose(
                genome=genome,
                cases=cases,
                target_slots=tuple(str(component) for component in components_to_update),
                generation=generation,
                metadata=metadata,
            )
        )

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
        interleaved = [slot for slot in _INTERLEAVED_SLOT_ORDER if slot in active_set]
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
            # Redirect GEPA's logger so CLI JSON on stdout stays parseable.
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
        return OptimizationResult(
            initial_genome=initial_genome,
            pareto_front=frontier,
            history=tuple(records),
            generations_completed=config.generations,
            archive_root=str(self.archive.root) if self.archive is not None else None,
            metadata={
                "backend": "gepa",
                "total_metric_calls": (
                    result.total_metric_calls
                    if hasattr(result, "total_metric_calls")
                    else None
                ),
                "num_candidates": len(records),
            },
        )

    def _records_from_gepa_result(
        self,
        result: Any,
        initial_genome: HarnessGenome,
        config: OptimizationConfig,
    ) -> list[CandidateRecord]:
        candidates = list(
            (result.candidates if hasattr(result, "candidates") else ()) or ()
        )
        if not candidates:
            return []
        scores = list(
            (result.val_aggregate_scores if hasattr(result, "val_aggregate_scores") else ())
            or ()
        )
        parents = list(
            (result.parents if hasattr(result, "parents") else ()) or ()
        )
        subscores = (
            result.val_aggregate_subscores
            if hasattr(result, "val_aggregate_subscores")
            else None
        )
        records: list[CandidateRecord] = []
        for index, candidate in enumerate(candidates):
            genome = _genome_from_candidate(
                dict(candidate) if isinstance(candidate, Mapping) else {},
                base_slots=initial_genome.slots,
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
            feas_info = self._feasibility_by_genome_id.get(
                genome.genome_id, {"feasible": True, "total_violation": 0.0, "violations": {}}
            )
            records.append(
                CandidateRecord(
                    candidate_id=f"gepa-cand-{index:03d}",
                    genome=genome,
                    objective_scores=objective_scores,
                    score=score,
                    generation=index,
                    parent_ids=parent_ids,
                    metadata={
                        "backend": "gepa",
                        "feasible": bool(feas_info.get("feasible", True)),
                        "feasibility": feas_info,
                    },
                )
            )
        _ = initial_genome, config
        return records


__all__ = ["GepaEvolutionBackend"]
