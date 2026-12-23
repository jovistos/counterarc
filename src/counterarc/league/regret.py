"""Bounded best-response unilateral regret (approx NashConv) over a move deck.

The evaluator records the baseline profile utility for every faction, searches
a small set of mutated best responses through a structural mutation proposer (or
a custom mutator), and reports per-faction regret in normalized and raw units.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from counterarc.core.genome_schema import HarnessGenome, ReflectiveCase

from .runner import EvaluationSummary


@runtime_checkable
class MutationProposer(Protocol):
    """Structural proposer used to generate best-response mutations."""

    def propose(
        self,
        *,
        genome: HarnessGenome,
        cases: Sequence[ReflectiveCase],
        target_slots: Sequence[str],
        generation: int = 0,
    ) -> Mapping[str, str]: ...


@dataclass(frozen=True)
class RegretReport:
    """Per-faction unilateral regret diagnostics for one profile."""

    baseline_utilities: Mapping[str, float] = field(default_factory=dict)
    baseline_utilities_raw: Mapping[str, float] = field(default_factory=dict)
    best_response_utilities: Mapping[str, float] = field(default_factory=dict)
    best_response_utilities_raw: Mapping[str, float] = field(default_factory=dict)
    regret_by_faction: Mapping[str, float] = field(default_factory=dict)
    approx_nash_conv: float = 0.0
    approx_nash_conv_raw: float = 0.0
    best_response_policy_ids: Mapping[str, str] = field(default_factory=dict)
    mutant_genome_ids: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    best_genome_by_faction: Mapping[str, HarnessGenome] = field(default_factory=dict)
    best_response_genome: HarnessGenome | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "baseline_utilities", {str(k): float(v) for k, v in self.baseline_utilities.items()}
        )
        object.__setattr__(
            self,
            "baseline_utilities_raw",
            {str(k): float(v) for k, v in self.baseline_utilities_raw.items()},
        )
        object.__setattr__(
            self,
            "best_response_utilities",
            {str(k): float(v) for k, v in self.best_response_utilities.items()},
        )
        object.__setattr__(
            self,
            "best_response_utilities_raw",
            {str(k): float(v) for k, v in self.best_response_utilities_raw.items()},
        )
        object.__setattr__(
            self, "regret_by_faction", {str(k): float(v) for k, v in self.regret_by_faction.items()}
        )
        object.__setattr__(
            self,
            "best_response_policy_ids",
            {str(k): str(v) for k, v in self.best_response_policy_ids.items()},
        )
        object.__setattr__(
            self,
            "best_genome_by_faction",
            {str(k): v for k, v in self.best_genome_by_faction.items()},
        )
        object.__setattr__(
            self, "mutant_genome_ids", tuple(str(item) for item in self.mutant_genome_ids)
        )
        object.__setattr__(self, "metadata", dict(self.metadata))

    def as_dict(self) -> dict[str, Any]:
        return {
            "baseline_utilities": dict(self.baseline_utilities),
            "baseline_utilities_raw": dict(self.baseline_utilities_raw),
            "best_response_utilities": dict(self.best_response_utilities),
            "best_response_utilities_raw": dict(self.best_response_utilities_raw),
            "regret_by_faction": dict(self.regret_by_faction),
            "approx_nash_conv": float(self.approx_nash_conv),
            "approx_nash_conv_raw": float(self.approx_nash_conv_raw),
            "best_response_policy_ids": dict(self.best_response_policy_ids),
            "best_genome_by_faction": {
                str(faction): genome.to_dict()
                for faction, genome in self.best_genome_by_faction.items()
            },
            "best_response_genome": (
                self.best_response_genome.to_dict()
                if self.best_response_genome is not None
                else None
            ),
            "mutant_genome_ids": list(self.mutant_genome_ids),
            "metadata": dict(self.metadata),
        }


ProfileEvaluator = Callable[[HarnessGenome], EvaluationSummary]
Mutator = Callable[[HarnessGenome, int], HarnessGenome]


class UnilateralRegretEvaluator:
    """Computes approx NashConv from a bounded best-response search."""

    def __init__(
        self,
        evaluate_profile: ProfileEvaluator,
        *,
        proposer: MutationProposer | None = None,
        mutator: Mutator | None = None,
        target_slots: Sequence[str] = (),
        max_mutations: int = 4,
    ) -> None:
        self.evaluate_profile = evaluate_profile
        self.proposer = proposer
        self.mutator = mutator
        self.target_slots = tuple(str(slot) for slot in target_slots)
        self.max_mutations = max(1, int(max_mutations))

    def _generate_mutations(
        self, baseline: HarnessGenome
    ) -> tuple[HarnessGenome, ...]:
        mutations: list[HarnessGenome] = []
        for index in range(self.max_mutations):
            generated: HarnessGenome | None = None
            if self.mutator is not None:
                try:
                    candidate = self.mutator(baseline, index)
                except (KeyError, TypeError, ValueError):
                    candidate = None
                if isinstance(candidate, HarnessGenome):
                    generated = candidate
            elif self.proposer is not None:
                slots = (
                    (self.target_slots[index % len(self.target_slots)],)
                    if self.target_slots
                    else ()
                )
                try:
                    updates = self.proposer.propose(
                        genome=baseline,
                        cases=(),
                        target_slots=slots,
                        generation=index,
                    )
                except (KeyError, TypeError, ValueError):
                    updates = {}
                if updates:
                    generated = baseline.with_slots(
                        updates,
                        genome_id=f"{baseline.genome_id}_br{index}",
                        generation=baseline.generation + 1,
                        parent_ids=(baseline.genome_id,),
                    )
            if generated is not None and generated.genome_id != baseline.genome_id:
                mutations.append(generated)
        return tuple(mutations)

    def evaluate(
        self,
        baseline_genome: HarnessGenome,
        *,
        mutations: Sequence[HarnessGenome] | None = None,
    ) -> RegretReport:
        baseline_summary = self.evaluate_profile(baseline_genome)
        baseline_utilities = {
            str(faction): float(aggregate.mean_normalized_utility)
            for faction, aggregate in baseline_summary.candidate_by_faction.items()
        }
        baseline_raw = {
            str(faction): float(aggregate.mean_raw_utility)
            for faction, aggregate in baseline_summary.candidate_by_faction.items()
        }
        if mutations is None:
            mutations = self._generate_mutations(baseline_genome)
        best_utilities = dict(baseline_utilities)
        best_raw = dict(baseline_raw)
        best_ids: dict[str, str] = {
            faction: baseline_genome.genome_id for faction in baseline_utilities
        }
        best_genomes: dict[str, HarnessGenome] = {
            faction: baseline_genome for faction in baseline_utilities
        }
        best_response_genome = baseline_genome
        best_response_score = sum(baseline_utilities.values())
        for mutant in mutations:
            summary = self.evaluate_profile(mutant)
            mutant_utilities: dict[str, float] = {}
            for faction, aggregate in summary.candidate_by_faction.items():
                key = str(faction)
                utility = float(aggregate.mean_normalized_utility)
                raw = float(aggregate.mean_raw_utility)
                mutant_utilities[key] = utility
                if utility > best_utilities.get(key, float("-inf")):
                    best_utilities[key] = utility
                    best_raw[key] = raw
                    best_ids[key] = mutant.genome_id
                    best_genomes[key] = mutant
            mutant_score = sum(mutant_utilities.values())
            if mutant_score > best_response_score:
                best_response_score = mutant_score
                best_response_genome = mutant
        regret = {
            faction: max(
                0.0, best_utilities[faction] - baseline_utilities.get(faction, 0.0)
            )
            for faction in best_utilities
        }
        regret_raw = {
            faction: max(0.0, best_raw[faction] - baseline_raw.get(faction, 0.0))
            for faction in best_raw
        }
        return RegretReport(
            baseline_utilities=baseline_utilities,
            baseline_utilities_raw=baseline_raw,
            best_response_utilities=best_utilities,
            best_response_utilities_raw=best_raw,
            regret_by_faction=regret,
            approx_nash_conv=float(sum(regret.values())),
            approx_nash_conv_raw=float(sum(regret_raw.values())),
            best_response_policy_ids=best_ids,
            best_genome_by_faction=best_genomes,
            best_response_genome=best_response_genome,
            mutant_genome_ids=tuple(
                mutant.genome_id for mutant in mutations
            ),
            metadata={"mutations_evaluated": len(mutations)},
        )


__all__ = [
    "Mutator",
    "MutationProposer",
    "ProfileEvaluator",
    "RegretReport",
    "UnilateralRegretEvaluator",
]
