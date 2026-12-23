"""Bounded best-response unilateral regret (approx NashConv) over a move deck.

The evaluator records the baseline profile utility for every faction, searches
a small set of mutated best responses through a structural mutation proposer (or
a custom mutator), and reports per-faction regret in normalized and raw units.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
from scipy.stats import spearmanr

from counterarc.core.genome_schema import HarnessGenome, ReflectiveCase

from .runner import EvaluationSummary, PopulationAggregate


@dataclass(frozen=True)
class OpponentTendencyDossier:
    """Compact summary of a target policy's exploitable tendencies."""

    target_genome_id: str
    faction_utilities: Mapping[str, float] = field(default_factory=dict)
    weakest_faction: str = ""
    fallback_rates: Mapping[str, float] = field(default_factory=dict)
    brier_scores: Mapping[str, float] = field(default_factory=dict)
    clean_speech_rates: Mapping[str, float] = field(default_factory=dict)
    anti_cipher_violations: tuple[str, ...] = ()

    @classmethod
    def from_summary(
        cls, target_genome_id: str, summary: EvaluationSummary
    ) -> OpponentTendencyDossier:
        faction_utilities: dict[str, float] = {}
        fallback_rates: dict[str, float] = {}
        brier_scores: dict[str, float] = {}
        clean_speech_rates: dict[str, float] = {}
        for faction, agg in summary.candidate_by_faction.items():
            key = str(faction)
            faction_utilities[key] = float(agg.mean_normalized_utility)
            if isinstance(agg, PopulationAggregate):
                fallback_rates[key] = float(agg.speech_fallback_rate)
                clean_speech_rates[key] = float(agg.clean_speech_rate)
                if agg.brier_score is not None:
                    brier_scores[key] = float(agg.brier_score)
        weakest = (
            min(faction_utilities.items(), key=lambda item: (item[1], item[0]))[0]
            if faction_utilities
            else ""
        )
        violations = (
            tuple(summary.anti_cipher_violations)
            if isinstance(summary, EvaluationSummary)
            else ()
        )
        return cls(
            target_genome_id=str(target_genome_id),
            faction_utilities=faction_utilities,
            weakest_faction=weakest,
            fallback_rates=fallback_rates,
            brier_scores=brier_scores,
            clean_speech_rates=clean_speech_rates,
            anti_cipher_violations=violations,
        )

    def to_adversarial_cases(
        self, target_slots: Sequence[str]
    ) -> tuple[ReflectiveCase, ...]:
        """Build targeted adversarial ``ReflectiveCase`` prompts from the dossier."""
        slots = tuple(str(s) for s in target_slots)
        if not slots:
            return ()
        cases: list[ReflectiveCase] = []
        belief_slot = (
            "likelihood_modulator.py"
            if "likelihood_modulator.py" in slots
            else slots[0]
        )
        value_slot = (
            "leaf_evaluator.py"
            if "leaf_evaluator.py" in slots
            else slots[0]
        )
        frontier_slot = (
            "frontier_policy.py"
            if "frontier_policy.py" in slots
            else slots[0]
        )
        if self.brier_scores:
            worst_faction, worst_brier = max(
                self.brier_scores.items(), key=lambda item: (item[1], item[0])
            )
            cases.append(
                ReflectiveCase(
                    case_id=f"adv_brier_{worst_faction}",
                    step=0,
                    target_slot=belief_slot,
                    category="adversarial_belief_exploit",
                    severity=min(1.0, max(0.3, worst_brier)),
                    summary=(
                        f"Target {self.target_genome_id} shows Brier error {worst_brier:.3f} "
                        f"in faction {worst_faction}; exploit its miscalibrated posterior updates."
                    ),
                    metrics={"worst_brier": float(worst_brier)},
                )
            )
        if self.weakest_faction:
            weak_u = self.faction_utilities.get(self.weakest_faction, 0.5)
            cases.append(
                ReflectiveCase(
                    case_id=f"adv_faction_{self.weakest_faction}",
                    step=0,
                    target_slot=value_slot,
                    category="adversarial_valuation_exploit",
                    severity=min(1.0, max(0.35, 1.0 - weak_u)),
                    summary=(
                        f"Target {self.target_genome_id} is weakest in faction {self.weakest_faction} "
                        f"(utility={weak_u:.3f}); sharpen value/risk trade-offs to pressure this weakness."
                    ),
                    metrics={"weakest_utility": float(weak_u)},
                )
            )
        if self.clean_speech_rates:
            worst_f, worst_clean = min(
                self.clean_speech_rates.items(), key=lambda item: (item[1], item[0])
            )
            if worst_clean < 0.98:
                cases.append(
                    ReflectiveCase(
                        case_id=f"adv_frontier_{worst_f}",
                        step=0,
                        target_slot=frontier_slot,
                        category="adversarial_frontier_exploit",
                        severity=min(1.0, max(0.3, 1.0 - worst_clean)),
                        summary=(
                            f"Target {self.target_genome_id} exhibits degraded clean speech rate "
                            f"{worst_clean:.3f} in faction {worst_f}; exploit cautious/noisy turns."
                        ),
                        metrics={"clean_speech_rate": float(worst_clean)},
                    )
                )
        return tuple(cases)

    def as_dict(self) -> dict[str, Any]:
        return {
            "target_genome_id": self.target_genome_id,
            "faction_utilities": dict(self.faction_utilities),
            "weakest_faction": self.weakest_faction,
            "fallback_rates": dict(self.fallback_rates),
            "brier_scores": dict(self.brier_scores),
            "clean_speech_rates": dict(self.clean_speech_rates),
            "anti_cipher_violations": list(self.anti_cipher_violations),
        }


def spearman_rank_calibration(
    approx_values: Sequence[float],
    exact_values: Sequence[float],
) -> float:
    """Returns Spearman rank correlation between approx regret and exact NashConv."""
    if len(approx_values) != len(exact_values):
        raise ValueError("approx_values and exact_values must have equal length")
    if len(approx_values) < 2:
        return 0.0
    a = np.asarray([float(v) for v in approx_values], dtype=float)
    b = np.asarray([float(v) for v in exact_values], dtype=float)
    if float(np.std(a)) <= 1e-12 or float(np.std(b)) <= 1e-12:
        return 0.0
    res = spearmanr(a, b)
    corr = float(res.statistic)
    return 0.0 if not np.isfinite(corr) else corr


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
        self,
        baseline: HarnessGenome,
        *,
        cases: Sequence[ReflectiveCase] = (),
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
                        cases=cases,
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
        evaluate_heldout: ProfileEvaluator | None = None,
    ) -> RegretReport:
        baseline_summary = self.evaluate_profile(baseline_genome)
        dossier = OpponentTendencyDossier.from_summary(
            baseline_genome.genome_id, baseline_summary
        )
        adversarial_cases = dossier.to_adversarial_cases(self.target_slots)
        baseline_utilities = {
            str(faction): float(aggregate.mean_normalized_utility)
            for faction, aggregate in baseline_summary.candidate_by_faction.items()
        }
        baseline_raw = {
            str(faction): float(aggregate.mean_raw_utility)
            for faction, aggregate in baseline_summary.candidate_by_faction.items()
        }
        if mutations is None:
            mutations = self._generate_mutations(
                baseline_genome, cases=adversarial_cases
            )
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
        in_sample_regret = {
            faction: max(
                0.0, best_utilities[faction] - baseline_utilities.get(faction, 0.0)
            )
            for faction in best_utilities
        }
        metadata: dict[str, Any] = {
            "mutations_evaluated": len(mutations),
            "opponent_dossier": dossier.as_dict(),
            "adversarial_cases_count": len(adversarial_cases),
            "heldout_validated": evaluate_heldout is not None,
            "in_sample_regret_by_faction": dict(in_sample_regret),
            "in_sample_approx_nash_conv": float(sum(in_sample_regret.values())),
        }

        if evaluate_heldout is not None:
            # Re-evaluate baseline and selected per-faction best responses on the
            # held-out split to eliminate positive max-noise selection bias.
            ho_base_summary = evaluate_heldout(baseline_genome)
            ho_base_u = {
                str(faction): float(aggregate.mean_normalized_utility)
                for faction, aggregate in ho_base_summary.candidate_by_faction.items()
            }
            ho_base_raw = {
                str(faction): float(aggregate.mean_raw_utility)
                for faction, aggregate in ho_base_summary.candidate_by_faction.items()
            }
            ho_eval_cache: dict[str, EvaluationSummary] = {
                baseline_genome.genome_id: ho_base_summary
            }
            ho_best_u = dict(ho_base_u)
            ho_best_raw = dict(ho_base_raw)
            for faction, br_genome in best_genomes.items():
                if br_genome.genome_id not in ho_eval_cache:
                    ho_eval_cache[br_genome.genome_id] = evaluate_heldout(br_genome)
                ho_summary = ho_eval_cache[br_genome.genome_id]
                agg = ho_summary.candidate_by_faction.get(faction)
                if agg is not None:
                    ho_best_u[faction] = float(agg.mean_normalized_utility)
                    ho_best_raw[faction] = float(agg.mean_raw_utility)
            baseline_utilities = ho_base_u
            baseline_raw = ho_base_raw
            best_utilities = ho_best_u
            best_raw = ho_best_raw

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
            metadata=metadata,
        )


__all__ = [
    "Mutator",
    "MutationProposer",
    "OpponentTendencyDossier",
    "ProfileEvaluator",
    "RegretReport",
    "UnilateralRegretEvaluator",
    "spearman_rank_calibration",
]
