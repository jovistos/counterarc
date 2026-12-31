"""Bounded best-response unilateral regret (approx NashConv) over a move deck.

The evaluator records the baseline profile utility for every faction, searches
a bounded set of sandbox-validated, canonically distinct best-response mutants
through a :class:`~counterarc.core.ports.GenomeProposer` (or custom mutator),
and selects ``best_response_genome`` on held-out utilities whenever
``evaluate_heldout`` is supplied.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator
from scipy.stats import spearmanr

from counterarc.core.genome import (
    GenomeSchema,
    HarnessGenome,
    ReflectiveCase,
    SlotRole,
)
from counterarc.core.ports import GenomeProposer
from counterarc.core.sandbox import SandboxValidator

from .runner import EvaluationSummary, PopulationAggregate


class OpponentTendencyDossier(BaseModel):
    """Compact summary of a target policy's exploitable tendencies."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_genome_id: str
    faction_utilities: dict[str, float] = Field(default_factory=dict)
    weakest_faction: str = ""
    fallback_rates: dict[str, float] = Field(default_factory=dict)
    brier_scores: dict[str, float] = Field(default_factory=dict)
    clean_speech_rates: dict[str, float] = Field(default_factory=dict)
    anti_cipher_violations: tuple[str, ...] = ()

    @field_validator(
        "faction_utilities",
        "fallback_rates",
        "brier_scores",
        "clean_speech_rates",
        mode="before",
    )
    @classmethod
    def _coerce_float_map(cls, value: Any) -> dict[str, float]:
        if isinstance(value, Mapping):
            return {str(k): float(v) for k, v in value.items()}
        return {}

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
        self,
        target_slots: Sequence[str] = (),
        *,
        schema: GenomeSchema | None = None,
    ) -> tuple[ReflectiveCase, ...]:
        """Builds role-targeted adversarial ``ReflectiveCase`` prompts from the dossier."""
        slots = tuple(str(s) for s in target_slots)
        if not slots and schema is None:
            return ()

        def _slot_for(role: SlotRole) -> str:
            if schema is not None:
                if schema.has_role(role):
                    spec = schema.slot_for_role(role)
                    if not slots or spec.name in slots:
                        return spec.name
                return slots[0] if slots else ""
            return slots[0] if len(slots) == 1 else ""

        cases: list[ReflectiveCase] = []
        if self.brier_scores:
            worst_faction, worst_brier = max(
                self.brier_scores.items(), key=lambda item: (item[1], item[0])
            )
            cases.append(
                ReflectiveCase(
                    case_id=f"adv_brier_{worst_faction}",
                    step=0,
                    target_role=SlotRole.BELIEF_MODULATOR,
                    target_slot=_slot_for(SlotRole.BELIEF_MODULATOR),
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
                    target_role=SlotRole.LEAF_EVALUATOR,
                    target_slot=_slot_for(SlotRole.LEAF_EVALUATOR),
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
                        target_role=SlotRole.FRONTIER_POLICY,
                        target_slot=_slot_for(SlotRole.FRONTIER_POLICY),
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


class RegretReport(BaseModel):
    """Per-faction unilateral regret diagnostics for one profile."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    baseline_utilities: dict[str, float] = Field(default_factory=dict)
    baseline_utilities_raw: dict[str, float] = Field(default_factory=dict)
    best_response_utilities: dict[str, float] = Field(default_factory=dict)
    best_response_utilities_raw: dict[str, float] = Field(default_factory=dict)
    regret_by_faction: dict[str, float] = Field(default_factory=dict)
    approx_nash_conv: float = 0.0
    approx_nash_conv_raw: float = 0.0
    best_response_policy_ids: dict[str, str] = Field(default_factory=dict)
    mutant_genome_ids: tuple[str, ...] = ()
    metadata: dict[str, Any] = Field(default_factory=dict)
    best_genome_by_faction: dict[str, HarnessGenome] = Field(default_factory=dict)
    best_response_genome: HarnessGenome | None = None

    @field_validator(
        "baseline_utilities",
        "baseline_utilities_raw",
        "best_response_utilities",
        "best_response_utilities_raw",
        "regret_by_faction",
        mode="before",
    )
    @classmethod
    def _coerce_float_dict(cls, value: Any) -> dict[str, float]:
        if isinstance(value, Mapping):
            return {str(k): float(v) for k, v in value.items()}
        return {}

    @field_validator("best_response_policy_ids", mode="before")
    @classmethod
    def _coerce_str_dict(cls, value: Any) -> dict[str, str]:
        if isinstance(value, Mapping):
            return {str(k): str(v) for k, v in value.items()}
        return {}

    @field_validator("best_genome_by_faction", mode="before")
    @classmethod
    def _coerce_genome_dict(cls, value: Any) -> dict[str, Any]:
        if isinstance(value, Mapping):
            return {str(k): v for k, v in value.items()}
        return {}

    @field_validator("metadata", mode="before")
    @classmethod
    def _coerce_meta(cls, value: Any) -> dict[str, Any]:
        if isinstance(value, Mapping):
            return dict(value)
        return {}


ProfileEvaluator = Callable[[HarnessGenome], EvaluationSummary]
Mutator = Callable[[HarnessGenome, int], HarnessGenome]
Rung0CheckFn = Callable[[HarnessGenome, HarnessGenome], bool]


class UnilateralRegretEvaluator:
    """Computes approx NashConv from a bounded best-response search."""

    def __init__(
        self,
        evaluate_profile: ProfileEvaluator,
        *,
        proposer: GenomeProposer | None = None,
        mutator: Mutator | None = None,
        schema: GenomeSchema | None = None,
        sandbox: SandboxValidator | None = None,
        rung0_validator: Rung0CheckFn | None = None,
        target_slots: Sequence[str] = (),
        max_mutations: int = 4,
        archive: Any | None = None,
    ) -> None:
        self.evaluate_profile = evaluate_profile
        self.proposer = proposer
        self.mutator = mutator
        self.schema = schema
        self.sandbox = sandbox or SandboxValidator()
        self.rung0_validator = rung0_validator
        self.target_slots = tuple(str(slot) for slot in target_slots)
        self.max_mutations = max(1, int(max_mutations))
        self.archive = archive

    def _validate_mutant(
        self, baseline: HarnessGenome, mutant: HarnessGenome
    ) -> bool:
        """Validates every changed Python slot and optional Rung-0 gate."""
        for slot, text in mutant.slots.items():
            if text == baseline.slots.get(slot):
                continue
            is_py = (
                self.schema.slot(slot).is_python
                if self.schema is not None and slot in self.schema.slots
                else (
                    mutant.slot_kinds.get(slot) or baseline.slot_kinds.get(slot)
                )
                == "python"
            )
            if not is_py:
                continue
            if self.schema is not None and slot in self.schema.slots:
                res = self.sandbox.validate_runtime(self.schema.slot(slot), str(text))
            else:
                res = self.sandbox.validate(str(text))
            if not res.ok:
                return False
        if self.rung0_validator is not None:
            try:
                if not bool(self.rung0_validator(baseline, mutant)):
                    return False
            except Exception:  # noqa: BLE001
                return False
        return True

    def _filter_mutations(
        self,
        baseline: HarnessGenome,
        candidates: Sequence[HarnessGenome],
    ) -> tuple[HarnessGenome, ...]:
        seen_hashes: set[str] = {baseline.genome_hash}
        accepted: list[HarnessGenome] = []
        for mutant in candidates:
            if mutant.genome_hash in seen_hashes:
                continue
            if not self._validate_mutant(baseline, mutant):
                continue
            seen_hashes.add(mutant.genome_hash)
            accepted.append(mutant)
        return tuple(accepted)

    def _generate_mutations(
        self,
        baseline: HarnessGenome,
        *,
        cases: Sequence[ReflectiveCase] = (),
    ) -> tuple[HarnessGenome, ...]:
        raw_mutations: list[HarnessGenome] = []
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
                    batch = self.proposer.propose(
                        baseline,
                        cases=cases,
                        target_slots=slots,
                        generation=index,
                        archive=self.archive,
                    )
                    updates = batch.updates
                except (KeyError, TypeError, ValueError):
                    updates = {}
                if updates:
                    generated = baseline.with_slots(
                        updates,
                        genome_id=f"{baseline.genome_id}_br{index}",
                        generation=baseline.generation + 1,
                        parent_ids=(baseline.genome_id,),
                    )
            if generated is not None and generated.genome_hash != baseline.genome_hash:
                raw_mutations.append(generated)
        return self._filter_mutations(baseline, raw_mutations)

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
        adversarial_cases = dossier.to_adversarial_cases(
            self.target_slots, schema=self.schema
        )
        baseline_utilities = {
            str(faction): float(aggregate.mean_normalized_utility)
            for faction, aggregate in baseline_summary.candidate_by_faction.items()
        }
        baseline_raw = {
            str(faction): float(aggregate.mean_raw_utility)
            for faction, aggregate in baseline_summary.candidate_by_faction.items()
        }
        if mutations is None:
            active_mutations = self._generate_mutations(
                baseline_genome, cases=adversarial_cases
            )
        else:
            active_mutations = self._filter_mutations(baseline_genome, mutations)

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
        for mutant in active_mutations:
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
            "mutations_evaluated": len(active_mutations),
            "opponent_dossier": dossier.model_dump(mode="json"),
            "adversarial_cases_count": len(adversarial_cases),
            "heldout_validated": evaluate_heldout is not None,
            "in_sample_regret_by_faction": dict(in_sample_regret),
            "in_sample_approx_nash_conv": float(sum(in_sample_regret.values())),
        }

        if evaluate_heldout is not None:
            # Re-evaluate baseline and candidate best responses on the held-out
            # split to eliminate in-sample selection bias in regret AND
            # ``best_response_genome`` selection.
            ho_base_summary = evaluate_heldout(baseline_genome)
            ho_base_u = {
                str(faction): float(aggregate.mean_normalized_utility)
                for faction, aggregate in ho_base_summary.candidate_by_faction.items()
            }
            ho_base_raw = {
                str(faction): float(aggregate.mean_raw_utility)
                for faction, aggregate in ho_base_summary.candidate_by_faction.items()
            }
            base_hash = baseline_genome.genome_hash
            ho_eval_cache: dict[str, EvaluationSummary] = {
                base_hash: ho_base_summary
            }
            ho_best_u = dict(ho_base_u)
            ho_best_raw = dict(ho_base_raw)
            ho_best_ids: dict[str, str] = {
                faction: baseline_genome.genome_id for faction in ho_base_u
            }
            ho_best_genomes: dict[str, HarnessGenome] = {
                faction: baseline_genome for faction in ho_base_u
            }

            candidate_pool: dict[str, HarnessGenome] = {
                g.genome_hash: g for g in (*best_genomes.values(), best_response_genome)
            }
            for ghash, cand_genome in candidate_pool.items():
                if ghash not in ho_eval_cache:
                    ho_eval_cache[ghash] = evaluate_heldout(cand_genome)

            for faction, br_genome in best_genomes.items():
                ho_summary = ho_eval_cache[br_genome.genome_hash]
                agg = ho_summary.candidate_by_faction.get(faction)
                if agg is not None and float(agg.mean_normalized_utility) > ho_best_u.get(
                    faction, float("-inf")
                ):
                    ho_best_u[faction] = float(agg.mean_normalized_utility)
                    ho_best_raw[faction] = float(agg.mean_raw_utility)
                    ho_best_ids[faction] = br_genome.genome_id
                    ho_best_genomes[faction] = br_genome

            best_ho_genome = baseline_genome
            best_ho_score = sum(ho_base_u.values())
            for ghash, cand_genome in candidate_pool.items():
                if ghash == base_hash:
                    continue
                ho_summary = ho_eval_cache[ghash]
                cand_score = sum(
                    float(agg.mean_normalized_utility)
                    for agg in ho_summary.candidate_by_faction.values()
                )
                if cand_score > best_ho_score:
                    best_ho_score = cand_score
                    best_ho_genome = cand_genome

            baseline_utilities = ho_base_u
            baseline_raw = ho_base_raw
            best_utilities = ho_best_u
            best_raw = ho_best_raw
            best_ids = ho_best_ids
            best_genomes = ho_best_genomes
            best_response_genome = best_ho_genome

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
            mutant_genome_ids=tuple(mutant.genome_id for mutant in active_mutations),
            metadata=metadata,
        )


__all__ = [
    "GenomeProposer",
    "Mutator",
    "OpponentTendencyDossier",
    "ProfileEvaluator",
    "RegretReport",
    "Rung0CheckFn",
    "UnilateralRegretEvaluator",
    "spearman_rank_calibration",
]
