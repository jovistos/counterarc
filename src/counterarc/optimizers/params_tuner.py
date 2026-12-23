"""Zero-LLM continuous ``PARAMS`` optimizer (Latin-Hypercube + Sep-CMA-ES).

Uses only ``numpy`` (zero new third-party dependencies) to search the bounded
numeric ``PARAMS`` headers extracted from a genome's Python slots via
:func:`counterarc.core.sandbox.extract_slot_params`.  Evaluates candidates
using a fast offline scorer (such as :class:`OfflineTraceEvaluator`) and
returns the top non-dominated offline elites for downstream live paired racing.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from counterarc.core.genome_schema import (
    DEFAULT_COGNITIVE_SCHEMA,
    GenomeSchema,
    HarnessGenome,
)
from counterarc.core.sandbox import (
    SandboxValidator,
    extract_slot_params,
    replace_slot_params,
)

from .offline_ope import OfflineOPEScore, OfflineTraceEvaluator


@dataclass(frozen=True)
class ParamCoord:
    """One bounded numeric coordinate across a genome's Python slots."""

    slot: str
    key: str
    low: float
    high: float

    def to_value(self, u: float) -> float:
        clipped = max(0.0, min(1.0, float(u)))
        return float(self.low + clipped * (self.high - self.low))

    def to_unit(self, value: float) -> float:
        span = self.high - self.low
        if span <= 1e-12:
            return 0.5
        return max(0.0, min(1.0, float(value - self.low) / span))


@dataclass(frozen=True)
class TunedCandidate:
    """A validated genome produced by offline ``PARAMS`` tuning."""

    genome: HarnessGenome
    score: float
    objectives: Mapping[str, float] = field(default_factory=dict)
    ope_score: OfflineOPEScore | None = None
    origin: str = "sep_cma_es"


@dataclass(frozen=True)
class ParamsTuningResult:
    """Summary of an offline Latin-Hypercube + Sep-CMA-ES run."""

    elites: tuple[TunedCandidate, ...]
    evaluated_count: int
    valid_count: int
    dimensions: int
    coordinates: tuple[ParamCoord, ...]


def extract_param_vector(
    genome: HarnessGenome,
    target_slots: Sequence[str] | None = None,
) -> tuple[list[ParamCoord], np.ndarray]:
    """Extracts ordered ``(coords, unit_vector)`` from Python slots with ``PARAMS``."""
    slots = tuple(target_slots) if target_slots is not None else tuple(sorted(genome.slots))
    coords: list[ParamCoord] = []
    values: list[float] = []
    for slot in slots:
        if not slot.endswith(".py"):
            continue
        source = genome.slots.get(slot)
        if not source:
            continue
        extracted = extract_slot_params(source)
        if extracted is None:
            continue
        params, bounds = extracted
        for key in sorted(params):
            if key not in bounds:
                continue
            lo, hi = bounds[key]
            coord = ParamCoord(slot=slot, key=key, low=float(lo), high=float(hi))
            coords.append(coord)
            values.append(coord.to_unit(float(params[key])))
    return coords, np.asarray(values, dtype=float)


def apply_param_vector(
    base_genome: HarnessGenome,
    coords: Sequence[ParamCoord],
    unit_vector: Sequence[float] | np.ndarray,
    *,
    genome_id: str,
    generation: int | None = None,
) -> HarnessGenome:
    """Materializes a new genome by applying ``unit_vector`` to ``PARAMS`` headers."""
    grouped: dict[str, dict[str, float]] = {}
    for coord, u in zip(coords, unit_vector, strict=True):
        grouped.setdefault(coord.slot, {})[coord.key] = coord.to_value(float(u))
    updates: dict[str, str] = {}
    for slot, partial in grouped.items():
        source = base_genome.slots.get(slot, "")
        extracted = extract_slot_params(source)
        if extracted is None:
            continue
        current_params, _bounds = extracted
        merged = dict(current_params)
        merged.update(partial)
        updates[slot] = replace_slot_params(source, merged)
    return base_genome.with_slots(
        updates,
        genome_id=genome_id,
        generation=base_genome.generation if generation is None else int(generation),
        parent_ids=(base_genome.genome_id,),
    )


def latin_hypercube_sample(
    n_samples: int,
    dim: int,
    *,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generates a stratified Latin-Hypercube sample in ``[0, 1]^dim``."""
    n = max(1, int(n_samples))
    d = max(1, int(dim))
    result = np.zeros((n, d), dtype=float)
    for col in range(d):
        perm = rng.permutation(n)
        jitter = rng.random(n)
        result[:, col] = (perm + jitter) / float(n)
    return result


def _non_dominated_elites(
    candidates: Sequence[TunedCandidate],
    top_k: int,
) -> tuple[TunedCandidate, ...]:
    """Returns up to ``top_k`` non-dominated elites ordered by primary score."""
    if not candidates:
        return ()
    obj_names = sorted({k for c in candidates for k in c.objectives})
    if not obj_names:
        ordered = sorted(candidates, key=lambda c: (-c.score, c.genome.genome_id))
        return tuple(ordered[:top_k])

    def _vec(c: TunedCandidate) -> tuple[float, ...]:
        return tuple(float(c.objectives.get(k, float("-inf"))) for k in obj_names)

    front: list[TunedCandidate] = []
    for cand in candidates:
        cv = _vec(cand)
        dominated = False
        for other in candidates:
            if other is cand:
                continue
            ov = _vec(other)
            if all(o >= v for o, v in zip(ov, cv, strict=True)) and any(
                o > v for o, v in zip(ov, cv, strict=True)
            ):
                dominated = True
                break
        if not dominated:
            front.append(cand)
    front.sort(key=lambda c: (-c.score, c.genome.genome_id))
    if len(front) >= top_k:
        return tuple(front[:top_k])
    chosen_ids = {c.genome.genome_id for c in front}
    remainder = [
        c
        for c in sorted(candidates, key=lambda c: (-c.score, c.genome.genome_id))
        if c.genome.genome_id not in chosen_ids
    ]
    return tuple((*front, *remainder)[:top_k])


class ParamsTuner:
    """Latin-Hypercube + Sep-CMA-ES tuner over bounded ``PARAMS`` vectors."""

    def __init__(
        self,
        *,
        sandbox: SandboxValidator | None = None,
        schema: GenomeSchema = DEFAULT_COGNITIVE_SCHEMA,
        seed: int = 0,
    ) -> None:
        self.sandbox = sandbox or SandboxValidator()
        self.schema = schema
        self.seed = int(seed)

    def _validate(self, genome: HarnessGenome, slots: Sequence[str]) -> bool:
        for slot in slots:
            if not slot.endswith(".py"):
                continue
            spec = self.schema.slot(slot)
            if not self.sandbox.validate_runtime(spec, genome.slots[slot]).ok:
                return False
        return True

    def tune(
        self,
        base_genome: HarnessGenome,
        evaluator: OfflineTraceEvaluator | Callable[[HarnessGenome], OfflineOPEScore],
        *,
        target_slots: Sequence[str] | None = None,
        lhs_samples: int = 12,
        cma_generations: int = 6,
        population_size: int | None = None,
        top_k: int = 3,
        sigma0: float = 0.20,
    ) -> ParamsTuningResult:
        """Runs LHS + Sep-CMA-ES and returns top-``k`` non-dominated offline elites."""
        effective_slots = target_slots
        if isinstance(evaluator, OfflineTraceEvaluator):
            active_ope = set(evaluator.active_slots())
            if not active_ope:
                return ParamsTuningResult(
                    elites=(),
                    evaluated_count=0,
                    valid_count=0,
                    dimensions=0,
                    coordinates=(),
                )
            if effective_slots is None:
                effective_slots = tuple(sorted(active_ope))
            else:
                effective_slots = tuple(
                    slot for slot in effective_slots if slot in active_ope
                )
        coords, x0 = extract_param_vector(base_genome, target_slots=effective_slots)
        dim = len(coords)
        if dim == 0:
            return ParamsTuningResult(
                elites=(),
                evaluated_count=0,
                valid_count=0,
                dimensions=0,
                coordinates=(),
            )
        active_slots = tuple(dict.fromkeys(c.slot for c in coords))
        score_fn = evaluator.evaluate if isinstance(evaluator, OfflineTraceEvaluator) else evaluator
        rng = np.random.default_rng(self.seed)

        evaluated: list[TunedCandidate] = []
        eval_count = 0

        def _eval_vec(vec: np.ndarray, origin: str, idx: int) -> TunedCandidate | None:
            nonlocal eval_count
            clipped = np.clip(vec, 0.0, 1.0)
            candidate = apply_param_vector(
                base_genome,
                coords,
                clipped,
                genome_id=f"{base_genome.genome_id}-p{origin[:3]}{idx}",
            )
            eval_count += 1
            if not self._validate(candidate, active_slots):
                return None
            ope = score_fn(candidate)
            if not ope.valid:
                return None
            tc = TunedCandidate(
                genome=candidate,
                score=float(ope.combined_score),
                objectives=ope.objectives(),
                ope_score=ope,
                origin=origin,
            )
            evaluated.append(tc)
            return tc

        # Always include baseline seed.
        _eval_vec(x0, "base", 0)

        # Phase 1: Latin-Hypercube exploration.
        lhs_vecs = latin_hypercube_sample(max(1, int(lhs_samples)), dim, rng=rng)
        best_vec = x0.copy()
        best_score = evaluated[0].score if evaluated else float("-inf")
        for i, vec in enumerate(lhs_vecs, start=1):
            tc = _eval_vec(vec, "lhs", i)
            if tc is not None and tc.score > best_score:
                best_score = tc.score
                best_vec = np.clip(vec, 0.0, 1.0)

        # Phase 2: Separable (diagonal) CMA-ES refinement.
        lam = (
            max(4, int(population_size))
            if population_size is not None
            else max(6, 4 + int(3 * math.log(dim + 1)))
        )
        mu = max(2, lam // 2)
        weights = np.asarray(
            [math.log(mu + 0.5) - math.log(i + 1) for i in range(mu)], dtype=float
        )
        weights = weights / float(weights.sum())
        mu_eff = float(1.0 / np.sum(weights**2))

        c_sigma = (mu_eff + 2.0) / (dim + mu_eff + 5.0)
        d_sigma = 1.0 + 2.0 * max(0.0, math.sqrt((mu_eff - 1.0) / (dim + 1.0)) - 1.0) + c_sigma
        c_c = (4.0 + mu_eff / dim) / (dim + 4.0 + 2.0 * mu_eff / dim)
        c_1 = 2.0 / ((dim + 1.3) ** 2 + mu_eff)
        c_mu = min(
            1.0 - c_1,
            2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((dim + 2.0) ** 2 + mu_eff),
        )
        chi_n = math.sqrt(dim) * (1.0 - 1.0 / (4.0 * dim) + 1.0 / (21.0 * dim**2))

        mean = best_vec.copy()
        sigma = float(max(0.02, min(0.5, sigma0)))
        diag_c = np.ones(dim, dtype=float)
        p_sigma = np.zeros(dim, dtype=float)
        p_c = np.zeros(dim, dtype=float)

        counter = 0
        for _gen in range(max(0, int(cma_generations))):
            diag_d = np.sqrt(np.maximum(1e-8, diag_c))
            samples: list[tuple[float, np.ndarray, np.ndarray]] = []
            for _k in range(lam):
                counter += 1
                z = rng.standard_normal(dim)
                y = diag_d * z
                x = np.clip(mean + sigma * y, 0.0, 1.0)
                tc = _eval_vec(x, "cma", counter)
                if tc is None:
                    continue
                samples.append((tc.score, x, z))
            if len(samples) < 2:
                continue
            samples.sort(key=lambda item: -item[0])
            top_n = min(mu, len(samples))
            eff_w = weights[:top_n]
            eff_w = eff_w / float(eff_w.sum())

            old_mean = mean.copy()
            mean = np.sum(
                [w * s[1] for w, s in zip(eff_w, samples[:top_n], strict=True)],
                axis=0,
            )
            z_mean = np.sum(
                [w * s[2] for w, s in zip(eff_w, samples[:top_n], strict=True)],
                axis=0,
            )
            p_sigma = (1.0 - c_sigma) * p_sigma + math.sqrt(
                c_sigma * (2.0 - c_sigma) * mu_eff
            ) * z_mean
            norm_ps = float(np.linalg.norm(p_sigma))
            h_sigma = 1.0 if norm_ps / max(1e-8, chi_n) < 1.5 else 0.0
            y_mean = (mean - old_mean) / max(1e-8, sigma)
            p_c = (1.0 - c_c) * p_c + h_sigma * math.sqrt(
                c_c * (2.0 - c_c) * mu_eff
            ) * y_mean
            rank_mu = np.sum(
                [
                    w * ((s[1] - old_mean) / max(1e-8, sigma)) ** 2
                    for w, s in zip(eff_w, samples[:top_n], strict=True)
                ],
                axis=0,
            )
            diag_c = (
                (1.0 - c_1 - c_mu) * diag_c
                + c_1 * (p_c**2 + (1.0 - h_sigma) * c_c * (2.0 - c_c) * diag_c)
                + c_mu * rank_mu
            )
            diag_c = np.clip(diag_c, 1e-4, 16.0)
            sigma = float(
                np.clip(
                    sigma * math.exp((c_sigma / d_sigma) * (norm_ps / chi_n - 1.0)),
                    0.01,
                    0.50,
                )
            )

        elites = _non_dominated_elites(evaluated, max(1, int(top_k)))
        return ParamsTuningResult(
            elites=elites,
            evaluated_count=eval_count,
            valid_count=len(evaluated),
            dimensions=dim,
            coordinates=tuple(coords),
        )


def promote_params_elites(
    result: ParamsTuningResult,
    online_eval_fn: Callable[[HarnessGenome], float],
) -> TunedCandidate | None:
    """Evaluates offline elites on live online paired racing and returns the winner."""
    if not result.elites:
        return None
    best: TunedCandidate | None = None
    best_score = float("-inf")
    for elite in result.elites:
        live = float(online_eval_fn(elite.genome))
        if live > best_score:
            best_score = live
            best = TunedCandidate(
                genome=elite.genome,
                score=live,
                objectives=elite.objectives,
                ope_score=elite.ope_score,
                origin=f"{elite.origin}_online",
            )
    return best


__all__ = [
    "ParamCoord",
    "ParamsTuner",
    "ParamsTuningResult",
    "TunedCandidate",
    "apply_param_vector",
    "extract_param_vector",
    "latin_hypercube_sample",
    "promote_params_elites",
]
