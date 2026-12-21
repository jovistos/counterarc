"""Policy-space response-oracle league and exact Meta-Nash mixture solver.

The league stores two empirical win-rate matrices because a candidate's Good
and Evil seats have different strategic incentives.  A single population
mixture is used for matchmaking; it is obtained by solving the zero-sum matrix
game defined by the average of the two faction payoffs.  The LP formulation is
small and exact, so no external game-theory dependency is needed beyond SciPy.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linprog

GEN0_POLICY_IDS: tuple[str, ...] = (
    "Gen0-CounterArc",
    "Gen0-Shallow",
    "Gen0-Random",
)


@dataclass(frozen=True)
class LeaguePolicy:
    """One immutable member of the PSRO policy pool."""

    policy_id: str
    genome_id: str | None = None
    generation: int = 0
    kind: str = "candidate"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True)
class MetaNashSolution:
    """Row/column mixtures and value for a zero-sum meta-game.

    Both row and column players appear because the empirical meta-game need not
    be symmetric.  ``weights`` averages the two equilibrium mixtures and is the
    table distribution used when sampling an opponent.
    """

    row_mixture: tuple[float, ...]
    col_mixture: tuple[float, ...]
    value: float
    objective: float = 0.0

    @property
    def weights(self) -> tuple[float, ...]:
        if len(self.row_mixture) != len(self.col_mixture):
            raise ValueError("row and column mixtures have different support")
        averaged = [
            0.5 * (float(left) + float(right))
            for left, right in zip(self.row_mixture, self.col_mixture, strict=True)
        ]
        total = sum(averaged)
        if total <= 0.0:
            return tuple(1.0 / len(averaged) for _ in averaged) if averaged else ()
        return tuple(value / total for value in averaged)

    def sample_index(self, rng: random.Random, *, column: bool = False) -> int:
        return _sample_index(self.col_mixture if column else self.row_mixture, rng)

    def as_dict(self) -> dict[str, Any]:
        return {
            "row_mixture": list(self.row_mixture),
            "col_mixture": list(self.col_mixture),
            "weights": list(self.weights),
            "value": float(self.value),
            "objective": float(self.objective),
        }


def _sample_index(weights: Sequence[float], rng: random.Random) -> int:
    if not weights:
        raise ValueError("cannot sample from an empty mixture")
    draw = rng.random() * sum(max(0.0, float(weight)) for weight in weights)
    cumulative = 0.0
    for index, weight in enumerate(weights):
        cumulative += max(0.0, float(weight))
        if draw <= cumulative:
            return index
    return len(weights) - 1


def _clean_mixture(values: Sequence[float]) -> tuple[float, ...]:
    clean = [max(0.0, float(value)) for value in values]
    total = sum(clean)
    if total <= 0.0:
        return tuple(1.0 / len(clean) for _ in clean) if clean else ()
    return tuple(value / total for value in clean)


def solve_zero_sum_matrix(
    payoff: Sequence[Sequence[float]] | np.ndarray,
    *,
    epsilon: float = 0.0,
) -> MetaNashSolution:
    """Solves a two-player zero-sum matrix game with exact LP constraints.

    The row player maximizes the worst-case expected payoff.  The column
    player's dual LP is solved separately so each side's mixture is available;
    the two values agree numerically but both are retained for diagnostics.
    """
    matrix = np.asarray(payoff, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("payoff must be a non-empty 2-D matrix")
    if not bool(np.isfinite(matrix).all()):
        raise ValueError("payoff matrix must contain only finite values")
    rows, cols = matrix.shape
    if epsilon < 0.0:
        raise ValueError("epsilon must be >= 0")

    # Row player: max v subject to A^T p >= v and sum(p) = 1.
    row_c = np.zeros(rows + 1, dtype=float)
    row_c[-1] = -1.0
    row_a_ub = np.zeros((cols, rows + 1), dtype=float)
    row_a_ub[:, :rows] = -matrix.T
    row_a_ub[:, -1] = 1.0
    row_b_ub = np.full(cols, float(epsilon), dtype=float)
    row_a_eq = np.zeros((1, rows + 1), dtype=float)
    row_a_eq[0, :rows] = 1.0
    row_bounds: list[tuple[float | None, float | None]] = [(0.0, None)] * rows
    row_bounds.append((None, None))
    row_result = linprog(
        row_c,
        A_ub=row_a_ub,
        b_ub=row_b_ub,
        A_eq=row_a_eq,
        b_eq=np.array([1.0]),
        bounds=row_bounds,
        method="highs",
    )
    if not row_result.success:
        raise RuntimeError(f"row Meta-Nash LP failed: {row_result.message}")

    # Column player: min w subject to A q <= w and sum(q) = 1.
    col_c = np.zeros(cols + 1, dtype=float)
    col_c[-1] = 1.0
    col_a_ub = np.zeros((rows, cols + 1), dtype=float)
    col_a_ub[:, :cols] = matrix
    col_a_ub[:, -1] = -1.0
    col_b_ub = np.full(rows, float(epsilon), dtype=float)
    col_a_eq = np.zeros((1, cols + 1), dtype=float)
    col_a_eq[0, :cols] = 1.0
    col_bounds: list[tuple[float | None, float | None]] = [(0.0, None)] * cols
    col_bounds.append((None, None))
    col_result = linprog(
        col_c,
        A_ub=col_a_ub,
        b_ub=col_b_ub,
        A_eq=col_a_eq,
        b_eq=np.array([1.0]),
        bounds=col_bounds,
        method="highs",
    )
    if not col_result.success:
        raise RuntimeError(f"column Meta-Nash LP failed: {col_result.message}")

    row_mixture = _clean_mixture(row_result.x[:rows])
    col_mixture = _clean_mixture(col_result.x[:cols])
    row_value = float(row_result.x[-1])
    col_value = float(col_result.x[-1])
    value = 0.5 * (row_value + col_value)
    return MetaNashSolution(
        row_mixture=row_mixture,
        col_mixture=col_mixture,
        value=value,
        objective=value,
    )


class PSROLeague:
    """Empirical policy pool with faction-specific payoff matrices."""

    def __init__(
        self,
        policies: Sequence[LeaguePolicy | str] | None = None,
        *,
        seed: int = 0,
        auto_seed: bool = True,
    ) -> None:
        self.seed = int(seed)
        self._rng = random.Random(self.seed)
        self._policies: list[LeaguePolicy] = []
        self._index: dict[str, int] = {}
        self._good = np.zeros((0, 0), dtype=float)
        self._evil = np.zeros((0, 0), dtype=float)
        self._observed_good = np.zeros((0, 0), dtype=bool)
        self._observed_evil = np.zeros((0, 0), dtype=bool)
        self._side_payoffs: dict[str, np.ndarray] = {}
        self._observed_sides: dict[str, np.ndarray] = {}
        if auto_seed:
            self.seed_gen0()
        for policy in policies or ():
            self.add_policy(policy)

    # -- Pool management -------------------------------------------------
    @property
    def policies(self) -> tuple[LeaguePolicy, ...]:
        return tuple(self._policies)

    @property
    def size(self) -> int:
        return len(self._policies)

    def seed_gen0(self) -> tuple[LeaguePolicy, ...]:
        added: list[LeaguePolicy] = []
        existing = {policy.policy_id for policy in self._policies}
        for index, policy_id in enumerate(GEN0_POLICY_IDS):
            if policy_id in existing:
                continue
            kind = "gen0" if index == 0 else ("shallow" if index == 1 else "random")
            policy = LeaguePolicy(
                policy_id=policy_id,
                genome_id=None,
                generation=0,
                kind=kind,
                metadata={"seed": self.seed},
            )
            self.add_policy(policy)
            added.append(policy)
        return tuple(added)

    def _grow(self, size: int) -> None:
        self._good = np.pad(self._good, ((0, size), (0, size)), mode="constant")
        self._evil = np.pad(self._evil, ((0, size), (0, size)), mode="constant")
        self._observed_good = np.pad(
            self._observed_good, ((0, size), (0, size)), mode="constant"
        )
        self._observed_evil = np.pad(
            self._observed_evil, ((0, size), (0, size)), mode="constant"
        )
        for side_key in list(self._side_payoffs):
            self._side_payoffs[side_key] = np.pad(
                self._side_payoffs[side_key], ((0, size), (0, size)), mode="constant"
            )
            self._observed_sides[side_key] = np.pad(
                self._observed_sides[side_key], ((0, size), (0, size)), mode="constant"
            )

    def add_policy(self, policy: LeaguePolicy | str) -> LeaguePolicy:
        clean = LeaguePolicy(policy_id=policy) if isinstance(policy, str) else policy
        if clean.policy_id in self._index:
            raise ValueError(f"policy {clean.policy_id!r} is already in the league")
        self._grow(1)
        self._index[clean.policy_id] = len(self._policies)
        self._policies.append(clean)
        return clean

    def index_of(self, policy_id: str) -> int:
        try:
            return self._index[str(policy_id)]
        except KeyError as exc:
            raise KeyError(f"unknown league policy {policy_id!r}") from exc

    def policy(self, policy_id: str) -> LeaguePolicy:
        return self._policies[self.index_of(policy_id)]

    def set_policy_genome(self, policy_id: str, genome_id: str) -> None:
        index = self.index_of(policy_id)
        old = self._policies[index]
        self._policies[index] = LeaguePolicy(
            policy_id=old.policy_id,
            genome_id=str(genome_id),
            generation=old.generation,
            kind=old.kind,
            metadata=old.metadata,
        )

    # -- Empirical matrices ---------------------------------------------
    @property
    def good_payoff_matrix(self) -> np.ndarray:
        return self._good.copy()

    @property
    def evil_payoff_matrix(self) -> np.ndarray:
        return self._evil.copy()

    @property
    def good_payoffs(self) -> np.ndarray:
        return self.good_payoff_matrix

    @property
    def evil_payoffs(self) -> np.ndarray:
        return self.evil_payoff_matrix

    @property
    def payoff_matrix(self) -> np.ndarray:
        """Combined faction matrix used for meta-game selection."""
        combined = np.full_like(self._good, 0.5, dtype=float)
        good_mask = self._observed_good
        evil_mask = self._observed_evil
        both = good_mask & evil_mask
        combined[good_mask & ~evil_mask] = self._good[good_mask & ~evil_mask]
        combined[evil_mask & ~good_mask] = self._evil[evil_mask & ~good_mask]
        combined[both] = 0.5 * (self._good[both] + self._evil[both])
        return combined

    def record_payoff(
        self,
        row_policy: str,
        col_policy: str,
        *,
        good: float | None = None,
        evil: float | None = None,
    ) -> None:
        row = self.index_of(row_policy)
        col = self.index_of(col_policy)
        if good is not None:
            value = float(good)
            if not 0.0 <= value <= 1.0:
                raise ValueError("good payoff must be a win rate in [0, 1]")
            self._good[row, col] = value
            self._observed_good[row, col] = True
        if evil is not None:
            value = float(evil)
            if not 0.0 <= value <= 1.0:
                raise ValueError("evil payoff must be a win rate in [0, 1]")
            self._evil[row, col] = value
            self._observed_evil[row, col] = True

    def record_outcome(
        self,
        row_policy: str,
        col_policy: str,
        *,
        good_wins: float | None = None,
        evil_wins: float | None = None,
        good_rate: float | None = None,
        evil_rate: float | None = None,
    ) -> None:
        """Convenience adapter accepting common win/wr keyword spellings."""
        self.record_payoff(
            row_policy,
            col_policy,
            good=good_wins if good_wins is not None else good_rate,
            evil=evil_wins if evil_wins is not None else evil_rate,
        )

    def record_duplicate_result(
        self,
        row_policy: str,
        col_policy: str,
        *,
        candidate_good_win: bool,
        candidate_evil_win: bool,
    ) -> None:
        self.record_payoff(
            row_policy,
            col_policy,
            good=1.0 if candidate_good_win else 0.0,
            evil=1.0 if candidate_evil_win else 0.0,
        )

    def record_general_sum_payoff(
        self,
        row_policy: str,
        col_policy: str,
        *,
        utility: float | None = None,
        side_utilities: Mapping[str, float] | None = None,
    ) -> None:
        """Records normalized ``[0, 1]`` N-party / general-sum utility scores."""
        row = self.index_of(row_policy)
        col = self.index_of(col_policy)
        per_side: dict[str, float] = {}
        if side_utilities is not None:
            for side, raw_val in side_utilities.items():
                val = float(raw_val)
                if not 0.0 <= val <= 1.0:
                    raise ValueError(
                        f"side utility for {side!r} must be in [0, 1], got {val}"
                    )
                side_key = str(side)
                if side_key not in self._side_payoffs:
                    self._side_payoffs[side_key] = np.zeros(
                        (self.size, self.size), dtype=float
                    )
                    self._observed_sides[side_key] = np.zeros(
                        (self.size, self.size), dtype=bool
                    )
                self._side_payoffs[side_key][row, col] = val
                self._observed_sides[side_key][row, col] = True
                per_side[side_key] = val
        if utility is None:
            if not per_side:
                raise ValueError(
                    "record_general_sum_payoff requires utility or side_utilities"
                )
            mean_val = sum(per_side.values()) / float(len(per_side))
        else:
            mean_val = float(utility)
            if not 0.0 <= mean_val <= 1.0:
                raise ValueError(f"utility must be in [0, 1], got {mean_val}")
        if len(per_side) >= 2:
            ordered = list(per_side.values())
            mid = max(1, len(ordered) // 2)
            first_half = sum(ordered[:mid]) / float(mid)
            second_half = sum(ordered[mid:]) / float(len(ordered) - mid)
            self.record_payoff(row_policy, col_policy, good=first_half, evil=second_half)
        else:
            self.record_payoff(row_policy, col_policy, good=mean_val, evil=mean_val)

    @property
    def side_payoff_matrices(self) -> dict[str, np.ndarray]:
        return {side: mat.copy() for side, mat in self._side_payoffs.items()}

    # -- Equilibrium -----------------------------------------------------
    def solve_meta_nash(
        self,
        payoff_matrix: Sequence[Sequence[float]] | np.ndarray | None = None,
    ) -> MetaNashSolution:
        if self.size == 0:
            raise ValueError("cannot solve the Meta-Nash equilibrium of an empty league")
        matrix = self.payoff_matrix if payoff_matrix is None else np.asarray(payoff_matrix, dtype=float)
        if matrix.shape != (self.size, self.size):
            raise ValueError(
                f"meta-game must be {self.size}x{self.size}, got {matrix.shape}"
            )
        return solve_zero_sum_matrix(matrix)

    meta_nash = solve_meta_nash

    def equilibrium_weights(self) -> dict[str, float]:
        solution = self.solve_meta_nash()
        return {
            policy.policy_id: float(weight)
            for policy, weight in zip(self._policies, solution.weights, strict=True)
        }

    meta_nash_weights = equilibrium_weights

    def sample_policy(
        self,
        rng: random.Random | None = None,
        *,
        column: bool = False,
        exclude: Sequence[str] = (),
    ) -> LeaguePolicy:
        if self.size == 0:
            raise ValueError("cannot sample an empty league")
        exclude_set = {str(policy_id) for policy_id in exclude}
        if len(exclude_set) >= self.size:
            raise ValueError("every policy is excluded")
        solution = self.solve_meta_nash()
        weights = list(solution.col_mixture if column else solution.row_mixture)
        for index, policy in enumerate(self._policies):
            if policy.policy_id in exclude_set:
                weights[index] = 0.0
        active_rng = rng or self._rng
        return self._policies[_sample_index(weights, active_rng)]

    sample_opponent = sample_policy

    def sample_table(
        self,
        *,
        seats: int,
        rng: random.Random | None = None,
        exclude: Sequence[str] = (),
    ) -> tuple[LeaguePolicy, ...]:
        """Samples a mixed-opponent table for the requested number of seats."""
        if seats < 1:
            raise ValueError("seats must be >= 1")
        active_rng = rng or self._rng
        return tuple(
            self.sample_policy(active_rng, column=True, exclude=exclude)
            for _ in range(int(seats))
        )

    def mixed_table_weights(self, seats: int) -> dict[str, float]:
        solution = self.solve_meta_nash()
        return {
            policy.policy_id: float(weight) * seats
            for policy, weight in zip(self._policies, solution.col_mixture, strict=True)
        }

    def to_dict(self) -> dict[str, Any]:
        solution = self.solve_meta_nash() if self.size else None
        payload: dict[str, Any] = {
            "policies": [
                {
                    "policy_id": policy.policy_id,
                    "genome_id": policy.genome_id,
                    "generation": policy.generation,
                    "kind": policy.kind,
                    "metadata": dict(policy.metadata),
                }
                for policy in self._policies
            ],
            "good_payoff_matrix": self._good.tolist(),
            "evil_payoff_matrix": self._evil.tolist(),
            "combined_payoff_matrix": self.payoff_matrix.tolist(),
            "meta_nash": solution.as_dict() if solution is not None else None,
        }
        if self._side_payoffs:
            payload["side_payoff_matrices"] = {
                side: mat.tolist() for side, mat in self._side_payoffs.items()
            }
        return payload


__all__ = [
    "GEN0_POLICY_IDS",
    "LeaguePolicy",
    "MetaNashSolution",
    "PSROLeague",
    "solve_zero_sum_matrix",
]
