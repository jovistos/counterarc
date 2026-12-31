"""Topology-dispatched meta-game solvers and the faction-indexed league.

Two exact equilibrium concepts are supported:

* ``ZeroSumMinimaxSolver`` - primal/dual HiGHS LPs for two-player zero-sum
  win-share / normalized-EV meta-games.
* ``MaxEntropyCCESolver`` - minimum-regret LP over a 2D focal-vs-opponent
  summary matrix under row-player conditional switching-regret (correlated
  equilibrium, CE <= CCE) incentive constraints, followed by an
  analytic-gradient SLSQP maximum-entropy refinement, with a deterministic
  max-welfare LP fallback.

``MetaGameLeague`` stores a 2D focal-vs-opponent empirical payoff matrix per
faction together with observation counts and exposes equilibrium support
selection for PSRO.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, field_serializer, model_validator
from scipy.optimize import linprog, minimize

from counterarc.core.topology import PayoffKind

from .runner import PopulationAggregate


class MetaEquilibrium(BaseModel):
    """Equilibrium mixture over policies plus its solver diagnostics."""

    model_config = ConfigDict(
        frozen=True, extra="forbid", arbitrary_types_allowed=True
    )

    policy_ids: tuple[str, ...]
    weights: tuple[float, ...]
    value: float
    regret_bound: float
    solver_kind: str
    joint_distribution: np.ndarray | None = None

    @model_validator(mode="after")
    def _normalize_fields(self) -> MetaEquilibrium:
        object.__setattr__(
            self, "policy_ids", tuple(str(item) for item in self.policy_ids)
        )
        clean = [max(0.0, float(weight)) for weight in self.weights]
        total = sum(clean)
        if total > 0.0:
            clean = [value / total for value in clean]
        elif clean:
            clean = [1.0 / len(clean)] * len(clean)
        object.__setattr__(self, "weights", tuple(clean))
        object.__setattr__(self, "regret_bound", max(0.0, float(self.regret_bound)))
        return self

    @field_serializer("joint_distribution")
    def _serialize_joint(self, value: np.ndarray | None) -> Any:
        return None if value is None else value.tolist()

    def weight_of(self, policy_id: str) -> float:
        target = str(policy_id)
        for policy, weight in zip(self.policy_ids, self.weights, strict=True):
            if policy == target:
                return float(weight)
        raise KeyError(f"unknown policy {policy_id!r}")


def _as_square_matrix(payoff: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    matrix = np.asarray(payoff, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("meta-game payoff must be a non-empty square 2-D matrix")
    if not bool(np.isfinite(matrix).all()):
        raise ValueError("meta-game payoff must contain only finite values")
    return matrix


def _normalize(values: Sequence[float]) -> tuple[float, ...]:
    clean = [max(0.0, float(value)) for value in values]
    total = sum(clean)
    if total <= 0.0:
        return tuple(1.0 / len(clean) for _ in clean) if clean else ()
    return tuple(value / total for value in clean)


class ZeroSumMinimaxSolver:
    """Exact primal/dual LP minimax solver for a two-player zero-sum matrix."""

    def solve(
        self,
        payoff_matrix: Sequence[Sequence[float]] | np.ndarray,
        *,
        policy_ids: Sequence[str],
        symmetric: bool = False,
        baseline: float = 0.5,
    ) -> MetaEquilibrium:
        matrix = _as_square_matrix(payoff_matrix)
        rows = matrix.shape[0]
        if len(policy_ids) != rows:
            raise ValueError("policy_ids must match the payoff matrix size")
        if rows == 1:
            return MetaEquilibrium(
                policy_ids=tuple(policy_ids),
                weights=(1.0,),
                value=float(matrix[0, 0]),
                regret_bound=0.0,
                solver_kind="zero_sum_minimax",
            )
        solved_matrix = (
            0.5 * (matrix - matrix.T) + float(baseline) if symmetric else matrix
        )
        row_c = np.zeros(rows + 1, dtype=float)
        row_c[-1] = -1.0
        row_a_ub = np.zeros((rows, rows + 1), dtype=float)
        row_a_ub[:, :rows] = -solved_matrix.T
        row_a_ub[:, -1] = 1.0
        row_a_eq = np.zeros((1, rows + 1), dtype=float)
        row_a_eq[0, :rows] = 1.0
        row_result = linprog(
            row_c,
            A_ub=row_a_ub,
            b_ub=np.zeros(rows, dtype=float),
            A_eq=row_a_eq,
            b_eq=np.array([1.0]),
            bounds=[(0.0, None)] * rows + [(None, None)],
            method="highs",
        )
        if not row_result.success:
            raise RuntimeError(f"row minimax LP failed: {row_result.message}")

        col_c = np.zeros(rows + 1, dtype=float)
        col_c[-1] = 1.0
        col_a_ub = np.zeros((rows, rows + 1), dtype=float)
        col_a_ub[:, :rows] = solved_matrix
        col_a_ub[:, -1] = -1.0
        col_a_eq = np.zeros((1, rows + 1), dtype=float)
        col_a_eq[0, :rows] = 1.0
        col_result = linprog(
            col_c,
            A_ub=col_a_ub,
            b_ub=np.zeros(rows, dtype=float),
            A_eq=col_a_eq,
            b_eq=np.array([1.0]),
            bounds=[(0.0, None)] * rows + [(None, None)],
            method="highs",
        )
        if not col_result.success:
            raise RuntimeError(f"column minimax LP failed: {col_result.message}")

        row_mixture = np.asarray(_normalize(row_result.x[:rows]), dtype=float)
        col_mixture = np.asarray(_normalize(col_result.x[:rows]), dtype=float)
        row_value = float(row_result.x[-1])
        col_value = float(col_result.x[-1])
        weights = _normalize(
            [0.5 * (row_mixture[index] + col_mixture[index]) for index in range(rows)]
        )
        weights_arr = np.asarray(weights, dtype=float)
        # Compute true regret of the actually returned mixture vector against solved_matrix.
        row_worst = float(np.min(solved_matrix.T @ weights_arr))
        col_worst = float(np.max(solved_matrix @ weights_arr))
        regret_bound = max(0.0, row_value - row_worst, col_worst - col_value)
        return MetaEquilibrium(
            policy_ids=tuple(policy_ids),
            weights=weights,
            value=0.5 * (row_value + col_value),
            regret_bound=regret_bound,
            solver_kind="zero_sum_minimax",
        )


def _max_cce_regret(payoff: np.ndarray, sigma: np.ndarray) -> float:
    current = np.sum(sigma * payoff, axis=1)
    deviation = sigma @ payoff.T
    return max(0.0, float(np.max(deviation - current[:, None])))


class MaxEntropyCCESolver:
    """2D row-conditional CE (<= CCE) minimum-regret LP + analytic-gradient max-entropy solver."""

    def solve(
        self,
        payoff_table: Sequence[Sequence[float]] | np.ndarray,
        *,
        policy_ids: Sequence[str],
    ) -> MetaEquilibrium:
        payoff = _as_square_matrix(payoff_table)
        size = payoff.shape[0]
        if len(policy_ids) != size:
            raise ValueError("policy_ids must match the payoff table size")
        if size == 1:
            return MetaEquilibrium(
                policy_ids=tuple(policy_ids),
                weights=(1.0,),
                value=float(payoff[0, 0]),
                regret_bound=0.0,
                solver_kind="max_entropy_cce",
                joint_distribution=np.ones((1, 1), dtype=float),
            )
        variables = size * size
        a_ub = np.zeros((size * size, variables + 1), dtype=float)
        for row in range(size):
            for deviation in range(size):
                constraint = row * size + deviation
                for opponent in range(size):
                    a_ub[constraint, row * size + opponent] = (
                        payoff[deviation, opponent] - payoff[row, opponent]
                    )
                a_ub[constraint, variables] = -1.0
        objective = np.zeros(variables + 1, dtype=float)
        objective[variables] = 1.0
        equality = np.zeros((1, variables + 1), dtype=float)
        equality[0, :variables] = 1.0
        lp_result = linprog(
            objective,
            A_ub=a_ub,
            b_ub=np.zeros(size * size, dtype=float),
            A_eq=equality,
            b_eq=np.array([1.0]),
            bounds=[(0.0, None)] * variables + [(0.0, None)],
            method="highs",
        )
        if not lp_result.success:
            raise RuntimeError(f"minimum-regret CCE LP failed: {lp_result.message}")
        sigma_lp = np.clip(lp_result.x[:variables], 0.0, None)
        sigma_lp = sigma_lp / float(sigma_lp.sum())
        epsilon = max(0.0, float(lp_result.x[variables]))
        allowed = epsilon + 1e-7

        jacobian = np.zeros((size * size, variables), dtype=float)
        for row in range(size):
            for deviation in range(size):
                constraint = row * size + deviation
                for opponent in range(size):
                    jacobian[constraint, row * size + opponent] = (
                        payoff[row, opponent] - payoff[deviation, opponent]
                    )

        def constraint_values(x: np.ndarray) -> np.ndarray:
            sigma = x.reshape(size, size)
            current = np.sum(sigma * payoff, axis=1)
            deviation = sigma @ payoff.T
            out: np.ndarray = (allowed + current[:, None] - deviation).reshape(-1)
            return out

        def objective_fn(x: np.ndarray) -> float:
            clipped = np.maximum(x, 1e-12)
            return float(np.sum(x * np.log(clipped)))

        def objective_grad(x: np.ndarray) -> np.ndarray:
            clipped = np.maximum(x, 1e-12)
            grad: np.ndarray = 1.0 + np.log(clipped)
            return grad

        uniform = np.full(variables, 1.0 / float(variables))
        start = uniform if float(np.min(constraint_values(uniform))) >= -1e-9 else sigma_lp
        constraints = [
            {
                "type": "eq",
                "fun": lambda x: float(np.sum(x) - 1.0),
                "jac": lambda x: np.ones(variables),
            },
            {
                "type": "ineq",
                "fun": constraint_values,
                "jac": lambda x: jacobian,
            },
        ]
        slsqp_result = minimize(
            objective_fn,
            start,
            jac=objective_grad,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * variables,
            constraints=constraints,
            options={"maxiter": 100, "ftol": 1e-9, "disp": False},
        )
        sigma = np.clip(slsqp_result.x.reshape(size, size), 0.0, None)
        if (
            not slsqp_result.success
            or float(sigma.sum()) <= 0.0
            or float(np.min(constraint_values(slsqp_result.x))) < -1e-6
            or _max_cce_regret(payoff, sigma) > allowed + 1e-6
        ):
            sigma = self._max_welfare_lp(payoff, allowed, fallback=sigma_lp.reshape(size, size))
        else:
            sigma = sigma / float(sigma.sum())

        weights = 0.5 * (
            sigma.sum(axis=1) + sigma.sum(axis=0)
        )
        weights = np.asarray(_normalize(weights), dtype=float)
        regret = _max_cce_regret(payoff, sigma)
        return MetaEquilibrium(
            policy_ids=tuple(policy_ids),
            weights=tuple(float(weight) for weight in weights),
            value=float(np.sum(sigma * payoff)),
            regret_bound=float(regret),
            solver_kind="max_entropy_cce",
            joint_distribution=sigma,
        )

    @staticmethod
    def _max_welfare_lp(
        payoff: np.ndarray,
        allowed: float,
        *,
        fallback: np.ndarray,
    ) -> np.ndarray:
        size = payoff.shape[0]
        variables = size * size
        a_ub = np.zeros((size * size, variables), dtype=float)
        for row in range(size):
            for deviation in range(size):
                constraint = row * size + deviation
                for opponent in range(size):
                    a_ub[constraint, row * size + opponent] = (
                        payoff[deviation, opponent] - payoff[row, opponent]
                    )
        equality = np.zeros((1, variables), dtype=float)
        equality[0, :] = 1.0
        result = linprog(
            -payoff.reshape(-1),
            A_ub=a_ub,
            b_ub=np.full(size * size, allowed, dtype=float),
            A_eq=equality,
            b_eq=np.array([1.0]),
            bounds=[(0.0, 1.0)] * variables,
            method="highs",
        )
        if not result.success:
            clipped = np.clip(fallback, 0.0, None)
            normed: np.ndarray = clipped / max(1e-12, float(clipped.sum()))
            return normed
        sigma = np.clip(result.x.reshape(size, size), 0.0, None)
        total = float(sigma.sum())
        if total <= 0.0:
            return fallback
        scaled: np.ndarray = sigma / total
        return scaled


class MetaGameLeague:
    """Faction-indexed empirical payoff tensor with equilibrium support selection."""

    def __init__(
        self,
        policy_ids: Sequence[str] = (),
        *,
        payoff_kind: PayoffKind = "zero_sum",
        baseline_utility: float = 0.5,
        anchor_policy_ids: Sequence[str] = (),
        seed: int = 0,
    ) -> None:
        self.payoff_kind = str(payoff_kind)
        self.baseline_utility = float(baseline_utility)
        self.seed = int(seed)
        self._policies: list[str] = []
        self._index: dict[str, int] = {}
        self._payoffs: dict[str, np.ndarray] = {}
        self._counts: dict[str, np.ndarray] = {}
        self._anchor_ids: tuple[str, ...] = tuple(str(item) for item in anchor_policy_ids)
        for policy_id in policy_ids:
            self.add_policy(policy_id)

    @property
    def policy_ids(self) -> tuple[str, ...]:
        return tuple(self._policies)

    @property
    def anchor_policy_ids(self) -> tuple[str, ...]:
        return self._anchor_ids

    @property
    def size(self) -> int:
        return len(self._policies)

    def index_of(self, policy_id: str) -> int:
        try:
            return self._index[str(policy_id)]
        except KeyError as exc:
            raise KeyError(f"unknown league policy {policy_id!r}") from exc

    def add_policy(self, policy_id: str) -> int:
        clean = str(policy_id)
        if clean in self._index:
            raise ValueError(f"policy {clean!r} is already in the league")
        for faction in list(self._payoffs):
            payoffs = np.pad(
                self._payoffs[faction],
                ((0, 1), (0, 1)),
                mode="constant",
                constant_values=self.baseline_utility,
            )
            counts = np.pad(
                self._counts[faction], ((0, 1), (0, 1)), mode="constant"
            )
            payoffs[-1, -1] = self.baseline_utility
            self._payoffs[faction] = payoffs
            self._counts[faction] = counts.astype(int)
        self._index[clean] = len(self._policies)
        self._policies.append(clean)
        return self._index[clean]

    def _ensure_faction(self, faction: str) -> tuple[np.ndarray, np.ndarray]:
        key = str(faction)
        if key not in self._payoffs:
            size = self.size
            self._payoffs[key] = np.full((size, size), self.baseline_utility)
            self._counts[key] = np.zeros((size, size), dtype=int)
        return self._payoffs[key], self._counts[key]

    @staticmethod
    def _unit(value: float) -> float:
        number = float(value)
        if not np.isfinite(number) or number < 0.0 or number > 1.0:
            raise ValueError(f"normalized utility must be in [0, 1], got {value!r}")
        return number

    def record_payoff(
        self,
        *,
        faction: str,
        focal_policy_id: str,
        opponent_policy_id: str,
        focal_utility: float,
        opponent_utility: float | None = None,
        update_transpose: bool = True,
    ) -> None:
        payoffs, counts = self._ensure_faction(faction)
        row = self.index_of(focal_policy_id)
        col = self.index_of(opponent_policy_id)
        focal = self._unit(focal_utility)

        def update(matrix: np.ndarray, r: int, c: int, value: float) -> None:
            previous = int(counts[r, c])
            matrix[r, c] = (
                float(matrix[r, c]) * previous + value
            ) / float(previous + 1)
            counts[r, c] = previous + 1

        update(payoffs, row, col, focal)
        if update_transpose and row != col:
            transpose_value = (
                self._unit(1.0 - focal)
                if opponent_utility is None
                else self._unit(opponent_utility)
            )
            update(payoffs, col, row, transpose_value)

    def record_evaluation(
        self,
        *,
        focal_policy_id: str,
        opponent_policy_id: str,
        candidate_by_faction: Mapping[str, PopulationAggregate],
        opponent_mean_normalized_utility: float,
        opponent_by_faction: Mapping[str, PopulationAggregate] | None = None,
    ) -> None:
        # In N>=3 general-sum games, ``opponent_by_faction[faction]`` records
        # opponents playing the *other* factions during rotations where focal
        # played ``faction``. In 2-faction zero-sum / team-zero-sum games,
        # ``opponent_by_faction[faction]`` is the opponent's score while playing
        # the *opposing* faction, so its transpose entry belongs in that opposing
        # faction's matrix (leaving per-faction matrices pure).
        is_zero_sum = self.payoff_kind in {"zero_sum", "team_zero_sum"}
        active_factions = [
            str(faction)
            for faction, aggregate in candidate_by_faction.items()
            if int(aggregate.games) > 0
        ]
        opp_map = dict(opponent_by_faction) if opponent_by_faction is not None else {}
        for faction in active_factions:
            aggregate = candidate_by_faction[faction]
            opponent_aggregate = opp_map.get(faction)
            opponent_utility = (
                float(opponent_aggregate.mean_normalized_utility)
                if opponent_aggregate is not None
                and int(opponent_aggregate.games) > 0
                else float(opponent_mean_normalized_utility)
            )
            self.record_payoff(
                faction=faction,
                focal_policy_id=focal_policy_id,
                opponent_policy_id=opponent_policy_id,
                focal_utility=float(aggregate.mean_normalized_utility),
                opponent_utility=opponent_utility,
                update_transpose=False,
            )
            if is_zero_sum and str(focal_policy_id) != str(opponent_policy_id):
                if len(active_factions) == 2:
                    transpose_faction = (
                        active_factions[1]
                        if faction == active_factions[0]
                        else active_factions[0]
                    )
                elif len(active_factions) == 1:
                    transpose_faction = faction
                else:
                    continue
                self.record_payoff(
                    faction=transpose_faction,
                    focal_policy_id=opponent_policy_id,
                    opponent_policy_id=focal_policy_id,
                    focal_utility=opponent_utility,
                    update_transpose=False,
                )

    @property
    def payoffs_by_faction(self) -> dict[str, np.ndarray]:
        return {faction: matrix.copy() for faction, matrix in self._payoffs.items()}

    @property
    def counts_by_faction(self) -> dict[str, np.ndarray]:
        return {faction: matrix.copy() for faction, matrix in self._counts.items()}

    @property
    def has_observations(self) -> bool:
        return any(bool((counts > 0).any()) for counts in self._counts.values())

    def _composite_payoff_matrix(self) -> np.ndarray:
        if self.size == 0:
            return np.zeros((0, 0), dtype=float)
        matrices = []
        for faction in self._payoffs:
            counts = self._counts[faction]
            if not bool((counts > 0).any()):
                continue
            matrix = np.full((self.size, self.size), self.baseline_utility, dtype=float)
            mask = counts > 0
            matrix[mask] = self._payoffs[faction][mask]
            matrices.append(matrix)
        if not matrices:
            return np.full((self.size, self.size), self.baseline_utility, dtype=float)
        mean_matrix: np.ndarray = np.mean(np.stack(matrices), axis=0)
        return mean_matrix

    def solve(self) -> MetaEquilibrium:
        if self.size == 0:
            raise ValueError("cannot solve a meta-game with no policies")
        matrix = self._composite_payoff_matrix()
        if self.payoff_kind in {"zero_sum", "team_zero_sum"}:
            return ZeroSumMinimaxSolver().solve(
                matrix,
                policy_ids=self._policies,
                symmetric=True,
                baseline=self.baseline_utility,
            )
        return MaxEntropyCCESolver().solve(matrix, policy_ids=self._policies)

    def equilibrium_weights(self) -> dict[str, float]:
        equilibrium = self.solve()
        return {
            policy: float(weight)
            for policy, weight in zip(
                equilibrium.policy_ids, equilibrium.weights, strict=True
            )
        }

    def select_matchup_opponents(
        self,
        exclude: Collection[str] = (),
        max_support: int = 3,
    ) -> tuple[str, ...]:
        excluded = {str(policy_id) for policy_id in exclude}
        available = [
            policy_id for policy_id in self._policies if policy_id not in excluded
        ]
        if not available:
            return ()
        limit = max(1, int(max_support))
        if not self.has_observations:
            anchors = [
                policy_id for policy_id in self._anchor_ids if policy_id in available
            ]
            pool = anchors + [policy_id for policy_id in available if policy_id not in anchors]
            return tuple(pool[:limit])
        weights = self.equilibrium_weights()
        ranked = sorted(
            available,
            key=lambda policy_id: (-float(weights.get(policy_id, 0.0)), policy_id),
        )
        selected = [
            policy_id
            for policy_id in ranked
            if float(weights.get(policy_id, 0.0)) >= 0.05
        ][:limit]
        if not selected:
            selected = ranked[:1]
        anchors = [
            policy_id for policy_id in self._anchor_ids if policy_id in available
        ]
        if anchors and not any(policy_id in anchors for policy_id in selected):
            if len(selected) < limit:
                selected.append(anchors[0])
            else:
                selected[-1] = anchors[0]
        return tuple(dict.fromkeys(selected))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "policy_ids": list(self._policies),
            "payoff_kind": self.payoff_kind,
            "baseline_utility": self.baseline_utility,
            "anchor_policy_ids": list(self._anchor_ids),
            "seed": self.seed,
            "payoffs_by_faction": {
                faction: matrix.tolist() for faction, matrix in self._payoffs.items()
            },
            "counts_by_faction": {
                faction: matrix.tolist() for faction, matrix in self._counts.items()
            },
        }
        if self.size:
            payload["equilibrium"] = self.solve().model_dump(
                mode="json", exclude_none=True
            )
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> MetaGameLeague:
        league = cls(
            policy_ids=(),
            payoff_kind=payload.get("payoff_kind", "zero_sum"),
            baseline_utility=float(payload.get("baseline_utility", 0.5)),
            anchor_policy_ids=tuple(payload.get("anchor_policy_ids", ())),
            seed=int(payload.get("seed", 0)),
        )
        for policy_id in payload.get("policy_ids", ()):
            league.add_policy(str(policy_id))
        for faction, raw_matrix in dict(payload.get("payoffs_by_faction", {})).items():
            matrix = np.asarray(raw_matrix, dtype=float)
            league._payoffs[str(faction)] = matrix
        for faction, raw_counts in dict(payload.get("counts_by_faction", {})).items():
            league._counts[str(faction)] = np.asarray(raw_counts, dtype=int)
        return league


__all__ = [
    "MaxEntropyCCESolver",
    "MetaEquilibrium",
    "MetaGameLeague",
    "ZeroSumMinimaxSolver",
]
