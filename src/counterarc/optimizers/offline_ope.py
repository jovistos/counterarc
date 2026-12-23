"""Zero-LLM offline trace-replay evaluator (OPE) for rapid genome screening.

Replays harvested per-step telemetry from ``TraceArchive``'s payload bank:

* ``likelihood_modulator.py``: fast exact Bayesian belief-update replay over
  captured ``ActionLikelihoodOp`` / modulation sequences and ground-truth
  labels, scored with proper half-Brier score (``0.5 * sum((p - y)^2)``) and
  cross-entropy log-loss.
* ``leaf_evaluator.py``: counterfactual value-ranking concordance against
  realized normalized deal utilities.
* ``frontier_policy.py``: catastrophic-prune penalty when a winning or
  highest-realized-utility action is dropped by the shield, plus ranking score.

All imports stay strictly inside ``counterarc.core``, ``counterarc.archive``,
and ``canonarc``'s public ``tom`` API to preserve the 5-layer DAG.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from counterarc.core.epistemic_ir import ObservationEvent
from counterarc.core.genome_schema import DEFAULT_COGNITIVE_SCHEMA, HarnessGenome
from counterarc.core.sandbox import SandboxedSlotRunner, clamp, safe_float


@dataclass(frozen=True)
class ReplayBeliefStep:
    """One captured observation + modulation payload paired with ground truth."""

    actor_id: str
    payload: Mapping[str, Any]
    labels: tuple[str, ...]
    label_likelihoods: Mapping[str, float]
    true_label: str = ""
    legal_action_count: int = 2
    step: int = 0
    prior_before: Mapping[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "actor_id": self.actor_id,
            "payload": dict(self.payload),
            "labels": list(self.labels),
            "label_likelihoods": {k: float(v) for k, v in self.label_likelihoods.items()},
            "true_label": self.true_label,
            "legal_action_count": int(self.legal_action_count),
            "step": int(self.step),
            "prior_before": {k: float(v) for k, v in self.prior_before.items()},
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ReplayBeliefStep:
        return cls(
            actor_id=str(raw.get("actor_id", "")),
            payload=dict(raw.get("payload", {})),
            labels=tuple(str(x) for x in raw.get("labels", ())),
            label_likelihoods={
                str(k): float(v) for k, v in dict(raw.get("label_likelihoods", {})).items()
            },
            true_label=str(raw.get("true_label", "")),
            legal_action_count=max(1, int(raw.get("legal_action_count", 2))),
            step=int(raw.get("step", 0)),
            prior_before={
                str(k): float(v) for k, v in dict(raw.get("prior_before", {})).items()
            },
        )


@dataclass(frozen=True)
class ReplayLeafRecord:
    """One captured leaf-evaluation payload paired with realized utility."""

    payload: Mapping[str, Any]
    realized_utility: float
    group_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "payload": dict(self.payload),
            "realized_utility": float(self.realized_utility),
            "group_id": self.group_id,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ReplayLeafRecord:
        return cls(
            payload=dict(raw.get("payload", {})),
            realized_utility=float(raw.get("realized_utility", 0.5)),
            group_id=str(raw.get("group_id", "")),
        )


@dataclass(frozen=True)
class ReplayFrontierRecord:
    """One captured frontier-policy turn paired with the best realized action."""

    payload: Mapping[str, Any]
    chosen_action_id: str = ""
    best_action_id: str = ""
    realized_utility: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "payload": dict(self.payload),
            "chosen_action_id": self.chosen_action_id,
            "best_action_id": self.best_action_id,
            "realized_utility": float(self.realized_utility),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ReplayFrontierRecord:
        return cls(
            payload=dict(raw.get("payload", {})),
            chosen_action_id=str(raw.get("chosen_action_id", "")),
            best_action_id=str(raw.get("best_action_id", "")),
            realized_utility=float(raw.get("realized_utility", 0.5)),
        )


@dataclass(frozen=True)
class ReplayEpisode:
    """Optional full ObservationEvent sequence for external tracker injection."""

    episode_id: str
    events: tuple[ObservationEvent, ...] = ()
    ground_truth_labels: Mapping[str, str] = field(default_factory=dict)
    realized_utility: float = 0.5


@dataclass(frozen=True)
class OfflineOPEScore:
    """Multi-objective offline evaluation summary for a candidate genome."""

    genome_id: str
    brier_score: float = 0.0
    log_loss: float = 0.0
    calibration_utility: float = 1.0
    q_ranking_score: float = 0.5
    catastrophic_prune_penalty: float = 0.0
    combined_score: float = 0.5
    belief_steps_replayed: int = 0
    leaf_records_replayed: int = 0
    frontier_records_replayed: int = 0
    valid: bool = True
    error: str = ""

    def objectives(self) -> dict[str, float]:
        return {
            "calibration_utility": float(self.calibration_utility),
            "q_ranking_score": float(self.q_ranking_score),
            "safety_no_prune": float(1.0 - self.catastrophic_prune_penalty),
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "genome_id": self.genome_id,
            "brier_score": float(self.brier_score),
            "log_loss": float(self.log_loss),
            "calibration_utility": float(self.calibration_utility),
            "q_ranking_score": float(self.q_ranking_score),
            "catastrophic_prune_penalty": float(self.catastrophic_prune_penalty),
            "combined_score": float(self.combined_score),
            "belief_steps_replayed": int(self.belief_steps_replayed),
            "leaf_records_replayed": int(self.leaf_records_replayed),
            "frontier_records_replayed": int(self.frontier_records_replayed),
            "valid": bool(self.valid),
            "error": self.error,
        }


def _concordance(predictions: Sequence[float], targets: Sequence[float]) -> float:
    """Pairwise ranking concordance in ``[0, 1]`` (0.5 when no informative pairs)."""
    n = min(len(predictions), len(targets))
    if n < 2:
        return 0.5
    correct = 0.0
    total = 0.0
    for i in range(n):
        ti = float(targets[i])
        pi = float(predictions[i])
        for j in range(i + 1, n):
            tj = float(targets[j])
            if abs(ti - tj) <= 1e-9:
                continue
            pj = float(predictions[j])
            total += 1.0
            if (ti > tj and pi > pj) or (ti < tj and pi < pj):
                correct += 1.0
            elif abs(pi - pj) <= 1e-9:
                correct += 0.5
    return correct / total if total > 0.0 else 0.5


def _replay_belief_step(
    runner: SandboxedSlotRunner,
    step: ReplayBeliefStep,
    *,
    likelihood_floor: float = 1e-3,
) -> tuple[float, float] | None:
    """Replays one Bayesian label update through ``likelihood_modulator.py``."""
    labels = step.labels
    if not labels or not step.true_label or step.true_label not in labels:
        return None
    raw = runner.call("likelihood_modulator.py", "modulate_observation", dict(step.payload))
    mapping = dict(raw) if isinstance(raw, Mapping) else {}
    sharpness = clamp(safe_float(mapping.get("evidence_sharpness", 1.0), 1.0), 0.0, 4.0)
    strategic_bias = clamp(safe_float(mapping.get("strategic_bias", 1.0), 1.0), 0.25, 4.0)
    noise_blend = clamp(safe_float(mapping.get("noise_blend", 0.0), 0.0), 0.0, 0.95)
    raw_mults = mapping.get("label_multipliers")
    mults = raw_mults if isinstance(raw_mults, Mapping) else {}

    n = len(labels)
    uniform_p = 1.0 / float(max(1, step.legal_action_count))
    prior = np.asarray(
        [max(1e-6, safe_float(step.prior_before.get(lbl, 1.0 / n), 1.0 / n)) for lbl in labels],
        dtype=float,
    )
    prior = prior / float(prior.sum())
    strategic = np.asarray(
        [max(likelihood_floor, safe_float(step.label_likelihoods.get(lbl, uniform_p), uniform_p)) for lbl in labels],
        dtype=float,
    )
    if mults:
        m_arr = np.asarray(
            [clamp(safe_float(mults.get(lbl, 1.0), 1.0), 0.10, 10.0) for lbl in labels],
            dtype=float,
        )
        tilted = strategic * m_arr
        mean_s = float(np.mean(strategic))
        mean_t = float(np.mean(tilted))
        if mean_s > 0.0 and mean_t > 0.0 and math.isfinite(mean_t):
            strategic = np.maximum(likelihood_floor, tilted * (mean_s / mean_t))

    w_u = 1.0
    w_s = strategic_bias
    raw_mix = (w_u * uniform_p + w_s * strategic) / (w_u + w_s)
    blended = (1.0 - noise_blend) * raw_mix + noise_blend * uniform_p
    lik = np.power(np.maximum(blended, likelihood_floor), sharpness)
    post = prior * lik
    total = float(post.sum())
    if total <= 0.0 or not math.isfinite(total):
        post = prior
    else:
        post = post / total

    true_idx = labels.index(step.true_label)
    target = np.zeros(n, dtype=float)
    target[true_idx] = 1.0
    # Proper half-Brier score in [0, 1].
    half_brier = float(0.5 * np.sum((post - target) ** 2))
    log_loss = float(-math.log(max(1e-6, float(post[true_idx]))))
    return half_brier, log_loss


class OfflineTraceEvaluator:
    """Fast offline evaluator over harvested trace-replay payloads."""

    def __init__(
        self,
        *,
        belief_steps: Sequence[ReplayBeliefStep] = (),
        leaf_records: Sequence[ReplayLeafRecord] = (),
        frontier_records: Sequence[ReplayFrontierRecord] = (),
        episodes: Sequence[ReplayEpisode] = (),
        tracker_replay_fn: Callable[[HarnessGenome, Sequence[ReplayEpisode]], tuple[float, float]] | None = None,
        likelihood_floor: float = 1e-3,
    ) -> None:
        self.belief_steps = tuple(belief_steps)
        self.leaf_records = tuple(leaf_records)
        self.frontier_records = tuple(frontier_records)
        self.episodes = tuple(episodes)
        self.tracker_replay_fn = tracker_replay_fn
        self.likelihood_floor = float(likelihood_floor)

    @classmethod
    def from_payload_bank(
        cls,
        payload_bank: Mapping[str, Sequence[Mapping[str, Any]]],
    ) -> OfflineTraceEvaluator:
        """Builds an evaluator directly from ``TraceArchive.read_payload_bank()``."""
        belief_steps: list[ReplayBeliefStep] = []
        for raw in payload_bank.get("likelihood_modulator.py", ()):
            if isinstance(raw, Mapping) and raw.get("true_label") and raw.get("labels"):
                belief_steps.append(ReplayBeliefStep.from_dict(raw))
        leaf_records: list[ReplayLeafRecord] = []
        for raw in payload_bank.get("leaf_evaluator.py", ()):
            if isinstance(raw, Mapping) and "payload" in raw:
                leaf_records.append(ReplayLeafRecord.from_dict(raw))
        frontier_records: list[ReplayFrontierRecord] = []
        for raw in payload_bank.get("frontier_policy.py", ()):
            if isinstance(raw, Mapping) and "payload" in raw:
                frontier_records.append(ReplayFrontierRecord.from_dict(raw))
        return cls(
            belief_steps=belief_steps,
            leaf_records=leaf_records,
            frontier_records=frontier_records,
        )

    def active_slots(self) -> tuple[str, ...]:
        """Returns only Python slots with active OPE replay records."""
        active: list[str] = []
        if self.belief_steps or (self.tracker_replay_fn is not None and self.episodes):
            active.append("likelihood_modulator.py")
        if len(self.leaf_records) >= 2:
            active.append("leaf_evaluator.py")
        if self.frontier_records:
            active.append("frontier_policy.py")
        return tuple(active)

    @staticmethod
    def _credal_interval(
        point: float, lower: float, upper: float, *, conservatism: float
    ) -> tuple[float, float]:
        lo_raw = min(point, float(lower))
        hi_raw = max(point, float(upper))
        return (
            float(point - conservatism * (point - lo_raw)),
            float(point + conservatism * (hi_raw - point)),
        )

    @classmethod
    def _replay_frontier_record(
        cls,
        runner: SandboxedSlotRunner,
        frec: ReplayFrontierRecord,
    ) -> tuple[float, float]:
        """Replays credal dominance, soft vetoes, and priority ranking.

        Returns ``(prune_penalty, ranking_score)`` in ``[0, 1]``.
        """
        raw_cfg = runner.call(
            "frontier_policy.py", "appraise_frontier", dict(frec.payload)
        )
        cfg = dict(raw_cfg) if isinstance(raw_cfg, Mapping) else {}
        conservatism = clamp(safe_float(cfg.get("credal_conservatism", 1.0), 1.0), 0.0, 1.0)
        epsilon = clamp(safe_float(cfg.get("dominance_epsilon", 0.0), 0.0), 0.0, 10.0)
        terminal_pen = clamp(safe_float(cfg.get("terminal_safety_penalty", 1.0), 1.0), 0.0, 2.0)
        protect_top = cfg.get("protect_top_priority", False) is True
        valid_axes = ("signal", "continuation", "safety", "exploration")
        raw_axes = cfg.get("pareto_axes")
        if isinstance(raw_axes, (list, tuple, set, frozenset)):
            selected_axes = {str(a) for a in raw_axes if str(a) in valid_axes}
        else:
            selected_axes = {"signal", "continuation", "safety"}
        selected_axes.add("continuation")
        axes = tuple(a for a in valid_axes if a in selected_axes)

        raw_scores = cfg.get("priority_scores")
        priority_map: dict[str, float] = {}
        if isinstance(raw_scores, Mapping):
            for k, v in raw_scores.items():
                if not isinstance(v, bool):
                    fv = safe_float(v, float("nan"))
                    if math.isfinite(fv):
                        priority_map[str(k)] = fv

        raw_vetoes = cfg.get("soft_veto_ids")
        vetoes = (
            {str(x) for x in raw_vetoes}
            if isinstance(raw_vetoes, (list, tuple, set, frozenset))
            else set()
        )

        raw_actions = frec.payload.get("actions")
        actions = [
            dict(a) for a in (raw_actions or ())
            if isinstance(a, Mapping) and a.get("action_id") is not None
        ]
        # Run credal-dominance pruning matching SpeculativeSignalingPlanner._apply_shield.
        pruned_ids: set[str] = set()
        if actions:
            intervals: list[tuple[tuple[float, float], ...]] = []
            for act in actions:
                sig = safe_float(act.get("unconditional_signal", 0.0), 0.0)
                sig_lo = safe_float(act.get("signal_lower", sig), sig)
                sig_hi = safe_float(act.get("signal_upper", sig), sig)
                cont = safe_float(act.get("continuation_value", 0.0), 0.0)
                cont_lo = safe_float(act.get("continuation_lower", cont), cont)
                cont_hi = safe_float(act.get("continuation_upper", cont), cont)
                risk = safe_float(act.get("expected_risk", 0.0), 0.0)
                is_term = bool(act.get("terminal_transition", False))
                safety_val = -risk - (terminal_pen if is_term else 0.0)
                info_gain = safe_float(act.get("expected_info_gain", 0.0), 0.0)
                coords = {
                    "signal": cls._credal_interval(sig, sig_lo, sig_hi, conservatism=conservatism),
                    "continuation": cls._credal_interval(cont, cont_lo, cont_hi, conservatism=conservatism),
                    "safety": (safety_val, safety_val),
                    "exploration": (info_gain, info_gain),
                }
                intervals.append(tuple(coords[a] for a in axes))
            undominated_ids: list[str] = []
            for i, act in enumerate(actions):
                c_ivs = intervals[i]
                dominated = False
                for j in range(len(actions)):
                    if i == j:
                        continue
                    o_ivs = intervals[j]
                    if all(o_lo >= c_hi - epsilon for (_c_lo, c_hi), (o_lo, _o_hi) in zip(c_ivs, o_ivs, strict=True)) and any(
                        o_lo > c_hi + epsilon for (_c_lo, c_hi), (o_lo, _o_hi) in zip(c_ivs, o_ivs, strict=True)
                    ):
                        dominated = True
                        break
                aid = str(act["action_id"])
                if not dominated:
                    undominated_ids.append(aid)
                else:
                    pruned_ids.add(aid)
            if not undominated_ids:
                undominated_ids = [str(act["action_id"]) for act in actions]
                pruned_ids.clear()
            if protect_top and undominated_ids:
                top_aid = max(
                    undominated_ids,
                    key=lambda aid: (priority_map.get(aid, 0.0), aid),
                )
                vetoes.discard(top_aid)
            remaining = [aid for aid in undominated_ids if aid not in vetoes]
            if remaining:
                pruned_ids.update(aid for aid in undominated_ids if aid in vetoes)
        else:
            pruned_ids = set(vetoes)

        # Prune penalty.
        if frec.best_action_id and frec.best_action_id in pruned_ids:
            penalty = 1.0
        elif (
            frec.chosen_action_id
            and frec.chosen_action_id in pruned_ids
            and frec.realized_utility >= 0.75
        ):
            penalty = 0.75
        elif frec.chosen_action_id and frec.chosen_action_id in vetoes and frec.realized_utility >= 0.75:
            penalty = 0.75
        else:
            penalty = 0.0

        # Priority ranking concordance across actions (prefers high-value/best action).
        ranking_score = 0.5
        if len(actions) >= 2 and priority_map:
            preds: list[float] = []
            targets: list[float] = []
            has_best = bool(frec.best_action_id)
            for act in actions:
                aid = str(act["action_id"])
                if aid not in priority_map:
                    continue
                preds.append(float(priority_map[aid]))
                if has_best:
                    targets.append(1.0 if aid == frec.best_action_id else 0.0)
                else:
                    # Fallback proxy target: continuation minus risk weighted by realized outcome.
                    cont = safe_float(act.get("continuation_value", 0.0), 0.0)
                    risk = safe_float(act.get("expected_risk", 0.0), 0.0)
                    base_proxy = cont - 0.5 * max(0.0, risk)
                    if aid == frec.chosen_action_id:
                        base_proxy += (frec.realized_utility - 0.5)
                    targets.append(base_proxy)
            if len(preds) >= 2:
                ranking_score = _concordance(preds, targets)
        return penalty, ranking_score

    def evaluate(self, genome: HarnessGenome) -> OfflineOPEScore:
        """Evaluates ``genome`` purely offline with zero LLM or env rollouts."""
        try:
            runner = SandboxedSlotRunner(
                genome.slots,
                expected_functions=DEFAULT_COGNITIVE_SCHEMA.expected_functions(),
            )
        except Exception as exc:  # noqa: BLE001
            return OfflineOPEScore(
                genome_id=genome.genome_id,
                brier_score=1.0,
                log_loss=5.0,
                calibration_utility=0.0,
                q_ranking_score=0.0,
                catastrophic_prune_penalty=1.0,
                combined_score=0.0,
                valid=False,
                error=f"{type(exc).__name__}: {exc}",
            )

        brier_values: list[float] = []
        ll_values: list[float] = []
        if self.tracker_replay_fn is not None and self.episodes:
            try:
                brier, ll = self.tracker_replay_fn(genome, self.episodes)
                brier_values.append(float(brier))
                ll_values.append(float(ll))
            except Exception as exc:  # noqa: BLE001
                return OfflineOPEScore(
                    genome_id=genome.genome_id,
                    brier_score=1.0,
                    log_loss=5.0,
                    calibration_utility=0.0,
                    q_ranking_score=0.0,
                    catastrophic_prune_penalty=1.0,
                    combined_score=0.0,
                    valid=False,
                    error=f"tracker_replay: {type(exc).__name__}: {exc}",
                )

        for step in self.belief_steps:
            try:
                pair = _replay_belief_step(
                    runner, step, likelihood_floor=self.likelihood_floor
                )
            except Exception as exc:  # noqa: BLE001
                return OfflineOPEScore(
                    genome_id=genome.genome_id,
                    brier_score=1.0,
                    log_loss=5.0,
                    calibration_utility=0.0,
                    q_ranking_score=0.0,
                    catastrophic_prune_penalty=1.0,
                    combined_score=0.0,
                    valid=False,
                    error=f"likelihood_modulator.py: {type(exc).__name__}: {exc}",
                )
            if pair is not None:
                brier_values.append(pair[0])
                ll_values.append(pair[1])

        mean_brier = sum(brier_values) / len(brier_values) if brier_values else 0.0
        mean_ll = sum(ll_values) / len(ll_values) if ll_values else 0.0
        cal_utility = clamp(1.0 - mean_brier, 0.0, 1.0) if brier_values else 1.0

        # Leaf evaluator counterfactual Q-ranking concordance.
        leaf_preds: list[float] = []
        leaf_targets: list[float] = []
        for rec in self.leaf_records:
            try:
                raw_val = runner.call(
                    "leaf_evaluator.py", "score_nonterminal_leaf", dict(rec.payload)
                )
                pred = safe_float(raw_val, 0.0)
            except Exception as exc:  # noqa: BLE001
                return OfflineOPEScore(
                    genome_id=genome.genome_id,
                    brier_score=mean_brier,
                    log_loss=mean_ll,
                    calibration_utility=cal_utility,
                    q_ranking_score=0.0,
                    catastrophic_prune_penalty=1.0,
                    combined_score=0.0,
                    valid=False,
                    error=f"leaf_evaluator.py: {type(exc).__name__}: {exc}",
                )
            leaf_preds.append(float(pred))
            leaf_targets.append(float(rec.realized_utility))
        q_ranking = _concordance(leaf_preds, leaf_targets) if len(leaf_preds) >= 2 else 0.5

        # Frontier policy credal-dominance pruning + priority ranking concordance.
        prune_penalties: list[float] = []
        frontier_rankings: list[float] = []
        for frec in self.frontier_records:
            try:
                penalty, f_rank = self._replay_frontier_record(runner, frec)
            except Exception as exc:  # noqa: BLE001
                return OfflineOPEScore(
                    genome_id=genome.genome_id,
                    brier_score=mean_brier,
                    log_loss=mean_ll,
                    calibration_utility=cal_utility,
                    q_ranking_score=q_ranking,
                    catastrophic_prune_penalty=1.0,
                    combined_score=0.0,
                    valid=False,
                    error=f"frontier_policy.py: {type(exc).__name__}: {exc}",
                )
            prune_penalties.append(float(penalty))
            frontier_rankings.append(float(f_rank))
        mean_prune = (
            sum(prune_penalties) / len(prune_penalties) if prune_penalties else 0.0
        )
        mean_frontier_rank = (
            sum(frontier_rankings) / len(frontier_rankings) if frontier_rankings else 0.5
        )
        if prune_penalties and len(leaf_preds) >= 2:
            combined_q_ranking = 0.65 * q_ranking + 0.35 * mean_frontier_rank
        elif prune_penalties:
            combined_q_ranking = mean_frontier_rank
        else:
            combined_q_ranking = q_ranking

        # Combine components weighted by whichever replay signals exist.
        weighted_sum = 0.0
        weight_total = 0.0
        if brier_values:
            weighted_sum += 0.45 * cal_utility
            weight_total += 0.45
        if len(leaf_preds) >= 2 or prune_penalties:
            weighted_sum += 0.30 * combined_q_ranking
            weight_total += 0.30
        if prune_penalties:
            weighted_sum += 0.25 * (1.0 - mean_prune)
            weight_total += 0.25
        combined = weighted_sum / weight_total if weight_total > 0.0 else 0.5

        return OfflineOPEScore(
            genome_id=genome.genome_id,
            brier_score=float(mean_brier),
            log_loss=float(mean_ll),
            calibration_utility=float(cal_utility),
            q_ranking_score=float(combined_q_ranking),
            catastrophic_prune_penalty=float(mean_prune),
            combined_score=float(combined),
            belief_steps_replayed=len(brier_values),
            leaf_records_replayed=len(leaf_preds),
            frontier_records_replayed=len(prune_penalties),
            valid=True,
        )


__all__ = [
    "OfflineOPEScore",
    "OfflineTraceEvaluator",
    "ReplayBeliefStep",
    "ReplayEpisode",
    "ReplayFrontierRecord",
    "ReplayLeafRecord",
]
