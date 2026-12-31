"""Speculative two-step signaling appraisal and Core credal-interval Pareto shield.

Delegates Pareto dominance shielding 1:1 to
:func:`counterarc.core.pareto.credal_pareto_shield`, observer identification
risk to :func:`counterarc.runtime.tom.speech_appraiser.identification_risk`,
and leaf projections to :mod:`counterarc.runtime.planner.leaves`.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from canonarc import RetrievalQuery
from canonarc.epistemics import POVSpec
from canonarc.models import CommitmentRecord, EpisodeInput, EpistemicUpdate, StepDelta
from canonarc.tom import ConstraintSpace, find_intervening_episode_ids

from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ActionLikelihoodOp,
    OutcomeBranchSpec,
    SubsetThresholdLeafSpec,
)
from counterarc.core.genome import SlotRole, slot_references_key
from counterarc.core.pareto import ShieldCandidate, credal_pareto_shield
from counterarc.core.sandbox import SandboxedSlotRunner, clamp, safe_float, saturate
from counterarc.runtime.schema import DEFAULT_COGNITIVE_SCHEMA
from counterarc.runtime.tom import (
    HeterogeneousBeliefTracker,
    identification_risk,
    world_probabilities,
)

from .leaves import (
    apply_survival_discount,
    bounded_float,
    resolve_belief_leaf_bounds,
    response_branch_kl_gains,
    subset_threshold_info_gain,
    terminal_utility_bounds,
)


def _empty_commitments(_actor_id: str, _step: int) -> tuple[CommitmentRecord, ...]:
    return ()


@dataclass(frozen=True, slots=True)
class PlannedAction:
    """Scored action with signaling, continuation, risk, and priority preserved."""

    action_id: str
    actor_id: str
    label: str
    unconditional_signal: float
    public_exposure: float
    continuation_value: float
    total_value: float
    terminal_transition: bool = False
    catastrophic: bool = False
    commitment_breach_ids: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    continuation_lower: float = math.nan
    continuation_upper: float = math.nan
    unconditional_signal_lower: float = math.nan
    unconditional_signal_upper: float = math.nan
    expected_risk: float = 0.0
    expected_confidence: float = 1.0
    ally_bonus: float = 0.0
    priority_score: float | None = None
    terminal_safety_penalty: float = 1.0
    expected_info_gain: float = 0.0

    def __post_init__(self) -> None:
        signal_point = safe_float(self.unconditional_signal, 0.0)
        continuation_point = safe_float(self.continuation_value, 0.0)
        signal_lower = safe_float(self.unconditional_signal_lower, signal_point)
        signal_upper = safe_float(self.unconditional_signal_upper, signal_point)
        continuation_lower = safe_float(self.continuation_lower, continuation_point)
        continuation_upper = safe_float(self.continuation_upper, continuation_point)
        object.__setattr__(self, "unconditional_signal", signal_point)
        object.__setattr__(self, "continuation_value", continuation_point)
        object.__setattr__(
            self, "unconditional_signal_lower", min(signal_lower, signal_point)
        )
        object.__setattr__(
            self, "unconditional_signal_upper", max(signal_upper, signal_point)
        )
        object.__setattr__(
            self, "continuation_lower", min(continuation_lower, continuation_point)
        )
        object.__setattr__(
            self, "continuation_upper", max(continuation_upper, continuation_point)
        )
        object.__setattr__(
            self,
            "terminal_safety_penalty",
            clamp(safe_float(self.terminal_safety_penalty, 1.0), 0.0, 2.0),
        )
        object.__setattr__(
            self,
            "expected_info_gain",
            clamp(safe_float(self.expected_info_gain, 0.0), 0.0, 1.0),
        )

    @property
    def safety_value(self) -> float:
        terminal_penalty = (
            float(self.terminal_safety_penalty) if self.terminal_transition else 0.0
        )
        return -float(self.expected_risk) - terminal_penalty

    @property
    def effective_priority(self) -> float:
        return float(
            self.total_value if self.priority_score is None else self.priority_score
        )

    def to_shield_candidate(self) -> ShieldCandidate:
        return ShieldCandidate(
            action_id=self.action_id,
            unconditional_signal=float(self.unconditional_signal),
            signal_lower=float(self.unconditional_signal_lower),
            signal_upper=float(self.unconditional_signal_upper),
            continuation_value=float(self.continuation_value),
            continuation_lower=float(self.continuation_lower),
            continuation_upper=float(self.continuation_upper),
            expected_risk=float(self.expected_risk),
            expected_info_gain=float(self.expected_info_gain),
            terminal=bool(self.terminal_transition),
            catastrophic=bool(self.catastrophic),
        )

    def frontier_candidate(self) -> dict[str, Any]:
        signal_lo = float(self.unconditional_signal_lower)
        signal_hi = float(self.unconditional_signal_upper)
        cont_lo = float(self.continuation_lower)
        cont_hi = float(self.continuation_upper)
        raw_features = self.metadata.get("domain_features")
        domain_features = dict(raw_features) if isinstance(raw_features, Mapping) else {}
        return {
            "action_id": self.action_id,
            "unconditional_signal": float(self.unconditional_signal),
            "signal_lower": signal_lo,
            "signal_upper": signal_hi,
            "signal_width": signal_hi - signal_lo,
            "public_exposure": float(self.public_exposure),
            "ally_bonus": float(self.ally_bonus),
            "commitment_breaches": len(self.commitment_breach_ids),
            "continuation_value": float(self.continuation_value),
            "continuation_lower": cont_lo,
            "continuation_upper": cont_hi,
            "continuation_width": cont_hi - cont_lo,
            "credal_width": (signal_hi - signal_lo) + (cont_hi - cont_lo),
            "safety_value": float(self.safety_value),
            "total_value": float(self.total_value),
            "expected_risk": float(self.expected_risk),
            "expected_confidence": float(self.expected_confidence),
            "expected_info_gain": float(self.expected_info_gain),
            "terminal_transition": bool(self.terminal_transition),
            "domain_features": domain_features,
        }


@dataclass(frozen=True, slots=True)
class PlanningResult:
    """Scored candidates, the pruned ids, and posterior calibration."""

    candidates: tuple[PlannedAction, ...]
    pruned_action_ids: tuple[str, ...]
    posteriors: Mapping[str, Mapping[str, Any]]
    public_history_hash: str = ""
    catastrophic_action_ids: tuple[str, ...] = ()
    all_candidates: tuple[PlannedAction, ...] = ()

    @property
    def undominated(self) -> tuple[PlannedAction, ...]:
        return self.candidates

    def by_id(self, action_id: str) -> PlannedAction:
        for candidate in self.all_candidates or self.candidates:
            if candidate.action_id == action_id:
                return candidate
        raise KeyError(action_id)


class SpeculativeSignalingPlanner:
    """Two-step signaling planner over an exact multi-space belief tracker."""

    def __init__(
        self,
        timeline: Any,
        focal_id: str,
        tracker: HeterogeneousBeliefTracker,
        slot_runner: SandboxedSlotRunner,
        *,
        exposure_weight: float = 1.0,
        rollout_timeout_s: float = 0.5,
        simulate_timeline: bool = False,
        public_observer: POVSpec | None = None,
        commitment_breach_penalty: float = 0.25,
        active_commitments_provider: Callable[
            [str, int], Sequence[CommitmentRecord]
        ] = _empty_commitments,
        voi_weight: float = 0.04,
    ) -> None:
        if float(exposure_weight) < 0.0:
            raise ValueError("exposure_weight must be >= 0")
        if float(commitment_breach_penalty) < 0.0:
            raise ValueError("commitment_breach_penalty must be >= 0")
        if float(voi_weight) < 0.0:
            raise ValueError("voi_weight must be >= 0")
        self.timeline = timeline
        self.focal_id = str(focal_id)
        self.tracker = tracker
        self.slot_runner = slot_runner
        self.exposure_weight = float(exposure_weight)
        self.rollout_timeout_s = float(rollout_timeout_s)
        self.simulate_timeline = bool(simulate_timeline)
        self.public_observer = public_observer or POVSpec.public()
        self.commitment_breach_penalty = float(commitment_breach_penalty)
        self._active_commitments_provider = active_commitments_provider
        self.voi_weight = float(voi_weight)
        self._last_leaf_payloads: list[dict[str, Any]] = []
        self._max_captured_leaf_payloads = 16

    @property
    def last_leaf_payloads(self) -> tuple[dict[str, Any], ...]:
        """Raw leaf-evaluator payloads captured on the latest ``evaluate()``."""
        return tuple(dict(item) for item in self._last_leaf_payloads)

    # -- ActionLikelihoodOp enrichment ----------------------------------
    @staticmethod
    def _enrich_preview_op(
        candidate: ActionCandidate,
        *,
        actor_id: str,
        legal_actions: Sequence[str],
    ) -> tuple[ActionLikelihoodOp, str]:
        preview = candidate.signaling_preview
        summary = candidate.label or f"Action {candidate.action_id} was taken publicly."
        legal_tuple = tuple(str(action) for action in legal_actions)
        if preview is None:
            op = ActionLikelihoodOp(
                actor_id=actor_id,
                action=candidate.action_id,
                legal_actions=legal_tuple,
                domain_context=dict(candidate.domain_features),
                scope="public",
            )
            return op, summary
        merged_context = {
            **dict(candidate.domain_features),
            **dict(preview.domain_context),
        }
        enriched = preview.model_copy(
            update={
                "legal_actions": preview.legal_actions or legal_tuple,
                "domain_context": merged_context,
            }
        )
        return enriched, summary

    def _simulate_public_action(
        self,
        candidate: ActionCandidate,
        *,
        actor_id: str,
        summary: str,
        step: int,
    ) -> bool:
        if not self.simulate_timeline or self.timeline is None:
            return False
        digest = hashlib.sha1(
            f"{step}:{actor_id}:{candidate.action_id}:{summary}".encode()
        ).hexdigest()
        episode_id = f"ep_sim_{digest[:12]}"
        simulation_step = max(int(step), int(self.timeline.info().head_step) + 1)
        with self.timeline.speculate() as speculative:
            speculative.commit_step(
                simulation_step,
                delta=StepDelta(
                    episodes=[
                        EpisodeInput(
                            episode_id=episode_id,
                            predicate="public_action",
                            summary=summary,
                            participants={actor_id: "actor"},
                            witnesses=[actor_id],
                        )
                    ],
                    epistemic_updates=[
                        EpistemicUpdate(
                            scope="public",
                            target_type="episode",
                            target_key=episode_id,
                            source="perception",
                            believed_payload={
                                "summary": summary,
                                "actor_id": actor_id,
                                "action_id": candidate.action_id,
                            },
                        )
                    ],
                ),
            )
            context = speculative.retrieve_context(
                simulation_step + 1,
                RetrievalQuery(
                    pov=self.public_observer,
                    top_k_episodes=8,
                    top_k_voice=0,
                    fallback_on_empty_mentions="all",
                    skip_semantic_scoring=True,
                    inclusive=True,
                ),
            )
            return any(episode_id == episode.episode_id for episode in context.episodes)

    # -- Outcome branches ------------------------------------------------
    def _branch_weights(
        self,
        candidate: ActionCandidate,
    ) -> list[tuple[OutcomeBranchSpec, float]]:
        branches = list(candidate.outcome_branches)
        if not branches:
            return []
        raw_weights: list[float] = []
        for branch in branches:
            weight = max(0.0, float(branch.probability))
            for voter, approved in branch.approvals.items():
                alpha = self.tracker.approval_propensity(str(voter))
                weight *= alpha if bool(approved) else (1.0 - alpha)
            raw_weights.append(weight)
        total = sum(raw_weights)
        if total <= 0.0:
            uniform = 1.0 / len(raw_weights)
            return [(branch, uniform) for branch in branches]
        return [
            (branch, weight / total)
            for branch, weight in zip(branches, raw_weights, strict=True)
        ]

    def _is_belief_catastrophic(self, candidate: ActionCandidate) -> bool:
        guard = candidate.catastrophic_guard
        if guard is None:
            return False
        entities = [
            str(item)
            for item in guard.entities
            if str(item) in self.tracker.focal_space.entities
        ]
        target_labels = [
            str(item)
            for item in guard.target_labels
            if str(item) in self.tracker.focal_space.labels
        ]
        if not entities or not target_labels:
            return False
        prob_zero = float(
            self.tracker.focal_space.prob_subset_count(
                entities, target_labels, max_count=0
            )
        )
        return prob_zero >= 1.0 - 1e-9

    def _resolve_signal_belief_target_bounds(
        self, candidate: ActionCandidate
    ) -> tuple[float, float, float] | None:
        spec = candidate.signaling_target
        if spec is None:
            return None
        entities = [
            str(item)
            for item in spec.entities
            if str(item) in self.tracker.focal_space.entities
        ]
        target_labels = [
            str(item)
            for item in spec.target_labels
            if str(item) in self.tracker.focal_space.labels
        ]
        if not entities or not target_labels:
            return 0.0, 0.0, 0.0
        prob = max(
            0.0,
            min(
                1.0,
                float(
                    self.tracker.focal_space.prob_subset_count(
                        entities,
                        target_labels,
                        min_count=int(spec.min_count),
                        max_count=spec.max_count,
                    )
                ),
            ),
        )
        scale = float(spec.scale)
        expected = prob * scale
        if prob <= 1e-12:
            return 0.0, 0.0, 0.0
        if prob >= 1.0 - 1e-12:
            return expected, expected, expected
        low = min(0.0, scale)
        high = max(0.0, scale)
        return (
            expected,
            0.25 * expected + 0.75 * low,
            0.25 * expected + 0.75 * high,
        )

    def _score_leaf(
        self,
        leaf: Mapping[str, Any],
        branch: OutcomeBranchSpec,
        action_id: str,
        *,
        branch_probability: float = 1.0,
        expected_info_gain: float | None = None,
    ) -> float:
        if bool(leaf.get("terminal", False)) or bool(branch.terminal):
            return 0.0
        support = bounded_float(leaf.get("support", 1.0), 1.0, 0.0, 10.0)
        raw_ig = (
            leaf.get("expected_info_gain", 0.0)
            if expected_info_gain is None
            else expected_info_gain
        )
        payload = {
            "value": bounded_float(leaf.get("value", 0.0), 0.0),
            "confidence": bounded_float(leaf.get("confidence", 1.0), 1.0, 0.0, 1.0),
            "support": support,
            "support_weight": 2.0 * saturate(support, 1.0),
            "risk": bounded_float(leaf.get("risk", 0.0), 0.0, 0.0, 2.0),
            "outcome": str(branch.outcome),
            "branch_probability": bounded_float(branch_probability, 1.0, 0.0, 1.0),
            "expected_info_gain": bounded_float(raw_ig, 0.0, 0.0, 1.0),
            "action_id": str(action_id),
            "focal_id": self.focal_id,
            "domain_features": dict(leaf.get("domain_features") or {}),
        }
        if len(self._last_leaf_payloads) < self._max_captured_leaf_payloads:
            self._last_leaf_payloads.append(dict(payload))
        leaf_slot = DEFAULT_COGNITIVE_SCHEMA.slot_name_for_role(SlotRole.LEAF_EVALUATOR)
        raw = self.slot_runner.call(
            leaf_slot,
            "score_nonterminal_leaf",
            payload,
            timeout_s=self.rollout_timeout_s,
        )
        if isinstance(raw, bool):
            raise ValueError(f"{leaf_slot} must return a numeric float, not bool")
        score = float(raw)
        if not math.isfinite(score):
            raise ValueError(f"{leaf_slot} returned non-finite score {raw!r}")
        return max(-10.0, min(10.0, score))

    def _observer_identification_risk(
        self,
        op: ActionLikelihoodOp,
        target_labels: Collection[str],
        cache: dict[tuple[str, ...], float],
    ) -> float:
        label_key = tuple(sorted({str(lbl) for lbl in target_labels if str(lbl)}))
        if not label_key:
            return 0.0
        cached = cache.get(label_key)
        if cached is not None:
            return cached
        adv_ids = self.tracker.group_space_ids(role="adversary_observer")
        post_spaces: list[ConstraintSpace] = []
        if adv_ids:
            for sid in adv_ids:
                # Visibility-gated inside preview_space: non-visible ops leave sid unchanged.
                post_spaces.append(self.tracker.preview_space(sid, op))
        else:
            post_spaces.append(self.tracker.preview_space("public", op))
        risk = identification_risk(self.tracker.focal_space, post_spaces, label_key)
        cache[label_key] = risk
        return risk

    def _continuation_stats(
        self,
        candidate: ActionCandidate,
        op: ActionLikelihoodOp | None = None,
        *,
        branches: Sequence[tuple[OutcomeBranchSpec, float]] | None = None,
        branch_info_gains: Sequence[float] | None = None,
    ) -> tuple[float, float, float, float, float, dict[str, float], float | None]:
        """Unified continuation evaluator for both terminal and non-terminal branches."""
        resolved_branches = (
            list(branches) if branches is not None else self._branch_weights(candidate)
        )
        if not resolved_branches:
            return 0.0, 0.0, 0.0, 0.0, 1.0, {}, None
        resolved_branch_igs: Sequence[float] = (
            branch_info_gains
            if branch_info_gains is not None
            else self._compute_info_gains(candidate, resolved_branches)[1]
        )
        risk_cache: dict[tuple[str, ...], float] = {}
        id_risk_sum = 0.0
        id_risk_weight = 0.0

        total = 0.0
        lower_total = 0.0
        upper_total = 0.0
        expected_risk = 0.0
        expected_conf = 0.0
        total_weight = 0.0
        feature_sums: dict[str, float] = {}
        feature_weights: dict[str, float] = {}

        for idx, (branch, weight) in enumerate(resolved_branches):
            branch_ig: float | None = (
                float(resolved_branch_igs[idx])
                if idx < len(resolved_branch_igs)
                else None
            )
            expected_leaf, worst_leaf, best_leaf = resolve_belief_leaf_bounds(
                branch, self.tracker.focal_space
            )
            w = float(weight)
            p_id: float | None = None
            if branch.fragile_survival is not None and op is not None:
                p_id = self._observer_identification_risk(
                    op, branch.fragile_survival.target_labels, risk_cache
                )
                id_risk_sum += w * p_id
                id_risk_weight += w

            is_terminal = (
                bool(candidate.terminal)
                or bool(branch.terminal)
                or bool(expected_leaf.get("terminal", False))
            )
            if is_terminal:
                val_exp, val_low, val_high = terminal_utility_bounds(
                    branch, expected_leaf, worst_leaf, best_leaf
                )
            else:
                val_exp = self._score_leaf(
                    expected_leaf,
                    branch,
                    candidate.action_id,
                    branch_probability=w,
                    expected_info_gain=branch_ig,
                )
                if worst_leaf == expected_leaf and best_leaf == expected_leaf:
                    val_low = val_high = val_exp
                else:
                    val_worst = self._score_leaf(
                        worst_leaf,
                        branch,
                        candidate.action_id,
                        branch_probability=w,
                        expected_info_gain=branch_ig,
                    )
                    val_best = self._score_leaf(
                        best_leaf,
                        branch,
                        candidate.action_id,
                        branch_probability=w,
                        expected_info_gain=branch_ig,
                    )
                    low = min(val_worst, val_best, val_exp)
                    high = max(val_worst, val_best, val_exp)
                    val_low = 0.25 * val_exp + 0.75 * low
                    val_high = 0.25 * val_exp + 0.75 * high
                for key, raw_value in (expected_leaf.get("domain_features") or {}).items():
                    try:
                        numeric = float(raw_value)
                    except (TypeError, ValueError):
                        continue
                    if not math.isfinite(numeric):
                        continue
                    feature_sums[str(key)] = feature_sums.get(str(key), 0.0) + w * numeric
                    feature_weights[str(key)] = feature_weights.get(str(key), 0.0) + w

            if p_id is not None and branch.fragile_survival is not None:
                val_exp = apply_survival_discount(val_exp, p_id, branch.fragile_survival)
                val_low = apply_survival_discount(val_low, p_id, branch.fragile_survival)
                val_high = apply_survival_discount(val_high, p_id, branch.fragile_survival)

            total += w * val_exp
            lower_total += w * val_low
            upper_total += w * val_high
            expected_risk += w * bounded_float(
                expected_leaf.get("risk", 0.0), 0.0, 0.0, 2.0
            )
            expected_conf += w * bounded_float(
                expected_leaf.get("confidence", 1.0), 1.0, 0.0, 1.0
            )
            total_weight += w

        if total_weight <= 0.0:
            return 0.0, 0.0, 0.0, 0.0, 1.0, {}, None
        branch_features = {
            key: feature_sums[key] / weight
            for key, weight in feature_weights.items()
            if weight > 0.0
        }
        avg_id_risk = (id_risk_sum / id_risk_weight) if id_risk_weight > 0.0 else None
        return (
            float(total),
            float(lower_total),
            float(upper_total),
            float(expected_risk),
            float(expected_conf / total_weight),
            branch_features,
            avg_id_risk,
        )

    def _compute_info_gains(
        self,
        candidate: ActionCandidate,
        branches: Sequence[tuple[OutcomeBranchSpec, float]],
    ) -> tuple[float, tuple[float, ...]]:
        """Computes action-level and per-branch normalized information gains in ``[0, 1]``."""
        zeros = (0.0,) * len(branches)
        if candidate.terminal or not branches:
            return 0.0, zeros
        if all(bool(branch.terminal) for branch, _weight in branches):
            return 0.0, zeros
        focal_entropy = float(self.tracker.entropies().get("focal", 0.0))
        if focal_entropy <= 1e-9:
            return 0.0, zeros
        log_capacity = max(math.log(2.0), float(self.tracker.initial_log_capacity))
        space = self.tracker.focal_space
        total_ig = 0.0
        branch_igs = [0.0] * len(branches)

        for idx, (branch, weight) in enumerate(branches):
            if branch.terminal:
                continue
            if isinstance(branch.leaf, SubsetThresholdLeafSpec):
                sub_ig = subset_threshold_info_gain(branch.leaf, space, log_capacity)
                branch_igs[idx] += sub_ig
                if weight > 1e-12:
                    total_ig += float(weight) * sub_ig

        obs_indices: list[int] = []
        likelihood_cols: list[np.ndarray] = []
        for idx, (branch, _weight) in enumerate(branches):
            obs_op = branch.observation_op
            if obs_op is None or str(obs_op.actor_id) not in space.entities:
                continue
            _l0, _l1, l2 = self.tracker.raw_likelihood_components(
                obs_op, space_id="focal"
            )
            obs_indices.append(idx)
            likelihood_cols.append(np.maximum(1e-12, np.asarray(l2, dtype=float)))
        if len(likelihood_cols) >= 2:
            world_probs = world_probabilities(space)
            if float(world_probs.sum()) > 0.0:
                resp_mi, kl_gains = response_branch_kl_gains(
                    world_probs, likelihood_cols, log_capacity
                )
                total_ig += resp_mi
                for idx, ig_k in zip(obs_indices, kl_gains, strict=True):
                    if not branches[idx][0].terminal:
                        branch_igs[idx] += ig_k

        clamped_branches = tuple(clamp(ig, 0.0, 1.0) for ig in branch_igs)
        return clamp(total_ig, 0.0, 1.0), clamped_branches

    def _expected_info_gain(
        self,
        candidate: ActionCandidate,
        branches: Sequence[tuple[OutcomeBranchSpec, float]],
    ) -> float:
        """Exact normalized Shannon mutual information in ``[0.0, 1.0]``."""
        action_ig, _ = self._compute_info_gains(candidate, branches)
        return action_ig

    def _commitment_breaches(
        self, candidate: ActionCandidate, actor_id: str, step: int
    ) -> tuple[str, ...]:
        effects = candidate.commitment_effects
        if not effects:
            return ()
        active = tuple(self._active_commitments_provider(actor_id, int(step)))
        if not active:
            return ()
        opposite = {
            "affirm": "deny",
            "deny": "affirm",
            "include": "exclude",
            "exclude": "include",
        }
        breaches: list[str] = []
        for effect in effects:
            targets = tuple(sorted(str(target) for target in effect.target_ids))
            for record in active:
                if record.predicate != effect.predicate:
                    continue
                if tuple(sorted(str(target) for target in record.target_ids)) != targets:
                    continue
                if opposite.get(record.polarity) != effect.polarity:
                    continue
                try:
                    intervening = find_intervening_episode_ids(
                        self.timeline,
                        actor_id=actor_id,
                        target_ids=list(targets),
                        prior_step=int(record.step),
                        step=int(step),
                        exclude_episode_ids=(
                            ()
                            if record.episode_id is None
                            else (str(record.episode_id),)
                        ),
                    )
                except (KeyError, ValueError):
                    intervening = ()
                if not intervening:
                    breaches.append(record.commitment_id)
        return tuple(dict.fromkeys(breaches))

    def _apply_shield(
        self, plans: Sequence[PlannedAction]
    ) -> tuple[tuple[PlannedAction, ...], tuple[str, ...]]:
        eligible = [plan for plan in plans if not plan.catastrophic]
        if not eligible:
            eligible = list(plans)

        entropies = self.tracker.entropies()
        focal_entropy = float(entropies.get("focal", 0.0))
        payload = {
            "actions": [plan.frontier_candidate() for plan in eligible],
            "focal_id": self.focal_id,
            "focal_entropy": focal_entropy,
            "public_entropy": float(entropies.get("public", 0.0)),
        }
        frontier_slot = DEFAULT_COGNITIVE_SCHEMA.slot_name_for_role(
            SlotRole.FRONTIER_POLICY
        )
        raw = self.slot_runner.call(frontier_slot, "appraise_frontier", payload)
        if not isinstance(raw, Mapping):
            raise ValueError(f"{frontier_slot} must return a dict")

        frontier_src = self.slot_runner.slots.get(frontier_slot, "")
        shield = credal_pareto_shield(
            [plan.to_shield_candidate() for plan in plans],
            raw_policy=raw,
            focal_entropy=focal_entropy,
            voi_weight=self.voi_weight,
            frontier_handles_voi=slot_references_key(frontier_src, "expected_info_gain"),
        )
        by_id = {plan.action_id: plan for plan in plans}
        scored_undominated = tuple(
            replace(
                by_id[aid],
                terminal_safety_penalty=shield.terminal_safety_penalty,
                priority_score=float(
                    shield.priority_scores.get(aid, by_id[aid].effective_priority)
                ),
            )
            for aid in shield.surviving_ids
            if aid in by_id
        )
        return scored_undominated, shield.pruned_ids

    # -- Main entry point ----------------------------------------------
    def evaluate(
        self,
        actions: Sequence[ActionCandidate],
        *,
        step: int,
        actor_id: str | None = None,
        legal_actions: Sequence[str] = (),
        history_token: str | None = None,
    ) -> PlanningResult:
        self._last_leaf_payloads = []
        if not actions:
            return PlanningResult(
                candidates=(),
                pruned_action_ids=(),
                posteriors=self._posterior_summary(),
                public_history_hash=str(history_token or ""),
                all_candidates=(),
            )
        actor = str(actor_id or self.focal_id)
        legal_ids = tuple(str(action) for action in legal_actions) or tuple(
            action.action_id for action in actions
        )
        focal_entropy = float(self.tracker.entropies().get("focal", 0.0))
        scored: list[PlannedAction] = []
        for candidate in actions:
            preview_op, summary = self._enrich_preview_op(
                candidate, actor_id=actor, legal_actions=legal_ids
            )
            self._simulate_public_action(
                candidate, actor_id=actor, summary=summary, step=step
            )
            raw_public_exposure = self.tracker.self_exposure_shift(preview_op)
            effective_exposure = raw_public_exposure
            adv_ids = self.tracker.group_space_ids(role="adversary_observer")
            candidate_meta: dict[str, Any] = {
                "domain_features": dict(candidate.domain_features)
            }
            eval_specs: list[dict[str, Any]] = []
            if candidate.signaling_target is not None:
                st = candidate.signaling_target
                eval_specs.append(
                    {
                        "kind": "signaling_target",
                        "entities": [str(e) for e in st.entities],
                        "target_labels": [str(lbl) for lbl in st.target_labels],
                        "min_count": int(st.min_count),
                        "max_count": None if st.max_count is None else int(st.max_count),
                        "scale": float(st.scale),
                    }
                )
            branches = self._branch_weights(candidate)
            for branch, weight in branches:
                leaf = branch.leaf
                if isinstance(leaf, SubsetThresholdLeafSpec):
                    eval_specs.append(
                        {
                            "kind": "subset_threshold",
                            "weight": float(weight),
                            "entities": [str(e) for e in leaf.entities],
                            "target_labels": [str(lbl) for lbl in leaf.target_labels],
                            "threshold_count": int(leaf.threshold_count),
                            "activation_rate": float(leaf.activation_rate),
                            "below_threshold_value": float(leaf.below_threshold_value),
                            "above_threshold_value": float(leaf.above_threshold_value),
                            "risk_scale": float(leaf.risk_scale),
                        }
                    )
            if eval_specs:
                candidate_meta["belief_eval_specs"] = eval_specs
            if adv_ids:
                specs = self.tracker.group_space_specs
                adv_pairs = [
                    (
                        float(specs[sid].blend_weight),
                        self.tracker.space_exposure_shift(sid, preview_op),
                    )
                    for sid in adv_ids
                ]
                beta, worst_adv_exposure = max(adv_pairs, key=lambda item: item[1])
                effective_exposure = (
                    (1.0 - beta) * raw_public_exposure + beta * worst_adv_exposure
                )
                candidate_meta["raw_public_exposure"] = float(raw_public_exposure)
                candidate_meta["adversary_exposure"] = float(worst_adv_exposure)
            ally_bonus = 0.0
            ally_ids = self.tracker.group_space_ids(role="ally_audience")
            if ally_ids:
                ally_shifts = [
                    self.tracker.space_shift(sid, preview_op) for sid in ally_ids
                ]
                max_ally_shift = max(ally_shifts)
                candidate_meta["ally_group_shift"] = float(max_ally_shift)
                bonus_scale = float(
                    candidate.domain_features.get("ally_signal_bonus_scale", 0.0)
                )
                if bonus_scale > 0.0:
                    ally_bonus = bonus_scale * max(
                        0.0, max_ally_shift - raw_public_exposure
                    )
            breaches = self._commitment_breaches(candidate, actor, int(step))
            penalty = self.commitment_breach_penalty * len(breaches)
            public_exposure = effective_exposure + penalty
            payoff_override = candidate.domain_features.get("signal_value")
            sig_lower: float
            sig_upper: float
            if payoff_override is not None:
                unconditional_signal = (
                    float(payoff_override) - self.exposure_weight * penalty + ally_bonus
                )
                sig_lower = sig_upper = unconditional_signal
            else:
                belief_signal = self._resolve_signal_belief_target_bounds(candidate)
                if belief_signal is not None:
                    exp_sig, low_sig, high_sig = belief_signal
                    penalty_cost = self.exposure_weight * penalty
                    unconditional_signal = exp_sig - penalty_cost + ally_bonus
                    sig_lower = low_sig - penalty_cost + ally_bonus
                    sig_upper = high_sig - penalty_cost + ally_bonus
                else:
                    unconditional_signal = (
                        -self.exposure_weight * public_exposure + ally_bonus
                    )
                    sig_lower = sig_upper = unconditional_signal
            info_gain, branch_info_gains = self._compute_info_gains(candidate, branches)
            (
                continuation,
                cont_lower,
                cont_upper,
                expected_risk,
                expected_conf,
                branch_features,
                identification_risk_val,
            ) = self._continuation_stats(
                candidate,
                op=preview_op,
                branches=branches,
                branch_info_gains=branch_info_gains,
            )
            if branch_features:
                merged_features = dict(candidate_meta["domain_features"])
                for key, value in branch_features.items():
                    merged_features.setdefault(key, value)
                candidate_meta["domain_features"] = merged_features
            if identification_risk_val is not None:
                candidate_meta["identification_risk"] = float(identification_risk_val)
                merged_features = dict(candidate_meta["domain_features"])
                merged_features["identification_risk"] = float(identification_risk_val)
                candidate_meta["domain_features"] = merged_features
            voi_bonus = (
                self.voi_weight * focal_entropy * info_gain
                if self.voi_weight > 0.0 and focal_entropy > 1e-9 and info_gain > 0.0
                else 0.0
            )
            total = unconditional_signal + continuation
            scored.append(
                PlannedAction(
                    action_id=candidate.action_id,
                    actor_id=actor,
                    label=candidate.label,
                    unconditional_signal=float(unconditional_signal),
                    public_exposure=float(public_exposure),
                    continuation_value=float(continuation),
                    total_value=float(total),
                    terminal_transition=bool(candidate.terminal),
                    catastrophic=bool(candidate.catastrophic)
                    or self._is_belief_catastrophic(candidate),
                    commitment_breach_ids=breaches,
                    metadata=candidate_meta,
                    continuation_lower=float(cont_lower),
                    continuation_upper=float(cont_upper),
                    unconditional_signal_lower=float(sig_lower),
                    unconditional_signal_upper=float(sig_upper),
                    expected_risk=float(expected_risk),
                    expected_confidence=float(expected_conf),
                    ally_bonus=float(ally_bonus),
                    priority_score=float(total + voi_bonus),
                    expected_info_gain=float(info_gain),
                )
            )
        undominated, pruned = self._apply_shield(scored)
        kept_by_id = {plan.action_id: plan for plan in undominated}
        all_scored = tuple(kept_by_id.get(plan.action_id, plan) for plan in scored)
        return PlanningResult(
            candidates=undominated,
            pruned_action_ids=pruned,
            posteriors=self._posterior_summary(),
            public_history_hash=str(history_token or ""),
            catastrophic_action_ids=tuple(
                plan.action_id for plan in all_scored if plan.catastrophic
            ),
            all_candidates=all_scored,
        )

    def _posterior_summary(self) -> dict[str, dict[str, Any]]:
        summary: dict[str, dict[str, Any]] = {}
        for actor, state in self.tracker.actor_states.items():
            summary[actor] = {
                "mixture_weights": list(state.mixture_weights),
                "alpha": state.alpha,
                "approval_successes": state.approval_successes,
                "approval_failures": state.approval_failures,
            }
        return summary


__all__ = ["PlannedAction", "PlanningResult", "SpeculativeSignalingPlanner"]
