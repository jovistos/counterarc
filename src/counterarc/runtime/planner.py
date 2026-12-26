"""Speculative two-step signaling appraisal and Core credal-interval Pareto shield.

The planner consumes only the typed lookahead algebra on
:class:`~counterarc.core.epistemic_ir.ActionCandidate`:

* ``signaling_preview`` - the public/group likelihood update an action reveals;
* ``signaling_target`` - a subset-probability belief-shift target;
* ``outcome_branches`` - typed point/credal/subset-threshold continuation leaves;
* ``catastrophic`` / ``catastrophic_guard`` - hard safety facts;
* ``commitment_effects`` - typed promises the action would issue.

Core invariants preserved here: terminal transitions bypass ``leaf_evaluator.py``
(folding any declared ``terminal_utility``, or ``0.0`` otherwise), catastrophic
actions are stripped unconditionally, ``continuation`` is always a Pareto axis,
and credal dominance is exact and parameterized by ``frontier_policy.py``.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from canonarc.engine.config import RetrievalQuery
from canonarc.epistemics import POVSpec
from canonarc.models import CommitmentRecord, EpisodeInput, EpistemicUpdate, StepDelta
from canonarc.tom import find_intervening_episode_ids

from counterarc.core.epistemic_ir import (
    ActionCandidate,
    CredalLeafSpec,
    FragileRoleSurvivalSpec,
    OutcomeBranchSpec,
    PointLeafSpec,
    SubsetThresholdLeafSpec,
)
from counterarc.core.sandbox import SandboxedSlotRunner, clamp, safe_float, saturate

from .belief_tracker import ActionObservation, HeterogeneousBeliefTracker, _world_probabilities


@dataclass(frozen=True)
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
        return float(self.total_value if self.priority_score is None else self.priority_score)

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


@dataclass(frozen=True)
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


def _leaf_to_dict(
    leaf: PointLeafSpec,
    *,
    fail_probability: float | None = None,
) -> dict[str, Any]:
    features = {str(key): float(value) for key, value in leaf.domain_features.items()}
    if fail_probability is not None:
        features["fail_probability"] = float(fail_probability)
    return {
        "value": float(leaf.value),
        "confidence": float(leaf.confidence),
        "support": float(leaf.support),
        "risk": float(leaf.risk),
        "terminal": bool(leaf.terminal),
        "terminal_utility": (
            None if leaf.terminal_utility is None else float(leaf.terminal_utility)
        ),
        "expected_info_gain": 0.0,
        "support_weight": float(2.0 * saturate(leaf.support, 1.0)),
        "domain_features": features,
    }


class SpeculativeSignalingPlanner:
    """Two-step signaling planner over an exact public belief space."""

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
        active_commitments_provider: Callable[[str, int], tuple[CommitmentRecord, ...]] | None = None,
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
        """Raw ``leaf_evaluator.py`` payloads captured on the latest ``evaluate()``."""
        return tuple(dict(item) for item in self._last_leaf_payloads)

    # -- Observation conversion -----------------------------------------
    def _observation_for(
        self,
        candidate: ActionCandidate,
        *,
        actor_id: str,
        legal_actions: Sequence[str],
    ) -> tuple[ActionObservation, str]:
        preview = candidate.signaling_preview
        summary = candidate.label or f"Action {candidate.action_id} was taken publicly."
        if preview is None:
            observation = ActionObservation(
                actor_id=actor_id,
                action=candidate.action_id,
                legal_actions=tuple(str(action) for action in legal_actions),
                domain_context=dict(candidate.domain_features),
                public=True,
            )
            return observation, summary
        observation = ActionObservation(
            actor_id=str(preview.actor_id),
            action=str(preview.action),
            legal_actions=tuple(
                str(action) for action in (preview.legal_actions or tuple(legal_actions))
            ),
            public_label_likelihoods=preview.public_label_likelihoods,
            strategic_label_likelihoods=preview.strategic_label_likelihoods,
            condition_entities=preview.condition_entities,
            condition_labels=preview.condition_labels,
            conditioned_label_likelihoods=preview.conditioned_label_likelihoods,
            approval=preview.approval,
            exposure_labels=preview.exposure_labels,
            domain_context={
                **dict(candidate.domain_features),
                **dict(preview.domain_context),
            },
            public=preview.scope == "public",
            group_members=() if preview.scope == "public" else preview.group_members,
            force_likelihood_update=preview.force_likelihood_update,
        )
        return observation, summary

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

    def _resolve_belief_leaf_bounds(
        self, branch: OutcomeBranchSpec
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        leaf = branch.leaf
        if isinstance(leaf, PointLeafSpec):
            payload = _leaf_to_dict(leaf)
            return payload, payload, payload
        if isinstance(leaf, CredalLeafSpec):
            return (
                _leaf_to_dict(leaf.expected),
                _leaf_to_dict(leaf.lower),
                _leaf_to_dict(leaf.upper),
            )
        if isinstance(leaf, SubsetThresholdLeafSpec):
            return self._subset_threshold_bounds(leaf)
        raise TypeError(f"unsupported leaf spec {type(leaf).__name__}")

    def _subset_threshold_bounds(
        self, spec: SubsetThresholdLeafSpec
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        entities = tuple(str(item) for item in spec.entities)
        target_labels = tuple(str(item) for item in spec.target_labels)
        required = max(1, int(spec.threshold_count))
        activation_rate = max(0.0, min(1.0, float(spec.activation_rate)))
        below_value = float(spec.below_threshold_value)
        above_value = float(spec.above_threshold_value)
        risk_scale = max(0.0, float(spec.risk_scale))

        def build_leaf(f_prob: float) -> dict[str, Any]:
            fail_prob = max(0.0, min(1.0, float(f_prob)))
            expected = (1.0 - fail_prob) * below_value + fail_prob * above_value
            confidence = 0.85 + 0.15 * abs(1.0 - 2.0 * fail_prob)
            badly_off = fail_prob if below_value >= above_value else (1.0 - fail_prob)
            point = PointLeafSpec(
                value=float(expected),
                confidence=float(confidence),
                support=float(spec.support),
                risk=float(risk_scale * badly_off),
                domain_features=dict(spec.domain_features),
            )
            return _leaf_to_dict(point, fail_probability=fail_prob)

        space = self.tracker.focal_space
        known_entities = [entity for entity in entities if entity in space.entities]
        known_labels = [label for label in target_labels if label in space.labels]
        if not known_entities or not known_labels:
            clean = build_leaf(0.0)
            clean["confidence"] = 1.0
            return clean, dict(clean), dict(clean)

        fail_prob = 0.0
        supported: list[float] = []
        for count in range(0, len(known_entities) + 1):
            p_count = float(
                space.prob_subset_count(
                    known_entities, known_labels, min_count=count, max_count=count
                )
            )
            if p_count <= 1e-12:
                continue
            if count < required:
                conditional = 0.0
            else:
                survival = 0.0
                for failures in range(required):
                    survival += (
                        math.comb(count, failures)
                        * (activation_rate**failures)
                        * ((1.0 - activation_rate) ** (count - failures))
                    )
                conditional = max(0.0, min(1.0, 1.0 - survival))
            fail_prob += p_count * conditional
            supported.append(conditional)

        fail_prob = max(0.0, min(1.0, fail_prob))
        expected_leaf = build_leaf(fail_prob)
        if not supported:
            return expected_leaf, dict(expected_leaf), dict(expected_leaf)
        min_fail = min(supported)
        max_fail = max(supported)
        if below_value >= above_value:
            worst_leaf = build_leaf(max_fail)
            best_leaf = build_leaf(min_fail)
        else:
            worst_leaf = build_leaf(min_fail)
            best_leaf = build_leaf(max_fail)
        return expected_leaf, worst_leaf, best_leaf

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

    @staticmethod
    def _safe_float(
        raw: Any,
        default: float,
        lo: float | None = None,
        hi: float | None = None,
    ) -> float:
        value = safe_float(raw, default)
        if lo is not None:
            value = max(lo, value)
        if hi is not None:
            value = min(hi, value)
        return value

    def _score_leaf(
        self,
        leaf: Mapping[str, Any],
        branch: OutcomeBranchSpec,
        action_id: str,
        *,
        branch_probability: float = 1.0,
    ) -> float:
        if bool(leaf.get("terminal", False)) or bool(branch.terminal):
            return 0.0
        support = self._safe_float(leaf.get("support", 1.0), 1.0, 0.0, 10.0)
        payload = {
            "value": self._safe_float(leaf.get("value", 0.0), 0.0),
            "confidence": self._safe_float(leaf.get("confidence", 1.0), 1.0, 0.0, 1.0),
            "support": support,
            "support_weight": 2.0 * saturate(support, 1.0),
            "risk": self._safe_float(leaf.get("risk", 0.0), 0.0, 0.0, 2.0),
            "outcome": str(branch.outcome),
            "branch_probability": self._safe_float(branch_probability, 1.0, 0.0, 1.0),
            "expected_info_gain": self._safe_float(leaf.get("expected_info_gain", 0.0), 0.0, 0.0, 10.0),
            "action_id": str(action_id),
            "focal_id": self.focal_id,
            "domain_features": dict(leaf.get("domain_features") or {}),
        }
        if len(self._last_leaf_payloads) < self._max_captured_leaf_payloads:
            self._last_leaf_payloads.append(dict(payload))
        raw = self.slot_runner.call(
            "leaf_evaluator.py",
            "score_nonterminal_leaf",
            payload,
            timeout_s=self.rollout_timeout_s,
        )
        if isinstance(raw, bool):
            raise ValueError("leaf_evaluator.py must return a numeric float, not bool")
        score = float(raw)
        if not math.isfinite(score):
            raise ValueError(f"leaf_evaluator.py returned non-finite score {raw!r}")
        return max(-10.0, min(10.0, score))

    @staticmethod
    def _apply_survival_discount(
        value: float,
        p_id: float,
        spec: FragileRoleSurvivalSpec,
    ) -> float:
        u0 = float(spec.baseline_utility)
        w = max(0.0, min(1.0, float(spec.weight)))
        surplus = float(value) - u0
        if surplus <= 0.0:
            return float(value)
        factor = max(0.0, 1.0 - w * max(0.0, min(1.0, float(p_id))))
        return u0 + factor * surplus

    def _identification_risk(
        self,
        observation: ActionObservation,
        target_labels: Collection[str],
        cache: dict[tuple[str, ...], float],
    ) -> float:
        label_key = tuple(sorted({str(lbl) for lbl in target_labels if str(lbl)}))
        if not label_key:
            return 0.0
        cached = cache.get(label_key)
        if cached is not None:
            return cached
        focal_marginals = self.tracker.focal_space.group_marginals(label_key)
        adv_ids = self.tracker.group_space_ids(role="adversary_observer")
        post_distributions: list[dict[str, float]] = []
        if adv_ids:
            for sid in adv_ids:
                post_space = self.tracker.preview_space(sid, observation)
                post_distributions.append(post_space.group_marginals(label_key))
        elif observation.public:
            post_space = self.tracker.preview_public(observation)
            post_distributions.append(post_space.group_marginals(label_key))
        else:
            post_distributions.append(self.tracker.public_space.group_marginals(label_key))
        worst_p_id = 0.0
        for post_marginals in post_distributions:
            p_id = sum(
                max(0.0, float(focal_marginals.get(entity, 0.0)))
                * max(0.0, float(post_marginals.get(entity, 0.0)))
                for entity in focal_marginals
            )
            if p_id > worst_p_id:
                worst_p_id = p_id
        clamped = max(0.0, min(1.0, float(worst_p_id)))
        cache[label_key] = clamped
        return clamped

    def _continuation_stats(
        self,
        candidate: ActionCandidate,
        observation: ActionObservation | None = None,
    ) -> tuple[float, float, float, float, float, dict[str, float], float | None]:
        branches = self._branch_weights(candidate)
        if not branches:
            return 0.0, 0.0, 0.0, 0.0, 1.0, {}, None
        risk_cache: dict[tuple[str, ...], float] = {}
        id_risk_sum = 0.0
        id_risk_weight = 0.0

        def _branch_id_risk(branch: OutcomeBranchSpec, weight: float) -> float | None:
            nonlocal id_risk_sum, id_risk_weight
            spec = branch.fragile_survival
            if spec is None or observation is None:
                return None
            p_id = self._identification_risk(observation, spec.target_labels, risk_cache)
            id_risk_sum += weight * p_id
            id_risk_weight += weight
            return p_id

        def _terminal_utility_bounds(
            branch: OutcomeBranchSpec,
            expected_leaf: Mapping[str, Any],
            worst_leaf: Mapping[str, Any],
            best_leaf: Mapping[str, Any],
        ) -> tuple[float, float, float]:
            if branch.terminal_utility is not None:
                tu = self._safe_float(branch.terminal_utility, 0.0, -10.0, 10.0)
                return tu, tu, tu
            raw_exp = expected_leaf.get("terminal_utility")
            raw_worst = worst_leaf.get("terminal_utility")
            raw_best = best_leaf.get("terminal_utility")
            if raw_exp is None and raw_worst is None and raw_best is None:
                return 0.0, 0.0, 0.0
            tu_exp = self._safe_float(
                raw_exp if raw_exp is not None else 0.0, 0.0, -10.0, 10.0
            )
            tu_worst = self._safe_float(
                raw_worst if raw_worst is not None else tu_exp, tu_exp, -10.0, 10.0
            )
            tu_best = self._safe_float(
                raw_best if raw_best is not None else tu_exp, tu_exp, -10.0, 10.0
            )
            return (
                tu_exp,
                min(tu_exp, tu_worst, tu_best),
                max(tu_exp, tu_worst, tu_best),
            )

        if candidate.terminal:
            term_total = 0.0
            term_lower = 0.0
            term_upper = 0.0
            term_risk = 0.0
            term_conf = 0.0
            term_weight = 0.0
            for branch, weight in branches:
                expected_leaf, worst_leaf, best_leaf = self._resolve_belief_leaf_bounds(branch)
                w = float(weight)
                tu_exp, tu_low, tu_high = _terminal_utility_bounds(
                    branch, expected_leaf, worst_leaf, best_leaf
                )
                p_id = _branch_id_risk(branch, w)
                if p_id is not None and branch.fragile_survival is not None:
                    tu_exp = self._apply_survival_discount(tu_exp, p_id, branch.fragile_survival)
                    tu_low = self._apply_survival_discount(tu_low, p_id, branch.fragile_survival)
                    tu_high = self._apply_survival_discount(tu_high, p_id, branch.fragile_survival)
                term_total += w * tu_exp
                term_lower += w * tu_low
                term_upper += w * tu_high
                term_risk += w * self._safe_float(
                    expected_leaf.get("risk", 0.0), 0.0, 0.0, 2.0
                )
                term_conf += w * self._safe_float(
                    expected_leaf.get("confidence", 1.0), 1.0, 0.0, 1.0
                )
                term_weight += w
            if term_weight <= 0.0:
                return 0.0, 0.0, 0.0, 0.0, 1.0, {}, None
            avg_id_risk = (id_risk_sum / id_risk_weight) if id_risk_weight > 0.0 else None
            return (
                float(term_total),
                float(term_lower),
                float(term_upper),
                float(term_risk),
                float(term_conf / term_weight),
                {},
                avg_id_risk,
            )
        total = 0.0
        lower_total = 0.0
        upper_total = 0.0
        expected_risk = 0.0
        expected_conf = 0.0
        total_weight = 0.0
        feature_sums: dict[str, float] = {}
        feature_weights: dict[str, float] = {}
        for branch, weight in branches:
            expected_leaf, worst_leaf, best_leaf = self._resolve_belief_leaf_bounds(branch)
            w = float(weight)
            p_id = _branch_id_risk(branch, w)
            if branch.terminal or bool(expected_leaf.get("terminal", False)):
                tu_exp, tu_low, tu_high = _terminal_utility_bounds(
                    branch, expected_leaf, worst_leaf, best_leaf
                )
                if p_id is not None and branch.fragile_survival is not None:
                    tu_exp = self._apply_survival_discount(tu_exp, p_id, branch.fragile_survival)
                    tu_low = self._apply_survival_discount(tu_low, p_id, branch.fragile_survival)
                    tu_high = self._apply_survival_discount(tu_high, p_id, branch.fragile_survival)
                total += w * tu_exp
                lower_total += w * tu_low
                upper_total += w * tu_high
                expected_risk += w * self._safe_float(
                    expected_leaf.get("risk", 0.0), 0.0, 0.0, 2.0
                )
                expected_conf += w * self._safe_float(
                    expected_leaf.get("confidence", 1.0), 1.0, 0.0, 1.0
                )
                total_weight += w
                continue
            val_exp = self._score_leaf(
                expected_leaf, branch, candidate.action_id, branch_probability=w
            )
            if worst_leaf == expected_leaf and best_leaf == expected_leaf:
                val_low = val_high = val_exp
            else:
                val_worst = self._score_leaf(
                    worst_leaf, branch, candidate.action_id, branch_probability=w
                )
                val_best = self._score_leaf(
                    best_leaf, branch, candidate.action_id, branch_probability=w
                )
                low = min(val_worst, val_best, val_exp)
                high = max(val_worst, val_best, val_exp)
                val_low = 0.25 * val_exp + 0.75 * low
                val_high = 0.25 * val_exp + 0.75 * high
            if p_id is not None and branch.fragile_survival is not None:
                val_exp = self._apply_survival_discount(val_exp, p_id, branch.fragile_survival)
                val_low = self._apply_survival_discount(val_low, p_id, branch.fragile_survival)
                val_high = self._apply_survival_discount(val_high, p_id, branch.fragile_survival)
            total += w * val_exp
            lower_total += w * val_low
            upper_total += w * val_high
            expected_risk += w * self._safe_float(
                expected_leaf.get("risk", 0.0), 0.0, 0.0, 2.0
            )
            expected_conf += w * self._safe_float(
                expected_leaf.get("confidence", 1.0), 1.0, 0.0, 1.0
            )
            total_weight += w
            for key, raw_value in (expected_leaf.get("domain_features") or {}).items():
                try:
                    numeric = float(raw_value)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(numeric):
                    continue
                feature_sums[str(key)] = feature_sums.get(str(key), 0.0) + w * numeric
                feature_weights[str(key)] = feature_weights.get(str(key), 0.0) + w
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

    @staticmethod
    def _binary_entropy(q: float) -> float:
        p = max(0.0, min(1.0, float(q)))
        if p <= 1e-15 or p >= 1.0 - 1e-15:
            return 0.0
        return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))

    def _subset_threshold_info_gain(
        self,
        spec: SubsetThresholdLeafSpec,
        log_capacity: float,
    ) -> float:
        space = self.tracker.focal_space
        known_entities = [str(item) for item in spec.entities if str(item) in space.entities]
        known_labels = [str(item) for item in spec.target_labels if str(item) in space.labels]
        if not known_entities or not known_labels:
            return 0.0
        required = max(1, int(spec.threshold_count))
        activation_rate = max(0.0, min(1.0, float(spec.activation_rate)))
        q_bar = 0.0
        cond_entropy = 0.0
        for count in range(0, len(known_entities) + 1):
            p_count = float(
                space.prob_subset_count(
                    known_entities, known_labels, min_count=count, max_count=count
                )
            )
            if p_count <= 1e-12:
                continue
            if count < required:
                q_c = 0.0
            else:
                survival = 0.0
                for failures in range(required):
                    survival += (
                        math.comb(count, failures)
                        * (activation_rate**failures)
                        * ((1.0 - activation_rate) ** (count - failures))
                    )
                q_c = max(0.0, min(1.0, 1.0 - survival))
            q_bar += p_count * q_c
            cond_entropy += p_count * self._binary_entropy(q_c)
        mi = self._binary_entropy(q_bar) - cond_entropy
        return clamp(mi / log_capacity, 0.0, 1.0)

    def _expected_info_gain(
        self,
        candidate: ActionCandidate,
        branches: Sequence[tuple[OutcomeBranchSpec, float]],
    ) -> float:
        """Exact normalized Shannon mutual information in ``[0.0, 1.0]``."""
        if candidate.terminal or not branches:
            return 0.0
        if all(bool(branch.terminal) for branch, _weight in branches):
            return 0.0
        focal_entropy = float(self.tracker.entropies().get("focal", 0.0))
        if focal_entropy <= 1e-9:
            return 0.0
        log_capacity = max(math.log(2.0), float(self.tracker._initial_log_capacity))
        space = self.tracker.focal_space
        total_ig = 0.0

        # 1. Threshold-outcome branches (SubsetThresholdLeafSpec)
        for branch, weight in branches:
            if branch.terminal or weight <= 1e-12:
                continue
            if isinstance(branch.leaf, SubsetThresholdLeafSpec):
                total_ig += float(weight) * self._subset_threshold_info_gain(
                    branch.leaf, log_capacity
                )

        # 2. Response-observation branches (OutcomeBranchSpec.observation_op)
        obs_branches = [
            branch
            for branch, _weight in branches
            if branch.observation_op is not None
        ]
        if len(obs_branches) >= 2:
            likelihood_cols: list[np.ndarray] = []
            for branch in obs_branches:
                op = branch.observation_op
                assert op is not None
                if str(op.actor_id) not in space.entities:
                    continue
                observation = ActionObservation(
                    actor_id=str(op.actor_id),
                    action=str(op.action),
                    legal_actions=tuple(str(item) for item in op.legal_actions),
                    public_label_likelihoods=op.public_label_likelihoods,
                    strategic_label_likelihoods=op.strategic_label_likelihoods,
                    condition_entities=op.condition_entities,
                    condition_labels=op.condition_labels,
                    conditioned_label_likelihoods=op.conditioned_label_likelihoods,
                    approval=op.approval,
                    exposure_labels=op.exposure_labels,
                    domain_context=dict(op.domain_context),
                    public=op.scope == "public",
                    group_members=() if op.scope == "public" else op.group_members,
                    force_likelihood_update=op.force_likelihood_update,
                )
                _l0, _l1, l2 = self.tracker._raw_components(observation, space)
                likelihood_cols.append(np.maximum(1e-12, np.asarray(l2, dtype=float)))
            if len(likelihood_cols) >= 2:
                world_probs = _world_probabilities(space)
                if float(world_probs.sum()) > 0.0:
                    mat = np.stack(likelihood_cols, axis=1)  # (W, B)
                    row_sums = mat.sum(axis=1, keepdims=True)
                    p_resp = mat / np.maximum(row_sums, 1e-12)
                    p_bar = world_probs @ p_resp  # (B,)
                    mask_bar = p_bar > 1e-15
                    h_marg = float(-np.sum(p_bar[mask_bar] * np.log(p_bar[mask_bar])))
                    safe_resp = np.where(p_resp > 1e-15, p_resp, 1.0)
                    h_rows = -np.sum(
                        np.where(p_resp > 1e-15, p_resp * np.log(safe_resp), 0.0),
                        axis=1,
                    )
                    h_cond = float(np.sum(world_probs * h_rows))
                    resp_mi = (h_marg - h_cond) / log_capacity
                    total_ig += clamp(resp_mi, 0.0, 1.0)

        return clamp(total_ig, 0.0, 1.0)

    def _active_commitments(self, actor_id: str, step: int) -> tuple[CommitmentRecord, ...]:
        if self._active_commitments_provider is not None:
            return tuple(self._active_commitments_provider(actor_id, int(step)))
        if self.timeline is None:
            return ()
        context = self.timeline.retrieve_context(
            int(step),
            RetrievalQuery(
                pov=POVSpec.single(actor_id),
                top_k_episodes=128,
                top_k_voice=0,
                fallback_on_empty_mentions="all",
                skip_semantic_scoring=True,
                inclusive=True,
            ),
        )
        records: dict[tuple[str, tuple[str, ...]], CommitmentRecord] = {}
        for episode in context.episodes:
            metadata = episode.metadata or {}
            raw_entries = metadata.get("commitments") or metadata.get("commitment")
            if isinstance(raw_entries, Mapping):
                raw_entries = [raw_entries]
            if not isinstance(raw_entries, Sequence) or isinstance(raw_entries, (str, bytes)):
                continue
            for raw in raw_entries:
                if not isinstance(raw, Mapping):
                    continue
                payload = dict(raw)
                payload.setdefault("step", int(episode.step))
                payload.setdefault("episode_id", episode.episode_id)
                try:
                    record = CommitmentRecord.model_validate(payload)
                except (TypeError, ValueError):
                    continue
                if record.actor_id != actor_id:
                    continue
                # Key without polarity so a later statement supersedes the earlier one.
                key = (
                    record.predicate,
                    tuple(sorted(str(target) for target in record.target_ids)),
                )
                existing = records.get(key)
                if existing is None or int(record.step) > int(existing.step):
                    records[key] = record
        return tuple(records.values())

    def _commitment_breaches(
        self, candidate: ActionCandidate, actor_id: str, step: int
    ) -> tuple[str, ...]:
        effects = candidate.commitment_effects
        if not effects:
            return ()
        active = self._active_commitments(actor_id, step)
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

    @staticmethod
    def _credal_interval(
        point: float, lower: float, upper: float, *, conservatism: float
    ) -> tuple[float, float]:
        lo_raw = min(point, float(lower))
        hi_raw = max(point, float(upper))
        low = point - conservatism * (point - lo_raw)
        high = point + conservatism * (hi_raw - point)
        return float(low), float(high)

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
        raw = self.slot_runner.call(
            "frontier_policy.py", "appraise_frontier", payload
        )
        if not isinstance(raw, Mapping):
            raise ValueError("frontier_policy.py must return a dict")

        conservatism = self._safe_float(
            raw.get("credal_conservatism", 1.0), 1.0, 0.0, 1.0
        )
        epsilon = self._safe_float(raw.get("dominance_epsilon", 0.0), 0.0, 0.0, 10.0)
        terminal_safety_penalty = self._safe_float(
            raw.get("terminal_safety_penalty", 1.0), 1.0, 0.0, 2.0
        )
        valid_axes = ("signal", "continuation", "safety", "exploration")
        raw_axes = raw.get("pareto_axes")
        if isinstance(raw_axes, Collection) and not isinstance(raw_axes, (str, bytes)):
            selected_axes = {str(axis) for axis in raw_axes if str(axis) in valid_axes}
        else:
            selected_axes = {"signal", "continuation", "safety"}
        selected_axes.add("continuation")
        axes = tuple(axis for axis in valid_axes if axis in selected_axes)
        protect_top_priority = raw.get("protect_top_priority", False) is True

        priority_map: dict[str, float] = {}
        raw_scores = raw.get("priority_scores")
        if isinstance(raw_scores, Mapping):
            for key, value in raw_scores.items():
                if isinstance(value, bool):
                    continue
                try:
                    fval = float(value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fval):
                    priority_map[str(key)] = fval

        frontier_src = self.slot_runner.slots.get("frontier_policy.py", "")
        frontier_handles_voi = "expected_info_gain" in frontier_src
        if self.voi_weight > 0.0 and focal_entropy > 1e-9 and not frontier_handles_voi:
            for plan in eligible:
                if plan.expected_info_gain > 0.0 and plan.action_id in priority_map:
                    priority_map[plan.action_id] += (
                        self.voi_weight * focal_entropy * float(plan.expected_info_gain)
                    )

        soft_vetoes: set[str] = set()
        raw_vetoes = raw.get("soft_veto_ids")
        if isinstance(raw_vetoes, Collection) and not isinstance(raw_vetoes, (str, bytes)):
            soft_vetoes = {str(item) for item in raw_vetoes}

        eligible = [
            replace(plan, terminal_safety_penalty=terminal_safety_penalty)
            for plan in eligible
        ]
        intervals: list[tuple[tuple[float, float], ...]] = []
        for plan in eligible:
            signal_iv = self._credal_interval(
                plan.unconditional_signal,
                plan.unconditional_signal_lower,
                plan.unconditional_signal_upper,
                conservatism=conservatism,
            )
            continuation_iv = self._credal_interval(
                plan.continuation_value,
                plan.continuation_lower,
                plan.continuation_upper,
                conservatism=conservatism,
            )
            safety_val = float(plan.safety_value)
            info_gain = float(plan.expected_info_gain)
            coordinates = {
                "signal": signal_iv,
                "continuation": continuation_iv,
                "safety": (safety_val, safety_val),
                "exploration": (info_gain, info_gain),
            }
            intervals.append(tuple(coordinates[axis] for axis in axes))

        undominated: list[PlannedAction] = []
        for idx, candidate in enumerate(eligible):
            c_ivs = intervals[idx]
            dominated = False
            for jdx, _other in enumerate(eligible):
                if idx == jdx:
                    continue
                o_ivs = intervals[jdx]
                at_least = all(
                    o_lo >= c_hi - epsilon
                    for (c_lo, c_hi), (o_lo, o_hi) in zip(c_ivs, o_ivs, strict=True)
                )
                strictly_better = any(
                    o_lo > c_hi + epsilon
                    for (c_lo, c_hi), (o_lo, o_hi) in zip(c_ivs, o_ivs, strict=True)
                )
                if at_least and strictly_better:
                    dominated = True
                    break
            if not dominated:
                undominated.append(candidate)
        if not undominated:
            undominated = list(eligible)

        if protect_top_priority and undominated:
            top = max(
                undominated,
                key=lambda plan: (
                    priority_map.get(plan.action_id, plan.effective_priority),
                    plan.action_id,
                ),
            )
            soft_vetoes.discard(top.action_id)
        if soft_vetoes:
            after_veto = [plan for plan in undominated if plan.action_id not in soft_vetoes]
            if after_veto:
                undominated = after_veto

        scored_undominated = tuple(
            replace(
                plan,
                priority_score=float(
                    priority_map.get(plan.action_id, plan.effective_priority)
                ),
            )
            for plan in undominated
        )
        kept_ids = {plan.action_id for plan in scored_undominated}
        pruned = tuple(
            plan.action_id for plan in plans if plan.action_id not in kept_ids
        )
        return scored_undominated, pruned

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
            observation, summary = self._observation_for(
                candidate, actor_id=actor, legal_actions=legal_ids
            )
            self._simulate_public_action(
                candidate, actor_id=actor, summary=summary, step=step
            )
            raw_public_exposure = self.tracker.self_exposure_shift(observation)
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
                        self.tracker.space_exposure_shift(sid, observation),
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
                    self.tracker.space_shift(sid, observation) for sid in ally_ids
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
            (
                continuation,
                cont_lower,
                cont_upper,
                expected_risk,
                expected_conf,
                branch_features,
                identification_risk,
            ) = self._continuation_stats(candidate, observation=observation)
            if branch_features:
                merged_features = dict(candidate_meta["domain_features"])
                for key, value in branch_features.items():
                    merged_features.setdefault(key, value)
                candidate_meta["domain_features"] = merged_features
            if identification_risk is not None:
                candidate_meta["identification_risk"] = float(identification_risk)
                merged_features = dict(candidate_meta["domain_features"])
                merged_features["identification_risk"] = float(identification_risk)
                candidate_meta["domain_features"] = merged_features
            info_gain = self._expected_info_gain(candidate, branches)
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
        all_scored = tuple(
            kept_by_id.get(plan.action_id, plan) for plan in scored
        )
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
