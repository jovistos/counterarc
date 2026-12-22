"""Speculative two-step signaling appraisal and Core credal-interval Pareto shield.

Each legal action is scored by explicit Core components:

1. Unconditional public/adversary belief shift, always given full weight.
   The action is also simulated on ``timeline.speculate()`` to confirm that its
   public trace can be represented without touching the real timeline.
2. Outcome-branched continuation. Branch probabilities are weighted by online
   per-actor approval propensities, terminal branches are short-circuited to
   ``0.0`` in Core, and pre-normalized non-terminal leaves are scored by the
   sandboxed ``leaf_evaluator.py`` slot. Core aggregates ``expected_risk`` and
   ``expected_confidence`` across branches.
3. Hard catastrophic exclusion + exact credal-interval Pareto dominance are
   executed in Core, parameterized by the sandboxed ``frontier_policy.py`` slot
   (``credal_conservatism``, ``dominance_epsilon``, ``priority_scores``, and
   non-emptying ``soft_veto_ids``).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from canonarc.engine.config import RetrievalQuery
from canonarc.epistemics import POVSpec
from canonarc.models import CommitmentRecord, EpisodeInput, EpistemicUpdate, StepDelta
from canonarc.tom import find_intervening_episode_ids

from counterarc.core.sandbox import (
    SandboxedSlotRunner,
    clamp,
    safe_float,
    saturate,
)
from counterarc.core.types import ActionCandidate

from .belief_tracker import ActionObservation, HeterogeneousBeliefTracker

_CORE_LEAF_KEYS: frozenset[str] = frozenset(
    {"terminal", "value", "confidence", "support", "risk"}
)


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

    @property
    def safety_value(self) -> float:
        """Higher-is-better safety dimension combining rollout risk and terminal risk."""
        terminal_penalty = (
            float(self.terminal_safety_penalty)
            if self.terminal_transition
            else 0.0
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
        signal_width = signal_hi - signal_lo
        continuation_width = cont_hi - cont_lo
        raw_features = self.metadata.get("domain_features")
        domain_features = (
            dict(raw_features) if isinstance(raw_features, Mapping) else {}
        )
        return {
            "action_id": self.action_id,
            "unconditional_signal": float(self.unconditional_signal),
            "signal_lower": signal_lo,
            "signal_upper": signal_hi,
            "signal_width": signal_width,
            "public_exposure": float(self.public_exposure),
            "ally_bonus": float(self.ally_bonus),
            "commitment_breaches": len(self.commitment_breach_ids),
            "continuation_value": float(self.continuation_value),
            "continuation_lower": cont_lo,
            "continuation_upper": cont_hi,
            "continuation_width": continuation_width,
            "credal_width": signal_width + continuation_width,
            "safety_value": float(self.safety_value),
            "total_value": float(self.total_value),
            "expected_risk": float(self.expected_risk),
            "expected_confidence": float(self.expected_confidence),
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

    @property
    def undominated(self) -> tuple[PlannedAction, ...]:
        return self.candidates

    def by_id(self, action_id: str) -> PlannedAction:
        for candidate in self.candidates:
            if candidate.action_id == action_id:
                return candidate
        raise KeyError(action_id)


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
        simulate_timeline: bool = True,
        public_observer: POVSpec | None = None,
        commitment_breach_penalty: float = 0.25,
    ) -> None:
        if float(exposure_weight) < 0.0:
            raise ValueError("exposure_weight must be >= 0")
        if float(commitment_breach_penalty) < 0.0:
            raise ValueError("commitment_breach_penalty must be >= 0")
        self.timeline = timeline
        self.focal_id = str(focal_id)
        self.tracker = tracker
        self.slot_runner = slot_runner
        self.exposure_weight = float(exposure_weight)
        self.rollout_timeout_s = float(rollout_timeout_s)
        self.simulate_timeline = bool(simulate_timeline)
        self.public_observer = public_observer or POVSpec.public()
        self.commitment_breach_penalty = float(commitment_breach_penalty)

    # -- Observation conversion -----------------------------------------
    def _observation_for(
        self,
        candidate: ActionCandidate,
        *,
        actor_id: str,
        legal_actions: Sequence[str],
    ) -> tuple[ActionObservation, str]:
        raw = dict(candidate.public_observation)
        summary = str(raw.get("summary", f"Action {candidate.action_id} was taken publicly."))
        raw_exposure = (
            raw.get("exposure_labels")
            if raw.get("exposure_labels") is not None
            else candidate.metadata.get("exposure_labels")
        )
        domain_ctx: dict[str, Any] = {}
        raw_obs_list = raw.get("action_observations")
        if isinstance(raw_obs_list, Sequence) and not isinstance(raw_obs_list, (str, bytes)):
            for entry in raw_obs_list:
                if isinstance(entry, Mapping):
                    entry_ctx = entry.get("domain_context")
                    if isinstance(entry_ctx, Mapping):
                        domain_ctx.update(dict(entry_ctx))
                        break
        raw_ctx = raw.get("domain_context")
        if isinstance(raw_ctx, Mapping):
            domain_ctx.update(dict(raw_ctx))
        meta_ctx = candidate.metadata.get("domain_context")
        if isinstance(meta_ctx, Mapping):
            domain_ctx.update(dict(meta_ctx))
        observation = ActionObservation(
            actor_id=actor_id,
            action=candidate.action_id,
            legal_actions=tuple(
                str(action)
                for action in (
                    raw.get("legal_actions")
                    or candidate.metadata.get("legal_actions")
                    or legal_actions
                )
            ),
            public_label_likelihoods=raw.get("public_label_likelihoods"),
            strategic_label_likelihoods=raw.get("strategic_label_likelihoods"),
            approval=raw.get("approval"),
            exposure_labels=(
                None
                if raw_exposure is None
                else tuple(str(lbl) for lbl in raw_exposure)
            ),
            domain_context=domain_ctx,
            public=True,
            force_likelihood_update=bool(raw.get("force_likelihood_update", False)),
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
    ) -> list[tuple[dict[str, Any], float]]:
        branches = [dict(branch) for branch in candidate.outcome_branches]
        if not branches:
            return []
        raw_weights: list[float] = []
        for branch in branches:
            weight = max(0.0, float(branch.get("probability", 1.0)))
            approvals = branch.get("approvals")
            if isinstance(approvals, Mapping):
                for voter, approved in approvals.items():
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
        self, branch: Mapping[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        base_leaf = dict(branch.get("leaf") or {})
        spec = branch.get("belief_eval")
        if not isinstance(spec, Mapping):
            raw_low = branch.get("leaf_lower")
            raw_high = branch.get("leaf_upper")
            low_leaf = dict(raw_low) if isinstance(raw_low, Mapping) else dict(base_leaf)
            high_leaf = dict(raw_high) if isinstance(raw_high, Mapping) else dict(base_leaf)
            return base_leaf, low_leaf, high_leaf
        entities = tuple(str(item) for item in (spec.get("entities") or ()))
        target_labels = tuple(str(item) for item in (spec.get("target_labels") or ()))
        required = max(1, int(spec.get("required_count", 1)))
        sabotage_rate = max(0.0, min(1.0, float(spec.get("sabotage_rate", 0.75))))
        clean_value = float(spec.get("clean_value", base_leaf.get("value", 0.5)))
        tainted_value = float(spec.get("tainted_value", base_leaf.get("value", 0.5)))
        risk_scale = max(0.0, float(spec.get("risk_scale", 0.15)))

        def _build_leaf(f_prob: float) -> dict[str, Any]:
            fp = max(0.0, min(1.0, float(f_prob)))
            expected = (1.0 - fp) * clean_value + fp * tainted_value
            confidence = 0.85 + 0.15 * abs(1.0 - 2.0 * fp)
            bad_prob = fp if clean_value >= tainted_value else (1.0 - fp)
            out = dict(base_leaf)
            out["value"] = float(expected)
            out["confidence"] = float(confidence)
            out["risk"] = float(risk_scale * bad_prob)
            out["fail_probability"] = float(fp)
            return out

        space = self.tracker.focal_space
        known_entities = [entity for entity in entities if entity in space.entities]
        known_labels = [label for label in target_labels if label in space.labels]
        if not known_entities or not known_labels:
            clean_leaf = _build_leaf(0.0)
            clean_leaf["confidence"] = 1.0
            return clean_leaf, dict(clean_leaf), dict(clean_leaf)

        fail_prob = 0.0
        supported_fails: list[float] = []
        for count in range(0, len(known_entities) + 1):
            p_count = float(
                space.prob_subset_count(
                    known_entities,
                    known_labels,
                    min_count=count,
                    max_count=count,
                )
            )
            if p_count <= 1e-12:
                continue
            if count < required:
                cond_fail = 0.0
            else:
                survival = 0.0
                for fails in range(required):
                    survival += (
                        math.comb(count, fails)
                        * (sabotage_rate**fails)
                        * ((1.0 - sabotage_rate) ** (count - fails))
                    )
                cond_fail = max(0.0, min(1.0, 1.0 - survival))
            fail_prob += p_count * cond_fail
            supported_fails.append(cond_fail)

        fail_prob = max(0.0, min(1.0, fail_prob))
        expected_leaf = _build_leaf(fail_prob)
        if not supported_fails:
            return expected_leaf, dict(expected_leaf), dict(expected_leaf)
        min_fail = min(supported_fails)
        max_fail = max(supported_fails)
        if clean_value >= tainted_value:
            worst_leaf = _build_leaf(max_fail)
            best_leaf = _build_leaf(min_fail)
        else:
            worst_leaf = _build_leaf(min_fail)
            best_leaf = _build_leaf(max_fail)
        return expected_leaf, worst_leaf, best_leaf

    def _resolve_belief_leaf(self, branch: Mapping[str, Any]) -> dict[str, Any]:
        expected_leaf, _, _ = self._resolve_belief_leaf_bounds(branch)
        return expected_leaf

    def _is_belief_catastrophic(self, candidate: ActionCandidate) -> bool:
        spec = candidate.metadata.get("catastrophic_if_zero_target")
        if not isinstance(spec, Mapping):
            return False
        entities = [
            str(item)
            for item in (spec.get("entities") or ())
            if str(item) in self.tracker.focal_space.entities
        ]
        target_labels = [
            str(item)
            for item in (spec.get("target_labels") or ())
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
        spec = candidate.metadata.get("signal_belief_target")
        if not isinstance(spec, Mapping):
            return None
        entities = [
            str(item)
            for item in (spec.get("entities") or ())
            if str(item) in self.tracker.focal_space.entities
        ]
        target_labels = [
            str(item)
            for item in (spec.get("target_labels") or ())
            if str(item) in self.tracker.focal_space.labels
        ]
        if not entities or not target_labels:
            return 0.0, 0.0, 0.0
        min_count_raw = spec.get("min_count", 1)
        max_count_raw = spec.get("max_count")
        min_count = max(0, int(1 if min_count_raw is None else min_count_raw))
        max_count = None if max_count_raw is None else int(max_count_raw)
        prob = max(
            0.0,
            min(
                1.0,
                float(
                    self.tracker.focal_space.prob_subset_count(
                        entities,
                        target_labels,
                        min_count=min_count,
                        max_count=max_count,
                    )
                ),
            ),
        )
        scale = float(spec.get("scale", 1.0))
        expected = prob * scale
        if prob <= 1e-12:
            return 0.0, 0.0, 0.0
        if prob >= 1.0 - 1e-12:
            return expected, expected, expected
        lo = min(0.0, scale)
        hi = max(0.0, scale)
        return (
            expected,
            0.25 * expected + 0.75 * lo,
            0.25 * expected + 0.75 * hi,
        )

    @staticmethod
    def _safe_float(raw: Any, default: float, lo: float | None = None, hi: float | None = None) -> float:
        if isinstance(raw, bool) or raw is None:
            val = float(default)
        else:
            try:
                val = float(raw)
            except (TypeError, ValueError):
                val = float(default)
        if not math.isfinite(val):
            val = float(default)
        if lo is not None:
            val = max(lo, val)
        if hi is not None:
            val = min(hi, val)
        return val

    def _score_leaf(
        self,
        leaf: Mapping[str, Any],
        branch: Mapping[str, Any],
        action_id: str,
        *,
        branch_probability: float = 1.0,
    ) -> float:
        # Core invariant: terminal transitions ALWAYS carry zero continuation value.
        if bool(leaf.get("terminal", False)) or bool(branch.get("terminal", False)):
            return 0.0
        domain_features = {
            str(k): v for k, v in leaf.items() if str(k) not in _CORE_LEAF_KEYS
        }
        support = self._safe_float(leaf.get("support", 1.0), 1.0, 0.0, 10.0)
        payload = {
            "value": self._safe_float(leaf.get("value", 0.0), 0.0),
            "confidence": self._safe_float(leaf.get("confidence", 1.0), 1.0, 0.0, 1.0),
            "support": support,
            "support_weight": 2.0 * saturate(support, 1.0),
            "risk": self._safe_float(leaf.get("risk", 0.0), 0.0, 0.0, 2.0),
            "outcome": str(branch.get("outcome", "")),
            "branch_probability": self._safe_float(branch_probability, 1.0, 0.0, 1.0),
            "action_id": str(action_id),
            "focal_id": self.focal_id,
            "domain_features": domain_features,
        }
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

    def _continuation_stats(
        self, candidate: ActionCandidate
    ) -> tuple[float, float, float, float, float, dict[str, float]]:
        if candidate.terminal:
            return 0.0, 0.0, 0.0, 0.0, 1.0, {}
        branches = self._branch_weights(candidate)
        if not branches:
            return 0.0, 0.0, 0.0, 0.0, 1.0, {}
        total = 0.0
        lower_total = 0.0
        upper_total = 0.0
        expected_risk = 0.0
        expected_conf = 0.0
        nonterminal_weight = 0.0
        feature_sums: dict[str, float] = {}
        feature_weights: dict[str, float] = {}
        for branch, weight in branches:
            terminal = bool(branch.get("terminal", candidate.terminal))
            if terminal:
                continue
            expected_leaf, worst_leaf, best_leaf = self._resolve_belief_leaf_bounds(
                branch
            )
            if bool(expected_leaf.get("terminal", False)):
                continue
            w = float(weight)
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
                lo = min(val_worst, val_best, val_exp)
                hi = max(val_worst, val_best, val_exp)
                val_low = 0.25 * val_exp + 0.75 * lo
                val_high = 0.25 * val_exp + 0.75 * hi
            total += w * val_exp
            lower_total += w * val_low
            upper_total += w * val_high
            expected_risk += w * self._safe_float(expected_leaf.get("risk", 0.0), 0.0, 0.0, 2.0)
            expected_conf += w * self._safe_float(expected_leaf.get("confidence", 1.0), 1.0, 0.0, 1.0)
            nonterminal_weight += w
            for key, raw_value in expected_leaf.items():
                key_str = str(key)
                if key_str in _CORE_LEAF_KEYS or isinstance(raw_value, bool):
                    continue
                try:
                    numeric = float(raw_value)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(numeric):
                    continue
                feature_sums[key_str] = feature_sums.get(key_str, 0.0) + w * numeric
                feature_weights[key_str] = feature_weights.get(key_str, 0.0) + w
        if nonterminal_weight <= 0.0:
            return 0.0, 0.0, 0.0, 0.0, 1.0, {}
        branch_features = {
            key: feature_sums[key] / weight
            for key, weight in feature_weights.items()
            if weight > 0.0
        }
        return (
            float(total),
            float(lower_total),
            float(upper_total),
            float(expected_risk),
            float(expected_conf / nonterminal_weight),
            branch_features,
        )

    def _continuation_bounds(
        self, candidate: ActionCandidate
    ) -> tuple[float, float, float]:
        total, low, high, _, _, _ = self._continuation_stats(candidate)
        return total, low, high

    def _continuation_value(self, candidate: ActionCandidate) -> float:
        total, _, _, _, _, _ = self._continuation_stats(candidate)
        return total

    def _active_commitments(self, actor_id: str, step: int) -> tuple[CommitmentRecord, ...]:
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
            ),
        )
        records: dict[tuple[str, str, tuple[str, ...]], CommitmentRecord] = {}
        for episode in context.episodes:
            metadata = getattr(episode, "metadata", None) or {}
            raw_entries = metadata.get("commitments") or metadata.get("commitment")
            if isinstance(raw_entries, Mapping):
                raw_entries = [raw_entries]
            if not isinstance(raw_entries, Sequence) or isinstance(raw_entries, (str, bytes)):
                continue
            for raw in raw_entries:
                if not isinstance(raw, Mapping):
                    continue
                payload = dict(raw)
                payload.setdefault("step", int(getattr(episode, "step", 0)))
                payload.setdefault("episode_id", getattr(episode, "episode_id", None))
                try:
                    record = CommitmentRecord.model_validate(payload)
                except (TypeError, ValueError):
                    continue
                if record.actor_id != actor_id:
                    continue
                key = (
                    record.predicate,
                    record.polarity,
                    tuple(sorted(str(target) for target in record.target_ids)),
                )
                existing = records.get(key)
                if existing is None or int(record.step) > int(existing.step):
                    records[key] = record
        return tuple(records.values())

    def _commitment_breaches(
        self, candidate: ActionCandidate, actor_id: str, step: int
    ) -> tuple[str, ...]:
        effects = candidate.metadata.get("commitment_effects")
        if effects is None:
            effects = candidate.public_observation.get("commitment_effects")
        if not isinstance(effects, Sequence) or isinstance(effects, (str, bytes)):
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
            if not isinstance(effect, Mapping):
                continue
            predicate = str(effect.get("predicate", ""))
            polarity = str(effect.get("polarity", ""))
            targets = tuple(sorted(str(target) for target in effect.get("target_ids", ())))
            for record in active:
                if record.predicate != predicate:
                    continue
                if tuple(sorted(str(target) for target in record.target_ids)) != targets:
                    continue
                if opposite.get(record.polarity) != polarity:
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
        point: float,
        lower: float,
        upper: float,
        *,
        conservatism: float,
    ) -> tuple[float, float]:
        lo_raw = min(point, float(lower))
        hi_raw = max(point, float(upper))
        lo = point - conservatism * (point - lo_raw)
        hi = point + conservatism * (hi_raw - point)
        return float(lo), float(hi)

    def _apply_shield(
        self, plans: Sequence[PlannedAction]
    ) -> tuple[tuple[PlannedAction, ...], tuple[str, ...]]:
        """Core catastrophic filter + credal-interval Pareto dominance engine."""
        # 1. Hard Core invariant: strip catastrophic actions unconditionally
        #    (falling back to all actions only if literally every legal action is catastrophic).
        eligible = [plan for plan in plans if not plan.catastrophic]
        if not eligible:
            eligible = list(plans)

        entropies = self.tracker.entropies()
        payload = {
            "actions": [plan.frontier_candidate() for plan in eligible],
            "focal_id": self.focal_id,
            "focal_entropy": float(entropies.get("focal", 0.0)),
            "public_entropy": float(entropies.get("public", 0.0)),
        }
        raw = self.slot_runner.call(
            "frontier_policy.py",
            "appraise_frontier",
            payload,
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
        valid_axes = ("signal", "continuation", "safety")
        raw_axes = raw.get("pareto_axes")
        if isinstance(raw_axes, Collection) and not isinstance(raw_axes, (str, bytes)):
            selected_axes = {
                str(axis) for axis in raw_axes if str(axis) in valid_axes
            }
        else:
            selected_axes = set(valid_axes)
        # Core invariant: continuation is always a Pareto axis.
        selected_axes.add("continuation")
        axes = tuple(axis for axis in valid_axes if axis in selected_axes)
        protect_top_priority = raw.get("protect_top_priority", False) is True

        priority_map: dict[str, float] = {}
        raw_scores = raw.get("priority_scores")
        if isinstance(raw_scores, Mapping):
            for key, value in raw_scores.items():
                if not isinstance(value, bool):
                    try:
                        fval = float(value)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(fval):
                        priority_map[str(key)] = fval

        soft_vetoes: set[str] = set()
        raw_vetoes = raw.get("soft_veto_ids")
        if isinstance(raw_vetoes, Collection) and not isinstance(raw_vetoes, (str, bytes)):
            soft_vetoes = {str(item) for item in raw_vetoes}

        eligible = [
            replace(plan, terminal_safety_penalty=terminal_safety_penalty)
            for plan in eligible
        ]

        # 2. Core credal-interval Pareto dominance across the selected axes.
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
            coordinates = {
                "signal": signal_iv,
                "continuation": continuation_iv,
                "safety": (safety_val, safety_val),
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

        # 3. Optionally protect the top undominated priority from soft vetoes,
        #    then apply vetoes only when at least one non-vetoed candidate remains.
        if protect_top_priority and undominated:
            top = max(
                undominated,
                key=lambda plan: (
                    priority_map.get(plan.action_id, plan.total_value),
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
                priority_score=float(priority_map.get(plan.action_id, plan.total_value)),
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
        """Scores candidates and returns all undominated actions."""
        if not actions:
            return PlanningResult(
                candidates=(),
                pruned_action_ids=(),
                posteriors=self._posterior_summary(),
                public_history_hash=str(history_token or ""),
            )
        actor = str(actor_id or self.focal_id)
        legal_ids = tuple(str(action) for action in legal_actions) or tuple(
            action.action_id for action in actions
        )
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
            candidate_meta = dict(candidate.metadata)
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
                bonus_scale = float(candidate_meta.get("ally_signal_bonus_scale", 0.0))
                if bonus_scale > 0.0:
                    ally_bonus = bonus_scale * max(
                        0.0, max_ally_shift - raw_public_exposure
                    )
            breaches = self._commitment_breaches(candidate, actor, int(step))
            penalty = self.commitment_breach_penalty * len(breaches)
            public_exposure = effective_exposure + penalty
            override = candidate.metadata.get("signal_value")
            sig_lower: float
            sig_upper: float
            if override is not None:
                unconditional_signal = (
                    float(override) - self.exposure_weight * penalty + ally_bonus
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
            ) = self._continuation_stats(candidate)
            if branch_features:
                existing_features = candidate_meta.get("domain_features")
                merged_features = (
                    dict(existing_features)
                    if isinstance(existing_features, Mapping)
                    else {}
                )
                for key, value in branch_features.items():
                    merged_features.setdefault(key, value)
                candidate_meta["domain_features"] = merged_features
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
                    catastrophic=bool(candidate.catastrophic) or self._is_belief_catastrophic(candidate),
                    commitment_breach_ids=breaches,
                    metadata=candidate_meta,
                    continuation_lower=float(cont_lower),
                    continuation_upper=float(cont_upper),
                    unconditional_signal_lower=float(sig_lower),
                    unconditional_signal_upper=float(sig_upper),
                    expected_risk=float(expected_risk),
                    expected_confidence=float(expected_conf),
                    ally_bonus=float(ally_bonus),
                    priority_score=float(total),
                )
            )
        undominated, pruned = self._apply_shield(scored)
        return PlanningResult(
            candidates=undominated,
            pruned_action_ids=pruned,
            posteriors=self._posterior_summary(),
            public_history_hash=str(history_token or ""),
            catastrophic_action_ids=tuple(
                plan.action_id for plan in scored if plan.catastrophic
            ),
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
