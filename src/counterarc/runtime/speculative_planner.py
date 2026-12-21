"""Speculative two-step signaling appraisal and dominance shielding.

Each legal action is scored by two explicit components:

1. Unconditional public belief shift, always given full weight. The action is
   also simulated on ``timeline.speculate()`` to confirm that its public trace
   can be represented without touching the real timeline.
2. Outcome-branched continuation. Branch probabilities are weighted by online
   per-actor approval propensities and leaf states are scored by the sandboxed
   ``rollout_scorer.py`` slot. Terminal transitions have zero continuation.

The sandboxed ``dominance_shield.py`` slot prunes only strictly or
catastrophically dominated actions. Every undominated candidate is returned to
the reasoning model with the calibration summary.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from canonarc.engine.config import RetrievalQuery
from canonarc.epistemics import POVSpec
from canonarc.models import CommitmentRecord, EpisodeInput, EpistemicUpdate, StepDelta
from canonarc.tom import find_intervening_episode_ids

from counterarc.core.sandbox import SandboxedSlotRunner
from counterarc.core.types import ActionCandidate

from .belief_tracker import ActionObservation, HeterogeneousBeliefTracker


@dataclass(frozen=True)
class PlannedAction:
    """Scored action with its two signaling components preserved."""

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
    continuation_lower: float | None = None
    continuation_upper: float | None = None
    unconditional_signal_lower: float | None = None
    unconditional_signal_upper: float | None = None

    def shield_candidate(self) -> dict[str, Any]:
        lower = (
            self.continuation_value
            if self.continuation_lower is None
            else float(self.continuation_lower)
        )
        upper = (
            self.continuation_value
            if self.continuation_upper is None
            else float(self.continuation_upper)
        )
        sig_lower = (
            self.unconditional_signal
            if self.unconditional_signal_lower is None
            else float(self.unconditional_signal_lower)
        )
        sig_upper = (
            self.unconditional_signal
            if self.unconditional_signal_upper is None
            else float(self.unconditional_signal_upper)
        )
        return {
            "action_id": self.action_id,
            "total_value": self.total_value,
            "total_value_lower": sig_lower + lower,
            "total_value_upper": sig_upper + upper,
            "unconditional_signal": self.unconditional_signal,
            "unconditional_signal_lower": sig_lower,
            "unconditional_signal_upper": sig_upper,
            "continuation_value": self.continuation_value,
            "continuation_value_lower": lower,
            "continuation_value_upper": upper,
            "terminal_risk": -1.0 if self.terminal_transition else 0.0,
            "terminal_transition": self.terminal_transition,
            "catastrophic": self.catastrophic,
        }


@dataclass(frozen=True)
class PlanningResult:
    """Scored candidates, the pruned ids, and posterior calibration."""

    candidates: tuple[PlannedAction, ...]
    pruned_action_ids: tuple[str, ...]
    posteriors: Mapping[str, Mapping[str, Any]]
    public_history_hash: str = ""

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
            context={
                **dict(candidate.metadata.get("context") or {}),
                "summary": summary,
                "candidate_metadata": dict(candidate.metadata),
            },
            public=True,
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

    def _score_leaf(
        self,
        leaf: Mapping[str, Any],
        branch: Mapping[str, Any],
        action_id: str,
    ) -> float:
        payload_leaf = dict(leaf)
        payload_leaf.setdefault("terminal", False)
        value = self.slot_runner.call(
            "rollout_scorer.py",
            "score_leaf_state",
            {
                "leaf": payload_leaf,
                "branch": branch,
                "action": action_id,
                "focal_id": self.focal_id,
            },
            timeout_s=self.rollout_timeout_s,
        )
        return float(value)

    def _continuation_bounds(
        self, candidate: ActionCandidate
    ) -> tuple[float, float, float]:
        if candidate.terminal:
            return 0.0, 0.0, 0.0
        branches = self._branch_weights(candidate)
        if not branches:
            return 0.0, 0.0, 0.0
        total = 0.0
        lower_total = 0.0
        upper_total = 0.0
        for branch, weight in branches:
            terminal = bool(branch.get("terminal", candidate.terminal))
            if terminal:
                continue
            expected_leaf, worst_leaf, best_leaf = self._resolve_belief_leaf_bounds(
                branch
            )
            val_exp = self._score_leaf(expected_leaf, branch, candidate.action_id)
            if worst_leaf == expected_leaf and best_leaf == expected_leaf:
                val_low = val_high = val_exp
            else:
                val_worst = self._score_leaf(worst_leaf, branch, candidate.action_id)
                val_best = self._score_leaf(best_leaf, branch, candidate.action_id)
                lo = min(val_worst, val_best, val_exp)
                hi = max(val_worst, val_best, val_exp)
                val_low = 0.25 * val_exp + 0.75 * lo
                val_high = 0.25 * val_exp + 0.75 * hi
            w = float(weight)
            total += w * val_exp
            lower_total += w * val_low
            upper_total += w * val_high
        return float(total), float(lower_total), float(upper_total)

    def _continuation_value(self, candidate: ActionCandidate) -> float:
        total, _, _ = self._continuation_bounds(candidate)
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

    def _apply_shield(self, plans: Sequence[PlannedAction]) -> tuple[set[str], tuple[str, ...]]:
        payload = {
            "actions": [plan.shield_candidate() for plan in plans],
            "objectives": [
                "unconditional_signal",
                "continuation_value",
                "terminal_risk",
            ],
            "focal_id": self.focal_id,
        }
        raw = self.slot_runner.call(
            "dominance_shield.py",
            "filter_dominated_actions",
            payload,
        )
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            raise ValueError("dominance_shield.py must return a sequence of action ids")
        kept = {str(action_id) for action_id in raw}
        known = {plan.action_id for plan in plans}
        kept &= known
        if not kept:
            kept = {plan.action_id for plan in plans if not plan.catastrophic}
        if not kept:
            kept = set(known)
        pruned = tuple(
            plan.action_id for plan in plans if plan.action_id not in kept
        )
        return kept, pruned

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
            sig_lower: float | None = None
            sig_upper: float | None = None
            if override is not None:
                unconditional_signal = (
                    float(override) - self.exposure_weight * penalty + ally_bonus
                )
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
            continuation, cont_lower, cont_upper = self._continuation_bounds(candidate)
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
                    unconditional_signal_lower=None if sig_lower is None else float(sig_lower),
                    unconditional_signal_upper=None if sig_upper is None else float(sig_upper),
                )
            )
        kept, pruned = self._apply_shield(scored)
        undominated = tuple(plan for plan in scored if plan.action_id in kept)
        return PlanningResult(
            candidates=undominated,
            pruned_action_ids=pruned,
            posteriors=self._posterior_summary(),
            public_history_hash=str(history_token or ""),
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
