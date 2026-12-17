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

    def shield_candidate(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "total_value": self.total_value,
            "unconditional_signal": self.unconditional_signal,
            "continuation_value": self.continuation_value,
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

    def _continuation_value(self, candidate: ActionCandidate) -> float:
        if candidate.terminal:
            return 0.0
        branches = self._branch_weights(candidate)
        if not branches:
            return 0.0
        total = 0.0
        for branch, weight in branches:
            terminal = bool(branch.get("terminal", candidate.terminal))
            if terminal:
                continue
            leaf = dict(branch.get("leaf") or {})
            leaf.setdefault("terminal", False)
            value = self.slot_runner.call(
                "rollout_scorer.py",
                "score_leaf_state",
                {
                    "leaf": leaf,
                    "branch": branch,
                    "action": candidate.action_id,
                    "focal_id": self.focal_id,
                },
                timeout_s=self.rollout_timeout_s,
            )
            total += float(weight) * float(value)
        return float(total)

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
            public_exposure = self.tracker.public_shift(observation)
            breaches = self._commitment_breaches(candidate, actor, int(step))
            penalty = self.commitment_breach_penalty * len(breaches)
            public_exposure += penalty
            override = candidate.metadata.get("signal_value")
            if override is not None:
                unconditional_signal = float(override) - self.exposure_weight * penalty
            else:
                unconditional_signal = -self.exposure_weight * public_exposure
            continuation = self._continuation_value(candidate)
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
                    catastrophic=bool(candidate.catastrophic),
                    commitment_breach_ids=breaches,
                    metadata=dict(candidate.metadata),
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
