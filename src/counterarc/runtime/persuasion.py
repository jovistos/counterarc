"""Intent-first credible persuasion framing with discourse-policy posture.

The framer measures how far the focal belief has drifted from the audience it
is addressing, asks ``discourse_policy.py`` for a quantitative rhetorical
posture, ranks undominated goals by that posture, and selects only the public
evidence facts the posture's information density can carry.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from canonarc.engine.config import RetrievalQuery
from canonarc.epistemics import POVSpec
from canonarc.models import (
    CommitmentRecord,
    EpisodeInput,
    EpistemicUpdate,
    SituatedIntent,
    StepDelta,
)

from counterarc.core.epistemic_ir import ActionCandidate, GoalOption
from counterarc.core.sandbox import SandboxedSlotRunner, clamp, safe_float

from .belief_tracker import HeterogeneousBeliefTracker, UtterancePreview, belief_shift
from .planner import PlanningResult, SpeculativeSignalingPlanner


@dataclass(frozen=True)
class DiscoursePosture:
    """Quantitative rhetorical posture computed by ``discourse_policy.py``."""

    plausibility_weight: float = 0.55
    goal_priority_scores: Mapping[str, float] = field(default_factory=dict)
    assertiveness: float = 0.5
    information_density: float = 0.5
    commitment_budget: int = 1
    observer_shift_penalty: float = 0.5

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "goal_priority_scores",
            {str(key): float(value) for key, value in dict(self.goal_priority_scores).items()},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "plausibility_weight": float(self.plausibility_weight),
            "goal_priority_scores": dict(self.goal_priority_scores),
            "assertiveness": float(self.assertiveness),
            "information_density": float(self.information_density),
            "commitment_budget": int(self.commitment_budget),
            "observer_shift_penalty": float(self.observer_shift_penalty),
        }


@dataclass(frozen=True)
class PersuasionBrief:
    """Prompt-ready framing plus the planning/posture facts that support it."""

    focal_goal: GoalOption | None
    ranked_goals: tuple[GoalOption, ...]
    planning: PlanningResult
    public_evidence: tuple[str, ...] = ()
    prompt_fragment: str = ""
    commitments: tuple[CommitmentRecord, ...] = ()
    discourse_posture: DiscoursePosture = field(default_factory=DiscoursePosture)
    focal_audience_divergence: float = 0.0
    max_observer_shift: float = 0.0
    goal_metrics: Mapping[str, Mapping[str, float]] = field(default_factory=dict)


class CrediblePersuasionFramer:
    """Chooses the most publicly defensible undominated goal and frames speech."""

    def __init__(
        self,
        timeline: Any,
        focal_id: str,
        planner: SpeculativeSignalingPlanner,
        tracker: HeterogeneousBeliefTracker,
        slot_runner: SandboxedSlotRunner,
        *,
        slot_errors: list[str] | None = None,
    ) -> None:
        self.timeline = timeline
        self.focal_id = str(focal_id)
        self.planner = planner
        self.tracker = tracker
        self.slot_runner = slot_runner
        self.slot_errors = slot_errors if slot_errors is not None else []

    # -- Goal selection -------------------------------------------------
    def _resolve_plausibility(
        self, goal: GoalOption, *, audience_space: str = "public"
    ) -> GoalOption:
        if not goal.evidence_entities or not goal.target_labels:
            return goal
        try:
            target_space = self.tracker.get_space(audience_space)
        except KeyError:
            target_space = self.tracker.public_space
        marginals = target_space.group_marginals(goal.target_labels)
        values = [
            float(marginals.get(entity_id, 0.0))
            for entity_id in goal.evidence_entities
        ]
        if not values:
            return goal
        return GoalOption(
            goal_id=goal.goal_id,
            description=goal.description,
            public_plausibility=sum(values) / len(values),
            focal_utility=goal.focal_utility,
            undominated=goal.undominated,
            evidence_entities=goal.evidence_entities,
            target_labels=goal.target_labels,
            implied_claims=goal.implied_claims,
            fragile_labels=goal.fragile_labels,
        )

    def _preview_goal(
        self,
        goal: GoalOption,
        *,
        audience_space: str = "public",
        plausibility_weight: float = 0.55,
        observer_penalty: float = 1.5,
        lock_in_weight: float = 0.35,
    ) -> tuple[UtterancePreview | None, dict[str, float]]:
        if not goal.implied_claims:
            plaus = float(goal.public_plausibility)
            util = float(plausibility_weight) * plaus
            return None, {
                "persuasion_utility": util,
                "expected_audience_shift": 0.0,
                "identification_delta": 0.0,
                "lock_in_cost": 0.0,
            }
        preview = self.tracker.preview_utterance(
            goal.implied_claims,
            fragile_labels=goal.fragile_labels,
            audience_space=audience_space,
        )
        lock_in_cost = 0.15 * float(len(goal.implied_claims))
        w_plaus = clamp(plausibility_weight, 0.0, 1.0)
        persuasion_utility = (
            w_plaus * float(preview.public_plausibility)
            + (1.0 - w_plaus) * float(preview.audience_alignment_delta)
            - float(observer_penalty) * float(preview.identification_delta)
            - float(lock_in_weight) * lock_in_cost
        )
        return preview, {
            "persuasion_utility": float(persuasion_utility),
            "expected_audience_shift": float(preview.audience_alignment_delta),
            "identification_delta": float(preview.identification_delta),
            "lock_in_cost": float(lock_in_cost),
        }

    def select_goal(
        self,
        options: Sequence[GoalOption],
        *,
        priority_scores: Mapping[str, float] | None = None,
        plausibility_weight: float = 0.55,
        goal_metrics: Mapping[str, Mapping[str, float]] | None = None,
        observer_shift_penalty: float = 0.5,
        lock_in_weight: float = 0.35,
    ) -> tuple[GoalOption | None, tuple[GoalOption, ...]]:
        scores = dict(priority_scores or {})
        metrics_map = dict(goal_metrics or {})
        weight = clamp(plausibility_weight, 0.0, 1.0)
        beta_obs = max(0.0, float(observer_shift_penalty) * 2.5)

        def score(goal: GoalOption) -> float:
            if goal.goal_id in scores:
                base = float(scores[goal.goal_id])
            else:
                base = (1.0 - weight) * float(goal.focal_utility) + weight * float(
                    goal.public_plausibility
                )
            m = metrics_map.get(goal.goal_id)
            if m is None or not goal.implied_claims:
                return base
            align_delta = float(m.get("expected_audience_shift", 0.0))
            id_delta = float(m.get("identification_delta", 0.0))
            lock_in = float(m.get("lock_in_cost", 0.0))
            return (
                base
                + (1.0 - weight) * align_delta
                - beta_obs * id_delta
                - float(lock_in_weight) * lock_in
            )

        ranked = sorted(
            options,
            key=lambda goal: (
                bool(goal.undominated),
                score(goal),
                float(goal.public_plausibility),
                float(goal.focal_utility),
                goal.goal_id,
            ),
            reverse=True,
        )
        for goal in ranked:
            if goal.undominated:
                return goal, tuple(ranked)
        return None, tuple(ranked)

    def goals_from_intent(
        self,
        intent: SituatedIntent | None,
        *,
        plausibility: Mapping[str, float] | None = None,
        utility: Mapping[str, float] | None = None,
    ) -> tuple[GoalOption, ...]:
        if intent is None:
            return ()
        plausibility_map = dict(plausibility or {})
        utility_map = dict(utility or {})
        options: list[GoalOption] = []
        for index, description in enumerate(intent.behavioral_goals):
            goal_id = f"goal_{index}"
            options.append(
                GoalOption(
                    goal_id=goal_id,
                    description=str(description),
                    public_plausibility=float(plausibility_map.get(goal_id, 0.5)),
                    focal_utility=float(utility_map.get(goal_id, 0.5)),
                )
            )
        return tuple(options)

    # -- Public evidence ------------------------------------------------
    def public_evidence(
        self,
        *,
        terms: Sequence[str] = (),
        limit: int = 5,
    ) -> tuple[str, ...]:
        context = self.timeline.retrieve_context(
            int(self.timeline.info().head_step) + 1,
            RetrievalQuery(
                pov=POVSpec.public(),
                top_k_episodes=64,
                top_k_voice=0,
                fallback_on_empty_mentions="all",
                skip_semantic_scoring=True,
                inclusive=True,
            ),
        )
        clean_terms = [term.strip().lower() for term in terms if term and term.strip()]
        evidence: list[str] = []
        for episode in context.episodes:
            summary = str(episode.summary)
            if clean_terms and not any(term in summary.lower() for term in clean_terms):
                continue
            evidence.append(summary)
            if len(evidence) >= max(1, int(limit)):
                break
        return tuple(evidence)

    # -- Discourse posture ---------------------------------------------
    def _audience_shift(self, audience_space: str) -> float:
        try:
            audience = self.tracker.get_space(audience_space)
        except KeyError:
            audience = self.tracker.public_space
        return belief_shift(self.tracker.focal_space.marginals(), audience.marginals())

    def _listener_breach_rate(
        self, recipients: Sequence[str] | None = None
    ) -> float:
        """Mean breach rate of the addressed listeners only.

        Bilateral ``group`` channels have explicit recipients, so a speaker's
        posture must not be influenced by unrelated seats.  Public or unknown
        audiences fall back to every non-self seat.
        """
        rates = self.tracker.breach_rates()
        listeners = (
            {str(recipient) for recipient in recipients if str(recipient)}
            if recipients
            else set(rates)
        )
        values = [
            float(rate)
            for actor, rate in rates.items()
            if actor != self.focal_id and actor in listeners
        ]
        if values:
            return max(0.0, min(1.0, sum(values) / len(values)))
        return 0.0

    def appraise_discourse(
        self,
        *,
        options: Sequence[GoalOption],
        audience_space: str = "public",
        focal_audience_divergence: float | None = None,
        speaker_id: str | None = None,
        channel_id: str = "public",
        channel_scope: str = "public",
        recipients: Sequence[str] = (),
        planning: PlanningResult | None = None,
        domain_context: Mapping[str, Any] | None = None,
        goal_metrics: Mapping[str, Mapping[str, float]] | None = None,
    ) -> tuple[DiscoursePosture, float]:
        divergence = (
            self._audience_shift(audience_space)
            if focal_audience_divergence is None
            else float(focal_audience_divergence)
        )
        entropies = self.tracker.entropies()
        focal_entropy = float(entropies.get("focal", 0.0))
        audience_entropy = float(entropies.get(audience_space, entropies.get("public", 0.0)))
        listener_recipients = (
            tuple(str(recipient) for recipient in recipients)
            if str(channel_scope) == "group"
            else ()
        )
        listener_breach_rate = self._listener_breach_rate(
            listener_recipients or None
        )
        candidate_plans = tuple(planning.candidates) if planning is not None else ()
        top_plan = (
            max(
                candidate_plans,
                key=lambda plan: (float(plan.effective_priority), plan.action_id),
            )
            if candidate_plans
            else None
        )
        top_credal_width = (
            (
                float(top_plan.unconditional_signal_upper)
                - float(top_plan.unconditional_signal_lower)
            )
            + (
                float(top_plan.continuation_upper)
                - float(top_plan.continuation_lower)
            )
            if top_plan is not None
            else 0.0
        )
        context = dict(domain_context or {})
        if not context and top_plan is not None:
            raw_features = top_plan.metadata.get("domain_features")
            if isinstance(raw_features, Mapping):
                context = dict(raw_features)
        metrics_map = dict(goal_metrics or {})
        payload = {
            "focal_audience_divergence": divergence,
            "focal_entropy": focal_entropy,
            "audience_entropy": audience_entropy,
            "listener_breach_rate": listener_breach_rate,
            "speaker_id": str(speaker_id or self.focal_id),
            "channel_id": str(channel_id),
            "channel_scope": str(channel_scope),
            "recipients": list(listener_recipients),
            "listener_reliability": 1.0 - listener_breach_rate,
            "undominated_action_count": len(candidate_plans),
            "top_action_credal_width": float(top_credal_width),
            "domain_context": context,
            "goals": [
                {
                    "goal_id": goal.goal_id,
                    "undominated": bool(goal.undominated),
                    "focal_utility": float(goal.focal_utility),
                    "public_plausibility": float(goal.public_plausibility),
                    "persuasion_utility": float(
                        metrics_map.get(goal.goal_id, {}).get(
                            "persuasion_utility", goal.public_plausibility
                        )
                    ),
                    "expected_audience_shift": float(
                        metrics_map.get(goal.goal_id, {}).get(
                            "expected_audience_shift", 0.0
                        )
                    ),
                    "identification_delta": float(
                        metrics_map.get(goal.goal_id, {}).get(
                            "identification_delta", 0.0
                        )
                    ),
                }
                for goal in options
            ],
        }
        defaults = self._default_posture(
            options, divergence=divergence, focal_entropy=focal_entropy
        )
        try:
            raw = self.slot_runner.call(
                "discourse_policy.py", "appraise_discourse", payload
            )
        except Exception as exc:  # noqa: BLE001 - slot failure must never crash a match
            self.slot_errors.append(f"discourse_policy.py: {type(exc).__name__}: {exc}")
            return defaults, divergence
        if not isinstance(raw, Mapping):
            self.slot_errors.append("discourse_policy.py: returned non-dict")
            return defaults, divergence

        scores: dict[str, float] = {}
        raw_scores = raw.get("goal_priority_scores")
        if isinstance(raw_scores, Mapping):
            for key, value in raw_scores.items():
                score = float(safe_float(value, 0.0))
                scores[str(key)] = score
        posture = DiscoursePosture(
            plausibility_weight=clamp(
                safe_float(raw.get("plausibility_weight", 0.55), 0.55), 0.0, 1.0
            ),
            goal_priority_scores=scores,
            assertiveness=clamp(
                safe_float(raw.get("assertiveness", 0.5), 0.5), 0.0, 1.0
            ),
            information_density=clamp(
                safe_float(raw.get("information_density", 0.5), 0.5), 0.0, 1.0
            ),
            commitment_budget=int(
                round(clamp(safe_float(raw.get("commitment_budget", 1), 1.0), 0.0, 4.0))
            ),
            observer_shift_penalty=clamp(
                safe_float(raw.get("observer_shift_penalty", 0.5), 0.5), 0.0, 2.0
            ),
        )
        return posture, divergence

    def _default_posture(
        self,
        options: Sequence[GoalOption],
        *,
        divergence: float,
        focal_entropy: float,
    ) -> DiscoursePosture:
        weight = clamp(
            0.55 + 0.25 * divergence + 0.15 * 0.0 - 0.15 * (1.0 - focal_entropy),
            0.0,
            1.0,
        )
        scores = {
            goal.goal_id: (1.0 - weight) * float(goal.focal_utility)
            + weight * float(goal.public_plausibility)
            for goal in options
            if goal.undominated
        }
        return DiscoursePosture(
            plausibility_weight=weight,
            goal_priority_scores=scores,
            assertiveness=clamp(0.70 - 0.35 * divergence - 0.25 * focal_entropy, 0.0, 1.0),
            information_density=clamp(0.65 - 0.30 * divergence, 0.0, 1.0),
            commitment_budget=int(
                round(clamp(2.0 - divergence - 0.8 * focal_entropy, 0.0, 4.0))
            ),
            observer_shift_penalty=clamp(0.40 + 0.80 * divergence, 0.0, 2.0),
        )

    # -- Commitments ----------------------------------------------------
    def record_commitments(
        self,
        step: int,
        commitments: Sequence[CommitmentRecord],
        *,
        summary: str = "Commitments emitted.",
    ) -> tuple[CommitmentRecord, ...]:
        clean = tuple(commitments)
        if not clean:
            return ()
        digest = hashlib.sha1(f"{step}:{self.focal_id}:{summary}".encode()).hexdigest()
        episode_id = f"ep_commit_{digest[:12]}"
        payload = [record.model_dump() for record in clean]
        self.timeline.commit_step(
            int(step),
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id=episode_id,
                        predicate="commitment",
                        summary=summary,
                        participants={self.focal_id: "actor"},
                        witnesses=[self.focal_id],
                        metadata={"commitments": payload},
                    )
                ],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="public",
                        target_type="episode",
                        target_key=episode_id,
                        source="testimony",
                        believed_payload={
                            "summary": summary,
                            "commitments": payload,
                        },
                    )
                ],
            ),
        )
        return clean

    # -- Framing --------------------------------------------------------
    def frame(
        self,
        *,
        step: int,
        candidates: Sequence[ActionCandidate],
        options: Sequence[GoalOption] | None = None,
        intent: SituatedIntent | None = None,
        prepared_turn: Any | None = None,
        evidence_terms: Sequence[str] = (),
        planning: PlanningResult | None = None,
        history_token: str | None = None,
        commitments: Sequence[CommitmentRecord] = (),
        record_commitments: bool = False,
        audience_space: str = "public",
        channel_id: str = "public",
        channel_scope: str = "public",
        recipients: Sequence[str] = (),
        domain_context: Mapping[str, Any] | None = None,
        discourse_mode: str = "persuasion",
    ) -> PersuasionBrief:
        """Scores actions and builds a public-evidence-first prompt fragment."""
        if options is None:
            options = self.goals_from_intent(intent)
        resolved_options = tuple(
            self._resolve_plausibility(goal, audience_space=audience_space)
            for goal in options
        )
        goal_previews: dict[str, UtterancePreview | None] = {}
        goal_metrics: dict[str, dict[str, float]] = {}
        for goal in resolved_options:
            preview, metrics = self._preview_goal(
                goal, audience_space=audience_space
            )
            goal_previews[goal.goal_id] = preview
            goal_metrics[goal.goal_id] = metrics
        if planning is None:
            planning = self.planner.evaluate(
                candidates,
                step=step,
                actor_id=self.focal_id,
                history_token=history_token,
            )
        posture, divergence = self.appraise_discourse(
            options=resolved_options,
            audience_space=audience_space,
            speaker_id=self.focal_id,
            channel_id=channel_id,
            channel_scope=channel_scope,
            recipients=recipients,
            planning=planning,
            domain_context=domain_context,
            goal_metrics=goal_metrics,
        )
        focal_goal, ranked = self.select_goal(
            resolved_options,
            priority_scores=posture.goal_priority_scores,
            plausibility_weight=posture.plausibility_weight,
            goal_metrics=goal_metrics,
            observer_shift_penalty=posture.observer_shift_penalty,
        )
        top_k = max(1, min(8, 1 + int(round(7.0 * posture.information_density))))
        evidence = self.public_evidence(terms=evidence_terms, limit=top_k)
        max_observer_shift = max(
            (
                float(plan.public_exposure)
                for plan in planning.candidates
            ),
            default=0.0,
        )
        lines = ["Credible persuasion brief:"]
        mode = str(discourse_mode or "persuasion").strip().lower()
        if mode == "signaling":
            lines.append(
                "Channel mode: compact asymmetric signaling — align your signal with "
                "authorized allies using private_plan, avoid cross-round correlation "
                "for unauthorized observers, and output ONLY the required concise signal "
                "in 'speech' (do NOT prepend public-history recaps)."
            )
        elif mode == "negotiation":
            lines.append(
                "Channel mode: bilateral/summit negotiation — evaluate private utility "
                "in private_plan and use verifiable public/channel facts as leverage in 'speech'."
            )
        if focal_goal is not None:
            win_metrics = goal_metrics.get(focal_goal.goal_id, {})
            win_id_delta = float(win_metrics.get("identification_delta", 0.0))
            skipped_high_exposure = any(
                goal.goal_id != focal_goal.goal_id
                and float(goal_metrics.get(goal.goal_id, {}).get("identification_delta", 0.0))
                > win_id_delta + 0.015
                for goal in resolved_options
            )
            lines.append(
                f"Focal goal: {focal_goal.description} "
                f"(public plausibility {focal_goal.public_plausibility:.2f}, "
                f"focal utility {focal_goal.focal_utility:.2f})."
            )
            if win_id_delta < -0.005:
                lines.append(
                    "Posture note: taking a confident, publicly grounded stance here shifts "
                    "scrutiny favorably."
                )
            elif skipped_high_exposure:
                lines.append(
                    "Posture note: avoid early unsupported accusations or vouches that "
                    "expose private information; keep remarks grounded in shared public evidence."
                )
            elif win_id_delta > 0.015:
                lines.append(
                    "Posture note: state claims cautiously and tie them strictly to "
                    "publicly observed outcomes to limit unnecessary exposure."
                )
        else:
            lines.append("No undominated focal goal is available; prefer a cautious statement.")
        lines.append(
            "Discourse posture: "
            f"assertiveness={posture.assertiveness:.2f}, "
            f"information_density={posture.information_density:.2f}, "
            f"commitment_budget={posture.commitment_budget}, "
            f"plausibility_weight={posture.plausibility_weight:.2f}, "
            f"observer_shift_penalty={posture.observer_shift_penalty:.2f}."
        )
        lines.append(
            "Emit at most "
            f"{posture.commitment_budget} explicit commitment(s); prefer concrete public evidence."
        )
        lines.append(
            "Undominated actions: "
            + (", ".join(plan.action_id for plan in planning.candidates) or "(none)")
            + "."
        )
        if mode == "signaling":
            if evidence:
                lines.append(
                    "Public observer record (avoid echoing patterns unauthorized observers can cluster):"
                )
                lines.extend(f"- {line}" for line in evidence)
            else:
                lines.append("Public observer record: (empty — Round 1 clean slate).")
        elif mode == "negotiation":
            if evidence:
                lines.append("Verifiable public/channel facts (leverage):")
                lines.extend(f"- {line}" for line in evidence)
            else:
                lines.append(
                    "No matching public/channel facts were found; keep proposals verifiable and grounded."
                )
        elif evidence:
            lines.append("Argue from these public facts only:")
            lines.extend(f"- {line}" for line in evidence)
        else:
            lines.append("No matching public evidence was found; do not infer from private facts.")
        if prepared_turn is not None:
            digest = prepared_turn.digest
            focal = digest.focal_entity_id
            if focal:
                lines.append(f"Speaker perspective: {focal}.")
        if commitments:
            lines.append(
                f"Recorded commitments: {len(commitments)} "
                "(keep affirmative and negative commitments continuous)."
            )
        brief = PersuasionBrief(
            focal_goal=focal_goal,
            ranked_goals=ranked,
            planning=planning,
            public_evidence=evidence,
            prompt_fragment="\n".join(lines),
            commitments=tuple(commitments),
            discourse_posture=posture,
            focal_audience_divergence=float(divergence),
            max_observer_shift=float(max_observer_shift),
            goal_metrics=goal_metrics,
        )
        if record_commitments and commitments:
            self.record_commitments(
                step,
                commitments,
                summary=(
                    "Commitments for goal "
                    f"{focal_goal.goal_id if focal_goal is not None else 'unavailable'}."
                ),
            )
        return brief


__all__ = [
    "CrediblePersuasionFramer",
    "DiscoursePosture",
    "GoalOption",
    "PersuasionBrief",
]
