"""Intent-first credible persuasion framing and commitment recording."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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

from counterarc.core.types import ActionCandidate

from .belief_tracker import HeterogeneousBeliefTracker
from .speculative_planner import PlanningResult, SpeculativeSignalingPlanner


@dataclass(frozen=True)
class GoalOption:
    """One candidate focal goal with private utility and public plausibility."""

    goal_id: str
    description: str
    public_plausibility: float
    focal_utility: float = 0.0
    undominated: bool = True
    evidence_entities: tuple[str, ...] = ()
    target_labels: tuple[str, ...] = ()


@dataclass(frozen=True)
class PersuasionBrief:
    """Prompt-ready framing plus the planner result that supports it."""

    focal_goal: GoalOption | None
    ranked_goals: tuple[GoalOption, ...]
    planning: PlanningResult
    public_evidence: tuple[str, ...] = ()
    prompt_fragment: str = ""
    commitments: tuple[CommitmentRecord, ...] = ()


class CrediblePersuasionFramer:
    """Chooses the most publicly defensible undominated goal and frames speech."""

    def __init__(
        self,
        timeline: Any,
        focal_id: str,
        planner: SpeculativeSignalingPlanner,
        tracker: HeterogeneousBeliefTracker,
    ) -> None:
        self.timeline = timeline
        self.focal_id = str(focal_id)
        self.planner = planner
        self.tracker = tracker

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
        )

    def select_goal(
        self, options: Sequence[GoalOption]
    ) -> tuple[GoalOption | None, tuple[GoalOption, ...]]:
        ranked = sorted(
            options,
            key=lambda goal: (
                bool(goal.undominated),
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
            summary = str(getattr(episode, "summary", ""))
            if clean_terms and not any(term in summary.lower() for term in clean_terms):
                continue
            evidence.append(summary)
            if len(evidence) >= int(limit):
                break
        return tuple(evidence)

    # -- Commitments ----------------------------------------------------
    def record_commitments(
        self,
        step: int,
        commitments: Sequence[CommitmentRecord],
        *,
        summary: str = "Public commitments emitted.",
    ) -> tuple[CommitmentRecord, ...]:
        clean = tuple(commitments)
        if not clean:
            return ()
        digest = hashlib.sha1(
            f"{step}:{self.focal_id}:{summary}".encode()
        ).hexdigest()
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
        history_token: str | None = None,
        commitments: Sequence[CommitmentRecord] = (),
        record_commitments: bool = False,
        audience_space: str = "public",
    ) -> PersuasionBrief:
        """Scores actions and builds a public-evidence-first prompt fragment."""
        if options is None:
            options = self.goals_from_intent(intent)
        resolved_options = tuple(
            self._resolve_plausibility(goal, audience_space=audience_space)
            for goal in options
        )
        focal_goal, ranked = self.select_goal(resolved_options)
        planning = self.planner.evaluate(
            candidates,
            step=step,
            actor_id=self.focal_id,
            history_token=history_token,
        )
        evidence = self.public_evidence(terms=evidence_terms)
        lines = ["Credible persuasion brief:"]
        if focal_goal is not None:
            lines.append(
                f"Focal goal: {focal_goal.description} "
                f"(public plausibility {focal_goal.public_plausibility:.2f}, "
                f"focal utility {focal_goal.focal_utility:.2f})."
            )
        else:
            lines.append("No undominated focal goal is available; prefer a cautious statement.")
        lines.append(
            "Undominated actions: "
            + (", ".join(plan.action_id for plan in planning.candidates) or "(none)")
            + "."
        )
        if evidence:
            lines.append("Argue from these public facts only:")
            lines.extend(f"- {line}" for line in evidence)
        else:
            lines.append("No matching public evidence was found; do not infer from private facts.")
        if prepared_turn is not None:
            digest = getattr(prepared_turn, "digest", None)
            focal = getattr(digest, "focal_entity_id", None)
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
        )
        if record_commitments and commitments:
            self.record_commitments(
                step,
                commitments,
                summary=(
                    "Public commitments for goal "
                    f"{focal_goal.goal_id if focal_goal is not None else 'unavailable'}."
                ),
            )
        return brief


__all__ = [
    "CrediblePersuasionFramer",
    "GoalOption",
    "PersuasionBrief",
]
