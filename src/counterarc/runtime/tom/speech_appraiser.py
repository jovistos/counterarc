"""Zero-LLM hypothetical speech appraisal and canonical identification risk.

Provides:
- :func:`identification_risk`: canonical normalized observer identification risk
  preventing multi-seat saturation while matching singleton inner products.
- :func:`preview_utterance`: zero-LLM hypothetical ``RelationalClaimOp`` preview.
- :func:`appraise_speech_ops`: zero-LLM hypothetical appraisal of candidate speech
  epistemic ops across ally and adversary observer belief spaces.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Collection, Mapping, MutableMapping, Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from canonarc.tom import ConstraintSpace
from pydantic import BaseModel, ConfigDict

from counterarc.core.channels import ObservationScope
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ActionLikelihoodOp,
    BeliefUpdateOp,
    ObservationEvent,
    RelationalClaimOp,
)
from counterarc.core.sandbox import clamp

from .space_backend import belief_shift

if TYPE_CHECKING:
    from .tracker import HeterogeneousBeliefTracker


class UtterancePreview(BaseModel):
    """Zero-LLM hypothetical belief outcome of emitting RelationalClaimOps."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    audience_shift: float
    audience_alignment_delta: float
    public_plausibility: float
    identification_before: float
    identification_after: float
    identification_delta: float
    space_id: str = "public"


class SpeechEpistemicAppraisal(BaseModel):
    """Zero-LLM hypothetical appraisal of candidate speech BeliefUpdateOps."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ally_alignment: float = 0.0
    adversary_exposure: float = 0.0
    public_shift: float = 0.0
    identification_delta: float = 0.0


def identification_risk(
    focal_space: ConstraintSpace,
    observer_spaces: Sequence[ConstraintSpace],
    fragile_labels: Collection[str],
) -> float:
    """Canonical normalized observer identification risk in ``[0.0, 1.0]``.

    Computes ``max_{s in observer_spaces} (sum_e P_focal(e in L) * P_s(e in L))
    / max(1.0, sum_e P_focal(e in L))``. For singleton fragile roles this equals
    the exact unnormalized inner product; for multi-seat label sets it prevents
    saturation at ``1.0``.
    """
    labels = tuple(str(lbl) for lbl in fragile_labels if str(lbl))
    if not labels or not observer_spaces:
        return 0.0
    focal_probs = focal_space.group_marginals(labels)
    denom = max(1.0, sum(max(0.0, float(v)) for v in focal_probs.values()))
    worst = 0.0
    for obs_space in observer_spaces:
        obs_probs = obs_space.group_marginals(labels)
        risk = (
            sum(
                max(0.0, float(focal_probs.get(entity, 0.0)))
                * max(0.0, float(obs_probs.get(entity, 0.0)))
                for entity in focal_space.entities
            )
            / denom
        )
        if risk > worst:
            worst = risk
    return clamp(worst, 0.0, 1.0)


def preview_utterance(
    tracker: HeterogeneousBeliefTracker,
    claims: Sequence[RelationalClaimOp],
    *,
    fragile_labels: Sequence[str] = (),
    audience_space: str = "public",
) -> UtterancePreview:
    """Zero-LLM hypothetical preview of emitting ``claims`` on a forked tracker."""
    forked = tracker.fork()
    aud_key = str(audience_space)
    try:
        forked.get_space(aud_key)
    except KeyError:
        aud_key = "public"
    adv_ids = forked.group_space_ids(role="adversary_observer")
    observer_ids = adv_ids if adv_ids else ("public",)
    observer_spaces_before = [forked.get_space(sid) for sid in observer_ids]
    before_aud_space = forked.get_space(aud_key)
    before_aud = before_aud_space.marginals()
    id_before = identification_risk(
        forked.focal_space, observer_spaces_before, fragile_labels
    )

    pre_target_probs: list[tuple[RelationalClaimOp, float]] = []
    plaus_values: list[float] = []
    for claim in claims:
        try:
            if claim.target_id in before_aud_space.entities and any(
                lbl in before_aud_space.labels for lbl in claim.target_labels
            ):
                pre_prob = float(
                    before_aud_space.prob_subset_count(
                        (claim.target_id,), claim.target_labels, min_count=1
                    )
                )
                pre_target_probs.append((claim, pre_prob))
        except (KeyError, ValueError):
            pass
        try:
            if claim.target_id in forked.public_space.entities and any(
                lbl in forked.public_space.labels for lbl in claim.target_labels
            ):
                plaus_values.append(
                    float(
                        forked.public_space.prob_subset_count(
                            (claim.target_id,), claim.target_labels, min_count=1
                        )
                    )
                )
        except (KeyError, ValueError):
            pass

    for claim in claims:
        forked.apply_relational_claim(
            claim,
            event_scope=claim.scope,
            event_group=claim.group_members,
            is_preview=True,
        )

    after_aud_space = forked.get_space(aud_key)
    after_aud = after_aud_space.marginals()
    target_deltas: list[float] = []
    for claim, pre_prob in pre_target_probs:
        try:
            post_prob = float(
                after_aud_space.prob_subset_count(
                    (claim.target_id,), claim.target_labels, min_count=1
                )
            )
            target_deltas.append(post_prob - pre_prob)
        except (KeyError, ValueError):
            continue
    target_shift = (
        sum(target_deltas) / float(len(target_deltas)) if target_deltas else 0.0
    )
    observer_spaces_after = [forked.get_space(sid) for sid in observer_ids]
    id_after = identification_risk(
        forked.focal_space, observer_spaces_after, fragile_labels
    )
    pub_plaus = sum(plaus_values) / float(len(plaus_values)) if plaus_values else 1.0
    return UtterancePreview(
        audience_shift=float(belief_shift(before_aud, after_aud)),
        audience_alignment_delta=float(target_shift),
        public_plausibility=clamp(pub_plaus, 0.0, 1.0),
        identification_before=float(id_before),
        identification_after=float(id_after),
        identification_delta=float(id_after - id_before),
        space_id=observer_ids[0],
    )


def appraise_speech_ops(
    tracker: HeterogeneousBeliefTracker,
    ops: Sequence[BeliefUpdateOp],
    *,
    audience_space: str = "public",
    fragile_labels: Sequence[str] = (),
) -> SpeechEpistemicAppraisal:
    """Zero-LLM hypothetical appraisal of candidate speech ops on a forked tracker."""
    if not ops:
        return SpeechEpistemicAppraisal()

    action_ops = [op for op in ops if isinstance(op, ActionLikelihoodOp)]
    claim_ops = [op for op in ops if isinstance(op, RelationalClaimOp)]
    if not action_ops and not claim_ops:
        return SpeechEpistemicAppraisal()

    forked = tracker.fork()
    ally_ids = forked.group_space_ids(role="ally_audience")
    adv_ids = forked.group_space_ids(role="adversary_observer")

    ally_shift_samples: list[float] = []
    adv_exposure_total = 0.0
    pub_shift_total = 0.0
    for op in action_ops:
        is_public = op.scope == "public"
        step_pub_shift = 0.0
        if is_public:
            step_pub_shift = float(forked.public_shift(op))
            pub_shift_total += step_pub_shift
        step_ally_shifts = [
            float(forked.space_shift(space_id, op))
            for space_id in ally_ids
            if forked.space_receives(space_id, op.scope, op.group_members)
        ]
        if step_ally_shifts:
            ally_shift = sum(step_ally_shifts) / float(len(step_ally_shifts))
            if is_public:
                diff = ally_shift - step_pub_shift
                ally_shift = diff if diff > 1e-12 else 0.0
            ally_shift_samples.append(ally_shift)
        step_adv_exposures = [
            float(forked.space_exposure_shift(space_id, op))
            for space_id in adv_ids
            if forked.space_receives(space_id, op.scope, op.group_members)
        ]
        if step_adv_exposures:
            adv_exposure_total += max(step_adv_exposures)
        elif is_public:
            adv_exposure_total += float(forked.self_exposure_shift(op))
        forked.observe(op)

    claim_alignment = 0.0
    id_delta = 0.0
    if claim_ops:
        preview = preview_utterance(
            forked,
            claim_ops,
            fragile_labels=fragile_labels,
            audience_space=audience_space,
        )
        claim_alignment = float(preview.audience_alignment_delta)
        id_delta = float(preview.identification_delta)

    ally_total = (
        (sum(ally_shift_samples) / float(len(ally_shift_samples)))
        if ally_shift_samples
        else 0.0
    ) + claim_alignment
    adv_total = adv_exposure_total + max(0.0, id_delta)
    return SpeechEpistemicAppraisal(
        ally_alignment=float(ally_total),
        adversary_exposure=float(adv_total),
        public_shift=float(pub_shift_total),
        identification_delta=float(id_delta),
    )


@runtime_checkable
class ForkableListener(Protocol):
    """Minimal structural interface for a forkable listener agent."""

    @property
    def belief_tracker(self) -> HeterogeneousBeliefTracker | None: ...

    @property
    def planner(self) -> Any | None: ...

    def fork(self) -> ForkableListener: ...

    def observe(self, events: Sequence[ObservationEvent]) -> None: ...


def _listener_observes(
    seat_id: str,
    *,
    speaker_id: str,
    scope: ObservationScope,
    group_members: Collection[str],
) -> bool:
    if seat_id == speaker_id:
        return False
    if scope == "public":
        return True
    if scope in {"group", "chain"}:
        return seat_id in group_members
    return False


def _filter_ops_for_listener(
    ops: Sequence[BeliefUpdateOp],
    *,
    listener_id: str,
    event_scope: ObservationScope,
    event_group: Sequence[str],
) -> tuple[BeliefUpdateOp, ...]:
    """Filters ``ops`` to those visible to ``listener_id`` (preventing mixed-scope leaks)."""
    visible: list[BeliefUpdateOp] = []
    for op in ops:
        if isinstance(op, (ActionLikelihoodOp, RelationalClaimOp)):
            clamped = op.clamped_to_envelope(event_scope, event_group)
            if clamped.scope == "public":
                visible.append(clamped)
            elif clamped.scope == "group" and listener_id in clamped.group_members:
                visible.append(clamped)
        else:
            visible.append(op)
    return tuple(visible)


class _PlannedActionLike(Protocol):
    """Minimal typed projection of a planned action candidate."""

    action_id: str
    catastrophic: bool

    @property
    def effective_priority(self) -> float: ...


class _PlanningResultLike(Protocol):
    """Minimal typed projection of a planner evaluation result."""

    candidates: Sequence[_PlannedActionLike]
    all_candidates: Sequence[_PlannedActionLike]


def _priority_mass(
    planning: _PlanningResultLike,
    target_action_ids: Collection[str],
    *,
    temperature: float = 1.0,
) -> float:
    """Computes softmax priority mass placed on ``target_action_ids``."""
    targets = {str(aid) for aid in target_action_ids if str(aid)}
    if not targets:
        return 0.0
    plans = tuple(planning.all_candidates or planning.candidates)
    if not plans:
        return 0.0
    viable = [plan for plan in plans if not bool(plan.catastrophic)]
    pool = viable if viable else list(plans)
    tau = max(1e-6, float(temperature))
    scores = [float(plan.effective_priority) / tau for plan in pool]
    max_score = max(scores)
    weights = [math.exp(max(-60.0, score - max_score)) for score in scores]
    total = sum(weights)
    if total <= 0.0:
        return 0.0
    return (
        sum(
            weight
            for plan, weight in zip(pool, weights, strict=True)
            if str(plan.action_id) in targets
        )
        / total
    )


def appraise_utterance_with_forked_listeners(
    speaker_tracker: HeterogeneousBeliefTracker | None,
    listeners: Mapping[str, ForkableListener],
    *,
    speaker_id: str,
    draft_text: str,
    step: int,
    channel_id: str = "public",
    scope: ObservationScope = "public",
    group_members: Sequence[str] = (),
    epistemic_ops: Sequence[BeliefUpdateOp] = (),
    ally_ids: Collection[str] = (),
    adversary_ids: Collection[str] = (),
    fragile_labels: Sequence[str] = (),
    audience_space: str = "public",
    listener_next_actions: Mapping[str, Sequence[ActionCandidate]] | None = None,
    ally_preferred_actions: Mapping[str, Collection[str]] | None = None,
    adversary_feared_actions: Mapping[str, Collection[str]] | None = None,
    pre_planning_cache: MutableMapping[str, Any] | None = None,
) -> SpeechEpistemicAppraisal:
    """Zero-LLM speech appraisal via forked listener observation and frontier rollout."""
    base = (
        appraise_speech_ops(
            speaker_tracker,
            epistemic_ops,
            audience_space=audience_space,
            fragile_labels=fragile_labels,
        )
        if speaker_tracker is not None and epistemic_ops
        else SpeechEpistemicAppraisal()
    )

    clean_speaker = str(speaker_id)
    clean_group = tuple(str(member) for member in group_members if str(member))
    group_set = frozenset(clean_group)
    ally_set = {str(seat) for seat in ally_ids if str(seat)}
    adv_set = {str(seat) for seat in adversary_ids if str(seat)}
    next_actions_map = listener_next_actions or {}
    ally_pref_map = ally_preferred_actions or {}
    adv_fear_map = adversary_feared_actions or {}

    digest = hashlib.sha1(
        f"{int(step)}:{clean_speaker}:{channel_id}:{scope}:{draft_text}".encode()
    ).hexdigest()[:12]

    ally_action_deltas: list[float] = []
    adv_action_deltas: list[float] = []
    adv_id_deltas: list[float] = []

    for raw_lid, listener in listeners.items():
        lid = str(raw_lid)
        if not _listener_observes(
            lid,
            speaker_id=clean_speaker,
            scope=scope,
            group_members=group_set,
        ):
            continue

        listener_ops = _filter_ops_for_listener(
            epistemic_ops,
            listener_id=lid,
            event_scope=scope,
            event_group=clean_group,
        )
        listener_event = ObservationEvent(
            event_id=f"sim_speech_{int(step)}_{clean_speaker}_{digest}",
            step=int(step),
            kind="group_speech" if scope == "group" else "public_speech",
            actor_id=clean_speaker,
            summary=str(draft_text),
            scope=scope,
            group_members=clean_group if scope == "group" else (),
            chain=clean_group if scope == "chain" else (),
            channel_id=str(channel_id),
            utterance_text=str(draft_text),
            epistemic_ops=listener_ops,
            metadata={"utterance_text": str(draft_text), "simulated_appraisal": True},
        )

        next_actions = next_actions_map.get(lid)
        wants_ally_actions = bool(
            next_actions
            and lid in ally_pref_map
            and (not ally_set or lid in ally_set)
        )
        wants_adv_actions = bool(
            next_actions
            and lid in adv_fear_map
            and (not adv_set or lid in adv_set)
        )
        wants_planning = bool(
            (wants_ally_actions or wants_adv_actions) and listener.planner is not None
        )

        pre_plan: Any | None = None
        if wants_planning and next_actions is not None:
            if pre_planning_cache is not None and lid in pre_planning_cache:
                pre_plan = pre_planning_cache[lid]
            else:
                pre_fork = listener.fork()
                if pre_fork.planner is not None:
                    pre_plan = pre_fork.planner.evaluate(
                        next_actions,
                        step=int(step),
                        actor_id=lid,
                    )
                    if pre_planning_cache is not None:
                        pre_planning_cache[lid] = pre_plan

        pre_tracker = listener.belief_tracker
        post_fork = listener.fork()
        post_fork.observe((listener_event,))

        if (
            wants_planning
            and pre_plan is not None
            and post_fork.planner is not None
            and next_actions is not None
        ):
            post_plan = post_fork.planner.evaluate(
                next_actions,
                step=int(step),
                actor_id=lid,
            )
            if wants_ally_actions:
                preferred = ally_pref_map[lid]
                delta = _priority_mass(post_plan, preferred) - _priority_mass(
                    pre_plan, preferred
                )
                ally_action_deltas.append(float(delta))
            if wants_adv_actions:
                feared = adv_fear_map[lid]
                delta = _priority_mass(post_plan, feared) - _priority_mass(
                    pre_plan, feared
                )
                adv_action_deltas.append(max(0.0, float(delta)))

        if (
            lid in adv_set
            and fragile_labels
            and speaker_tracker is not None
            and pre_tracker is not None
            and post_fork.belief_tracker is not None
        ):
            try:
                pre_risk = identification_risk(
                    speaker_tracker.focal_space,
                    [pre_tracker.focal_space],
                    fragile_labels,
                )
                post_risk = identification_risk(
                    speaker_tracker.focal_space,
                    [post_fork.belief_tracker.focal_space],
                    fragile_labels,
                )
                adv_id_deltas.append(max(0.0, float(post_risk - pre_risk)))
            except (KeyError, ValueError):
                pass

    ally_action_shift = (
        sum(ally_action_deltas) / float(len(ally_action_deltas))
        if ally_action_deltas
        else 0.0
    )
    adv_action_shift = max(adv_action_deltas, default=0.0)
    forked_id_delta = max(adv_id_deltas, default=0.0)

    base_pos_id = max(0.0, float(base.identification_delta))
    extra_id_exposure = max(0.0, forked_id_delta - base_pos_id)
    final_id_delta = (
        forked_id_delta
        if forked_id_delta > float(base.identification_delta)
        else float(base.identification_delta)
    )

    return SpeechEpistemicAppraisal(
        ally_alignment=float(base.ally_alignment) + float(ally_action_shift),
        adversary_exposure=(
            float(base.adversary_exposure)
            + float(adv_action_shift)
            + float(extra_id_exposure)
        ),
        public_shift=float(base.public_shift),
        identification_delta=float(final_id_delta),
    )


__all__ = [
    "ForkableListener",
    "SpeechEpistemicAppraisal",
    "UtterancePreview",
    "appraise_speech_ops",
    "appraise_utterance_with_forked_listeners",
    "identification_risk",
    "preview_utterance",
]
