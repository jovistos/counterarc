"""Zero-LLM hypothetical speech appraisal and canonical identification risk.

Provides:
- :func:`identification_risk`: canonical normalized observer identification risk
  preventing multi-seat saturation while matching singleton inner products.
- :func:`preview_utterance`: zero-LLM hypothetical ``RelationalClaimOp`` preview.
- :func:`appraise_speech_ops`: zero-LLM hypothetical appraisal of candidate speech
  epistemic ops across ally and adversary observer belief spaces.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING

from canonarc.tom import ConstraintSpace
from pydantic import BaseModel, ConfigDict

from counterarc.core.epistemic_ir import (
    ActionLikelihoodOp,
    BeliefUpdateOp,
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


__all__ = [
    "SpeechEpistemicAppraisal",
    "UtterancePreview",
    "appraise_speech_ops",
    "identification_risk",
    "preview_utterance",
]
