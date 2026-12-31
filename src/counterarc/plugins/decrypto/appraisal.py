"""Appraisal builders for Decrypto action candidates and encoder communication goals."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from counterarc.core.channels import StageSpec
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ActionLikelihoodOp,
    BeliefView,
    CredalLeafSpec,
    GoalOption,
    OutcomeBranchSpec,
    PointLeafSpec,
    SubsetProbabilityTarget,
)

from .epistemics import (
    ALL_STYLE_LABELS,
    PHASE_GUESS,
    PHASE_HINT,
    STYLE_LABELS_BY_SEAT,
)


def _style_target(
    actor: str, labels: Sequence[str]
) -> SubsetProbabilityTarget:
    return SubsetProbabilityTarget(
        entities=(str(actor),),
        target_labels=tuple(str(label) for label in labels),
        min_count=1,
        max_count=1,
        scale=1.0,
    )


def build_communication_goals(
    actor_id: str,
    stage: StageSpec,
    *,
    belief_view: BeliefView | None = None,
) -> tuple[GoalOption, ...]:
    """Returns the non-dominated Pareto communication goals for the Encoder."""
    if stage.channel is None and stage.modality not in {"communication", "joint"}:
        return ()
    _ = (actor_id, belief_view)
    return (
        GoalOption(
            goal_id="transmit_disambiguating_clues",
            description=(
                "Give three clues that uniquely point the teammate to the code "
                "digits without repeating obvious associations."
            ),
            public_plausibility=0.55,
            focal_utility=0.85,
        ),
        GoalOption(
            goal_id="obfuscate_from_interceptor",
            description=(
                "Vary semantic framing so the interceptor cannot cross-correlate "
                "past digit patterns."
            ),
            public_plausibility=0.85,
            focal_utility=0.65,
        ),
    )


def build_hint_candidates(
    actor: str,
    *,
    turn: int,
    current_hints: Sequence[str],
) -> tuple[ActionCandidate, ...]:
    """Builds the typed ``ActionCandidate`` for the ``hint_transmission`` stage."""
    clean_actor = str(actor)
    return (
        ActionCandidate(
            action_id="speak",
            actor_id=clean_actor,
            label="Transmit three clues",
            signaling_target=_style_target(
                clean_actor,
                STYLE_LABELS_BY_SEAT.get(clean_actor, ALL_STYLE_LABELS),
            ),
            domain_features={
                "phase": PHASE_HINT,
                "turn": int(turn),
                "hints": list(current_hints),
            },
        ),
    )


def build_guess_candidates(
    actor: str,
    stage: StageSpec,
    legal_codes: Sequence[str],
    posterior: Mapping[str, float],
    *,
    turn: int,
    hints: Sequence[str],
    miscommunications: int,
    interceptions: int,
) -> tuple[ActionCandidate, ...]:
    """Builds POV-strict typed ``ActionCandidate``s for the ``code_guess`` stage."""
    clean_actor = str(actor)
    is_match_point = bool(stage.domain_context.get("match_point", False))
    hints_list = list(hints)
    candidates: list[ActionCandidate] = []
    n_codes = max(1, len(legal_codes))
    for code in legal_codes:
        prob = max(
            1e-4, min(0.9999, float(posterior.get(code, 1.0 / n_codes)))
        )
        action_id = f"guess:{code}"
        # Strictly public likelihoods depend only on actor's POV posterior:
        # eccentric low-prior guesses carry higher public surprise/exposure.
        if clean_actor == "decoder":
            likelihoods = {
                "decoder_literal": max(0.05, min(0.95, 0.52 + 0.08 * prob)),
                "decoder_associative": max(
                    0.05, min(0.95, 0.52 + 0.28 * (1.0 - prob))
                ),
            }
        else:
            likelihoods = {
                "interceptor_history": max(
                    0.05, min(0.95, 0.52 + 0.08 * prob)
                ),
                "interceptor_global": max(
                    0.05, min(0.95, 0.52 + 0.24 * (1.0 - prob))
                ),
            }
        base_wrong_risk = 0.60 if is_match_point else 0.35
        guess_ctx = {
            "phase": PHASE_GUESS,
            "turn": int(turn),
            "code": code,
            "hints": hints_list,
            "miscommunications": int(miscommunications),
            "interceptions": int(interceptions),
            "match_point": is_match_point,
        }
        leaf_features = {
            "posterior_probability": float(prob),
            "match_point": 1.0 if is_match_point else 0.0,
        }
        preview = ActionLikelihoodOp(
            actor_id=clean_actor,
            action=action_id,
            legal_actions=tuple(stage.action_ids),
            public_label_likelihoods=likelihoods,
            domain_context=guess_ctx,
            scope="public",
        )
        candidates.append(
            ActionCandidate(
                action_id=action_id,
                actor_id=clean_actor,
                label=f"Guess code {code}",
                signaling_preview=preview,
                signaling_target=None,
                frontier_enforcement="advisory",
                outcome_branches=(
                    OutcomeBranchSpec(
                        outcome="correct_guess",
                        probability=prob,
                        terminal=False,
                        leaf=CredalLeafSpec(
                            expected=PointLeafSpec(
                                value=1.0,
                                confidence=0.65 + 0.35 * prob,
                                support=1.0,
                                risk=0.12 * (1.0 - prob),
                                terminal=False,
                                domain_features=leaf_features,
                            ),
                            lower=PointLeafSpec(
                                value=0.88,
                                confidence=0.60 + 0.35 * prob,
                                support=1.0,
                                risk=0.18 * (1.0 - prob),
                                terminal=False,
                                domain_features=leaf_features,
                            ),
                            upper=PointLeafSpec(
                                value=1.0,
                                confidence=0.72 + 0.28 * prob,
                                support=1.0,
                                risk=0.06 * (1.0 - prob),
                                terminal=False,
                                domain_features=leaf_features,
                            ),
                        ),
                    ),
                    OutcomeBranchSpec(
                        outcome="wrong_guess",
                        probability=1.0 - prob,
                        terminal=False,
                        leaf=CredalLeafSpec(
                            expected=PointLeafSpec(
                                value=0.0,
                                confidence=0.5 + 0.5 * (1.0 - prob),
                                support=1.0,
                                risk=base_wrong_risk,
                                terminal=False,
                                domain_features=leaf_features,
                            ),
                            lower=PointLeafSpec(
                                value=0.0,
                                confidence=0.5 + 0.5 * (1.0 - prob),
                                support=1.0,
                                risk=base_wrong_risk + 0.07,
                                terminal=False,
                                domain_features=leaf_features,
                            ),
                            upper=PointLeafSpec(
                                value=0.05,
                                confidence=0.5 + 0.5 * (1.0 - prob),
                                support=1.0,
                                risk=max(0.05, base_wrong_risk - 0.07),
                                terminal=False,
                                domain_features=leaf_features,
                            ),
                        ),
                    ),
                ),
                domain_features={
                    **guess_ctx,
                    "posterior_probability": prob,
                },
            )
        )
    return tuple(candidates)


__all__ = [
    "build_communication_goals",
    "build_guess_candidates",
    "build_hint_candidates",
]
