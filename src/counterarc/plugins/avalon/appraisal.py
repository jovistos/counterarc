"""Avalon appraisal builders: ActionCandidate, outcome branches, and GoalOptions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from canonarc.tom import ConstraintSpace

from counterarc.core.channels import StageSpec
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ActionLikelihoodOp,
    BeliefView,
    CommitmentEffectSpec,
    GoalOption,
    OutcomeBranchSpec,
    PointLeafSpec,
    QuotaCoordinationSpec,
    SubsetProbabilityTarget,
    SubsetThresholdLeafSpec,
    SubsetZeroGuard,
)

from .engine import AvalonGameEnvironment
from .epistemics import (
    EVIL_LABELS,
    GOOD_LABELS,
    action_label_likelihoods,
    actor_knows_zero_evil,
    build_relational_claim,
    conditioned_action_likelihoods,
    good_fragile_survival,
    labels_and_counts,
)

PHASE_DISCUSSION = "discussion"
PHASE_PROPOSAL = "team_proposal"
PHASE_TEAM_VOTE = "team_vote"
PHASE_QUEST_VOTE = "quest_vote"
PHASE_ASSASSINATION = "assassination"


def good_successes(env: AvalonGameEnvironment) -> int:
    return sum(1 for result in env.quest_results if bool(result))


def failure_count(env: AvalonGameEnvironment) -> int:
    return sum(1 for result in env.quest_results if not bool(result))


def point_leaf(
    value: float,
    *,
    confidence: float = 0.7,
    support: float = 1.0,
    risk: float = 0.0,
    terminal: bool = False,
    domain_features: Mapping[str, float] | None = None,
) -> PointLeafSpec:
    return PointLeafSpec(
        value=float(value),
        confidence=float(confidence),
        support=float(support),
        risk=float(risk),
        terminal=bool(terminal),
        domain_features={
            str(key): float(feature)
            for key, feature in dict(domain_features or {}).items()
        },
    )


def rejection_continuation_value(
    env: AvalonGameEnvironment, *, team_size: int | None = None
) -> float:
    round_index = int(env.round)
    k = int(team_size if team_size is not None else env.get_team_size())
    size_penalty = 0.14 * max(0, k - 2)
    hammer_penalty = (
        0.05 if round_index >= int(env.config.MAX_ROUNDS) - 2 else 0.0
    )
    return max(
        0.16,
        0.58 - size_penalty - 0.08 * float(round_index) - hammer_penalty,
    )


def rejection_leaf(
    env: AvalonGameEnvironment, *, team_size: int | None = None
) -> PointLeafSpec:
    rejected_value = rejection_continuation_value(env, team_size=team_size)
    return point_leaf(rejected_value, confidence=0.85, risk=0.06)


def proposal_approval_probability(
    env: AvalonGameEnvironment, actor: str, team: Sequence[str]
) -> float:
    if int(env.round) >= int(env.config.MAX_ROUNDS) - 1:
        return 1.0
    return 0.55 if actor in team else 0.45


def proposal_commitment_effects(
    seat_ids: tuple[str, ...], team: Sequence[str]
) -> tuple[CommitmentEffectSpec, ...]:
    clean_team = tuple(str(member) for member in team)
    member_set = set(clean_team)
    effects = [
        CommitmentEffectSpec(
            predicate="include", polarity="include", target_ids=(member,)
        )
        for member in clean_team
    ]
    effects.extend(
        CommitmentEffectSpec(
            predicate="include", polarity="exclude", target_ids=(seat,)
        )
        for seat in seat_ids
        if seat not in member_set
    )
    return tuple(effects)


def vote_commitment_effects(
    team: Sequence[str], *, approved: bool
) -> tuple[CommitmentEffectSpec, ...]:
    polarity: Literal["affirm", "deny"] = "affirm" if approved else "deny"
    return tuple(
        CommitmentEffectSpec(
            predicate="support",
            polarity=polarity,
            target_ids=(str(member),),
        )
        for member in team
    )


def proposal_branches(
    env: AvalonGameEnvironment,
    seat_ids: tuple[str, ...],
    focal_spaces: Mapping[str, ConstraintSpace],
    *,
    actor: str,
    team: Sequence[str],
    approval_probability: float,
    belief_view: BeliefView | None = None,
) -> tuple[OutcomeBranchSpec, ...]:
    successes = good_successes(env)
    failures = failure_count(env)
    required_failures = int(
        env.num_fails_for_quest[
            min(int(env.turn), len(env.num_fails_for_quest) - 1)
        ]
    )
    actor_is_good = bool(env.is_good[seat_ids.index(str(actor))])
    evil_surrender = (
        not actor_is_good
        and successes == 2
        and actor_knows_zero_evil(
            focal_spaces, actor, team, belief_view=belief_view
        )
    )
    sabotage_rate = 0.95 if failures == 2 else (0.80 if actor_is_good else 0.85)
    rejected = rejection_leaf(env, team_size=len(team))
    approved_probability = max(0.0, min(1.0, float(approval_probability)))
    match_point = 1.0 if (successes == 2 or failures == 2) else 0.0
    clean_value = 1.0 if actor_is_good else 0.10
    tainted_value = (0.02 if failures == 2 else 0.10) if actor_is_good else 0.95
    approved_leaf = SubsetThresholdLeafSpec(
        entities=tuple(str(member) for member in team),
        target_labels=tuple(sorted(EVIL_LABELS)),
        threshold_count=required_failures,
        activation_rate=sabotage_rate,
        below_threshold_value=clean_value,
        above_threshold_value=tainted_value,
        risk_scale=0.15,
        support=1.0,
        domain_features={"match_point": match_point},
    )
    fragile_survival = good_fragile_survival(env) if actor_is_good else None
    return (
        OutcomeBranchSpec(
            outcome="approved",
            probability=approved_probability,
            terminal=bool(evil_surrender),
            terminal_utility=-0.05 if evil_surrender else None,
            leaf=approved_leaf,
            fragile_survival=fragile_survival,
        ),
        OutcomeBranchSpec(
            outcome="rejected",
            probability=1.0 - approved_probability,
            terminal=False,
            leaf=rejected.model_copy(
                update={"domain_features": {"match_point": match_point}}
            ),
            fragile_survival=fragile_survival,
        ),
    )


def vote_branches(
    env: AvalonGameEnvironment,
    seat_ids: tuple[str, ...],
    focal_spaces: Mapping[str, ConstraintSpace],
    *,
    actor: str,
    team: Sequence[str],
    approved_action: bool,
    approval_probability: float,
    belief_view: BeliefView | None = None,
) -> tuple[OutcomeBranchSpec, ...]:
    successes = good_successes(env)
    failures = failure_count(env)
    required_failures = int(
        env.num_fails_for_quest[
            min(int(env.turn), len(env.num_fails_for_quest) - 1)
        ]
    )
    actor_is_good = bool(env.is_good[seat_ids.index(str(actor))])
    evil_surrender = (
        approved_action
        and not actor_is_good
        and successes == 2
        and actor_knows_zero_evil(
            focal_spaces, actor, team, belief_view=belief_view
        )
    )
    sabotage_rate = 0.95 if failures == 2 else (0.80 if actor_is_good else 0.85)
    rejected = rejection_leaf(env, team_size=len(team))
    approved_probability = max(0.0, min(1.0, float(approval_probability)))
    match_point = 1.0 if (successes == 2 or failures == 2) else 0.0
    ballot = 1.0 if approved_action else 0.0
    clean_value = 1.0 if actor_is_good else 0.10
    tainted_value = (0.02 if failures == 2 else 0.10) if actor_is_good else 0.95
    approved_leaf = SubsetThresholdLeafSpec(
        entities=tuple(str(member) for member in team),
        target_labels=tuple(sorted(EVIL_LABELS)),
        threshold_count=required_failures,
        activation_rate=sabotage_rate,
        below_threshold_value=clean_value,
        above_threshold_value=tainted_value,
        risk_scale=0.15,
        support=1.0,
        domain_features={"match_point": match_point, "ballot": ballot},
    )
    fragile_survival = good_fragile_survival(env) if actor_is_good else None
    return (
        OutcomeBranchSpec(
            outcome="approved",
            probability=approved_probability,
            terminal=bool(evil_surrender),
            terminal_utility=-0.05 if evil_surrender else None,
            leaf=approved_leaf,
            fragile_survival=fragile_survival,
        ),
        OutcomeBranchSpec(
            outcome="rejected",
            probability=1.0 - approved_probability,
            terminal=False,
            leaf=rejected.model_copy(
                update={
                    "domain_features": {
                        "match_point": match_point,
                        "ballot": ballot,
                    }
                }
            ),
            fragile_survival=fragile_survival,
        ),
    )


def quest_branches(
    env: AvalonGameEnvironment,
    seat_ids: tuple[str, ...],
    *,
    actor: str,
    team: Sequence[str],
    success_action: bool,
    required_failures: int,
) -> tuple[OutcomeBranchSpec, ...]:
    successes = good_successes(env)
    failures = failure_count(env)
    actor_is_good = bool(env.is_good[seat_ids.index(str(actor))])
    needed_other_fails = max(
        0, int(required_failures) - (0 if success_action else 1)
    )
    other_members = [str(member) for member in team if str(member) != str(actor)]
    success_value = 1.0 if actor_is_good else 0.2
    failure_value = 0.2 if actor_is_good else 0.9
    match_point = 1.0 if (successes == 2 or failures == 2) else 0.0
    ballot = 1.0 if success_action else 0.0
    if needed_other_fails == 0:
        return (
            OutcomeBranchSpec(
                outcome="quest_failure",
                probability=1.0,
                terminal=False,
                leaf=point_leaf(
                    failure_value,
                    confidence=1.0,
                    domain_features={
                        "match_point": match_point,
                        "ballot": ballot,
                    },
                ),
            ),
        )
    return (
        OutcomeBranchSpec(
            outcome="quest_outcome",
            probability=1.0,
            terminal=False,
            leaf=SubsetThresholdLeafSpec(
                entities=tuple(other_members),
                target_labels=tuple(sorted(EVIL_LABELS)),
                threshold_count=needed_other_fails,
                activation_rate=0.6,
                below_threshold_value=success_value,
                above_threshold_value=failure_value,
                risk_scale=0.15,
                support=1.0,
                domain_features={
                    "match_point": match_point,
                    "ballot": ballot,
                },
            ),
        ),
    )


def proposal_candidate(
    env: AvalonGameEnvironment,
    seat_ids: tuple[str, ...],
    public_space: ConstraintSpace,
    focal_spaces: Mapping[str, ConstraintSpace],
    actor: str,
    action_id: str,
    stage: StageSpec,
    *,
    belief_view: BeliefView | None = None,
) -> ActionCandidate:
    team = tuple(
        seat_ids[int(part)]
        for part in action_id.split(":", 1)[1].split(",")
        if part
    )
    round_index = int(stage.domain_context.get("round", env.round))
    likelihoods = action_label_likelihoods(
        env,
        seat_ids,
        public_space,
        actor=actor,
        team=team,
        action_kind="proposal",
        round_index=round_index,
        belief_view=belief_view,
    )
    cond_entities, cond_labels, cond_table = conditioned_action_likelihoods(
        env,
        seat_ids,
        public_space,
        actor=actor,
        team=team,
        action_kind="proposal",
        round_index=round_index,
        base_likelihoods=likelihoods,
        belief_view=belief_view,
    )
    actor_is_good = bool(env.is_good[seat_ids.index(str(actor))])
    successes = good_successes(env)
    is_catastrophic = (
        not actor_is_good
        and successes == 2
        and actor_knows_zero_evil(
            focal_spaces, actor, team, belief_view=belief_view
        )
    )
    domain_ctx = {
        "phase": PHASE_PROPOSAL,
        "team": list(team),
        "team_size": len(team),
        "quest": int(env.turn),
        "round": round_index,
        "actor_in_team": actor in team,
    }
    commitments = proposal_commitment_effects(seat_ids, team)
    preview = ActionLikelihoodOp(
        actor_id=actor,
        action=action_id,
        legal_actions=tuple(stage.action_ids),
        public_label_likelihoods=likelihoods,
        condition_entities=cond_entities,
        condition_labels=cond_labels,
        conditioned_label_likelihoods=cond_table,
        exposure_labels=tuple(sorted(EVIL_LABELS | {"Merlin"})),
        domain_context=domain_ctx,
        scope="public",
        commitment_effects=commitments,
    )
    return ActionCandidate(
        action_id=action_id,
        actor_id=actor,
        label="Propose team "
        + ", ".join(seat.replace("seat_", "") for seat in team),
        signaling_preview=preview,
        outcome_branches=proposal_branches(
            env,
            seat_ids,
            focal_spaces,
            actor=actor,
            team=team,
            approval_probability=proposal_approval_probability(env, actor, team),
            belief_view=belief_view,
        ),
        catastrophic=bool(is_catastrophic),
        catastrophic_guard=(
            SubsetZeroGuard(
                entities=tuple(team),
                target_labels=tuple(sorted(EVIL_LABELS)),
            )
            if not actor_is_good and successes == 2
            else None
        ),
        commitment_effects=commitments,
        domain_features=domain_ctx,
    )


def team_vote_candidate(
    env: AvalonGameEnvironment,
    seat_ids: tuple[str, ...],
    public_space: ConstraintSpace,
    focal_spaces: Mapping[str, ConstraintSpace],
    actor: str,
    action_id: str,
    stage: StageSpec,
    *,
    belief_view: BeliefView | None = None,
) -> ActionCandidate:
    team = tuple(str(member) for member in stage.domain_context.get("team", ()))
    approved = action_id == "approve"
    round_index = int(stage.domain_context.get("round", env.round))
    likelihoods = action_label_likelihoods(
        env,
        seat_ids,
        public_space,
        actor=actor,
        team=team,
        action_kind="vote_approve" if approved else "vote_reject",
        round_index=round_index,
        belief_view=belief_view,
    )
    cond_entities, cond_labels, cond_table = conditioned_action_likelihoods(
        env,
        seat_ids,
        public_space,
        actor=actor,
        team=team,
        action_kind="vote_approve" if approved else "vote_reject",
        round_index=round_index,
        base_likelihoods=likelihoods,
        belief_view=belief_view,
    )
    actor_is_good = bool(env.is_good[seat_ids.index(str(actor))])
    successes = good_successes(env)
    is_catastrophic = (
        approved
        and not actor_is_good
        and successes == 2
        and actor_knows_zero_evil(
            focal_spaces, actor, team, belief_view=belief_view
        )
    )
    domain_ctx = {
        "phase": PHASE_TEAM_VOTE,
        "team": list(team),
        "team_size": len(team),
        "quest": int(env.turn),
        "round": round_index,
        "actor_in_team": actor in team,
        "ballot_approve": bool(approved),
        "team_approved": None,
    }
    commitments = vote_commitment_effects(team, approved=approved)
    preview = ActionLikelihoodOp(
        actor_id=actor,
        action=action_id,
        legal_actions=("approve", "reject"),
        public_label_likelihoods=likelihoods,
        condition_entities=cond_entities,
        condition_labels=cond_labels,
        conditioned_label_likelihoods=cond_table,
        approval=bool(approved),
        exposure_labels=tuple(sorted(EVIL_LABELS | {"Merlin"})),
        domain_context=domain_ctx,
        scope="public",
        commitment_effects=commitments,
    )
    return ActionCandidate(
        action_id=action_id,
        actor_id=actor,
        label="Approve" if approved else "Reject",
        signaling_preview=preview,
        outcome_branches=vote_branches(
            env,
            seat_ids,
            focal_spaces,
            actor=actor,
            team=team,
            approved_action=approved,
            approval_probability=(
                1.0
                if round_index >= int(env.config.MAX_ROUNDS) - 1
                else (0.55 if approved else 0.45)
            ),
            belief_view=belief_view,
        ),
        catastrophic=bool(is_catastrophic),
        catastrophic_guard=(
            SubsetZeroGuard(
                entities=tuple(team),
                target_labels=tuple(sorted(EVIL_LABELS)),
            )
            if approved and not actor_is_good and successes == 2
            else None
        ),
        commitment_effects=commitments,
        domain_features=domain_ctx,
    )


def quest_vote_candidate(
    env: AvalonGameEnvironment,
    seat_ids: tuple[str, ...],
    informed_evil_members: tuple[str, ...],
    actor: str,
    action_id: str,
    stage: StageSpec,
) -> ActionCandidate:
    team = tuple(str(member) for member in stage.domain_context.get("team", ()))
    success = action_id == "pass"
    required_failures = int(env.num_fails_for_quest[int(env.turn)])
    coordination = (
        QuotaCoordinationSpec(
            coord_kind="quota",
            active_count=required_failures,
            eligible_actors=team,
            active_action="fail",
            passive_action="pass",
        )
        if team
        else None
    )
    domain_ctx = {
        "phase": PHASE_QUEST_VOTE,
        "team": list(team),
        "team_size": len(team),
        "quest": int(env.turn),
        "round": int(env.round),
        "required_failures": required_failures,
        "actor_in_team": actor in team,
        "card": 1 if success else 0,
    }
    actor_is_good = bool(env.is_good[seat_ids.index(str(actor))])
    informed_evil_on_team = (
        sum(1 for member in team if member in informed_evil_members)
        if actor in informed_evil_members
        else 0
    )
    evil_pass_catastrophic = (
        not actor_is_good
        and success
        and good_successes(env) == 2
        and informed_evil_on_team <= required_failures
    )
    return ActionCandidate(
        action_id=action_id,
        actor_id=actor,
        label="Success card" if success else "Failure card",
        outcome_branches=quest_branches(
            env,
            seat_ids,
            actor=actor,
            team=team,
            success_action=success,
            required_failures=required_failures,
        ),
        catastrophic=bool(
            evil_pass_catastrophic
            or (actor_is_good and not success and failure_count(env) == 2)
        ),
        coordination=coordination,
        domain_features=domain_ctx,
    )


def assassination_candidate(
    env: AvalonGameEnvironment,
    focal_spaces: Mapping[str, ConstraintSpace],
    actor: str,
    action_id: str,
    stage: StageSpec,
    *,
    belief_view: BeliefView | None = None,
) -> ActionCandidate:
    target = action_id.split(":", 1)[1]
    p_merlin = 0.0
    if belief_view is not None:
        try:
            p_merlin = max(
                0.0,
                min(
                    1.0,
                    float(
                        belief_view.prob_subset_count(
                            (target,), ("Merlin",), min_count=1, space="focal"
                        )
                    ),
                ),
            )
        except (KeyError, ValueError):
            p_merlin = 0.0
    else:
        space = focal_spaces.get(str(actor))
        if space is not None and not space.conflict_detected:
            try:
                p_merlin = max(
                    0.0,
                    min(
                        1.0,
                        float(
                            space.prob_subset_count(
                                (target,), ("Merlin",), min_count=1
                            )
                        ),
                    ),
                )
            except (KeyError, ValueError):
                p_merlin = 0.0
    labels, _counts = labels_and_counts(env)
    likelihoods = {
        label: (0.55 if label in EVIL_LABELS else 0.45) for label in labels
    }
    domain_ctx = {
        "phase": PHASE_ASSASSINATION,
        "target": target,
        "terminal": True,
    }
    preview = ActionLikelihoodOp(
        actor_id=actor,
        action=action_id,
        legal_actions=tuple(stage.action_ids),
        public_label_likelihoods=likelihoods,
        domain_context=domain_ctx,
        scope="public",
    )
    return ActionCandidate(
        action_id=action_id,
        actor_id=actor,
        label=f"Identify {target}",
        terminal=True,
        catastrophic_guard=SubsetZeroGuard(
            entities=(target,), target_labels=("Merlin",)
        ),
        signaling_preview=preview,
        signaling_target=SubsetProbabilityTarget(
            entities=(target,), target_labels=("Merlin",), min_count=1
        ),
        outcome_branches=(
            OutcomeBranchSpec(
                outcome="terminal",
                probability=1.0,
                terminal=True,
                terminal_utility=p_merlin,
                leaf=point_leaf(0.0, confidence=0.5, terminal=True),
            ),
        ),
        domain_features=domain_ctx,
    )


def build_communication_goals(
    env: AvalonGameEnvironment,
    seat_ids: tuple[str, ...],
    actor_id: str,
    stage: StageSpec,
    *,
    belief_view: BeliefView | None = None,
) -> tuple[GoalOption, ...]:
    """Synthesizes typed rhetorical GoalOptions for Avalon discussion turns."""
    if stage.channel is None and stage.modality not in {"communication", "joint"}:
        return ()
    actor = str(actor_id)
    marginals = belief_view.marginals("focal") if belief_view is not None else {}
    public_marginals = (
        belief_view.marginals("public") if belief_view is not None else {}
    )
    others = [seat for seat in seat_ids if seat != actor]
    labels, counts = labels_and_counts(env)

    def _p_evil(marg: Mapping[str, Mapping[str, float]], seat: str) -> float:
        return sum(float(marg.get(seat, {}).get(role, 0.0)) for role in EVIL_LABELS)

    def _p_good(marg: Mapping[str, Mapping[str, float]], seat: str) -> float:
        return sum(float(marg.get(seat, {}).get(role, 0.0)) for role in GOOD_LABELS)

    actor_knows_self_evil = _p_evil(marginals, actor) >= 1.0 - 1e-9
    goals: list[GoalOption] = []
    suspect: str | None = None
    ally: str | None = None
    suspect_plaus = 0.5
    ally_plaus = 0.5

    if actor_knows_self_evil:
        fragile: tuple[str, ...] = tuple(sorted(EVIL_LABELS))
        known_evil_partners = [
            seat for seat in others if _p_evil(marginals, seat) >= 1.0 - 1e-9
        ]
        non_spy_candidates = [
            seat for seat in others if seat not in known_evil_partners
        ]
        accuse_pool = non_spy_candidates if non_spy_candidates else others
        if accuse_pool:
            suspect = sorted(
                accuse_pool,
                key=lambda s: (-_p_evil(public_marginals, s), s),
            )[0]
            suspect_plaus = max(
                0.15, min(0.95, 0.4 + 0.5 * _p_evil(public_marginals, suspect))
            )
        if len(others) >= 2:
            unburned_partners = [
                seat
                for seat in known_evil_partners
                if seat != suspect and _p_good(public_marginals, seat) >= 0.55
            ]
            if unburned_partners:
                vouch_pool = unburned_partners
            else:
                good_pool = [seat for seat in non_spy_candidates if seat != suspect]
                vouch_pool = (
                    good_pool if good_pool else [s for s in others if s != suspect]
                )
            if vouch_pool:
                ally = sorted(
                    vouch_pool,
                    key=lambda s: (-_p_good(public_marginals, s), s),
                )[0]
                ally_plaus = max(
                    0.15, min(0.95, 0.35 + 0.55 * _p_good(public_marginals, ally))
                )
    else:
        fragile = ("Merlin",) if counts.get("Merlin", 0) > 0 else ()
        ranked_evil = sorted(
            others,
            key=lambda s: _p_evil(marginals, s),
            reverse=True,
        )
        if ranked_evil:
            suspect = ranked_evil[0]
            suspect_plaus = max(
                0.15, min(0.95, 0.4 + 0.5 * _p_evil(marginals, suspect))
            )
        if len(ranked_evil) >= 2:
            ally = ranked_evil[-1]
            ally_plaus = max(
                0.15, min(0.95, 0.35 + 0.55 * _p_good(marginals, ally))
            )

    if suspect is not None:
        goals.append(
            GoalOption(
                goal_id=f"accuse_{suspect}",
                description=(
                    f"Raise public scrutiny of {suspect} based on quest and voting record."
                ),
                public_plausibility=suspect_plaus,
                focal_utility=0.75,
                evidence_entities=(suspect,),
                target_labels=tuple(sorted(EVIL_LABELS)),
                implied_claims=(
                    build_relational_claim(
                        labels,
                        speaker_id=actor,
                        target_id=suspect,
                        claim_kind="accuse",
                        polarity="deny",
                    ),
                ),
                fragile_labels=fragile,
            )
        )
    if ally is not None:
        goals.append(
            GoalOption(
                goal_id=f"vouch_{ally}",
                description=(
                    f"Build consensus supporting {ally} as a reliable teammate."
                ),
                public_plausibility=ally_plaus,
                focal_utility=0.65,
                evidence_entities=(ally,),
                target_labels=tuple(sorted(GOOD_LABELS)),
                implied_claims=(
                    build_relational_claim(
                        labels,
                        speaker_id=actor,
                        target_id=ally,
                        claim_kind="vouch",
                        polarity="affirm",
                    ),
                ),
                fragile_labels=fragile,
            )
        )
    goals.append(
        GoalOption(
            goal_id="coordinate_team_evidence",
            description=(
                "Anchor the proposed team selection to public quest outcomes and vote patterns."
            ),
            public_plausibility=0.80,
            focal_utility=0.50,
            implied_claims=(),
            fragile_labels=fragile,
        )
    )
    return tuple(goals)


__all__ = [
    "PHASE_ASSASSINATION",
    "PHASE_DISCUSSION",
    "PHASE_PROPOSAL",
    "PHASE_QUEST_VOTE",
    "PHASE_TEAM_VOTE",
    "assassination_candidate",
    "build_communication_goals",
    "failure_count",
    "good_successes",
    "point_leaf",
    "proposal_approval_probability",
    "proposal_branches",
    "proposal_candidate",
    "proposal_commitment_effects",
    "quest_branches",
    "quest_vote_candidate",
    "rejection_continuation_value",
    "rejection_leaf",
    "team_vote_candidate",
    "vote_branches",
    "vote_commitment_effects",
]
