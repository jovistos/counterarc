"""Avalon epistemics: night vision, role ConstraintSpaces, likelihoods, and claims."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Literal

from canonarc.tom import ConstraintSpace

from counterarc.core.epistemic_ir import (
    BeliefView,
    FragileRoleSurvivalSpec,
    GroupSpaceSpec,
    ObservationEvent,
    RelationalClaimOp,
    extract_relational_stances,
)

from .engine import AvalonGameEnvironment

ROLE_ORDER: tuple[str, ...] = (
    "Merlin",
    "Percival",
    "Morgana",
    "Mordred",
    "Oberon",
    "Servant",
    "Minion",
    "Assassin",
)
EVIL_LABELS: frozenset[str] = frozenset(
    {"Assassin", "Morgana", "Mordred", "Oberon", "Minion"}
)
GOOD_LABELS: frozenset[str] = frozenset({"Merlin", "Percival", "Servant"})


def labels_and_counts(
    env: AvalonGameEnvironment,
) -> tuple[tuple[str, ...], dict[str, int]]:
    """Returns canonical role labels and exact role counts for the active deal."""
    counts = Counter(str(role) for role in env.role_names)
    labels = tuple(role for role in ROLE_ORDER if int(counts.get(role, 0)) > 0)
    if not labels:
        labels = tuple(sorted(counts))
    return labels, {label: int(counts.get(label, 0)) for label in labels}


def build_night_observations(
    seat_ids: tuple[str, ...],
    roles: Mapping[str, str],
    sides: Mapping[str, str],
) -> tuple[ObservationEvent, ...]:
    """Builds step-0 private/group night-vision observation events for every seat."""
    events: list[ObservationEvent] = []
    all_role_terms = sorted(set(roles.values()))
    for seat in seat_ids:
        events.append(
            ObservationEvent(
                event_id=f"seed_role_{seat}",
                step=0,
                kind="role_assignment",
                actor_id=None,
                summary=(
                    f"Your hidden role is {roles[seat]}; your side is {sides[seat]}."
                ),
                scope="chain",
                chain=(seat,),
                metadata={
                    "seat": seat,
                    "role": roles[seat],
                    "side": sides[seat],
                    "secret_terms": all_role_terms,
                },
            )
        )

    informed_evil = [
        seat
        for seat in seat_ids
        if sides[seat] == "evil" and roles[seat] != "Oberon"
    ]
    if len(informed_evil) > 1:
        group = tuple(informed_evil)
        events.append(
            ObservationEvent(
                event_id="seed_evil_group",
                step=0,
                kind="evil_team_visibility",
                summary=(
                    "You can identify the other informed evil seats: "
                    + ", ".join(group)
                    + "."
                ),
                scope="group",
                group_members=group,
                metadata={
                    "visible_evil": list(group),
                    "secret_terms": ["hidden teammate", "informed evil"],
                },
            )
        )

    for seat in seat_ids:
        role = roles[seat]
        if role == "Merlin":
            visible = [
                other
                for other in seat_ids
                if sides[other] == "evil"
                and roles[other] in {"Assassin", "Morgana", "Oberon", "Minion"}
            ]
            events.append(
                ObservationEvent(
                    event_id=f"seed_{seat}_merlin_vision",
                    step=0,
                    kind="special_vision",
                    summary=(
                        "Your special vision identifies these non-hidden evil seats: "
                        + (", ".join(visible) if visible else "none")
                        + "."
                    ),
                    scope="chain",
                    chain=(seat,),
                    metadata={
                        "kind": "visible_evil",
                        "visible_evil": visible,
                        "hidden_role": "Mordred",
                        "secret_terms": ["Mordred", "Merlin"],
                    },
                )
            )
        elif role == "Percival":
            ambiguous = [
                other
                for other in seat_ids
                if roles[other] in {"Merlin", "Morgana"}
            ]
            events.append(
                ObservationEvent(
                    event_id=f"seed_{seat}_ambiguous_vision",
                    step=0,
                    kind="special_vision",
                    summary=(
                        "You see two candidates for the same special pair, without "
                        "knowing which is which: "
                        + ", ".join(ambiguous)
                        + "."
                    ),
                    scope="chain",
                    chain=(seat,),
                    metadata={
                        "kind": "two_role_ambiguity",
                        "candidates": ambiguous,
                        "label_pair": ["Merlin", "Morgana"],
                        "secret_terms": ["Merlin", "Morgana"],
                    },
                )
            )
    return tuple(events)


def focal_pins(
    env: AvalonGameEnvironment,
    seat_ids: tuple[str, ...],
    seat: str,
) -> dict[str, tuple[str, ...]]:
    """Computes night-vision label pins for ``seat``."""
    index = seat_ids.index(str(seat))
    labels, _counts = labels_and_counts(env)
    role = str(env.role_names[index])
    other_good = tuple(label for label in labels if label in GOOD_LABELS)
    other_evil = tuple(label for label in labels if label in EVIL_LABELS)
    pins: dict[str, tuple[str, ...]] = {seat: (role,)}
    side_by_index = [int(side) for side in env.get_partial_sides(index)]
    for other_index, side in enumerate(side_by_index):
        other = seat_ids[other_index]
        if other == seat:
            continue
        if side == 1:
            pins[other] = other_good
        elif side == 0:
            pins[other] = other_evil
    if role == "Percival":
        ambiguous = {
            seat_ids[other_index]
            for other_index, other_role in enumerate(env.role_names)
            if str(other_role) in {"Merlin", "Morgana"}
        }
        merged = {"Merlin", "Morgana"}
        for other in seat_ids:
            if other == seat:
                continue
            if other in ambiguous:
                pins[other] = tuple(label for label in labels if label in merged)
            else:
                pins[other] = tuple(label for label in labels if label not in merged)
    return pins


def build_belief_spaces(
    env: AvalonGameEnvironment,
    seat_ids: tuple[str, ...],
    roles: Mapping[str, str],
    sides: Mapping[str, str],
) -> tuple[
    ConstraintSpace,
    dict[str, ConstraintSpace],
    tuple[str, ...],
    ConstraintSpace | None,
]:
    """Builds public, per-seat focal, and informed-evil group ConstraintSpaces."""
    labels, counts = labels_and_counts(env)
    public_space = ConstraintSpace.from_label_counts(
        seat_ids, counts, pinned_labels=None
    )
    focal_spaces: dict[str, ConstraintSpace] = {
        seat: ConstraintSpace.from_label_counts(
            seat_ids, counts, pinned_labels=focal_pins(env, seat_ids, seat)
        )
        for seat in seat_ids
    }
    informed_evil_members: tuple[str, ...] = tuple(
        seat
        for seat in seat_ids
        if sides[seat] == "evil" and roles[seat] != "Oberon"
    )
    informed_evil_group_space: ConstraintSpace | None = None
    if len(informed_evil_members) > 1:
        informed_evil_labels = tuple(
            label
            for label in labels
            if label in EVIL_LABELS and label != "Oberon"
        )
        outside_labels = tuple(
            label
            for label in labels
            if label in GOOD_LABELS or label == "Oberon"
        )
        member_set = set(informed_evil_members)
        group_pins = {
            seat: (informed_evil_labels if seat in member_set else outside_labels)
            for seat in seat_ids
        }
        informed_evil_group_space = ConstraintSpace.from_label_counts(
            seat_ids, counts, pinned_labels=group_pins
        )
    return (
        public_space,
        focal_spaces,
        informed_evil_members,
        informed_evil_group_space,
    )


def build_group_space_specs(
    env: AvalonGameEnvironment,
    seat_ids: tuple[str, ...],
    seat_id: str,
    focal_spaces: Mapping[str, ConstraintSpace],
    informed_evil_members: tuple[str, ...],
    informed_evil_group_space: ConstraintSpace | None,
) -> tuple[GroupSpaceSpec, ...]:
    """Returns typed auxiliary group belief spaces for ``seat_id``."""
    seat = str(seat_id)
    if seat not in focal_spaces:
        raise KeyError(f"unknown seat {seat!r}")
    if informed_evil_group_space is not None and seat in informed_evil_members:
        return (
            GroupSpaceSpec(
                space_id="group:informed_evil",
                space=informed_evil_group_space,
                members=frozenset(informed_evil_members),
                kind="own",
                role="ally_audience",
            ),
        )
    if not bool(env.is_good[seat_ids.index(seat)]):
        return ()
    focal_marginals = focal_spaces[seat].marginals()
    known_evil = tuple(
        other
        for other in seat_ids
        if other != seat
        and sum(
            float(focal_marginals.get(other, {}).get(label, 0.0))
            for label in EVIL_LABELS
        )
        >= 1.0 - 1e-9
    )
    if not known_evil:
        return ()
    labels, counts = labels_and_counts(env)
    if (
        informed_evil_group_space is not None
        and counts.get("Mordred", 0) == 0
        and counts.get("Oberon", 0) == 0
        and set(known_evil) == set(informed_evil_members)
    ):
        return (
            GroupSpaceSpec(
                space_id="projected:informed_evil",
                space=informed_evil_group_space,
                members=frozenset(informed_evil_members),
                kind="projected",
                role="adversary_observer",
                blend_weight=0.5,
            ),
        )
    evil_labels = tuple(label for label in labels if label in EVIL_LABELS)
    proj_pins = {other: evil_labels for other in known_evil}
    proj_space = ConstraintSpace.from_label_counts(
        seat_ids, counts, pinned_labels=proj_pins
    )
    return (
        GroupSpaceSpec(
            space_id="projected:informed_evil",
            space=proj_space,
            members=frozenset(known_evil),
            kind="projected",
            role="adversary_observer",
            blend_weight=0.5,
        ),
    )


def public_team_taint_stats(
    env: AvalonGameEnvironment,
    seat_ids: tuple[str, ...],
    public_space: ConstraintSpace,
    actor: str,
    team: Sequence[str],
    *,
    belief_view: BeliefView | None = None,
) -> tuple[float, bool]:
    """Returns ``(excess_other_taint, provably_team_tainted)`` from public state only."""
    clean_team = [
        (seat_ids[int(m)] if str(m).isdigit() else str(m))
        for m in team
    ]
    other_members = [member for member in clean_team if member != str(actor)]
    required = int(
        env.num_fails_for_quest[
            min(int(env.turn), len(env.num_fails_for_quest) - 1)
        ]
    )

    def _pub_prob(entities: Sequence[str], min_count: int) -> float:
        if belief_view is not None:
            return float(
                belief_view.prob_subset_count(
                    entities, EVIL_LABELS, min_count=min_count, space="public"
                )
            )
        if public_space.conflict_detected:
            return 0.0
        return float(
            public_space.prob_subset_count(
                entities, EVIL_LABELS, min_count=min_count
            )
        )

    provably_tainted = False
    if clean_team:
        try:
            p_team_req = _pub_prob(clean_team, required)
            provably_tainted = p_team_req >= 1.0 - 1e-9
        except (KeyError, ValueError):
            provably_tainted = False

    k_other = len(other_members)
    if k_other <= 0:
        return 0.0, provably_tainted

    num_good = int(env.num_good)
    num_players = len(seat_ids)
    if k_other > num_good:
        prior_other_taint = 1.0
    else:
        prior_other_taint = 1.0 - (
            math.comb(num_good, k_other) / math.comb(num_players, k_other)
        )
    try:
        current_other_taint = _pub_prob(other_members, 1)
    except (KeyError, ValueError):
        current_other_taint = prior_other_taint
    excess = max(-1.0, min(1.0, current_other_taint - prior_other_taint))
    if abs(excess) < 1e-6:
        excess = 0.0
    return excess, provably_tainted


def action_label_likelihoods(
    env: AvalonGameEnvironment,
    seat_ids: tuple[str, ...],
    public_space: ConstraintSpace,
    *,
    actor: str,
    team: Sequence[str],
    action_kind: str,
    round_index: int = 0,
    belief_view: BeliefView | None = None,
) -> dict[str, float]:
    """Computes public role likelihoods for a proposal or team vote."""
    clean_team = [
        (seat_ids[int(m)] if str(m).isdigit() else str(m))
        for m in team
    ]
    self_included = str(actor) in clean_team
    excess_taint, provably_tainted = public_team_taint_stats(
        env, seat_ids, public_space, actor, clean_team, belief_view=belief_view
    )
    impossible_clean_for_good = (not self_included) and (
        len(clean_team) > int(env.num_good) - 1
    )
    labels, _ = labels_and_counts(env)
    result: dict[str, float] = {}

    if action_kind == "proposal":
        for label in labels:
            if self_included:
                base = 0.55 if label in EVIL_LABELS else 0.56
            elif impossible_clean_for_good:
                if label == "Merlin":
                    base = 0.08
                elif label in EVIL_LABELS:
                    base = 0.48
                else:
                    base = 0.15
            else:
                base = 0.45 if label in EVIL_LABELS else 0.44

            if label == "Merlin":
                val = base - 0.42 * excess_taint
                if provably_tainted:
                    val = min(val, 0.10)
            elif label in EVIL_LABELS:
                val = base + 0.25 * excess_taint
                if provably_tainted:
                    val = max(val, 0.62)
            else:
                val = base - 0.30 * excess_taint
                if provably_tainted:
                    val = min(val, 0.18)
            result[label] = max(0.02, min(0.98, val))
        return result

    forced_hammer = int(round_index) >= int(env.config.MAX_ROUNDS) - 1
    taint_scale = 0.35 if forced_hammer else 1.0
    eff_taint = excess_taint * taint_scale

    for label in labels:
        if self_included:
            if label == "Merlin":
                p_app = 0.72 - 0.45 * eff_taint
                if provably_tainted and not forced_hammer:
                    p_app = min(p_app, 0.18)
            elif label in EVIL_LABELS:
                p_app = 0.72 + 0.18 * eff_taint
                if provably_tainted and not forced_hammer:
                    p_app = max(p_app, 0.76)
            else:
                p_app = 0.72 - 0.32 * eff_taint
                if provably_tainted and not forced_hammer:
                    p_app = min(p_app, 0.28)
        elif impossible_clean_for_good and not forced_hammer:
            if label == "Merlin":
                p_app = 0.08 - 0.15 * eff_taint
            elif label in EVIL_LABELS:
                p_app = 0.68 + 0.18 * eff_taint
            else:
                p_app = 0.16 - 0.15 * eff_taint
        else:
            if label == "Merlin":
                p_app = 0.36 - 0.45 * eff_taint
                if provably_tainted and not forced_hammer:
                    p_app = min(p_app, 0.10)
            elif label in EVIL_LABELS:
                p_app = 0.46 + 0.32 * eff_taint
                if provably_tainted and not forced_hammer:
                    p_app = max(p_app, 0.76)
            else:
                p_app = 0.40 - 0.35 * eff_taint
                if provably_tainted and not forced_hammer:
                    p_app = min(p_app, 0.16)

        p_app = max(0.02, min(0.98, p_app))
        result[label] = p_app if action_kind == "vote_approve" else (1.0 - p_app)
    return result


def conditioned_action_likelihoods(
    env: AvalonGameEnvironment,
    seat_ids: tuple[str, ...],
    public_space: ConstraintSpace,
    *,
    actor: str,
    team: Sequence[str],
    action_kind: str,
    round_index: int = 0,
    base_likelihoods: Mapping[str, float] | None = None,
    belief_view: BeliefView | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...], dict[int, dict[str, float]] | None]:
    """Returns ``(condition_entities, condition_labels, {0: clean, 1: tainted})``.

    Only informed roles (Merlin and informed Evil) shift likelihoods based on the
    latent Evil count among the other team members; uninformed roles keep their
    public-evidence base likelihood identically across counts.
    """
    clean_team = [
        (seat_ids[int(m)] if str(m).isdigit() else str(m))
        for m in team
    ]
    condition_entities = tuple(
        member for member in clean_team if member != str(actor)
    )
    condition_labels = tuple(sorted(EVIL_LABELS))
    if not condition_entities:
        return (), condition_labels, None
    self_included = str(actor) in clean_team
    base = (
        dict(base_likelihoods)
        if base_likelihoods is not None
        else action_label_likelihoods(
            env,
            seat_ids,
            public_space,
            actor=actor,
            team=clean_team,
            action_kind=action_kind,
            round_index=round_index,
            belief_view=belief_view,
        )
    )
    clean_table = dict(base)
    tainted_table = dict(base)
    forced_hammer = int(round_index) >= int(env.config.MAX_ROUNDS) - 1
    labels, _ = labels_and_counts(env)
    informed_evil = EVIL_LABELS - {"Oberon"}
    if action_kind == "proposal":
        for label in labels:
            if label == "Merlin":
                clean_table[label] = 0.68 if self_included else 0.58
                tainted_table[label] = 0.18 if self_included else 0.08
            elif label in informed_evil:
                if self_included:
                    clean_table[label] = 0.58
                    tainted_table[label] = 0.55
                else:
                    clean_table[label] = 0.22
                    tainted_table[label] = 0.62
    else:
        for label in labels:
            if label == "Merlin":
                if self_included:
                    p_clean, p_tainted = 0.85, 0.18
                else:
                    p_clean, p_tainted = 0.78, 0.10
            elif label in informed_evil:
                if self_included:
                    p_clean, p_tainted = 0.76, 0.78
                else:
                    p_clean, p_tainted = 0.24, 0.78
            else:
                continue
            if forced_hammer:
                p_clean = 0.5 + 0.35 * (p_clean - 0.5)
                p_tainted = 0.5 + 0.35 * (p_tainted - 0.5)
            p_clean = max(0.02, min(0.98, p_clean))
            p_tainted = max(0.02, min(0.98, p_tainted))
            clean_table[label] = (
                p_clean if action_kind == "vote_approve" else (1.0 - p_clean)
            )
            tainted_table[label] = (
                p_tainted if action_kind == "vote_approve" else (1.0 - p_tainted)
            )
    return condition_entities, condition_labels, {0: clean_table, 1: tainted_table}


def actor_knows_zero_evil(
    focal_spaces: Mapping[str, ConstraintSpace],
    actor: str,
    team: Sequence[str],
    *,
    belief_view: BeliefView | None = None,
) -> bool:
    """Returns True if ``actor``'s focal beliefs guarantee zero Evil seats on ``team``."""
    clean_team = [str(member) for member in team]
    if belief_view is not None:
        try:
            prob_zero = float(
                belief_view.prob_subset_count(
                    clean_team, EVIL_LABELS, max_count=0, space="focal"
                )
            )
        except (KeyError, ValueError):
            return False
        return prob_zero >= 1.0 - 1e-9
    space = focal_spaces.get(str(actor))
    if space is None or space.conflict_detected:
        return False
    try:
        prob_zero = float(
            space.prob_subset_count(clean_team, EVIL_LABELS, max_count=0)
        )
    except (KeyError, ValueError):
        return False
    return prob_zero >= 1.0 - 1e-9


def good_fragile_survival(
    env: AvalonGameEnvironment,
) -> FragileRoleSurvivalSpec | None:
    """Returns the Merlin survival pressure spec for Good-side branches."""
    labels, counts = labels_and_counts(env)
    if "Merlin" not in labels or counts.get("Merlin", 0) <= 0:
        return None
    good_successes = sum(1 for result in env.quest_results if bool(result))
    if good_successes >= 2:
        weight = 0.85
    elif good_successes == 1:
        weight = 0.35
    else:
        weight = 0.15
    return FragileRoleSurvivalSpec(
        target_labels=("Merlin",),
        weight=weight,
        baseline_utility=0.0,
    )


def build_relational_claim(
    labels: Sequence[str],
    *,
    speaker_id: str,
    target_id: str,
    claim_kind: Literal["accuse", "vouch", "include", "exclude"],
    polarity: Literal["affirm", "deny", "include", "exclude"],
) -> RelationalClaimOp:
    """Constructs a mild, role-symmetric RelationalClaimOp (zero hidden state)."""
    is_hostile = claim_kind in {"accuse", "exclude"}
    target_labels = tuple(sorted(EVIL_LABELS if is_hostile else GOOD_LABELS))
    informed: dict[str, tuple[float, float]] = {}
    online_informed: dict[str, tuple[float, float]] = {}
    uninformed: list[str] = []
    for label in labels:
        if label == "Merlin":
            informed[label] = (1.25, 0.80)
            online_informed[label] = (1.10, 0.91)
        elif label in EVIL_LABELS:
            informed[label] = (0.85, 1.15)
            online_informed[label] = (0.92, 1.08)
        else:
            uninformed.append(label)
    return RelationalClaimOp(
        speaker_id=str(speaker_id),
        target_id=str(target_id),
        claim_kind=claim_kind,
        polarity=polarity,
        target_labels=target_labels,
        informed_likelihoods=informed,
        online_informed_likelihoods=online_informed,
        uninformed_speaker_labels=tuple(sorted(uninformed)),
        scope="public",
    )


def extract_discussion_claims(
    labels: Sequence[str],
    seat_ids: tuple[str, ...],
    speaker_id: str,
    public_text: str,
) -> tuple[RelationalClaimOp, ...]:
    """Extracts RelationalClaimOps strictly from sanitized public speech text."""
    clean = str(public_text or "").strip()
    if not clean:
        return ()
    num_players = len(seat_ids)
    normalized = re.sub(
        rf"\b(?:seat|player)\s+([0-{max(0, num_players - 1)}])\b",
        r"seat_\1",
        clean,
        flags=re.I,
    )
    stances = extract_relational_stances(
        normalized,
        actor_id=str(speaker_id),
        entities=seat_ids,
    )
    ops: list[RelationalClaimOp] = []
    for claim_kind, polarity, target_id in stances:
        if claim_kind not in {"accuse", "vouch", "include", "exclude"}:
            continue
        if polarity not in {"affirm", "deny", "include", "exclude"}:
            continue
        ops.append(
            build_relational_claim(
                labels,
                speaker_id=str(speaker_id),
                target_id=str(target_id),
                claim_kind=claim_kind,
                polarity=polarity,
            )
        )
    return tuple(ops)


__all__ = [
    "EVIL_LABELS",
    "GOOD_LABELS",
    "ROLE_ORDER",
    "action_label_likelihoods",
    "actor_knows_zero_evil",
    "build_belief_spaces",
    "build_group_space_specs",
    "build_night_observations",
    "build_relational_claim",
    "conditioned_action_likelihoods",
    "extract_discussion_claims",
    "focal_pins",
    "good_fragile_survival",
    "labels_and_counts",
    "public_team_taint_stats",
]
