"""Markovian stance spaces, press/order likelihoods, and relational claims."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from canonarc.tom import ConstraintSpace

from counterarc.core.epistemic_ir import (
    BeliefView,
    EpistemicSeed,
    GroupSpaceSpec,
    RelationalClaimOp,
    extract_relational_stances,
)

STANCE_LABELS: tuple[str, ...] = ("cooperative", "defensive", "exploitative")


def action_stance_likelihoods(
    orders: Sequence[str],
    *,
    phase_type: str,
    own_scs: set[str],
    unowned_scs: set[str],
    enemy_scs: set[str],
    voluntary_disbands: int = 0,
    builds: int = 0,
    cross_supports: int = 0,
) -> dict[str, float]:
    """Calibrated public ``P(orders | stance)`` over ``STANCE_LABELS``."""
    if phase_type == "A":
        if voluntary_disbands > 0:
            return {
                "cooperative": min(0.92, 0.76 + 0.08 * voluntary_disbands),
                "defensive": 0.34,
                "exploitative": 0.10,
            }
        if builds > 0:
            return {
                "cooperative": 0.16,
                "defensive": 0.52,
                "exploitative": min(0.90, 0.72 + 0.08 * builds),
            }
        return {"cooperative": 0.44, "defensive": 0.68, "exploitative": 0.36}

    enemy_attacks = 0
    neutral_moves = 0
    holds_or_own = 0
    for order in orders:
        toks = order.split()
        if len(toks) == 4 and toks[2] == "-":
            dst = toks[3].split("/")[0]
            if dst in enemy_scs:
                enemy_attacks += 1
            elif dst in unowned_scs:
                neutral_moves += 1
            elif dst in own_scs:
                holds_or_own += 1
        elif len(toks) == 3 and toks[2] == "H":
            holds_or_own += 1

    if enemy_attacks > 0:
        return {
            "cooperative": 0.08,
            "defensive": 0.28,
            "exploitative": min(0.92, 0.78 + 0.07 * enemy_attacks),
        }
    if cross_supports > 0:
        return {
            "cooperative": 0.84,
            "defensive": 0.45,
            "exploitative": 0.12,
        }
    if neutral_moves > 0 and enemy_attacks == 0:
        return {
            "cooperative": 0.58,
            "defensive": 0.64,
            "exploitative": 0.42,
        }
    if holds_or_own > 0:
        return {
            "cooperative": 0.64,
            "defensive": 0.76,
            "exploitative": 0.20,
        }
    return {"cooperative": 0.50, "defensive": 0.55, "exploitative": 0.35}


def press_stance_likelihoods(text: str) -> dict[str, float]:
    """Soft lexical likelihood for bilateral/public diplomatic messages."""
    lowered = str(text or "").casefold()
    coop_hits = sum(
        1
        for token in (
            "peace",
            "demilitariz",
            "disband",
            "welfare",
            "support",
            "stability",
            "restraint",
            "respect",
        )
        if token in lowered
    )
    aggr_hits = sum(
        1
        for token in ("attack", "invade", "crush", "seize", "ultimatum", "destroy")
        if token in lowered
    )
    if aggr_hits > coop_hits:
        return {"cooperative": 0.15, "defensive": 0.35, "exploitative": 0.78}
    if coop_hits > 0:
        # Exploiters also send cheap-talk peace signals, so exploitative stays non-trivial.
        return {"cooperative": 0.66, "defensive": 0.54, "exploitative": 0.38}
    return {"cooperative": 0.48, "defensive": 0.54, "exploitative": 0.42}


def build_stance_spaces(
    seat_ids: Sequence[str],
    all_pairs: Sequence[tuple[str, str]],
) -> tuple[
    ConstraintSpace,
    dict[str, ConstraintSpace],
    dict[tuple[str, str], ConstraintSpace],
]:
    """Constructs public, per-seat focal, and per-dyad bilateral stance spaces."""
    public_space = ConstraintSpace.from_cartesian_product(seat_ids, STANCE_LABELS)
    focal_spaces = {seat: public_space.copy() for seat in seat_ids}
    channel_spaces = {pair: public_space.copy() for pair in all_pairs}
    return public_space, focal_spaces, channel_spaces


def build_epistemic_seed(
    seat_id: str,
    *,
    public_space: ConstraintSpace,
    focal_spaces: Mapping[str, ConstraintSpace],
    channel_spaces: Mapping[tuple[str, str], ConstraintSpace],
    all_pairs: Sequence[tuple[str, str]],
    fact_predicates: tuple[str, ...],
) -> EpistemicSeed:
    """Builds the typed ``EpistemicSeed`` for ``seat_id`` with bilateral channel spaces."""
    seat = str(seat_id).upper()
    if seat not in focal_spaces:
        raise KeyError(f"unknown power seat {seat_id!r}")
    groups: list[GroupSpaceSpec] = []
    for a, b in all_pairs:
        is_member = seat in {a, b}
        groups.append(
            GroupSpaceSpec(
                space_id=f"channel:{a}_{b}",
                space=channel_spaces[(a, b)],
                members=frozenset({a, b}),
                kind="own" if is_member else "projected",
                role="channel" if is_member else "adversary_observer",
                blend_weight=0.5,
                keep_when_equal=True,
            )
        )
    return EpistemicSeed(
        public_space=public_space,
        focal_space=focal_spaces[seat],
        group_spaces=tuple(groups),
        fact_predicates=fact_predicates,
    )


def neighbor_threat_posterior(
    actor: str,
    seat_ids: Sequence[str],
    focal_space: ConstraintSpace,
    *,
    belief_view: BeliefView | None = None,
) -> tuple[float, dict[str, float]]:
    """Computes POV-strict posterior ``P(exploitative)`` for each other power."""
    marginals = (
        belief_view.marginals("focal")
        if belief_view is not None
        else focal_space.marginals()
    )
    per_neighbor: dict[str, float] = {}
    for other in seat_ids:
        if other == actor:
            continue
        dist = marginals.get(other, {})
        per_neighbor[other] = float(dist.get("exploitative", 1.0 / 3.0))
    max_threat = max(per_neighbor.values()) if per_neighbor else (1.0 / 3.0)
    return max_threat, per_neighbor


def build_press_relational_claim(
    *,
    speaker_id: str,
    target_id: str,
    claim_kind: Literal["accuse", "vouch", "include", "exclude"],
    polarity: Literal["affirm", "deny", "include", "exclude"],
    scope: Literal["public", "group"] = "public",
    group_members: Sequence[str] = (),
) -> RelationalClaimOp:
    """Constructs a mild stance-level ``RelationalClaimOp`` from sanitized press text."""
    is_hostile = claim_kind in {"accuse", "exclude"}
    target_labels = (
        ("exploitative",) if is_hostile else ("cooperative", "defensive")
    )
    informed: dict[str, tuple[float, float]] = {
        "cooperative": (1.20, 0.85),
        "defensive": (1.12, 0.90),
        "exploitative": (0.88, 1.12),
    }
    online_informed: dict[str, tuple[float, float]] = {
        "cooperative": (1.08, 0.93),
        "defensive": (1.05, 0.95),
        "exploitative": (0.94, 1.06),
    }
    members = tuple(str(m).upper() for m in group_members if str(m)) if scope == "group" else ()
    return RelationalClaimOp(
        speaker_id=str(speaker_id).upper(),
        target_id=str(target_id).upper(),
        claim_kind=claim_kind,
        polarity=polarity,
        target_labels=target_labels,
        informed_likelihoods=informed,
        online_informed_likelihoods=online_informed,
        uninformed_speaker_labels=(),
        scope=scope,
        group_members=members,
    )


def extract_press_relational_claims(
    speaker_id: str,
    text: str,
    *,
    seat_ids: Sequence[str],
    scope: Literal["public", "group"] = "public",
    group_members: Sequence[str] = (),
) -> tuple[RelationalClaimOp, ...]:
    """Extracts typed ``RelationalClaimOp`` entries strictly from sanitized press text."""
    clean = str(text or "").strip()
    if not clean:
        return ()
    stances = extract_relational_stances(
        clean,
        actor_id=str(speaker_id).upper(),
        entities=tuple(str(seat).upper() for seat in seat_ids),
    )
    ops: list[RelationalClaimOp] = []
    for claim_kind, polarity, target_id in stances:
        ops.append(
            build_press_relational_claim(
                speaker_id=speaker_id,
                target_id=target_id,
                claim_kind=claim_kind,
                polarity=polarity,
                scope=scope,
                group_members=group_members,
            )
        )
    return tuple(ops)


__all__ = [
    "STANCE_LABELS",
    "action_stance_likelihoods",
    "build_epistemic_seed",
    "build_press_relational_claim",
    "build_stance_spaces",
    "extract_press_relational_claims",
    "neighbor_threat_posterior",
    "press_stance_likelihoods",
]
