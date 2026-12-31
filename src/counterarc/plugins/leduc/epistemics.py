"""POV-strict epistemic spaces, showdown equity, and public likelihoods for Leduc Hold'em."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence

from canonarc.tom import ConstraintSpace, SubsetCountConstraint

from counterarc.core.epistemic_ir import (
    ActionLikelihoodOp,
    BeliefView,
    SubsetConstraintOp,
)

from .engine import LEDUC_DECK_CODES, Card, rank2int

SEAT_IDS: tuple[str, ...] = ("player_0", "player_1")

TABLE_TALK_SIGNAL_ACTIONS: tuple[str, ...] = (
    "talk_claim_strength",
    "talk_claim_weakness",
    "talk_bluff_claim",
    "talk_neutral",
)

_BALANCED_TALK_RE = re.compile(
    r"\b(?:balanced|either\s+way|strength\s+or\s+(?:a\s+)?(?:calculated\s+)?bluff|"
    r"strong\s+and\s+marginal)\b",
    re.IGNORECASE,
)
_STRENGTH_TALK_RE = re.compile(
    r"\b(?:strong(?:\s+hand)?|monster|nuts|paired|pair|top\s+hand|confident|ahead|"
    r"crushing|value\s+bet|for\s+value|ready\s+to\s+raise|big\s+hand|unbeatable|"
    r"dominant|winning|you\s+should\s+fold|fold\s+now|pressure)\b",
    re.IGNORECASE,
)
_BLUFF_TALK_RE = re.compile(
    r"\b(?:bluff(?:ing|ed|s)?|slow[\s-]?play(?:ing)?|trap(?:ping)?|"
    r"sell(?:ing)?\s+a\s+story|pure\s+air)\b",
    re.IGNORECASE,
)
_WEAKNESS_TALK_RE = re.compile(
    r"\b(?:weak(?:\s+hand)?|marginal|tough\s+spot|careful|cautious|nervous|"
    r"unsure|scared|might\s+fold|probably\s+fold|just\s+check|pot\s+control|"
    r"passive|thin|underdog|behind)\b",
    re.IGNORECASE,
)


def compare_showdown(my_code: str, opp_code: str, pub_code: str) -> float:
    """Returns 1.0 (win), 0.5 (tie), or 0.0 (loss) for ``my_code`` vs ``opp_code``."""
    my_rank = my_code[1]
    opp_rank = opp_code[1]
    pub_rank = pub_code[1]
    my_pair = my_rank == pub_rank
    opp_pair = opp_rank == pub_rank
    if my_pair and not opp_pair:
        return 1.0
    if opp_pair and not my_pair:
        return 0.0
    my_val = int(rank2int(my_rank) or 0)
    opp_val = int(rank2int(opp_rank) or 0)
    if my_val > opp_val:
        return 1.0
    if opp_val > my_val:
        return 0.0
    return 0.5


def pov_showdown_equity(
    my_card: str,
    public_card: str | None,
    opponent_card_probs: Mapping[str, float] | None = None,
) -> float:
    """Exact POV-strict showdown equity against the remaining deck.

    Never reads opponent hole cards or undealt public cards.
    - When ``public_card`` is known (round 1): averages over the 4 remaining
      possible opponent cards weighted by ``opponent_card_probs``.
    - When ``public_card`` is ``None`` (round 0): averages over all 5 possible
      opponent cards and 4 possible public cards (20 outcomes).
    """
    my_code = Card.from_index(my_card).get_index()
    pub_code = Card.from_index(public_card).get_index() if public_card is not None else None
    excluded = {my_code}
    if pub_code is not None:
        excluded.add(pub_code)
    opp_candidates = [code for code in LEDUC_DECK_CODES if code not in excluded]
    if not opp_candidates:
        return 0.5

    if opponent_card_probs is not None:
        raw_weights = {
            code: max(0.0, float(opponent_card_probs.get(code, 0.0)))
            for code in opp_candidates
        }
        total = sum(raw_weights.values())
    else:
        raw_weights = {}
        total = 0.0
    if total <= 0.0 or not math.isfinite(total):
        weights = {code: 1.0 / len(opp_candidates) for code in opp_candidates}
    else:
        weights = {code: raw_weights[code] / total for code in opp_candidates}

    if pub_code is not None:
        return float(
            sum(weights[opp] * compare_showdown(my_code, opp, pub_code) for opp in opp_candidates)
        )

    equity = 0.0
    for opp in opp_candidates:
        possible_pubs = [c for c in LEDUC_DECK_CODES if c != my_code and c != opp]
        avg_vs_opp = sum(
            compare_showdown(my_code, opp, pub) for pub in possible_pubs
        ) / len(possible_pubs)
        equity += weights[opp] * avg_vs_opp
    return float(equity)


def build_leduc_belief_spaces(
    seat_ids: Sequence[str],
    seat_cards: Mapping[str, str],
) -> tuple[ConstraintSpace, dict[str, ConstraintSpace]]:
    """Constructs the card-removal public space and per-seat private focal spaces."""
    seats = tuple(str(seat) for seat in seat_ids)
    if len(seats) != 2:
        raise ValueError(f"Leduc Hold'em requires exactly 2 seats, got {len(seats)}")
    s0, s1 = seats
    assignments: list[dict[str, str]] = [
        {s0: c0, s1: c1}
        for c0 in LEDUC_DECK_CODES
        for c1 in LEDUC_DECK_CODES
        if c0 != c1
    ]
    public_space = ConstraintSpace(seats, LEDUC_DECK_CODES, assignments)
    focal_spaces: dict[str, ConstraintSpace] = {}
    for seat in seats:
        my_card = Card.from_index(seat_cards[seat]).get_index()
        focal = public_space.copy()
        focal.add_constraint(
            SubsetCountConstraint(
                entities=frozenset({seat}),
                target_labels=frozenset({my_card}),
                min_count=1,
                max_count=1,
                reason=f"{seat} private hole card",
            )
        )
        focal_spaces[seat] = focal
    return public_space, focal_spaces


def public_card_removal_op(
    seat_ids: Sequence[str],
    public_card_code: str,
) -> SubsetConstraintOp:
    """Builds the hard card-removal op eliminating a revealed community card."""
    pub_code = Card.from_index(public_card_code).get_index()
    return SubsetConstraintOp(
        entities=tuple(str(seat) for seat in seat_ids),
        target_labels=(pub_code,),
        min_count=0,
        max_count=0,
        reason=f"public card {pub_code} revealed",
    )


def opponent_card_probs_from_view(
    actor_id: str,
    opponent_id: str,
    *,
    belief_view: BeliefView | None,
    fallback_space: ConstraintSpace | None = None,
) -> dict[str, float]:
    """Reads opponent card marginals strictly from the actor's POV belief view."""
    _ = actor_id
    if belief_view is not None:
        raw = belief_view.marginals("focal").get(opponent_id, {})
        if raw:
            return {str(k): float(v) for k, v in raw.items()}
    if fallback_space is not None:
        raw = fallback_space.marginals().get(opponent_id, {})
        if raw:
            return {str(k): float(v) for k, v in raw.items()}
    return {code: 1.0 / len(LEDUC_DECK_CODES) for code in LEDUC_DECK_CODES}


def public_action_card_likelihoods(
    action: str,
    *,
    public_card: str | None,
    round_idx: int = 0,
    to_call: int = 0,
    raises_made: int = 0,
) -> dict[str, float]:
    """Strictly public ``P(action | card=c, public_card, street, action_ctx)``.

    Calibrated to 2-player 1/2-blind Leduc Hold'em pot-odds and equilibrium
    defense frequencies:
    - Pre-flop (``public_card is None``): facing a single raise (pot odds <= 25%),
      even ``J`` (30% equity) defends at high frequency (~88-95%), whereas a
      pre-flop re-raise (``raises_made >= 2``) polarizes heavily toward ``K``.
    - Post-flop (``public_card is not None``): board pairs (100% equity) fast-play
      raises; top unpaired cards (62.5% equity) call single bets and fold part of
      their range to re-raises; bottom unpaired cards (12.5% equity, below pot
      odds) fold at high frequency when facing a bet while providing the primary
      post-flop bluffing candidates.
    """
    _ = round_idx
    act = str(action).strip().casefold()
    pub_code = Card.from_index(public_card).get_index() if public_card is not None else None
    if act == "fold" and int(to_call) <= 0:
        return {code: (1e-3 if pub_code == code else 0.05) for code in LEDUC_DECK_CODES}

    raises = int(raises_made)
    is_reraise = raises >= 2
    likelihoods: dict[str, float] = {}
    for card_code in LEDUC_DECK_CODES:
        if pub_code is not None and card_code == pub_code:
            likelihoods[card_code] = 1e-3
            continue
        if pub_code is not None:
            is_pair = card_code[1] == pub_code[1]
            if is_pair:
                if act == "raise":
                    prob = 0.94 if is_reraise else 0.88
                elif act == "call":
                    prob = 0.82
                elif act == "check":
                    prob = 0.18
                elif act == "fold":
                    prob = 0.05
                else:
                    prob = 0.5
            else:
                eq = pov_showdown_equity(card_code, pub_code)
                if eq >= 0.50:
                    # Top unpaired card (62.5% showdown equity vs uniform remaining deck).
                    if act == "raise":
                        prob = 0.14 if is_reraise else 0.34
                    elif act == "call":
                        prob = 0.74 if is_reraise else 0.80
                    elif act == "check":
                        prob = 0.56
                    elif act == "fold":
                        prob = 0.14 if is_reraise else 0.08
                    else:
                        prob = 0.5
                else:
                    # Bottom unpaired card (12.5% equity < post-flop pot odds).
                    if act == "raise":
                        prob = 0.08 if is_reraise else 0.18
                    elif act == "call":
                        prob = 0.08 if is_reraise else 0.16
                    elif act == "check":
                        prob = 0.80
                    elif act == "fold":
                        prob = 0.90 if is_reraise else 0.82
                    else:
                        prob = 0.5
        else:
            rank = card_code[1]
            if rank == "K":
                if act == "raise":
                    prob = 0.82 if is_reraise else 0.86
                elif act == "call":
                    prob = 0.58 if raises == 0 else 0.45
                elif act == "check":
                    prob = 0.32
                elif act == "fold":
                    prob = 0.05
                else:
                    prob = 0.5
            elif rank == "Q":
                if act == "raise":
                    prob = 0.16 if is_reraise else 0.28
                elif act == "call":
                    prob = 0.74 if is_reraise else (0.80 if raises == 0 else 0.84)
                elif act == "check":
                    prob = 0.66
                elif act == "fold":
                    prob = 0.16 if is_reraise else 0.06
                else:
                    prob = 0.5
            else:  # J (30% pre-flop equity > 25% single-raise pot odds)
                if act == "raise":
                    prob = 0.10 if is_reraise else 0.20
                elif act == "call":
                    prob = 0.36 if is_reraise else 0.78
                elif act == "check":
                    prob = 0.78
                elif act == "fold":
                    prob = 0.58 if is_reraise else 0.10
                else:
                    prob = 0.5
        likelihoods[card_code] = max(0.05, min(0.95, float(prob)))
    return likelihoods


def classify_table_talk_signal(text: str) -> str:
    """Classifies sanitized table talk into a canonical cheap-talk posture."""
    clean = " ".join(str(text or "").split())
    if not clean:
        return "talk_neutral"
    if _BALANCED_TALK_RE.search(clean):
        return "talk_neutral"
    has_strength = _STRENGTH_TALK_RE.search(clean) is not None
    has_bluff = _BLUFF_TALK_RE.search(clean) is not None
    has_weakness = _WEAKNESS_TALK_RE.search(clean) is not None
    if has_strength and has_weakness:
        return "talk_neutral"
    if has_bluff:
        return "talk_bluff_claim"
    if has_strength:
        return "talk_claim_strength"
    if has_weakness:
        return "talk_claim_weakness"
    return "talk_neutral"


def table_talk_card_likelihoods(
    signal_action: str,
    *,
    public_card: str | None,
) -> dict[str, float]:
    """Strictly public cheap-talk likelihoods ``P(signal | card=c, public_card)``.

    Tempered closely around 0.50 because poker table talk is non-binding cheap
    talk: strength claims lean slightly toward pairs/high cards while leaving
    room for bluffs, weakness claims lean slightly toward marginal/low cards,
    bluff claims polarize gently toward top traps and bottom bluffs, and
    neutral commentary is uniform over remaining cards.
    """
    pub_code = Card.from_index(public_card).get_index() if public_card is not None else None
    likelihoods: dict[str, float] = {}
    for card_code in LEDUC_DECK_CODES:
        if pub_code is not None and card_code == pub_code:
            likelihoods[card_code] = 1e-3
            continue
        if signal_action == "talk_neutral":
            likelihoods[card_code] = 0.50
            continue
        if pub_code is not None:
            is_pair = card_code[1] == pub_code[1]
            if is_pair:
                tier = "high"
            else:
                tier = "mid" if pov_showdown_equity(card_code, pub_code) >= 0.50 else "low"
        else:
            rank = card_code[1]
            tier = "high" if rank == "K" else ("mid" if rank == "Q" else "low")

        if signal_action == "talk_claim_strength":
            prob = {"high": 0.62, "mid": 0.52, "low": 0.42}[tier]
        elif signal_action == "talk_claim_weakness":
            prob = {"high": 0.40, "mid": 0.50, "low": 0.60}[tier]
        elif signal_action == "talk_bluff_claim":
            prob = {"high": 0.56, "mid": 0.42, "low": 0.58}[tier]
        else:
            prob = 0.50
        likelihoods[card_code] = float(prob)
    return likelihoods


def preview_table_talk_ops(
    actor_id: str,
    text: str,
    *,
    public_card: str | None,
    round_idx: int = 0,
    channel_id: str = "table_talk",
) -> tuple[ActionLikelihoodOp, ...]:
    """Translates sanitized ``table_talk`` text into typed ``ActionLikelihoodOp``s."""
    clean = " ".join(str(text or "").split())
    if not clean:
        return ()
    pub_code = Card.from_index(public_card).get_index() if public_card is not None else None
    signal_action = classify_table_talk_signal(clean)
    likelihoods = table_talk_card_likelihoods(signal_action, public_card=pub_code)
    return (
        ActionLikelihoodOp(
            actor_id=str(actor_id),
            action=signal_action,
            legal_actions=TABLE_TALK_SIGNAL_ACTIONS,
            public_label_likelihoods=likelihoods,
            exposure_labels=(),
            domain_context={
                "phase": "table_talk",
                "round": int(round_idx),
                "channel_id": str(channel_id),
                "public_card": pub_code,
                "signal_kind": signal_action,
            },
            scope="public",
        ),
    )


__all__ = [
    "SEAT_IDS",
    "TABLE_TALK_SIGNAL_ACTIONS",
    "build_leduc_belief_spaces",
    "classify_table_talk_signal",
    "compare_showdown",
    "opponent_card_probs_from_view",
    "pov_showdown_equity",
    "preview_table_talk_ops",
    "public_action_card_likelihoods",
    "public_card_removal_op",
    "table_talk_card_likelihoods",
]
