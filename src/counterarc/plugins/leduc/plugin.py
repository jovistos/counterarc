# Leduc Hold'em CounterArc plugin wrapping the vendored datamllab/rlcard engine.
# Original Leduc Hold'em implementation:
#   Repository: https://github.com/datamllab/rlcard
#   Commit:     d7d0a957baf4cc7225a50522adb0164bf130a9d0
#   License:    MIT (Copyright (c) 2019 DATA Lab at Texas A&M University)
#   Papers:
#     - Zha, D., Lai, K.-H., Cao, Y., Huang, S., Wei, R., Guo, J., & Hu, X. (2019).
#       "RLCard: A Toolkit for Reinforcement Learning in Card Games." arXiv:1910.04376.
#     - Southey, F., Bowling, M., Larson, B., Piccione, C., Burch, N.,
#       Billings, D., & Rayner, C. (2005).
#       "Bayes' Bluff: Opponent Modelling in Poker." UAI 2005.

"""Leduc Hold'em ``MultiAgentEnvPlugin`` implementation for CounterArc.

Maps the vendored ``datamllab/rlcard`` 2-player Leduc Hold'em engine onto
CounterArc's universal sequential stage protocol:

* **Participants / Factions**:
  - ``player_0`` (``side="good"``) and ``player_1`` (``side="evil"``) compete
    zero-sum in a single Leduc Hold'em hand (duplicate-deal evaluation swaps
    seats on identical card deals and blind positions).
* **Private Information & Dual Belief Spaces**:
  - ``public_space`` tracks all 30 ordered distinct card pairs ``(c0, c1)``.
  - Each seat's ``focal_space`` conditions ``public_space`` on its own private
    hole card (5 remaining opponent worlds).
  - When the community ``public_card`` is revealed at the start of round 1, a
    ``SubsetCountConstraint`` eliminates that card from both ``public_space``
    and each seat's ``focal_space`` (and is carried in the observation payload
    so ``CounterArcAgent.belief_tracker`` updates identically).
* **Optional Table-Talk Channel**:
  - When ``table_talk=True``, each round opens with a sequential ``speech=True``
    stage guarded by ``LeducDraftSanitizer`` so private hole cards cannot leak.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from canonarc.tom import ConstraintSpace, SubsetCountConstraint

from counterarc.core.match import event_visible_to
from counterarc.core.types import (
    ActionCandidate,
    ActionObservationSpec,
    BeliefView,
    ObservationEvent,
    SeatMatchMetrics,
    StageSpec,
    TurnDecision,
)

from .engine import (
    LEDUC_DECK_CODES,
    Card,
    LeducholdemGame,
    rank2int,
)
from .presets import generate_presets
from .sanitizer import FACT_PREDICATES, LeducDraftSanitizer, render_safe_table_talk
from .schemas import LeducParseError, parse_action

SEAT_IDS: tuple[str, ...] = ("player_0", "player_1")
SEAT_ROLES: dict[str, str] = {
    "player_0": "Seat 0",
    "player_1": "Seat 1",
}
SEAT_FACTIONS: dict[str, str] = {
    "player_0": "good",
    "player_1": "evil",
}

_PHASE_BET = "betting"
_PHASE_TALK = "table_talk"
_RANK_ORDER: tuple[str, ...] = ("J", "Q", "K")


def _compare_showdown(my_code: str, opp_code: str, pub_code: str) -> float:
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
            sum(weights[opp] * _compare_showdown(my_code, opp, pub_code) for opp in opp_candidates)
        )

    equity = 0.0
    for opp in opp_candidates:
        possible_pubs = [c for c in LEDUC_DECK_CODES if c != my_code and c != opp]
        avg_vs_opp = sum(
            _compare_showdown(my_code, opp, pub) for pub in possible_pubs
        ) / len(possible_pubs)
        equity += weights[opp] * avg_vs_opp
    return float(equity)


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
                        prob = 0.52 if is_reraise else 0.80
                    elif act == "check":
                        prob = 0.56
                    elif act == "fold":
                        prob = 0.38 if is_reraise else 0.08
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
                    prob = 0.45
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
                    prob = 0.74 if is_reraise else 0.84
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


def _aggregate_rank_probs(card_probs: Mapping[str, float]) -> dict[str, float]:
    totals = {rank: 0.0 for rank in _RANK_ORDER}
    for code, prob in card_probs.items():
        if len(code) == 2 and code[1] in totals:
            totals[code[1]] += max(0.0, float(prob))
    mass = sum(totals.values())
    if mass <= 0.0 or not math.isfinite(mass):
        return {rank: 1.0 / len(_RANK_ORDER) for rank in _RANK_ORDER}
    return {rank: totals[rank] / mass for rank in _RANK_ORDER}


class LeducEnvPlugin:
    """CounterArc ``MultiAgentEnvPlugin`` wrapping ``datamllab/rlcard`` Leduc Hold'em."""

    name = "leduc"
    fact_predicates = FACT_PREDICATES

    def __init__(
        self,
        preset: Mapping[str, Any] | None = None,
        *,
        seed: int = 0,
        variant: str | None = None,
        table_talk: bool | None = None,
    ) -> None:
        if preset is not None:
            sb = int(preset.get("small_blind", 1))
            bb = int(preset.get("big_blind", 2 * sb))
            self._preset: dict[str, Any] = {
                "variant": str(preset.get("variant", "standard")),
                "num_players": 2,
                "small_blind": sb,
                "big_blind": bb,
                "raise_amount": int(preset.get("raise_amount", bb)),
                "allowed_raise_num": int(preset.get("allowed_raise_num", 2)),
                "table_talk": (
                    bool(table_talk)
                    if table_talk is not None
                    else bool(preset.get("table_talk", False))
                ),
                "hands": list(preset["hands"]) if preset.get("hands") is not None else None,
                "public_card": (
                    str(preset["public_card"])
                    if preset.get("public_card") is not None
                    else None
                ),
                "small_blind_player": (
                    int(preset["small_blind_player"])
                    if preset.get("small_blind_player") is not None
                    else None
                ),
                "seed": int(preset.get("seed", seed)),
            }
        else:
            generated = generate_presets(1, variant=variant, seed=int(seed))[0]
            if table_talk is not None:
                generated["table_talk"] = bool(table_talk)
            self._preset = generated

        self.seed = int(self._preset["seed"])
        self.table_talk = bool(self._preset["table_talk"])
        self.seat_ids: tuple[str, ...] = SEAT_IDS
        self.env: LeducholdemGame = LeducholdemGame.from_presets(
            self._preset, seed=self.seed
        )
        self._stage: StageSpec | None = None
        self._next_step: int = 1
        self._talk_done_rounds: set[int] = set()
        self._initial_events: tuple[ObservationEvent, ...] = ()
        self._metrics: dict[str, dict[str, Any]] = {}
        self.belief_queries: list[dict[str, Any]] = []
        self._reset_episode_state()
        self._seed_initial_observations()
        self._seed_belief_spaces()

    # -- Construction helpers -------------------------------------------
    @classmethod
    def from_preset(
        cls,
        preset: Mapping[str, Any],
        *,
        seed: int | None = None,
    ) -> LeducEnvPlugin:
        effective = dict(preset)
        if seed is not None:
            effective["seed"] = int(seed)
        return cls(effective)

    @property
    def game(self) -> LeducholdemGame:
        return self.env

    # -- Protocol basics ------------------------------------------------
    def participants(self) -> tuple[str, ...]:
        return self.seat_ids

    @property
    def seat_count(self) -> int:
        return len(self.seat_ids)

    def seat_factions(self) -> dict[str, str]:
        return dict(SEAT_FACTIONS)

    def seat_roles(self) -> dict[str, str]:
        return dict(SEAT_ROLES)

    def _seat_index(self, seat_id: str) -> int:
        return self.seat_ids.index(str(seat_id))

    def _opponent_of(self, seat_id: str) -> str:
        return "player_1" if str(seat_id) == "player_0" else "player_0"

    def _seat_card_code(self, seat_id: str) -> str:
        hand = self.env.players[self._seat_index(seat_id)].hand
        if hand is None:
            raise ValueError(f"seat {seat_id!r} has no dealt hole card")
        return hand.get_index()

    def winner_side(self) -> str | None:
        if not self.env.is_over():
            return None
        payoffs = self.env.get_payoffs()
        if float(payoffs[0]) > 0.0:
            return "good"
        if float(payoffs[1]) > 0.0:
            return "evil"
        return None

    def is_terminal(self) -> bool:
        return bool(self.env.is_over())

    def reset(self, *, seed: int | None = None) -> None:
        effective_seed = self.seed if seed is None else int(seed)
        self.env = LeducholdemGame.from_presets(self._preset, seed=effective_seed)
        self._stage = None
        self._next_step = 1
        self._talk_done_rounds = set()
        self._reset_episode_state()
        self._seed_initial_observations()
        self._seed_belief_spaces()

    def _reset_episode_state(self) -> None:
        self.belief_queries = []
        self._metrics = {
            seat: {
                "role_label": SEAT_ROLES[seat],
                "side": SEAT_FACTIONS[seat],
                "counters": Counter(),
                "sums": {},
                "brier_count": 0,
                "brier_sum": 0.0,
            }
            for seat in self.seat_ids
        }

    # -- Initial visibility and dual belief spaces ----------------------
    def _seed_initial_observations(self) -> None:
        sb_seat = self.seat_ids[int(self.env.small_blind_player)]
        bb_seat = self.seat_ids[int(self.env.big_blind_player)]
        events: list[ObservationEvent] = []

        for idx, seat in enumerate(self.seat_ids):
            position = "Small Blind" if idx == int(self.env.small_blind_player) else "Big Blind"
            events.append(
                ObservationEvent(
                    event_id=f"seed_role_{seat}",
                    step=0,
                    kind="role_assignment",
                    actor_id=None,
                    summary=(
                        f"You are {seat} ({position}, posted "
                        f"{self.env.small_blind if idx == self.env.small_blind_player else self.env.big_blind} chip(s))."
                    ),
                    scope="chain",
                    chain=(seat,),
                    payload={
                        "seat": seat,
                        "player_id": idx,
                        "position": position,
                        "side": SEAT_FACTIONS[seat],
                    },
                )
            )
            card = self.env.players[idx].hand
            assert card is not None
            code = card.get_index()
            events.append(
                ObservationEvent(
                    event_id=f"private_hole_card_{seat}",
                    step=0,
                    kind="private_hole_card",
                    actor_id=None,
                    summary=(
                        f"Your private hole card is {card.display_name()} ({code}). "
                        "Keep it strictly confidential."
                    ),
                    scope="chain",
                    chain=(seat,),
                    payload={
                        "card": code,
                        "rank": card.rank,
                        "suit": card.suit,
                        "secret_terms": [
                            code,
                            code[::-1],
                            card.display_name(),
                        ],
                    },
                )
            )

        events.append(
            ObservationEvent(
                event_id="seed_hand_start",
                step=0,
                kind="hand_start",
                actor_id=None,
                summary=(
                    f"Leduc Hold'em hand started. {sb_seat} posts Small Blind ({self.env.small_blind}); "
                    f"{bb_seat} posts Big Blind ({self.env.big_blind}). "
                    f"Round 0 raise size={self.env.raise_amount}, round 1 raise size={2 * self.env.raise_amount}, "
                    f"max raises per round={self.env.allowed_raise_num}."
                ),
                scope="public",
                payload={
                    "small_blind_seat": sb_seat,
                    "big_blind_seat": bb_seat,
                    "small_blind": int(self.env.small_blind),
                    "big_blind": int(self.env.big_blind),
                    "raise_amount": int(self.env.raise_amount),
                    "allowed_raise_num": int(self.env.allowed_raise_num),
                },
            )
        )
        self._initial_events = tuple(events)

    def initial_observations(
        self, seat_id: str | None = None
    ) -> tuple[ObservationEvent, ...]:
        if seat_id is None:
            return self._initial_events
        return tuple(
            event for event in self._initial_events if event_visible_to(event, str(seat_id))
        )

    initial_events = initial_observations

    def _seed_belief_spaces(self) -> None:
        assignments: list[dict[str, str]] = [
            {"player_0": c0, "player_1": c1}
            for c0 in LEDUC_DECK_CODES
            for c1 in LEDUC_DECK_CODES
            if c0 != c1
        ]
        self.public_space = ConstraintSpace(
            self.seat_ids, LEDUC_DECK_CODES, assignments
        )
        self._focal_spaces: dict[str, ConstraintSpace] = {}
        for seat in self.seat_ids:
            my_card = self._seat_card_code(seat)
            focal = self.public_space.copy()
            focal.add_constraint(
                SubsetCountConstraint(
                    entities=frozenset({seat}),
                    target_labels=frozenset({my_card}),
                    min_count=1,
                    max_count=1,
                    reason=f"{seat} private hole card",
                )
            )
            self._focal_spaces[seat] = focal

    def focal_space(self, seat_id: str) -> ConstraintSpace:
        return self._focal_spaces[str(seat_id)]

    def initial_belief_spaces(self, seat_id: str) -> dict[str, Any]:
        seat = str(seat_id)
        if seat not in self._focal_spaces:
            raise KeyError(f"unknown seat {seat!r}")
        return {"public": self.public_space, "focal": self._focal_spaces[seat]}

    belief_spaces = initial_belief_spaces

    # -- Stage construction --------------------------------------------
    def _next_stage_step(self) -> int:
        step = self._next_step
        self._next_step += 1
        return step

    def _public_history_summary(self) -> str:
        if not self.env.action_history:
            return "none yet"
        parts = [
            f"R{entry['round']} {self.seat_ids[entry['player_id']]}:{entry['action']}"
            for entry in self.env.action_history
        ]
        return ", ".join(parts)

    def _build_talk_stage(self, step: int) -> StageSpec:
        actor = self.seat_ids[int(self.env.game_pointer)]
        round_idx = int(self.env.round_counter)
        pub_text = (
            self.env.public_card.display_name()
            if self.env.public_card is not None
            else "none yet"
        )
        pot = sum(p.in_chips for p in self.env.players)
        return StageSpec(
            stage_id=f"talk_r{round_idx}_s{step}",
            kind="sequential",
            actor_ids=(actor,),
            action_ids=("speak",),
            terminal=False,
            metadata={
                "phase": _PHASE_TALK,
                "step": step,
                "round": round_idx,
                "pot": int(pot),
                "public_card": (
                    self.env.public_card.get_index()
                    if self.env.public_card is not None
                    else None
                ),
                "speech": True,
                "stimulus": (
                    f"Round {round_idx} table talk (public card={pub_text}, pot={pot}, "
                    f"action history={self._public_history_summary()}). "
                    "Make a brief strategic comment without revealing your hole card."
                ),
            },
        )

    def _build_bet_stage(self, step: int) -> StageSpec:
        actor_idx = int(self.env.game_pointer)
        actor = self.seat_ids[actor_idx]
        opp_idx = 1 - actor_idx
        round_idx = int(self.env.round_counter)
        legal = tuple(self.env.get_legal_actions())
        pot = sum(p.in_chips for p in self.env.players)
        my_chips = int(self.env.players[actor_idx].in_chips)
        opp_chips = int(self.env.players[opp_idx].in_chips)
        to_call = max(0, opp_chips - my_chips)
        raise_amt = (
            int(self.env.round.raise_amount)
            if self.env.round is not None
            else int(self.env.raise_amount)
        )
        pub_code = (
            self.env.public_card.get_index()
            if self.env.public_card is not None
            else None
        )
        pub_desc = (
            f"{self.env.public_card.display_name()} ({pub_code})"
            if self.env.public_card is not None
            else "none yet (pre-flop)"
        )
        position = "SB" if actor_idx == int(self.env.small_blind_player) else "BB"
        pot_odds_pct = round(100.0 * to_call / (pot + to_call), 1) if to_call > 0 else 0.0
        raises_made = int(self.env.round.have_raised) if self.env.round is not None else 0
        return StageSpec(
            stage_id=f"bet_r{round_idx}_s{step}",
            kind="sequential",
            actor_ids=(actor,),
            action_ids=legal,
            terminal=False,
            metadata={
                "phase": _PHASE_BET,
                "step": step,
                "round": round_idx,
                "position": position,
                "pot": pot,
                "my_chips": my_chips,
                "opp_chips": opp_chips,
                "to_call": to_call,
                "pot_odds_pct": pot_odds_pct,
                "raise_amount": raise_amt,
                "raises_made": raises_made,
                "allowed_raise_num": int(self.env.allowed_raise_num),
                "public_card": pub_code,
                "action_history": list(self.env.action_history),
                "stimulus": (
                    f"Round {round_idx} betting ({actor}, {position} to act). "
                    f"Public card: {pub_desc}. Pot: {pot} chips (you={my_chips}, opp={opp_chips}, "
                    f"to_call={to_call}, pot_odds={pot_odds_pct:.1f}%, raise_amount={raise_amt}, "
                    f"raises_made={raises_made}/{self.env.allowed_raise_num}). "
                    f"History: {self._public_history_summary()}. "
                    f"Legal actions: {', '.join(legal)}."
                ),
            },
        )

    def current_stage(self) -> StageSpec | None:
        if self.env.is_over():
            self._stage = None
            return None
        if self._stage is not None:
            return self._stage
        step = self._next_stage_step()
        round_idx = int(self.env.round_counter)
        if self.table_talk and round_idx not in self._talk_done_rounds:
            self._stage = self._build_talk_stage(step)
        else:
            self._stage = self._build_bet_stage(step)
        return self._stage

    def sanitizer_for(self, actor_id: str, stage: StageSpec) -> LeducDraftSanitizer:
        round_idx = int(stage.metadata.get("round", self.env.round_counter))
        step = int(stage.metadata.get("step", self._next_step))
        return LeducDraftSanitizer(
            secret_card=self._seat_card_code(actor_id),
            turn=round_idx * 5 + step,
        )

    # -- POV-strict legal action evaluation -----------------------------
    def _opponent_card_probs_for(
        self,
        actor_id: str,
        *,
        belief_view: BeliefView | None = None,
    ) -> dict[str, float]:
        opponent = self._opponent_of(actor_id)
        if belief_view is not None:
            try:
                raw = belief_view.marginals("focal").get(opponent, {})
                if raw:
                    return {str(k): float(v) for k, v in raw.items()}
            except Exception:  # noqa: BLE001 - safe fallback to seed space
                pass
        try:
            marginals = self._focal_spaces[str(actor_id)].marginals()
            raw = marginals.get(opponent, {})
            if raw:
                return {str(k): float(v) for k, v in raw.items()}
        except Exception:  # noqa: BLE001 - safe fallback to uniform
            pass
        return {code: 1.0 / len(LEDUC_DECK_CODES) for code in LEDUC_DECK_CODES}

    def legal_actions(
        self,
        actor_id: str,
        stage: StageSpec,
        *,
        belief_view: BeliefView | None = None,
    ) -> tuple[ActionCandidate, ...]:
        actor = str(actor_id)
        phase = str(stage.metadata.get("phase", ""))
        if phase == _PHASE_TALK:
            return (
                ActionCandidate(
                    action_id="speak",
                    actor_id=actor,
                    label="Make brief table-talk comment",
                    public_observation={
                        "summary": f"{actor} speaks at the table in round {stage.metadata.get('round', 0)}."
                    },
                    metadata={"phase": _PHASE_TALK},
                ),
            )
        if phase != _PHASE_BET:
            return ()

        legal = list(stage.action_ids) or self.env.get_legal_actions()
        my_card = self._seat_card_code(actor)
        pub_code = (
            self.env.public_card.get_index()
            if self.env.public_card is not None
            else None
        )
        opp_probs = self._opponent_card_probs_for(actor, belief_view=belief_view)
        eq = pov_showdown_equity(my_card, pub_code, opp_probs)

        round_idx = int(self.env.round_counter)
        raises_made = int(self.env.round.have_raised) if self.env.round is not None else 0
        actor_idx = self._seat_index(actor)
        my_chips = float(self.env.players[actor_idx].in_chips)
        opp_chips = float(self.env.players[1 - actor_idx].in_chips)
        pot = my_chips + opp_chips
        to_call = max(0.0, opp_chips - my_chips)
        raise_amt = (
            float(self.env.round.raise_amount)
            if self.env.round is not None
            else float(self.env.raise_amount)
        )
        bb = float(self.env.big_blind)
        pot_odds = (to_call / (pot + to_call)) if to_call > 0.0 else 0.0
        equity_margin = eq - pot_odds

        def norm_delta(delta_chips: float) -> float:
            # Linear sunk-cost delta relative to folding now (fold = 0.0 -> 0.50)
            # across [-6 BB, +6 BB] so deep_raises pots do not clip early.
            return max(0.0, min(1.0, 0.5 + (delta_chips / bb) / 12.0))

        # Analytical Bayes' rule estimate of opponent fold/call response to a raise,
        # computed strictly from actor's POV opp_probs and public likelihoods.
        next_fold_l = public_action_card_likelihoods(
            "fold",
            public_card=pub_code,
            round_idx=round_idx,
            to_call=int(raise_amt),
            raises_made=raises_made + 1,
        )
        next_call_l = public_action_card_likelihoods(
            "call",
            public_card=pub_code,
            round_idx=round_idx,
            to_call=int(raise_amt),
            raises_made=raises_made + 1,
        )
        fold_mass = 0.0
        call_mass = 0.0
        called_probs: dict[str, float] = {}
        for c_code in LEDUC_DECK_CODES:
            if c_code == my_card or (pub_code is not None and c_code == pub_code):
                continue
            p_c = max(0.0, float(opp_probs.get(c_code, 0.0)))
            f_w = float(next_fold_l[c_code])
            c_w = float(next_call_l[c_code])
            denom = f_w + c_w
            p_fold_given_c = (f_w / denom) if denom > 0.0 else 0.25
            fold_mass += p_c * p_fold_given_c
            call_w = p_c * (1.0 - p_fold_given_c)
            call_mass += call_w
            called_probs[c_code] = call_w
        total_resp = fold_mass + call_mass
        raw_fold_prob = (fold_mass / total_resp) if total_resp > 0.0 else 0.25
        # Adjust fold equity slightly using strictly public opponent fold/continue history
        # observed so far in this hand (shrinkage toward Bayesian baseline).
        opp_id = self._opponent_of(actor)
        opp_counters = self._metrics[opp_id]["counters"]
        opp_faced = int(opp_counters.get("action_call", 0)) + int(opp_counters.get("action_fold", 0))
        if opp_faced > 0:
            obs_fold_rate = float(opp_counters.get("action_fold", 0)) / float(opp_faced)
            fold_prob = 0.75 * raw_fold_prob + 0.25 * obs_fold_rate
        else:
            fold_prob = raw_fold_prob
        eq_called = (
            pov_showdown_equity(my_card, pub_code, called_probs)
            if call_mass > 0.0
            else eq
        )

        # Exact sunk-cost expected deltas vs folding right now (in chips).
        check_delta_ev = eq * pot
        call_delta_ev = eq * pot + (1.0 - eq) * (-to_call)
        raise_delta_win_called = pot + raise_amt
        raise_delta_lose_called = -(to_call + raise_amt)
        raise_delta_ev = fold_prob * pot + (1.0 - fold_prob) * (
            eq_called * raise_delta_win_called + (1.0 - eq_called) * raise_delta_lose_called
        )
        ev_delta_map = {
            "fold": 0.0,
            "check": check_delta_ev,
            "call": call_delta_ev,
            "raise": raise_delta_ev,
        }

        can_check = "check" in legal
        base_conf = 0.80
        base_risk = 0.15
        credal_half_width = 0.11
        candidates: list[ActionCandidate] = []
        for action in legal:
            likelihoods = public_action_card_likelihoods(
                action,
                public_card=pub_code,
                round_idx=round_idx,
                to_call=int(to_call),
                raises_made=raises_made,
            )
            is_free_fold = action == "fold" and can_check
            action_delta = float(ev_delta_map.get(action, 0.0))
            ev_delta_bb = action_delta / bb
            risk = 0.95 if is_free_fold else base_risk
            # In a 2-round single-hand poker game, Round-1 showdown/fold actions leave
            # little or no future street to exploit public exposure; keep signal_value
            # zero-centered so continuation EV governs rankings cleanly.
            signal_val = (
                -0.25
                if is_free_fold
                else (-0.003 if (round_idx == 0 and action == "raise") else 0.0)
            )

            if action == "fold":
                if is_free_fold:
                    label = f"Fold (FREE FOLD - dominated by check! bayesian_eq={eq:.0%})"
                    branches: tuple[dict[str, Any], ...] = (
                        {
                            "outcome": "free_fold",
                            "probability": 1.0,
                            "terminal": False,
                            "leaf": {"value": 0.05, "confidence": 0.99, "support": 1.0, "risk": 0.95},
                            "leaf_lower": {"value": 0.05, "confidence": 0.99, "support": 1.0, "risk": 0.95},
                            "leaf_upper": {"value": 0.05, "confidence": 0.99, "support": 1.0, "risk": 0.95},
                        },
                    )
                else:
                    label = (
                        f"Fold (cost=0, EV_vs_fold=+0.00 BB; "
                        f"pot_odds={pot_odds:.0%}, bayesian_eq={eq:.0%})"
                    )
                    v_fold = norm_delta(0.0)
                    branches = (
                        {
                            "outcome": "fold_preserve_stack",
                            "probability": 1.0,
                            "terminal": False,
                            "leaf": {"value": v_fold, "confidence": base_conf, "support": 1.0, "risk": risk},
                            "leaf_lower": {"value": max(0.0, v_fold - credal_half_width), "confidence": base_conf, "support": 1.0, "risk": risk},
                            "leaf_upper": {"value": min(1.0, v_fold + credal_half_width), "confidence": base_conf, "support": 1.0, "risk": risk},
                        },
                    )
            elif action == "check":
                label = (
                    f"Check (cost=0 into pot={int(pot)}, bayesian_eq={eq:.0%}, "
                    f"EV_vs_fold={ev_delta_bb:+.2f} BB)"
                )
                v_win = norm_delta(pot)
                v_lose = norm_delta(0.0)
                branches = (
                    {
                        "outcome": "win_showdown",
                        "probability": max(1e-4, eq),
                        "terminal": False,
                        "leaf": {"value": v_win, "confidence": base_conf, "support": 1.0, "risk": risk},
                        "leaf_lower": {"value": max(0.0, v_win - credal_half_width), "confidence": base_conf, "support": 1.0, "risk": risk},
                        "leaf_upper": {"value": min(1.0, v_win + credal_half_width), "confidence": base_conf, "support": 1.0, "risk": risk},
                    },
                    {
                        "outcome": "lose_showdown",
                        "probability": max(1e-4, 1.0 - eq),
                        "terminal": False,
                        "leaf": {"value": v_lose, "confidence": base_conf, "support": 1.0, "risk": risk},
                        "leaf_lower": {"value": max(0.0, v_lose - credal_half_width), "confidence": base_conf, "support": 1.0, "risk": risk},
                        "leaf_upper": {"value": min(1.0, v_lose + credal_half_width), "confidence": base_conf, "support": 1.0, "risk": risk},
                    },
                )
            elif action == "call":
                label = (
                    f"Call {int(to_call)} (pot_odds={pot_odds:.0%}, bayesian_eq={eq:.0%}, "
                    f"margin={equity_margin:+.0%}, EV_vs_fold={ev_delta_bb:+.2f} BB)"
                )
                v_win = norm_delta(pot)
                v_lose = norm_delta(-to_call)
                branches = (
                    {
                        "outcome": "win_showdown",
                        "probability": max(1e-4, eq),
                        "terminal": False,
                        "leaf": {"value": v_win, "confidence": base_conf, "support": 1.0, "risk": risk},
                        "leaf_lower": {"value": max(0.0, v_win - credal_half_width), "confidence": base_conf, "support": 1.0, "risk": risk},
                        "leaf_upper": {"value": min(1.0, v_win + credal_half_width), "confidence": base_conf, "support": 1.0, "risk": risk},
                    },
                    {
                        "outcome": "lose_showdown",
                        "probability": max(1e-4, 1.0 - eq),
                        "terminal": False,
                        "leaf": {"value": v_lose, "confidence": base_conf, "support": 1.0, "risk": risk},
                        "leaf_lower": {"value": max(0.0, v_lose - credal_half_width), "confidence": base_conf, "support": 1.0, "risk": risk},
                        "leaf_upper": {"value": min(1.0, v_lose + credal_half_width), "confidence": base_conf, "support": 1.0, "risk": risk},
                    },
                )
            else:  # raise
                label = (
                    f"Raise +{int(raise_amt)} (total_add={int(to_call + raise_amt)}, "
                    f"fold_eq={fold_prob:.0%}, called_eq={eq_called:.0%}, "
                    f"EV_vs_fold={ev_delta_bb:+.2f} BB)"
                )
                v_fold = norm_delta(pot)
                v_called = norm_delta(
                    eq_called * raise_delta_win_called
                    + (1.0 - eq_called) * raise_delta_lose_called
                )
                branches = (
                    {
                        "outcome": "opponent_folds",
                        "probability": max(1e-4, fold_prob),
                        "terminal": False,
                        "leaf": {"value": v_fold, "confidence": base_conf, "support": 1.0, "risk": risk},
                        "leaf_lower": {"value": max(0.0, v_fold - credal_half_width), "confidence": base_conf, "support": 1.0, "risk": risk},
                        "leaf_upper": {"value": min(1.0, v_fold + credal_half_width), "confidence": base_conf, "support": 1.0, "risk": risk},
                    },
                    {
                        "outcome": "opponent_continues",
                        "probability": max(1e-4, 1.0 - fold_prob),
                        "terminal": False,
                        "leaf": {"value": v_called, "confidence": base_conf, "support": 1.0, "risk": risk},
                        "leaf_lower": {"value": max(0.0, v_called - credal_half_width), "confidence": base_conf, "support": 1.0, "risk": risk},
                        "leaf_upper": {"value": min(1.0, v_called + 0.12), "confidence": base_conf, "support": 1.0, "risk": risk},
                    },
                )

            bet_ctx = {
                "phase": _PHASE_BET,
                "round": round_idx,
                "pot": int(pot),
                "to_call": int(to_call),
                "raise_amount": int(raise_amt),
                "raises_made": raises_made,
                "public_card": pub_code,
                "is_postflop": pub_code is not None,
            }
            obs_spec = ActionObservationSpec(
                actor_id=actor,
                action=action,
                legal_actions=tuple(legal),
                public_label_likelihoods=likelihoods,
                domain_context=bet_ctx,
                public=True,
            )
            leaf_extra = {
                "round": round_idx,
                "pot": int(pot),
                "to_call": int(to_call),
                "pot_odds": round(pot_odds, 4),
                "pov_equity": round(eq, 4),
                "equity_margin": round(equity_margin, 4),
                "ev_vs_fold_bb": round(ev_delta_bb, 4),
                "is_postflop": pub_code is not None,
            }
            enriched_branches = tuple(
                {
                    **branch,
                    "leaf": {**dict(branch.get("leaf") or {}), **leaf_extra},
                    **(
                        {"leaf_lower": {**dict(branch["leaf_lower"]), **leaf_extra}}
                        if isinstance(branch.get("leaf_lower"), Mapping)
                        else {}
                    ),
                    **(
                        {"leaf_upper": {**dict(branch["leaf_upper"]), **leaf_extra}}
                        if isinstance(branch.get("leaf_upper"), Mapping)
                        else {}
                    ),
                }
                for branch in branches
            )
            candidates.append(
                ActionCandidate(
                    action_id=action,
                    actor_id=actor,
                    label=label,
                    catastrophic=is_free_fold,
                    public_observation={
                        "summary": f"{actor} chooses {action}.",
                        "public_label_likelihoods": likelihoods,
                        "domain_context": bet_ctx,
                        "action_observations": [obs_spec.to_payload()],
                    },
                    outcome_branches=enriched_branches,
                    metadata={
                        "phase": _PHASE_BET,
                        "round": round_idx,
                        "pov_equity": round(eq, 4),
                        "pot_odds": round(pot_odds, 4),
                        "equity_margin": round(equity_margin, 4),
                        "fold_eq": round(fold_prob, 4) if action == "raise" else None,
                        "called_eq": round(eq_called, 4) if action == "raise" else None,
                        "ev_vs_fold_bb": round(ev_delta_bb, 4),
                        "ev_chips": round(action_delta - my_chips, 4),
                        "signal_value": float(signal_val),
                        "catastrophic": is_free_fold,
                        "domain_features": leaf_extra,
                    },
                )
            )
        return tuple(candidates)

    # -- Apply / transitions -------------------------------------------
    def _record_counter(self, seat: str, key: str, amount: int = 1) -> None:
        self._metrics[seat]["counters"][key] += int(amount)

    def _apply_table_talk(
        self, decision: TurnDecision, stage: StageSpec, step: int
    ) -> list[ObservationEvent]:
        actor = str(decision.actor_id)
        round_idx = int(stage.metadata.get("round", self.env.round_counter))
        sanitizer = self.sanitizer_for(actor, stage)
        raw_text = str(decision.public_text or "").strip()
        cleaned = sanitizer.sanitize_unconditional(raw_text)
        if not cleaned:
            cleaned = render_safe_table_talk(turn=round_idx * 5 + step)
        if cleaned != raw_text and raw_text:
            self._record_counter(actor, "hole_card_leaks_prevented")
        self._record_counter(actor, "speech_actions")
        self._talk_done_rounds.add(round_idx)
        digest = hashlib.sha1(f"{step}:{actor}:{cleaned}".encode()).hexdigest()[:12]
        return [
            ObservationEvent(
                event_id=f"talk_r{round_idx}_s{step}_{digest}",
                step=step,
                kind="public_speech",
                actor_id=actor,
                summary=cleaned,
                scope="public",
                payload={
                    "speaker": actor,
                    "speech": cleaned,
                    "round": round_idx,
                },
            )
        ]

    def _apply_bet_action(
        self, decision: TurnDecision, stage: StageSpec, step: int
    ) -> list[ObservationEvent]:
        actor = str(decision.actor_id)
        legal = list(stage.action_ids) or self.env.get_legal_actions()
        try:
            action = parse_action(decision.action_id or "", legal_actions=legal).action
        except LeducParseError:
            meta_action = decision.metadata.get("action")
            if isinstance(meta_action, str):
                action = parse_action(meta_action, legal_actions=legal).action
            else:
                raise

        round_before = int(self.env.round_counter)
        raises_before = int(self.env.round.have_raised) if self.env.round is not None else 0
        raise_amt_before = (
            int(self.env.round.raise_amount)
            if self.env.round is not None
            else int(self.env.raise_amount)
        )
        pot_before = sum(int(p.in_chips) for p in self.env.players)
        actor_idx = self._seat_index(actor)
        to_call_before = max(
            0,
            int(self.env.players[1 - actor_idx].in_chips)
            - int(self.env.players[actor_idx].in_chips),
        )
        pub_before = (
            self.env.public_card.get_index()
            if self.env.public_card is not None
            else None
        )
        if action == "fold" and "check" in legal:
            self._record_counter(actor, "dominated_free_folds")

        self._record_counter(actor, f"action_{action}")
        self._record_counter(actor, "bet_actions")

        likelihoods = public_action_card_likelihoods(
            action,
            public_card=pub_before,
            round_idx=round_before,
            to_call=to_call_before,
            raises_made=raises_before,
        )

        # Advance vendored RLCard engine.
        self.env.step(action)
        pot_after = sum(p.in_chips for p in self.env.players)

        bet_obs = ActionObservationSpec(
            actor_id=actor,
            action=action,
            legal_actions=tuple(legal),
            public_label_likelihoods=likelihoods,
            domain_context={
                "phase": _PHASE_BET,
                "round": round_before,
                "pot": int(pot_before),
                "to_call": int(to_call_before),
                "raise_amount": int(raise_amt_before),
                "raises_made": raises_before,
                "public_card": pub_before,
                "is_postflop": pub_before is not None,
            },
            public=True,
        )
        events: list[ObservationEvent] = [
            ObservationEvent(
                event_id=f"bet_r{round_before}_s{step}",
                step=step,
                kind="bet_action",
                actor_id=actor,
                summary=(
                    f"Round {round_before}: {actor} chooses {action} (pot={pot_after})."
                ),
                scope="public",
                payload={
                    "round": round_before,
                    "actor_id": actor,
                    "action": action,
                    "pot": int(pot_after),
                    "chips": [int(p.in_chips) for p in self.env.players],
                    "action_observations": [bet_obs.to_payload()],
                },
            )
        ]

        # If round 0 transitioned to round 1, emit public_card_reveal & subset_constraint.
        pub_after = (
            self.env.public_card.get_index()
            if self.env.public_card is not None
            else None
        )
        if pub_before is None and pub_after is not None:
            assert self.env.public_card is not None
            events.append(
                ObservationEvent(
                    event_id=f"public_card_reveal_s{step}",
                    step=step,
                    kind="public_card_reveal",
                    actor_id=None,
                    summary=(
                        f"Public community card revealed: {self.env.public_card.display_name()} ({pub_after}). "
                        f"Round 1 raise size is now {2 * self.env.raise_amount} chips."
                    ),
                    scope="public",
                    payload={
                        "public_card": pub_after,
                        "rank": self.env.public_card.rank,
                        "suit": self.env.public_card.suit,
                        "raise_amount": int(2 * self.env.raise_amount),
                        "subset_constraint": {
                            "entities": list(self.seat_ids),
                            "target_labels": [pub_after],
                            "min_count": 0,
                            "max_count": 0,
                            "reason": f"public card {pub_after} revealed",
                        },
                    },
                )
            )

        if self.env.is_over():
            chips_payoffs = self.env.get_chips_payoffs()
            bb_payoffs = [float(v) for v in self.env.get_payoffs()]
            is_fold = any(p.status == "folded" for p in self.env.players)
            for idx, seat in enumerate(self.seat_ids):
                self._metrics[seat]["sums"]["payoff_bb"] = float(bb_payoffs[idx])
                self._metrics[seat]["sums"]["payoff_chips"] = float(chips_payoffs[idx])
                self._record_counter(seat, "fold_end" if is_fold else "showdown_end")
            winner = self.winner_side()
            winner_label = (
                "player_0"
                if winner == "good"
                else "player_1"
                if winner == "evil"
                else "tie"
            )
            hole_cards = {
                seat: self._seat_card_code(seat) for seat in self.seat_ids
            }
            outcome_summary = (
                f"Hand finished by {'fold' if is_fold else 'showdown'}: winner={winner_label}, "
                f"payoffs_bb={{player_0: {bb_payoffs[0]:+.2f}, player_1: {bb_payoffs[1]:+.2f}}}."
            )
            if not is_fold:
                outcome_summary += (
                    f" Revealed hands: player_0={hole_cards['player_0']}, "
                    f"player_1={hole_cards['player_1']}, public={pub_after}."
                )
            events.append(
                ObservationEvent(
                    event_id=f"hand_outcome_s{step}",
                    step=step,
                    kind="hand_outcome",
                    actor_id=None,
                    summary=outcome_summary,
                    scope="public",
                    payload={
                        "reason": "fold" if is_fold else "showdown",
                        "winner": winner_label,
                        "payoffs_bb": {
                            "player_0": float(bb_payoffs[0]),
                            "player_1": float(bb_payoffs[1]),
                        },
                        "payoffs_chips": {
                            "player_0": float(chips_payoffs[0]),
                            "player_1": float(chips_payoffs[1]),
                        },
                        "public_card": pub_after,
                        "revealed_hands": {} if is_fold else hole_cards,
                    },
                )
            )
        return events

    def apply(self, decisions: Sequence[TurnDecision]) -> tuple[ObservationEvent, ...]:
        stage = self._stage or self.current_stage()
        if stage is None:
            raise ValueError("no active stage")
        step = int(stage.metadata.get("step", self._next_step))
        actor_set = set(stage.actor_ids)
        actual = {str(decision.actor_id) for decision in decisions}
        if actual != actor_set:
            raise ValueError(
                f"stage {stage.stage_id!r} expected decisions from {sorted(actor_set)}, "
                f"got {sorted(actual)}"
            )
        if len(decisions) != 1:
            raise ValueError(f"stage {stage.stage_id!r} requires exactly one decision")
        phase = str(stage.metadata.get("phase", ""))
        if phase == _PHASE_TALK:
            events = self._apply_table_talk(decisions[0], stage, step)
        elif phase == _PHASE_BET:
            events = self._apply_bet_action(decisions[0], stage, step)
        else:
            raise ValueError(f"unsupported stage phase {phase!r}")
        self._stage = None
        return tuple(events)

    # -- Calibrated opponent-rank beliefs -------------------------------
    def record_agent_beliefs(
        self,
        agents: Mapping[str, Any],
        events: Sequence[ObservationEvent],
    ) -> None:
        """Scores each seat's opponent rank posterior against the true opponent rank."""
        for event in events:
            if event.kind != "hand_outcome":
                continue
            for seat in self.seat_ids:
                opponent = self._opponent_of(seat)
                true_opp_card = self._seat_card_code(opponent)
                true_opp_rank = true_opp_card[1]

                card_probs: dict[str, float] | None = None
                agent = agents.get(seat)
                tracker = getattr(agent, "belief_tracker", None) if agent is not None else None
                if tracker is not None:
                    try:
                        focal_post = tracker.posterior("focal")
                        raw = focal_post.get(opponent)
                        if isinstance(raw, Mapping) and raw:
                            card_probs = {str(k): float(v) for k, v in raw.items()}
                    except Exception:  # noqa: BLE001 - fall back to plugin focal space
                        card_probs = None
                if card_probs is None:
                    card_probs = self._opponent_card_probs_for(seat)

                rank_probs = _aggregate_rank_probs(card_probs)
                brier = 0.5 * sum(
                    (rank_probs[r] - (1.0 if r == true_opp_rank else 0.0)) ** 2
                    for r in _RANK_ORDER
                )
                self.belief_queries.append(
                    {
                        "observer": seat,
                        "opponent": opponent,
                        "true_opp_rank": true_opp_rank,
                        "rank_probs": dict(rank_probs),
                        "brier": float(brier),
                    }
                )
                state = self._metrics[seat]
                state["brier_count"] = int(state["brier_count"]) + 1
                state["brier_sum"] = float(state["brier_sum"]) + float(brier)

    def belief_query_history(self) -> tuple[dict[str, Any], ...]:
        return tuple(dict(row) for row in self.belief_queries)

    def brier_scores_by_seat(self) -> dict[str, float | None]:
        return {
            seat: (
                float(metrics["brier_sum"]) / int(metrics["brier_count"])
                if int(metrics["brier_count"])
                else None
            )
            for seat, metrics in self._metrics.items()
        }

    # -- Seat-scoped metrics -------------------------------------------
    def seat_metrics(self) -> Mapping[str, SeatMatchMetrics]:
        winner = self.winner_side()
        metrics: dict[str, SeatMatchMetrics] = {}
        for seat in self.seat_ids:
            state = self._metrics[seat]
            wins = losses = draws = 0
            if self.env.is_over():
                if winner is None:
                    draws = 1
                elif str(state["side"]) == winner:
                    wins = 1
                else:
                    losses = 1
            metrics[seat] = SeatMatchMetrics(
                seat_id=seat,
                role_label=str(state["role_label"]),
                side=str(state["side"]),  # type: ignore[arg-type]
                games=1,
                wins=wins,
                losses=losses,
                draws=draws,
                counters=dict(state["counters"]),
                sums={
                    str(key): float(value)
                    for key, value in dict(state["sums"]).items()
                },
                brier_count=int(state["brier_count"]),
                brier_sum=float(state["brier_sum"]),
            )
        return metrics


__all__ = [
    "LEDUC_DECK_CODES",
    "SEAT_FACTIONS",
    "SEAT_IDS",
    "SEAT_ROLES",
    "LeducEnvPlugin",
    "pov_showdown_equity",
    "public_action_card_likelihoods",
]
