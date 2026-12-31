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

"""Leduc Hold'em ``EpisodeEnv``, ``HindsightEvaluatorEnv``, and ``SpeechPreviewEnv``."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from canonarc.tom import ConstraintSpace

from counterarc.core.channels import ChannelSpec, SeatOutcome, StageSpec, TurnDecision
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ActionLikelihoodOp,
    BeliefView,
    EpistemicSeed,
    GoalOption,
    HindsightTarget,
    ObservationEvent,
)
from counterarc.core.topology import GameTopology

from .appraisal import (
    DEFAULT_LEDUC_SCORING_CONFIG,
    LeducScoringConfig,
    build_bet_action_candidates,
    hindsight_action_utilities,
)
from .engine import ACTIONS, LEDUC_DECK_CODES, LeducholdemGame
from .epistemics import (
    SEAT_IDS,
    build_leduc_belief_spaces,
    opponent_card_probs_from_view,
    preview_table_talk_ops,
    public_action_card_likelihoods,
    public_card_removal_op,
)
from .presets import generate_presets
from .sanitizer import FACT_PREDICATES, LeducDraftSanitizer, render_safe_table_talk

SEAT_ROLES: dict[str, str] = {
    "player_0": "Seat 0",
    "player_1": "Seat 1",
}
SEAT_FACTIONS: dict[str, str] = {
    "player_0": "player_0",
    "player_1": "player_1",
}
FACTIONS: tuple[str, ...] = SEAT_IDS
UTILITY_UNIT = "bb"
BASELINE_UTILITY = 0.5
RAW_UTILITY_BOUNDS: tuple[float, float] = (-13.0, 13.0)
TABLE_TALK_CHANNEL_ID = "table_talk"

_PHASE_BET = "betting"
_PHASE_TALK = "table_talk"


@dataclass(frozen=True)
class _BetStepRecord:
    """Private snapshot recorded at each betting step for post-episode hindsight."""

    step: int
    actor_id: str
    legal_actions: tuple[str, ...]
    round_idx: int
    pot: float
    to_call: float
    raise_amount: float
    raises_made: int
    public_card: str | None
    big_blind: float


def _normalize_bet_token(raw: str | None) -> str | None:
    if not raw:
        return None
    token = str(raw).strip().casefold()
    if token.startswith("action:"):
        token = token.split(":", 1)[1].strip()
    if token == "bet":
        return "raise"
    if token in ACTIONS:
        return token
    return None


def _resolve_bet_action(
    decision: TurnDecision,
    legal: Sequence[str],
) -> str:
    allowed = {str(act).strip().casefold() for act in legal}
    for candidate in (decision.action_id, decision.metadata.get("action")):
        if isinstance(candidate, str):
            norm = _normalize_bet_token(candidate)
            if norm is not None and norm in allowed:
                return norm
    raise ValueError(
        f"Illegal Leduc betting action {decision.action_id!r}; legal={sorted(allowed)}"
    )


class LeducEnvPlugin:
    """CounterArc v2 ``EpisodeEnv`` wrapping ``datamllab/rlcard`` Leduc Hold'em.

    Also implements :class:`~counterarc.core.ports.HindsightEvaluatorEnv` and
    :class:`~counterarc.core.ports.SpeechPreviewEnv`.
    """

    name = "leduc"
    fact_predicates = FACT_PREDICATES

    def __init__(
        self,
        preset: Mapping[str, Any] | None = None,
        *,
        seed: int = 0,
        variant: str | None = None,
        table_talk: bool | None = None,
        scoring: LeducScoringConfig = DEFAULT_LEDUC_SCORING_CONFIG,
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
        self.scoring = scoring
        self.seat_ids: tuple[str, ...] = SEAT_IDS
        self._topology = self._build_topology()
        self.env: LeducholdemGame = LeducholdemGame.from_presets(
            self._preset, seed=self.seed
        )
        self._stage: StageSpec | None = None
        self._next_step: int = 1
        self._talk_done_rounds: set[tuple[int, str]] = set()
        self._bet_step_records: list[_BetStepRecord] = []
        self._initial_events: tuple[ObservationEvent, ...] = ()
        self._metrics: dict[str, dict[str, Any]] = {}
        self.public_space: ConstraintSpace
        self._focal_spaces: dict[str, ConstraintSpace]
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
    @staticmethod
    def _build_topology() -> GameTopology:
        return GameTopology(
            payoff_kind="zero_sum",
            factions=FACTIONS,
            seat_factions=dict(SEAT_FACTIONS),
            utility_unit=UTILITY_UNIT,
            baseline_utility=BASELINE_UTILITY,
            raw_utility_bounds=RAW_UTILITY_BOUNDS,
        )

    def topology(self) -> GameTopology:
        return self._topology

    def participants(self) -> tuple[str, ...]:
        return self.seat_ids

    @property
    def seat_count(self) -> int:
        return len(self.seat_ids)

    def seat_factions(self) -> dict[str, str]:
        return dict(self._topology.seat_factions)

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

    def winner_faction(self) -> str | None:
        """Returns the winning faction id, or ``None`` for a tie or live hand."""
        if not self.env.is_over():
            return None
        payoffs = self.env.get_payoffs()
        if float(payoffs[0]) > 0.0:
            return self.seat_ids[0]
        if float(payoffs[1]) > 0.0:
            return self.seat_ids[1]
        return None

    def is_terminal(self) -> bool:
        return bool(self.env.is_over())

    def reset(self, *, seed: int | None = None) -> None:
        effective_seed = self.seed if seed is None else int(seed)
        self.seed = effective_seed
        self._preset["seed"] = effective_seed
        self.env = LeducholdemGame.from_presets(self._preset, seed=effective_seed)
        self._stage = None
        self._next_step = 1
        self._talk_done_rounds = set()
        self._bet_step_records = []
        self._reset_episode_state()
        self._seed_initial_observations()
        self._seed_belief_spaces()

    def _reset_episode_state(self) -> None:
        self._metrics = {
            seat: {
                "role_label": SEAT_ROLES[seat],
                "faction": SEAT_FACTIONS[seat],
                "counters": Counter(),
                "sums": {},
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
            posted = (
                self.env.small_blind
                if idx == self.env.small_blind_player
                else self.env.big_blind
            )
            events.append(
                ObservationEvent(
                    event_id=f"seed_role_{seat}",
                    step=0,
                    kind="role_assignment",
                    actor_id=None,
                    summary=f"You are {seat} ({position}, posted {posted} chip(s)).",
                    scope="chain",
                    chain=(seat,),
                    metadata={
                        "seat": seat,
                        "player_id": idx,
                        "position": position,
                        "faction": SEAT_FACTIONS[seat],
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
                    metadata={
                        "card": code,
                        "rank": card.rank,
                        "suit": card.suit,
                        "secret_terms": [code, code[::-1], card.display_name()],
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
                metadata={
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

    def initial_observations(self) -> tuple[ObservationEvent, ...]:
        return self._initial_events

    def _seed_belief_spaces(self) -> None:
        seat_cards = {seat: self._seat_card_code(seat) for seat in self.seat_ids}
        self.public_space, self._focal_spaces = build_leduc_belief_spaces(
            self.seat_ids, seat_cards
        )

    def focal_space(self, seat_id: str) -> ConstraintSpace:
        return self._focal_spaces[str(seat_id)]

    def epistemic_seed(self, seat_id: str) -> EpistemicSeed:
        seat = str(seat_id)
        if seat not in self._focal_spaces:
            raise KeyError(f"unknown seat {seat!r}")
        return EpistemicSeed(
            public_space=self.public_space,
            focal_space=self._focal_spaces[seat],
            group_spaces=(),
            fact_predicates=FACT_PREDICATES,
        )

    def ground_truth_labels(self) -> Mapping[str, frozenset[str]]:
        """Score 3-rank equivalence classes (J, Q, K) rather than unobservable suits."""
        targets: dict[str, frozenset[str]] = {}
        for seat in self.seat_ids:
            card_code = self._seat_card_code(seat)
            rank = card_code[-1] if card_code else ""
            same_rank = (
                frozenset(code for code in LEDUC_DECK_CODES if code.endswith(rank))
                if rank
                else frozenset((card_code,))
            )
            targets[seat] = same_rank or frozenset((card_code,))
        return targets

    def communication_goals(
        self,
        actor_id: str,
        stage: StageSpec,
        *,
        belief_view: BeliefView | None = None,
    ) -> tuple[GoalOption, ...]:
        if stage.channel is None and stage.modality not in {"communication", "joint"}:
            return ()
        _ = (actor_id, belief_view)
        return (
            GoalOption(
                goal_id="project_table_pressure",
                description=(
                    "Frame uncertainty over betting strength without revealing your private hole card."
                ),
                public_plausibility=0.75,
                focal_utility=0.60,
            ),
            GoalOption(
                goal_id="pot_control_neutral",
                description=(
                    "Keep commentary neutral and focused strictly on public action history and board texture."
                ),
                public_plausibility=0.85,
                focal_utility=0.50,
            ),
        )

    # -- SpeechPreviewEnv ----------------------------------------------
    def preview_speech_ops(
        self,
        actor_id: str,
        stage: StageSpec,
        draft_text: str,
    ) -> tuple[ActionLikelihoodOp, ...]:
        """Translates candidate ``table_talk`` text into typed ``ActionLikelihoodOp``s."""
        phase = str(stage.domain_context.get("phase", ""))
        if stage.channel is None and phase != _PHASE_TALK:
            return ()
        actor = str(actor_id)
        round_idx = int(stage.domain_context.get("round", self.env.round_counter))
        channel_id = (
            stage.channel.channel_id
            if stage.channel is not None
            else TABLE_TALK_CHANNEL_ID
        )
        sanitizer = self.sanitizer_for(actor, stage)
        cleaned = sanitizer.sanitize_unconditional(draft_text)
        pub_code = (
            self.env.public_card.get_index()
            if self.env.public_card is not None
            else None
        )
        return preview_table_talk_ops(
            actor,
            cleaned,
            public_card=pub_code,
            round_idx=round_idx,
            channel_id=channel_id,
        )

    # -- HindsightEvaluatorEnv -----------------------------------------
    def hindsight_targets(self) -> HindsightTarget:
        """Returns omniscient showdown EV per action step against opponent's true hole card."""
        optimal_by_step: dict[int, str] = {}
        utilities_by_step: dict[int, dict[str, float]] = {}
        for rec in self._bet_step_records:
            my_card = self._seat_card_code(rec.actor_id)
            opp_card = self._seat_card_code(self._opponent_of(rec.actor_id))
            step_utils, best_action = hindsight_action_utilities(
                legal_actions=rec.legal_actions,
                my_card=my_card,
                opp_card=opp_card,
                public_card_at_step=rec.public_card,
                round_idx=rec.round_idx,
                pot=rec.pot,
                to_call=rec.to_call,
                raise_amount=rec.raise_amount,
                raises_made=rec.raises_made,
                big_blind=rec.big_blind,
                scoring=self.scoring,
            )
            if step_utils:
                utilities_by_step[rec.step] = step_utils
            if best_action:
                optimal_by_step[rec.step] = best_action
        entity_labels = {seat: self._seat_card_code(seat) for seat in self.seat_ids}
        return HindsightTarget(
            optimal_action_ids_by_step=optimal_by_step,
            true_action_utilities_by_step=utilities_by_step,
            entity_labels=entity_labels,
        )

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
            step=step,
            kind="sequential",
            modality="communication",
            actor_ids=(actor,),
            action_ids=("speak",),
            channel=ChannelSpec(
                channel_id=TABLE_TALK_CHANNEL_ID,
                scope="public",
            ),
            stimulus=(
                f"Round {round_idx} table talk (public card={pub_text}, pot={pot}, "
                f"action history={self._public_history_summary()}). "
                "Make a brief strategic comment without revealing your hole card."
            ),
            terminal=False,
            domain_context={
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
            step=step,
            kind="sequential",
            modality="action",
            actor_ids=(actor,),
            action_ids=legal,
            channel=None,
            stimulus=(
                f"Round {round_idx} betting ({actor}, {position} to act). "
                f"Public card: {pub_desc}. Pot: {pot} chips (you={my_chips}, opp={opp_chips}, "
                f"to_call={to_call}, pot_odds={pot_odds_pct:.1f}%, raise_amount={raise_amt}, "
                f"raises_made={raises_made}/{self.env.allowed_raise_num}). "
                f"History: {self._public_history_summary()}. "
                f"Legal actions: {', '.join(legal)}."
            ),
            terminal=False,
            domain_context={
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
        actor = self.seat_ids[int(self.env.game_pointer)]
        if self.table_talk and (round_idx, actor) not in self._talk_done_rounds:
            self._stage = self._build_talk_stage(step)
        else:
            self._stage = self._build_bet_stage(step)
        return self._stage

    def sanitizer_for(self, actor_id: str, stage: StageSpec) -> LeducDraftSanitizer:
        round_idx = int(stage.domain_context.get("round", self.env.round_counter))
        return LeducDraftSanitizer(
            secret_card=self._seat_card_code(actor_id),
            turn=round_idx * 5 + int(stage.step),
        )

    def advance_chance(self, stage: StageSpec) -> tuple[ObservationEvent, ...]:
        _ = stage
        return ()

    # -- POV-strict legal action evaluation -----------------------------
    def legal_actions(
        self,
        actor_id: str,
        stage: StageSpec,
        *,
        belief_view: BeliefView | None = None,
    ) -> tuple[ActionCandidate, ...]:
        actor = str(actor_id)
        phase = str(stage.domain_context.get("phase", ""))
        if stage.channel is not None or phase == _PHASE_TALK:
            round_idx = int(stage.domain_context.get("round", 0))
            return (
                ActionCandidate(
                    action_id="speak",
                    actor_id=actor,
                    label="Make brief table-talk comment",
                    domain_features={
                        "phase": _PHASE_TALK,
                        "round": round_idx,
                        "step": int(stage.step),
                    },
                ),
            )
        if phase != _PHASE_BET:
            return ()

        legal = list(stage.action_ids) or self.env.get_legal_actions()
        opp_id = self._opponent_of(actor)
        my_card = self._seat_card_code(actor)
        pub_code = (
            self.env.public_card.get_index()
            if self.env.public_card is not None
            else None
        )
        opp_probs = opponent_card_probs_from_view(
            actor,
            opp_id,
            belief_view=belief_view,
            fallback_space=self._focal_spaces.get(actor),
        )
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
        raises_made = int(self.env.round.have_raised) if self.env.round is not None else 0
        r1_checks = sum(
            1
            for h in self.env.action_history
            if h.get("round") == 1 and h.get("action") == "check"
        )
        opp_counters = self._metrics[opp_id]["counters"]
        return build_bet_action_candidates(
            actor_id=actor,
            opponent_id=opp_id,
            legal_actions=legal,
            my_card=my_card,
            public_card=pub_code,
            opp_probs=opp_probs,
            round_idx=int(self.env.round_counter),
            pot=pot,
            to_call=to_call,
            raise_amount=raise_amt,
            raises_made=raises_made,
            big_blind=float(self.env.big_blind),
            r1_checks=r1_checks,
            opp_call_count=int(opp_counters.get("action_call", 0)),
            opp_fold_count=int(opp_counters.get("action_fold", 0)),
            scoring=self.scoring,
        )

    # -- Apply / transitions -------------------------------------------
    def _record_counter(self, seat: str, key: str, amount: int = 1) -> None:
        self._metrics[seat]["counters"][key] += int(amount)

    def _apply_table_talk(
        self, decision: TurnDecision, stage: StageSpec, step: int
    ) -> list[ObservationEvent]:
        actor = str(decision.actor_id)
        round_idx = int(stage.domain_context.get("round", self.env.round_counter))
        sanitizer = self.sanitizer_for(actor, stage)
        raw_text = str(decision.utterance.text if decision.utterance is not None else "").strip()
        cleaned = sanitizer.sanitize_unconditional(raw_text)
        if not cleaned:
            cleaned = render_safe_table_talk(turn=round_idx * 5 + step)
        if cleaned != raw_text and raw_text:
            self._record_counter(actor, "hole_card_leaks_prevented")
        self._record_counter(actor, "speech_actions")
        self._talk_done_rounds.add((round_idx, actor))
        channel_id = (
            stage.channel.channel_id
            if stage.channel is not None
            else TABLE_TALK_CHANNEL_ID
        )
        pub_code = (
            self.env.public_card.get_index()
            if self.env.public_card is not None
            else None
        )
        speech_ops = preview_table_talk_ops(
            actor,
            cleaned,
            public_card=pub_code,
            round_idx=round_idx,
            channel_id=channel_id,
        )
        digest = hashlib.sha1(f"{step}:{actor}:{cleaned}".encode()).hexdigest()[:12]
        return [
            ObservationEvent(
                event_id=f"talk_r{round_idx}_s{step}_{digest}",
                step=step,
                kind="public_speech",
                actor_id=actor,
                summary=cleaned,
                scope="public",
                channel_id=channel_id,
                utterance_text=cleaned,
                epistemic_ops=speech_ops,
                metadata={
                    "speaker": actor,
                    "speech": cleaned,
                    "round": round_idx,
                    "channel_id": channel_id,
                },
            )
        ]

    def _apply_bet_action(
        self, decision: TurnDecision, stage: StageSpec, step: int
    ) -> list[ObservationEvent]:
        actor = str(decision.actor_id)
        legal = tuple(stage.action_ids) or tuple(self.env.get_legal_actions())
        action = _resolve_bet_action(decision, legal)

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

        self._bet_step_records.append(
            _BetStepRecord(
                step=int(step),
                actor_id=actor,
                legal_actions=legal,
                round_idx=round_before,
                pot=float(pot_before),
                to_call=float(to_call_before),
                raise_amount=float(raise_amt_before),
                raises_made=raises_before,
                public_card=pub_before,
                big_blind=float(self.env.big_blind),
            )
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

        action_op = ActionLikelihoodOp(
            actor_id=actor,
            action=action,
            legal_actions=legal,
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
            scope="public",
        )
        events: list[ObservationEvent] = [
            ObservationEvent(
                event_id=f"bet_r{round_before}_s{step}",
                step=step,
                kind="bet_action",
                actor_id=actor,
                summary=f"Round {round_before}: {actor} chooses {action} (pot={pot_after}).",
                scope="public",
                epistemic_ops=(action_op,),
                metadata={
                    "round": round_before,
                    "actor_id": actor,
                    "action": action,
                    "pot": int(pot_after),
                    "chips": [int(p.in_chips) for p in self.env.players],
                },
            )
        ]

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
                    epistemic_ops=(public_card_removal_op(self.seat_ids, pub_after),),
                    metadata={
                        "public_card": pub_after,
                        "rank": self.env.public_card.rank,
                        "suit": self.env.public_card.suit,
                        "raise_amount": int(2 * self.env.raise_amount),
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
            winner = self.winner_faction()
            winner_label = winner if winner is not None else "tie"
            hole_cards = {seat: self._seat_card_code(seat) for seat in self.seat_ids}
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
                    metadata={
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
        step = int(stage.step)
        actor_set = set(stage.actor_ids)
        actual = {str(decision.actor_id) for decision in decisions}
        if actual != actor_set:
            raise ValueError(
                f"stage {stage.stage_id!r} expected decisions from {sorted(actor_set)}, "
                f"got {sorted(actual)}"
            )
        if len(decisions) != 1:
            raise ValueError(f"stage {stage.stage_id!r} requires exactly one decision")
        phase = str(stage.domain_context.get("phase", ""))
        if stage.channel is not None or phase == _PHASE_TALK:
            events = self._apply_table_talk(decisions[0], stage, step)
        elif phase == _PHASE_BET:
            events = self._apply_bet_action(decisions[0], stage, step)
        else:
            raise ValueError(f"unsupported stage phase {phase!r}")
        self._stage = None
        return tuple(events)

    # -- Seat-scoped outcomes ------------------------------------------
    def seat_outcomes(self) -> Mapping[str, SeatOutcome]:
        over = bool(self.env.is_over())
        winner = self.winner_faction()
        payoffs = [float(v) for v in self.env.get_payoffs()] if over else [0.0, 0.0]
        chips = [float(v) for v in self.env.get_chips_payoffs()] if over else [0.0, 0.0]
        outcomes: dict[str, SeatOutcome] = {}
        for idx, seat in enumerate(self.seat_ids):
            state = self._metrics[seat]
            raw_utility = float(payoffs[idx])
            if over:
                state["sums"]["payoff_bb"] = raw_utility
                state["sums"]["payoff_chips"] = float(chips[idx])
            wins = losses = draws = 0
            if over:
                if raw_utility > 0.0:
                    wins = 1
                elif raw_utility < 0.0:
                    losses = 1
                else:
                    draws = 1
            elif winner is not None:
                wins = 1 if winner == seat else 0
                losses = 1 if winner != seat else 0
            outcomes[seat] = SeatOutcome(
                seat_id=seat,
                faction_id=self._topology.faction_of(seat),
                role_label=str(state["role_label"]),
                raw_utility=raw_utility,
                normalized_utility=self._topology.normalize_utility(raw_utility),
                games=1,
                wins=wins,
                losses=losses,
                draws=draws,
                counters={
                    str(key): int(value)
                    for key, value in dict(state["counters"]).items()
                },
                sums={
                    str(key): float(value)
                    for key, value in dict(state["sums"]).items()
                },
                brier_count=0,
                brier_sum=0.0,
                log_loss_sum=0.0,
                ece=0.0,
            )
        return outcomes


__all__ = [
    "BASELINE_UTILITY",
    "FACTIONS",
    "LEDUC_DECK_CODES",
    "RAW_UTILITY_BOUNDS",
    "SEAT_FACTIONS",
    "SEAT_IDS",
    "SEAT_ROLES",
    "TABLE_TALK_CHANNEL_ID",
    "UTILITY_UNIT",
    "LeducEnvPlugin",
]
