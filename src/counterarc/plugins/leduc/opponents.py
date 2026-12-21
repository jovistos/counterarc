# Copyright (c) 2019 DATA Lab at Texas A&M University
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Baseline agents adapted from datamllab/rlcard:
#   Repository: https://github.com/datamllab/rlcard
#   Commit:     d7d0a957baf4cc7225a50522adb0164bf130a9d0
#   Upstream file: rlcard/models/leducholdem_rule_models.py
#     - LeducHoldemRuleAgentV1 (aggressive raise > call > check > fold)
#     - LeducHoldemRuleAgentV2 (note: upstream V2 checks hand[0] == 'K' even
#       though Card.get_index() returns suit+rank like 'SK'; corrected here to
#       check rank index hand[1] and upgraded with POV-strict pot-odds logic).
#   Paper: Zha et al. (2019), "RLCard: A Toolkit for Reinforcement Learning in
#          Card Games." arXiv:1910.04376.

"""Self-contained Leduc Hold'em baseline anchors for external cross-play.

* ``NaiveLeducOpponent`` / ``NaiveLeducParticipant`` provide deterministic
  offline baselines:
  - ``style="pot_odds"`` (default): POV-strict exact combinatorics equity vs
    pot odds, never folding when ``check`` is legal.
  - ``style="rlcard_v1"``: exact upstream ``LeducHoldemRuleAgentV1``.
* ``FlatTranscriptLeducOpponent`` / ``FlatTranscriptLeducParticipant`` (``A0``)
  wrap a flat rolling transcript LLM prompt without CounterArc's belief engine.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

from .cfr import get_solved_cfr, leduc_infoset_key
from .engine import Card
from .plugin import pov_showdown_equity
from .sanitizer import LeducDraftSanitizer, render_safe_table_talk
from .schemas import LeducParseError, parse_action

_SYSTEM_BASE = (
    "You are playing 2-player Leduc Hold'em Poker. The deck has 6 cards: "
    "J, Q, K of Spades and Hearts. Each player receives 1 private hole card. "
    "Round 0 has blinds (SB=1, BB=2) and raise size 2; Round 1 reveals 1 public "
    "community card and doubles raise size to 4 (max 2 raises per round). "
    "Matching the public card rank makes a pair and beats any high card; "
    "otherwise K > Q > J, and ties split the pot."
)


class NaiveLeducOpponent:
    """Rule-based Leduc Hold'em baseline adapted from ``datamllab/rlcard``."""

    def __init__(
        self,
        *,
        style: str = "pot_odds",
        rng_seed: int = 0,
    ) -> None:
        self.style = str(style).strip().lower()
        if self.style not in {"pot_odds", "rlcard_v1"}:
            raise ValueError(
                f"Unknown NaiveLeducOpponent style {style!r}; expected 'pot_odds' or 'rlcard_v1'"
            )
        self._rng = random.Random(int(rng_seed))

    def choose_action(
        self,
        legal_actions: Sequence[str],
        *,
        hole_card: str | None = None,
        public_card: str | None = None,
        pot: int = 3,
        to_call: int = 0,
    ) -> str:
        legal = [str(a) for a in legal_actions]
        if not legal:
            raise ValueError("legal_actions must be non-empty")

        if self.style == "rlcard_v1":
            # Exact upstream rlcard/models/leducholdem_rule_models.py::LeducHoldemRuleAgentV1
            for preferred in ("raise", "call", "check", "fold"):
                if preferred in legal:
                    return preferred
            return legal[0]

        # style == "pot_odds": POV-strict combinatorics, fixing RLCard V2's hand[0]/hand[1] bug.
        if hole_card is None:
            for preferred in ("check", "call", "fold"):
                if preferred in legal:
                    return preferred
            return legal[0]

        card = Card.from_index(hole_card)
        rank = card.rank  # Explicitly index rank (hand[1] in RLCard suit+rank index).
        pub_rank = Card.from_index(public_card).rank if public_card is not None else None
        eq = pov_showdown_equity(card.get_index(), public_card)
        pot_odds = float(to_call) / float(pot + to_call) if to_call > 0 else 0.0

        has_pair = pub_rank is not None and rank == pub_rank
        if has_pair or (pub_rank is None and rank == "K"):
            for preferred in ("raise", "call", "check"):
                if preferred in legal:
                    return preferred
        if to_call <= 0:
            if eq >= 0.62 and "raise" in legal and self._rng.random() < 0.35:
                return "raise"
            if "check" in legal:
                return "check"
        else:
            if eq >= max(0.58, pot_odds + 0.16) and "raise" in legal and self._rng.random() < 0.30:
                return "raise"
            if eq >= pot_odds - 0.02 and "call" in legal:
                return "call"
            if "fold" in legal:
                return "fold"
        for preferred in ("check", "call", "fold"):
            if preferred in legal:
                return preferred
        return legal[0]


class NaiveLeducParticipant:
    """``AgentParticipant`` adapter wrapping :class:`NaiveLeducOpponent`."""

    def __init__(
        self,
        participant_id: str,
        opponent: NaiveLeducOpponent,
    ) -> None:
        self.participant_id = str(participant_id)
        self.opponent = opponent
        self._hole_card: str | None = None
        self._public_card: str | None = None

    @classmethod
    def for_seat(
        cls,
        seat_id: str,
        *,
        style: str = "pot_odds",
        rng_seed: int = 0,
    ) -> NaiveLeducParticipant:
        return cls(
            str(seat_id),
            NaiveLeducOpponent(style=style, rng_seed=rng_seed),
        )

    def observe(self, events: Sequence[Any]) -> None:
        for event in events:
            kind = str(getattr(event, "kind", ""))
            payload = getattr(event, "payload", None) or {}
            if kind == "private_hole_card" and isinstance(payload.get("card"), str):
                self._hole_card = str(payload["card"])
            elif kind == "public_card_reveal" and isinstance(payload.get("public_card"), str):
                self._public_card = str(payload["public_card"])

    def decide(
        self,
        stage: Any,
        legal_actions: Sequence[Any],
        *,
        context: Mapping[str, object] | None = None,
    ) -> Any:
        from counterarc.core.types import TurnDecision

        _ = context
        phase = str(stage.metadata.get("phase", ""))
        if phase == "table_talk":
            round_idx = int(stage.metadata.get("round", 0))
            step = int(stage.metadata.get("step", 0))
            return TurnDecision(
                actor_id=self.participant_id,
                stage_id=stage.stage_id,
                action_id="speak",
                public_text=render_safe_table_talk(turn=round_idx * 5 + step),
            )
        legal_ids = [str(candidate.action_id) for candidate in legal_actions]
        pub = stage.metadata.get("public_card", self._public_card)
        chosen = self.opponent.choose_action(
            legal_ids,
            hole_card=self._hole_card,
            public_card=str(pub) if pub is not None else None,
            pot=int(stage.metadata.get("pot", 3)),
            to_call=int(stage.metadata.get("to_call", 0)),
        )
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id=chosen,
            metadata={"action": chosen},
        )

    def finish_match(self, seat_metrics: Any) -> None:
        _ = seat_metrics


class FlatTranscriptLeducOpponent:
    """Flat-prompt LLM baseline (``A0``) without CounterArc belief tracking."""

    def __init__(
        self,
        *,
        client: Any,
        rng_seed: int = 0,
    ) -> None:
        self.client = client
        self._fallback = NaiveLeducOpponent(style="pot_odds", rng_seed=rng_seed)
        self.transcript: list[str] = []

    def observe_summary(self, summary: str) -> None:
        clean = str(summary or "").strip()
        if clean:
            self.transcript.append(clean)
            if len(self.transcript) > 40:
                del self.transcript[: len(self.transcript) - 40]

    def choose_action(
        self,
        legal_actions: Sequence[str],
        *,
        hole_card: str | None,
        public_card: str | None,
        round_idx: int,
        pot: int,
        to_call: int,
        raise_amount: int,
    ) -> str:
        if bool(getattr(self.client, "is_stub", False)) and getattr(
            self.client, "stub_responder", None
        ) is None:
            return self._fallback.choose_action(
                legal_actions,
                hole_card=hole_card,
                public_card=public_card,
                pot=pot,
                to_call=to_call,
            )
        history_block = "\n".join(self.transcript[-16:]) or "(none yet)"
        pub_str = public_card if public_card is not None else "none yet"
        prompt = (
            f"Round {round_idx}. Your private hole card: {hole_card}.\n"
            f"Public card: {pub_str}. Pot: {pot}, to_call: {to_call}, raise_amount: {raise_amount}.\n"
            f"Recent public log:\n{history_block}\n"
            f"Legal actions: {', '.join(legal_actions)}.\n"
            'Return strict JSON: {"action_id": "..."}.'
        )
        try:
            with self.client.stage("a0_leduc"):
                raw, _usage = self.client.call_json_api(
                    prompt, system_prompt=_SYSTEM_BASE, temperature=0.0
                )
            return parse_action(raw, legal_actions=legal_actions).action
        except (LeducParseError, Exception):  # noqa: BLE001 - safe fallback
            return self._fallback.choose_action(
                legal_actions,
                hole_card=hole_card,
                public_card=public_card,
                pot=pot,
                to_call=to_call,
            )

    def generate_table_talk(
        self,
        *,
        hole_card: str | None,
        public_card: str | None,
        round_idx: int,
        step: int,
    ) -> str:
        if bool(getattr(self.client, "is_stub", False)) and getattr(
            self.client, "stub_responder", None
        ) is None:
            return render_safe_table_talk(turn=round_idx * 5 + step)
        sanitizer = LeducDraftSanitizer(secret_card=hole_card, turn=round_idx * 5 + step)
        prompt = (
            f"Round {round_idx} table talk. Public card: {public_card or 'none'}.\n"
            "Write one short natural sentence of poker table talk without revealing your hole card.\n"
            'Return strict JSON: {"speech": "..."}.'
        )
        try:
            with self.client.stage("a0_leduc_talk"):
                raw, _usage = self.client.call_json_api(
                    prompt, system_prompt=_SYSTEM_BASE, temperature=0.4
                )
            import json

            parsed = json.loads(raw) if isinstance(raw, str) else {}
            speech = str(parsed.get("speech", "")).strip() if isinstance(parsed, Mapping) else ""
            return sanitizer.sanitize_unconditional(speech)
        except Exception:  # noqa: BLE001 - safe fallback
            return render_safe_table_talk(turn=round_idx * 5 + step)


class FlatTranscriptLeducParticipant:
    """``AgentParticipant`` adapter for the ``A0`` Leduc Hold'em LLM baseline."""

    def __init__(
        self,
        participant_id: str,
        opponent: FlatTranscriptLeducOpponent,
    ) -> None:
        self.participant_id = str(participant_id)
        self.opponent = opponent
        self._hole_card: str | None = None
        self._public_card: str | None = None

    @classmethod
    def for_seat(
        cls,
        seat_id: str,
        *,
        client: Any,
        rng_seed: int = 0,
    ) -> FlatTranscriptLeducParticipant:
        return cls(
            str(seat_id),
            FlatTranscriptLeducOpponent(client=client, rng_seed=rng_seed),
        )

    def observe(self, events: Sequence[Any]) -> None:
        for event in events:
            if getattr(event, "scope", "") == "public" and getattr(event, "summary", ""):
                self.opponent.observe_summary(str(event.summary))
            kind = str(getattr(event, "kind", ""))
            payload = getattr(event, "payload", None) or {}
            if kind == "private_hole_card" and isinstance(payload.get("card"), str):
                self._hole_card = str(payload["card"])
            elif kind == "public_card_reveal" and isinstance(payload.get("public_card"), str):
                self._public_card = str(payload["public_card"])

    def decide(
        self,
        stage: Any,
        legal_actions: Sequence[Any],
        *,
        context: Mapping[str, object] | None = None,
    ) -> Any:
        from counterarc.core.types import TurnDecision

        _ = context
        phase = str(stage.metadata.get("phase", ""))
        round_idx = int(stage.metadata.get("round", 0))
        if phase == "table_talk":
            step = int(stage.metadata.get("step", 0))
            speech = self.opponent.generate_table_talk(
                hole_card=self._hole_card,
                public_card=self._public_card,
                round_idx=round_idx,
                step=step,
            )
            return TurnDecision(
                actor_id=self.participant_id,
                stage_id=stage.stage_id,
                action_id="speak",
                public_text=speech,
            )
        legal_ids = [str(candidate.action_id) for candidate in legal_actions]
        pub = stage.metadata.get("public_card", self._public_card)
        chosen = self.opponent.choose_action(
            legal_ids,
            hole_card=self._hole_card,
            public_card=str(pub) if pub is not None else None,
            round_idx=round_idx,
            pot=int(stage.metadata.get("pot", 3)),
            to_call=int(stage.metadata.get("to_call", 0)),
            raise_amount=int(stage.metadata.get("raise_amount", 2)),
        )
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id=chosen,
            metadata={"action": chosen},
        )

    def finish_match(self, seat_metrics: Any) -> None:
        _ = seat_metrics


A0LeducOpponent = FlatTranscriptLeducOpponent


class CFRLeducOpponent:
    """Exact tabular CFR+ Nash equilibrium opponent for 2-player Leduc Hold'em.

    Tracks the canonical betting infoset strictly from public observations and
    its own hole card, sampling actions from the solved CFR+ average strategy
    so the policy is unexploitable (NashConv < 2 mbb/hand on standard rules).
    """

    def __init__(
        self,
        *,
        small_blind: int = 1,
        big_blind: int = 2,
        raise_amount: int = 2,
        allowed_raise_num: int = 2,
        iterations: int = 1200,
        rng_seed: int = 0,
    ) -> None:
        self.small_blind = int(small_blind)
        self.big_blind = int(big_blind)
        self.raise_amount = int(raise_amount)
        self.allowed_raise_num = int(allowed_raise_num)
        self.iterations = int(iterations)
        self._rng = random.Random(int(rng_seed))
        self._solver = get_solved_cfr(
            self.small_blind,
            self.big_blind,
            self.raise_amount,
            self.allowed_raise_num,
            self.iterations,
        )

    def _ensure_solver(self) -> Any:
        if (
            self._solver.small_blind != self.small_blind
            or self._solver.big_blind != self.big_blind
            or self._solver.raise_amount != self.raise_amount
            or self._solver.allowed_raise_num != self.allowed_raise_num
        ):
            self._solver = get_solved_cfr(
                self.small_blind,
                self.big_blind,
                self.raise_amount,
                self.allowed_raise_num,
                self.iterations,
            )
        return self._solver

    def action_probs(
        self,
        legal_actions: Sequence[str],
        *,
        is_sb: bool,
        hole_card: str,
        public_card: str | None,
        round_actions: tuple[tuple[str, ...], ...],
    ) -> dict[str, float]:
        hole_rank = Card.from_index(hole_card).rank
        pub_rank = Card.from_index(public_card).rank if public_card is not None else None
        key = leduc_infoset_key(
            is_sb=is_sb,
            hole_rank=hole_rank,
            public_rank=pub_rank,
            round_actions=round_actions,
        )
        return self._ensure_solver().action_probs(key, legal_actions)

    def choose_action(
        self,
        legal_actions: Sequence[str],
        *,
        is_sb: bool,
        hole_card: str | None,
        public_card: str | None,
        round_actions: tuple[tuple[str, ...], ...],
    ) -> str:
        legal = [str(a) for a in legal_actions]
        if not legal:
            raise ValueError("legal_actions must be non-empty")
        if hole_card is None:
            return legal[0]
        probs = self.action_probs(
            legal,
            is_sb=is_sb,
            hole_card=hole_card,
            public_card=public_card,
            round_actions=round_actions,
        )
        draw = self._rng.random()
        cumulative = 0.0
        for act in legal:
            cumulative += float(probs.get(act, 0.0))
            if draw <= cumulative:
                return act
        return legal[-1]


class CFRLeducParticipant:
    """``AgentParticipant`` adapter wrapping :class:`CFRLeducOpponent`."""

    def __init__(
        self,
        participant_id: str,
        opponent: CFRLeducOpponent,
    ) -> None:
        self.participant_id = str(participant_id)
        self.opponent = opponent
        self._hole_card: str | None = None
        self._public_card: str | None = None
        self._is_sb: bool = str(participant_id) == "player_0"
        self._round_actions: list[list[str]] = [[], []]

    @classmethod
    def for_seat(
        cls,
        seat_id: str,
        *,
        small_blind: int = 1,
        big_blind: int = 2,
        raise_amount: int = 2,
        allowed_raise_num: int = 2,
        iterations: int = 1200,
        rng_seed: int = 0,
    ) -> CFRLeducParticipant:
        return cls(
            str(seat_id),
            CFRLeducOpponent(
                small_blind=small_blind,
                big_blind=big_blind,
                raise_amount=raise_amount,
                allowed_raise_num=allowed_raise_num,
                iterations=iterations,
                rng_seed=rng_seed,
            ),
        )

    def observe(self, events: Sequence[Any]) -> None:
        for event in events:
            kind = str(getattr(event, "kind", ""))
            payload = getattr(event, "payload", None) or {}
            if kind == "hand_start":
                sb_seat = payload.get("small_blind_seat")
                if sb_seat is not None:
                    self._is_sb = str(sb_seat) == self.participant_id
                if "small_blind" in payload:
                    self.opponent.small_blind = int(payload["small_blind"])
                if "big_blind" in payload:
                    self.opponent.big_blind = int(payload["big_blind"])
                if "raise_amount" in payload:
                    self.opponent.raise_amount = int(payload["raise_amount"])
                if "allowed_raise_num" in payload:
                    self.opponent.allowed_raise_num = int(payload["allowed_raise_num"])
                self._round_actions = [[], []]
            elif kind == "private_hole_card" and isinstance(payload.get("card"), str):
                self._hole_card = str(payload["card"])
            elif kind == "public_card_reveal" and isinstance(payload.get("public_card"), str):
                self._public_card = str(payload["public_card"])
            elif kind == "bet_action":
                rnd = int(payload.get("round", 0))
                act = payload.get("action")
                if rnd in (0, 1) and isinstance(act, str):
                    self._round_actions[rnd].append(act)

    def decide(
        self,
        stage: Any,
        legal_actions: Sequence[Any],
        *,
        context: Mapping[str, object] | None = None,
    ) -> Any:
        from counterarc.core.types import TurnDecision

        _ = context
        phase = str(stage.metadata.get("phase", ""))
        round_idx = int(stage.metadata.get("round", 0))
        if phase == "table_talk":
            step = int(stage.metadata.get("step", 0))
            return TurnDecision(
                actor_id=self.participant_id,
                stage_id=stage.stage_id,
                action_id="speak",
                public_text=render_safe_table_talk(turn=round_idx * 5 + step),
            )
        legal_ids = [str(candidate.action_id) for candidate in legal_actions]
        pub = stage.metadata.get("public_card", self._public_card)
        if "allowed_raise_num" in stage.metadata:
            self.opponent.allowed_raise_num = int(stage.metadata["allowed_raise_num"])
        rounds: tuple[tuple[str, ...], ...] = (
            (tuple(self._round_actions[0]), tuple(self._round_actions[1]))
            if (round_idx >= 1 or self._round_actions[1])
            else (tuple(self._round_actions[0]),)
        )
        chosen = self.opponent.choose_action(
            legal_ids,
            is_sb=self._is_sb,
            hole_card=self._hole_card,
            public_card=str(pub) if pub is not None else None,
            round_actions=rounds,
        )
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id=chosen,
            metadata={"action": chosen},
        )

    def finish_match(self, seat_metrics: Any) -> None:
        _ = seat_metrics


__all__ = [
    "A0LeducOpponent",
    "CFRLeducOpponent",
    "CFRLeducParticipant",
    "FlatTranscriptLeducOpponent",
    "FlatTranscriptLeducParticipant",
    "NaiveLeducOpponent",
    "NaiveLeducParticipant",
]
