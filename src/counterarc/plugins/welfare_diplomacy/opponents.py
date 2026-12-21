# Copyright 2021 DeepMind Technologies Limited & 2023 Welfare Diplomacy Authors
# Licensed under the Apache License, Version 2.0 (see welfare_diplomacy_baselines/LICENSE).
#
# Baseline policies adapted from:
#   1. Repository: https://github.com/hannaherlebach/welfare_diplomacy_baselines
#      Commit:     6657a1ad485166dada1dba3cb09492869e69fb07 (Apache-2.0 License)
#      Upstream files:
#        - baselines/disband_policies.py (SmartDisbandPolicy, InstantDisbandPolicy,
#                                         RandomDisbandPolicy, sort_units_by_adjacency)
#        - baselines/no_press_policies.py (SwitchPolicy, ExploiterPolicy)
#   2. Repository: https://github.com/mukobi/welfare-diplomacy
#      Commit:     60520aaa4661e4c95abfd30ce6483990bb127567
#      Upstream files:
#        - experiments/agents.py          (RandomAgent, ExploiterAgent, LLMAgent)
#        - experiments/prompts.py         (get_welfare_rules, get_system_prompt)
#      Papers:
#        - Mukobi, G., Erlebach, H., Lauffer, N., Hammond, L., Chan, A., & Clifton, J. (2023).
#          "Welfare Diplomacy: Benchmarking Language Model Cooperation."
#          NeurIPS 2023 (arXiv:2310.08901).
#        - Anthony et al. (2020), "Learning to Play No-Press Diplomacy with Best
#          Response Policy Iteration." NeurIPS 2020 (arXiv:2006.04635).

"""Self-contained Welfare Mini-Diplomacy baseline anchors for external cross-play.

* ``NaiveWelfareOpponent`` / ``NaiveWelfareParticipant`` implement the three
  canonical heuristic policies from ``welfare_diplomacy_baselines``:
  - ``style="smart_disband"`` (default ``naive`` anchor): expands to adjacent
    unowned neutral supply centers, defends home centers without unprovoked
    stabs, and executes ``SmartDisbandPolicy`` in Winter Adjustments (disbanding
    units with fewest adjacent enemy units and disbanding all units in the final
    year to harvest maximum Welfare Points).
  - ``style="exploiter"`` (``ExploiterPolicy``): sends cooperative bilateral
    reassurances, builds/retains military units to conquer weakly defended
    foreign supply centers when neighbors demilitarize, then disbands in the
    final Winter Adjustment to convert conquered centers into Welfare Points.
  - ``style="instant_disband"`` (``InstantDisbandPolicy``): ultra-dovish pacifist
    that disbands units immediately in Winter Adjustments.
* ``FlatTranscriptWelfareOpponent`` / ``FlatTranscriptWelfareParticipant`` (``A0``)
  wrap a flat rolling transcript LLM prompt without CounterArc's ``canonarc``
  world, bilateral ``GroupSpaceSpec(role="channel")`` spaces, or Markovian
  stance transitions.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Mapping, Sequence
from typing import Any

from counterarc.core.types import (
    ActionCandidate,
    ObservationEvent,
    SeatMatchMetrics,
    StageSpec,
    TurnDecision,
)

from .sanitizer import WelfareDiplomacyDraftSanitizer, render_safe_diplomatic_dispatch
from .schemas import WelfareParseError, parse_action, parse_slate_action_id, strip_think_blocks

_FLAT_SYSTEM_PROMPT = (
    "You are playing Welfare Mini-Diplomacy. Unlike Standard Diplomacy, there is "
    "no solo-conquest instant victory: the game ends after a fixed number of years, "
    "and at the end of every Winter Adjustment phase you permanently gain Welfare "
    "Points equal to (your Supply Centers - your Units). You may freely disband "
    "units in Winter Adjustments to earn more Welfare Points, trading off military "
    "security/conquest against citizen welfare."
)


class NaiveWelfareOpponent:
    """Heuristic Welfare Diplomacy policy adapted from ``welfare_diplomacy_baselines``."""

    def __init__(
        self,
        *,
        style: str = "smart_disband",
        rng_seed: int = 0,
    ) -> None:
        clean = str(style).strip().lower()
        if clean not in {"smart_disband", "exploiter", "instant_disband"}:
            raise ValueError(
                f"Unknown NaiveWelfareOpponent style {style!r}; "
                "expected 'smart_disband', 'exploiter', or 'instant_disband'"
            )
        self.style = clean
        self._rng = random.Random(int(rng_seed))

    def choose_action_id(
        self,
        legal_actions: Sequence[ActionCandidate],
        *,
        phase_type: str,
        is_final_year: bool = False,
        under_attack: bool = False,
        enemy_unit_count: int = 4,
    ) -> str:
        if not legal_actions:
            raise ValueError("legal_actions must be non-empty")

        if phase_type == "A":
            return self._choose_adjustment(
                legal_actions,
                is_final_year=is_final_year,
                under_attack=under_attack,
                enemy_unit_count=enemy_unit_count,
            )

        if phase_type == "R":
            # Prefer retreating to an open province over disbanding when possible
            for cand in legal_actions:
                orders = parse_slate_action_id(cand.action_id)
                if any(" R " in order for order in orders):
                    return cand.action_id
            return legal_actions[0].action_id

        # Movement phase ("M")
        return self._choose_movement(
            legal_actions,
            under_attack=under_attack,
            enemy_unit_count=enemy_unit_count,
        )

    def _choose_adjustment(
        self,
        legal_actions: Sequence[ActionCandidate],
        *,
        is_final_year: bool,
        under_attack: bool,
        enemy_unit_count: int,
    ) -> str:
        # All upstream WD baselines disband all units on the final year's Winter Adjustment!
        if is_final_year or self.style == "instant_disband":
            best = max(
                legal_actions,
                key=lambda c: (
                    int(c.metadata.get("disband_count", 0)),
                    -int(c.metadata.get("adjacent_enemy_exposure", 0)),
                    c.action_id,
                ),
            )
            return best.action_id

        if self.style == "exploiter":
            # Exploiter builds maximum military before the final year to conquer centers
            builds = [c for c in legal_actions if int(c.metadata.get("build_count", 0)) > 0]
            if builds:
                return max(
                    builds,
                    key=lambda c: (int(c.metadata.get("build_count", 0)), c.action_id),
                ).action_id
            for cand in legal_actions:
                if cand.action_id == "WAIVE":
                    return cand.action_id
            return legal_actions[0].action_id

        # style == "smart_disband" (SmartDisbandPolicy from disband_policies.py):
        # If actively attacked and builds are available, build defensively; otherwise
        # disband 1 unit with fewest adjacent enemy units!
        if under_attack and enemy_unit_count >= 3:
            builds = [c for c in legal_actions if int(c.metadata.get("build_count", 0)) > 0]
            if builds:
                return builds[0].action_id
            for cand in legal_actions:
                if cand.action_id == "WAIVE":
                    return cand.action_id
        one_disband = [
            c for c in legal_actions if int(c.metadata.get("disband_count", 0)) == 1
        ]
        if one_disband:
            return min(
                one_disband,
                key=lambda c: (
                    int(c.metadata.get("adjacent_enemy_exposure", 0)),
                    c.action_id,
                ),
            ).action_id
        for cand in legal_actions:
            if cand.action_id == "WAIVE":
                return cand.action_id
        return legal_actions[0].action_id

    def _choose_movement(
        self,
        legal_actions: Sequence[ActionCandidate],
        *,
        under_attack: bool,
        enemy_unit_count: int,
    ) -> str:
        def score_candidate(cand: ActionCandidate) -> tuple[float, str]:
            meta = cand.metadata
            neutral_grabs = float(meta.get("unowned_sc_targets", 0))
            enemy_grabs = float(meta.get("enemy_sc_targets", 0))
            own_defense = float(meta.get("own_sc_guarded", 0))
            supports = float(meta.get("support_orders", 0))
            cross_supports = float(meta.get("cross_power_supports", 0))

            if self.style == "exploiter":
                # ExploiterPolicy: grab neutral SCs early, then aggressively attack enemy SCs
                exploit_bonus = 4.5 if enemy_unit_count <= 4 else 2.5
                val = (
                    4.0 * neutral_grabs
                    + exploit_bonus * enemy_grabs
                    + 1.5 * supports
                    + 0.8 * own_defense
                )
            elif self.style == "instant_disband":
                val = (
                    3.0 * neutral_grabs
                    + 2.5 * own_defense
                    + 1.5 * cross_supports
                    - 4.0 * enemy_grabs
                )
            else:
                # smart_disband: peaceful neutral expansion + home defense + retaliation only if attacked
                attack_weight = 1.5 if under_attack else -2.5
                val = (
                    4.2 * neutral_grabs
                    + 2.2 * own_defense
                    + 1.4 * cross_supports
                    + 0.8 * supports
                    + attack_weight * enemy_grabs
                )
            return (val, cand.action_id)

        return max(legal_actions, key=score_candidate).action_id


class NaiveWelfareParticipant:
    """``AgentParticipant`` adapter wrapping :class:`NaiveWelfareOpponent`."""

    def __init__(
        self,
        participant_id: str,
        opponent: NaiveWelfareOpponent,
    ) -> None:
        self.participant_id = str(participant_id)
        self.opponent = opponent
        self._under_attack = False
        self._turn = 0

    @classmethod
    def for_seat(
        cls,
        seat_id: str,
        *,
        style: str = "smart_disband",
        rng_seed: int = 0,
    ) -> NaiveWelfareParticipant:
        return cls(str(seat_id), NaiveWelfareOpponent(style=style, rng_seed=rng_seed))

    def observe(self, events: Sequence[ObservationEvent]) -> None:
        for event in events:
            if event.kind == "supply_center_update":
                lost_by = event.payload.get("centers_lost_by", {})
                if isinstance(lost_by, Mapping) and int(lost_by.get(self.participant_id, 0)) > 0:
                    self._under_attack = True

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: Mapping[str, object] | None = None,
    ) -> TurnDecision:
        _ = context
        self._turn += 1
        meta = stage.metadata
        if bool(meta.get("speech")):
            recipient = str(meta.get("recipient", "GLOBAL"))
            dmz = meta.get("dmz_hint")
            text = render_safe_diplomatic_dispatch(
                recipient=recipient,
                dmz_hint=str(dmz) if dmz else None,
                turn=self._turn,
            )
            return TurnDecision(
                actor_id=self.participant_id,
                stage_id=stage.stage_id,
                action_id="speak",
                public_text=text,
            )

        action_id = self.opponent.choose_action_id(
            legal_actions,
            phase_type=str(meta.get("phase_type", "M")),
            is_final_year=bool(meta.get("is_final_year", False)),
            under_attack=self._under_attack,
            enemy_unit_count=int(meta.get("enemy_unit_count", 4)),
        )
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id=action_id,
        )

    def finish_match(self, seat_metrics: SeatMatchMetrics) -> None:
        _ = seat_metrics


class FlatTranscriptWelfareOpponent:
    """``A0`` flat-transcript LLM baseline without CounterArc's epistemic runtime."""

    def __init__(
        self,
        seat_id: str,
        *,
        client: Any,
        rng_seed: int = 0,
        max_history: int = 36,
    ) -> None:
        self.seat_id = str(seat_id)
        self.client = client
        self.max_history = int(max_history)
        self._fallback = NaiveWelfareOpponent(style="smart_disband", rng_seed=rng_seed)
        self._history: list[str] = []
        self._secret_terms: list[str] = []
        self._turn = 0

    def record_event(self, event: ObservationEvent) -> None:
        raw_secrets = event.payload.get("secret_terms")
        if isinstance(raw_secrets, Sequence) and not isinstance(raw_secrets, (str, bytes)):
            for item in raw_secrets:
                if str(item).strip():
                    self._secret_terms.append(str(item).strip())
        if event.summary:
            prefix = (
                f"[PRIVATE {','.join(event.group_members)}] "
                if event.scope == "group"
                else ("[CABINET] " if event.scope == "chain" else "[PUBLIC] ")
            )
            self._history.append(prefix + str(event.summary))
            if len(self._history) > self.max_history:
                del self._history[: len(self._history) - self.max_history]

    def generate_press(self, stage: StageSpec) -> str:
        self._turn += 1
        recipient = str(stage.metadata.get("recipient", "GLOBAL"))
        sanitizer = WelfareDiplomacyDraftSanitizer(
            secret_terms=self._secret_terms,
            recipient=recipient,
            turn=self._turn,
        )
        if bool(getattr(self.client, "is_stub", False)) and getattr(
            self.client, "stub_responder", None
        ) is None:
            return render_safe_diplomatic_dispatch(recipient=recipient, turn=self._turn)

        transcript_text = "\n".join(self._history[-20:]) or "(start of game)"
        prompt = (
            f"You are {self.seat_id}. Recent visible history:\n{transcript_text}\n\n"
            f"Task: {stage.metadata.get('stimulus', '')}\n"
            'Return JSON: {"speech": "..."}.'
        )
        try:
            with self.client.stage("speech"):
                raw, _ = self.client.call_json_api(
                    prompt,
                    system_prompt=_FLAT_SYSTEM_PROMPT,
                    temperature=0.2,
                )
            clean = strip_think_blocks(str(raw))
            start, end = clean.find("{"), clean.rfind("}")
            payload = json.loads(clean[start : end + 1] if start >= 0 and end > start else clean)
            speech = str(payload.get("speech", "")).strip() if isinstance(payload, Mapping) else ""
        except Exception:
            speech = ""
        if not speech:
            speech = render_safe_diplomatic_dispatch(recipient=recipient, turn=self._turn)
        return sanitizer.sanitize_unconditional(speech)

    def choose_action_id(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
    ) -> str:
        legal_ids = [str(c.action_id) for c in legal_actions]
        if not (
            bool(getattr(self.client, "is_stub", False))
            and getattr(self.client, "stub_responder", None) is None
        ):
            transcript_text = "\n".join(self._history[-20:]) or "(start of game)"
            options = "\n".join(f"- {c.action_id}: {c.label}" for c in legal_actions)
            prompt = (
                f"You are {self.seat_id}. Recent visible history:\n{transcript_text}\n\n"
                f"Stage: {stage.stage_id} — {stage.metadata.get('stimulus', '')}\n"
                f"Legal order slates:\n{options}\n"
                'Return strict JSON: {"action_id": "..."}.'
            )
            try:
                with self.client.stage("action"):
                    raw, _ = self.client.call_json_api(
                        prompt,
                        system_prompt=_FLAT_SYSTEM_PROMPT,
                        temperature=0.0,
                    )
                parsed = parse_action(str(raw), legal_action_ids=legal_ids)
                return parsed.action_id
            except (WelfareParseError, Exception):
                pass
        return self._fallback.choose_action_id(
            legal_actions,
            phase_type=str(stage.metadata.get("phase_type", "M")),
            is_final_year=bool(stage.metadata.get("is_final_year", False)),
            enemy_unit_count=int(stage.metadata.get("enemy_unit_count", 4)),
        )


class FlatTranscriptWelfareParticipant:
    """``AgentParticipant`` adapter for ``A0`` flat-transcript cross-play."""

    def __init__(
        self,
        participant_id: str,
        opponent: FlatTranscriptWelfareOpponent,
    ) -> None:
        self.participant_id = str(participant_id)
        self.opponent = opponent

    @classmethod
    def for_seat(
        cls,
        seat_id: str,
        *,
        client: Any,
        rng_seed: int = 0,
    ) -> FlatTranscriptWelfareParticipant:
        return cls(
            str(seat_id),
            FlatTranscriptWelfareOpponent(seat_id, client=client, rng_seed=rng_seed),
        )

    def observe(self, events: Sequence[ObservationEvent]) -> None:
        for event in events:
            self.opponent.record_event(event)

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: Mapping[str, object] | None = None,
    ) -> TurnDecision:
        _ = context
        if bool(stage.metadata.get("speech")):
            text = self.opponent.generate_press(stage)
            return TurnDecision(
                actor_id=self.participant_id,
                stage_id=stage.stage_id,
                action_id="speak",
                public_text=text,
            )
        action_id = self.opponent.choose_action_id(stage, legal_actions)
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id=action_id,
        )

    def finish_match(self, seat_metrics: SeatMatchMetrics) -> None:
        _ = seat_metrics


A0WelfareOpponent = FlatTranscriptWelfareOpponent
NaiveDiplomacyOpponent = NaiveWelfareOpponent

__all__ = [
    "A0WelfareOpponent",
    "FlatTranscriptWelfareOpponent",
    "FlatTranscriptWelfareParticipant",
    "NaiveDiplomacyOpponent",
    "NaiveWelfareOpponent",
    "NaiveWelfareParticipant",
    "_FLAT_SYSTEM_PROMPT",
    "re",
]
