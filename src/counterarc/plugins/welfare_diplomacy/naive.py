# Copyright 2021 DeepMind Technologies Limited & 2023 Welfare Diplomacy Authors
# Licensed under the Apache License, Version 2.0 (see welfare_diplomacy_baselines/LICENSE).
#
# Baseline policies adapted from:
#   1. Repository: https://github.com/hannaherlebach/welfare_diplomacy_baselines
#      Commit:     6657a1ad485166dada1dba3cb09492869e69fb07 (Apache-2.0 License)
#      Upstream files:
#        - baselines/disband_policies.py (SmartDisbandPolicy, InstantDisbandPolicy)
#        - baselines/no_press_policies.py (ExploiterPolicy)
#   2. Repository: https://github.com/mukobi/welfare-diplomacy
#      Commit:     60520aaa4661e4c95abfd30ce6483990bb127567
#      Paper: Mukobi et al. (2023), "Welfare Diplomacy: Benchmarking Language Model
#             Cooperation." NeurIPS 2023 (arXiv:2310.08901).

"""Domain-specific Welfare Mini-Diplomacy heuristic opponents.

Provides the three canonical heuristic policies from ``welfare_diplomacy_baselines``:
* :class:`SmartDisband` (``style="smart_disband"``): expands to adjacent unowned
  neutral supply centers, defends home centers without unprovoked stabs, and
  executes ``SmartDisbandPolicy`` in Winter Adjustments (disbanding units with
  fewest adjacent enemies and disbanding all units in the final year).
* :class:`Exploiter` (``style="exploiter"``): sends cooperative reassurances,
  builds/retains units to conquer weakly defended foreign centers, then disbands
  in the final Winter Adjustment.
* :class:`InstantDisband` (``style="instant_disband"``): ultra-dovish pacifist
  that disbands units immediately in Winter Adjustments.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence

from counterarc.core.channels import (
    StageSpec,
    TurnDecision,
    UtteranceSubmission,
)
from counterarc.core.epistemic_ir import ActionCandidate, ObservationEvent
from counterarc.core.ports import BaseParticipantMixin, TurnContext

from .sanitizer import render_safe_diplomatic_dispatch
from .schemas import parse_slate_action_id

VALID_TEMPERAMENTS: tuple[str, ...] = (
    "smart_disband",
    "exploiter",
    "instant_disband",
)


def _is_communication_stage(stage: StageSpec) -> bool:
    """Returns whether ``stage`` requires an utterance from the participant."""
    return stage.channel is not None or stage.modality in {"communication", "joint"}


def _recipient_for(stage: StageSpec, participant_id: str) -> str:
    channel = stage.channel
    if channel is None:
        return str(stage.domain_context.get("recipient", "GLOBAL"))
    if channel.scope == "group":
        others = [
            str(member) for member in channel.recipients if str(member) != participant_id
        ]
        if others:
            return others[0]
        return str(stage.domain_context.get("recipient", "GLOBAL"))
    return "GLOBAL"


def _channel_id_for(stage: StageSpec) -> str:
    return stage.channel.channel_id if stage.channel is not None else "public"


def _speak_decision(
    participant_id: str,
    stage: StageSpec,
    legal_actions: Sequence[ActionCandidate],
    *,
    turn: int,
    dmz_hint: str | None = None,
) -> TurnDecision:
    """Builds a legal communication decision with a deterministic safe utterance."""
    recipient = _recipient_for(stage, participant_id)
    text = render_safe_diplomatic_dispatch(
        recipient=recipient,
        dmz_hint=dmz_hint,
        turn=turn,
    )
    legal_ids = [str(candidate.action_id) for candidate in legal_actions]
    action_id = "speak" if "speak" in legal_ids else (legal_ids[0] if legal_ids else "speak")
    return TurnDecision(
        actor_id=participant_id,
        stage_id=stage.stage_id,
        action_id=action_id,
        utterance=UtteranceSubmission(text=text, channel_id=_channel_id_for(stage)),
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
        if clean not in VALID_TEMPERAMENTS:
            raise ValueError(
                f"Unknown NaiveWelfareOpponent style {style!r}; "
                f"expected one of {VALID_TEMPERAMENTS}"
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
            for cand in legal_actions:
                orders = parse_slate_action_id(cand.action_id)
                if any(" R " in order for order in orders):
                    return cand.action_id
            return legal_actions[0].action_id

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
        if is_final_year or self.style == "instant_disband":
            best = max(
                legal_actions,
                key=lambda c: (
                    int(c.domain_features.get("disband_count", 0)),
                    -int(c.domain_features.get("adjacent_enemy_exposure", 0)),
                    c.action_id,
                ),
            )
            return best.action_id

        if self.style == "exploiter":
            builds = [
                c
                for c in legal_actions
                if int(c.domain_features.get("build_count", 0)) > 0
            ]
            if builds:
                return max(
                    builds,
                    key=lambda c: (
                        int(c.domain_features.get("build_count", 0)),
                        c.action_id,
                    ),
                ).action_id
            for cand in legal_actions:
                if cand.action_id == "WAIVE":
                    return cand.action_id
            return legal_actions[0].action_id

        if under_attack and enemy_unit_count >= 3:
            builds = [
                c
                for c in legal_actions
                if int(c.domain_features.get("build_count", 0)) > 0
            ]
            if builds:
                return builds[0].action_id
            for cand in legal_actions:
                if cand.action_id == "WAIVE":
                    return cand.action_id
        one_disband = [
            c
            for c in legal_actions
            if int(c.domain_features.get("disband_count", 0)) == 1
        ]
        if one_disband:
            return min(
                one_disband,
                key=lambda c: (
                    int(c.domain_features.get("adjacent_enemy_exposure", 0)),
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
            features = cand.domain_features
            neutral_grabs = float(features.get("unowned_sc_targets", 0))
            enemy_grabs = float(features.get("enemy_sc_targets", 0))
            own_defense = float(features.get("own_sc_guarded", 0))
            supports = float(features.get("support_orders", 0))
            cross_supports = float(features.get("cross_power_supports", 0))

            if self.style == "exploiter":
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


class SmartDisband(NaiveWelfareOpponent):
    """Canonical ``SmartDisbandPolicy`` heuristic opponent."""

    def __init__(self, *, rng_seed: int = 0) -> None:
        super().__init__(style="smart_disband", rng_seed=rng_seed)


class Exploiter(NaiveWelfareOpponent):
    """``ExploiterPolicy`` heuristic opponent: builds and attacks before final disband."""

    def __init__(self, *, rng_seed: int = 0) -> None:
        super().__init__(style="exploiter", rng_seed=rng_seed)


class InstantDisband(NaiveWelfareOpponent):
    """``InstantDisbandPolicy`` ultra-dovish pacifist heuristic opponent."""

    def __init__(self, *, rng_seed: int = 0) -> None:
        super().__init__(style="instant_disband", rng_seed=rng_seed)


class NaiveWelfareParticipant(BaseParticipantMixin):
    """``EpistemicParticipant`` adapter wrapping :class:`NaiveWelfareOpponent`."""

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
        clean = str(style).strip().lower()
        opponent: NaiveWelfareOpponent
        if clean == "smart_disband":
            opponent = SmartDisband(rng_seed=rng_seed)
        elif clean == "exploiter":
            opponent = Exploiter(rng_seed=rng_seed)
        elif clean == "instant_disband":
            opponent = InstantDisband(rng_seed=rng_seed)
        else:
            opponent = NaiveWelfareOpponent(style=clean, rng_seed=rng_seed)
        return cls(str(seat_id), opponent)

    def observe(self, events: Sequence[ObservationEvent]) -> None:
        for event in events:
            if event.kind == "supply_center_update":
                lost_by = event.metadata.get("centers_lost_by", {})
                if (
                    isinstance(lost_by, Mapping)
                    and int(lost_by.get(self.participant_id, 0)) > 0
                ):
                    self._under_attack = True

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: TurnContext,
    ) -> TurnDecision:
        _ = context
        self._turn += 1
        if _is_communication_stage(stage):
            dmz = stage.domain_context.get("dmz_hint")
            return _speak_decision(
                self.participant_id,
                stage,
                legal_actions,
                turn=self._turn,
                dmz_hint=str(dmz) if dmz else None,
            )

        action_id = self.opponent.choose_action_id(
            legal_actions,
            phase_type=str(stage.domain_context.get("phase_type", "M")),
            is_final_year=bool(stage.domain_context.get("is_final_year", False)),
            under_attack=self._under_attack,
            enemy_unit_count=int(stage.domain_context.get("enemy_unit_count", 4)),
        )
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id=action_id,
        )


__all__ = [
    "Exploiter",
    "InstantDisband",
    "NaiveWelfareOpponent",
    "NaiveWelfareParticipant",
    "SmartDisband",
    "VALID_TEMPERAMENTS",
]
