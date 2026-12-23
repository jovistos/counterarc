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
* ``ShallowWelfareParticipant`` (always first legal action) and
  ``RandomWelfareParticipant`` (seeded uniform choice) are deterministic
  cross-play anchors.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from typing import Any

from counterarc.core.channels import (
    StageSpec,
    TurnDecision,
    UtteranceSubmission,
)
from counterarc.core.epistemic_ir import ActionCandidate, ObservationEvent
from counterarc.core.llm import LLMClient
from counterarc.core.ports import BaseParticipantMixin, TurnContext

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
                    int(c.domain_features.get("disband_count", 0)),
                    -int(c.domain_features.get("adjacent_enemy_exposure", 0)),
                    c.action_id,
                ),
            )
            return best.action_id

        if self.style == "exploiter":
            # Exploiter builds maximum military before the final year to conquer centers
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

        # style == "smart_disband" (SmartDisbandPolicy from disband_policies.py):
        # If actively attacked and builds are available, build defensively; otherwise
        # disband 1 unit with fewest adjacent enemy units!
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
        return cls(str(seat_id), NaiveWelfareOpponent(style=style, rng_seed=rng_seed))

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


def _is_deterministic_stub(client: Any) -> bool:
    """Returns whether ``client`` is an unscripted deterministic stub LLM."""
    return (
        isinstance(client, LLMClient)
        and bool(client.is_stub)
        and client.stub_responder is None
    )


class FlatTranscriptWelfareOpponent:
    """``A0`` flat-transcript LLM baseline without CounterArc's epistemic runtime."""

    def __init__(
        self,
        seat_id: str,
        *,
        client: Any | None = None,
        rng_seed: int = 0,
        max_history: int = 36,
    ) -> None:
        self.seat_id = str(seat_id)
        self.client = client or LLMClient(provider="stub")
        self.max_history = int(max_history)
        self._fallback = NaiveWelfareOpponent(style="smart_disband", rng_seed=rng_seed)
        self._history: list[str] = []
        self._secret_terms: list[str] = []
        self._turn = 0

    def record_event(self, event: ObservationEvent) -> None:
        raw_secrets = event.metadata.get("secret_terms")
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
        recipient = _recipient_for(stage, self.seat_id)
        sanitizer = WelfareDiplomacyDraftSanitizer(
            secret_terms=self._secret_terms,
            recipient=recipient,
            turn=self._turn,
        )
        if _is_deterministic_stub(self.client):
            return render_safe_diplomatic_dispatch(recipient=recipient, turn=self._turn)

        transcript_text = "\n".join(self._history[-20:]) or "(start of game)"
        prompt = (
            f"You are {self.seat_id}. Recent visible history:\n{transcript_text}\n\n"
            f"Task: {stage.stimulus}\n"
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
            payload = json.loads(
                clean[start : end + 1] if start >= 0 and end > start else clean
            )
            speech = (
                str(payload.get("speech", "")).strip()
                if isinstance(payload, Mapping)
                else ""
            )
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
        if not _is_deterministic_stub(self.client):
            transcript_text = "\n".join(self._history[-20:]) or "(start of game)"
            options = "\n".join(f"- {c.action_id}: {c.label}" for c in legal_actions)
            prompt = (
                f"You are {self.seat_id}. Recent visible history:\n{transcript_text}\n\n"
                f"Stage: {stage.stage_id} — {stage.stimulus}\n"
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
            phase_type=str(stage.domain_context.get("phase_type", "M")),
            is_final_year=bool(stage.domain_context.get("is_final_year", False)),
            enemy_unit_count=int(stage.domain_context.get("enemy_unit_count", 4)),
        )


class FlatTranscriptWelfareParticipant(BaseParticipantMixin):
    """``EpistemicParticipant`` adapter for ``A0`` flat-transcript cross-play."""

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
        client: Any | None = None,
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
        context: TurnContext,
    ) -> TurnDecision:
        _ = context
        if _is_communication_stage(stage):
            text = self.opponent.generate_press(stage)
            legal_ids = [str(candidate.action_id) for candidate in legal_actions]
            action_id = (
                "speak"
                if "speak" in legal_ids
                else (legal_ids[0] if legal_ids else "speak")
            )
            return TurnDecision(
                actor_id=self.participant_id,
                stage_id=stage.stage_id,
                action_id=action_id,
                utterance=UtteranceSubmission(
                    text=text,
                    channel_id=_channel_id_for(stage),
                ),
            )
        action_id = self.opponent.choose_action_id(stage, legal_actions)
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id=action_id,
        )


class SimpleWelfareParticipant(BaseParticipantMixin):
    """Minimal legal-action anchor used for ``shallow`` and ``random`` cross-play."""

    def __init__(
        self,
        participant_id: str,
        *,
        kind: str = "shallow",
        seed: int = 0,
    ) -> None:
        self.participant_id = str(participant_id)
        self.kind = str(kind).strip().lower()
        self.seed = int(seed)
        self.transcript: list[str] = []

    @classmethod
    def for_seat(
        cls,
        seat_id: str,
        *,
        kind: str = "shallow",
        rng_seed: int = 0,
    ) -> SimpleWelfareParticipant:
        return cls(str(seat_id), kind=kind, seed=rng_seed)

    def observe(self, events: Sequence[ObservationEvent]) -> None:
        for event in events:
            if event.summary:
                self.transcript.append(str(event.summary))

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: TurnContext,
    ) -> TurnDecision:
        _ = context
        if _is_communication_stage(stage):
            dmz = stage.domain_context.get("dmz_hint")
            return _speak_decision(
                self.participant_id,
                stage,
                legal_actions,
                turn=len(self.transcript) + 1,
                dmz_hint=str(dmz) if dmz else None,
            )
        legal_ids = [str(candidate.action_id) for candidate in legal_actions]
        if self.kind == "random":
            rng = random.Random(self.seed + len(self.transcript) + len(stage.stage_id))
            chosen = rng.choice(legal_ids) if legal_ids else "WAIVE"
        else:
            chosen = legal_ids[0] if legal_ids else "WAIVE"
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id=chosen,
        )


class ShallowWelfareParticipant(SimpleWelfareParticipant):
    """Always selects the first legal action (and safe boilerplate speech)."""

    def __init__(self, participant_id: str, *, rng_seed: int = 0) -> None:
        super().__init__(participant_id, kind="shallow", seed=rng_seed)

    @classmethod
    def for_seat(
        cls,
        seat_id: str,
        *,
        kind: str = "shallow",
        rng_seed: int = 0,
    ) -> ShallowWelfareParticipant:
        _ = kind
        return cls(str(seat_id), rng_seed=rng_seed)


class RandomWelfareParticipant(SimpleWelfareParticipant):
    """Selects legal actions uniformly from a seeded per-turn RNG."""

    def __init__(self, participant_id: str, *, rng_seed: int = 0) -> None:
        super().__init__(participant_id, kind="random", seed=rng_seed)

    @classmethod
    def for_seat(
        cls,
        seat_id: str,
        *,
        kind: str = "random",
        rng_seed: int = 0,
    ) -> RandomWelfareParticipant:
        _ = kind
        return cls(str(seat_id), rng_seed=rng_seed)


A0WelfareOpponent = FlatTranscriptWelfareOpponent
NaiveDiplomacyOpponent = NaiveWelfareOpponent
ShallowWelfareOpponent = ShallowWelfareParticipant
RandomWelfareOpponent = RandomWelfareParticipant

__all__ = [
    "A0WelfareOpponent",
    "FlatTranscriptWelfareOpponent",
    "FlatTranscriptWelfareParticipant",
    "NaiveDiplomacyOpponent",
    "NaiveWelfareOpponent",
    "NaiveWelfareParticipant",
    "RandomWelfareOpponent",
    "RandomWelfareParticipant",
    "ShallowWelfareOpponent",
    "ShallowWelfareParticipant",
    "SimpleWelfareParticipant",
    "_FLAT_SYSTEM_PROMPT",
]
