# Copyright 2023-2025 Avalon-LLM / Strategist Authors
# (Jonathan Light, Min Cai, Sheng Shen, Ziniu Hu, and collaborators)
# Modifications Copyright 2026 Jovan Drenovčanin
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Upstream Repository: https://github.com/jonathanmli/Avalon-LLM (Apache-2.0)

"""Combinatorial rule-based Avalon opponent (``NaiveRuleOpponent``) and adapter.

``NaiveRuleOpponent`` vendors and extends the rule-based baseline agents
(servants, Merlin, minions, assassins) from the Avalon-LLM / AvalonBench
repository:
- Repository: https://github.com/jonathanmli/Avalon-LLM
- Original Authors: Jonathan Light, Min Cai, Sheng Shen, and Ziniu Hu
- Paper: Light, J., Cai, M., Shen, S., & Hu, Z. (2023). "AvalonBench:
  Evaluating LLMs Playing the Game of Avalon." arXiv:2310.05036 (and Light
  et al., ICLR 2025, "Strategist: Self-improvement of LLM Decision Making via
  Bi-Level Tree Search", arXiv:2408.10635).
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from counterarc.core.channels import StageSpec, TurnDecision, UtteranceSubmission
from counterarc.core.epistemic_ir import ActionCandidate, BeliefView, ObservationEvent
from counterarc.core.ports import BaseParticipantMixin, TurnContext

from .engine import AvalonBasicConfig, AvalonGameEnvironment

_GOOD_SIDE_LABELS: frozenset[str] = frozenset(
    {"Merlin", "Percival", "Servant", "good", "resistance"}
)
_EVIL_SIDE_LABELS: frozenset[str] = frozenset(
    {"Assassin", "Morgana", "Mordred", "Oberon", "Minion", "evil", "spies"}
)


class NaiveRuleOpponent:
    """Rule-based baseline with role-specific behavior and isolated randomness."""

    def __init__(
        self,
        env: AvalonGameEnvironment,
        seat: int,
        *,
        rng_seed: int = 0,
        discussion_enabled: bool = False,
    ) -> None:
        self.env = env
        self.config: AvalonBasicConfig = env.config
        self.seat = int(seat)
        role_id, role_name, good = env.get_role(self.seat)
        self.role_id = int(role_id)
        self.role_name = str(role_name)
        self.side = 1 if good else 0
        self.player_sides = [int(side) for side in env.get_partial_sides(self.seat)]
        self._rng = random.Random(int(rng_seed))
        self.discussion_enabled = bool(discussion_enabled)
        self.history: list[str] = []
        self.team: frozenset[int] | None = None
        self._servant_like = self.role_name in {"Servant", "Percival", "Oberon"}
        if self._servant_like:
            self._init_servant()

    def _init_servant(self) -> None:
        self.possible_player_sides = self._generate_possible_player_sides(
            list(self.player_sides), int(self.config.num_evil)
        )
        count = max(1, len(self.possible_player_sides))
        self.player_side_probabilities = [1.0 / count] * len(self.possible_player_sides)
        self.team_preferences = self._generate_team_preferences(0)
        self.largest_successful_team: frozenset[int] | None = None

    def _generate_possible_player_sides(
        self, sides: list[int], num_evils: int
    ) -> list[list[int]]:
        if -1 not in sides:
            return [list(sides)]
        unknown_index = sides.index(-1)
        unknown_count = sum(1 for side in sides if side == -1)
        num_good = unknown_count - num_evils
        out: list[list[int]] = []
        for side in (0, 1):
            if side == 0 and num_evils == 0:
                continue
            if side == 1 and num_good == 0:
                continue
            updated = list(sides)
            updated[unknown_index] = side
            if side == 0:
                out.extend(self._generate_possible_player_sides(updated, num_evils - 1))
            else:
                out.extend(self._generate_possible_player_sides(updated, num_evils))
        return out

    def _generate_team_preferences(self, mission_id: int) -> dict[frozenset[int], float]:
        team_size = int(self.config.num_players_for_quest[mission_id])
        teams = [
            frozenset(team)
            for team in itertools.combinations(range(self.config.num_players), team_size)
        ]
        preferences = {team: 0.0 for team in teams}
        for sides, probability in zip(
            self.possible_player_sides, self.player_side_probabilities, strict=True
        ):
            if probability <= 0.0:
                continue
            for team in teams:
                if all(sides[player] == 1 for player in team):
                    preferences[team] += probability
        return preferences

    def _find_most_preferred_teams(
        self, team_to_preferences: Mapping[frozenset[int], float]
    ) -> list[frozenset[int]]:
        if not team_to_preferences:
            return []
        maximum = max(team_to_preferences.values())
        most = sorted(
            [team for team, value in team_to_preferences.items() if value == maximum],
            key=lambda team: tuple(sorted(team)),
        )
        if len(most) == 1:
            return most
        if self.largest_successful_team is not None:
            subsets = [
                team for team in most if team.issubset(self.largest_successful_team)
            ]
            if subsets:
                return subsets
            supersets = [
                team for team in most if self.largest_successful_team.issubset(team)
            ]
            if supersets:
                return supersets
        return most

    def discuss(self, topic: str = "") -> str:
        _ = topic
        if not self.discussion_enabled:
            return ""
        return ""

    def propose_team(
        self, mission_id: int | None = None, **kwargs: Any
    ) -> frozenset[int]:
        _ = kwargs
        mission = int(self.env.turn if mission_id is None else mission_id)
        team_size = int(self.config.num_players_for_quest[mission])
        num_fails = int(self.config.num_fails_for_quest[mission])
        if self._servant_like:
            preferred = self._find_most_preferred_teams(self.team_preferences)
            if preferred:
                return self._rng.choice(preferred)
            return frozenset(
                self._rng.sample(range(self.config.num_players), team_size)
            )
        if self.role_name == "Merlin":
            pool = [
                player
                for player in range(self.config.num_players)
                if player != self.seat and self.player_sides[player] != 0
            ]
            needed = max(0, team_size - 1)
            if len(pool) < needed:
                extra = [
                    player
                    for player in range(self.config.num_players)
                    if player != self.seat and player not in pool
                ]
                self._rng.shuffle(extra)
                pool.extend(extra[: needed - len(pool)])
            return frozenset([self.seat, *self._rng.sample(pool, needed)])
        known_evil = [
            player
            for player in range(self.config.num_players)
            if player != self.seat and self.player_sides[player] == 0
        ]
        if self.role_name == "Oberon":
            known_evil = []
        wanted_evil = max(0, min(num_fails - 1, len(known_evil)))
        chosen_evil = self._rng.sample(known_evil, wanted_evil)
        team = [self.seat, *chosen_evil]
        remaining = [
            player
            for player in range(self.config.num_players)
            if player not in team
        ]
        good_known = [player for player in remaining if self.player_sides[player] == 1]
        team.extend(
            self._rng.sample(
                good_known,
                min(team_size - len(team), len(good_known)),
            )
        )
        if len(team) < team_size:
            extra = [player for player in remaining if player not in team]
            team.extend(self._rng.sample(extra, team_size - len(team)))
        return frozenset(team[:team_size])

    def vote_on_team(
        self,
        team: frozenset[int] | Sequence[int],
        mission_id: int | None = None,
        **kwargs: Any,
    ) -> int:
        _ = kwargs
        mission = int(self.env.turn if mission_id is None else mission_id)
        clean_team = frozenset(int(member) for member in team)
        if self._servant_like:
            preferred = self._find_most_preferred_teams(self.team_preferences)
            return 1 if clean_team in preferred else 0
        if self.role_name == "Merlin":
            return 0 if any(self.player_sides[player] == 0 for player in clean_team) else 1
        num_fails = int(self.config.num_fails_for_quest[mission])
        evil_on_team = sum(
            1 for player in clean_team if self.player_sides[player] == 0
        )
        return 1 if evil_on_team >= num_fails else 0

    def vote_on_mission(
        self,
        team: frozenset[int] | Sequence[int],
        mission_id: int | None = None,
        **kwargs: Any,
    ) -> int:
        _ = kwargs
        mission = int(self.env.turn if mission_id is None else mission_id)
        clean_team = frozenset(int(member) for member in team)
        if self.role_name in {"Merlin", "Percival", "Servant"}:
            return 1
        if self.role_name == "Oberon":
            return 0 if self.seat in clean_team else 1
        num_fails = int(self.config.num_fails_for_quest[mission])
        evil_on_team = sum(
            1 for player in clean_team if self.player_sides[player] == 0
        )
        if self.role_name == "Assassin":
            return 1 if evil_on_team < num_fails else 0
        if evil_on_team < num_fails:
            return 1
        if evil_on_team == num_fails:
            return 0
        if self.config.num_evil == 2 and num_fails == 1:
            return 1
        return 0

    def assassinate(self) -> int:
        if self.role_name == "Assassin":
            goods = [
                player
                for player in range(self.config.num_players)
                if self.player_sides[player] == 1
            ]
            if goods:
                return int(self._rng.choice(goods))
        candidates = [
            player for player in range(self.config.num_players) if player != self.seat
        ]
        return int(self._rng.choice(candidates))

    def observe_mission(
        self,
        team: frozenset[int] | Sequence[int],
        mission_id: int,
        num_fails: int,
    ) -> None:
        clean_team = frozenset(int(member) for member in team)
        if not self._servant_like:
            return
        if num_fails == 0:
            if self.largest_successful_team is None or len(clean_team) > len(
                self.largest_successful_team
            ):
                self.largest_successful_team = clean_team
        for index, sides in enumerate(self.possible_player_sides):
            if sum(1 for player in clean_team if sides[player] == 0) < num_fails:
                self.player_side_probabilities[index] = 0.0
        total = sum(self.player_side_probabilities)
        if total > 0.0:
            self.player_side_probabilities = [
                probability / total for probability in self.player_side_probabilities
            ]
        else:
            uniform = 1.0 / max(1, len(self.possible_player_sides))
            self.player_side_probabilities = [
                uniform for _ in self.possible_player_sides
            ]
        if mission_id + 1 < len(self.config.num_players_for_quest):
            self.team_preferences = self._generate_team_preferences(mission_id + 1)

    def observe_team_result(
        self,
        mission_id: int,
        team: frozenset[int] | Sequence[int],
        votes: Sequence[int],
        outcome: tuple[Any, ...],
    ) -> None:
        _ = (mission_id, team, votes, outcome)

    def get_believed_sides(self) -> list[float]:
        if not self._servant_like:
            return [0.5 if side == -1 else float(side) for side in self.player_sides]
        marginal = [0.0] * self.config.num_players
        for sides, probability in zip(
            self.possible_player_sides, self.player_side_probabilities, strict=True
        ):
            for player in range(self.config.num_players):
                if sides[player] == 1:
                    marginal[player] += probability
        return marginal


class NaiveServant(NaiveRuleOpponent):
    """Compatibility wrapper for the vendored servant anchor."""

    def __init__(self, env: AvalonGameEnvironment, seat: int, **kwargs: Any) -> None:
        super().__init__(env, seat, **kwargs)
        if self.role_name not in {"Servant", "Percival"}:
            raise ValueError(
                f"NaiveServant requires a good uninformed role, got {self.role_name}"
            )


class NaiveMerlin(NaiveRuleOpponent):
    """Compatibility wrapper for the vendored Merlin anchor."""

    def __init__(self, env: AvalonGameEnvironment, seat: int, **kwargs: Any) -> None:
        super().__init__(env, seat, **kwargs)
        if self.role_name != "Merlin":
            raise ValueError(f"NaiveMerlin requires Merlin, got {self.role_name}")


class NaiveMinion(NaiveRuleOpponent):
    """Compatibility wrapper for the vendored Minion anchor."""

    def __init__(self, env: AvalonGameEnvironment, seat: int, **kwargs: Any) -> None:
        super().__init__(env, seat, **kwargs)
        if self.role_name not in {"Minion", "Morgana", "Mordred"}:
            raise ValueError(
                f"NaiveMinion requires an informed evil role, got {self.role_name}"
            )


class NaiveAssassin(NaiveRuleOpponent):
    """Compatibility wrapper for the vendored Assassin anchor."""

    def __init__(self, env: AvalonGameEnvironment, seat: int, **kwargs: Any) -> None:
        super().__init__(env, seat, **kwargs)
        if self.role_name != "Assassin":
            raise ValueError(f"NaiveAssassin requires Assassin, got {self.role_name}")


class _BinarySideBeliefView:
    """Lightweight read-only ``BeliefView`` over binary Good/Evil seat marginals."""

    def __init__(self, focal_id: str, good_probs: Mapping[str, float]) -> None:
        self.focal_id = str(focal_id)
        self._good_probs: dict[str, float] = {
            str(seat): max(0.0, min(1.0, float(prob)))
            for seat, prob in good_probs.items()
        }

    @classmethod
    def from_side_probs(
        cls, focal_id: str, probs: Sequence[float]
    ) -> _BinarySideBeliefView:
        return cls(
            focal_id,
            {f"seat_{index}": float(prob) for index, prob in enumerate(probs)},
        )

    def marginals(self, space: str = "focal") -> dict[str, dict[str, float]]:
        _ = space
        return {
            seat: {"good": prob, "evil": 1.0 - prob}
            for seat, prob in self._good_probs.items()
        }

    def group_marginals(
        self, target_labels: Collection[str], *, space: str = "focal"
    ) -> dict[str, float]:
        _ = space
        targets = {str(label) for label in target_labels}
        has_good = bool(targets & _GOOD_SIDE_LABELS)
        has_evil = bool(targets & _EVIL_SIDE_LABELS)
        if has_good and has_evil:
            return {seat: 1.0 for seat in self._good_probs}
        if has_good:
            return dict(self._good_probs)
        if has_evil:
            return {seat: 1.0 - prob for seat, prob in self._good_probs.items()}
        return {seat: 0.0 for seat in self._good_probs}

    def prob_subset_count(
        self,
        entities: Sequence[str],
        target_labels: Collection[str],
        *,
        min_count: int = 0,
        max_count: int | None = None,
        space: str = "focal",
    ) -> float:
        gm = self.group_marginals(target_labels, space=space)
        dp = [1.0]
        for entity in entities:
            p = max(0.0, min(1.0, float(gm.get(str(entity), 0.0))))
            next_dp = [0.0] * (len(dp) + 1)
            for count, weight in enumerate(dp):
                next_dp[count] += weight * (1.0 - p)
                next_dp[count + 1] += weight * p
            dp = next_dp
        upper = len(dp) - 1 if max_count is None else min(int(max_count), len(dp) - 1)
        lower = max(0, int(min_count))
        if lower > upper:
            return 0.0
        return max(0.0, min(1.0, sum(dp[lower : upper + 1])))

    def entropies(self) -> dict[str, float]:
        if not self._good_probs:
            return {"public": 0.0, "focal": 0.0}
        total = 0.0
        for prob in self._good_probs.values():
            if 0.0 < prob < 1.0:
                total += -(
                    prob * math.log2(prob) + (1.0 - prob) * math.log2(1.0 - prob)
                )
        mean_h = total / float(len(self._good_probs))
        return {"public": mean_h, "focal": mean_h}


def _stage_phase(stage: StageSpec) -> str:
    return str(stage.domain_context.get("phase", ""))


def _stage_team(stage: StageSpec) -> frozenset[int]:
    raw = stage.domain_context.get("team") or ()
    if isinstance(raw, str):
        raw = (raw,)
    members: set[int] = set()
    for member in raw:
        text = str(member)
        members.add(
            int(text.replace("seat_", ""))
            if text.startswith("seat_")
            else int(text)
        )
    return frozenset(members)


def _is_communication_stage(stage: StageSpec) -> bool:
    return stage.channel is not None or stage.modality in {"communication", "joint"}


def _channel_id(stage: StageSpec) -> str:
    return stage.channel.channel_id if stage.channel is not None else "discussion"


def _anchor_speech(stage: StageSpec) -> str:
    _ = stage
    return (
        "I will follow the public record and judge every team by its ballots and task outcomes."
    )


def _decision(
    participant_id: str,
    stage: StageSpec,
    action_id: str,
    text: str = "",
) -> TurnDecision:
    utterance = (
        UtteranceSubmission(text=text, channel_id=_channel_id(stage))
        if _is_communication_stage(stage) and text
        else None
    )
    return TurnDecision(
        actor_id=participant_id,
        stage_id=stage.stage_id,
        action_id=action_id,
        utterance=utterance,
    )


def _decide_phase(
    policy: NaiveRuleOpponent,
    stage: StageSpec,
    legal_actions: Sequence[ActionCandidate],
) -> str:
    legal_ids = {str(candidate.action_id) for candidate in legal_actions}
    phase = _stage_phase(stage)
    quest = int(stage.domain_context.get("quest", int(policy.env.turn)))
    if phase == "discussion":
        return "speak" if "speak" in legal_ids else next(iter(legal_ids), "")
    if phase == "team_proposal":
        proposal = sorted(int(member) for member in policy.propose_team(quest))
        action_id = "propose:" + ",".join(str(member) for member in proposal)
        return action_id if action_id in legal_ids else next(iter(legal_ids), "")
    if phase == "team_vote":
        team = _stage_team(stage)
        ballot = int(policy.vote_on_team(team, quest))
        action_id = "approve" if ballot else "reject"
        return action_id if action_id in legal_ids else next(iter(legal_ids), "")
    if phase == "quest_vote":
        team = _stage_team(stage)
        card = int(policy.vote_on_mission(team, quest))
        action_id = "pass" if card else "fail"
        return action_id if action_id in legal_ids else next(iter(legal_ids), "")
    if phase == "assassination":
        target = int(policy.assassinate())
        action_id = f"target:seat_{target}"
        if action_id in legal_ids:
            return action_id
        for candidate_id in legal_ids:
            if candidate_id.endswith(f":seat_{target}") or candidate_id.endswith(
                f":{target}"
            ):
                return candidate_id
        return next(iter(legal_ids), "")
    return next(iter(legal_ids), "")


class NaiveAgentParticipant(BaseParticipantMixin):
    """Protocol-compatible adapter around :class:`NaiveRuleOpponent`."""

    def __init__(
        self, opponent: NaiveRuleOpponent, *, participant_id: str | None = None
    ) -> None:
        self.opponent = opponent
        self.participant_id = participant_id or f"seat_{opponent.seat}"
        self.transcript: list[str] = []

    @classmethod
    def for_seat(
        cls,
        env: AvalonGameEnvironment,
        seat: int,
        *,
        participant_id: str | None = None,
        **kwargs: Any,
    ) -> NaiveAgentParticipant:
        return cls(
            NaiveRuleOpponent(env, seat, **kwargs), participant_id=participant_id
        )

    def observe(self, events: Sequence[ObservationEvent]) -> None:
        for event in events:
            if event.scope == "public" and event.summary:
                if not self.transcript or self.transcript[-1] != event.summary:
                    self.transcript.append(event.summary)
            if event.kind == "quest_outcome":
                raw_team = event.metadata.get("team") or ()
                team_indices: list[int] = []
                for member in raw_team:
                    text = str(member)
                    try:
                        team_indices.append(
                            int(text.replace("seat_", ""))
                            if text.startswith("seat_")
                            else int(text)
                        )
                    except ValueError:
                        continue
                if team_indices:
                    self.opponent.observe_mission(
                        frozenset(team_indices),
                        int(event.metadata.get("quest", 0)),
                        int(event.metadata.get("num_fails", 0)),
                    )
        self.opponent.history = list(self.transcript[-32:])

    def belief_view(self) -> BeliefView:
        return _BinarySideBeliefView.from_side_probs(
            self.participant_id, self.opponent.get_believed_sides()
        )

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: TurnContext,
    ) -> TurnDecision:
        _ = context
        action_id = _decide_phase(self.opponent, stage, legal_actions)
        text = ""
        if _is_communication_stage(stage):
            text = self.opponent.discuss(stage.stage_id) or _anchor_speech(stage)
        return _decision(self.participant_id, stage, action_id, text)


__all__ = [
    "NaiveAgentParticipant",
    "NaiveAssassin",
    "NaiveMerlin",
    "NaiveMinion",
    "NaiveRuleOpponent",
    "NaiveServant",
]
