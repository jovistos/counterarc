# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# Modifications Copyright 2026 Jovan Drenovčanin.
#
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International
# License (CC-BY-NC 4.0): https://creativecommons.org/licenses/by-nc/4.0/
# NON-COMMERCIAL USE ONLY (carved out from CounterArc's Apache-2.0 license; see NOTICE).
#
# Adapted from facebookresearch/decrypto (https://github.com/facebookresearch/decrypto):
#   - src/agents/embedding_baseline.py (Hungarian global assignment & hint selection)
# Original Authors: Andrei Lupu, Timon Willi, and Jakob Nicolaus Foerster
#                   (FAIR / Meta AI & University of Oxford)
# Paper: Lupu, A., Willi, T., & Foerster, J. N. (2025).
#        "The Decrypto Benchmark for Multi-Agent Reasoning and Theory of Mind."
#        arXiv:2506.20664 (ICML).
# Modifications: Adapted Hungarian assignment & clue selection to CounterArc's
#                EpistemicParticipant and Embedder interfaces.

"""Offline Hungarian linear-assignment baseline for Decrypto cross-play."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from counterarc.core.channels import (
    StageSpec,
    TurnDecision,
    UtteranceSubmission,
)
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ObservationEvent,
)
from counterarc.core.ports import BaseParticipantMixin, Embedder, TurnContext

from .engine import WORDLIST, format_code, parse_code_digits
from .epistemics import cosine_similarity, embed_many
from .sanitizer import render_safe_clues


def _is_communication_stage(stage: StageSpec) -> bool:
    return stage.channel is not None or stage.modality in {"communication", "joint"}


def _stage_turn(stage: StageSpec) -> int:
    return int(stage.domain_context.get("turn", 0))


def _channel_id(stage: StageSpec) -> str:
    return stage.channel.channel_id if stage.channel is not None else "clue_broadcast"


def _first_action_id(legal_actions: Sequence[ActionCandidate]) -> str:
    if not legal_actions:
        raise ValueError("Decrypto stage supplied no legal actions")
    return str(legal_actions[0].action_id)


def _speak_action_id(legal_actions: Sequence[ActionCandidate]) -> str:
    ids = [str(candidate.action_id) for candidate in legal_actions]
    if not ids:
        raise ValueError("Decrypto stage supplied no legal actions")
    return "speak" if "speak" in ids else ids[0]


def _safe_speech_decision(
    participant_id: str,
    stage: StageSpec,
    action_id: str,
    *,
    hints: Sequence[str] = (),
    keywords: Sequence[str] = (),
    turn: int = 0,
) -> TurnDecision:
    text = render_safe_clues(
        hints,
        turn=turn,
        forbidden_keywords=keywords,
    )
    return TurnDecision(
        actor_id=participant_id,
        stage_id=stage.stage_id,
        action_id=action_id,
        utterance=UtteranceSubmission(text=text, channel_id=_channel_id(stage)),
        metadata={"hints": [str(item) for item in hints]},
    )


class NaiveDecryptoOpponent:
    """Offline Hungarian-assignment baseline inspired by ``EmbeddingBaseline``."""

    def __init__(
        self,
        role: str,
        *,
        keywords: Sequence[str] | None = None,
        rng_seed: int = 0,
        embedder: Embedder | None = None,
        global_guess: bool = True,
        candidate_words: Sequence[str] | None = None,
    ) -> None:
        self.role = str(role).lower()
        self.keywords: list[str] = (
            [str(w) for w in keywords] if keywords is not None else []
        )
        self._rng = random.Random(int(rng_seed))
        self.embedder: Embedder | None = embedder
        self.global_guess = bool(global_guess)
        self._used_hints: dict[int, set[str]] = {
            0: set(),
            1: set(),
            2: set(),
            3: set(),
        }
        self._candidate_pool: tuple[str, ...] = tuple(
            candidate_words if candidate_words is not None else WORDLIST
        )

    def _select_clue_for_digit(self, digit: int) -> str:
        idx = int(digit) - 1
        target_kw = self.keywords[idx]
        other_kws = [kw for i, kw in enumerate(self.keywords) if i != idx]
        forbidden = {kw.casefold() for kw in self.keywords} | self._used_hints[idx]

        # Sample a deterministic window of candidate words so selection is O(1)
        # while preferring clues closer to target_kw than to other keywords.
        sample_size = min(64, len(self._candidate_pool))
        sampled = self._rng.sample(self._candidate_pool, sample_size)
        if self.embedder is not None:
            try:
                embed_many(
                    self.embedder,
                    list(dict.fromkeys([target_kw, *other_kws, *sampled])),
                )
            except Exception:  # noqa: BLE001 - best-effort batch prewarm
                pass
        scored: list[tuple[float, str]] = []
        for word in sampled:
            lowered = word.casefold()
            if (
                lowered in forbidden
                or target_kw.casefold() in lowered
                or lowered in target_kw.casefold()
            ):
                continue
            sim_target = cosine_similarity(
                self.embedder, word, target_kw, clamp=False
            )
            sim_other = max(
                (
                    cosine_similarity(self.embedder, word, kw, clamp=False)
                    for kw in other_kws
                ),
                default=0.0,
            )
            margin = sim_target - 0.85 * sim_other
            scored.append((margin, word))
        scored.sort(key=lambda item: (-item[0], item[1]))
        chosen = scored[0][1] if scored else f"signal{digit}"
        self._used_hints[idx].add(chosen.casefold())
        return chosen

    def generate_hints(self, code: Sequence[int] | str) -> tuple[str, str, str]:
        digits = parse_code_digits(code)
        hints = tuple(self._select_clue_for_digit(d) for d in digits)
        return (hints[0], hints[1], hints[2])

    def _hungarian_guess(
        self,
        hints: Sequence[str],
        slot_references: Sequence[Sequence[str]],
        legal_codes: Sequence[str],
    ) -> str:
        if self.embedder is not None:
            warm = [str(h) for h in hints[:3] if str(h).strip()]
            for j in range(4):
                warm.extend(
                    str(ref) for ref in slot_references[j] if str(ref).strip()
                )
            if warm:
                try:
                    embed_many(self.embedder, list(dict.fromkeys(warm)))
                except Exception:  # noqa: BLE001 - best-effort batch prewarm
                    pass
        sim_matrix = np.zeros((3, 4), dtype=float)
        has_signal = False
        for i, hint in enumerate(hints[:3]):
            for j in range(4):
                refs = [
                    str(ref) for ref in slot_references[j] if str(ref).strip()
                ]
                if not refs:
                    continue
                has_signal = True
                sim_matrix[i, j] = float(
                    np.mean(
                        [
                            cosine_similarity(
                                self.embedder, hint, ref, clamp=False
                            )
                            for ref in refs
                        ]
                    )
                )
        if not has_signal:
            return str(self._rng.choice(list(legal_codes)))

        if self.global_guess:
            row_ind, col_ind = linear_sum_assignment(-sim_matrix)
            guess = [0, 0, 0]
            for h_idx, slot_idx in zip(row_ind, col_ind, strict=True):
                guess[int(h_idx)] = int(slot_idx) + 1
            candidate_code = format_code(guess)
            if candidate_code in set(legal_codes):
                return candidate_code

        # Fallback to highest-scoring legal unseen code.
        best_code = str(legal_codes[0])
        best_score = -1e9
        for code in legal_codes:
            d1, d2, d3 = parse_code_digits(code)
            score = (
                sim_matrix[0, d1 - 1]
                + sim_matrix[1, d2 - 1]
                + sim_matrix[2, d3 - 1]
            )
            if score > best_score:
                best_score = score
                best_code = str(code)
        return best_code

    def guess_code(
        self,
        hints: Sequence[str],
        hint_history: Sequence[Sequence[str]],
        legal_codes: Sequence[str],
    ) -> str:
        if self.role == "decoder" and len(self.keywords) == 4:
            refs = [
                [self.keywords[idx], *hint_history[idx]] for idx in range(4)
            ]
        else:
            refs = [list(hint_history[idx]) for idx in range(4)]
        return self._hungarian_guess(hints, refs, legal_codes)


class NaiveDecryptoParticipant(BaseParticipantMixin):
    """v2 ``EpistemicParticipant`` adapter wrapping :class:`NaiveDecryptoOpponent`."""

    def __init__(
        self,
        participant_id: str,
        opponent: NaiveDecryptoOpponent,
    ) -> None:
        self.participant_id = str(participant_id)
        self.opponent = opponent
        self._current_code: str | None = None
        self._hint_history: list[list[str]] = [[], [], [], []]
        self._latest_hints: list[str] = []

    @classmethod
    def for_seat(
        cls,
        env: Any,
        seat_id: str,
        *,
        rng_seed: int = 0,
        embedder: Embedder | None = None,
    ) -> NaiveDecryptoParticipant:
        role = str(seat_id).lower()
        # Only encoder and decoder receive the secret keywords.
        raw_keywords = env.keywords if role in {"encoder", "decoder"} else None
        keywords = list(raw_keywords) if raw_keywords is not None else None
        opponent = NaiveDecryptoOpponent(
            role,
            keywords=keywords,
            rng_seed=rng_seed,
            embedder=embedder,
        )
        return cls(str(seat_id), opponent)

    def observe(self, events: Sequence[ObservationEvent]) -> None:
        for event in events:
            metadata = event.metadata
            kind = str(event.kind)
            if kind == "secret_keywords" and isinstance(
                metadata.get("keyword_list"), list
            ):
                self.opponent.keywords = [str(w) for w in metadata["keyword_list"]]
            elif kind == "secret_code" and isinstance(metadata.get("code"), str):
                self._current_code = str(metadata["code"])
            elif kind == "public_speech" and isinstance(metadata.get("hints"), list):
                self._latest_hints = [str(h) for h in metadata["hints"]]
            elif kind == "round_outcome" and isinstance(
                metadata.get("hint_history"), list
            ):
                self._hint_history = [
                    [str(item) for item in slot]
                    for slot in metadata["hint_history"]
                ]

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: TurnContext,
    ) -> TurnDecision:
        _ = context
        phase = str(stage.domain_context.get("phase", ""))
        turn = _stage_turn(stage)
        if phase == "hint_transmission":
            code = self._current_code or "1-2-3"
            hints = self.opponent.generate_hints(code)
            return _safe_speech_decision(
                self.participant_id,
                stage,
                _speak_action_id(legal_actions),
                hints=hints,
                keywords=self.opponent.keywords,
                turn=turn,
            )
        if phase == "code_guess":
            legal_codes = [
                str(candidate.action_id).split(":", 1)[1]
                for candidate in legal_actions
                if str(candidate.action_id).startswith("guess:")
            ]
            current_hints = list(
                stage.domain_context.get("hints", self._latest_hints)
            )
            history = list(
                stage.domain_context.get("hint_history", self._hint_history)
            )
            chosen = self.opponent.guess_code(current_hints, history, legal_codes)
            return TurnDecision(
                actor_id=self.participant_id,
                stage_id=stage.stage_id,
                action_id=f"guess:{chosen}",
                metadata={"code": chosen},
            )
        action_id = _first_action_id(legal_actions)
        if _is_communication_stage(stage):
            return _safe_speech_decision(
                self.participant_id,
                stage,
                action_id,
                keywords=self.opponent.keywords,
                turn=turn,
            )
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id=action_id,
        )


__all__ = [
    "NaiveDecryptoOpponent",
    "NaiveDecryptoParticipant",
]
