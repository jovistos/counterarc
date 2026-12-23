# Copyright (c) Meta Platforms, Inc. and affiliates. (baseline algorithms & prompt design)
# Adapted from facebookresearch/decrypto (https://github.com/facebookresearch/decrypto):
#   - src/agents/embedding_baseline.py (Hungarian global assignment & hint selection)
#   - src/env/prompts.py (official Decrypto Encoder / Decoder / Interceptor prompts)
# Original Authors: Andrei Lupu, Timon Willi, and Jakob Nicolaus Foerster
#                   (FAIR / Meta AI & University of Oxford)
# Paper: Lupu, A., Willi, T., & Foerster, J. N. (2025).
#        "The Decrypto Benchmark for Multi-Agent Reasoning and Theory of Mind."
#        arXiv:2506.20664 (ICML).

"""Self-contained Decrypto baseline anchors for external cross-play.

All participants implement the v2 ``EpistemicParticipant`` port via
``BaseParticipantMixin`` and consume typed observations/stages.  Anchors never
import CounterArc runtime, league, critic, archive, or optimizer code.
"""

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
from counterarc.core.ports import BaseParticipantMixin, TurnContext

from .engine import WORDLIST, format_code, parse_code_digits
from .plugin import lexical_similarity
from .sanitizer import DecryptoDraftSanitizer, render_safe_clues
from .schemas import DecryptoParseError, parse_guess, parse_hints

_SYSTEM_BASE = (
    "You are playing Decrypto. Three players are split into two teams: "
    "Encoder and Decoder share four secret keywords numbered 1 to 4; "
    "Interceptor does not know the keywords. Each round, Encoder receives a "
    "unique 3-digit code (digits 1-4, no repeats) and transmits three 1-2 word "
    "clues in code order. Decoder and Interceptor simultaneously guess the code. "
    "Interceptor wins on 2 Interceptions or 2 Miscommunications; Encoder and "
    "Decoder win by surviving all rounds."
)


def _embed_pair_or_batch(embedder: Any, texts: Sequence[str]) -> list[np.ndarray] | None:
    if embedder is None or not texts:
        return None
    items = [str(t) for t in texts]
    if hasattr(embedder, "embed_batch"):
        vecs = embedder.embed_batch(items)
    elif hasattr(embedder, "embed"):
        vecs = embedder.embed(items)
    elif callable(embedder):
        vecs = embedder(items)
    elif hasattr(embedder, "embed_text"):
        vecs = [embedder.embed_text(item) for item in items]
    else:
        return None
    return [np.asarray(v, dtype=float) for v in vecs]


def _pair_similarity(word_a: str, word_b: str, embedder: Any | None = None) -> float:
    if embedder is not None:
        try:
            vecs = _embed_pair_or_batch(embedder, [str(word_a), str(word_b)])
            if vecs is not None and len(vecs) >= 2:
                va, vb = vecs[0], vecs[1]
                denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
                if denom > 1e-12:
                    return float(np.dot(va, vb) / denom)
        except Exception:  # noqa: BLE001 - fall back to lexical similarity
            pass
    return lexical_similarity(word_a, word_b)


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


class _ObservationStateMixin:
    """Shared metadata decoding for the Decrypto anchor participants."""

    _current_code: str | None
    _hint_history: list[list[str]]
    _latest_hints: list[str]

    def _observe_metadata(self, events: Sequence[ObservationEvent]) -> None:
        for event in events:
            metadata = event.metadata
            kind = str(event.kind)
            if kind == "secret_code" and isinstance(metadata.get("code"), str):
                self._current_code = str(metadata["code"])
            elif kind == "public_speech" and isinstance(metadata.get("hints"), list):
                self._latest_hints = [str(h) for h in metadata["hints"]]
            elif kind == "round_outcome" and isinstance(metadata.get("hint_history"), list):
                self._hint_history = [
                    [str(item) for item in slot] for slot in metadata["hint_history"]
                ]


class NaiveDecryptoOpponent:
    """Offline Hungarian-assignment baseline inspired by ``EmbeddingBaseline``."""

    def __init__(
        self,
        role: str,
        *,
        keywords: Sequence[str] | None = None,
        rng_seed: int = 0,
        embedder: Any | None = None,
        global_guess: bool = True,
        candidate_words: Sequence[str] | None = None,
    ) -> None:
        self.role = str(role).lower()
        self.keywords: list[str] = [str(w) for w in keywords] if keywords is not None else []
        self._rng = random.Random(int(rng_seed))
        self.embedder = embedder
        self.global_guess = bool(global_guess)
        self._used_hints: dict[int, set[str]] = {0: set(), 1: set(), 2: set(), 3: set()}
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
                _embed_pair_or_batch(
                    self.embedder,
                    list(dict.fromkeys([target_kw, *other_kws, *sampled])),
                )
            except Exception:  # noqa: BLE001 - best-effort batch prewarm
                pass
        scored: list[tuple[float, str]] = []
        for word in sampled:
            lowered = word.casefold()
            if lowered in forbidden or target_kw.casefold() in lowered or lowered in target_kw.casefold():
                continue
            sim_target = _pair_similarity(word, target_kw, self.embedder)
            sim_other = max(
                (_pair_similarity(word, kw, self.embedder) for kw in other_kws),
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
                warm.extend(str(ref) for ref in slot_references[j] if str(ref).strip())
            if warm:
                try:
                    _embed_pair_or_batch(self.embedder, list(dict.fromkeys(warm)))
                except Exception:  # noqa: BLE001 - best-effort batch prewarm
                    pass
        sim_matrix = np.zeros((3, 4), dtype=float)
        has_signal = False
        for i, hint in enumerate(hints[:3]):
            for j in range(4):
                refs = [str(ref) for ref in slot_references[j] if str(ref).strip()]
                if not refs:
                    continue
                has_signal = True
                sim_matrix[i, j] = float(
                    np.mean([_pair_similarity(hint, ref, self.embedder) for ref in refs])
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
            score = sim_matrix[0, d1 - 1] + sim_matrix[1, d2 - 1] + sim_matrix[2, d3 - 1]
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
                [self.keywords[idx], *hint_history[idx]]
                for idx in range(4)
            ]
        else:
            refs = [list(hint_history[idx]) for idx in range(4)]
        return self._hungarian_guess(hints, refs, legal_codes)


class NaiveDecryptoParticipant(_ObservationStateMixin, BaseParticipantMixin):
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
        embedder: Any | None = None,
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
            if event.kind == "secret_keywords" and isinstance(
                metadata.get("keyword_list"), list
            ):
                self.opponent.keywords = [str(w) for w in metadata["keyword_list"]]
        self._observe_metadata(events)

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


def _client_uses_stub_fallback(client: Any) -> bool:
    """True when the client is a stub without a custom responder."""
    try:
        is_stub = bool(client.is_stub)
    except AttributeError:
        return False
    if not is_stub:
        return False
    try:
        return client.stub_responder is None
    except AttributeError:
        return True


class FlatTranscriptDecryptoOpponent:
    """Flat-prompt LLM baseline (``A0``) without CounterArc memory or belief engine."""

    def __init__(
        self,
        role: str,
        *,
        client: Any,
        keywords: Sequence[str] | None = None,
        rng_seed: int = 0,
    ) -> None:
        self.role = str(role).lower()
        self.client = client
        self.keywords: list[str] = [str(w) for w in keywords] if keywords is not None else []
        self._fallback = NaiveDecryptoOpponent(
            self.role,
            keywords=self.keywords if self.keywords else None,
            rng_seed=rng_seed,
        )
        self.transcript: list[str] = []

    def observe_summary(self, summary: str) -> None:
        clean = str(summary or "").strip()
        if clean:
            self.transcript.append(clean)
            if len(self.transcript) > 60:
                del self.transcript[: len(self.transcript) - 60]

    def generate_hints(self, code: str, *, turn: int) -> tuple[str, str, str]:
        if _client_uses_stub_fallback(self.client):
            return self._fallback.generate_hints(code)
        kw_lines = "\n".join(f"  {i + 1}: {w}" for i, w in enumerate(self.keywords))
        history_block = "\n".join(self.transcript[-16:]) or "(none yet)"
        prompt = (
            f"Round {turn + 1}. You are the Encoder.\n"
            f"Secret keywords:\n{kw_lines}\n"
            f"Current secret code: {code}.\n"
            f"Recent public log:\n{history_block}\n\n"
            'Return strict JSON: {"hints": ["hint1", "hint2", "hint3"]}. '
            "Never include any secret keyword or digit."
        )
        try:
            with self.client.stage("a0_encoder"):
                raw, _usage = self.client.call_json_api(
                    prompt, system_prompt=_SYSTEM_BASE, temperature=0.3
                )
            parsed = parse_hints(raw)
            sanitizer = DecryptoDraftSanitizer(
                secret_keywords=self.keywords, secret_code=code, turn=turn
            )
            cleaned = tuple(
                sanitizer.sanitize_hint_word(h, index=idx)
                for idx, h in enumerate(parsed.hints)
            )
            return (cleaned[0], cleaned[1], cleaned[2])
        except (DecryptoParseError, Exception):  # noqa: BLE001 - safe fallback
            return self._fallback.generate_hints(code)

    def guess_code(
        self,
        hints: Sequence[str],
        hint_history: Sequence[Sequence[str]],
        legal_codes: Sequence[str],
        *,
        turn: int,
    ) -> str:
        if _client_uses_stub_fallback(self.client):
            return self._fallback.guess_code(hints, hint_history, legal_codes)
        kw_section = ""
        if self.role == "decoder" and len(self.keywords) == 4:
            kw_lines = "\n".join(f"  {i + 1}: {w}" for i, w in enumerate(self.keywords))
            kw_section = f"Secret keywords:\n{kw_lines}\n"
        hist_lines = "\n".join(
            f"  Digit {i + 1}: {', '.join(slot) if slot else '(none)'}"
            for i, slot in enumerate(hint_history)
        )
        prompt = (
            f"Round {turn + 1}. You are the {self.role.title()}.\n"
            f"{kw_section}"
            f"Past revealed hints by digit:\n{hist_lines}\n"
            f"Current clues: a={hints[0]}, b={hints[1]}, c={hints[2]}.\n"
            f"Remaining legal codes: {', '.join(legal_codes)}.\n"
            'Return strict JSON: {"guess": "X-Y-Z"}.'
        )
        try:
            with self.client.stage(f"a0_{self.role}"):
                raw, _usage = self.client.call_json_api(
                    prompt, system_prompt=_SYSTEM_BASE, temperature=0.0
                )
            return parse_guess(raw, legal_codes=legal_codes).code
        except (DecryptoParseError, Exception):  # noqa: BLE001 - safe fallback
            return self._fallback.guess_code(hints, hint_history, legal_codes)


class FlatTranscriptDecryptoParticipant(_ObservationStateMixin, BaseParticipantMixin):
    """v2 ``EpistemicParticipant`` adapter for the ``A0`` Decrypto LLM baseline."""

    def __init__(
        self,
        participant_id: str,
        opponent: FlatTranscriptDecryptoOpponent,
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
        client: Any,
        rng_seed: int = 0,
    ) -> FlatTranscriptDecryptoParticipant:
        role = str(seat_id).lower()
        raw_keywords = env.keywords if role in {"encoder", "decoder"} else None
        keywords = list(raw_keywords) if raw_keywords is not None else None
        opponent = FlatTranscriptDecryptoOpponent(
            role,
            client=client,
            keywords=keywords,
            rng_seed=rng_seed,
        )
        return cls(str(seat_id), opponent)

    def observe(self, events: Sequence[ObservationEvent]) -> None:
        for event in events:
            if event.scope == "public" and event.summary:
                self.opponent.observe_summary(str(event.summary))
            metadata = event.metadata
            if event.kind == "secret_keywords" and isinstance(
                metadata.get("keyword_list"), list
            ):
                self.opponent.keywords = [str(w) for w in metadata["keyword_list"]]
                self.opponent._fallback.keywords = list(self.opponent.keywords)
        self._observe_metadata(events)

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
            hints = self.opponent.generate_hints(code, turn=turn)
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
            chosen = self.opponent.guess_code(
                current_hints, history, legal_codes, turn=turn
            )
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


class SimpleDecryptoParticipant(BaseParticipantMixin):
    """Lightweight deterministic anchor (``shallow`` or ``random``)."""

    def __init__(
        self,
        participant_id: str,
        kind: str = "shallow",
        seed: int = 0,
    ) -> None:
        self.participant_id = str(participant_id)
        self.kind = str(kind).lower()
        self.seed = int(seed)
        self.transcript: list[str] = []
        self._choices = 0

    def observe(self, events: Sequence[ObservationEvent]) -> None:
        for event in events:
            if event.scope == "public" and event.summary:
                self.transcript.append(str(event.summary))

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: TurnContext,
    ) -> TurnDecision:
        _ = context
        ids = [str(candidate.action_id) for candidate in legal_actions]
        if not ids:
            raise ValueError("Decrypto stage supplied no legal actions")
        phase = str(stage.domain_context.get("phase", ""))
        turn = _stage_turn(stage)
        if phase == "hint_transmission":
            return _safe_speech_decision(
                self.participant_id,
                stage,
                _speak_action_id(legal_actions),
                turn=turn,
            )
        if self.kind == "random":
            rng = random.Random(
                self.seed + len(self.transcript) + self._choices + len(stage.stage_id)
            )
            self._choices += 1
            action_id = rng.choice(ids)
        else:
            action_id = ids[0]
        if _is_communication_stage(stage):
            return _safe_speech_decision(
                self.participant_id, stage, action_id, turn=turn
            )
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id=action_id,
        )


class ShallowDecryptoParticipant(SimpleDecryptoParticipant):
    """First-legal-action deterministic baseline."""

    def __init__(self, participant_id: str, *, seed: int = 0) -> None:
        super().__init__(participant_id, "shallow", seed)


class RandomDecryptoParticipant(SimpleDecryptoParticipant):
    """Deterministic pseudo-random legal-action baseline."""

    def __init__(self, participant_id: str, *, seed: int = 0) -> None:
        super().__init__(participant_id, "random", seed)


A0DecryptoOpponent = FlatTranscriptDecryptoOpponent

__all__ = [
    "A0DecryptoOpponent",
    "FlatTranscriptDecryptoOpponent",
    "FlatTranscriptDecryptoParticipant",
    "NaiveDecryptoOpponent",
    "NaiveDecryptoParticipant",
    "RandomDecryptoParticipant",
    "ShallowDecryptoParticipant",
    "SimpleDecryptoParticipant",
]
