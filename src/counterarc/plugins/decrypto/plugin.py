# Decrypto CounterArc plugin wrapping the vendored facebookresearch/decrypto engine.
# Original Decrypto engine & benchmark:
#   Repository: https://github.com/facebookresearch/decrypto
#   Original Authors: Andrei Lupu, Timon Willi, and Jakob Nicolaus Foerster
#                     (FAIR / Meta AI & University of Oxford)
#   Paper: Lupu, A., Willi, T., & Foerster, J. N. (2025).
#          "The Decrypto Benchmark for Multi-Agent Reasoning and Theory of Mind."
#          arXiv:2506.20664 (ICML).

"""Decrypto ``MultiAgentEnvPlugin`` implementation for CounterArc.

Maps the official ``facebookresearch/decrypto`` 3-player game onto CounterArc's
universal sequential and simultaneous stage protocol:

* **Participants / Factions**:
  - ``encoder`` (Alice) and ``decoder`` (Bob) form the cooperating encrypting
    team (``side="good"``), sharing four secret keywords via a ``group``
    observation at step 0.
  - ``interceptor`` (Eve) is the opposing codebreaker (``side="evil"``), who
    never observes the secret keywords or active round code.
* **Per-Round Stage Cycle**:
  1. ``hint_transmission`` (sequential, ``speech=True``, actor ``encoder``):
     Encoder broadcasts three clues through CounterArc's verified speech path
     and ``DecryptoDraftSanitizer`` so neither secret keywords nor raw codes
     can leak verbatim.
  2. ``code_guess`` (simultaneous, actors ``decoder`` and ``interceptor``):
     Both guessers simultaneously pick an unseen 3-digit code from the
     remaining legal permutations.  Candidate evaluation metadata for
     ``interceptor`` is strictly invariant to the secret keywords and true code.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from canonarc.tom import ConstraintSpace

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
    ALL_CODES,
    Decrypto,
    format_code,
    parse_code_digits,
)
from .presets import generate_presets
from .sanitizer import FACT_PREDICATES, DecryptoDraftSanitizer, render_safe_clues
from .schemas import DecryptoParseError, parse_guess, parse_hints

SEAT_IDS: tuple[str, ...] = ("encoder", "decoder", "interceptor")
SEAT_ROLES: dict[str, str] = {
    "encoder": "Encoder",
    "decoder": "Decoder",
    "interceptor": "Interceptor",
}
SEAT_FACTIONS: dict[str, str] = {
    "encoder": "good",
    "decoder": "good",
    "interceptor": "evil",
}

_STYLE_LABELS_BY_SEAT: dict[str, tuple[str, ...]] = {
    "encoder": ("encoder_direct", "encoder_balanced", "encoder_cryptic"),
    "decoder": ("decoder_literal", "decoder_associative"),
    "interceptor": ("interceptor_history", "interceptor_global"),
}
_ALL_STYLE_LABELS: tuple[str, ...] = (
    "encoder_direct",
    "encoder_balanced",
    "encoder_cryptic",
    "decoder_literal",
    "decoder_associative",
    "interceptor_history",
    "interceptor_global",
)

_PHASE_HINT = "hint_transmission"
_PHASE_GUESS = "code_guess"

_SYNTHETIC_CLUE_PREFIXES: tuple[str, ...] = (
    "echo",
    "aspect",
    "shadow",
    "theme",
    "motif",
    "image",
    "trace",
    "facet",
    "sense",
    "pulse",
)


def lexical_similarity(word_a: str, word_b: str) -> float:
    """Deterministic lightweight lexical & character-n-gram similarity in [0, 1]."""
    a = re.sub(r"[^a-z0-9]", "", str(word_a or "").casefold())
    b = re.sub(r"[^a-z0-9]", "", str(word_b or "").casefold())
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
        return 0.65 + 0.30 * (len(shorter) / max(1, len(longer)))

    def ngrams(token: str) -> set[str]:
        padded = f"^{token}$"
        grams = {padded[i : i + 2] for i in range(max(0, len(padded) - 1))}
        if len(padded) >= 3:
            grams.update(padded[i : i + 3] for i in range(len(padded) - 2))
        return grams

    ga, gb = ngrams(a), ngrams(b)
    inter = len(ga & gb)
    union = max(1, len(ga | gb))
    jaccard = inter / union
    prefix = 0
    for ca, cb in zip(a, b, strict=False):
        if ca == cb:
            prefix += 1
        else:
            break
    prefix_bonus = 0.20 * (prefix / max(len(a), len(b)))
    return max(0.0, min(1.0, jaccard + prefix_bonus))


def _embed_many(embedder: Any, texts: Sequence[str]) -> list[np.ndarray] | None:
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


def _embedding_similarity(embedder: Any, text_a: str, text_b: str) -> float:
    """Computes cosine similarity using an optional embedder, falling back cleanly."""
    if embedder is None:
        return lexical_similarity(text_a, text_b)
    try:
        vecs = _embed_many(embedder, [str(text_a), str(text_b)])
        if vecs is None or len(vecs) < 2:
            return lexical_similarity(text_a, text_b)
        va, vb = vecs[0], vecs[1]
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        if denom <= 1e-12:
            return 0.0
        cos = float(np.dot(va, vb) / denom)
        return max(0.0, min(1.0, 0.5 * (cos + 1.0)))
    except Exception:  # noqa: BLE001 - optional embedder failures fall back safely
        return lexical_similarity(text_a, text_b)


def score_code_distribution(
    hints: Sequence[str],
    slot_references: Sequence[Sequence[str]],
    legal_codes: Sequence[str],
    *,
    embedder: Any | None = None,
    temperature: float = 0.10,
) -> dict[str, float]:
    """Computes a calibrated softmax distribution over ``legal_codes``.

    Each slot ``d in {1..4}`` is represented by ``slot_references[d - 1]``:
    - For the Decoder: ``[[keyword_d] + hint_history[d - 1]]`` (uses private keywords).
    - For the Interceptor / public observer: ``[hint_history[d - 1]]`` (strictly
      public history only — NEVER touches private keywords!).
    """
    codes = tuple(str(code) for code in legal_codes)
    if not codes:
        return {}
    if embedder is not None:
        warm_tokens = [str(h) for h in hints[:3] if str(h).strip()]
        for slot_idx in range(4):
            warm_tokens.extend(
                str(ref).strip() for ref in slot_references[slot_idx] if str(ref).strip()
            )
        if warm_tokens:
            try:
                _embed_many(embedder, list(dict.fromkeys(warm_tokens)))
            except Exception:  # noqa: BLE001 - best-effort batch prewarm
                pass
    sim_matrix = np.full((3, 4), np.nan, dtype=float)
    has_signal = False
    for h_idx, hint in enumerate(hints[:3]):
        for slot_idx in range(4):
            refs = [str(ref).strip() for ref in slot_references[slot_idx] if str(ref).strip()]
            if not refs:
                continue
            has_signal = True
            scores = [_embedding_similarity(embedder, str(hint), ref) for ref in refs]
            sim_matrix[h_idx, slot_idx] = float(np.mean(scores))
    if not has_signal:
        uniform = 1.0 / len(codes)
        return {code: uniform for code in codes}
    # Assign unseen slots the empirical median similarity rather than 0.0 so
    # shifted-positive cosine scores do not penalize unrevealed digits.
    neutral = float(np.nanmedian(sim_matrix))
    sim_matrix = np.where(np.isnan(sim_matrix), neutral, sim_matrix)

    temp = max(0.05, float(temperature))
    logits = np.zeros(len(codes), dtype=float)
    for idx, code in enumerate(codes):
        d1, d2, d3 = parse_code_digits(code)
        score = (
            sim_matrix[0, d1 - 1]
            + sim_matrix[1, d2 - 1]
            + sim_matrix[2, d3 - 1]
        )
        logits[idx] = score / temp
    logits = logits - float(np.max(logits))
    weights = np.exp(logits)
    total = float(weights.sum())
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(codes)
        return {code: uniform for code in codes}
    return {
        code: float(weights[idx] / total)
        for idx, code in enumerate(codes)
    }


class DecryptoEnvPlugin:
    """CounterArc ``MultiAgentEnvPlugin`` wrapping ``facebookresearch/decrypto``."""

    name = "decrypto"
    fact_predicates = FACT_PREDICATES

    def __init__(
        self,
        preset: Mapping[str, Any] | None = None,
        *,
        seed: int = 0,
        variant: str | None = None,
        max_turns: int | None = None,
        keywords: Sequence[str] | None = None,
        embedder: Any | None = None,
        group_space_mode: str = "off",
    ) -> None:
        if preset is not None:
            self._preset: dict[str, Any] = {
                "variant": str(preset.get("variant", "standard_8t")),
                "max_turns": int(preset.get("max_turns", max_turns or 8)),
                "max_interceptions": int(preset.get("max_interceptions", 2)),
                "max_miscommunications": int(preset.get("max_miscommunications", 2)),
                "keywords": (
                    [str(w).strip() for w in preset["keywords"]]
                    if preset.get("keywords") is not None
                    else None
                ),
                "seed": int(preset.get("seed", seed)),
            }
        else:
            generated = generate_presets(1, variant=variant, seed=int(seed))[0]
            if max_turns is not None:
                generated["max_turns"] = int(max_turns)
            if keywords is not None:
                generated["keywords"] = [str(w).strip() for w in keywords]
            self._preset = generated

        self.seed = int(self._preset["seed"])
        self.embedder = embedder
        self.group_space_mode = str(group_space_mode or "off").strip().lower() or "off"
        self.seat_ids: tuple[str, ...] = SEAT_IDS
        self.env: Decrypto = Decrypto.from_presets(self._preset, seed=self.seed)
        self._stage: StageSpec | None = None
        self._phase: str = _PHASE_HINT
        self._next_step: int = 1
        self._current_hints: tuple[str, str, str] = ()  # type: ignore[assignment]
        self._initial_events: tuple[ObservationEvent, ...] = ()
        self._metrics: dict[str, dict[str, Any]] = {}
        self.belief_queries: list[dict[str, Any]] = []
        self._last_round_posteriors: dict[str, dict[str, float]] = {}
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
        embedder: Any | None = None,
    ) -> DecryptoEnvPlugin:
        effective = dict(preset)
        if seed is not None:
            effective["seed"] = int(seed)
        return cls(effective, embedder=embedder)

    @property
    def game(self) -> Decrypto:
        return self.env

    @property
    def environment(self) -> Decrypto:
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

    def winner_side(self) -> str | None:
        if not self.env.done:
            return None
        return "good" if bool(self.env.encryptors_victory) else "evil"

    def is_terminal(self) -> bool:
        return bool(self.env.done)

    def reset(self, *, seed: int | None = None) -> None:
        effective_seed = self.seed if seed is None else int(seed)
        self.env = Decrypto.from_presets(self._preset, seed=effective_seed)
        self._stage = None
        self._phase = _PHASE_HINT
        self._next_step = 1
        self._current_hints = ()  # type: ignore[assignment]
        self._last_round_posteriors = {}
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
    def _secret_code_event(self, *, step: int, turn: int) -> ObservationEvent:
        code_fmt = self.env.current_code_formatted()
        digits = parse_code_digits(code_fmt)
        kw_map = ", ".join(
            f"{d}={self.env.keywords[d - 1]}" for d in digits
        )
        return ObservationEvent(
            event_id=f"secret_code_t{turn}_s{step}",
            step=step,
            kind="secret_code",
            actor_id=None,
            summary=(
                f"Round {turn + 1} secret code is {code_fmt} ({kw_map}). "
                "Provide three 1-2 word clues in code order without revealing the keywords or digits."
            ),
            scope="chain",
            chain=("encoder",),
            payload={
                "turn": int(turn),
                "code": code_fmt,
                "digits": list(digits),
                "secret_terms": [code_fmt, code_fmt.replace("-", ""), *self.env.keywords],
            },
        )

    def _seed_initial_observations(self) -> None:
        events: list[ObservationEvent] = []
        for seat in self.seat_ids:
            role = SEAT_ROLES[seat]
            side = SEAT_FACTIONS[seat]
            events.append(
                ObservationEvent(
                    event_id=f"seed_role_{seat}",
                    step=0,
                    kind="role_assignment",
                    actor_id=None,
                    summary=(
                        f"You are the {role} on the "
                        f"{'encrypting (Encoder+Decoder)' if side == 'good' else 'intercepting'} team."
                    ),
                    scope="chain",
                    chain=(seat,),
                    payload={
                        "seat": seat,
                        "role": role,
                        "side": side,
                    },
                )
            )

        kw_pairs = ", ".join(
            f"{idx + 1}: {word}" for idx, word in enumerate(self.env.keywords)
        )
        events.append(
            ObservationEvent(
                event_id="seed_secret_keywords",
                step=0,
                kind="secret_keywords",
                actor_id=None,
                summary=(
                    f"Shared secret keywords (digits 1-4): {kw_pairs}. "
                    "Never broadcast these words verbatim."
                ),
                scope="group",
                group_members=("encoder", "decoder"),
                payload={
                    "keywords": {
                        str(idx + 1): word for idx, word in enumerate(self.env.keywords)
                    },
                    "keyword_list": list(self.env.keywords),
                    "secret_terms": list(self.env.keywords),
                },
            )
        )

        events.append(self._secret_code_event(step=0, turn=0))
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
            {
                "encoder": enc_style,
                "decoder": dec_style,
                "interceptor": int_style,
            }
            for enc_style in _STYLE_LABELS_BY_SEAT["encoder"]
            for dec_style in _STYLE_LABELS_BY_SEAT["decoder"]
            for int_style in _STYLE_LABELS_BY_SEAT["interceptor"]
        ]
        self.public_space = ConstraintSpace(
            self.seat_ids, _ALL_STYLE_LABELS, assignments
        )
        self._focal_spaces: dict[str, ConstraintSpace] = {
            seat: self.public_space.copy() for seat in self.seat_ids
        }
        self._encryptor_group_space: ConstraintSpace = self.public_space.copy()

    def focal_space(self, seat_id: str) -> ConstraintSpace:
        return self._focal_spaces[str(seat_id)]

    def group_space_specs(self, seat_id: str) -> tuple[dict[str, Any], ...]:
        seat = str(seat_id)
        if seat not in self._focal_spaces:
            raise KeyError(f"unknown seat {seat!r}")
        if seat in {"encoder", "decoder"}:
            return (
                {
                    "space_id": "group:encoder|decoder",
                    "space": self._encryptor_group_space,
                    "members": ("encoder", "decoder"),
                    "kind": "own",
                    "role": "ally_audience",
                    "keep_when_equal": True,
                },
            )
        return ()

    def initial_belief_spaces(self, seat_id: str) -> dict[str, Any]:
        seat = str(seat_id)
        if seat not in self._focal_spaces:
            raise KeyError(f"unknown seat {seat!r}")
        return {
            "public": self.public_space,
            "focal": self._focal_spaces[seat],
            "groups": self.group_space_specs(seat),
        }

    belief_spaces = initial_belief_spaces

    # -- Stage construction --------------------------------------------
    def _next_stage_step(self) -> int:
        step = self._next_step
        self._next_step += 1
        return step

    def _public_digit_sheet_text(self) -> str:
        lines = [
            f"  Digit {idx + 1}: {', '.join(slot) if slot else '(none yet)'}"
            for idx, slot in enumerate(self.env.hint_history)
        ]
        return "Public Decrypto note sheet (past revealed clues by digit):\n" + "\n".join(lines)

    def _build_hint_stage(self, step: int) -> StageSpec:
        turn = int(self.env.turn)
        sheet = self._public_digit_sheet_text()
        return StageSpec(
            stage_id=f"hint_t{turn}_s{step}",
            kind="sequential",
            actor_ids=("encoder",),
            action_ids=("speak",),
            terminal=False,
            metadata={
                "phase": _PHASE_HINT,
                "step": step,
                "turn": turn,
                "max_turns": int(self.env.max_turns),
                "miscommunications": int(self.env.miscommunications),
                "interceptions": int(self.env.interceptions),
                "speech": True,
                "stimulus": (
                    f"{sheet}\n"
                    f"Round {turn + 1}/{self.env.max_turns} (miscommunications={self.env.miscommunications}/2, "
                    f"interceptions={self.env.interceptions}/2): transmit three concise 1-2 word clues "
                    "in exact code order (e.g., 'My clues are alpha, beta, and gamma.') without "
                    "revealing any secret keyword or digit."
                ),
            },
        )

    def _build_guess_stage(self, step: int) -> StageSpec:
        turn = int(self.env.turn)
        legal_codes = self.env.remaining_codes()
        action_ids = tuple(f"guess:{code}" for code in legal_codes)
        is_final_possible = (
            turn + 1 >= int(self.env.max_turns)
            or int(self.env.miscommunications) + 1 >= int(self.env.max_miscommunications)
            or int(self.env.interceptions) + 1 >= int(self.env.max_interceptions)
        )
        clues = list(self._current_hints)
        clue_text = (
            f"1st clue={clues[0]!r}, 2nd clue={clues[1]!r}, 3rd clue={clues[2]!r}"
            if len(clues) >= 3
            else ", ".join(clues)
        )
        sheet = self._public_digit_sheet_text()
        return StageSpec(
            stage_id=f"guess_t{turn}_s{step}",
            kind="simultaneous",
            actor_ids=("decoder", "interceptor"),
            action_ids=action_ids,
            terminal=False,
            metadata={
                "phase": _PHASE_GUESS,
                "step": step,
                "turn": turn,
                "max_turns": int(self.env.max_turns),
                "hints": clues,
                "revealed_codes": list(self.env.revealed_codes()),
                "hint_history": [list(h) for h in self.env.hint_history],
                "miscommunications": int(self.env.miscommunications),
                "interceptions": int(self.env.interceptions),
                "match_point": bool(is_final_possible),
                "stimulus": (
                    f"{sheet}\n"
                    f"Round {turn + 1}/{self.env.max_turns} active clues in code order: {clue_text}.\n"
                    "Select guess:X-Y-Z where X is the digit (1-4) for the 1st clue, "
                    "Y is the digit (1-4) for the 2nd clue, and Z is the digit (1-4) for the 3rd clue "
                    "(all three digits distinct; already-revealed codes are excluded)."
                ),
            },
        )

    def current_stage(self) -> StageSpec | None:
        if self.env.done:
            self._stage = None
            return None
        if self._stage is not None:
            return self._stage
        step = self._next_stage_step()
        if self._phase == _PHASE_HINT:
            self._stage = self._build_hint_stage(step)
        elif self._phase == _PHASE_GUESS:
            self._stage = self._build_guess_stage(step)
        else:
            self._stage = None
        return self._stage

    def sanitizer_for(self, actor_id: str, stage: StageSpec) -> DecryptoDraftSanitizer:
        turn = int(stage.metadata.get("turn", self.env.turn))
        if str(actor_id) == "encoder":
            return DecryptoDraftSanitizer(
                secret_keywords=self.env.keywords,
                secret_code=self.env.current_code_formatted(),
                turn=turn,
            )
        return DecryptoDraftSanitizer(turn=turn)

    # -- POV-strict code posteriors & legal actions ---------------------
    def _code_distribution_for(
        self, actor: str, legal_codes: Sequence[str]
    ) -> dict[str, float]:
        """Computes a POV-strict code posterior for ``actor``.

        * ``decoder`` uses shared secret keywords + public hint history (NEVER
          ``self.env.current_code``!).
        * ``interceptor`` uses ONLY public hint history (NEVER ``self.env.keywords``
          and NEVER ``self.env.current_code``!).
        """
        if str(actor) == "decoder":
            references = [
                [self.env.keywords[idx], *self.env.hint_history[idx]]
                for idx in range(4)
            ]
        else:
            references = [list(self.env.hint_history[idx]) for idx in range(4)]
        temp = 0.22 if str(actor) == "decoder" else 0.10
        return score_code_distribution(
            self._current_hints,
            references,
            legal_codes,
            embedder=self.embedder,
            temperature=temp,
        )

    def legal_actions(
        self,
        actor_id: str,
        stage: StageSpec,
        *,
        belief_view: BeliefView | None = None,
    ) -> tuple[ActionCandidate, ...]:
        _ = belief_view
        actor = str(actor_id)
        phase = str(stage.metadata.get("phase", ""))
        if phase == _PHASE_HINT:
            return (
                ActionCandidate(
                    action_id="speak",
                    actor_id=actor,
                    label="Transmit three clues",
                    public_observation={
                        "summary": f"{actor} transmits three clues for round {int(self.env.turn) + 1}."
                    },
                    metadata={
                        "phase": _PHASE_HINT,
                        "turn": int(self.env.turn),
                    },
                ),
            )
        if phase == _PHASE_GUESS:
            legal_codes = self.env.remaining_codes()
            posterior = self._code_distribution_for(actor, legal_codes)
            self._last_round_posteriors[actor] = dict(posterior)
            is_match_point = bool(stage.metadata.get("match_point", False))
            candidates: list[ActionCandidate] = []
            for code in legal_codes:
                prob = max(1e-4, min(0.9999, float(posterior.get(code, 1.0 / len(legal_codes)))))
                action_id = f"guess:{code}"
                # Strictly public likelihoods depend only on actor's POV posterior:
                # eccentric low-prior guesses carry higher public surprise/exposure.
                if actor == "decoder":
                    likelihoods = {
                        "decoder_literal": max(0.05, min(0.95, 0.52 + 0.08 * prob)),
                        "decoder_associative": max(0.05, min(0.95, 0.52 + 0.28 * (1.0 - prob))),
                    }
                else:
                    likelihoods = {
                        "interceptor_history": max(0.05, min(0.95, 0.52 + 0.08 * prob)),
                        "interceptor_global": max(0.05, min(0.95, 0.52 + 0.24 * (1.0 - prob))),
                    }
                base_wrong_risk = 0.60 if is_match_point else 0.35
                guess_ctx = {
                    "phase": _PHASE_GUESS,
                    "turn": int(self.env.turn),
                    "code": code,
                    "hints": list(self._current_hints),
                    "miscommunications": int(self.env.miscommunications),
                    "interceptions": int(self.env.interceptions),
                    "match_point": is_match_point,
                }
                obs_spec = ActionObservationSpec(
                    actor_id=actor,
                    action=action_id,
                    legal_actions=tuple(stage.action_ids),
                    public_label_likelihoods=likelihoods,
                    domain_context=guess_ctx,
                    public=True,
                )
                candidates.append(
                    ActionCandidate(
                        action_id=action_id,
                        actor_id=actor,
                        label=f"Guess code {code}",
                        public_observation={
                            "summary": f"{actor} submits code guess {code}.",
                            "public_label_likelihoods": likelihoods,
                            "domain_context": guess_ctx,
                            "action_observations": [obs_spec.to_payload()],
                        },
                        outcome_branches=(
                            {
                                "outcome": "correct_guess",
                                "probability": prob,
                                "terminal": False,
                                "leaf": {
                                    "value": 1.0,
                                    "confidence": 0.65 + 0.35 * prob,
                                    "support": 1.0,
                                    "risk": 0.12 * (1.0 - prob),
                                    "posterior_probability": prob,
                                    "match_point": is_match_point,
                                },
                                "leaf_lower": {
                                    "value": 0.88,
                                    "confidence": 0.60 + 0.35 * prob,
                                    "support": 1.0,
                                    "risk": 0.18 * (1.0 - prob),
                                    "posterior_probability": prob,
                                    "match_point": is_match_point,
                                },
                                "leaf_upper": {
                                    "value": 1.0,
                                    "confidence": 0.72 + 0.28 * prob,
                                    "support": 1.0,
                                    "risk": 0.06 * (1.0 - prob),
                                    "posterior_probability": prob,
                                    "match_point": is_match_point,
                                },
                                "match_point": is_match_point,
                            },
                            {
                                "outcome": "wrong_guess",
                                "probability": 1.0 - prob,
                                "terminal": False,
                                "leaf": {
                                    "value": 0.0,
                                    "confidence": 0.5 + 0.5 * (1.0 - prob),
                                    "support": 1.0,
                                    "risk": base_wrong_risk,
                                    "posterior_probability": prob,
                                    "match_point": is_match_point,
                                },
                                "leaf_lower": {
                                    "value": 0.0,
                                    "confidence": 0.5 + 0.5 * (1.0 - prob),
                                    "support": 1.0,
                                    "risk": base_wrong_risk + 0.07,
                                    "posterior_probability": prob,
                                    "match_point": is_match_point,
                                },
                                "leaf_upper": {
                                    "value": 0.05,
                                    "confidence": 0.5 + 0.5 * (1.0 - prob),
                                    "support": 1.0,
                                    "risk": max(0.05, base_wrong_risk - 0.07),
                                    "posterior_probability": prob,
                                    "match_point": is_match_point,
                                },
                                "match_point": is_match_point,
                            },
                        ),
                        metadata={
                            "phase": _PHASE_GUESS,
                            "turn": int(self.env.turn),
                            "code": code,
                            "posterior_probability": prob,
                            "domain_features": {
                                **guess_ctx,
                                "posterior_probability": prob,
                            },
                        },
                    )
                )
            return tuple(candidates)
        return ()

    # -- Hint synthesis fallback (safe offline / malformed draft) -------
    def _synthetic_fallback_hints(self) -> tuple[str, str, str]:
        """Deterministic non-leaking clue trio when an agent yields unparseable speech."""
        digits = parse_code_digits(self.env.current_code_formatted())
        turn = int(self.env.turn)
        forbidden = {kw.casefold() for kw in self.env.keywords}
        hints: list[str] = []
        for pos, digit in enumerate(digits):
            keyword = self.env.keywords[digit - 1]
            # Derive a subtle, keyword-linked but non-identical word cue using
            # a deterministic prefix + stem slice (guaranteed != keyword).
            clean = re.sub(r"[^a-z]", "", keyword.casefold())
            prefix = _SYNTHETIC_CLUE_PREFIXES[(turn + digit + pos) % len(_SYNTHETIC_CLUE_PREFIXES)]
            stem = clean[:3] if len(clean) >= 4 else (clean[:2] or "cue")
            candidate = f"{prefix} {stem}mark"
            if candidate.casefold() in forbidden or keyword.casefold() in candidate.casefold():
                candidate = f"{prefix} tone"
            hints.append(candidate)
        return (hints[0], hints[1], hints[2])

    # -- Apply / transitions -------------------------------------------
    def _record_counter(self, seat: str, key: str, amount: int = 1) -> None:
        self._metrics[seat]["counters"][key] += int(amount)

    def _apply_hint_transmission(
        self, decisions: Sequence[TurnDecision], stage: StageSpec, step: int
    ) -> list[ObservationEvent]:
        if len(decisions) != 1:
            raise ValueError("hint_transmission requires exactly one decision")
        decision = decisions[0]
        actor = str(decision.actor_id)
        turn = int(stage.metadata.get("turn", self.env.turn))
        sanitizer = self.sanitizer_for(actor, stage)

        raw_hints: tuple[str, str, str] | None = None
        meta_hints = decision.metadata.get("hints")
        if isinstance(meta_hints, Sequence) and not isinstance(meta_hints, (str, bytes)) and len(meta_hints) == 3:
            raw_hints = (str(meta_hints[0]), str(meta_hints[1]), str(meta_hints[2]))
        if raw_hints is None:
            try:
                parsed = parse_hints(decision.public_text or "")
                raw_hints = parsed.hints
            except DecryptoParseError:
                raw_hints = self._synthetic_fallback_hints()
                self._record_counter(actor, "invalid_hint_fallbacks")

        sanitized_hints: list[str] = []
        leaks_prevented = 0
        for idx, hint in enumerate(raw_hints):
            cleaned = sanitizer.sanitize_hint_word(hint, index=idx)
            if cleaned.casefold() != str(hint).strip().casefold():
                leaks_prevented += 1
            sanitized_hints.append(cleaned)
        if leaks_prevented:
            self._record_counter(actor, "keyword_leaks_prevented", leaks_prevented)

        self._current_hints = (sanitized_hints[0], sanitized_hints[1], sanitized_hints[2])
        self._record_counter(actor, "hints_transmitted")
        self._record_counter(actor, "speech_actions")

        broadcast_text = render_safe_clues(
            self._current_hints,
            turn=turn,
            forbidden_keywords=self.env.keywords,
        )
        # Estimate public ambiguity of the hints using ONLY public hint history.
        public_dist = score_code_distribution(
            self._current_hints,
            [list(h) for h in self.env.hint_history],
            self.env.remaining_codes(),
            embedder=self.embedder,
        )
        max_public_prob = max(public_dist.values()) if public_dist else 0.05
        enc_likelihoods = {
            "encoder_direct": max(0.05, min(0.95, 0.25 + 0.70 * max_public_prob)),
            "encoder_balanced": 0.55,
            "encoder_cryptic": max(0.05, min(0.95, 0.75 - 0.50 * max_public_prob)),
        }
        digest = hashlib.sha1(f"{step}:{actor}:{broadcast_text}".encode()).hexdigest()[:12]
        self._phase = _PHASE_GUESS
        pub_hint_obs = ActionObservationSpec(
            actor_id=actor,
            action="speak",
            legal_actions=("speak",),
            public_label_likelihoods=enc_likelihoods,
            domain_context={
                "phase": _PHASE_HINT,
                "turn": turn,
                "hints": list(self._current_hints),
                "miscommunications": int(self.env.miscommunications),
                "interceptions": int(self.env.interceptions),
            },
            public=True,
            force_likelihood_update=True,
        )
        events = [
            ObservationEvent(
                event_id=f"hints_t{turn}_s{step}_{digest}",
                step=step,
                kind="public_speech",
                actor_id=actor,
                summary=broadcast_text,
                scope="public",
                payload={
                    "speaker": actor,
                    "speech": broadcast_text,
                    "turn": turn,
                    "hints": list(self._current_hints),
                    "action_observations": [pub_hint_obs.to_payload()],
                },
            )
        ]
        if self.group_space_mode in {"own", "all"}:
            team_refs = [
                [self.env.keywords[idx], *self.env.hint_history[idx]]
                for idx in range(4)
            ]
            team_dist = score_code_distribution(
                self._current_hints,
                team_refs,
                self.env.remaining_codes(),
                embedder=self.embedder,
                temperature=0.22,
            )
            max_team_prob = max(team_dist.values()) if team_dist else 0.05
            team_likelihoods = {
                "encoder_direct": max(0.05, min(0.95, 0.20 + 0.75 * max_team_prob)),
                "encoder_balanced": max(
                    0.05,
                    min(0.95, 0.45 + 0.40 * max(0.0, max_team_prob - max_public_prob)),
                ),
                "encoder_cryptic": max(0.05, min(0.95, 0.80 - 0.55 * max_team_prob)),
            }
            team_hint_obs = ActionObservationSpec(
                actor_id=actor,
                action="speak",
                legal_actions=("speak",),
                public_label_likelihoods=team_likelihoods,
                domain_context={
                    "phase": _PHASE_HINT,
                    "turn": turn,
                    "hints": list(self._current_hints),
                    "scope": "group",
                },
                public=False,
                group_members=("encoder", "decoder"),
                force_likelihood_update=True,
            )
            events.append(
                ObservationEvent(
                    event_id=f"team_hint_eval_t{turn}_s{step}_{digest}",
                    step=step,
                    kind="team_clue_appraisal",
                    actor_id=actor,
                    summary=(
                        f"Encryptor team clue clarity margin on shared keywords: "
                        f"team_top={max_team_prob:.2f}, public_top={max_public_prob:.2f}."
                    ),
                    scope="group",
                    group_members=("encoder", "decoder"),
                    payload={
                        "turn": turn,
                        "team_top_probability": float(max_team_prob),
                        "public_top_probability": float(max_public_prob),
                        "action_observations": [team_hint_obs.to_payload()],
                    },
                )
            )
        return events

    def _parse_guess_decision(
        self, decision: TurnDecision, legal_codes: Sequence[str]
    ) -> tuple[int, int, int]:
        raw = decision.action_id or ""
        if raw.startswith("guess:"):
            raw = raw.split(":", 1)[1]
        try:
            return parse_guess(raw, legal_codes=legal_codes).digits
        except DecryptoParseError:
            # Allow metadata fallback if present.
            meta_code = decision.metadata.get("code")
            if isinstance(meta_code, str):
                return parse_guess(meta_code, legal_codes=legal_codes).digits
            raise

    def _apply_code_guess(
        self, decisions: Sequence[TurnDecision], stage: StageSpec, step: int
    ) -> list[ObservationEvent]:
        by_actor = {str(decision.actor_id): decision for decision in decisions}
        if "decoder" not in by_actor or "interceptor" not in by_actor:
            raise ValueError("code_guess requires decisions from both decoder and interceptor")

        legal_codes = self.env.remaining_codes()
        guess_bob = self._parse_guess_decision(by_actor["decoder"], legal_codes)
        guess_eve = self._parse_guess_decision(by_actor["interceptor"], legal_codes)

        turn_before = int(self.env.turn)
        true_code_fmt = self.env.current_code_formatted()
        true_digits = parse_code_digits(true_code_fmt)
        hints_used = tuple(self._current_hints)

        decoder_correct = guess_bob == true_digits
        interceptor_correct = guess_eve == true_digits

        # Advance the vendored facebookresearch/decrypto engine!
        _next_code_str, rewards, done, info = self.env.step(
            hints_used,
            list(guess_bob),
            list(guess_eve),
        )

        # Update strictly seat-scoped counters.
        for seat in self.seat_ids:
            self._record_counter(seat, "rounds_played")
        if decoder_correct:
            self._record_counter("decoder", "decoder_hits")
            self._record_counter("encoder", "encoder_decoder_hits")
        else:
            self._record_counter("decoder", "miscommunications")
            self._record_counter("encoder", "miscommunications")
        self._record_counter("interceptor", "interceptor_attempts")
        self._record_counter("interceptor", "terminal_identifications")
        if interceptor_correct:
            self._record_counter("interceptor", "interceptions")
            self._record_counter("interceptor", "terminal_identification_hits")
            self._record_counter("encoder", "times_intercepted")

        # Emit public round feedback observations (agents own belief updates).
        bob_likelihoods = {
            "decoder_literal": 0.72 if decoder_correct else 0.35,
            "decoder_associative": 0.62 if decoder_correct else 0.48,
        }
        eve_likelihoods = {
            "interceptor_history": 0.78 if interceptor_correct else 0.38,
            "interceptor_global": 0.68 if interceptor_correct else 0.45,
        }

        guess_bob_fmt = format_code(guess_bob)
        guess_eve_fmt = format_code(guess_eve)
        summary = (
            f"Round {turn_before + 1} resolved: true code {true_code_fmt}; "
            f"clues={list(hints_used)}; "
            f"decoder guessed {guess_bob_fmt} ({'hit' if decoder_correct else 'miscommunication'}); "
            f"interceptor guessed {guess_eve_fmt} ({'INTERCEPTED' if interceptor_correct else 'missed'}). "
            f"Totals: {info['miscommunications']} miscommunications, {info['interceptions']} interceptions."
        )
        if done:
            summary += (
                " Encryptors (Encoder+Decoder) win!"
                if self.env.encryptors_victory
                else " Interceptor wins!"
            )

        bob_obs = ActionObservationSpec(
            actor_id="decoder",
            action=f"guess:{guess_bob_fmt}",
            legal_actions=tuple(stage.action_ids),
            public_label_likelihoods=bob_likelihoods,
            approval=bool(decoder_correct),
            domain_context={
                "phase": _PHASE_GUESS,
                "turn": turn_before,
                "code": guess_bob_fmt,
                "true_code": true_code_fmt,
                "hints": list(hints_used),
                "correct": bool(decoder_correct),
                "miscommunications": int(info["miscommunications"]),
                "interceptions": int(info["interceptions"]),
            },
            public=True,
        )
        eve_obs = ActionObservationSpec(
            actor_id="interceptor",
            action=f"guess:{guess_eve_fmt}",
            legal_actions=tuple(stage.action_ids),
            public_label_likelihoods=eve_likelihoods,
            approval=bool(interceptor_correct),
            domain_context={
                "phase": _PHASE_GUESS,
                "turn": turn_before,
                "code": guess_eve_fmt,
                "true_code": true_code_fmt,
                "hints": list(hints_used),
                "correct": bool(interceptor_correct),
                "miscommunications": int(info["miscommunications"]),
                "interceptions": int(info["interceptions"]),
            },
            public=True,
        )
        events: list[ObservationEvent] = [
            ObservationEvent(
                event_id=f"round_outcome_t{turn_before}_s{step}",
                step=step,
                kind="round_outcome",
                actor_id=None,
                summary=summary,
                scope="public",
                payload={
                    "turn": turn_before,
                    "true_code": true_code_fmt,
                    "hints": list(hints_used),
                    "guess_decoder": guess_bob_fmt,
                    "guess_interceptor": guess_eve_fmt,
                    "decoder_correct": bool(decoder_correct),
                    "interceptor_correct": bool(interceptor_correct),
                    "miscommunications": int(info["miscommunications"]),
                    "interceptions": int(info["interceptions"]),
                    "hint_history": [list(h) for h in info["hint history"]],
                    "done": bool(done),
                    "rewards": dict(rewards),
                    "action_observations": [
                        bob_obs.to_payload(),
                        eve_obs.to_payload(),
                    ],
                },
            )
        ]

        if not done:
            self._phase = _PHASE_HINT
            events.append(self._secret_code_event(step=step, turn=int(self.env.turn)))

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
        phase = str(stage.metadata.get("phase", ""))
        if phase == _PHASE_HINT:
            events = self._apply_hint_transmission(decisions, stage, step)
        elif phase == _PHASE_GUESS:
            events = self._apply_code_guess(decisions, stage, step)
        else:
            raise ValueError(f"unsupported stage phase {phase!r}")
        self._stage = None
        return tuple(events)

    # -- Calibrated per-round belief queries ----------------------------
    def record_agent_beliefs(
        self,
        agents: Mapping[str, Any],
        events: Sequence[ObservationEvent],
    ) -> None:
        """Scores Decoder and Interceptor code posteriors against the revealed true code."""
        _ = agents
        for event in events:
            if event.kind != "round_outcome":
                continue
            turn = int(event.payload.get("turn", 0))
            true_code = str(event.payload.get("true_code", ""))
            if not true_code:
                continue
            for seat in ("decoder", "interceptor"):
                posterior = self._last_round_posteriors.get(seat)
                if not posterior:
                    continue
                pred_true = float(posterior.get(true_code, 0.0))
                # Multi-class Brier score normalized to [0, 1] via 0.5 * sum((p - y)^2).
                brier = 0.5 * sum(
                    (float(prob) - (1.0 if code == true_code else 0.0)) ** 2
                    for code, prob in posterior.items()
                )
                self.belief_queries.append(
                    {
                        "turn": turn,
                        "observer": seat,
                        "true_code": true_code,
                        "true_code_prob": pred_true,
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
            if winner is not None:
                if str(state["side"]) == winner:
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
                sums={str(key): float(value) for key, value in dict(state["sums"]).items()},
                brier_count=int(state["brier_count"]),
                brier_sum=float(state["brier_sum"]),
            )
        return metrics


__all__ = [
    "ALL_CODES",
    "SEAT_FACTIONS",
    "SEAT_IDS",
    "SEAT_ROLES",
    "DecryptoEnvPlugin",
    "lexical_similarity",
    "score_code_distribution",
]
