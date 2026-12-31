"""Typed epistemic primitives for the Decrypto environment plugin.

Provides ``Embedder``-typed cosine and character n-gram similarity, POV-strict
code posteriors, belief-space initialization, and hint/round-outcome
``ActionLikelihoodOp`` builders with zero reflection.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

import numpy as np
from canonarc.tom import ConstraintSpace

from counterarc.core.epistemic_ir import (
    ActionLikelihoodOp,
    BeliefView,
    GroupSpaceSpec,
)
from counterarc.core.ports import Embedder

from .engine import parse_code_digits

SEAT_IDS: tuple[str, ...] = ("encoder", "decoder", "interceptor")
SEAT_ROLES: dict[str, str] = {
    "encoder": "Encoder",
    "decoder": "Decoder",
    "interceptor": "Interceptor",
}
SEAT_FACTIONS: dict[str, str] = {
    "encoder": "encryptor",
    "decoder": "encryptor",
    "interceptor": "interceptor",
}
STYLE_LABELS_BY_SEAT: dict[str, tuple[str, ...]] = {
    "encoder": ("encoder_direct", "encoder_balanced", "encoder_cryptic"),
    "decoder": ("decoder_literal", "decoder_associative"),
    "interceptor": ("interceptor_history", "interceptor_global"),
}
ALL_STYLE_LABELS: tuple[str, ...] = (
    "encoder_direct",
    "encoder_balanced",
    "encoder_cryptic",
    "decoder_literal",
    "decoder_associative",
    "interceptor_history",
    "interceptor_global",
)
PHASE_HINT = "hint_transmission"
PHASE_GUESS = "code_guess"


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


def embed_many(
    embedder: Embedder | None,
    texts: Sequence[str],
) -> list[np.ndarray] | None:
    """Batch-embeds ``texts`` through a typed :class:`Embedder`."""
    if embedder is None or not texts:
        return None
    items = [str(t) for t in texts]
    vecs = embedder.embed_batch(items)
    return [np.asarray(v, dtype=float) for v in vecs]


def cosine_similarity(
    embedder: Embedder | None,
    text_a: str,
    text_b: str,
    *,
    clamp: bool = True,
) -> float:
    """Computes cosine similarity via ``embedder``, falling back to lexical similarity."""
    if embedder is None:
        return lexical_similarity(text_a, text_b)
    try:
        vecs = embed_many(embedder, [str(text_a), str(text_b)])
        if vecs is None or len(vecs) < 2:
            return lexical_similarity(text_a, text_b)
        va, vb = vecs[0], vecs[1]
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        if denom <= 1e-12:
            return 0.0
        cos = float(np.dot(va, vb) / denom)
        return max(0.0, min(1.0, cos)) if clamp else cos
    except Exception:  # noqa: BLE001 - optional embedder failures fall back safely
        return lexical_similarity(text_a, text_b)


def _embedding_similarity(
    embedder: Embedder | None,
    text_a: str,
    text_b: str,
) -> float:
    """Computes clamped ``[0, 1]`` cosine similarity via an optional :class:`Embedder`."""
    return cosine_similarity(embedder, text_a, text_b, clamp=True)


embedding_similarity = _embedding_similarity


def score_code_distribution(
    hints: Sequence[str],
    slot_references: Sequence[Sequence[str]],
    legal_codes: Sequence[str],
    *,
    embedder: Embedder | None = None,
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
                embed_many(embedder, list(dict.fromkeys(warm_tokens)))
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


def code_distribution_for_actor(
    actor: str,
    hints: Sequence[str],
    keywords: Sequence[str],
    hint_history: Sequence[Sequence[str]],
    legal_codes: Sequence[str],
    *,
    belief_view: BeliefView | None = None,
    embedder: Embedder | None = None,
) -> dict[str, float]:
    """Computes a POV-strict code posterior for ``actor``.

    * ``decoder`` uses shared secret keywords + public hint history (NEVER
      ``current_code``).
    * ``interceptor`` uses ONLY public hint history (NEVER ``keywords`` and
      NEVER ``current_code``).
    """
    if str(actor) == "decoder":
        references = [
            [keywords[idx], *hint_history[idx]]
            for idx in range(4)
        ]
    else:
        references = [list(hint_history[idx]) for idx in range(4)]
    base_temp = 0.22 if str(actor) == "decoder" else 0.10
    temp = base_temp
    if belief_view is not None:
        marginals = belief_view.marginals("focal")
        enc_probs = marginals.get("encoder", {})
        p_direct = float(enc_probs.get("encoder_direct", 0.5))
        p_cryptic = float(enc_probs.get("encoder_cryptic", 0.0))
        # Modulate sharpness through tracked encoder style posteriors so
        # likelihood_modulator.py directly governs Decrypto calibration.
        temp = max(
            0.05,
            min(0.50, base_temp * (1.25 - 0.55 * p_direct + 0.35 * p_cryptic)),
        )
    return score_code_distribution(
        hints,
        references,
        legal_codes,
        embedder=embedder,
        temperature=temp,
    )


def build_hint_epistemic_ops(
    actor: str,
    turn: int,
    hints: Sequence[str],
    keywords: Sequence[str],
    hint_history: Sequence[Sequence[str]],
    remaining_codes: Sequence[str],
    *,
    miscommunications: int,
    interceptions: int,
    group_space_mode: str,
    embedder: Embedder | None = None,
) -> tuple[tuple[ActionLikelihoodOp, ...], float, float]:
    """Builds the standard public (and optional team) hint ops from ``actor``'s POV."""
    clean_actor = str(actor)
    clean_hints = tuple(str(h) for h in hints[:3])
    codes = tuple(str(c) for c in remaining_codes)
    uniform_floor = 1.0 / float(max(1, len(codes)))
    denom = 1.0 - uniform_floor if len(codes) > 1 else 1.0

    def _excess(prob: float) -> float:
        if len(codes) <= 1:
            return 0.0
        return max(0.0, min(1.0, (float(prob) - uniform_floor) / denom))

    # Estimate public ambiguity of the hints using ONLY public hint history.
    public_dist = score_code_distribution(
        clean_hints,
        [list(h) for h in hint_history],
        codes,
        embedder=embedder,
    )
    max_public_prob = max(public_dist.values()) if public_dist else uniform_floor
    pub_excess = _excess(max_public_prob)
    enc_likelihoods = {
        "encoder_direct": max(0.05, min(0.95, 0.50 + 0.45 * pub_excess)),
        "encoder_balanced": 0.50,
        "encoder_cryptic": max(0.05, min(0.95, 0.50 - 0.45 * pub_excess)),
    }
    pub_hint_op = ActionLikelihoodOp(
        actor_id=clean_actor,
        action="speak",
        legal_actions=("speak",),
        public_label_likelihoods=enc_likelihoods,
        domain_context={
            "phase": PHASE_HINT,
            "turn": int(turn),
            "hints": list(clean_hints),
            "miscommunications": int(miscommunications),
            "interceptions": int(interceptions),
        },
        scope="public",
        force_likelihood_update=True,
    )
    max_team_prob = max_public_prob
    ops: list[ActionLikelihoodOp] = [pub_hint_op]
    if clean_actor == "encoder" and group_space_mode in {"own", "all"}:
        team_refs = [
            [keywords[idx], *hint_history[idx]]
            for idx in range(4)
        ]
        team_dist = score_code_distribution(
            clean_hints,
            team_refs,
            codes,
            embedder=embedder,
            temperature=0.22,
        )
        max_team_prob = max(team_dist.values()) if team_dist else uniform_floor
        team_excess = _excess(max_team_prob)
        margin_excess = max(0.0, team_excess - pub_excess)
        team_likelihoods = {
            "encoder_direct": max(0.05, min(0.95, 0.50 + 0.45 * team_excess)),
            "encoder_balanced": max(0.05, min(0.95, 0.50 + 0.40 * margin_excess)),
            "encoder_cryptic": max(0.05, min(0.95, 0.50 - 0.45 * team_excess)),
        }
        team_hint_op = ActionLikelihoodOp(
            actor_id=clean_actor,
            action="speak",
            legal_actions=("speak",),
            public_label_likelihoods=team_likelihoods,
            domain_context={
                "phase": PHASE_HINT,
                "turn": int(turn),
                "hints": list(clean_hints),
                "scope": "group",
            },
            scope="group",
            group_members=("encoder", "decoder"),
            force_likelihood_update=True,
        )
        ops.append(team_hint_op)
    return tuple(ops), float(max_public_prob), float(max_team_prob)


def build_round_outcome_ops(
    stage_action_ids: Sequence[str],
    *,
    turn: int,
    hints_used: Sequence[str],
    true_code_fmt: str,
    guess_bob_fmt: str,
    guess_eve_fmt: str,
    decoder_correct: bool,
    interceptor_correct: bool,
    miscommunications: int,
    interceptions: int,
) -> tuple[ActionLikelihoodOp, ActionLikelihoodOp]:
    """Builds public round-outcome ``ActionLikelihoodOp``s for Decoder and Interceptor."""
    legal = tuple(stage_action_ids)
    hints_list = list(hints_used)
    bob_obs = ActionLikelihoodOp(
        actor_id="decoder",
        action=f"guess:{guess_bob_fmt}",
        legal_actions=legal,
        public_label_likelihoods={
            "decoder_literal": 0.72 if decoder_correct else 0.35,
            "decoder_associative": 0.62 if decoder_correct else 0.48,
        },
        approval=bool(decoder_correct),
        domain_context={
            "phase": PHASE_GUESS,
            "turn": int(turn),
            "code": guess_bob_fmt,
            "true_code": true_code_fmt,
            "hints": hints_list,
            "correct": bool(decoder_correct),
            "miscommunications": int(miscommunications),
            "interceptions": int(interceptions),
        },
        scope="public",
    )
    eve_obs = ActionLikelihoodOp(
        actor_id="interceptor",
        action=f"guess:{guess_eve_fmt}",
        legal_actions=legal,
        public_label_likelihoods={
            "interceptor_history": 0.78 if interceptor_correct else 0.38,
            "interceptor_global": 0.68 if interceptor_correct else 0.45,
        },
        approval=bool(interceptor_correct),
        domain_context={
            "phase": PHASE_GUESS,
            "turn": int(turn),
            "code": guess_eve_fmt,
            "true_code": true_code_fmt,
            "hints": hints_list,
            "correct": bool(interceptor_correct),
            "miscommunications": int(miscommunications),
            "interceptions": int(interceptions),
        },
        scope="public",
    )
    return bob_obs, eve_obs


def build_belief_spaces() -> tuple[
    ConstraintSpace,
    dict[str, ConstraintSpace],
    ConstraintSpace,
    ConstraintSpace,
]:
    """Constructs public, per-seat focal, team, and projected interceptor spaces."""
    assignments: list[dict[str, str]] = [
        {
            "encoder": enc_style,
            "decoder": dec_style,
            "interceptor": int_style,
        }
        for enc_style in STYLE_LABELS_BY_SEAT["encoder"]
        for dec_style in STYLE_LABELS_BY_SEAT["decoder"]
        for int_style in STYLE_LABELS_BY_SEAT["interceptor"]
    ]
    public_space = ConstraintSpace(SEAT_IDS, ALL_STYLE_LABELS, assignments)
    focal_spaces: dict[str, ConstraintSpace] = {
        seat: public_space.copy() for seat in SEAT_IDS
    }
    encryptor_group_space = public_space.copy()
    projected_interceptor_space = focal_spaces["interceptor"].copy()
    return (
        public_space,
        focal_spaces,
        encryptor_group_space,
        projected_interceptor_space,
    )


def build_group_space_specs(
    seat_id: str,
    *,
    encryptor_group_space: ConstraintSpace,
    projected_interceptor_space: ConstraintSpace,
) -> tuple[GroupSpaceSpec, ...]:
    """Returns typed group-space specs for ``seat_id``.

    Encoder/Decoder carry the ``own`` encryptor team space for the shared-clue
    channel. Every seat also carries a ``projected`` interceptor observer space.
    """
    seat = str(seat_id)
    if seat not in SEAT_IDS:
        raise KeyError(f"unknown seat {seat!r}")
    specs: list[GroupSpaceSpec] = []
    if seat in {"encoder", "decoder"}:
        specs.append(
            GroupSpaceSpec(
                space_id="group:encoder|decoder",
                space=encryptor_group_space,
                members=frozenset({"encoder", "decoder"}),
                kind="own",
                role="ally_audience",
                blend_weight=0.5,
                keep_when_equal=True,
            )
        )
    specs.append(
        GroupSpaceSpec(
            space_id="group:interceptor",
            space=projected_interceptor_space,
            members=frozenset({"interceptor"}),
            kind="projected",
            role="adversary_observer",
            blend_weight=0.5,
            keep_when_equal=True,
        )
    )
    return tuple(specs)


__all__ = [
    "ALL_STYLE_LABELS",
    "PHASE_GUESS",
    "PHASE_HINT",
    "SEAT_FACTIONS",
    "SEAT_IDS",
    "SEAT_ROLES",
    "STYLE_LABELS_BY_SEAT",
    "_embedding_similarity",
    "build_belief_spaces",
    "build_group_space_specs",
    "build_hint_epistemic_ops",
    "build_round_outcome_ops",
    "code_distribution_for_actor",
    "cosine_similarity",
    "embed_many",
    "embedding_similarity",
    "lexical_similarity",
    "score_code_distribution",
]
