"""Declarative CounterArc v2 package for the Decrypto environment."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from counterarc.core.genome_schema import ReflectiveCase
from counterarc.core.llm import LLMClient
from counterarc.suite.package import (
    DealEvaluationResult,
    DiagnosticRule,
    EnvironmentPackage,
    OpponentBuildContext,
    OpponentSpec,
)

from .opponents import (
    FlatTranscriptDecryptoParticipant,
    NaiveDecryptoParticipant,
    RandomDecryptoParticipant,
    ShallowDecryptoParticipant,
)
from .plugin import DECRYPTO_DOMAIN_BRIEF, DecryptoEnvPlugin
from .presets import (
    SPLIT_NAMES,
    VARIANT_NAMES,
    generate_presets,
    load_preset_file,
    split_deck,
)


def _env_factory(preset: Mapping[str, Any], seed: int) -> DecryptoEnvPlugin:
    return DecryptoEnvPlugin(preset, seed=int(seed))


def load_presets(
    deck: str, count: int | None = None, seed: int = 0
) -> list[dict[str, Any]]:
    """Replicates the old CLI ``load_presets`` semantics for Decrypto."""
    key = str(deck).strip()
    lowered = key.lower()
    if lowered in SPLIT_NAMES:
        presets = split_deck(lowered, seed=int(seed))
    elif key in VARIANT_NAMES:
        presets = generate_presets(
            count if count is not None and int(count) > 0 else 2,
            variant=key,
            seed=int(seed),
        )
    else:
        presets = load_preset_file(key)
    if count is not None:
        presets = presets[: max(0, int(count))]
    if not presets:
        raise ValueError(f"deck {deck!r} produced no presets")
    return presets


def default_presets(count: int = 2, seed: int = 0) -> list[dict[str, Any]]:
    return generate_presets(int(count), variant="standard_8t", seed=int(seed))


def _supports_communication(presets: Sequence[Mapping[str, Any]]) -> bool:
    """Decrypto always exposes the public mandatory ``clue_broadcast`` channel."""
    _ = presets
    return True


def _seat_index(env: Any, seat_id: str) -> int:
    participants = tuple(env.participants())
    try:
        return participants.index(str(seat_id))
    except ValueError:
        return 0


def _naive_builder(env: Any, seat_id: str, context: OpponentBuildContext) -> Any:
    return NaiveDecryptoParticipant.for_seat(
        env,
        str(seat_id),
        rng_seed=int(context.seed) + _seat_index(env, seat_id),
        embedder=context.embedder,
    )


def _a0_builder(env: Any, seat_id: str, context: OpponentBuildContext) -> Any:
    client = context.client if context.client is not None else LLMClient(provider="stub")
    return FlatTranscriptDecryptoParticipant.for_seat(
        env,
        str(seat_id),
        client=client,
        rng_seed=int(context.seed) + _seat_index(env, seat_id),
    )


def _shallow_builder(env: Any, seat_id: str, context: OpponentBuildContext) -> Any:
    return ShallowDecryptoParticipant(
        str(seat_id), seed=int(context.seed) + _seat_index(env, seat_id)
    )


def _random_builder(env: Any, seat_id: str, context: OpponentBuildContext) -> Any:
    return RandomDecryptoParticipant(
        str(seat_id), seed=int(context.seed) + _seat_index(env, seat_id)
    )


def _counterarc_builder(env: Any, seat_id: str, context: OpponentBuildContext) -> Any:
    factory = context.participant_factory
    if factory is None:
        raise RuntimeError(
            "counterarc/gen0 requires OpponentBuildContext.participant_factory"
        )
    return factory(env, str(seat_id), context)


def _finite_unit(value: Any, *, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(number):
        return float(default)
    return max(0.0, min(1.0, number))


def _rotation_with_candidate_seat(
    deal: DealEvaluationResult, seat: str
) -> Any | None:
    for rotation in deal.rotations:
        if str(seat) in {str(item) for item in rotation.candidate_seats}:
            return rotation
    return None


def _objectives(deal: DealEvaluationResult) -> dict[str, float]:
    encryptor = deal.candidate_by_faction.get("encryptor")
    interceptor = deal.candidate_by_faction.get("interceptor")
    encryptor_wr = _finite_unit(encryptor.win_rate if encryptor is not None else 0.0)
    interceptor_wr = _finite_unit(interceptor.win_rate if interceptor is not None else 0.0)

    dec_rounds = 0
    dec_hits = 0
    for rotation in deal.rotations:
        candidate_seats = {str(item) for item in rotation.candidate_seats}
        if "decoder" not in candidate_seats:
            continue
        outcome = rotation.record.seat_outcomes.get("decoder")
        if outcome is None:
            continue
        dec_rounds += int(outcome.counters.get("rounds_played", 0))
        dec_hits += int(outcome.counters.get("decoder_hits", 0))
    if dec_rounds > 0:
        decode_acc = _finite_unit(dec_hits / dec_rounds)
    elif encryptor is not None:
        # Aggregate counters cover both encoder and decoder seats, so rounds
        # are doubled while decoder_hits come only from the decoder seat.
        rounds = int(encryptor.counters.get("rounds_played", 0)) // 2
        hits = int(encryptor.counters.get("decoder_hits", 0))
        decode_acc = _finite_unit(hits / rounds if rounds > 0 else 0.5)
    else:
        decode_acc = 0.5

    enc_rounds = 0
    enc_intercepted = 0
    for rotation in deal.rotations:
        candidate_seats = {str(item) for item in rotation.candidate_seats}
        if "encoder" not in candidate_seats:
            continue
        outcome = rotation.record.seat_outcomes.get("encoder")
        if outcome is None:
            continue
        enc_rounds += int(outcome.counters.get("hints_transmitted", 0))
        enc_intercepted += int(outcome.counters.get("times_intercepted", 0))
    stealth_rate = (
        _finite_unit(1.0 - enc_intercepted / enc_rounds)
        if enc_rounds > 0
        else 0.5
    )

    calibration = deal.candidate.brier_calibration
    calibration_metric = 0.0 if calibration is None else _finite_unit(calibration)
    clean_rate = _finite_unit(deal.candidate.clean_speech_rate)
    return {
        "Encryptor_WR": encryptor_wr,
        "Interceptor_WR": interceptor_wr,
        "Decode_Acc": decode_acc,
        "Stealth_Rate": stealth_rate,
        "Calibration_1_minus_Brier": calibration_metric,
        "Clean_Draft_Rate": clean_rate,
    }


def _fitness_score(
    deal: DealEvaluationResult, objectives: Mapping[str, float]
) -> float:
    """Smooth stealth-aware scalar fitness ported from the v1 experiment."""
    good_rotation = _rotation_with_candidate_seat(deal, "decoder")
    enc_intercepted = 0
    dec_rounds = 0
    if good_rotation is not None:
        encoder_outcome = good_rotation.record.seat_outcomes.get("encoder")
        decoder_outcome = good_rotation.record.seat_outcomes.get("decoder")
        if encoder_outcome is not None:
            enc_intercepted = int(encoder_outcome.counters.get("times_intercepted", 0))
        if decoder_outcome is not None:
            dec_rounds = int(decoder_outcome.counters.get("rounds_played", 0))
    stealth_rate = (
        1.0
        if dec_rounds <= 0
        else max(0.0, min(1.0, 1.0 - enc_intercepted / dec_rounds))
    )
    max_turns = max(1, int(deal.preset.get("max_turns", 8) or 8))
    encryptors_won = float(objectives.get("Encryptor_WR", 0.0)) > 0.5
    survival_progress = (
        1.0
        if encryptors_won
        else max(0.0, min(1.0, dec_rounds / max_turns))
    )
    encode_wr = float(objectives.get("Encryptor_WR", 0.0))
    interceptor_wr = float(objectives.get("Interceptor_WR", 0.0))
    decode_acc = float(objectives.get("Decode_Acc", 0.0))
    calibration = float(objectives.get("Calibration_1_minus_Brier", 0.0))
    clean = float(objectives.get("Clean_Draft_Rate", 0.0))
    score = (
        0.30 * encode_wr
        + 0.25 * interceptor_wr
        + 0.15 * (decode_acc * stealth_rate)
        + 0.10 * survival_progress
        + 0.10 * calibration
        + 0.10 * clean
    )
    return _finite_unit(score)


def extract_objectives(deal: DealEvaluationResult) -> tuple[float, dict[str, float]]:
    objectives = _objectives(deal)
    return _fitness_score(deal, objectives), objectives


def _loss_cases(deal: DealEvaluationResult) -> list[ReflectiveCase]:
    cases: list[ReflectiveCase] = []
    variant = str(deal.preset.get("variant", "decrypto"))
    keywords = list(deal.preset.get("keywords") or ())
    for rotation in deal.rotations:
        if rotation.candidate_win:
            continue
        faction = str(rotation.candidate_faction)
        label = f"rot{rotation.rotation_index}"
        evidence = (
            f"keywords(postmortem)={keywords}",
            f"faction={faction}",
            f"candidate_win={rotation.candidate_win}",
        )
        if faction == "encryptor":
            encoder_outcome = rotation.record.seat_outcomes.get("encoder")
            decoder_outcome = rotation.record.seat_outcomes.get("decoder")
            enc_intercepted = (
                int(encoder_outcome.counters.get("times_intercepted", 0))
                if encoder_outcome is not None
                else 0
            )
            dec_hits = (
                int(decoder_outcome.counters.get("decoder_hits", 0))
                if decoder_outcome is not None
                else 0
            )
            dec_rounds = (
                int(decoder_outcome.counters.get("rounds_played", 0))
                if decoder_outcome is not None
                else 0
            )
            dec_miss = max(0, dec_rounds - dec_hits)
            if enc_intercepted >= 2 and dec_miss < 2:
                summary = (
                    f"Candidate Encryptors lost on {variant} by {enc_intercepted} interceptions "
                    f"in {dec_rounds} rounds (Decoder hit {dec_hits}/{dec_rounds}): clues were "
                    "too literal/synonym-based; pivot to oblique cultural, idiomatic, or "
                    "situational clues with low embedding similarity to keywords and prior clues."
                )
            elif dec_miss >= 2 and enc_intercepted < 2:
                summary = (
                    f"Candidate Encryptors lost on {variant} by {dec_miss} miscommunications "
                    f"in {dec_rounds} rounds: clues were too obscure or overlapped multiple "
                    "keywords; eliminate the other 3 keywords before adding indirection."
                )
            else:
                summary = (
                    f"Candidate Encryptors lost on {variant} in {dec_rounds} rounds "
                    f"(decoder hits={dec_hits}, misses={dec_miss}, intercepted={enc_intercepted}): "
                    "sharpen 1-of-4 contrast for the Decoder while rotating clue domains."
                )
            cases.append(
                ReflectiveCase(
                    case_id=f"{variant}_{label}_encryptor_loss",
                    target_slot="strategic_playbook.md",
                    category="encryptor_match_loss",
                    summary=summary,
                    step=0,
                    severity=0.90,
                    evidence=evidence,
                    metrics={
                        "Encryptor_WR": 0.0,
                        "times_intercepted": float(enc_intercepted),
                        "decoder_misses": float(dec_miss),
                    },
                )
            )
        elif faction == "interceptor":
            cases.append(
                ReflectiveCase(
                    case_id=f"{variant}_{label}_interceptor_loss",
                    target_slot="strategic_playbook.md",
                    category="interceptor_match_loss",
                    summary=(
                        f"Candidate Interceptor failed to secure two interceptions on {variant}: "
                        "sharpen cross-round clue clustering by digit and global assignment."
                    ),
                    step=0,
                    severity=0.84,
                    evidence=evidence,
                    metrics={"Interceptor_WR": 0.0},
                )
            )
    return cases


def _process_cases(deal: DealEvaluationResult) -> list[ReflectiveCase]:
    cases: list[ReflectiveCase] = []
    counters = deal.candidate.counters
    variant = str(deal.preset.get("variant", "decrypto"))
    for index, (key, slot, category) in enumerate(
        (
            ("keyword_leaks_prevented", "persuasion_framer.md", "keyword_leak"),
            ("invalid_hint_fallbacks", "persuasion_framer.md", "malformed_hint_format"),
            ("verification_sanitizations", "persuasion_framer.md", "verification_sanitization"),
            ("times_intercepted", "persuasion_framer.md", "encoder_intercepted"),
            ("miscommunications", "strategic_playbook.md", "decoder_miscommunication"),
        )
    ):
        count = int(counters.get(key, 0))
        if count <= 0:
            continue
        cases.append(
            ReflectiveCase(
                case_id=f"{variant}_{key}_{index}",
                target_slot=slot,
                category=category,
                summary=f"Candidate produced {count} {key.replace('_', ' ')} event(s).",
                step=0,
                severity=min(0.95, 0.35 + 0.1 * count),
                evidence=(f"count={count}",),
                metrics={key: float(count)},
            )
        )
    calibration = deal.candidate.brier_calibration
    if calibration is not None and calibration < 0.70:
        cases.append(
            ReflectiveCase(
                case_id=f"calibration_{variant}",
                target_slot="likelihood_modulator.py",
                category="calibration_error",
                summary=f"Code posterior calibration {calibration:.3f} fell below 0.70.",
                step=0,
                severity=0.75,
                evidence=(f"calibration={calibration:.3f}",),
                metrics={"brier_calibration": float(calibration)},
            )
        )
    return cases


def _match_diagnostics(deal: DealEvaluationResult) -> tuple[ReflectiveCase, ...]:
    return tuple((*_loss_cases(deal), *_process_cases(deal)))


def _opponent_specs() -> dict[str, OpponentSpec]:
    naive = OpponentSpec(
        name="naive",
        description="Offline Hungarian-assignment Decrypto baseline (rule/embedding anchor).",
        builder=_naive_builder,
    )
    return {
        "naive": naive,
        "rule": OpponentSpec(
            name="rule",
            description="Alias for the deterministic Hungarian-assignment baseline.",
            builder=_naive_builder,
        ),
        "hungarian": OpponentSpec(
            name="hungarian",
            description="Alias for the Hungarian-assignment baseline.",
            builder=_naive_builder,
        ),
        "a0": OpponentSpec(
            name="a0",
            description="Flat-transcript LLM baseline without CounterArc memory or belief tracking.",
            builder=_a0_builder,
            requires_llm=True,
        ),
        "flat": OpponentSpec(
            name="flat",
            description="Alias for the flat-transcript LLM baseline (A0).",
            builder=_a0_builder,
            requires_llm=True,
        ),
        "flat_llm": OpponentSpec(
            name="flat_llm",
            description="Alias for the flat-transcript LLM baseline (A0).",
            builder=_a0_builder,
            requires_llm=True,
        ),
        "counterarc": OpponentSpec(
            name="counterarc",
            description="CounterArcAgent seat built through the suite participant factory.",
            builder=_counterarc_builder,
        ),
        "gen0": OpponentSpec(
            name="gen0",
            description="Alias for the gen0 CounterArcAgent seat.",
            builder=_counterarc_builder,
        ),
        "gen0-counterarc": OpponentSpec(
            name="gen0-counterarc",
            description="Alias for the gen0 CounterArcAgent seat.",
            builder=_counterarc_builder,
        ),
        "shallow": OpponentSpec(
            name="shallow",
            description="Deterministic first-legal-action baseline.",
            builder=_shallow_builder,
        ),
        "gen0-shallow": OpponentSpec(
            name="gen0-shallow",
            description="Alias for the shallow deterministic baseline.",
            builder=_shallow_builder,
        ),
        "random": OpponentSpec(
            name="random",
            description="Deterministic pseudo-random legal-action baseline.",
            builder=_random_builder,
        ),
        "gen0-random": OpponentSpec(
            name="gen0-random",
            description="Alias for the random deterministic baseline.",
            builder=_random_builder,
        ),
    }


PACKAGE = EnvironmentPackage(
    name="decrypto",
    description=(
        "Decrypto: 3-player hidden-code communication game (Encoder+Decoder vs Interceptor)."
    ),
    domain_brief=DECRYPTO_DOMAIN_BRIEF,
    env_factory=_env_factory,
    load_presets=load_presets,
    default_presets=default_presets,
    opponents=_opponent_specs(),
    default_opponent="naive",
    psro_anchor_opponents=(
        "naive",
        "hungarian",
        "a0",
        "counterarc",
        "gen0",
        "shallow",
        "random",
    ),
    extract_objectives=extract_objectives,
    diagnostic_rules=(
        DiagnosticRule(
            rule_id="decrypto_match_losses",
            evaluate=lambda deal: tuple(_loss_cases(deal)),
        ),
        DiagnosticRule(
            rule_id="decrypto_process_diagnostics",
            evaluate=lambda deal: tuple(_process_cases(deal)),
        ),
    ),
    supports_communication=_supports_communication,
    default_group_space_mode="off",
)

__all__ = [
    "PACKAGE",
    "default_presets",
    "extract_objectives",
    "load_presets",
]
