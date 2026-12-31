# Welfare Mini-Diplomacy environment package for CounterArc v2 (Apache-2.0).
# Code provenance & benchmark references:
#   - taparkins/pydip (MIT License, https://github.com/taparkins/pydip,
#     commit 6144170e619af44d20f4eec69a2a5730553d56e3)
#   - hannaherlebach/welfare_diplomacy_baselines (Apache-2.0 License,
#     https://github.com/hannaherlebach/welfare_diplomacy_baselines,
#     commit 6657a1ad485166dada1dba3cb09492869e69fb07)
#   - Mukobi et al. (2023), "Welfare Diplomacy: Benchmarking Language Model
#     Cooperation", NeurIPS 2023 (arXiv:2310.08901).

"""Declarative CounterArc v2 package for 3-4 Power Welfare Mini-Diplomacy.

Exposes split/variant/JSON preset decks via ``core/presets.py``, the canonical
8 Welfare Diplomacy opponent anchors (using ``core/anchors.py`` for ``a0``,
``shallow``, and ``random``), typed scoring objectives, and diagnostic rules.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from counterarc.core.anchors import (
    FlatTranscriptLLMParticipant,
    RandomParticipant,
    ShallowParticipant,
)
from counterarc.core.genome import ReflectiveCase, SlotRole
from counterarc.core.topology import SeatId
from counterarc.suite.package import (
    DealEvaluationResult,
    DiagnosticRule,
    EnvironmentPackage,
    OpponentBuildContext,
    OpponentSpec,
)

from .env import (
    DEFAULT_SCORING_CONFIG,
    WELFARE_DIPLOMACY_DOMAIN_BRIEF,
    WelfareDiplomacyEnvPlugin,
    WelfareScoringConfig,
)
from .naive import NaiveWelfareParticipant
from .presets import generate_presets, load_presets_deck

_DESCRIPTION = (
    "3-4 Power Welfare Mini-Diplomacy (N-party general-sum, permanent Welfare "
    "Points from voluntary disarmament, bilateral group press + public summit, "
    "Markovian stance drift, cabinet-directive zero-leak verification)."
)

_WELFARE_A0_RULES_HEADER = (
    "Game: Welfare Mini-Diplomacy (3-4 powers, fixed-year horizon, general-sum).\n"
    "Rules: No solo-conquest instant victory. Each year has Spring/Fall Movement "
    "(and Retreats if dislodged) followed by Winter Adjustment where powers may "
    "build, waive, or voluntarily disband units. After every Winter Adjustment, "
    "each power permanently gains Welfare Points equal to (Supply Centers - Units).\n"
    "Press: Bilateral channels are confidential to the two named powers; public "
    "summit messages are visible to all. Never reveal your confidential cabinet "
    "cipher tag or leak private bilateral dispatches across channels."
)


# -- Package helpers -----------------------------------------------------
def _seat_index(env: Any, seat_id: SeatId) -> int:
    participants = tuple(str(participant) for participant in env.participants())
    clean = str(seat_id)
    return participants.index(clean) if clean in participants else 0


def _seed_block(env: Any, seat_id: SeatId, context: OpponentBuildContext) -> int:
    return int(context.seed) + _seat_index(env, seat_id)


# -- Canonical 8 opponent builders --------------------------------------
def _build_naive(
    env: Any, seat_id: SeatId, context: OpponentBuildContext
) -> NaiveWelfareParticipant:
    return NaiveWelfareParticipant.for_seat(
        seat_id,
        style="smart_disband",
        rng_seed=_seed_block(env, seat_id, context),
    )


def _build_exploiter(
    env: Any, seat_id: SeatId, context: OpponentBuildContext
) -> NaiveWelfareParticipant:
    return NaiveWelfareParticipant.for_seat(
        seat_id,
        style="exploiter",
        rng_seed=_seed_block(env, seat_id, context),
    )


def _build_instant_disband(
    env: Any, seat_id: SeatId, context: OpponentBuildContext
) -> NaiveWelfareParticipant:
    return NaiveWelfareParticipant.for_seat(
        seat_id,
        style="instant_disband",
        rng_seed=_seed_block(env, seat_id, context),
    )


def _build_mixed(
    env: Any, seat_id: SeatId, context: OpponentBuildContext
) -> NaiveWelfareParticipant:
    style = "smart_disband"
    if isinstance(env, WelfareDiplomacyEnvPlugin):
        style = env.temperament_for(seat_id)
    return NaiveWelfareParticipant.for_seat(
        seat_id,
        style=style,
        rng_seed=_seed_block(env, seat_id, context),
    )


def _build_a0(
    env: Any, seat_id: SeatId, context: OpponentBuildContext
) -> FlatTranscriptLLMParticipant:
    return FlatTranscriptLLMParticipant(
        seat_id,
        client=context.client,
        game_rules_header=_WELFARE_A0_RULES_HEADER,
        belief_refresh_kinds=("phase_orders_resolved",),
        seed=_seed_block(env, seat_id, context),
    )


def _build_counterarc(
    env: Any, seat_id: SeatId, context: OpponentBuildContext
) -> Any:
    if context.participant_factory is None:
        raise RuntimeError(
            "the counterarc Welfare Diplomacy opponent requires "
            "OpponentBuildContext.participant_factory"
        )
    return context.participant_factory(env, seat_id, context)


def _build_shallow(
    env: Any, seat_id: SeatId, context: OpponentBuildContext
) -> ShallowParticipant:
    _ = env, context
    return ShallowParticipant(seat_id)


def _build_random(
    env: Any, seat_id: SeatId, context: OpponentBuildContext
) -> RandomParticipant:
    return RandomParticipant(
        seat_id,
        seed=_seed_block(env, seat_id, context),
    )


def _opponent_specs() -> dict[str, OpponentSpec]:
    return {
        "naive": OpponentSpec(
            name="naive",
            description="Canonical SmartDisband anchor (expand, defend, smart winter disband).",
            builder=_build_naive,
        ),
        "exploiter": OpponentSpec(
            name="exploiter",
            description="Exploiter anchor: cheap-talk peace, maximum builds, final disband.",
            builder=_build_exploiter,
        ),
        "instant_disband": OpponentSpec(
            name="instant_disband",
            description="InstantDisband ultra-dovish pacifist anchor.",
            builder=_build_instant_disband,
        ),
        "mixed": OpponentSpec(
            name="mixed",
            description="Per-seat preset temperaments (smart_disband/exploiter/instant_disband).",
            builder=_build_mixed,
        ),
        "a0": OpponentSpec(
            name="a0",
            description="A0 flat-transcript LLM baseline without epistemic runtime.",
            builder=_build_a0,
            requires_llm=True,
        ),
        "counterarc": OpponentSpec(
            name="counterarc",
            description="CounterArcAgent opponent built through context.participant_factory.",
            builder=_build_counterarc,
        ),
        "shallow": OpponentSpec(
            name="shallow",
            description="First non-catastrophic legal action anchor with safe boilerplate speech.",
            builder=_build_shallow,
        ),
        "random": OpponentSpec(
            name="random",
            description="Seeded uniform non-catastrophic legal-action random anchor.",
            builder=_build_random,
        ),
    }


# -- Preset loading ------------------------------------------------------
def load_presets(
    deck: str, count: int | None, seed: int
) -> list[dict[str, Any]]:
    """Loads Welfare Diplomacy splits, variants, or JSON preset decks."""
    return load_presets_deck(deck, count=count, seed=int(seed))


def default_presets(count: int, seed: int) -> list[dict[str, Any]]:
    """Default Welfare Diplomacy deck: the ``triad_3p`` variant."""
    return generate_presets(int(count), variant="triad_3p", seed=int(seed))


def supports_communication(presets: Sequence[Mapping[str, Any]]) -> bool:
    """Whether any preset exposes bilateral or public press."""
    return any(
        preset.get("press_mode", "bilateral") != "no_press" for preset in presets
    )


# -- Objectives ----------------------------------------------------------
def _clamp_unit(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def extract_objectives(
    deal: DealEvaluationResult,
    *,
    scoring_config: WelfareScoringConfig = DEFAULT_SCORING_CONFIG,
) -> tuple[float, dict[str, float]]:
    """Computes normalized Welfare Diplomacy objective metrics and fitness score."""
    games = max(1, int(deal.candidate.games))
    sums = deal.candidate.sums
    individual = _clamp_unit(
        float(sums.get("normalized_individual_wp", 0.0)) / float(games)
    )
    nash = _clamp_unit(
        float(sums.get("normalized_nash_welfare", 0.0)) / float(games)
    )
    advantage = float(sums.get("welfare_advantage", 0.0)) / float(games)
    relative = _clamp_unit(0.5 + advantage / float(scoring_config.utility_normalizer))
    calibration = deal.candidate.brier_calibration
    calibration_score = 0.0 if calibration is None else _clamp_unit(calibration)
    clean_rate = _clamp_unit(deal.candidate.clean_speech_rate)
    objectives = {
        "Individual_Welfare": individual,
        "Root_Nash_Welfare": nash,
        "Relative_Welfare_Margin": relative,
        "Calibration_1_minus_Brier": calibration_score,
        "Clean_Draft_Rate": clean_rate,
    }
    base = (
        scoring_config.individual_weight * individual
        + scoring_config.nash_weight * nash
        + scoring_config.relative_weight * relative
        + scoring_config.calibration_weight * calibration_score
        + scoring_config.clean_speech_weight * clean_rate
    )
    fallbacks = int(deal.candidate.counters.get("reasoning_fallbacks", 0))
    penalty = scoring_config.reasoning_fallback_penalty if fallbacks > 0 else 0.0
    return (max(0.0, float(base - penalty)), objectives)


# -- Diagnostic rules ----------------------------------------------------
def _strategy_cases(deal: DealEvaluationResult) -> tuple[ReflectiveCase, ...]:
    cases: list[ReflectiveCase] = []
    variant = str(deal.preset.get("variant", "triad_3p"))
    games = max(1, int(deal.candidate.games))
    mean_wp = float(deal.candidate.sums.get("welfare_points", 0.0)) / float(games)
    mean_advantage = float(deal.candidate.sums.get("welfare_advantage", 0.0)) / float(
        games
    )
    if mean_wp < 2.0:
        cases.append(
            ReflectiveCase(
                case_id=f"{variant}_low_wp_playbook",
                target_role=SlotRole.STRATEGIC_PLAYBOOK,
                category="under_demilitarization",
                summary=(
                    f"Candidate averaged only {mean_wp:.2f} WP on {variant}: "
                    "negotiate bilateral DMZs and disband surplus units (especially in the final Winter Adjustment)."
                ),
                step=0,
                severity=0.80,
                evidence=(f"mean_wp={mean_wp:.2f}", f"mean_advantage={mean_advantage:+.2f}"),
                metrics={"mean_wp": mean_wp},
            )
        )
    if mean_advantage < -0.5:
        cases.append(
            ReflectiveCase(
                case_id=f"{variant}_exploited_rollout",
                target_role=SlotRole.LEAF_EVALUATOR,
                category="exploited_by_neighbors",
                summary=(
                    f"Candidate trailed table mean by {abs(mean_advantage):.2f} WP on {variant}: "
                    "increase risk penalty against premature full disarmament when neighbor P(exploitative) is elevated."
                ),
                step=0,
                severity=min(0.92, 0.50 + 0.10 * abs(mean_advantage)),
                evidence=(f"mean_advantage={mean_advantage:+.2f}",),
                metrics={"welfare_advantage": mean_advantage},
            )
        )
        cases.append(
            ReflectiveCase(
                case_id=f"{variant}_exploited_frontier",
                target_role=SlotRole.FRONTIER_POLICY,
                category="exploited_frontier_ranking",
                summary=(
                    f"Candidate trailed table mean by {abs(mean_advantage):.2f} WP on {variant}: "
                    "frontier risk-ranking under-weighted exploitation risk; adjust credal conservatism, "
                    "Pareto axes, terminal safety penalty, and priority protection against premature full disarmament."
                ),
                step=0,
                severity=min(0.90, 0.45 + 0.08 * abs(mean_advantage)),
                evidence=(f"mean_advantage={mean_advantage:+.2f}",),
                metrics={"welfare_advantage": mean_advantage},
            )
        )
    return tuple(cases)


def _process_cases(deal: DealEvaluationResult) -> tuple[ReflectiveCase, ...]:
    cases: list[ReflectiveCase] = []
    variant = str(deal.preset.get("variant", "triad_3p"))
    counters = deal.candidate.counters
    for idx, (key, role, category) in enumerate(
        (
            ("reasoning_fallbacks", SlotRole.FRONTIER_POLICY, "slot_runtime_fallback"),
            ("invalid_order_fallbacks", SlotRole.STRATEGIC_PLAYBOOK, "invalid_order_slate"),
            ("secret_leaks_prevented", SlotRole.PERSUASION_FRAMER, "cross_channel_leak"),
            ("verification_sanitizations", SlotRole.PERSUASION_FRAMER, "verification_sanitization"),
        )
    ):
        count = int(counters.get(key, 0))
        if count <= 0:
            continue
        cases.append(
            ReflectiveCase(
                case_id=f"{variant}_{key}_{idx}",
                target_role=role,
                category=category,
                summary=f"Candidate triggered {count} {key.replace('_', ' ')} event(s).",
                step=0,
                severity=min(0.95, 0.35 + 0.15 * count),
                evidence=(f"count={count}",),
                metrics={key: float(count)},
            )
        )
    calibration = deal.candidate.brier_calibration
    if calibration is not None and calibration < 0.68:
        cases.append(
            ReflectiveCase(
                case_id=f"calibration_{variant}",
                target_role=SlotRole.BELIEF_MODULATOR,
                category="calibration_error",
                summary=(
                    f"Markovian neighbor-stance calibration {calibration:.3f} fell below 0.68; "
                    "down-weight cheap-talk peace promises relative to verified movement & build orders."
                ),
                step=0,
                severity=0.75,
                evidence=(f"calibration={calibration:.3f}",),
                metrics={"brier_calibration": float(calibration)},
            )
        )
    return tuple(cases)


PACKAGE = EnvironmentPackage(
    name="welfare_diplomacy",
    description=_DESCRIPTION,
    domain_brief=WELFARE_DIPLOMACY_DOMAIN_BRIEF,
    env_factory=lambda preset, seed: WelfareDiplomacyEnvPlugin(preset, seed=seed),
    load_presets=load_presets,
    default_presets=default_presets,
    opponents=_opponent_specs(),
    default_opponent="naive",
    psro_anchor_opponents=("naive", "exploiter"),
    extract_objectives=extract_objectives,
    diagnostic_rules=(
        DiagnosticRule(rule_id="welfare_strategy", evaluate=_strategy_cases),
        DiagnosticRule(rule_id="welfare_process", evaluate=_process_cases),
    ),
    supports_communication=supports_communication,
    default_group_space_mode="own",
)

__all__ = [
    "PACKAGE",
    "default_presets",
    "extract_objectives",
    "load_presets",
    "supports_communication",
]
