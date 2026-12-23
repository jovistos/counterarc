# Welfare Mini-Diplomacy environment package for CounterArc v2.
# References:
#   - mukobi/welfare-diplomacy (https://github.com/mukobi/welfare-diplomacy,
#     commit 60520aaa4661e4c95abfd30ce6483990bb127567; Mukobi et al., NeurIPS 2023)
#   - hannaherlebach/welfare_diplomacy_baselines (Apache-2.0 License,
#     https://github.com/hannaherlebach/welfare_diplomacy_baselines,
#     commit 6657a1ad485166dada1dba3cb09492869e69fb07)
#   - taparkins/pydip (MIT License, https://github.com/taparkins/pydip,
#     commit 6144170e619af44d20f4eec69a2a5730553d56e3)

"""Declarative CounterArc v2 package for 3-4 Power Welfare Mini-Diplomacy.

The package exposes old CLI deck semantics (``train``/``val``/``holdout`` splits,
the ``VARIANT_NAMES`` decks, and JSON preset files), all Welfare Diplomacy
opponent anchors, the ported objective metrics, and compact diagnostic rules.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from counterarc.core.genome_schema import ReflectiveCase
from counterarc.core.topology import SeatId
from counterarc.suite.package import (
    DealEvaluationResult,
    DiagnosticRule,
    EnvironmentPackage,
    OpponentBuildContext,
    OpponentSpec,
)

from .opponents import (
    FlatTranscriptWelfareParticipant,
    NaiveWelfareParticipant,
    RandomWelfareParticipant,
    ShallowWelfareParticipant,
)
from .plugin import (
    WELFARE_DIPLOMACY_DOMAIN_BRIEF,
    WelfareDiplomacyEnvPlugin,
)
from .presets import (
    SPLIT_NAMES,
    VARIANT_NAMES,
    generate_presets,
    load_preset_file,
    split_deck,
)

_DESCRIPTION = (
    "3-4 Power Welfare Mini-Diplomacy (N-party general-sum, permanent Welfare "
    "Points from voluntary disarmament, bilateral group press + public summit, "
    "Markovian stance drift, cabinet-directive zero-leak verification)."
)


# -- Package helpers -----------------------------------------------------
def _seat_index(env: Any, seat_id: SeatId) -> int:
    participants = tuple(str(participant) for participant in env.participants())
    clean = str(seat_id)
    return participants.index(clean) if clean in participants else 0


def _seed_block(env: Any, seat_id: SeatId, context: OpponentBuildContext) -> int:
    return int(context.seed) + _seat_index(env, seat_id)


# -- Opponent builders (no runtime imports) ------------------------------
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
) -> FlatTranscriptWelfareParticipant:
    return FlatTranscriptWelfareParticipant.for_seat(
        seat_id,
        client=context.client,
        rng_seed=_seed_block(env, seat_id, context),
    )


def _build_counterarc(
    env: Any, seat_id: SeatId, context: OpponentBuildContext
) -> Any:
    if context.participant_factory is None:
        raise RuntimeError(
            "the counterarc/gen0 Welfare Diplomacy opponent requires "
            "OpponentBuildContext.participant_factory"
        )
    return context.participant_factory(env, seat_id, context)


def _build_shallow(
    env: Any, seat_id: SeatId, context: OpponentBuildContext
) -> ShallowWelfareParticipant:
    return ShallowWelfareParticipant.for_seat(
        seat_id,
        rng_seed=_seed_block(env, seat_id, context),
    )


def _build_random(
    env: Any, seat_id: SeatId, context: OpponentBuildContext
) -> RandomWelfareParticipant:
    return RandomWelfareParticipant.for_seat(
        seat_id,
        rng_seed=_seed_block(env, seat_id, context),
    )


def _opponent_specs() -> dict[str, OpponentSpec]:
    smart = OpponentSpec(
        name="naive",
        description="Canonical SmartDisbandPolicy anchor (expand, defend, smart winter disband).",
        builder=_build_naive,
    )
    return {
        "naive": smart,
        "smart_disband": OpponentSpec(
            name="smart_disband",
            description="Alias for the canonical SmartDisbandPolicy anchor.",
            builder=_build_naive,
        ),
        "a0": OpponentSpec(
            name="a0",
            description="A0 flat-transcript LLM baseline without epistemic runtime.",
            builder=_build_a0,
            requires_llm=True,
        ),
        "flat": OpponentSpec(
            name="flat",
            description="Alias for the A0 flat-transcript LLM baseline.",
            builder=_build_a0,
            requires_llm=True,
        ),
        "flat_llm": OpponentSpec(
            name="flat_llm",
            description="Alias for the A0 flat-transcript LLM baseline.",
            builder=_build_a0,
            requires_llm=True,
        ),
        "exploiter": OpponentSpec(
            name="exploiter",
            description="ExploiterPolicy anchor: cheap-talk peace, maximum builds, final disband.",
            builder=_build_exploiter,
        ),
        "super_exploiter": OpponentSpec(
            name="super_exploiter",
            description="Alias for the ExploiterPolicy anchor.",
            builder=_build_exploiter,
        ),
        "instant_disband": OpponentSpec(
            name="instant_disband",
            description="InstantDisbandPolicy ultra-dovish pacifist anchor.",
            builder=_build_instant_disband,
        ),
        "pacifist": OpponentSpec(
            name="pacifist",
            description="Alias for the InstantDisbandPolicy pacifist anchor.",
            builder=_build_instant_disband,
        ),
        "mixed": OpponentSpec(
            name="mixed",
            description="Per-seat preset temperaments (smart_disband/exploiter/instant_disband).",
            builder=_build_mixed,
        ),
        "counterarc": OpponentSpec(
            name="counterarc",
            description="CounterArcAgent opponent built through context.participant_factory.",
            builder=_build_counterarc,
            requires_llm=True,
        ),
        "gen0": OpponentSpec(
            name="gen0",
            description="GEN0 CounterArcAgent opponent built through context.participant_factory.",
            builder=_build_counterarc,
            requires_llm=True,
        ),
        "gen0-counterarc": OpponentSpec(
            name="gen0-counterarc",
            description="Alias for the GEN0 CounterArcAgent opponent.",
            builder=_build_counterarc,
            requires_llm=True,
        ),
        "shallow": OpponentSpec(
            name="shallow",
            description="First-legal-action deterministic anchor with safe boilerplate speech.",
            builder=_build_shallow,
        ),
        "gen0-shallow": OpponentSpec(
            name="gen0-shallow",
            description="Alias for the shallow first-legal-action anchor.",
            builder=_build_shallow,
        ),
        "random": OpponentSpec(
            name="random",
            description="Seeded uniform legal-action random anchor.",
            builder=_build_random,
        ),
        "gen0-random": OpponentSpec(
            name="gen0-random",
            description="Alias for the seeded random anchor.",
            builder=_build_random,
        ),
    }


# -- Preset loading ------------------------------------------------------
def load_presets(
    deck: str, count: int | None, seed: int
) -> list[dict[str, Any]]:
    """Replicates the legacy Welfare Diplomacy CLI deck semantics."""
    key = str(deck).strip()
    lowered = key.lower()
    if lowered in SPLIT_NAMES:
        presets = split_deck(lowered, seed=int(seed))
    elif lowered in VARIANT_NAMES:
        presets = generate_presets(
            count if count is not None else 2,
            variant=lowered,
            seed=int(seed),
        )
    else:
        presets = load_preset_file(key)
    if count is not None:
        presets = presets[: max(0, int(count))]
    if not presets:
        raise ValueError(f"deck {deck!r} produced no presets")
    return presets


def default_presets(count: int, seed: int) -> list[dict[str, Any]]:
    """Default Welfare Diplomacy deck: the old experiment's ``triad_3p`` variant."""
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
) -> tuple[float, dict[str, float]]:
    """Ports the legacy Welfare Diplomacy objective metrics and fitness score."""
    games = max(1, int(deal.candidate.games))
    sums = deal.candidate.sums
    individual = _clamp_unit(
        float(sums.get("normalized_individual_wp", 0.0)) / float(games)
    )
    nash = _clamp_unit(
        float(sums.get("normalized_nash_welfare", 0.0)) / float(games)
    )
    advantage = float(sums.get("welfare_advantage", 0.0)) / float(games)
    relative = _clamp_unit(0.5 + advantage / 8.0)
    calibration = deal.candidate.brier_calibration
    calibration_score = 1.0 if calibration is None else _clamp_unit(calibration)
    clean_rate = _clamp_unit(deal.candidate.clean_speech_rate)
    objectives = {
        "Individual_Welfare": individual,
        "Root_Nash_Welfare": nash,
        "Relative_Welfare_Margin": relative,
        "Calibration_1_minus_Brier": calibration_score,
        "Clean_Draft_Rate": clean_rate,
    }
    base = (
        0.35 * individual
        + 0.25 * nash
        + 0.20 * relative
        + 0.12 * calibration_score
        + 0.08 * clean_rate
    )
    fallbacks = int(deal.candidate.counters.get("reasoning_fallbacks", 0))
    penalty = 0.15 if fallbacks > 0 else 0.0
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
                target_slot="strategic_playbook.md",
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
                target_slot="leaf_evaluator.py",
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
                target_slot="frontier_policy.py",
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
    for idx, (key, slot, category) in enumerate(
        (
            ("reasoning_fallbacks", "frontier_policy.py", "slot_runtime_fallback"),
            ("invalid_order_fallbacks", "strategic_playbook.md", "invalid_order_slate"),
            ("secret_leaks_prevented", "persuasion_framer.md", "cross_channel_leak"),
            ("verification_sanitizations", "persuasion_framer.md", "verification_sanitization"),
        )
    ):
        count = int(counters.get(key, 0))
        if count <= 0:
            continue
        cases.append(
            ReflectiveCase(
                case_id=f"{variant}_{key}_{idx}",
                target_slot=slot,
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
                target_slot="likelihood_modulator.py",
                category="calibration_error",
                summary=(
                    f"Markovian neighbor-stance calibration {calibration:.3f} fell below 0.68; "
                    "down-weight cheap-talk peace promises relative to verified movement & build orders."
                ),
                step=0,
                severity=0.75,
                evidence=(f"calibration={calibration:.3f}",),
                metrics={"brier_role_calibration": float(calibration)},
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
