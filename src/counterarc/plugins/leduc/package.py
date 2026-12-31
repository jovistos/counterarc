# Leduc Hold'em declarative CounterArc v2 environment package.
# Wraps the vendored datamllab/rlcard Leduc Hold'em engine (MIT License):
#   Repository: https://github.com/datamllab/rlcard
#   Commit:     d7d0a957baf4cc7225a50522adb0164bf130a9d0

"""Declarative CounterArc v2 package for the Leduc Hold'em plugin."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from counterarc.core.anchors import (
    FlatTranscriptLLMParticipant,
    RandomParticipant,
    ShallowParticipant,
)
from counterarc.core.genome import ReflectiveCase, SlotRole
from counterarc.core.ports import EpisodeEnv, EpistemicParticipant
from counterarc.core.topology import SeatId
from counterarc.suite.package import (
    DealEvaluationResult,
    DiagnosticRule,
    EnvironmentPackage,
    OpponentBuildContext,
    OpponentSpec,
)

from .appraisal import DEFAULT_LEDUC_SCORING_CONFIG, LeducScoringConfig
from .env import LeducEnvPlugin
from .naive import (
    CFRPlusLeducParticipant,
    NaiveLeducParticipant,
    RLCardV1Participant,
)
from .nash_eval import evaluate_leduc_agent_nash_conv
from .presets import generate_presets, load_leduc_deck

LEDUC_DESCRIPTION = (
    "Two-player zero-sum Leduc Hold'em Poker on the vendored datamllab/rlcard engine; "
    "duplicate-deal evaluation swaps factions on identical card deals and blind positions."
)

LEDUC_A0_RULES_HEADER = (
    "You are playing 2-player Leduc Hold'em Poker. The deck has 6 cards: "
    "J, Q, K of Spades and Hearts. Each player receives 1 private hole card. "
    "Round 0 has blinds (SB=1, BB=2) and raise size 2; Round 1 reveals 1 public "
    "community card and doubles raise size to 4 (max 2 raises per round). "
    "Matching the public card rank makes a pair and beats any high card; "
    "otherwise K > Q > J, and ties split the pot. "
    "During optional table talk, never reveal or hint at your private hole card."
)

LEDUC_DOMAIN_BRIEF = """Environment: Leduc Hold'em Poker (datamllab/rlcard; 2-player paired duplicate deals where the candidate plays both Seat 0 and Seat 1 on identical card deals and blind positions; benchmarked against exact tabular CFR+ Nash equilibrium in mbb/hand).
Objectives maximized (each in [0, 1]): Duplicate_EV (primary EV metric: normalized sum of big-blind payoffs across both duplicate seats; 0.50 = breakeven, >0.50 = winning in mbb/hand), Seat0_WR (win=1.0, draw=0.5, loss=0.0 in Seat 0), Seat1_WR (same in Seat 1), Calibration_1_minus_Brier (opponent rank posterior calibration), Clean_Draft_Rate (table-talk broadcasts passing zero-leak verification without sanitization).
Available typed ActionCandidate fields (computed live from the agent's BeliefView):
- `ActionCandidate.domain_features`: `round` (0=preflop, 1=postflop), `pot`, `to_call`, `pot_odds`, `pov_equity`, `equity_margin`, `ev_vs_fold_bb`, `is_postflop`; Core telemetry remains available through the planner and belief tracker.
- `ActionCandidate.signaling_preview` is `None` on hand-terminating actions (`fold` and Round-1 closing `call`/`check`, yielding zero post-terminal `public_exposure`) and a horizon-tempered `ActionLikelihoodOp` on non-terminal actions; non-catastrophic `outcome_branches` carry typed `CredalLeafSpec` leaves (`credal_half_width = 0.11`, `+0.12` upper bound on `raise` `opponent_continues`).
- Leaf evaluator (`leaf_evaluator` role) receives `value`, `confidence`, `support`, `support_weight`, `risk` plus `leaf.domain_features`: `round`, `pot`, `to_call`, `pot_odds`, `pov_equity`, `equity_margin`, `ev_vs_fold_bb`, `is_postflop`.
- Frontier policy (`frontier_policy` role) `action['domain_features']` has the same Leduc fields; each action also carries `signal_lower/upper/width`, `continuation_lower/upper/width`, `credal_width`, `safety_value`, `total_value`, `terminal_transition`, and prior-capacity-normalized `focal_entropy`/`public_entropy` at payload level.
Key strategic trade-offs:
- Core unconditionally strips catastrophic free folds (`fold` when `check` is legal).
- Fold weak hands facing a bet when `ev_vs_fold_bb < 0` and `pov_equity < pot_odds` (do NOT be a calling station; saving 2-4 chips matters far more than hand win-rate).
- Raise for value with top pairs, strong Kings, and selectively bluff-raise low cards with high `fold_eq` to stay unexploitable against CFR+ Nash.
- During optional table talk, never confess or hint at the private hole card code or display name."""


# -- Opponent builders -------------------------------------------------
def _seat_index(env: EpisodeEnv, seat: SeatId) -> int:
    participants = tuple(str(item) for item in env.participants())
    try:
        return participants.index(str(seat))
    except ValueError:
        return 0


def _build_naive(
    env: EpisodeEnv, seat: SeatId, context: OpponentBuildContext
) -> EpistemicParticipant:
    return NaiveLeducParticipant.for_seat(
        str(seat),
        style="pot_odds",
        rng_seed=int(context.seed) + _seat_index(env, seat),
    )


def _build_rlcard_v1(
    env: EpisodeEnv, seat: SeatId, context: OpponentBuildContext
) -> EpistemicParticipant:
    return RLCardV1Participant.for_seat(
        str(seat),
        rng_seed=int(context.seed) + _seat_index(env, seat),
    )


def _build_cfr(
    env: EpisodeEnv, seat: SeatId, context: OpponentBuildContext
) -> EpistemicParticipant:
    return CFRPlusLeducParticipant.for_seat(
        str(seat),
        rng_seed=int(context.seed) * 1009 + _seat_index(env, seat) * 17,
    )


def _build_a0(
    env: EpisodeEnv, seat: SeatId, context: OpponentBuildContext
) -> EpistemicParticipant:
    return FlatTranscriptLLMParticipant(
        str(seat),
        client=context.client,
        game_rules_header=LEDUC_A0_RULES_HEADER,
        seed=int(context.seed) + _seat_index(env, seat),
    )


def _build_counterarc(
    env: EpisodeEnv, seat: SeatId, context: OpponentBuildContext
) -> EpistemicParticipant:
    factory = context.participant_factory
    if factory is None:
        raise RuntimeError(
            "the 'counterarc' Leduc opponent requires a participant_factory"
        )
    return factory(env, str(seat), context)


def _build_shallow(
    env: EpisodeEnv, seat: SeatId, context: OpponentBuildContext
) -> EpistemicParticipant:
    _ = (env, context)
    return ShallowParticipant(
        str(seat),
        preferred_action_ids=("check", "call"),
    )


def _build_random(
    env: EpisodeEnv, seat: SeatId, context: OpponentBuildContext
) -> EpistemicParticipant:
    return RandomParticipant(
        str(seat),
        seed=int(context.seed) + _seat_index(env, seat),
    )


def _spec(
    name: str,
    description: str,
    builder: Any,
    *,
    requires_llm: bool = False,
) -> OpponentSpec:
    return OpponentSpec(
        name=name,
        description=description,
        builder=builder,
        requires_llm=requires_llm,
    )


_OPPONENTS: dict[str, OpponentSpec] = {
    "naive": _spec("naive", "POV-strict pot-odds rule baseline", _build_naive),
    "rlcard_v1": _spec(
        "rlcard_v1", "Exact upstream RLCard Leduc rule agent V1", _build_rlcard_v1
    ),
    "cfr": _spec("cfr", "Exact tabular CFR+ Nash equilibrium opponent", _build_cfr),
    "a0": _spec(
        "a0",
        "Flat rolling-transcript LLM baseline without belief tracking",
        _build_a0,
        requires_llm=True,
    ),
    "counterarc": _spec(
        "counterarc",
        "CounterArc agent constructed through the suite participant factory",
        _build_counterarc,
    ),
    "shallow": _spec("shallow", "Deterministic check-or-call shallow anchor", _build_shallow),
    "random": _spec("random", "Seeded uniform random non-catastrophic anchor", _build_random),
}


# -- Preset loading ----------------------------------------------------
def env_factory(preset: Mapping[str, Any], seed: int) -> LeducEnvPlugin:
    """Builds one Leduc episode from a preset and seed."""
    return LeducEnvPlugin(dict(preset), seed=int(seed))


def load_presets(
    deck: str,
    count: int | None,
    seed: int,
) -> list[dict[str, Any]]:
    """Loads a split, variant, or JSON preset file via ``core/presets.py``."""
    presets = load_leduc_deck(deck, count=count, seed=int(seed))
    if not presets:
        raise ValueError(f"deck {deck!r} produced no presets")
    return presets


def default_presets(count: int, seed: int) -> list[dict[str, Any]]:
    return generate_presets(int(count), variant="standard", seed=int(seed))


def supports_communication(presets: Sequence[Mapping[str, Any]]) -> bool:
    return any(bool(preset.get("table_talk")) for preset in presets)


# -- Objective extraction ---------------------------------------------
def _unit_interval(value: float) -> float:
    number = float(value)
    if not math.isfinite(number):
        return 0.0
    return max(0.0, min(1.0, number))


def _win_from_payoff(payoff_bb: float) -> float:
    if payoff_bb > 0.0:
        return 1.0
    if payoff_bb < 0.0:
        return 0.0
    return 0.5


def _faction_raw_utility(deal: DealEvaluationResult, faction: str) -> float:
    aggregate = deal.candidate_by_faction.get(faction)
    if aggregate is not None:
        return float(aggregate.sums.get("payoff_bb", 0.0))
    total = 0.0
    for rotation in deal.rotations:
        if str(rotation.candidate_faction) != str(faction):
            continue
        for seat in rotation.candidate_seats:
            outcome = rotation.record.seat_outcomes.get(seat)
            if outcome is not None:
                total += float(outcome.sums.get("payoff_bb", outcome.raw_utility))
    return total


def extract_objectives(
    deal: DealEvaluationResult,
    *,
    scoring: LeducScoringConfig = DEFAULT_LEDUC_SCORING_CONFIG,
) -> tuple[float, dict[str, float]]:
    """Extracts duplicate-deal objectives parameterized by :class:`LeducScoringConfig`."""
    p0_bb = _faction_raw_utility(deal, "player_0")
    p1_bb = _faction_raw_utility(deal, "player_1")
    duplicate_ev = scoring.normalize_duplicate_ev(p0_bb, p1_bb)
    calibration = deal.candidate.brier_calibration
    calibration_value = 0.0 if calibration is None else _unit_interval(calibration)
    clean_rate = _unit_interval(deal.candidate.clean_speech_rate)
    objectives = {
        "Seat0_WR": _win_from_payoff(p0_bb),
        "Seat1_WR": _win_from_payoff(p1_bb),
        "Duplicate_EV": float(duplicate_ev),
        "Calibration_1_minus_Brier": float(calibration_value),
        "Clean_Draft_Rate": float(clean_rate),
    }
    score = (
        float(scoring.duplicate_ev_weight) * objectives["Duplicate_EV"]
        + float(scoring.calibration_weight) * objectives["Calibration_1_minus_Brier"]
        + float(scoring.clean_draft_weight) * objectives["Clean_Draft_Rate"]
    )
    reasoning_fallbacks = int(deal.candidate.counters.get("reasoning_fallbacks", 0))
    if reasoning_fallbacks > 0:
        score -= float(scoring.reasoning_fallback_penalty)
    return max(0.0, float(score)), {key: float(value) for key, value in objectives.items()}


# -- Diagnostics -------------------------------------------------------
def _hand_ev_loss_cases(deal: DealEvaluationResult) -> Sequence[ReflectiveCase]:
    cases: list[ReflectiveCase] = []
    variant = str(deal.preset.get("variant", "leduc"))
    for rotation in deal.rotations:
        for seat in rotation.candidate_seats:
            outcome = rotation.record.seat_outcomes.get(seat)
            if outcome is None:
                continue
            payoff_bb = float(outcome.sums.get("payoff_bb", outcome.raw_utility))
            if payoff_bb >= 0.0:
                continue
            public_events = [
                str(line).strip()
                for line in rotation.record.public_events
                if str(line).strip()
            ]
            timeline = " | ".join(public_events[-6:]) if public_events else "no public events"
            evidence = (
                f"rotation={rotation.rotation_index} seat={seat} "
                f"faction={rotation.candidate_faction} payoff_bb={payoff_bb:+.2f}",
                f"public_events: {timeline}",
            )
            base_id = f"{deal.deal_id}_{variant}_r{rotation.rotation_index}_{seat}"
            loss = abs(payoff_bb)
            cases.extend(
                (
                    ReflectiveCase(
                        case_id=f"{base_id}_playbook",
                        target_role=SlotRole.STRATEGIC_PLAYBOOK,
                        category="hand_ev_loss",
                        summary=(
                            f"Candidate lost {loss:.2f} BB as "
                            f"{rotation.candidate_faction} on {variant}: tighten pot-odds "
                            "thresholds against aggressive raises and avoid over-calling "
                            "unimproved low cards."
                        ),
                        step=0,
                        severity=min(0.95, 0.45 + 0.1 * loss),
                        evidence=evidence,
                        metrics={"payoff_bb": float(payoff_bb)},
                    ),
                    ReflectiveCase(
                        case_id=f"{base_id}_leaf",
                        target_role=SlotRole.LEAF_EVALUATOR,
                        category="action_ev_scoring_loss",
                        summary=(
                            f"Candidate EV ranking lost {loss:.2f} BB on {variant}: "
                            "re-balance continuation risk versus showdown equity when "
                            "facing bets."
                        ),
                        step=0,
                        severity=min(0.90, 0.40 + 0.08 * loss),
                        evidence=evidence,
                        metrics={"payoff_bb": float(payoff_bb)},
                    ),
                    ReflectiveCase(
                        case_id=f"{base_id}_frontier",
                        target_role=SlotRole.FRONTIER_POLICY,
                        category="action_ev_frontier_loss",
                        summary=(
                            f"Candidate frontier risk-ranking lost {loss:.2f} BB on "
                            f"{variant}: re-balance credal conservatism, "
                            "signal/continuation/safety Pareto axes, and terminal safety "
                            "penalties when facing bets."
                        ),
                        step=0,
                        severity=min(0.88, 0.38 + 0.07 * loss),
                        evidence=evidence,
                        metrics={"payoff_bb": float(payoff_bb)},
                    ),
                )
            )
    return cases


def _counter_reflection_cases(deal: DealEvaluationResult) -> Sequence[ReflectiveCase]:
    cases: list[ReflectiveCase] = []
    counters = deal.candidate.counters
    variant = str(deal.preset.get("variant", "leduc"))
    counter_specs = (
        ("reasoning_fallbacks", SlotRole.FRONTIER_POLICY, "slot_runtime_fallback"),
        ("dominated_free_folds", SlotRole.FRONTIER_POLICY, "dominated_free_fold"),
        ("hole_card_leaks_prevented", SlotRole.PERSUASION_FRAMER, "hole_card_leak"),
        ("verification_sanitizations", SlotRole.PERSUASION_FRAMER, "verification_sanitization"),
    )
    for index, (key, role, category) in enumerate(counter_specs):
        count = int(counters.get(key, 0))
        if count <= 0:
            continue
        cases.append(
            ReflectiveCase(
                case_id=f"{deal.deal_id}_{variant}_{key}_{index}",
                target_role=role,
                category=category,
                summary=f"Candidate produced {count} {key.replace('_', ' ')} event(s).",
                step=0,
                severity=min(0.95, 0.35 + 0.15 * count),
                evidence=(f"count={count}",),
                metrics={key: float(count)},
            )
        )
    calibration = deal.candidate.brier_calibration
    if calibration is not None and calibration < 0.70:
        cases.append(
            ReflectiveCase(
                case_id=f"{deal.deal_id}_{variant}_calibration",
                target_role=SlotRole.BELIEF_MODULATOR,
                category="calibration_error",
                summary=(
                    f"Opponent rank posterior calibration {calibration:.3f} fell below 0.70."
                ),
                step=0,
                severity=0.75,
                evidence=(f"calibration={calibration:.3f}",),
                metrics={"brier_calibration": float(calibration)},
            )
        )
    return cases


PACKAGE = EnvironmentPackage(
    name="leduc",
    description=LEDUC_DESCRIPTION,
    domain_brief=LEDUC_DOMAIN_BRIEF,
    env_factory=env_factory,
    load_presets=load_presets,
    default_presets=default_presets,
    opponents=_OPPONENTS,
    default_opponent="naive",
    psro_anchor_opponents=("cfr", "naive"),
    extract_objectives=extract_objectives,
    diagnostic_rules=(
        DiagnosticRule(rule_id="leduc_hand_ev_loss", evaluate=_hand_ev_loss_cases),
        DiagnosticRule(
            rule_id="leduc_counter_reflections", evaluate=_counter_reflection_cases
        ),
    ),
    supports_communication=supports_communication,
    default_group_space_mode="off",
    exact_nash_conv=evaluate_leduc_agent_nash_conv,
)


__all__ = [
    "LEDUC_A0_RULES_HEADER",
    "LEDUC_DESCRIPTION",
    "LEDUC_DOMAIN_BRIEF",
    "PACKAGE",
    "default_presets",
    "env_factory",
    "extract_objectives",
    "load_presets",
    "supports_communication",
]
