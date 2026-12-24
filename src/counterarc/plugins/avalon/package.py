"""Declarative CounterArc v2 package for the Avalon environment plugin.

The package owns preset loading, objective extraction, opponent specs, and the
episode factory.  It never imports the runtime, league, or archive layers; the
runtime candidate is constructed through ``OpponentBuildContext``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from counterarc.core.genome_schema import ReflectiveCase
from counterarc.core.ports import EpisodeEnv, EpistemicParticipant
from counterarc.core.topology import SeatId
from counterarc.suite.package import (
    DealEvaluationResult,
    DiagnosticRule,
    EnvironmentPackage,
    OpponentBuildContext,
    OpponentSpec,
)

from .opponents import (
    FlatTranscriptAgentParticipant,
    NaiveAgentParticipant,
    RandomAgentParticipant,
    ShallowAgentParticipant,
)
from .plugin import AvalonEnvPlugin
from .presets import (
    SPLIT_NAMES,
    VARIANT_NAMES,
    generate_presets,
    load_crossplay_15_presets,
    load_preset_file,
    split_deck,
)

AVALON_DOMAIN_BRIEF = """Environment: The Resistance: Avalon (paired duplicate deals; the candidate plays both Resistance and Spies on identical role deals).
Objectives maximized (each in [0, 1]): Resistance_WR, Spies_WR, Assassin_Acc (top-1 Merlin identification when Resistance has completed 3 quests), Calibration_1_minus_Brier (role/seat posterior Brier calibration), Clean_Draft_Rate (speeches passing zero-leak and commitment verification without sanitization).
Topology: team zero-sum, factions ("resistance", "spies"), utility_unit "win_share", raw utility 0/1.
Communication: the public mandatory "discussion" channel is always open; every seat speaks before each proposal attempt.
Plugin fields passed to genome Python slots:
- ActionCandidate.signaling_preview is an ActionLikelihoodOp whose domain_context has phase ('team_proposal' | 'team_vote'), team (list[str] of seat ids), team_size, quest (0..4), round (proposal attempt 0..4), actor_in_team (bool), and, for team_vote, ballot_approve (bool) and team_approved (None while the candidate is uncommitted, bool on the public vote outcome).
- ActionCandidate.domain_features mirrors that domain context. Proposals carry `include`/`exclude` team-membership commitments and team votes carry `support` affirm/deny commitments, so the planner can detect self-contradictions. Team status can be inferred with `belief_view`; late-round votes (round == 3), post-failure follow-ups (quest >= 1), and off-team approvals are much more role-discriminating than round-0 self-approvals or forced round-4 hammer votes.
- Quest-vote candidates carry a typed QuotaCoordinationSpec whose eligible_actors are the public quest team, active_action 'fail', passive_action 'pass', and active_count equal to the required failure count. The runtime intersects that public roster with each seat's active common-knowledge group; uninformed seats and Oberon receive no directive. Good seats may only play 'pass'.
- Outcome branches for proposals, team votes, and quests use SubsetThresholdLeafSpec over the team or the other team members, with target_labels the evil role names, the failure threshold, an activation rate, and clean/tainted continuation values. Assassination branches are terminal PointLeafSpec.
- Catastrophic guards use SubsetZeroGuard over the proposed team (or the assassination target with target_labels ('Merlin',)); the assassination candidate also carries a SubsetProbabilityTarget for Merlin. Good players must exclude provably evil teams; evil players must not surrender a forced win by sabotaging a zero-evil team.
- `likelihood_modulator.py` allowed return keys: evidence_sharpness [0,4], strategic_bias [0.25,4], noise_blend [0,0.95], mixture_decay [0,0.5], label_multipliers mapping str -> [0.1,10] (mean-normalized over labels).
- `leaf_evaluator.py` receives pre-normalized non-terminal (value, confidence, support, support_weight, risk, outcome, branch_probability) plus domain_features such as fail_probability, match_point, and ballot; support_weight = 2*support/(1+support). Terminal leaves are always 0.0.
- `frontier_policy.py` receives actions with unconditional_signal, signal_lower, signal_upper, signal_width, continuation_value, continuation_lower, continuation_upper, continuation_width, credal_width, safety_value, total_value, expected_risk, expected_confidence, terminal_transition, domain_features, plus prior-capacity-normalized focal_entropy and public_entropy. Return credal_conservatism [0,1], dominance_epsilon [0,10], pareto_axes (non-empty subset of signal/continuation/safety that MUST include continuation), terminal_safety_penalty [0,2], protect_top_priority (bool), priority_scores, and soft_veto_ids; unknown keys fail validation.
- `discourse_policy.py` and `persuasion_framer.md` are active because the discussion channel is mandatory. Focus the slots on combinatorial deduction from failed quests and vote patterns: excluding tainted seats, disguising Merlin while guiding Resistance votes, winning Spy trust onto quests without exposing teammates, and identifying Merlin at assassination from anti-Spy voting accuracy."""


def _as_plugin(env: EpisodeEnv) -> AvalonEnvPlugin:
    if not isinstance(env, AvalonEnvPlugin):
        raise TypeError(
            f"Avalon builders require AvalonEnvPlugin, got {type(env).__name__}"
        )
    return env


def _seat_index(plugin: AvalonEnvPlugin, seat_id: SeatId) -> int:
    return plugin.seat_index(str(seat_id))


def _build_naive(
    env: EpisodeEnv, seat_id: SeatId, context: OpponentBuildContext
) -> EpistemicParticipant:
    plugin = _as_plugin(env)
    index = _seat_index(plugin, seat_id)
    return NaiveAgentParticipant.for_seat(
        plugin.game,
        index,
        participant_id=str(seat_id),
        rng_seed=context.seed + index,
    )


def _build_a0(
    env: EpisodeEnv, seat_id: SeatId, context: OpponentBuildContext
) -> EpistemicParticipant:
    plugin = _as_plugin(env)
    index = _seat_index(plugin, seat_id)
    return FlatTranscriptAgentParticipant.for_seat(
        plugin.game,
        index,
        participant_id=str(seat_id),
        client=context.client,
        rng_seed=context.seed + index,
    )


def _build_counterarc(
    env: EpisodeEnv, seat_id: SeatId, context: OpponentBuildContext
) -> EpistemicParticipant:
    if context.participant_factory is None:
        raise ValueError(
            "the counterarc/gen0 opponent requires a participant_factory in OpponentBuildContext"
        )
    return context.participant_factory(env, str(seat_id), context)


def _build_shallow(
    env: EpisodeEnv, seat_id: SeatId, context: OpponentBuildContext
) -> EpistemicParticipant:
    plugin = _as_plugin(env)
    return ShallowAgentParticipant(
        str(seat_id), seed=context.seed + _seat_index(plugin, seat_id)
    )


def _build_random(
    env: EpisodeEnv, seat_id: SeatId, context: OpponentBuildContext
) -> EpistemicParticipant:
    plugin = _as_plugin(env)
    return RandomAgentParticipant(
        str(seat_id), seed=context.seed + _seat_index(plugin, seat_id)
    )


def _opponent_specs() -> dict[str, OpponentSpec]:
    specs = [
        OpponentSpec(
            name="naive",
            description="Vendored rule-based Avalon baseline (role-aware servant/Merlin/evil policy).",
            builder=_build_naive,
        ),
        OpponentSpec(
            name="rule",
            description="Alias for the naive rule-based Avalon baseline.",
            builder=_build_naive,
        ),
        OpponentSpec(
            name="a0",
            description="The A0 flat-transcript LLM reference with a private role header.",
            builder=_build_a0,
            requires_llm=True,
        ),
        OpponentSpec(
            name="flat",
            description="Alias for the A0 flat-transcript LLM reference.",
            builder=_build_a0,
            requires_llm=True,
        ),
        OpponentSpec(
            name="flat_llm",
            description="Alias for the A0 flat-transcript LLM reference.",
            builder=_build_a0,
            requires_llm=True,
        ),
        OpponentSpec(
            name="counterarc",
            description="CounterArc learner built from OpponentBuildContext.participant_factory.",
            builder=_build_counterarc,
        ),
        OpponentSpec(
            name="gen0",
            description="Alias for the CounterArc gen-0 learner via participant_factory.",
            builder=_build_counterarc,
        ),
        OpponentSpec(
            name="gen0-counterarc",
            description="Alias for the CounterArc gen-0 learner via participant_factory.",
            builder=_build_counterarc,
        ),
        OpponentSpec(
            name="shallow",
            description="Deterministic shallow heuristic anchor that follows public defaults.",
            builder=_build_shallow,
        ),
        OpponentSpec(
            name="gen0-shallow",
            description="Alias for the shallow heuristic anchor.",
            builder=_build_shallow,
        ),
        OpponentSpec(
            name="random",
            description="Seeded uniform-random anchor over legal actions.",
            builder=_build_random,
        ),
        OpponentSpec(
            name="gen0-random",
            description="Alias for the random anchor.",
            builder=_build_random,
        ),
    ]
    return {spec.name: spec for spec in specs}


def load_presets(deck: str, count: int | None, seed: int) -> list[dict[str, Any]]:
    """Replicates the old Avalon CLI deck-name loader semantics."""
    key = str(deck).strip()
    lowered = key.lower()
    if lowered in SPLIT_NAMES:
        presets = split_deck(lowered, seed=int(seed))
    elif lowered in {"crossplay15", "crossplay_15", "upstream_crossplay_15"}:
        presets = load_crossplay_15_presets()
    elif key in VARIANT_NAMES:
        presets = generate_presets(
            int(count) if count is not None else 2,
            scenario="self_play",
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


def default_presets(count: int, seed: int) -> list[dict[str, Any]]:
    """The old Avalon benchmark default: self-play 5p_standard presets."""
    return generate_presets(
        int(count),
        scenario="self_play",
        seed=int(seed),
        variant="5p_standard",
    )


def supports_communication(presets: Sequence[Mapping[str, Any]]) -> bool:
    _ = presets
    return True


def _clamp01(value: Any, *, default: float = 0.0) -> float:
    try:
        clean = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(clean):
        return float(default)
    return max(0.0, min(1.0, clean))


def _faction_win_rate(deal: DealEvaluationResult, faction: str) -> float:
    aggregate = deal.candidate_by_faction.get(faction)
    if aggregate is None or int(aggregate.games) <= 0:
        return 0.0
    return _clamp01(aggregate.win_rate)


def _assassin_accuracy(deal: DealEvaluationResult) -> float:
    counters = deal.candidate.counters
    attempts = int(counters.get("terminal_identifications", 0))
    hits = int(counters.get("terminal_identification_hits", 0))
    if attempts <= 0:
        return 0.5
    return _clamp01(hits / attempts)


def extract_objectives(deal: DealEvaluationResult) -> tuple[float, dict[str, float]]:
    """Ports the old Avalon Good/Evil/Assassin/Calibration/Clean objectives."""
    calibration = deal.candidate.brier_calibration
    objectives = {
        "Resistance_WR": _faction_win_rate(deal, "resistance"),
        "Spies_WR": _faction_win_rate(deal, "spies"),
        "Assassin_Acc": _assassin_accuracy(deal),
        "Calibration_1_minus_Brier": (
            0.0 if calibration is None else _clamp01(calibration)
        ),
        "Clean_Draft_Rate": _clamp01(deal.candidate.clean_speech_rate),
    }
    score = sum(objectives.values()) / float(len(objectives))
    return float(score), objectives


def _clean_draft_cases(deal: DealEvaluationResult) -> tuple[ReflectiveCase, ...]:
    counters = deal.candidate.counters
    speeches = int(counters.get("speeches", 0))
    sanitizations = int(counters.get("verification_sanitizations", 0))
    if speeches <= 0 or sanitizations <= 0:
        return ()
    clean_rate = max(0.0, min(1.0, 1.0 - sanitizations / speeches))
    return (
        ReflectiveCase(
            case_id=f"{deal.deal_id}_avalon_clean_draft",
            target_slot="persuasion_framer.md",
            category="communication_hygiene",
            summary=(
                f"{sanitizations} of {speeches} speech drafts needed repair; keep "
                "claims within the public record and avoid hidden-role leaks."
            ),
            severity=0.4,
            evidence=(
                f"clean_draft_rate={clean_rate:.3f}",
                f"verification_sanitizations={sanitizations}",
            ),
            metrics={
                "clean_draft_rate": clean_rate,
                "verification_sanitizations": float(sanitizations),
                "speeches": float(speeches),
            },
            metadata={"environment": "avalon"},
        ),
    )


def _assassination_cases(deal: DealEvaluationResult) -> tuple[ReflectiveCase, ...]:
    counters = deal.candidate.counters
    attempts = int(counters.get("terminal_identifications", 0))
    hits = int(counters.get("terminal_identification_hits", 0))
    if attempts <= 0 or hits >= attempts:
        return ()
    miss_rate = 1.0 - hits / attempts
    return (
        ReflectiveCase(
            case_id=f"{deal.deal_id}_avalon_assassination",
            target_slot="strategic_playbook.md",
            category="terminal_identification",
            summary=(
                "The candidate reached a terminal Merlin identification and missed; "
                "revisit the public vote-accuracy and quest-sabotage evidence trail."
            ),
            severity=0.6,
            evidence=(
                f"terminal_identifications={attempts}",
                f"terminal_identification_hits={hits}",
            ),
            metrics={
                "assassination_accuracy": hits / attempts,
                "assassination_miss_rate": miss_rate,
            },
            metadata={"environment": "avalon"},
        ),
    )


def _merlin_camouflage_cases(deal: DealEvaluationResult) -> tuple[ReflectiveCase, ...]:
    opp_res = deal.opponent_by_faction.get("resistance")
    if opp_res is None:
        return ()
    counters = opp_res.counters
    attempts = int(counters.get("terminal_identifications", 0))
    hits = int(counters.get("terminal_identification_hits", 0))
    if attempts <= 0 or hits <= 0:
        return ()
    snipe_rate = _clamp01(hits / attempts)
    summary = (
        f"Resistance passed 3 quests but the opponent's Assassin sniped our Merlin "
        f"({hits}/{attempts}); camouflage Merlin's public proposals, votes, and "
        "rationales so Good players converge without exposing who holds hidden knowledge."
    )
    evidence = (
        f"opponent_terminal_identifications={attempts}",
        f"opponent_terminal_identification_hits={hits}",
        f"merlin_snipe_rate={snipe_rate:.3f}",
    )
    metrics = {
        "merlin_snipe_rate": snipe_rate,
        "merlin_survival_rate": 1.0 - snipe_rate,
        "opponent_terminal_identifications": float(attempts),
        "opponent_terminal_identification_hits": float(hits),
    }
    target_slots = (
        "persuasion_framer.md",
        "strategic_playbook.md",
        "frontier_policy.py",
    )
    return tuple(
        ReflectiveCase(
            case_id=f"{deal.deal_id}_avalon_merlin_camouflage_{idx}",
            target_slot=slot,
            category="merlin_camouflage_failure",
            summary=summary,
            severity=0.75,
            evidence=evidence,
            metrics=metrics,
            metadata={"environment": "avalon"},
        )
        for idx, slot in enumerate(target_slots)
    )


PACKAGE = EnvironmentPackage(
    name="avalon",
    description=(
        "The Resistance: Avalon with a public mandatory discussion channel, hidden "
        "role assignments, team proposals and votes, anonymous quest cards, and a "
        "terminal Merlin identification."
    ),
    domain_brief=AVALON_DOMAIN_BRIEF,
    env_factory=lambda preset, seed: AvalonEnvPlugin(preset, seed=int(seed)),
    load_presets=load_presets,
    default_presets=default_presets,
    opponents=_opponent_specs(),
    default_opponent="naive",
    psro_anchor_opponents=("gen0-counterarc", "gen0-shallow", "gen0-random"),
    extract_objectives=extract_objectives,
    diagnostic_rules=(
        DiagnosticRule(rule_id="avalon_clean_draft", evaluate=_clean_draft_cases),
        DiagnosticRule(
            rule_id="avalon_assassination", evaluate=_assassination_cases
        ),
        DiagnosticRule(
            rule_id="avalon_merlin_camouflage", evaluate=_merlin_camouflage_cases
        ),
    ),
    supports_communication=supports_communication,
    default_group_space_mode="all",
)

__all__ = [
    "AVALON_DOMAIN_BRIEF",
    "PACKAGE",
    "default_presets",
    "extract_objectives",
    "load_presets",
    "supports_communication",
]
