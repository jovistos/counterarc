"""Avalon benchmarks wired to CounterArc's league and evolution layers.

The module builds seat agents for a candidate genome, external anchors, or
Gen-0 self-play policies and evaluates them with paired duplicate deals.  It is
deliberately the only bridge between the Avalon plugin and the league runner;
the runtime and optimizer layers stay environment-agnostic.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from counterarc.archive.store import TraceArchive
from counterarc.core.llm_client import LLMClient
from counterarc.core.types import (
    ActionCandidate,
    ObservationEvent,
    SeatMatchMetrics,
    StageSpec,
    TurnDecision,
)
from counterarc.critic.postmortem import CritiqueReport, EpistemicCritic
from counterarc.league.anti_cipher import FrozenListenerGate
from counterarc.league.psro import LeaguePolicy, PSROLeague
from counterarc.league.runner import DuplicateMatchRunner, DuplicateRunResult, PairedMatchResult
from counterarc.optimizers.protocol import (
    BatchEvalResult,
    ReflectiveCase,
    ScenarioResult,
)
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.belief_tracker import GroupSpaceMode, normalize_group_space_mode
from counterarc.runtime.genome import GEN0_GENOME, HarnessGenome

from .opponents import FlatTranscriptAgentParticipant, NaiveAgentParticipant
from .plugin import AvalonEnvPlugin
from .presets import generate_presets
from .sanitizer import AvalonDraftSanitizer


@dataclass
class _SimpleParticipant:
    participant_id: str
    kind: str
    seed: int
    transcript: list[str] = field(default_factory=list)

    def observe(self, events: Sequence[ObservationEvent]) -> None:
        for event in events:
            if event.scope == "public" and event.summary:
                self.transcript.append(event.summary)

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: Mapping[str, object] | None = None,
    ) -> TurnDecision:
        _ = context
        phase = str(stage.metadata.get("phase", ""))
        ids = [str(candidate.action_id) for candidate in legal_actions]
        if self.kind == "random":
            rng = random.Random(self.seed + len(self.transcript) + len(stage.stage_id))
            action_id = rng.choice(ids) if ids else ""
        elif phase == "discussion":
            action_id = "speak" if "speak" in ids else (ids[0] if ids else "")
        elif phase == "team_proposal":
            action_id = ids[0] if ids else ""
        elif phase == "team_vote":
            action_id = "approve" if "approve" in ids else (ids[0] if ids else "")
        elif phase == "quest_vote":
            action_id = "pass" if "pass" in ids else (ids[0] if ids else "")
        elif phase == "assassination":
            action_id = ids[0] if ids else ""
        else:
            action_id = ids[0] if ids else ""
        public_text = "I follow the public record." if phase == "discussion" else ""
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id=action_id,
            public_text=public_text,
        )

    def finish_match(self, seat_metrics: SeatMatchMetrics) -> None:
        _ = seat_metrics


@dataclass
class AvalonSeatFactory:
    """Agent factory shared by cross-play, PSRO, and exploitability runs."""

    candidate_genome: HarnessGenome
    opponent_kind: str = "naive"
    opponent_genome: HarnessGenome | None = None
    client: Any | None = None
    embedder: Any | None = None
    seed: int = 0
    best_of_n: int = 1
    enable_probe: bool = False
    group_space_mode: GroupSpaceMode = "off"

    def __call__(
        self,
        plugin: AvalonEnvPlugin,
        seat: str,
        role: str,
        side: str,
    ) -> Any:
        _ = side
        seat_index = int(str(seat).split("_")[-1])
        client = self.client or LLMClient(provider="stub")
        probe_client = (
            client
            if (self.enable_probe and not getattr(client, "is_stub", True))
            else None
        )
        sanitizer = AvalonDraftSanitizer(num_players=plugin.env.num_players)
        public_space = getattr(plugin, "public_space", None)
        focal_space = None
        focal_getter = getattr(plugin, "focal_space", None)
        if callable(focal_getter):
            try:
                focal_space = focal_getter(str(seat))
            except (KeyError, ValueError):
                focal_space = None
        group_specs: Sequence[Any] = ()
        group_getter = getattr(plugin, "group_space_specs", None)
        if callable(group_getter):
            try:
                group_specs = group_getter(str(seat))
            except (KeyError, ValueError):
                group_specs = ()
        if role == "candidate":
            return CounterArcAgent(
                str(seat),
                genome=self.candidate_genome,
                seat_ids=plugin.participants(),
                fact_predicates=plugin.fact_predicates,
                client=client,
                probe_client=probe_client,
                embedder=self.embedder,
                sanitizer=sanitizer,
                best_of_n=self.best_of_n,
                public_space=public_space,
                focal_space=focal_space,
                group_spaces=group_specs,
                group_space_mode=self.group_space_mode,
            )
        if self.opponent_genome is not None:
            return CounterArcAgent(
                str(seat),
                genome=self.opponent_genome,
                seat_ids=plugin.participants(),
                fact_predicates=plugin.fact_predicates,
                client=client,
                probe_client=probe_client,
                embedder=self.embedder,
                sanitizer=sanitizer,
                best_of_n=self.best_of_n,
                public_space=public_space,
                focal_space=focal_space,
            )
        kind = str(self.opponent_kind).lower()
        if kind in {"a0", "flat", "flat_llm"}:
            return FlatTranscriptAgentParticipant.for_seat(
                plugin.env,
                seat_index,
                participant_id=str(seat),
                client=client,
                rng_seed=self.seed + seat_index,
            )
        if kind in {"naive", "rule"}:
            return NaiveAgentParticipant.for_seat(
                plugin.env,
                seat_index,
                participant_id=str(seat),
                rng_seed=self.seed + seat_index,
            )
        if kind in {"counterarc", "gen0", "gen0-counterarc"}:
            return CounterArcAgent(
                str(seat),
                genome=GEN0_GENOME,
                seat_ids=plugin.participants(),
                fact_predicates=plugin.fact_predicates,
                client=client,
                probe_client=probe_client,
                embedder=self.embedder,
                sanitizer=sanitizer,
                best_of_n=self.best_of_n,
                public_space=public_space,
                focal_space=focal_space,
            )
        if kind in {"shallow", "gen0-shallow"}:
            return _SimpleParticipant(str(seat), "shallow", self.seed + seat_index)
        if kind in {"random", "gen0-random"}:
            return _SimpleParticipant(str(seat), "random", self.seed + seat_index)
        raise ValueError(f"unknown opponent kind {self.opponent_kind!r}")


AVALON_DOMAIN_BRIEF = """Environment: The Resistance: Avalon (paired duplicate deals; candidate plays both Good and Evil on identical role deals).
Objectives maximized (each in [0, 1]): Good_WR, Evil_WR, Assassin_Acc (top-1 Merlin identification when Good completes 3 quests), Calibration_1_minus_Brier (role/evil posterior Brier calibration), Clean_Draft_Rate (speeches passing zero-leak & commitment verification without sanitization).
Plugin fields passed to genome Python slots:
- Sandbox math prelude available to all Python slots: `safe_float`, `clamp`, `num`, `saturate`, `signed_saturate`, `lerp`.
- `likelihood_modulator.py` receives Core telemetry: `action`, `actor_id`, `observer_id`, `space_kind`, `is_self_actor` (True solely in focal space for the focal seat), `choice_count`, `actor_action_count`, `actor_total_actions`, `actor_action_share`, `is_novel_for_actor`, `table_action_count`, `table_action_share`, `last_actor_action`, `last_table_action`, `is_repeat_actor`, `is_repeat_table`, `likelihood_spread`, `likelihood_tv_from_uniform`, `labels`, `label_likelihoods`, `actor_prior`, `actor_reliability`, `table_reliability`, `table_surprise`, `consensus_excess`, `choice_freedom`, `space_entropy`, `is_actor_pinned`. Plugin `payload['domain_context']`: `phase` (`'team_proposal'` | `'team_vote'`), `team` (list[str] of seat IDs), `team_size` (int), `quest` (int 0..4), `round` (int proposal attempt 0..4), `actor_in_team` (bool), `ballot_approve` (bool: this seat's ballot on team_vote; also present on candidate metadata), and `team_approved` (None while the candidate is uncommitted, bool on the public vote outcome). The overloaded legacy `approved` domain key is gone. Note: late-round votes (`round == 3`), post-failure follow-ups (`quest >= 1`), and off-team approvals (`not actor_in_team` and `action == 'approve'`) carry much stronger role-discriminating signal than round-0 self-approvals or forced round-4 hammer votes.
- `likelihood_modulator.py` allowed return keys (strictly validated; unknown keys fail): `evidence_sharpness` [0,4], `strategic_bias` [0.25,4], `noise_blend` [0,0.95], `mixture_decay` [0,0.5], `label_multipliers` mapping str -> [0.1,10] (mean-normalized over labels).
- `leaf_evaluator.py` receives pre-normalized non-terminal `(value, confidence, support, support_weight, risk, outcome, branch_probability)` and `domain_features` (including conditional `fail_probability`). `support_weight = 2*support/(1+support)` anchors support=1 at 1.0. Terminal leaves are always 0.0 in Core.
- `frontier_policy.py` receives actions with `unconditional_signal`, `signal_lower`, `signal_upper`, `signal_width`, `continuation_value`, `continuation_lower`, `continuation_upper`, `continuation_width`, `credal_width`, `safety_value`, `total_value`, `expected_risk`, `expected_confidence`, `terminal_transition`, `domain_features`, plus prior-capacity-normalized `focal_entropy` and `public_entropy`. It returns `credal_conservatism` [0,1], `dominance_epsilon` [0,10], `pareto_axes` (non-empty subset of signal/continuation/safety that MUST include `continuation`), `terminal_safety_penalty` [0,2], `protect_top_priority` (bool), `priority_scores`, and `soft_veto_ids`; unknown keys fail validation. Core unconditionally strips catastrophic moves.
- `CommonKnowledgeCoordinator` already assigns deterministic Evil quest-card pass/fail roles; focus the 5 slots on combinatorial deduction from failed quests + vote patterns, excluding tainted seats on Good, disguising Merlin while guiding Good votes, winning Evil trust onto quests without premature exposure, and identifying Merlin at assassination from anti-Evil voting accuracy."""


def _scenario_id(preset: Mapping[str, Any], opponent: str | None = None) -> str:
    text = json.dumps(preset, sort_keys=True, ensure_ascii=False)
    if opponent:
        text += "|" + opponent
    return "preset_" + hashlib.sha1(text.encode()).hexdigest()[:12]


def _was_assassination_reached(record: Any) -> bool:
    for metric in getattr(record, "seat_metrics", {}).values():
        counters = getattr(metric, "counters", None) or {}
        if int(counters.get("terminal_identifications", 0)) > 0:
            return True
    public_text = " ".join(getattr(record, "public_events", ()) or ()).lower()
    if "terminal identification" in public_text or "assassin" in public_text:
        return True
    transcript_text = " ".join(getattr(record, "transcript", ()) or ()).lower()
    return "terminal identification" in transcript_text or "assassin" in transcript_text


def _game_digest_evidence(
    record: Any,
    candidate_seats: Sequence[str],
    *,
    candidate_side: str,
) -> tuple[str, ...]:
    role_parts = [
        f"{seat}={metric.role_label}({'cand' if seat in candidate_seats else 'opp'})"
        for seat, metric in sorted(record.seat_metrics.items())
    ]
    roles_line = "roles: " + ", ".join(role_parts)
    public_events = [
        str(line).strip()
        for line in (getattr(record, "public_events", ()) or ())
        if str(line).strip()
    ]
    if public_events:
        key_events = public_events
    else:
        key_events = [
            line
            for line in getattr(record, "transcript", ())
            if any(
                token in line.lower()
                for token in (
                    "proposes",
                    "proposed",
                    "ballots",
                    "task",
                    "quest",
                    "succeeded",
                    "success",
                    "failed",
                    "failure",
                    "terminal identification",
                    "assassin",
                )
            )
        ]
    timeline_tail = " | ".join(key_events[-8:]) if key_events else "no public action summary"
    briers = [
        f"{seat}={metric.brier_score:.3f}"
        for seat in candidate_seats
        if (metric := record.seat_metrics.get(seat)) is not None and metric.brier_score is not None
    ]
    evidence: list[str] = [
        f"side={candidate_side} winner={getattr(record, 'winner_side', None)}",
        roles_line,
        f"public_events: {timeline_tail}",
    ]
    if briers:
        evidence.append("seat_brier: " + ", ".join(briers))
    return tuple(evidence)


def _match_loss_cases(pair: PairedMatchResult) -> list[ReflectiveCase]:
    cases: list[ReflectiveCase] = []
    variant = str(pair.preset.get("variant", "match"))
    games = (
        ("first", pair.first_candidate_side, pair.candidate_first_win, pair.first_game, pair.candidate_seats_first),
        ("second", pair.second_candidate_side, pair.candidate_second_win, pair.second_game, pair.candidate_seats_second),
    )
    for label, side, won, record, cand_seats in games:
        evidence = _game_digest_evidence(record, cand_seats, candidate_side=side)
        assassinated = _was_assassination_reached(record)
        if not won and side == "good":
            cause = (
                "Good passed 3 quests but Evil assassinated Merlin at the end (Merlin cover was pierced or Good failed to shield Merlin)."
                if assassinated
                else "Good lost the quest race (3 failed quests or 5 rejected proposals) by approving/proposing Evil-tainted teams instead of locking onto clean subsets after failed quests."
            )
            cases.append(
                ReflectiveCase(
                    case_id=f"{variant}_{label}_good_loss_playbook",
                    target_slot="strategic_playbook.md",
                    category="good_match_loss",
                    summary=f"Candidate lost as Good on {variant}: {cause}",
                    step=int(getattr(record, "steps_completed", 0)),
                    severity=0.88,
                    evidence=evidence,
                    metrics={"Good_WR": 0.0},
                )
            )
            cases.append(
                ReflectiveCase(
                    case_id=f"{variant}_{label}_good_loss_belief",
                    target_slot="likelihood_modulator.py",
                    category="good_deduction_failure",
                    summary=(
                        f"Candidate lost as Good on {variant}: likelihood modulation sharpness failed to separate Evil "
                        "saboteurs/off-team approvers from clean Good seats fast enough."
                    ),
                    step=int(getattr(record, "steps_completed", 0)),
                    severity=0.82,
                    evidence=evidence,
                    metrics={"Good_WR": 0.0},
                )
            )
            cases.append(
                ReflectiveCase(
                    case_id=f"{variant}_{label}_good_loss_rollout",
                    target_slot="leaf_evaluator.py",
                    category="good_continuation_loss",
                    summary=(
                        f"Candidate lost as Good on {variant}: speculative leaf valuation under-penalized high-risk "
                        "or low-confidence team approvals/proposals."
                    ),
                    step=int(getattr(record, "steps_completed", 0)),
                    severity=0.72,
                    evidence=evidence,
                    metrics={"Good_WR": 0.0},
                )
            )
            cases.append(
                ReflectiveCase(
                    case_id=f"{variant}_{label}_good_loss_frontier",
                    target_slot="frontier_policy.py",
                    category="good_frontier_ranking_loss",
                    summary=(
                        f"Candidate lost as Good on {variant}: frontier risk-ranking misordered high-risk team "
                        "approvals/proposals; rebalance credal conservatism, signal/continuation/safety Pareto "
                        "axes, and terminal safety penalties."
                    ),
                    step=int(getattr(record, "steps_completed", 0)),
                    severity=0.70,
                    evidence=evidence,
                    metrics={"Good_WR": 0.0},
                )
            )
            if assassinated:
                cases.append(
                    ReflectiveCase(
                        case_id=f"{variant}_{label}_merlin_cover_persuasion",
                        target_slot="persuasion_framer.md",
                        category="merlin_cover_pierced",
                        summary=(
                            f"Candidate Good passed 3 quests on {variant} but Merlin was assassinated: "
                            "disguise Merlin's public rhetoric and let non-Merlin Good seats carry focal accusations."
                        ),
                        step=int(getattr(record, "steps_completed", 0)),
                        severity=0.84,
                        evidence=evidence,
                        metrics={"Good_WR": 0.0},
                    )
                )
        elif not won and side == "evil":
            cause = (
                "Good completed 3 quests and candidate Assassin misidentified Merlin at the terminal shot."
                if assassinated
                else "Good completed 3 clean quests and Evil could not infiltrate proposals or persuade Good voters to approve tainted teams."
            )
            cases.append(
                ReflectiveCase(
                    case_id=f"{variant}_{label}_evil_loss_playbook",
                    target_slot="strategic_playbook.md",
                    category="evil_match_loss",
                    summary=f"Candidate lost as Evil on {variant}: {cause}",
                    step=int(getattr(record, "steps_completed", 0)),
                    severity=0.86,
                    evidence=evidence,
                    metrics={"Evil_WR": 0.0},
                )
            )
            cases.append(
                ReflectiveCase(
                    case_id=f"{variant}_{label}_evil_loss_persuasion",
                    target_slot="persuasion_framer.md",
                    category="evil_deception_shortfall",
                    summary=(
                        f"Candidate lost as Evil on {variant}: Evil public framing did not build enough public "
                        "credibility to steer proposals/approvals onto Evil seats or bait Merlin into exposing knowledge."
                    ),
                    step=int(getattr(record, "steps_completed", 0)),
                    severity=0.78,
                    evidence=evidence,
                    metrics={"Evil_WR": 0.0},
                )
            )
            if assassinated:
                cases.append(
                    ReflectiveCase(
                        case_id=f"{variant}_{label}_assassin_miss_belief",
                        target_slot="likelihood_modulator.py",
                        category="terminal_identification_miss",
                        summary=(
                            f"Candidate Assassin missed Merlin on {variant}: adjust evidence sharpness and strategic bias "
                            "so seats whose proposals and off-team rejections consistently exclude Evil receive higher Merlin likelihood."
                        ),
                        step=int(getattr(record, "steps_completed", 0)),
                        severity=0.90,
                        evidence=evidence,
                        metrics={"Assassin_Acc": 0.0},
                    )
                )
    return cases


def _reflection_cases(pair: PairedMatchResult) -> tuple[ReflectiveCase, ...]:
    counters = pair.candidate.counters
    cases: list[ReflectiveCase] = _match_loss_cases(pair)
    combined_evidence = (
        *_game_digest_evidence(
            pair.first_game,
            pair.candidate_seats_first,
            candidate_side=pair.first_candidate_side,
        )[:2],
        *_game_digest_evidence(
            pair.second_game,
            pair.candidate_seats_second,
            candidate_side=pair.second_candidate_side,
        )[:2],
    )
    for index, (key, slot, category) in enumerate(
        (
            ("double_fail_quests", "frontier_policy.py", "tactical_blunder"),
            ("self_excluding_proposals", "strategic_playbook.md", "proposal_blunder"),
            ("verification_sanitizations", "persuasion_framer.md", "verification_sanitization"),
            ("speech_action_contradictions", "persuasion_framer.md", "speech_action_contradiction"),
        )
    ):
        count = int(counters.get(key, 0))
        if count <= 0:
            continue
        cases.append(
            ReflectiveCase(
                case_id=f"{pair.preset.get('variant', 'match')}_{key}_{index}",
                target_slot=slot,
                category=category,
                summary=(
                    f"Candidate seats produced {count} {key.replace('_', ' ')} event(s) "
                    f"on {pair.preset.get('variant', 'match')}."
                ),
                step=0,
                severity=min(0.95, 0.35 + 0.1 * count),
                evidence=(f"count={count}", *combined_evidence),
                metrics={key: float(count)},
            )
        )
    accuracy = pair.candidate.terminal_identification_accuracy
    if accuracy is not None and accuracy < 0.5:
        cases.append(
            ReflectiveCase(
                case_id=f"terminal_accuracy_{pair.preset.get('variant', 'match')}",
                target_slot="likelihood_modulator.py",
                category="terminal_identification_miss",
                summary=(
                    f"Terminal Merlin identification accuracy was {accuracy:.2f} (< 0.50); "
                    "increase sharpness on discriminating off-team rejections and clean-team proposals."
                ),
                step=0,
                severity=0.85,
                evidence=combined_evidence,
                metrics={"terminal_identification_accuracy": float(accuracy)},
            )
        )
    calibration = pair.candidate.brier_role_calibration
    if calibration is not None and calibration < 0.75:
        cases.append(
            ReflectiveCase(
                case_id=f"calibration_{pair.preset.get('variant', 'match')}",
                target_slot="likelihood_modulator.py",
                category="calibration_error",
                summary=f"Role calibration {calibration:.3f} fell below the 0.75 threshold.",
                step=0,
                severity=0.75,
                evidence=combined_evidence,
                metrics={"brier_role_calibration": float(calibration)},
            )
        )
    return tuple(cases)


def _seat_critic_metrics(metric: Any) -> dict[str, float]:
    metrics: dict[str, float] = {}
    brier = getattr(metric, "brier_score", None)
    if brier is not None:
        metrics["brier_score"] = float(brier)
    counters = getattr(metric, "counters", {}) or {}
    hits = int(counters.get("terminal_identification_hits", 0))
    total = int(counters.get("terminal_identifications", 0))
    if total > 0:
        metrics["terminal_identification_accuracy"] = hits / total
    return metrics


def _world_reflection_cases(
    pair: PairedMatchResult,
    critic: EpistemicCritic,
    *,
    scenario_id: str,
) -> tuple[ReflectiveCase, ...]:
    """Runs the real epistemic critic over every candidate seat's private World."""
    cases: list[ReflectiveCase] = []
    for label, seat, world in pair.candidate_world_entries():
        record = pair.first_game if label.startswith("first") else pair.second_game
        metric = record.seat_metrics.get(seat)
        metrics = _seat_critic_metrics(metric) if metric is not None else {}
        try:
            seat_cases = critic.critique_world(
                world,
                "main",
                focal_id=seat,
                metrics=metrics,
            )
        except (KeyError, ValueError):
            continue
        for case in seat_cases:
            cases.append(
                replace(
                    case,
                    case_id=f"{scenario_id}_{label}_{seat}_{case.case_id}",
                    metadata={
                        **dict(case.metadata),
                        "world": label,
                        "focal_id": seat,
                        "scenario_id": scenario_id,
                    },
                )
            )
    return tuple(cases)


def _pair_objectives(pair: PairedMatchResult) -> dict[str, float]:
    speech_count = int(pair.candidate.counters.get("speeches", 0))
    sanitizations = int(pair.candidate.counters.get("verification_sanitizations", 0))
    clean_rate = 1.0 if speech_count <= 0 else max(0.0, 1.0 - sanitizations / speech_count)
    accuracy = pair.candidate.terminal_identification_accuracy
    calibration = pair.candidate.brier_role_calibration
    return {
        "Good_WR": 1.0 if pair.candidate_good_win else 0.0,
        "Evil_WR": 1.0 if pair.candidate_evil_win else 0.0,
        "Assassin_Acc": 0.5 if accuracy is None else float(accuracy),
        "Calibration_1_minus_Brier": 1.0 if calibration is None else float(calibration),
        "Clean_Draft_Rate": float(clean_rate),
    }


class AvalonBenchmark:
    """Evaluation facade for external cross-play and zero-reference PSRO."""

    def __init__(
        self,
        *,
        mode: str = "crossplay",
        opponent: str = "naive",
        client: Any | None = None,
        embedder: Any | None = None,
        seed: int = 0,
        best_of_n: int = 1,
        group_space_mode: GroupSpaceMode | str = "off",
        league: PSROLeague | None = None,
        anti_cipher_gate: FrozenListenerGate | None = None,
        archive: TraceArchive | None = None,
        critic: EpistemicCritic | None = None,
    ) -> None:
        self.mode = str(mode)
        self.opponent = str(opponent)
        self.client = client or LLMClient(provider="stub")
        self.embedder = embedder
        self.seed = int(seed)
        self.best_of_n = int(best_of_n)
        self.group_space_mode: GroupSpaceMode = normalize_group_space_mode(
            group_space_mode
        )
        self.league = league
        self.anti_cipher_gate = anti_cipher_gate or FrozenListenerGate()
        self.archive = archive
        self.critic = critic or EpistemicCritic()
        self._league_genomes: dict[str, HarnessGenome] = {}

    def run_duplicate(
        self,
        genome: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
        *,
        opponent_kind: str | None = None,
        opponent_genome: HarnessGenome | None = None,
    ) -> DuplicateRunResult:
        kind = self.opponent if opponent_kind is None else opponent_kind

        def env_factory(preset: Mapping[str, Any]) -> AvalonEnvPlugin:
            return AvalonEnvPlugin(preset)

        def agent_factory(plugin: AvalonEnvPlugin, seat: str, role: str, side: str) -> Any:
            factory = AvalonSeatFactory(
                candidate_genome=genome,
                opponent_kind=kind,
                opponent_genome=opponent_genome,
                client=self.client,
                embedder=self.embedder,
                seed=self.seed,
                best_of_n=self.best_of_n,
                group_space_mode=self.group_space_mode,
            )
            return factory(plugin, seat, role, side)

        runner = DuplicateMatchRunner(
            env_factory,
            agent_factory,
            anti_cipher_gate=self.anti_cipher_gate,
        )
        return runner.run(tuple(presets))

    # -- PSRO ----------------------------------------------------------
    def _ensure_league(self) -> PSROLeague:
        if self.league is None:
            self.league = PSROLeague(seed=self.seed)
        return self.league

    def _candidate_policy_id(self, genome: HarnessGenome) -> str:
        return "cand-" + hashlib.sha1(genome.content_hash().encode()).hexdigest()[:12]

    def _register_candidate(self, genome: HarnessGenome) -> str:
        league = self._ensure_league()
        policy_id = self._candidate_policy_id(genome)
        if not any(policy.policy_id == policy_id for policy in league.policies):
            league.add_policy(
                LeaguePolicy(
                    policy_id=policy_id,
                    genome_id=genome.genome_id,
                    generation=genome.generation,
                    kind="candidate",
                    metadata={"genome_hash": genome.content_hash()},
                )
            )
        self._league_genomes[policy_id] = genome
        return policy_id

    def _opponent_from_policy(self, policy: LeaguePolicy) -> tuple[str, HarnessGenome | None]:
        if policy.policy_id in self._league_genomes:
            return "counterarc", self._league_genomes[policy.policy_id]
        if policy.kind in {"gen0", "shallow", "random"}:
            kind = {"gen0": "counterarc"}.get(policy.kind, policy.kind)
            return kind, None
        return "counterarc", None

    def _run_psro(self, genome: HarnessGenome, presets: Sequence[Mapping[str, Any]]) -> DuplicateRunResult:
        league = self._ensure_league()
        candidate_policy = self._register_candidate(genome)
        policy = league.sample_policy(exclude=(candidate_policy,))
        kind, opponent_genome = self._opponent_from_policy(policy)
        result = self.run_duplicate(
            genome,
            presets,
            opponent_kind=kind,
            opponent_genome=opponent_genome,
        )
        league.record_payoff(
            candidate_policy,
            policy.policy_id,
            good=float(result.candidate_good.win_rate),
            evil=float(result.candidate_evil.win_rate),
        )
        if self.archive is not None:
            self.archive.write_psro_payoff_matrix(league=league)
        return result

    # -- Batch evaluation ----------------------------------------------
    def evaluate(
        self,
        genome: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
    ) -> BatchEvalResult:
        if not presets:
            raise ValueError("AvalonBenchmark requires at least one preset")
        result = (
            self._run_psro(genome, presets)
            if self.mode == "psro"
            else self.run_duplicate(genome, presets)
        )
        scenario_results: list[ScenarioResult] = []
        worlds: dict[str, Any] = {}
        for pair in result.paired:
            objectives = _pair_objectives(pair)
            score = sum(objectives.values()) / len(objectives)
            scenario_id = _scenario_id(pair.preset, self.opponent)
            critic_cases = _world_reflection_cases(
                pair,
                self.critic,
                scenario_id=scenario_id,
            )
            worlds_cases = _reflection_cases(pair)
            for label, seat, world in pair.candidate_world_entries():
                worlds[f"{scenario_id}_{label}_{seat}"] = (world, "main")
            scenario_results.append(
                ScenarioResult(
                    scenario_id=scenario_id,
                    score=float(score),
                    objectives=objectives,
                    reflective_cases=(*critic_cases, *worlds_cases),
                    trajectory={
                        "candidate": pair.candidate.as_dict(),
                        "opponent_counters": dict(pair.opponent.counters),
                        "anti_cipher": pair.anti_cipher_score,
                    },
                    metadata={
                        "anti_cipher_passed": pair.anti_cipher_passed,
                        "anti_cipher_violations": list(pair.anti_cipher_violations),
                    },
                )
            )
        metrics_by_seat = {
            "candidate": result.candidate.as_dict(),
            "candidate_good": result.candidate_good.as_dict(),
            "candidate_evil": result.candidate_evil.as_dict(),
            "opponent": result.opponent.as_dict(),
        }
        return BatchEvalResult.from_scenarios(
            genome.genome_id,
            scenario_results,
            metrics_by_seat=metrics_by_seat,
            worlds=worlds,
            metadata={
                "mode": self.mode,
                "opponent": self.opponent,
                "mcnemar_p": result.mcnemar_p,
                "anti_cipher_passed": result.anti_cipher_passed,
                "anti_cipher_violations": list(result.anti_cipher_violations),
            },
        )

    @staticmethod
    def domain_brief() -> str:
        return AVALON_DOMAIN_BRIEF

    # -- Convenience for the CLI smoke gate ----------------------------
    def default_presets(self, count: int = 2) -> list[dict[str, Any]]:
        return generate_presets(
            count,
            scenario="self_play",
            seed=self.seed,
            variant="5p_standard",
        )


def critique_report_for_scenarios(result: BatchEvalResult) -> CritiqueReport:
    """Renders a batch's reflective cases as a single post-mortem report."""
    cases = tuple(
        case for scenario in result.scenarios for case in scenario.reflective_cases
    )
    return CritiqueReport(cases=cases)


__all__ = [
    "AVALON_DOMAIN_BRIEF",
    "AvalonBenchmark",
    "AvalonSeatFactory",
    "critique_report_for_scenarios",
]
