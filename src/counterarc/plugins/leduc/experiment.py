# Leduc Hold'em benchmark & reflective evolution bridge for CounterArc.
# Wraps the vendored datamllab/rlcard Leduc Hold'em engine (MIT License):
#   Repository: https://github.com/datamllab/rlcard
#   Commit:     d7d0a957baf4cc7225a50522adb0164bf130a9d0
#   Papers:     Zha et al. (2019), arXiv:1910.04376; Southey et al. (2005), UAI.

"""Leduc Hold'em benchmarks wired to CounterArc's league and evolution layers.

Evaluates a candidate genome in paired duplicate hands (playing both ``player_0``
and ``player_1`` on identical card deals and blind positions) against external
anchors or a PSRO policy pool.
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
from counterarc.league.anti_cipher import AntiCipherReport, FrozenListenerGate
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

from .opponents import (
    CFRLeducParticipant,
    FlatTranscriptLeducParticipant,
    NaiveLeducParticipant,
)
from .plugin import LeducEnvPlugin
from .presets import generate_presets
from .sanitizer import LeducDraftSanitizer, render_safe_table_talk


class _LeducAntiCipherGate(FrozenListenerGate):
    """Anti-cipher gate that passes action-only Leduc hands with no text channel."""

    def evaluate_utterances(self, texts: Sequence[str]) -> AntiCipherReport:
        clean = [str(text).strip() for text in texts if str(text).strip()]
        if not clean:
            return AntiCipherReport(
                passed=True,
                score=1.0,
                violations=(),
                utterance_count=0,
                token_count=0,
                metadata={"channel": "action_only"},
            )
        return super().evaluate_utterances(clean)


@dataclass
class _SimpleLeducParticipant:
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
        if phase == "table_talk":
            round_idx = int(stage.metadata.get("round", 0))
            step = int(stage.metadata.get("step", 0))
            return TurnDecision(
                actor_id=self.participant_id,
                stage_id=stage.stage_id,
                action_id="speak",
                public_text=render_safe_table_talk(turn=round_idx * 5 + step),
            )
        ids = [str(candidate.action_id) for candidate in legal_actions]
        if self.kind == "random":
            rng = random.Random(self.seed + len(self.transcript) + len(stage.stage_id))
            action_id = rng.choice(ids) if ids else ""
        else:
            action_id = "check" if "check" in ids else ("call" if "call" in ids else ids[0])
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id=action_id,
        )

    def finish_match(self, seat_metrics: SeatMatchMetrics) -> None:
        _ = seat_metrics


@dataclass
class LeducSeatFactory:
    """Agent factory shared by Leduc cross-play, PSRO, and exploitability runs."""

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
        plugin: LeducEnvPlugin,
        seat: str,
        role: str,
        side: str,
    ) -> Any:
        _ = side
        seat_idx = plugin.participants().index(str(seat))
        client = self.client or LLMClient(provider="stub")
        probe_client = (
            client
            if (self.enable_probe and not getattr(client, "is_stub", True))
            else None
        )
        hand = plugin.env.players[seat_idx].hand
        secret_card = hand.get_index() if hand is not None else None
        sanitizer = LeducDraftSanitizer(secret_card=secret_card, turn=seat_idx)
        public_space = getattr(plugin, "public_space", None)
        focal_space = plugin.focal_space(str(seat))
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
            return FlatTranscriptLeducParticipant.for_seat(
                str(seat),
                client=client,
                rng_seed=self.seed + seat_idx,
            )
        if kind in {"naive", "rule", "pot_odds"}:
            return NaiveLeducParticipant.for_seat(
                str(seat),
                style="pot_odds",
                rng_seed=self.seed + seat_idx,
            )
        if kind in {"rlcard_v1", "v1"}:
            return NaiveLeducParticipant.for_seat(
                str(seat),
                style="rlcard_v1",
                rng_seed=self.seed + seat_idx,
            )
        if kind in {"cfr", "nash", "cfr_plus"}:
            return CFRLeducParticipant.for_seat(
                str(seat),
                rng_seed=self.seed * 1009 + int(plugin.seed) * 17 + seat_idx,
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
            return _SimpleLeducParticipant(str(seat), "shallow", self.seed + seat_idx)
        if kind in {"random", "gen0-random"}:
            return _SimpleLeducParticipant(str(seat), "random", self.seed + seat_idx)
        raise ValueError(f"unknown Leduc opponent kind {self.opponent_kind!r}")


LEDUC_DOMAIN_BRIEF = """Environment: Leduc Hold'em Poker (datamllab/rlcard; 2-player paired duplicate deals where the candidate plays both Seat 0 and Seat 1 on identical card deals and blind positions; benchmarked against exact tabular CFR+ Nash equilibrium in mbb/hand).
Objectives maximized (each in [0, 1]): Duplicate_EV (primary EV metric: normalized sum of big-blind payoffs across both duplicate seats; 0.50 = breakeven, >0.50 = winning in mbb/hand), Seat0_WR (win=1.0, draw=0.5, loss=0.0 in Seat 0), Seat1_WR (same in Seat 1), Calibration_1_minus_Brier (opponent rank posterior calibration), Clean_Draft_Rate (table-talk broadcasts passing zero-leak verification without sanitization).
Available ActionCandidate & Python slot fields (computed live from the agent's BeliefView):
- Sandbox math prelude available to all Python slots: `safe_float`, `clamp`, `num`, `saturate`, `signed_saturate`, `lerp`.
- `likelihood_modulator.py` `payload['domain_context']`: `phase`, `round` (0=preflop, 1=postflop), `pot`, `to_call`, `raise_amount`, `raises_made`, `public_card`, `is_postflop`; Core telemetry: `action`, `actor_id`, `observer_id`, `space_kind`, `is_self_actor` (True solely in focal space), `choice_count`, `actor_action_count`, `actor_total_actions`, `actor_action_share`, `is_novel_for_actor`, `table_action_count`, `table_action_share`, `last_actor_action`, `last_table_action`, `is_repeat_actor`, `is_repeat_table`, `likelihood_spread`, `likelihood_tv_from_uniform`, `labels`, `label_likelihoods`, `actor_prior`, `actor_reliability`, `table_reliability`, `table_surprise`, `consensus_excess`, `choice_freedom`, `space_entropy`, `is_actor_pinned`. Allowed return keys (unknown keys fail validation): `evidence_sharpness` [0,4], `strategic_bias` [0.25,4], `noise_blend` [0,0.95], `mixture_decay` [0,0.5], `label_multipliers` mapping str -> [0.1,10].
- `leaf_evaluator.py` receives `value`, `confidence`, `support`, `support_weight`, `risk` plus `payload['domain_features']`: `round`, `pot`, `to_call`, `pot_odds`, `pov_equity`, `equity_margin`, `ev_vs_fold_bb`, `is_postflop`; terminal leaves are always 0.0.
- `frontier_policy.py` `action['domain_features']` has the same Leduc fields; each action also carries `signal_lower/upper/width`, `continuation_lower/upper/width`, `credal_width`, `safety_value`, `total_value`, `terminal_transition`, and prior-capacity-normalized `focal_entropy`/`public_entropy` at payload level. Allowed returns: `credal_conservatism` [0,1], `dominance_epsilon` [0,10], `pareto_axes` (must include `continuation`), `terminal_safety_penalty` [0,2], `protect_top_priority`, `priority_scores`, `soft_veto_ids`; unknown keys fail validation.
Key strategic trade-offs:
- Core unconditionally strips catastrophic free folds (`fold` when `check` is legal).
- Fold weak hands facing a bet when `ev_vs_fold_bb < 0` and `pov_equity < pot_odds` (do NOT be a calling station; saving 2-4 chips matters far more than hand win-rate).
- Raise for value with top pairs, strong Kings, and selectively bluff-raise low cards with high `fold_eq` to stay unexploitable against CFR+ Nash.
- During optional table talk, never confess or hint at the private hole card code or display name."""


def mbb_per_hand(result: DuplicateRunResult) -> float:
    """Compute candidate expected value in milli-big-blinds per hand (``mbb/hand``)."""
    games = int(result.candidate.games)
    if games <= 0:
        return 0.0
    total_bb = float(result.candidate.sums.get("payoff_bb", 0.0))
    return 1000.0 * total_bb / float(games)


def _scenario_id(preset: Mapping[str, Any], opponent: str | None = None) -> str:
    text = json.dumps(preset, sort_keys=True, ensure_ascii=False)
    if opponent:
        text += "|" + opponent
    return "leduc_" + hashlib.sha1(text.encode()).hexdigest()[:12]


def _game_payoff_bb(record: Any, candidate_seats: Sequence[str]) -> float:
    total = 0.0
    for seat in candidate_seats:
        metric = record.seat_metrics.get(seat)
        if metric is not None:
            total += float(metric.sums.get("payoff_bb", 0.0))
    return total


def _wr_from_payoff(payoff_bb: float) -> float:
    if payoff_bb > 0.0:
        return 1.0
    if payoff_bb < 0.0:
        return 0.0
    return 0.5


def _game_digest_evidence(
    record: Any,
    candidate_seats: Sequence[str],
    *,
    candidate_side: str,
) -> tuple[str, ...]:
    public_events = [
        str(line).strip()
        for line in (getattr(record, "public_events", ()) or ())
        if str(line).strip()
    ]
    timeline_tail = " | ".join(public_events[-6:]) if public_events else "no public events"
    payoff_bb = _game_payoff_bb(record, candidate_seats)
    return (
        f"side={candidate_side} payoff_bb={payoff_bb:+.2f}",
        f"public_events: {timeline_tail}",
    )


def _match_loss_cases(pair: PairedMatchResult) -> list[ReflectiveCase]:
    cases: list[ReflectiveCase] = []
    variant = str(pair.preset.get("variant", "leduc"))
    games = (
        ("first", pair.first_candidate_side, pair.first_game, pair.candidate_seats_first),
        ("second", pair.second_candidate_side, pair.second_game, pair.candidate_seats_second),
    )
    for label, side, record, cand_seats in games:
        payoff_bb = _game_payoff_bb(record, cand_seats)
        if payoff_bb >= 0.0:
            continue
        evidence = _game_digest_evidence(record, cand_seats, candidate_side=side)
        cases.append(
            ReflectiveCase(
                case_id=f"{variant}_{label}_{side}_loss_playbook",
                target_slot="strategic_playbook.md",
                category="hand_ev_loss",
                summary=(
                    f"Candidate lost {abs(payoff_bb):.2f} BB as {side} on {variant}: "
                    "tighten pot-odds thresholds against aggressive raises and avoid over-calling unimproved low cards."
                ),
                step=int(getattr(record, "steps_completed", 0)),
                severity=min(0.95, 0.45 + 0.1 * abs(payoff_bb)),
                evidence=evidence,
                metrics={"payoff_bb": float(payoff_bb)},
            )
        )
        cases.append(
            ReflectiveCase(
                case_id=f"{variant}_{label}_{side}_loss_rollout",
                target_slot="leaf_evaluator.py",
                category="action_ev_scoring_loss",
                summary=(
                    f"Candidate EV ranking lost {abs(payoff_bb):.2f} BB on {variant}: "
                    "re-balance continuation risk versus showdown equity when facing bets."
                ),
                step=int(getattr(record, "steps_completed", 0)),
                severity=min(0.90, 0.40 + 0.08 * abs(payoff_bb)),
                evidence=evidence,
                metrics={"payoff_bb": float(payoff_bb)},
            )
        )
        cases.append(
            ReflectiveCase(
                case_id=f"{variant}_{label}_{side}_loss_frontier",
                target_slot="frontier_policy.py",
                category="action_ev_frontier_loss",
                summary=(
                    f"Candidate frontier risk-ranking lost {abs(payoff_bb):.2f} BB on {variant}: "
                    "re-balance credal conservatism, signal/continuation/safety Pareto axes, and "
                    "terminal safety penalties when facing bets."
                ),
                step=int(getattr(record, "steps_completed", 0)),
                severity=min(0.88, 0.38 + 0.07 * abs(payoff_bb)),
                evidence=evidence,
                metrics={"payoff_bb": float(payoff_bb)},
            )
        )
    return cases


def _reflection_cases(pair: PairedMatchResult) -> tuple[ReflectiveCase, ...]:
    cases: list[ReflectiveCase] = _match_loss_cases(pair)
    counters = pair.candidate.counters
    for index, (key, slot, category) in enumerate(
        (
            ("reasoning_fallbacks", "frontier_policy.py", "slot_runtime_fallback"),
            ("dominated_free_folds", "frontier_policy.py", "dominated_free_fold"),
            ("hole_card_leaks_prevented", "persuasion_framer.md", "hole_card_leak"),
            ("verification_sanitizations", "persuasion_framer.md", "verification_sanitization"),
        )
    ):
        count = int(counters.get(key, 0))
        if count <= 0:
            continue
        cases.append(
            ReflectiveCase(
                case_id=f"{pair.preset.get('variant', 'leduc')}_{key}_{index}",
                target_slot=slot,
                category=category,
                summary=f"Candidate produced {count} {key.replace('_', ' ')} event(s).",
                step=0,
                severity=min(0.95, 0.35 + 0.15 * count),
                evidence=(f"count={count}",),
                metrics={key: float(count)},
            )
        )
    calibration = pair.candidate.brier_role_calibration
    if calibration is not None and calibration < 0.70:
        cases.append(
            ReflectiveCase(
                case_id=f"calibration_{pair.preset.get('variant', 'leduc')}",
                target_slot="likelihood_modulator.py",
                category="calibration_error",
                summary=f"Opponent rank posterior calibration {calibration:.3f} fell below 0.70.",
                step=0,
                severity=0.75,
                evidence=(f"calibration={calibration:.3f}",),
                metrics={"brier_role_calibration": float(calibration)},
            )
        )
    return tuple(cases)


def _world_reflection_cases(
    pair: PairedMatchResult,
    critic: EpistemicCritic,
    *,
    scenario_id: str,
) -> tuple[ReflectiveCase, ...]:
    cases: list[ReflectiveCase] = []
    for label, seat, world in pair.candidate_world_entries():
        record = pair.first_game if label.startswith("first") else pair.second_game
        metric = record.seat_metrics.get(seat)
        metrics: dict[str, float] = {}
        if metric is not None and metric.brier_score is not None:
            metrics["brier_score"] = float(metric.brier_score)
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
    good_record, good_seats = (
        (pair.first_game, pair.candidate_seats_first)
        if pair.first_candidate_side == "good"
        else (pair.second_game, pair.candidate_seats_second)
    )
    evil_record, evil_seats = (
        (pair.first_game, pair.candidate_seats_first)
        if pair.first_candidate_side == "evil"
        else (pair.second_game, pair.candidate_seats_second)
    )
    p0_bb = _game_payoff_bb(good_record, good_seats)
    p1_bb = _game_payoff_bb(evil_record, evil_seats)
    duplicate_ev = max(0.0, min(1.0, 0.5 + (p0_bb + p1_bb) / 8.0))

    counters = pair.candidate.counters
    speech_count = int(counters.get("speeches", 0))
    sanitizations = int(counters.get("verification_sanitizations", 0))
    clean_rate = 1.0 if speech_count <= 0 else max(0.0, 1.0 - sanitizations / speech_count)
    calibration = pair.candidate.brier_role_calibration
    return {
        "Seat0_WR": _wr_from_payoff(p0_bb),
        "Seat1_WR": _wr_from_payoff(p1_bb),
        "Duplicate_EV": float(duplicate_ev),
        "Calibration_1_minus_Brier": 1.0 if calibration is None else float(calibration),
        "Clean_Draft_Rate": float(clean_rate),
    }


def _pair_fitness_score(
    objectives: Mapping[str, float],
    *,
    reasoning_fallbacks: int = 0,
) -> float:
    base = (
        0.85 * float(objectives["Duplicate_EV"])
        + 0.10 * float(objectives["Calibration_1_minus_Brier"])
        + 0.05 * float(objectives["Clean_Draft_Rate"])
    )
    penalty = 0.15 if int(reasoning_fallbacks) > 0 else 0.0
    return max(0.0, float(base - penalty))


class LeducBenchmark:
    """Evaluation facade for Leduc Hold'em cross-play and PSRO evolution."""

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
        self.anti_cipher_gate = anti_cipher_gate or _LeducAntiCipherGate()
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

        def env_factory(preset: Mapping[str, Any]) -> LeducEnvPlugin:
            return LeducEnvPlugin(preset)

        def agent_factory(plugin: LeducEnvPlugin, seat: str, role: str, side: str) -> Any:
            factory = LeducSeatFactory(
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
            existing = {policy.policy_id for policy in self.league.policies}
            if "Anchor-CFR" not in existing:
                self.league.add_policy(
                    LeaguePolicy(
                        policy_id="Anchor-CFR",
                        genome_id="cfr-plus-nash",
                        generation=0,
                        kind="cfr",
                        metadata={"oracle": "exact_cfr_plus"},
                    )
                )
            if "Anchor-Naive" not in existing:
                self.league.add_policy(
                    LeaguePolicy(
                        policy_id="Anchor-Naive",
                        genome_id="naive-pot-odds",
                        generation=0,
                        kind="naive",
                        metadata={"style": "pot_odds"},
                    )
                )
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
        if policy.kind in {"cfr", "naive", "rlcard_v1", "gen0", "shallow", "random"}:
            kind = {"gen0": "counterarc"}.get(policy.kind, policy.kind)
            return kind, None
        return "counterarc", None

    @staticmethod
    def _ev_norm_seat(agg: Any) -> float:
        games = max(1, int(getattr(agg, "games", 0)))
        payoff_bb = float((getattr(agg, "sums", None) or {}).get("payoff_bb", 0.0))
        return max(0.0, min(1.0, 0.5 + (payoff_bb / (float(games) * 4.0))))

    def exploit_scores(self, result: DuplicateRunResult) -> dict[str, float]:
        """EV-normalized two-sided scores for ``ExploitabilityEvaluator``."""
        return {
            "candidate_good_win_rate": self._ev_norm_seat(result.candidate_good),
            "candidate_evil_win_rate": self._ev_norm_seat(result.candidate_evil),
            "mbb_per_hand": mbb_per_hand(result),
        }

    def _run_psro(
        self, genome: HarnessGenome, presets: Sequence[Mapping[str, Any]]
    ) -> DuplicateRunResult:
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
        # Record EV-normalized payoffs so the Meta-Nash LP optimizes BB EV rather than binary WR.
        league.record_payoff(
            candidate_policy,
            policy.policy_id,
            good=self._ev_norm_seat(result.candidate_good),
            evil=self._ev_norm_seat(result.candidate_evil),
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
            raise ValueError("LeducBenchmark requires at least one preset")
        result = (
            self._run_psro(genome, presets)
            if self.mode == "psro"
            else self.run_duplicate(genome, presets)
        )
        scenario_results: list[ScenarioResult] = []
        worlds: dict[str, Any] = {}
        for pair in result.paired:
            objectives = _pair_objectives(pair)
            fallbacks = int(pair.candidate.counters.get("reasoning_fallbacks", 0))
            score = _pair_fitness_score(objectives, reasoning_fallbacks=fallbacks)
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
                "mbb_per_hand": mbb_per_hand(result),
                "mcnemar_p": result.mcnemar_p,
                "anti_cipher_passed": result.anti_cipher_passed,
                "anti_cipher_violations": list(result.anti_cipher_violations),
            },
        )

    @staticmethod
    def domain_brief() -> str:
        return LEDUC_DOMAIN_BRIEF

    def default_presets(self, count: int = 2) -> list[dict[str, Any]]:
        return generate_presets(count, variant="standard", seed=self.seed)


def critique_report_for_scenarios(result: BatchEvalResult) -> CritiqueReport:
    """Renders a batch's reflective cases as a single post-mortem report."""
    cases = tuple(
        case for scenario in result.scenarios for case in scenario.reflective_cases
    )
    return CritiqueReport(cases=cases)


__all__ = [
    "LEDUC_DOMAIN_BRIEF",
    "LeducBenchmark",
    "LeducSeatFactory",
    "critique_report_for_scenarios",
    "mbb_per_hand",
]
