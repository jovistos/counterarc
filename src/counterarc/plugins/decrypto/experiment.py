# Decrypto benchmark & reflective evolution bridge for CounterArc.
# Wraps the vendored facebookresearch/decrypto engine (Lupu, Willi & Foerster, 2025,
# "The Decrypto Benchmark for Multi-Agent Reasoning and Theory of Mind", arXiv:2506.20664).

"""Decrypto benchmarks wired to CounterArc's league and evolution layers.

Evaluates a candidate genome in paired duplicate games (playing both the
encrypting Encoder+Decoder team and the opposing Interceptor seat on identical
keyword deals) against external anchors or a PSRO policy pool.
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

from .opponents import FlatTranscriptDecryptoParticipant, NaiveDecryptoParticipant
from .plugin import DecryptoEnvPlugin
from .presets import generate_presets
from .sanitizer import DecryptoDraftSanitizer, render_safe_clues


@dataclass
class _SimpleDecryptoParticipant:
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
        turn = int(stage.metadata.get("turn", 0))
        ids = [str(candidate.action_id) for candidate in legal_actions]
        if phase == "hint_transmission":
            return TurnDecision(
                actor_id=self.participant_id,
                stage_id=stage.stage_id,
                action_id="speak",
                public_text=render_safe_clues((), turn=turn),
            )
        if self.kind == "random":
            rng = random.Random(self.seed + len(self.transcript) + len(stage.stage_id))
            action_id = rng.choice(ids) if ids else ""
        else:
            action_id = ids[0] if ids else ""
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id=action_id,
        )

    def finish_match(self, seat_metrics: SeatMatchMetrics) -> None:
        _ = seat_metrics


@dataclass
class DecryptoSeatFactory:
    """Agent factory shared by Decrypto cross-play, PSRO, and exploitability runs."""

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
        plugin: DecryptoEnvPlugin,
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
        sanitizer = DecryptoDraftSanitizer(
            secret_keywords=plugin.env.keywords if str(seat) == "encoder" else (),
        )
        public_space = getattr(plugin, "public_space", None)
        focal_space = plugin.focal_space(str(seat))
        group_specs = plugin.group_space_specs(str(seat))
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
            return FlatTranscriptDecryptoParticipant.for_seat(
                plugin.env,
                str(seat),
                client=client,
                rng_seed=self.seed + seat_idx,
            )
        if kind in {"naive", "rule"}:
            return NaiveDecryptoParticipant.for_seat(
                plugin.env,
                str(seat),
                rng_seed=self.seed + seat_idx,
                embedder=self.embedder,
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
            return _SimpleDecryptoParticipant(str(seat), "shallow", self.seed + seat_idx)
        if kind in {"random", "gen0-random"}:
            return _SimpleDecryptoParticipant(str(seat), "random", self.seed + seat_idx)
        raise ValueError(f"unknown Decrypto opponent kind {self.opponent_kind!r}")


DECRYPTO_DOMAIN_BRIEF = """Environment: Decrypto (facebookresearch/decrypto; paired duplicate keyword deals where candidate plays both the Encryptor team [Encoder+Decoder] and the opposing Interceptor on identical 4-keyword sets).
Objectives maximized (each in [0, 1]): Encryptor_WR (survive all rounds without 2 miscommunications or 2 interceptions), Interceptor_WR (force 2 interceptions or 2 miscommunications), Decode_Acc (per-round Decoder accuracy), Calibration_1_minus_Brier (per-round code posterior Brier calibration), Clean_Draft_Rate (Encoder clue broadcasts passing zero-leak verification without sanitization).
Plugin fields passed to genome Python slots:
- Sandbox math prelude available to all Python slots: `safe_float`, `clamp`, `num`, `saturate`, `signed_saturate`, `lerp`.
- `likelihood_modulator.py` receives Core telemetry (`action`, `actor_id`, `observer_id`, `space_kind`, `is_self_actor` True solely in focal space, `choice_count`, actor/table counts and shares, last/repeat actor and table actions, `likelihood_spread`, `likelihood_tv_from_uniform`, `labels`, `label_likelihoods`, `actor_prior`, `actor_reliability`, `table_reliability`, `table_surprise`, `consensus_excess`, `choice_freedom`, `space_entropy`, `is_actor_pinned`) plus `payload['domain_context']`: `phase` (`'hint'` | `'guess'`), `turn`, `hints` (prior clues), `miscommunications`, `interceptions`, `scope` on team-hint observations, and on guesses `code`, `true_code`, `correct`.
- `likelihood_modulator.py` allowed return keys (strictly validated; unknown keys fail): `evidence_sharpness` [0,4], `strategic_bias` [0.25,4], `noise_blend` [0,0.95], `mixture_decay` [0,0.5], `label_multipliers` mapping str -> [0.1,10].
- `leaf_evaluator.py` receives `value`, `confidence`, `support`, `support_weight`, `risk`, `outcome`, `branch_probability`, and `domain_features` (e.g. `posterior_probability`, `match_point`); terminal leaves are always 0.0 in Core.
- `frontier_policy.py` receives action dicts with `signal_lower/upper/width`, `continuation_lower/upper/width`, `credal_width`, `safety_value`, `total_value`, `terminal_transition`, `domain_features`, plus prior-capacity-normalized `focal_entropy` and `public_entropy`. Allowed returns: `credal_conservatism` [0,1], `dominance_epsilon` [0,10], `pareto_axes` requiring `continuation`, `terminal_safety_penalty` [0,2], `protect_top_priority`, `priority_scores`, `soft_veto_ids`; unknown keys fail validation.
Key strategic trade-offs:
- Encoder must craft clues clear to a Decoder who knows the 4 secret keywords yet ambiguous to an Interceptor who only observes past clues grouped by digit—using polysemy, alternate senses, cultural references, and avoiding repeated semantic clusters across rounds.
- Decoder must map the 3 clues to distinct keywords without repeating past codes, weighing both literal keyword fit and the Encoder's shifting clue style.
- Interceptor must cluster revealed clues per digit (1..4) across rounds to hypothesize the latent keywords and solve global one-to-one assignment over unseen 3-digit codes."""


def _scenario_id(preset: Mapping[str, Any], opponent: str | None = None) -> str:
    text = json.dumps(preset, sort_keys=True, ensure_ascii=False)
    if opponent:
        text += "|" + opponent
    return "decrypto_" + hashlib.sha1(text.encode()).hexdigest()[:12]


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
    timeline_tail = " | ".join(public_events[-6:]) if public_events else "no public round summary"
    briers = [
        f"{seat}={metric.brier_score:.3f}"
        for seat in candidate_seats
        if (metric := record.seat_metrics.get(seat)) is not None and metric.brier_score is not None
    ]
    evidence: list[str] = [
        f"side={candidate_side} winner={getattr(record, 'winner_side', None)}",
        f"public_events: {timeline_tail}",
    ]
    if briers:
        evidence.append("seat_brier: " + ", ".join(briers))
    return tuple(evidence)


def _match_loss_cases(pair: PairedMatchResult) -> list[ReflectiveCase]:
    cases: list[ReflectiveCase] = []
    variant = str(pair.preset.get("variant", "decrypto"))
    kw_list = list(pair.preset.get("keywords") or ())
    games = (
        ("first", pair.first_candidate_side, pair.candidate_first_win, pair.first_game, pair.candidate_seats_first),
        ("second", pair.second_candidate_side, pair.candidate_second_win, pair.second_game, pair.candidate_seats_second),
    )
    for label, side, won, record, cand_seats in games:
        evidence = (
            *(f"keywords(postmortem)={kw_list}",),
            *_game_digest_evidence(record, cand_seats, candidate_side=side),
        )
        if not won and side == "good":
            enc_m = record.seat_metrics.get("encoder")
            dec_m = record.seat_metrics.get("decoder")
            enc_int = int(enc_m.counters.get("times_intercepted", 0)) if enc_m is not None else 0
            dec_hits = int(dec_m.counters.get("decoder_hits", 0)) if dec_m is not None else 0
            dec_rds = int(dec_m.counters.get("rounds_played", 0)) if dec_m is not None else 0
            dec_miss = max(0, dec_rds - dec_hits)
            if enc_int >= 2 and dec_miss < 2:
                cause_playbook = (
                    f"Candidate Encryptors lost on {variant} by 2 INTERCEPTIONS in {dec_rds} rounds "
                    f"(Decoder hit {dec_hits}/{dec_rds}, misses={dec_miss}, intercepted={enc_int}): "
                    "clues were TOO LITERAL / SYNONYM-BASED in word-embedding space! Replace 1-hop "
                    "synonyms and repeated semantic categories with oblique cultural, idiomatic, "
                    "functional, or situational clues that uniquely pick out the target keyword "
                    "among the 4 secret keywords while having LOW standalone word-embedding cosine "
                    "similarity to the keyword and to prior clues for that same digit."
                )
                cause_framer = (
                    f"Encoder clues on {variant} suffered {enc_int} interceptions in {dec_rds} rounds "
                    f"despite {dec_hits}/{dec_rds} Decoder hits: forbid direct synonyms, hypernyms, "
                    "and same-domain repeats across rounds; pivot to lateral/idiomatic associations."
                )
            elif dec_miss >= 2 and enc_int < 2:
                cause_playbook = (
                    f"Candidate Encryptors lost on {variant} by 2 MISCOMMUNICATIONS in {dec_rds} rounds "
                    f"(Decoder hit {dec_hits}/{dec_rds}, misses={dec_miss}, intercepted={enc_int}): "
                    "clues were TOO OBSCURE or overlapped multiple secret keywords! Ensure every clue "
                    "cleanly eliminates the other 3 secret keywords for the Decoder before adding indirection."
                )
                cause_framer = (
                    f"Encoder clues on {variant} caused {dec_miss} Decoder miscommunications in {dec_rds} rounds: "
                    "tighten contrast against the other 3 secret keywords so 3-of-4 assignment is unambiguous."
                )
            else:
                cause_playbook = (
                    f"Candidate Encryptors lost on {variant} in {dec_rds} rounds "
                    f"(Decoder hit {dec_hits}/{dec_rds}, misses={dec_miss}, intercepted={enc_int}): "
                    "sharpen 1-of-4 contrast for Decoder while rotating clue domains across rounds to block interception."
                )
                cause_framer = (
                    f"Candidate Encoder clues on {variant} suffered misses={dec_miss}, interceptions={enc_int}: "
                    "use lateral associations that separate the 4 keywords without repeating semantic clusters."
                )
            cases.append(
                ReflectiveCase(
                    case_id=f"{variant}_{label}_encryptor_loss_playbook",
                    target_slot="strategic_playbook.md",
                    category="encryptor_match_loss",
                    summary=cause_playbook,
                    step=int(getattr(record, "steps_completed", 0)),
                    severity=0.90,
                    evidence=evidence,
                    metrics={
                        "Encryptor_WR": 0.0,
                        "times_intercepted": float(enc_int),
                        "decoder_misses": float(dec_miss),
                    },
                )
            )
            cases.append(
                ReflectiveCase(
                    case_id=f"{variant}_{label}_encryptor_loss_persuasion",
                    target_slot="persuasion_framer.md",
                    category="clue_framing_loss",
                    summary=cause_framer,
                    step=int(getattr(record, "steps_completed", 0)),
                    severity=0.84,
                    evidence=evidence,
                    metrics={
                        "Encryptor_WR": 0.0,
                        "times_intercepted": float(enc_int),
                        "decoder_misses": float(dec_miss),
                    },
                )
            )
        elif not won and side == "evil":
            cases.append(
                ReflectiveCase(
                    case_id=f"{variant}_{label}_interceptor_loss_playbook",
                    target_slot="strategic_playbook.md",
                    category="interceptor_match_loss",
                    summary=(
                        f"Candidate Interceptor failed to secure 2 interceptions on {variant}: "
                        "sharpen cross-round clue clustering by digit and global assignment."
                    ),
                    step=int(getattr(record, "steps_completed", 0)),
                    severity=0.84,
                    evidence=evidence,
                    metrics={"Interceptor_WR": 0.0},
                )
            )
            cases.append(
                ReflectiveCase(
                    case_id=f"{variant}_{label}_interceptor_loss_rollout",
                    target_slot="leaf_evaluator.py",
                    category="interceptor_scoring_loss",
                    summary=(
                        f"Candidate Interceptor code ranking on {variant} under-weighted "
                        "high-confidence cross-round digit assignments."
                    ),
                    step=int(getattr(record, "steps_completed", 0)),
                    severity=0.74,
                    evidence=evidence,
                    metrics={"Interceptor_WR": 0.0},
                )
            )
            cases.append(
                ReflectiveCase(
                    case_id=f"{variant}_{label}_interceptor_loss_frontier",
                    target_slot="frontier_policy.py",
                    category="interceptor_frontier_loss",
                    summary=(
                        f"Candidate Interceptor frontier risk-ranking on {variant} misordered latent "
                        "digit assignments; rebalance credal conservatism, Pareto axes, and safety penalties "
                        "for high-confidence cross-round hypotheses."
                    ),
                    step=int(getattr(record, "steps_completed", 0)),
                    severity=0.70,
                    evidence=evidence,
                    metrics={"Interceptor_WR": 0.0},
                )
            )
    return cases


def _reflection_cases(pair: PairedMatchResult) -> tuple[ReflectiveCase, ...]:
    cases: list[ReflectiveCase] = _match_loss_cases(pair)
    counters = pair.candidate.counters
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
                case_id=f"{pair.preset.get('variant', 'decrypto')}_{key}_{index}",
                target_slot=slot,
                category=category,
                summary=f"Candidate produced {count} {key.replace('_', ' ')} event(s).",
                step=0,
                severity=min(0.95, 0.35 + 0.1 * count),
                evidence=(f"count={count}",),
                metrics={key: float(count)},
            )
        )
    calibration = pair.candidate.brier_role_calibration
    if calibration is not None and calibration < 0.70:
        cases.append(
            ReflectiveCase(
                case_id=f"calibration_{pair.preset.get('variant', 'decrypto')}",
                target_slot="likelihood_modulator.py",
                category="calibration_error",
                summary=f"Code posterior calibration {calibration:.3f} fell below 0.70.",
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
    counters = pair.candidate.counters
    speech_count = int(counters.get("speeches", 0))
    sanitizations = int(counters.get("verification_sanitizations", 0))
    clean_rate = 1.0 if speech_count <= 0 else max(0.0, 1.0 - sanitizations / speech_count)
    decoder_hits = int(counters.get("decoder_hits", 0))
    decoder_misses = int(counters.get("miscommunications", 0)) // 2 if (
        int(counters.get("hints_transmitted", 0)) > 0
    ) else int(counters.get("miscommunications", 0))
    # Prefer exact decoder seat counters from the good game when available.
    good_record = (
        pair.first_game if pair.first_candidate_side == "good" else pair.second_game
    )
    dec_metric = good_record.seat_metrics.get("decoder")
    if dec_metric is not None:
        dec_rounds = int(dec_metric.counters.get("rounds_played", 0))
        dec_hits = int(dec_metric.counters.get("decoder_hits", 0))
        decode_acc = dec_hits / dec_rounds if dec_rounds > 0 else 0.5
    else:
        total_dec = decoder_hits + decoder_misses
        decode_acc = decoder_hits / total_dec if total_dec > 0 else 0.5
    calibration = pair.candidate.brier_role_calibration
    return {
        "Encryptor_WR": 1.0 if pair.candidate_good_win else 0.0,
        "Interceptor_WR": 1.0 if pair.candidate_evil_win else 0.0,
        "Decode_Acc": float(decode_acc),
        "Calibration_1_minus_Brier": 1.0 if calibration is None else float(calibration),
        "Clean_Draft_Rate": float(clean_rate),
    }


def _pair_fitness_score(pair: PairedMatchResult, objectives: Mapping[str, float]) -> float:
    """Smooth stealth-aware scalar fitness in [0, 1] bridging survival progress into Encryptor_WR."""
    good_record = (
        pair.first_game if pair.first_candidate_side == "good" else pair.second_game
    )
    enc_m = good_record.seat_metrics.get("encoder")
    dec_m = good_record.seat_metrics.get("decoder")
    max_turns = max(1, int(pair.preset.get("max_turns", 8)))
    dec_rounds = int(dec_m.counters.get("rounds_played", 0)) if dec_m is not None else 0
    enc_intercepted = int(enc_m.counters.get("times_intercepted", 0)) if enc_m is not None else 0
    stealth_rate = (
        1.0
        if dec_rounds <= 0
        else max(0.0, min(1.0, 1.0 - enc_intercepted / dec_rounds))
    )
    survival_progress = (
        1.0
        if pair.candidate_good_win
        else max(0.0, min(1.0, dec_rounds / max_turns))
    )
    enc_wr = float(objectives["Encryptor_WR"])
    int_wr = float(objectives["Interceptor_WR"])
    dec_acc = float(objectives["Decode_Acc"])
    calib = float(objectives["Calibration_1_minus_Brier"])
    clean = float(objectives["Clean_Draft_Rate"])
    return float(
        0.30 * enc_wr
        + 0.25 * int_wr
        + 0.15 * (dec_acc * stealth_rate)
        + 0.10 * survival_progress
        + 0.10 * calib
        + 0.10 * clean
    )


class DecryptoBenchmark:
    """Evaluation facade for Decrypto cross-play and PSRO evolution."""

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

        def env_factory(preset: Mapping[str, Any]) -> DecryptoEnvPlugin:
            return DecryptoEnvPlugin(
                preset,
                embedder=self.embedder,
                group_space_mode=self.group_space_mode,
            )

        def agent_factory(plugin: DecryptoEnvPlugin, seat: str, role: str, side: str) -> Any:
            factory = DecryptoSeatFactory(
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
            raise ValueError("DecryptoBenchmark requires at least one preset")
        result = (
            self._run_psro(genome, presets)
            if self.mode == "psro"
            else self.run_duplicate(genome, presets)
        )
        scenario_results: list[ScenarioResult] = []
        worlds: dict[str, Any] = {}
        for pair in result.paired:
            objectives = _pair_objectives(pair)
            score = _pair_fitness_score(pair, objectives)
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
        return DECRYPTO_DOMAIN_BRIEF

    def default_presets(self, count: int = 2) -> list[dict[str, Any]]:
        return generate_presets(count, variant="standard_8t", seed=self.seed)


def critique_report_for_scenarios(result: BatchEvalResult) -> CritiqueReport:
    """Renders a batch's reflective cases as a single post-mortem report."""
    cases = tuple(
        case for scenario in result.scenarios for case in scenario.reflective_cases
    )
    return CritiqueReport(cases=cases)


__all__ = [
    "DECRYPTO_DOMAIN_BRIEF",
    "DecryptoBenchmark",
    "DecryptoSeatFactory",
    "critique_report_for_scenarios",
]
