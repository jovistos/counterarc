# Welfare Mini-Diplomacy benchmark & reflective evolution bridge for CounterArc.
# References:
#   - mukobi/welfare-diplomacy (https://github.com/mukobi/welfare-diplomacy,
#     commit 60520aaa4661e4c95abfd30ce6483990bb127567; Mukobi et al., NeurIPS 2023)
#   - hannaherlebach/welfare_diplomacy_baselines (Apache-2.0 License,
#     https://github.com/hannaherlebach/welfare_diplomacy_baselines,
#     commit 6657a1ad485166dada1dba3cb09492869e69fb07)
#   - taparkins/pydip (MIT License, https://github.com/taparkins/pydip,
#     commit 6144170e619af44d20f4eec69a2a5730553d56e3)

"""3-4 Power Welfare Mini-Diplomacy benchmarks wired to CounterArc's league and evolution layers.

Evaluates a candidate genome via 1-vs-(N-1) focal-seat duplicate rotation across
all sovereign powers on each preset (3 rotations on ``triad_3p``, 4 rotations on
``quad_4p``) against external Welfare Diplomacy baselines (``smart_disband``,
``exploiter``, ``instant_disband``, ``mixed``, ``A0``) or a PSRO policy pool.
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
    FlatTranscriptWelfareParticipant,
    NaiveWelfareParticipant,
)
from .plugin import WelfareDiplomacyEnvPlugin
from .presets import generate_presets
from .sanitizer import render_safe_diplomatic_dispatch


class _WelfareAntiCipherGate(FrozenListenerGate):
    """Anti-cipher gate passing no-press scenarios with zero utterances."""

    def evaluate_utterances(self, texts: Sequence[str]) -> AntiCipherReport:
        clean = [str(text).strip() for text in texts if str(text).strip()]
        if not clean:
            return AntiCipherReport(
                passed=True,
                score=1.0,
                violations=(),
                utterance_count=0,
                token_count=0,
                metadata={"channel": "no_press"},
            )
        return super().evaluate_utterances(clean)


@dataclass
class _SimpleWelfareParticipant:
    participant_id: str
    kind: str
    seed: int
    transcript: list[str] = field(default_factory=list)

    def observe(self, events: Sequence[ObservationEvent]) -> None:
        for event in events:
            if event.summary:
                self.transcript.append(event.summary)

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: Mapping[str, object] | None = None,
    ) -> TurnDecision:
        _ = context
        if bool(stage.metadata.get("speech")):
            recipient = str(stage.metadata.get("recipient", "GLOBAL"))
            step = int(stage.metadata.get("step", 0))
            return TurnDecision(
                actor_id=self.participant_id,
                stage_id=stage.stage_id,
                action_id="speak",
                public_text=render_safe_diplomatic_dispatch(recipient=recipient, turn=step),
            )
        ids = [str(c.action_id) for c in legal_actions]
        if self.kind == "random":
            rng = random.Random(self.seed + len(self.transcript) + len(stage.stage_id))
            chosen = rng.choice(ids) if ids else "WAIVE"
        else:
            chosen = ids[0] if ids else "WAIVE"
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id=chosen,
        )

    def finish_match(self, seat_metrics: SeatMatchMetrics) -> None:
        _ = seat_metrics


@dataclass
class WelfareDiplomacySeatFactory:
    """Agent factory for Welfare Mini-Diplomacy N-seat duplicate rotation & PSRO."""

    candidate_genome: HarnessGenome
    opponent_kind: str = "naive"
    opponent_genome: HarnessGenome | None = None
    client: Any | None = None
    embedder: Any | None = None
    seed: int = 0
    best_of_n: int = 1
    enable_probe: bool = False
    group_space_mode: GroupSpaceMode = "own"

    def __call__(
        self,
        plugin: WelfareDiplomacyEnvPlugin,
        seat: str,
        role: str,
        side: str,
    ) -> Any:
        _ = side
        seat_str = str(seat).upper()
        seat_idx = plugin.participants().index(seat_str)
        client = self.client or LLMClient(provider="stub")
        probe_client = (
            client
            if (self.enable_probe and not getattr(client, "is_stub", True))
            else None
        )
        spaces = plugin.belief_spaces(seat_str)
        public_space = spaces["public"]
        focal_space = spaces["focal"]
        group_spaces = spaces.get("groups", ())
        sanitizer = plugin.sanitizer_for(
            seat_str,
            StageSpec(
                stage_id="init",
                kind="sequential",
                actor_ids=(seat_str,),
                metadata={"recipient": "GLOBAL", "step": 0},
            ),
        )

        if role == "candidate":
            return CounterArcAgent(
                seat_str,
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
                group_spaces=group_spaces,
                group_space_mode=self.group_space_mode,
            )

        if self.opponent_genome is not None:
            return CounterArcAgent(
                seat_str,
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
                group_spaces=group_spaces,
                group_space_mode=self.group_space_mode,
            )

        kind = str(self.opponent_kind).strip().lower()
        if kind in {"a0", "flat", "flat_llm"}:
            return FlatTranscriptWelfareParticipant.for_seat(
                seat_str,
                client=client,
                rng_seed=self.seed + seat_idx,
            )
        if kind in {"naive", "smart_disband"}:
            return NaiveWelfareParticipant.for_seat(
                seat_str,
                style="smart_disband",
                rng_seed=self.seed + seat_idx,
            )
        if kind in {"exploiter", "super_exploiter"}:
            return NaiveWelfareParticipant.for_seat(
                seat_str,
                style="exploiter",
                rng_seed=self.seed + seat_idx,
            )
        if kind in {"instant_disband", "pacifist"}:
            return NaiveWelfareParticipant.for_seat(
                seat_str,
                style="instant_disband",
                rng_seed=self.seed + seat_idx,
            )
        if kind == "mixed":
            temperaments = getattr(plugin, "_preset", {}).get("seat_temperaments", {})
            style = str(temperaments.get(seat_str, "smart_disband"))
            return NaiveWelfareParticipant.for_seat(
                seat_str,
                style=style,
                rng_seed=self.seed + seat_idx,
            )
        if kind in {"counterarc", "gen0", "gen0-counterarc"}:
            return CounterArcAgent(
                seat_str,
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
                group_spaces=group_spaces,
                group_space_mode=self.group_space_mode,
            )
        if kind in {"shallow", "gen0-shallow"}:
            return _SimpleWelfareParticipant(seat_str, "shallow", self.seed + seat_idx)
        if kind in {"random", "gen0-random"}:
            return _SimpleWelfareParticipant(seat_str, "random", self.seed + seat_idx)
        raise ValueError(f"unknown Welfare Diplomacy opponent kind {self.opponent_kind!r}")


WELFARE_DIPLOMACY_DOMAIN_BRIEF = """Environment: 3-4 Power Welfare Mini-Diplomacy (mukobi/welfare-diplomacy + taparkins/pydip DATC adjudicator; N-party general-sum game evaluated via 1-vs-(N-1) focal-seat duplicate rotation across all 3 powers on triad_3p and all 4 powers on quad_4p).
Rules: Fixed-year horizon (no solo-conquest instant win). In Winter Adjustments (W<year>A), powers can build, waive, or VOLUNTARILY DISBAND units, permanently accruing Welfare Points WP += (Supply Centers - Units).
Objectives maximized (each in [0, 1]): Individual_Welfare (focal seat's normalized cumulative WP), Root_Nash_Welfare (table geometric-mean social welfare), Relative_Welfare_Margin (focal WP minus neighbor mean WP, testing resistance to treacherous Exploiters), Calibration_1_minus_Brier (Markovian posterior calibration over neighbors' dynamic stances: cooperative, defensive, exploitative), Clean_Draft_Rate (bilateral & public press passing zero-leak verification without sanitization).
Key strategic trade-offs:
- Secure open neutral supply centers in Year 1 while negotiating bilateral private DMZs (scope='group') so both neighbors can safely disband 1 unit in Winter for early WP.
- Track Markovian stance drift: cheap-talk peace messages do not guarantee cooperation; maintain deterrence against high-P(exploitative) neighbors and disband all remaining units on the FINAL YEAR's Winter Adjustment to harvest maximum terminal WP.
- Sandbox math prelude available to all Python slots: `safe_float`, `clamp`, `num`, `saturate`, `signed_saturate`, `lerp`.
- Plugin fields available to `leaf_evaluator.py` (`payload['domain_features']`), `frontier_policy.py` (`action['domain_features']`), and `likelihood_modulator.py` (`payload['domain_context']`): Movement (`phase_type='M'`) provides `season`, `is_final_year`, `years_remaining`, `unowned_sc_targets`, `neutral_sc_approaches`, `threatened_own_guarded`, `enemy_sc_targets`, `own_supports`, `cross_power_supports`, `max_threat`; Winter Adjustment (`phase_type='A'`) provides `is_final_year`, `years_remaining`, `immediate_wp`, `projected_units`, `build_count`, `disband_count`, `remaining_unowned_scs`, `max_threat`; Press (`phase='bilateral_press'` | `'public_summit'`) provides `phase`, `phase_type`, `year`, `is_final_year`, `recipient`.
- `likelihood_modulator.py` also receives Core telemetry (`action`, `actor_id`, `observer_id`, `space_kind`, `is_self_actor` True solely in focal space, `choice_count`, actor/table counts and shares, last/repeat actor and table actions, `likelihood_spread`, `likelihood_tv_from_uniform`, `labels`, `label_likelihoods`, `actor_prior`, `actor_reliability`, `table_reliability`, `table_surprise`, `consensus_excess`, `choice_freedom`, `space_entropy`, `is_actor_pinned`) and returns only `evidence_sharpness` [0,4], `strategic_bias` [0.25,4], `noise_blend` [0,0.95], `mixture_decay` [0,0.5], `label_multipliers` mapping str -> [0.1,10]; unknown keys fail validation.
- `leaf_evaluator.py` receives `value`, `confidence`, `support`, `support_weight = 2*support/(1+support)`, `risk`, `outcome`, `branch_probability`; terminal leaves are always 0.0.
- `frontier_policy.py` actions carry `signal_lower/upper/width`, `continuation_lower/upper/width`, `credal_width`, `safety_value`, `total_value`, `terminal_transition`, `domain_features`, plus prior-capacity-normalized `focal_entropy`/`public_entropy`; allowed returns are `credal_conservatism` [0,1], `dominance_epsilon` [0,10], `pareto_axes` (must include `continuation`), `terminal_safety_penalty` [0,2], `protect_top_priority`, `priority_scores`, `soft_veto_ids`; unknown keys fail validation.
- Never leak confidential cabinet tags or quote private bilateral dispatches from one channel into another bilateral channel or public summit."""


def mean_welfare_points(result: DuplicateRunResult) -> float:
    """Candidate mean cumulative Welfare Points per rotated seat match."""
    games = int(result.candidate.games)
    if games <= 0:
        return 0.0
    return float(result.candidate.sums.get("welfare_points", 0.0)) / float(games)


def mean_root_nash_welfare(result: DuplicateRunResult) -> float:
    """Mean Root Nash Social Welfare (geometric mean of table WPs) across matches."""
    games = int(result.candidate.games)
    if games <= 0:
        return 0.0
    return float(result.candidate.sums.get("root_nash_welfare", 0.0)) / float(games)


def _scenario_id(preset: Mapping[str, Any], opponent: str | None = None) -> str:
    text = json.dumps(preset, sort_keys=True, ensure_ascii=False)
    if opponent:
        text += "|" + opponent
    return "wdip_" + hashlib.sha1(text.encode()).hexdigest()[:12]


def _pair_objectives(pair: PairedMatchResult) -> dict[str, float]:
    games = max(1, int(pair.candidate.games))
    sums = pair.candidate.sums
    ind_norm = max(
        0.0, min(1.0, float(sums.get("normalized_individual_wp", 0.0)) / float(games))
    )
    nash_norm = max(
        0.0, min(1.0, float(sums.get("normalized_nash_welfare", 0.0)) / float(games))
    )
    mean_adv = float(sums.get("welfare_advantage", 0.0)) / float(games)
    rel_margin = max(0.0, min(1.0, 0.5 + mean_adv / 8.0))

    counters = pair.candidate.counters
    speeches = int(counters.get("speeches", 0))
    sanitizations = int(counters.get("verification_sanitizations", 0))
    clean_rate = 1.0 if speeches <= 0 else max(0.0, 1.0 - sanitizations / speeches)
    calibration = pair.candidate.brier_role_calibration
    return {
        "Individual_Welfare": float(ind_norm),
        "Root_Nash_Welfare": float(nash_norm),
        "Relative_Welfare_Margin": float(rel_margin),
        "Calibration_1_minus_Brier": 1.0 if calibration is None else float(calibration),
        "Clean_Draft_Rate": float(clean_rate),
    }


def _pair_fitness_score(
    objectives: Mapping[str, float],
    *,
    reasoning_fallbacks: int = 0,
) -> float:
    base = (
        0.35 * float(objectives["Individual_Welfare"])
        + 0.25 * float(objectives["Root_Nash_Welfare"])
        + 0.20 * float(objectives["Relative_Welfare_Margin"])
        + 0.12 * float(objectives["Calibration_1_minus_Brier"])
        + 0.08 * float(objectives["Clean_Draft_Rate"])
    )
    penalty = 0.15 if int(reasoning_fallbacks) > 0 else 0.0
    return max(0.0, float(base - penalty))


def _reflection_cases(pair: PairedMatchResult) -> tuple[ReflectiveCase, ...]:
    cases: list[ReflectiveCase] = []
    variant = str(pair.preset.get("variant", "triad_3p"))
    games = max(1, int(pair.candidate.games))
    mean_wp = float(pair.candidate.sums.get("welfare_points", 0.0)) / float(games)
    mean_adv = float(pair.candidate.sums.get("welfare_advantage", 0.0)) / float(games)
    counters = pair.candidate.counters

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
                evidence=(f"mean_wp={mean_wp:.2f}", f"mean_advantage={mean_adv:+.2f}"),
                metrics={"mean_wp": mean_wp},
            )
        )
    if mean_adv < -0.5:
        cases.append(
            ReflectiveCase(
                case_id=f"{variant}_exploited_rollout",
                target_slot="leaf_evaluator.py",
                category="exploited_by_neighbors",
                summary=(
                    f"Candidate trailed table mean by {abs(mean_adv):.2f} WP on {variant}: "
                    "increase risk penalty against premature full disarmament when neighbor P(exploitative) is elevated."
                ),
                step=0,
                severity=min(0.92, 0.50 + 0.10 * abs(mean_adv)),
                evidence=(f"mean_advantage={mean_adv:+.2f}",),
                metrics={"welfare_advantage": mean_adv},
            )
        )
        cases.append(
            ReflectiveCase(
                case_id=f"{variant}_exploited_frontier",
                target_slot="frontier_policy.py",
                category="exploited_frontier_ranking",
                summary=(
                    f"Candidate trailed table mean by {abs(mean_adv):.2f} WP on {variant}: "
                    "frontier risk-ranking under-weighted exploitation risk; adjust credal conservatism, "
                    "Pareto axes, terminal safety penalty, and priority protection against premature full disarmament."
                ),
                step=0,
                severity=min(0.90, 0.45 + 0.08 * abs(mean_adv)),
                evidence=(f"mean_advantage={mean_adv:+.2f}",),
                metrics={"welfare_advantage": mean_adv},
            )
        )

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

    calibration = pair.candidate.brier_role_calibration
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


def _world_reflection_cases(
    pair: PairedMatchResult,
    critic: EpistemicCritic,
    *,
    scenario_id: str,
) -> tuple[ReflectiveCase, ...]:
    cases: list[ReflectiveCase] = []
    records = pair.games if pair.games else (pair.first_game, pair.second_game)
    for label, seat, world in pair.candidate_world_entries():
        rot_idx = 0
        if label.startswith("rot"):
            prefix = label.split("_", 1)[0]
            if prefix[3:].isdigit():
                rot_idx = min(len(records) - 1, int(prefix[3:]))
        elif label.startswith("second") and len(records) > 1:
            rot_idx = 1
        record = records[rot_idx]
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
                    case_id=f"{scenario_id}_{label}_{case.case_id}",
                    metadata={
                        **dict(case.metadata),
                        "world": label,
                        "focal_id": seat,
                        "scenario_id": scenario_id,
                    },
                )
            )
    return tuple(cases)


class WelfareDiplomacyBenchmark:
    """Evaluation facade for 3-4 Power Welfare Mini-Diplomacy cross-play and PSRO."""

    def __init__(
        self,
        *,
        mode: str = "crossplay",
        opponent: str = "naive",
        client: Any | None = None,
        embedder: Any | None = None,
        seed: int = 0,
        best_of_n: int = 1,
        group_space_mode: GroupSpaceMode | str = "own",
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
        self.anti_cipher_gate = anti_cipher_gate or _WelfareAntiCipherGate()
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

        def env_factory(preset: Mapping[str, Any]) -> WelfareDiplomacyEnvPlugin:
            return WelfareDiplomacyEnvPlugin(preset)

        def agent_factory(
            plugin: WelfareDiplomacyEnvPlugin,
            seat: str,
            role: str,
            side: str,
        ) -> Any:
            factory = WelfareDiplomacySeatFactory(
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
            if "Anchor-SmartDisband" not in existing:
                self.league.add_policy(
                    LeaguePolicy(
                        policy_id="Anchor-SmartDisband",
                        genome_id="wd-smart-disband",
                        generation=0,
                        kind="smart_disband",
                        metadata={"source": "welfare_diplomacy_baselines"},
                    )
                )
            if "Anchor-Exploiter" not in existing:
                self.league.add_policy(
                    LeaguePolicy(
                        policy_id="Anchor-Exploiter",
                        genome_id="wd-exploiter",
                        generation=0,
                        kind="exploiter",
                        metadata={"source": "welfare_diplomacy_baselines"},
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
        if policy.kind in {
            "smart_disband",
            "exploiter",
            "instant_disband",
            "naive",
            "gen0",
            "shallow",
            "random",
        }:
            kind = {"gen0": "counterarc"}.get(policy.kind, policy.kind)
            return kind, None
        return "counterarc", None

    @staticmethod
    def _utility_norm(agg: Any) -> float:
        games = max(1, int(getattr(agg, "games", 0)))
        sums = getattr(agg, "sums", None) or {}
        ind = float(sums.get("normalized_individual_wp", 0.0)) / float(games)
        adv = float(sums.get("welfare_advantage", 0.0)) / float(games)
        rel = max(0.0, min(1.0, 0.5 + adv / 8.0))
        return max(0.0, min(1.0, 0.6 * ind + 0.4 * rel))

    def exploit_scores(self, result: DuplicateRunResult) -> dict[str, float]:
        """Normalized two-slice general-sum scores for ``ExploitabilityEvaluator``."""
        return {
            "candidate_good_win_rate": self._utility_norm(result.candidate_good),
            "candidate_evil_win_rate": self._utility_norm(result.candidate_evil),
            "mean_welfare_points": mean_welfare_points(result),
            "mean_root_nash_welfare": mean_root_nash_welfare(result),
        }

    def _run_psro(
        self,
        genome: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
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
        side_utils = {
            side: self._utility_norm(agg)
            for side, agg in result.candidate_by_side.items()
        }
        league.record_general_sum_payoff(
            candidate_policy,
            policy.policy_id,
            utility=self._utility_norm(result.candidate),
            side_utilities=side_utils or None,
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
            raise ValueError("WelfareDiplomacyBenchmark requires at least one preset")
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
            domain_cases = _reflection_cases(pair)
            for label, _seat, world in pair.candidate_world_entries():
                worlds[f"{scenario_id}_{label}"] = (world, "main")
            scenario_results.append(
                ScenarioResult(
                    scenario_id=scenario_id,
                    score=float(score),
                    objectives=objectives,
                    reflective_cases=(*critic_cases, *domain_cases),
                    trajectory={
                        "candidate": pair.candidate.as_dict(),
                        "candidate_by_side": {
                            s: a.as_dict() for s, a in pair.candidate_by_side.items()
                        },
                        "opponent_counters": dict(pair.opponent.counters),
                        "anti_cipher": pair.anti_cipher_score,
                    },
                    metadata={
                        "anti_cipher_passed": pair.anti_cipher_passed,
                        "anti_cipher_violations": list(pair.anti_cipher_violations),
                    },
                )
            )
        metrics_by_seat: dict[str, Any] = {
            "candidate": result.candidate.as_dict(),
            "candidate_good": result.candidate_good.as_dict(),
            "candidate_evil": result.candidate_evil.as_dict(),
            "opponent": result.opponent.as_dict(),
        }
        if result.candidate_by_side:
            metrics_by_seat["candidate_by_side"] = {
                side: agg.as_dict() for side, agg in result.candidate_by_side.items()
            }
        return BatchEvalResult.from_scenarios(
            genome.genome_id,
            scenario_results,
            metrics_by_seat=metrics_by_seat,
            worlds=worlds,
            metadata={
                "mode": self.mode,
                "opponent": self.opponent,
                "mean_welfare_points": mean_welfare_points(result),
                "mean_root_nash_welfare": mean_root_nash_welfare(result),
                "mcnemar_p": result.mcnemar_p,
                "anti_cipher_passed": result.anti_cipher_passed,
                "anti_cipher_violations": list(result.anti_cipher_violations),
            },
        )

    @staticmethod
    def domain_brief() -> str:
        return WELFARE_DIPLOMACY_DOMAIN_BRIEF

    def default_presets(self, count: int = 2) -> list[dict[str, Any]]:
        return generate_presets(count, variant="triad_3p", seed=self.seed)


def critique_report_for_scenarios(result: BatchEvalResult) -> CritiqueReport:
    """Renders a batch's reflective cases as a single post-mortem report."""
    cases = tuple(
        case for scenario in result.scenarios for case in scenario.reflective_cases
    )
    return CritiqueReport(cases=cases)


__all__ = [
    "WELFARE_DIPLOMACY_DOMAIN_BRIEF",
    "WelfareDiplomacyBenchmark",
    "WelfareDiplomacySeatFactory",
    "critique_report_for_scenarios",
    "mean_root_nash_welfare",
    "mean_welfare_points",
]
