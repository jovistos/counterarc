"""Typed Pydantic v2 RunReport models & 6-gate automated benchmark table builder.

Enforces 6 hard gates before any run JSON can enter published benchmark tables:
  1. ``schema_version == 2`` (validated via strict ``extra="forbid"`` Pydantic v2 ``RunReport``)
  2. ``split == "sealed_report"``
  3. Unique canonical 6-slot ``genome_hash`` per ``(env, opponent)``
  4. Non-empty AST/prompt diff vs ``gen0`` for non-baseline rows
  5. ``anti_cipher.passed == True`` and ``speech_fallback_rate <= 0.10``
  6. Mandatory paired CI (3-element ``utility_delta_ci``) and p-value columns
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from counterarc.core.genome import (
    HarnessGenome,
    canonical_changed_slots,
    canonical_genome_hash,
)
from counterarc.runtime.schema import GEN0_GENOME

REPORT_SCHEMA_VERSION = 2
MAX_SPEECH_FALLBACK_RATE = 0.10

_BASELINE_GENOME_IDS = frozenset(
    {"gen0", "gen-0", "seed", GEN0_GENOME.genome_id.strip().lower()}
)


# -- Typed Nested Report Payloads (strict extra="forbid") ---------------------
class AntiCipherSummaryPayload(BaseModel):
    """Anti-cipher report section included on Crossplay/Evolution/PSRO reports."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    applicable: bool = True
    score: float = 1.0
    violations: list[str] = Field(default_factory=list)
    tier_b: dict[str, Any] | None = None


class AggregateMetricsPayload(BaseModel):
    """Serialized PopulationAggregate metrics section on RunReport JSON artifacts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    games: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    win_rate: float = 0.0
    mean_raw_utility: float = 0.0
    mean_normalized_utility: float = 0.0
    counters: dict[str, int] = Field(default_factory=dict)
    sums: dict[str, float] = Field(default_factory=dict)
    brier_score: float | None = None
    side_brier_score: float | None = None
    brier_calibration: float | None = None
    log_loss: float | None = None
    clean_speech_rate: float = 1.0
    speech_fallback_rate: float | None = None

    def effective_speech_fallback_rate(self) -> float | None:
        if self.speech_fallback_rate is not None:
            return float(self.speech_fallback_rate)
        speeches = int(self.counters.get("speeches", 0))
        fallbacks = int(self.counters.get("speech_fallbacks", 0))
        if speeches > 0:
            return fallbacks / float(speeches)
        return None


class ChampionSummaryPayload(BaseModel):
    """Serialized CandidateRecord section on EvolutionReport JSON artifacts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: str = ""
    genome_id: str = ""
    genome_hash: str = ""
    generation: int = 0
    parent_ids: list[str] = Field(default_factory=list)
    score: float = 0.0
    objective_scores: dict[str, float] = Field(default_factory=dict)
    archive_ref: str | None = None
    slots: dict[str, str] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SealedComparisonPayload(BaseModel):
    """Paired holdout comparison section on sealed EvolutionReport JSON artifacts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    deals: int = 0
    mean_utility_delta: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    utility_delta_ci: list[float] | None = None
    sign_flip_p: float | None = None
    mcnemar_p: float | None = None
    reference_baseline: str = "gen0"
    anti_cipher_passed: bool = True
    candidate: AggregateMetricsPayload | None = None
    candidate_by_faction: dict[str, AggregateMetricsPayload] = Field(
        default_factory=dict
    )
    opponent: AggregateMetricsPayload | None = None
    opponent_by_faction: dict[str, AggregateMetricsPayload] = Field(
        default_factory=dict
    )

    def paired_ci(self) -> list[float] | None:
        if self.utility_delta_ci is not None and len(self.utility_delta_ci) == 3:
            return [float(x) for x in self.utility_delta_ci]
        if (
            self.mean_utility_delta is not None
            and self.ci_low is not None
            and self.ci_high is not None
        ):
            return [
                float(self.mean_utility_delta),
                float(self.ci_low),
                float(self.ci_high),
            ]
        return None


# -- Typed v2 RunReport Models (strict extra="forbid" on ALL 6 commands) ------
class _BaseRunReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    def effective_env(self) -> str:
        return "unknown"

    def effective_genome_id(self) -> str:
        return ""

    def effective_genome_hash(self) -> str:
        return ""

    def effective_opponent_id(self) -> str:
        return "default"

    def effective_provider(self) -> str:
        return ""

    def effective_split(self) -> str:
        return ""

    def effective_presets(self) -> int:
        return 0

    def effective_tokens_per_deal(self) -> float:
        return 0.0

    def is_baseline_row(self) -> bool:
        return False

    def effective_changed_slots_vs_gen0(self) -> list[str]:
        return []

    def effective_anti_cipher_passed(self) -> bool:
        return False

    def effective_speech_fallback_rate(self) -> float:
        return 0.0

    def paired_ci_and_p(self) -> tuple[list[float] | None, float | None, float | None]:
        return None, None, None

    def effective_candidate_metrics(self) -> AggregateMetricsPayload | None:
        return None

    def effective_opponent_metrics(self) -> AggregateMetricsPayload | None:
        return None

    def delta_reference(self) -> str:
        return f"vs {self.effective_opponent_id()}"


class CrossplayReport(_BaseRunReport):
    """Canonical schema_version=2 output for ``counterarc crossplay``."""

    schema_version: int = REPORT_SCHEMA_VERSION
    command: Literal["crossplay"] = "crossplay"
    env: str
    genome_id: str
    genome_hash: str = ""
    changed_slots_vs_gen0: list[str] = Field(default_factory=list)
    frontier_mix_tau: float = 0.0
    opponent_id: str | None = None
    rotation_mode: str = "auto"
    split: str = ""
    group_spaces: str = "all"
    presets: int = 0
    provider: str = ""
    model: str | None = None
    reasoning_effort: str | None = None
    embedder_model: str | None = None
    candidate: AggregateMetricsPayload = Field(default_factory=AggregateMetricsPayload)
    opponent: AggregateMetricsPayload | str = Field(
        default_factory=AggregateMetricsPayload
    )
    candidate_by_faction: dict[str, AggregateMetricsPayload] = Field(
        default_factory=dict
    )
    mcnemar_p: float | None = None
    sign_flip_p: float | None = None
    utility_delta_ci: list[float] = Field(default_factory=list)
    anti_cipher: AntiCipherSummaryPayload
    tokens_per_deal: float = 0.0
    wall_time_s_per_deal: float = 0.0
    efficiency_neg_log_tokens: float = 0.0
    usage: dict[str, Any] | None = None
    client_usage: dict[str, Any] | None = None
    candidate_policy_id: str | None = None

    def effective_env(self) -> str:
        return self.env

    def effective_genome_id(self) -> str:
        return self.genome_id

    def effective_genome_hash(self) -> str:
        return self.genome_hash

    def effective_opponent_id(self) -> str:
        if self.opponent_id:
            return self.opponent_id
        if isinstance(self.opponent, str) and self.opponent:
            return self.opponent
        return "default"

    def effective_provider(self) -> str:
        return self.provider

    def effective_split(self) -> str:
        return self.split

    def effective_presets(self) -> int:
        return self.presets

    def effective_tokens_per_deal(self) -> float:
        return self.tokens_per_deal

    def is_baseline_row(self) -> bool:
        return self.genome_id.strip().lower() in _BASELINE_GENOME_IDS

    def effective_changed_slots_vs_gen0(self) -> list[str]:
        return list(self.changed_slots_vs_gen0)

    def effective_anti_cipher_passed(self) -> bool:
        return bool(self.anti_cipher.passed)

    def effective_speech_fallback_rate(self) -> float:
        rate = self.candidate.effective_speech_fallback_rate()
        return 0.0 if rate is None else rate

    def paired_ci_and_p(self) -> tuple[list[float] | None, float | None, float | None]:
        ci = (
            [float(x) for x in self.utility_delta_ci]
            if len(self.utility_delta_ci) == 3
            else None
        )
        return ci, self.sign_flip_p, self.mcnemar_p

    def effective_candidate_metrics(self) -> AggregateMetricsPayload:
        return self.candidate

    def effective_opponent_metrics(self) -> AggregateMetricsPayload | None:
        return self.opponent if isinstance(self.opponent, AggregateMetricsPayload) else None


class EvolutionReport(_BaseRunReport):
    """Canonical schema_version=2 output for ``counterarc evolve``."""

    schema_version: int = REPORT_SCHEMA_VERSION
    command: Literal["evolve"] = "evolve"
    env: str
    backend: str = "local"
    mode: str = "crossplay"
    opponent: AggregateMetricsPayload | str | None = None
    opponent_id: str | None = None
    provider: str = ""
    model: str | None = None
    reasoning_effort: str | None = None
    embedder_model: str | None = None
    split: str = ""
    presets: int = 0
    no_improvement_over_baseline: bool = False
    genome_id: str = ""
    genome_hash: str = ""
    changed_slots_vs_gen0: list[str] = Field(default_factory=list)
    group_spaces: str = "all"
    generations: int = 0
    pareto_size: int = 0
    history_size: int = 0
    race_rejections: int = 0
    champion: ChampionSummaryPayload = Field(default_factory=ChampionSummaryPayload)
    archive: str = ""
    run_dir: str = ""
    champion_path: str = ""
    objectives: dict[str, float] = Field(default_factory=dict)
    target_slots: list[str] = Field(default_factory=list)
    anti_cipher: AntiCipherSummaryPayload
    sealed_report: SealedComparisonPayload | None = None
    candidate: AggregateMetricsPayload | None = None
    candidate_by_faction: dict[str, AggregateMetricsPayload] | None = None
    opponent_by_faction: dict[str, AggregateMetricsPayload] | None = None
    proposer: dict[str, Any] = Field(default_factory=dict)
    tokens_per_deal: float = 0.0
    wall_time_s_per_deal: float = 0.0
    usage: dict[str, Any] | None = None
    last_evaluation_usage: dict[str, Any] | None = None

    def effective_env(self) -> str:
        return self.env

    def effective_genome_id(self) -> str:
        return self.genome_id or self.champion.genome_id

    def effective_genome_hash(self) -> str:
        return self.genome_hash or self.champion.genome_hash

    def effective_opponent_id(self) -> str:
        if self.opponent_id:
            return self.opponent_id
        if isinstance(self.opponent, str) and self.opponent:
            return self.opponent
        return "default"

    def effective_provider(self) -> str:
        return self.provider

    def effective_split(self) -> str:
        return self.split

    def effective_presets(self) -> int:
        return self.presets

    def effective_tokens_per_deal(self) -> float:
        return self.tokens_per_deal

    def effective_changed_slots_vs_gen0(self) -> list[str]:
        if self.champion.slots is not None:
            cand_genome = HarnessGenome(
                genome_id=self.effective_genome_id() or "candidate",
                slots=dict(self.champion.slots),
            )
            return canonical_changed_slots(cand_genome, GEN0_GENOME)
        return list(self.changed_slots_vs_gen0)

    def effective_anti_cipher_passed(self) -> bool:
        if self.sealed_report is not None and not self.sealed_report.anti_cipher_passed:
            return False
        return bool(self.anti_cipher.passed)

    def effective_speech_fallback_rate(self) -> float:
        for cand in (
            self.sealed_report.candidate if self.sealed_report is not None else None,
            self.candidate,
        ):
            if cand is not None:
                rate = cand.effective_speech_fallback_rate()
                if rate is not None:
                    return rate
        feas = self.champion.metadata.get("feasibility")
        if isinstance(feas, Mapping):
            viols = feas.get("violations")
            if isinstance(viols, Mapping) and "speech_fallback_rate" in viols:
                return MAX_SPEECH_FALLBACK_RATE + float(viols["speech_fallback_rate"])
        return 0.0

    def paired_ci_and_p(self) -> tuple[list[float] | None, float | None, float | None]:
        if self.sealed_report is None:
            return None, None, None
        return (
            self.sealed_report.paired_ci(),
            self.sealed_report.sign_flip_p,
            self.sealed_report.mcnemar_p,
        )

    def effective_candidate_metrics(self) -> AggregateMetricsPayload | None:
        if self.sealed_report is not None and self.sealed_report.candidate is not None:
            return self.sealed_report.candidate
        return self.candidate

    def effective_opponent_metrics(self) -> AggregateMetricsPayload | None:
        if self.sealed_report is not None and self.sealed_report.opponent is not None:
            return self.sealed_report.opponent
        return self.opponent if isinstance(self.opponent, AggregateMetricsPayload) else None

    def delta_reference(self) -> str:
        if self.sealed_report is not None:
            return f"vs {self.sealed_report.reference_baseline or 'gen0'}"
        return super().delta_reference()


class PSROReport(_BaseRunReport):
    """Canonical schema_version=2 output for standalone PSRO league evaluation."""

    schema_version: int = REPORT_SCHEMA_VERSION
    command: Literal["psro"] = "psro"
    env: str
    genome_id: str
    genome_hash: str
    split: str
    presets: int
    policy_ids: list[str] = Field(default_factory=list)
    equilibrium_mixture: dict[str, float] = Field(default_factory=dict)
    candidate: AggregateMetricsPayload
    candidate_by_faction: dict[str, AggregateMetricsPayload] = Field(
        default_factory=dict
    )
    anti_cipher: AntiCipherSummaryPayload

    def effective_env(self) -> str:
        return self.env

    def effective_genome_id(self) -> str:
        return self.genome_id

    def effective_genome_hash(self) -> str:
        return self.genome_hash

    def effective_split(self) -> str:
        return self.split

    def effective_presets(self) -> int:
        return self.presets

    def is_baseline_row(self) -> bool:
        return self.genome_id.strip().lower() in _BASELINE_GENOME_IDS

    def effective_anti_cipher_passed(self) -> bool:
        return bool(self.anti_cipher.passed)

    def effective_speech_fallback_rate(self) -> float:
        rate = self.candidate.effective_speech_fallback_rate()
        return 0.0 if rate is None else rate

    def effective_candidate_metrics(self) -> AggregateMetricsPayload:
        return self.candidate


class ExploitabilityReport(_BaseRunReport):
    """Canonical schema_version=2 output for ``counterarc exploit``."""

    schema_version: int = REPORT_SCHEMA_VERSION
    command: Literal["exploit"] = "exploit"
    env: str
    target_genome_id: str
    genome_hash: str
    split: str
    group_spaces: str = "all"
    steps: int
    baseline_utilities: dict[str, float] = Field(default_factory=dict)
    baseline_utilities_raw: dict[str, float] = Field(default_factory=dict)
    best_response_utilities: dict[str, float] = Field(default_factory=dict)
    best_response_utilities_raw: dict[str, float] = Field(default_factory=dict)
    regret_by_faction: dict[str, float] = Field(default_factory=dict)
    approx_nash_conv: float
    approx_nash_conv_raw: float = 0.0
    best_response_policy_ids: dict[str, str] = Field(default_factory=dict)
    best_genome_by_faction: dict[str, dict[str, Any]] = Field(default_factory=dict)
    best_response_genome: dict[str, Any] | None = None
    mutant_genome_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    run_dir: str
    best_response_path: str
    usage: dict[str, Any] | None = None

    def effective_env(self) -> str:
        return self.env

    def effective_genome_id(self) -> str:
        return self.target_genome_id

    def effective_genome_hash(self) -> str:
        return self.genome_hash

    def effective_split(self) -> str:
        return self.split


class AblationReport(_BaseRunReport):
    """Canonical schema_version=2 output for ``counterarc ablate``."""

    schema_version: int = REPORT_SCHEMA_VERSION
    command: Literal["ablate"] = "ablate"
    env: str
    genome_id: str
    genome_hash: str
    changed_slots_vs_gen0: list[str] = Field(default_factory=list)
    opponent: str
    split: str
    presets: int
    provider: str
    group_spaces: str = "all"
    baseline_genome_id: str
    champion_genome_id: str
    changed_slots: list[str] = Field(default_factory=list)
    baseline_utility: float
    champion_utility: float
    full_delta: float
    leave_one_out: dict[str, float] = Field(default_factory=dict)
    add_one_in: dict[str, float] = Field(default_factory=dict)
    grouped_shapley: dict[str, Any] = Field(default_factory=dict)
    deal_cache_hits: int = 0
    usage: dict[str, Any] | None = None

    def effective_env(self) -> str:
        return self.env

    def effective_genome_id(self) -> str:
        return self.genome_id

    def effective_genome_hash(self) -> str:
        return self.genome_hash

    def effective_opponent_id(self) -> str:
        return self.opponent or "default"

    def effective_provider(self) -> str:
        return self.provider

    def effective_split(self) -> str:
        return self.split

    def effective_presets(self) -> int:
        return self.presets

    def effective_changed_slots_vs_gen0(self) -> list[str]:
        return list(self.changed_slots_vs_gen0 or self.changed_slots)


class NashConvReport(_BaseRunReport):
    """Canonical schema_version=2 output for ``counterarc nash-conv``."""

    schema_version: int = REPORT_SCHEMA_VERSION
    command: Literal["nash-conv"] = "nash-conv"
    env: str = "leduc"
    genome_id: str
    genome_hash: str
    changed_slots_vs_gen0: list[str] = Field(default_factory=list)
    frontier_mix_tau: float = 0.0
    provider: str
    nash_conv_mbb: float
    nash_conv_bb: float = 0.0
    pure_argmax_nash_conv_bb: float | None = None
    pure_argmax_nash_conv_mbb: float | None = None
    infosets_evaluated: int = 0
    small_blind: int = 1
    big_blind: int = 2
    raise_amount: int = 2
    allowed_raise_num: int = 2
    temperature_forced_zero: bool = True
    used_fork: bool = False

    def effective_env(self) -> str:
        return self.env

    def effective_genome_id(self) -> str:
        return self.genome_id

    def effective_genome_hash(self) -> str:
        return self.genome_hash

    def effective_provider(self) -> str:
        return self.provider

    def is_baseline_row(self) -> bool:
        return self.genome_id.strip().lower() in _BASELINE_GENOME_IDS

    def effective_changed_slots_vs_gen0(self) -> list[str]:
        return list(self.changed_slots_vs_gen0)


RunReport = Annotated[
    CrossplayReport
    | EvolutionReport
    | PSROReport
    | ExploitabilityReport
    | AblationReport
    | NashConvReport,
    Field(discriminator="command"),
]

_RUN_REPORT_ADAPTER: TypeAdapter[RunReport] = TypeAdapter(RunReport)


def parse_run_report(payload: RunReport | Mapping[str, Any]) -> RunReport:
    """Validates ``payload`` into a strict ``extra="forbid"`` ``RunReport``."""
    if isinstance(
        payload,
        (
            CrossplayReport,
            EvolutionReport,
            PSROReport,
            ExploitabilityReport,
            AblationReport,
            NashConvReport,
        ),
    ):
        return payload
    return _RUN_REPORT_ADAPTER.validate_python(payload)


def infer_split_provenance(preset_name: str | None, override: str | None = None) -> str:
    """Maps a preset deck name to canonical provenance: ``train | select | sealed_report``."""
    if override and str(override).strip():
        clean = str(override).strip().lower()
        if clean in {"train", "select", "sealed_report"}:
            return clean
        raise ValueError(
            f"invalid --split {override!r}; expected train, select, or sealed_report"
        )
    low = str(preset_name or "").strip().lower()
    if any(tok in low for tok in ("holdout", "report", "sealed", "full_240")):
        return "sealed_report"
    if any(tok in low for tok in ("val", "select")):
        return "select"
    return "train"


def validate_report_record(
    payload: RunReport | Mapping[str, Any],
    *,
    path: str,
    seen_hashes: set[tuple[str, str, str]],
    allow_stub_speech: bool = False,
    gen0_hash: str | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Validates a single run JSON through strict ``RunReport`` parsing and all 6 gates."""
    try:
        report = parse_run_report(payload)
    except ValidationError as exc:
        err_msg = f"gate1_schema_validation: {exc.errors()[0]['msg']}"
        return (
            False,
            [err_msg],
            {
                "path": path,
                "env": "unknown",
                "command": "",
                "genome_id": "",
                "genome_hash": "",
                "opponent": "default",
                "provider": "",
                "split": "",
                "presets": 0,
                "win_rate": None,
                "mean_norm_u": None,
                "brier": None,
                "side_brier": None,
                "opponent_brier": None,
                "opponent_side_brier": None,
                "delta_ref": "vs default",
                "utility_delta_ci": None,
                "sign_flip_p": None,
                "mcnemar_p": None,
                "anti_cipher_passed": False,
                "speech_fallback_rate": 0.0,
                "tokens_per_deal": 0.0,
                "changed_slots": [],
                "errors": [err_msg],
            },
        )

    errors: list[str] = []
    if report.schema_version != REPORT_SCHEMA_VERSION:
        errors.append(
            f"gate1_schema_version: expected {REPORT_SCHEMA_VERSION}, got {report.schema_version!r}"
        )

    split = report.effective_split()
    if split != "sealed_report":
        errors.append(f"gate2_split: expected 'sealed_report', got {split!r}")

    env = report.effective_env()
    opp = report.effective_opponent_id()
    ghash = report.effective_genome_hash()
    if not ghash:
        errors.append("gate3_genome_hash: missing canonical 6-slot genome_hash")
    else:
        dedup_key = (env, opp, ghash)
        if dedup_key in seen_hashes:
            errors.append(
                f"gate3_duplicate_hash: duplicate genome_hash {ghash[:12]} for {env} vs {opp}"
            )
        seen_hashes.add(dedup_key)

    changed = report.effective_changed_slots_vs_gen0()
    effective_gen0_hash = gen0_hash or canonical_genome_hash(GEN0_GENOME)
    if not report.is_baseline_row():
        if effective_gen0_hash and ghash and ghash == effective_gen0_hash:
            errors.append("gate4_noop_diff: genome_hash equals gen0 baseline")
        elif not changed and report.command in {"evolve", "ablate"}:
            errors.append("gate4_noop_diff: missing non-empty changed_slots_vs_gen0")

    ac_ok = report.effective_anti_cipher_passed()
    if not ac_ok:
        errors.append("gate5_anti_cipher: anti_cipher.passed is not True")
    fb_rate = report.effective_speech_fallback_rate()
    provider = report.effective_provider()
    is_stub = provider.lower() == "stub"
    if not (allow_stub_speech and is_stub) and fb_rate > MAX_SPEECH_FALLBACK_RATE:
        errors.append(
            f"gate5_speech_fallback: {fb_rate:.4f} > {MAX_SPEECH_FALLBACK_RATE:.2f}"
        )

    ci, sf_p, mc_p = report.paired_ci_and_p()
    if ci is None or len(ci) != 3:
        errors.append("gate6_paired_ci: missing 3-element utility_delta_ci")
    if sf_p is None and mc_p is None:
        errors.append("gate6_pvalue: missing sign_flip_p and mcnemar_p")

    cand = report.effective_candidate_metrics()
    opp_agg = report.effective_opponent_metrics()
    row = {
        "path": path,
        "env": env,
        "command": report.command,
        "genome_id": report.effective_genome_id(),
        "genome_hash": ghash[:12] if ghash else "",
        "opponent": opp,
        "provider": provider,
        "split": split,
        "presets": report.effective_presets(),
        "win_rate": float(cand.win_rate) if cand is not None else None,
        "mean_norm_u": (
            float(cand.mean_normalized_utility) if cand is not None else None
        ),
        "brier": cand.brier_score if cand is not None else None,
        "side_brier": cand.side_brier_score if cand is not None else None,
        "opponent_brier": opp_agg.brier_score if opp_agg is not None else None,
        "opponent_side_brier": (
            opp_agg.side_brier_score if opp_agg is not None else None
        ),
        "delta_ref": report.delta_reference(),
        "utility_delta_ci": ci,
        "sign_flip_p": sf_p,
        "mcnemar_p": mc_p,
        "anti_cipher_passed": ac_ok,
        "speech_fallback_rate": round(fb_rate, 4),
        "tokens_per_deal": report.effective_tokens_per_deal(),
        "changed_slots": changed,
        "errors": errors,
    }
    return (not errors, errors, row)


def render_markdown_table(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "| Env | Genome | Hash | Opp | Provider | Split | U_norm | Delta Ref | Delta [95% CI] | p (SF / McN) | Anti-Cipher | Fallback |",
        "| --- | --- | --- | --- | --- | --- | ---: | --- | --- | --- | :---: | ---: |",
    ]
    for r in rows:
        u_str = f"{r['mean_norm_u']:.3f}" if r.get("mean_norm_u") is not None else "—"
        d_ref = str(r.get("delta_ref") or f"vs {r.get('opponent', 'opp')}")
        ci = r.get("utility_delta_ci")
        if ci and len(ci) == 3:
            ci_str = f"{ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}]"
        else:
            ci_str = "—"
        sf_s = f"{r['sign_flip_p']:.4f}" if r.get("sign_flip_p") is not None else "—"
        mc_s = f"{r['mcnemar_p']:.4f}" if r.get("mcnemar_p") is not None else "—"
        ac_s = "PASS" if r.get("anti_cipher_passed") else "FAIL"
        lines.append(
            f"| {r['env']} | `{r['genome_id']}` | `{r['genome_hash']}` | `{r['opponent']}` "
            f"| `{r['provider']}` | `{r['split']}` | {u_str} | `{d_ref}` | {ci_str} | {sf_s} / {mc_s} "
            f"| {ac_s} | {r['speech_fallback_rate']:.3f} |"
        )
    return "\n".join(lines) + "\n"


_NON_RUN_SUMMARY_FILENAMES = frozenset(
    {
        "report.json",
        "champion.json",
        "best_response.json",
    }
)


def build_report(
    input_paths: Sequence[str | Path],
    *,
    output_md: str | Path | None = None,
    output_json: str | Path | None = None,
    allow_stub_speech: bool = False,
    strict: bool = True,
) -> dict[str, Any]:
    """Validates input run JSONs into typed ``RunReport`` models and emits a Markdown table."""
    out_json_resolved = (
        Path(output_json).resolve() if output_json is not None else None
    )
    files: list[tuple[Path, bool]] = []
    for raw in input_paths:
        p = Path(raw)
        if p.is_dir():
            for cand in sorted(p.glob("*.json")):
                if cand.name in _NON_RUN_SUMMARY_FILENAMES:
                    continue
                if out_json_resolved is not None and cand.resolve() == out_json_resolved:
                    continue
                files.append((cand, True))
        elif p.is_file():
            files.append((p, False))
        else:
            raise FileNotFoundError(f"report input not found: {p}")

    entries: list[tuple[Path, RunReport | dict[str, Any]]] = []
    gen0_hashes: dict[str, str] = {}
    for fpath, from_dir in files:
        data = json.loads(fpath.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        if from_dir and "command" not in data:
            continue
        try:
            parsed: RunReport | dict[str, Any] = parse_run_report(data)
        except ValidationError:
            parsed = data
        entries.append((fpath, parsed))
        if isinstance(parsed, _BaseRunReport) and parsed.is_baseline_row():
            gh = parsed.effective_genome_hash()
            if gh:
                gen0_hashes[parsed.effective_env()] = gh

    seen_hashes: set[tuple[str, str, str]] = set()
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for fpath, item in entries:
        env = (
            item.effective_env()
            if isinstance(item, _BaseRunReport)
            else str(item.get("env") or "")
        )
        ok, errs, row = validate_report_record(
            item,
            path=str(fpath),
            seen_hashes=seen_hashes,
            allow_stub_speech=allow_stub_speech,
            gen0_hash=gen0_hashes.get(env),
        )
        if ok:
            accepted.append(row)
        else:
            rejected.append({"path": str(fpath), "errors": errs, "row": row})

    markdown = render_markdown_table(accepted)
    if output_md is not None:
        out_p = Path(output_md)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(markdown, encoding="utf-8")

    summary: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "accepted": accepted,
        "rejected": rejected,
        "markdown": markdown,
    }
    if output_json is not None:
        out_j = Path(output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
    if strict and rejected:
        raise ValueError(
            f"build-report rejected {len(rejected)} file(s): "
            + "; ".join(f"{r['path']}={r['errors']}" for r in rejected[:3])
        )
    return summary


__all__ = [
    "AblationReport",
    "AggregateMetricsPayload",
    "AntiCipherSummaryPayload",
    "ChampionSummaryPayload",
    "CrossplayReport",
    "EvolutionReport",
    "ExploitabilityReport",
    "MAX_SPEECH_FALLBACK_RATE",
    "NashConvReport",
    "PSROReport",
    "REPORT_SCHEMA_VERSION",
    "RunReport",
    "SealedComparisonPayload",
    "build_report",
    "infer_split_provenance",
    "parse_run_report",
    "render_markdown_table",
    "validate_report_record",
]
