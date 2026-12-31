"""Zero-LLM offline trace-replay evaluator (OPE) with 1:1 online math parity.

Delegates:
* Belief replay to :func:`counterarc.core.bayesian.label_space_tempered_update`
  and :func:`counterarc.core.calibration.multiclass_brier_and_logloss` (fixing
  all 6 historical online-vs-offline belief drifts).
* Frontier replay to :func:`counterarc.core.pareto.credal_pareto_shield` (fixing
  all 4 historical online-vs-offline shield drifts).
* Slot resolution to :class:`~counterarc.core.genome.SlotRole` on the injected
  :class:`~counterarc.core.genome.GenomeSchema`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from counterarc.core.bayesian import label_space_tempered_update
from counterarc.core.calibration import multiclass_brier_and_logloss
from counterarc.core.epistemic_ir import ObservationEvent
from counterarc.core.genome import (
    GenomeSchema,
    HarnessGenome,
    SlotRole,
    SlotSpec,
    slot_references_key,
)
from counterarc.core.pareto import ShieldCandidate, credal_pareto_shield
from counterarc.core.sandbox import SandboxedSlotRunner, clamp, safe_float


class ReplayBeliefStep(BaseModel):
    """One captured observation + modulation payload paired with ground truth."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    actor_id: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)
    labels: tuple[str, ...] = ()
    label_likelihoods: dict[str, float] = Field(default_factory=dict)
    true_label: str = ""
    legal_action_count: int = 2
    step: int = 0
    prior_before: dict[str, float] = Field(default_factory=dict)
    public_prior_before: dict[str, float] = Field(default_factory=dict)
    public_label_likelihoods: dict[str, float] | None = None
    mixture_weights_before: tuple[float, float, float] = (
        1.0 / 3.0,
        1.0 / 3.0,
        1.0 / 3.0,
    )
    prior_weights: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    likelihood_floor: float | None = None
    label_world_counts: dict[str, int] | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_raw_record(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        raw = dict(data)
        raw_mw = raw.get("mixture_weights_before")
        mw: tuple[float, float, float] = (
            (float(raw_mw[0]), float(raw_mw[1]), float(raw_mw[2]))
            if isinstance(raw_mw, (list, tuple)) and len(raw_mw) == 3
            else (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
        )
        raw_pw = raw.get("prior_weights")
        pw: tuple[float, float, float] = (
            (float(raw_pw[0]), float(raw_pw[1]), float(raw_pw[2]))
            if isinstance(raw_pw, (list, tuple)) and len(raw_pw) == 3
            else (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
        )
        raw_pub_ll = raw.get("public_label_likelihoods")
        pub_ll = (
            {str(k): float(v) for k, v in raw_pub_ll.items()}
            if isinstance(raw_pub_ll, Mapping)
            else None
        )
        raw_floor = raw.get("likelihood_floor")
        raw_lac = raw.get("legal_action_count")
        lac = 2 if raw_lac is None else max(0, int(raw_lac))
        raw_lwc = raw.get("label_world_counts")
        lwc = (
            {str(k): max(0, int(v)) for k, v in raw_lwc.items()}
            if isinstance(raw_lwc, Mapping)
            else None
        )
        return {
            "actor_id": str(raw.get("actor_id", "")),
            "payload": dict(raw.get("payload", {})),
            "labels": tuple(str(x) for x in raw.get("labels", ())),
            "label_likelihoods": {
                str(k): float(v)
                for k, v in dict(raw.get("label_likelihoods", {})).items()
            },
            "true_label": str(raw.get("true_label", "")),
            "legal_action_count": lac,
            "step": int(raw.get("step", 0)),
            "prior_before": {
                str(k): float(v)
                for k, v in dict(raw.get("prior_before", {})).items()
            },
            "public_prior_before": {
                str(k): float(v)
                for k, v in dict(raw.get("public_prior_before", {})).items()
            },
            "public_label_likelihoods": pub_ll,
            "mixture_weights_before": mw,
            "prior_weights": pw,
            "likelihood_floor": None if raw_floor is None else float(raw_floor),
            "label_world_counts": lwc,
        }


class ReplayLeafRecord(BaseModel):
    """One captured leaf-evaluation payload paired with realized utility."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    payload: dict[str, Any] = Field(default_factory=dict)
    realized_utility: float = 0.5
    group_id: str = ""

    @model_validator(mode="before")
    @classmethod
    def _coerce_raw(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        return {
            "payload": dict(data.get("payload", {})),
            "realized_utility": float(data.get("realized_utility", 0.5)),
            "group_id": str(data.get("group_id", "")),
        }


class ReplayFrontierRecord(BaseModel):
    """One captured frontier-policy turn paired with the best realized action."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    payload: dict[str, Any] = Field(default_factory=dict)
    chosen_action_id: str = ""
    best_action_id: str = ""
    realized_utility: float = 0.5

    @model_validator(mode="before")
    @classmethod
    def _coerce_raw(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        return {
            "payload": dict(data.get("payload", {})),
            "chosen_action_id": str(data.get("chosen_action_id", "")),
            "best_action_id": str(data.get("best_action_id", "")),
            "realized_utility": float(data.get("realized_utility", 0.5)),
        }


class ReplayEpisode(BaseModel):
    """Optional full ObservationEvent sequence for external tracker injection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    episode_id: str
    events: tuple[ObservationEvent, ...] = ()
    ground_truth_labels: dict[str, str] = Field(default_factory=dict)
    realized_utility: float = 0.5


class OfflineOPEScore(BaseModel):
    """Multi-objective offline evaluation summary for a candidate genome."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    genome_id: str
    brier_score: float = 0.0
    log_loss: float = 0.0
    calibration_utility: float = 1.0
    q_ranking_score: float = 0.5
    catastrophic_prune_penalty: float = 0.0
    combined_score: float = 0.5
    belief_steps_replayed: int = 0
    leaf_records_replayed: int = 0
    frontier_records_replayed: int = 0
    valid: bool = True
    error: str = ""

    def objectives(self) -> dict[str, float]:
        return {
            "calibration_utility": float(self.calibration_utility),
            "q_ranking_score": float(self.q_ranking_score),
            "safety_no_prune": float(1.0 - self.catastrophic_prune_penalty),
        }


def _concordance(predictions: Sequence[float], targets: Sequence[float]) -> float:
    """Pairwise ranking concordance in ``[0, 1]`` (0.5 when no informative pairs)."""
    n = min(len(predictions), len(targets))
    if n < 2:
        return 0.5
    correct = 0.0
    total = 0.0
    for i in range(n):
        ti = float(targets[i])
        pi = float(predictions[i])
        for j in range(i + 1, n):
            tj = float(targets[j])
            if abs(ti - tj) <= 1e-9:
                continue
            pj = float(predictions[j])
            total += 1.0
            if (ti > tj and pi > pj) or (ti < tj and pi < pj):
                correct += 1.0
            elif abs(pi - pj) <= 1e-9:
                correct += 0.5
    return correct / total if total > 0.0 else 0.5


def _normalize_record_payload(
    raw: Mapping[str, Any], spec: SlotSpec
) -> dict[str, Any]:
    entry = dict(raw)
    inner = entry.get("payload")
    if isinstance(inner, Mapping):
        entry["payload"] = spec.normalize_payload(inner)
    return entry


def _replay_belief_step(
    runner: SandboxedSlotRunner,
    step: ReplayBeliefStep,
    *,
    slot_name: str,
    entrypoint: str,
    slot_spec: SlotSpec | None = None,
    likelihood_floor: float = 1e-3,
) -> tuple[float, float] | None:
    """Exact 1-step Bayesian replay matching ``HeterogeneousBeliefTracker`` + ``CalibrationEvaluator``."""
    labels = step.labels
    if not labels or not step.true_label or step.true_label not in labels:
        return None
    step_payload = (
        slot_spec.normalize_payload(step.payload)
        if slot_spec is not None
        else dict(step.payload)
    )
    raw = runner.call(slot_name, entrypoint, step_payload)
    mapping = dict(raw) if isinstance(raw, Mapping) else {}
    sharpness = clamp(safe_float(mapping.get("evidence_sharpness", 1.0), 1.0), 0.0, 4.0)
    strategic_bias = clamp(safe_float(mapping.get("strategic_bias", 1.0), 1.0), 0.25, 4.0)
    noise_blend = clamp(safe_float(mapping.get("noise_blend", 0.0), 0.0), 0.0, 0.95)
    mixture_decay = clamp(safe_float(mapping.get("mixture_decay", 0.0), 0.0), 0.0, 0.50)
    raw_mults = mapping.get("label_multipliers")
    mults: dict[str, float] | None = None
    if isinstance(raw_mults, Mapping):
        mults = {
            str(lbl): clamp(safe_float(val, 1.0), 0.10, 10.0)
            for lbl, val in raw_mults.items()
            if isinstance(lbl, str)
        }

    n = len(labels)
    default_p = 1.0 / float(n)
    # Preserve exact 0.0-prior eliminated labels (never resurrect with 1e-6).
    prior = np.asarray(
        [
            max(0.0, safe_float(step.prior_before.get(lbl, default_p), default_p))
            for lbl in labels
        ],
        dtype=float,
    )
    if float(prior.sum()) <= 0.0:
        prior = np.full(n, default_p, dtype=float)
    public_prior: np.ndarray | None = None
    if step.public_prior_before:
        pub_arr = np.asarray(
            [
                max(
                    0.0,
                    safe_float(step.public_prior_before.get(lbl, default_p), default_p),
                )
                for lbl in labels
            ],
            dtype=float,
        )
        if float(pub_arr.sum()) > 0.0:
            public_prior = pub_arr

    floor = (
        float(step.likelihood_floor)
        if step.likelihood_floor is not None
        else float(likelihood_floor)
    )
    posterior, _new_weights = label_space_tempered_update(
        prior,
        labels,
        step.label_likelihoods,
        legal_action_count=step.legal_action_count,
        mixture_weights=step.mixture_weights_before,
        prior_weights=step.prior_weights,
        evidence_sharpness=sharpness,
        strategic_bias=strategic_bias,
        noise_blend=noise_blend,
        mixture_decay=mixture_decay,
        label_multipliers=mults,
        label_world_counts=step.label_world_counts,
        public_prior=public_prior,
        public_label_likelihoods=step.public_label_likelihoods,
        likelihood_floor=floor,
    )
    probs = {label: float(posterior[idx]) for idx, label in enumerate(labels)}
    brier, log_loss, _samples = multiclass_brier_and_logloss(probs, step.true_label)
    return brier, log_loss


class OfflineTraceEvaluator:
    """Fast offline evaluator over harvested trace-replay payloads."""

    def __init__(
        self,
        *,
        schema: GenomeSchema,
        belief_steps: Sequence[ReplayBeliefStep] = (),
        leaf_records: Sequence[ReplayLeafRecord] = (),
        frontier_records: Sequence[ReplayFrontierRecord] = (),
        episodes: Sequence[ReplayEpisode] = (),
        tracker_replay_fn: (
            Callable[[HarnessGenome, Sequence[ReplayEpisode]], tuple[float, float]] | None
        ) = None,
        likelihood_floor: float = 1e-3,
        voi_weight: float = 0.04,
    ) -> None:
        self.schema = schema
        self.belief_steps = tuple(belief_steps)
        self.leaf_records = tuple(leaf_records)
        self.frontier_records = tuple(frontier_records)
        self.episodes = tuple(episodes)
        self.tracker_replay_fn = tracker_replay_fn
        self.likelihood_floor = float(likelihood_floor)
        self.voi_weight = float(voi_weight)

    def _slot_spec(self, role: SlotRole) -> tuple[str, str]:
        spec = self.schema.slot_for_role(role)
        if spec is None or not spec.entrypoint:
            raise KeyError(f"GenomeSchema has no Python slot for role {role!r}")
        return spec.name, spec.entrypoint

    @classmethod
    def from_payload_bank(
        cls,
        payload_bank: Mapping[str, Sequence[Mapping[str, Any]]],
        *,
        schema: GenomeSchema,
    ) -> OfflineTraceEvaluator:
        """Builds an evaluator directly from ``TraceArchive.read_payload_bank()``."""
        belief_spec = schema.slot_for_role(SlotRole.BELIEF_MODULATOR)
        leaf_spec = schema.slot_for_role(SlotRole.LEAF_EVALUATOR)
        frontier_spec = schema.slot_for_role(SlotRole.FRONTIER_POLICY)

        belief_steps: list[ReplayBeliefStep] = []
        if belief_spec is not None:
            for raw in payload_bank.get(belief_spec.name, ()):
                if isinstance(raw, Mapping) and raw.get("true_label") and raw.get("labels"):
                    belief_steps.append(
                        ReplayBeliefStep.model_validate(
                            _normalize_record_payload(raw, belief_spec)
                        )
                    )

        leaf_records: list[ReplayLeafRecord] = []
        if leaf_spec is not None:
            for raw in payload_bank.get(leaf_spec.name, ()):
                if isinstance(raw, Mapping) and "payload" in raw:
                    leaf_records.append(
                        ReplayLeafRecord.model_validate(
                            _normalize_record_payload(raw, leaf_spec)
                        )
                    )

        frontier_records: list[ReplayFrontierRecord] = []
        if frontier_spec is not None:
            for raw in payload_bank.get(frontier_spec.name, ()):
                if isinstance(raw, Mapping) and "payload" in raw:
                    frontier_records.append(
                        ReplayFrontierRecord.model_validate(
                            _normalize_record_payload(raw, frontier_spec)
                        )
                    )

        return cls(
            schema=schema,
            belief_steps=belief_steps,
            leaf_records=leaf_records,
            frontier_records=frontier_records,
        )

    def active_slots(self) -> tuple[str, ...]:
        """Returns only Python slots with active OPE replay records."""
        active: list[str] = []
        belief_spec = self.schema.slot_for_role(SlotRole.BELIEF_MODULATOR)
        leaf_spec = self.schema.slot_for_role(SlotRole.LEAF_EVALUATOR)
        frontier_spec = self.schema.slot_for_role(SlotRole.FRONTIER_POLICY)
        if belief_spec is not None and (
            self.belief_steps or (self.tracker_replay_fn is not None and self.episodes)
        ):
            active.append(belief_spec.name)
        if leaf_spec is not None and len(self.leaf_records) >= 2:
            active.append(leaf_spec.name)
        if frontier_spec is not None and self.frontier_records:
            active.append(frontier_spec.name)
        return tuple(active)

    def _replay_frontier_record(
        self,
        runner: SandboxedSlotRunner,
        frec: ReplayFrontierRecord,
        *,
        slot_name: str,
        entrypoint: str,
    ) -> tuple[float, float]:
        """Replays credal dominance via ``core.pareto.credal_pareto_shield`` (1:1 parity)."""
        frontier_spec = self.schema.slot(slot_name)
        normalized_payload = frontier_spec.normalize_payload(frec.payload)
        raw_actions = normalized_payload.get("actions")
        actions = [
            dict(a)
            for a in (raw_actions or ())
            if isinstance(a, Mapping) and a.get("action_id") is not None
        ]
        eligible_actions = [
            act for act in actions if not bool(act.get("catastrophic", False))
        ] or actions
        slot_payload = dict(normalized_payload)
        if actions:
            slot_payload["actions"] = eligible_actions
        raw_cfg = runner.call(slot_name, entrypoint, slot_payload)
        if not isinstance(raw_cfg, Mapping):
            raise ValueError(f"{slot_name} must return a dict")

        focal_entropy = safe_float(normalized_payload.get("focal_entropy", 0.0), 0.0)
        frontier_src = runner.slots.get(slot_name, "")
        frontier_handles_voi = slot_references_key(frontier_src, "expected_info_gain")

        if actions:
            shield_candidates = [
                ShieldCandidate.from_payload_dict(act) for act in actions
            ]
            shield = credal_pareto_shield(
                shield_candidates,
                raw_policy=raw_cfg,
                focal_entropy=focal_entropy,
                voi_weight=self.voi_weight,
                frontier_handles_voi=frontier_handles_voi,
            )
            pruned_ids = set(shield.pruned_ids)
            priority_map = shield.priority_scores
        else:
            raw_vetoes = raw_cfg.get("soft_veto_ids")
            pruned_ids = (
                {str(x) for x in raw_vetoes}
                if isinstance(raw_vetoes, (list, tuple, set, frozenset))
                else set()
            )
            priority_map = {}

        if frec.best_action_id and frec.best_action_id in pruned_ids:
            penalty = 1.0
        elif (
            frec.chosen_action_id
            and frec.chosen_action_id in pruned_ids
            and frec.realized_utility >= 0.75
        ):
            penalty = 0.75
        else:
            penalty = 0.0

        ranking_score = 0.5
        if len(actions) >= 2 and priority_map:
            preds: list[float] = []
            targets: list[float] = []
            has_best = bool(frec.best_action_id)
            for act in actions:
                aid = str(act["action_id"])
                if aid not in priority_map:
                    continue
                preds.append(float(priority_map[aid]))
                if has_best:
                    targets.append(1.0 if aid == frec.best_action_id else 0.0)
                else:
                    cont = safe_float(act.get("continuation_value", 0.0), 0.0)
                    risk = safe_float(act.get("expected_risk", 0.0), 0.0)
                    base_proxy = cont - 0.5 * max(0.0, risk)
                    if aid == frec.chosen_action_id:
                        base_proxy += frec.realized_utility - 0.5
                    targets.append(base_proxy)
            if len(preds) >= 2:
                ranking_score = _concordance(preds, targets)
        return penalty, ranking_score

    def evaluate(self, genome: HarnessGenome) -> OfflineOPEScore:
        """Evaluates ``genome`` purely offline with zero LLM or env rollouts."""
        try:
            runner = SandboxedSlotRunner(
                genome.slots,
                expected_functions=self.schema.expected_functions(),
            )
        except Exception as exc:  # noqa: BLE001
            return OfflineOPEScore(
                genome_id=genome.genome_id,
                brier_score=1.0,
                log_loss=5.0,
                calibration_utility=0.0,
                q_ranking_score=0.0,
                catastrophic_prune_penalty=1.0,
                combined_score=0.0,
                valid=False,
                error=f"{type(exc).__name__}: {exc}",
            )

        brier_values: list[float] = []
        ll_values: list[float] = []
        if self.tracker_replay_fn is not None and self.episodes:
            try:
                brier, ll = self.tracker_replay_fn(genome, self.episodes)
                brier_values.append(float(brier))
                ll_values.append(float(ll))
            except Exception as exc:  # noqa: BLE001
                return OfflineOPEScore(
                    genome_id=genome.genome_id,
                    brier_score=1.0,
                    log_loss=5.0,
                    calibration_utility=0.0,
                    q_ranking_score=0.0,
                    catastrophic_prune_penalty=1.0,
                    combined_score=0.0,
                    valid=False,
                    error=f"tracker_replay: {type(exc).__name__}: {exc}",
                )

        if self.belief_steps:
            belief_slot, belief_fn = self._slot_spec(SlotRole.BELIEF_MODULATOR)
            belief_spec = self.schema.slot(belief_slot)
            for step in self.belief_steps:
                try:
                    pair = _replay_belief_step(
                        runner,
                        step,
                        slot_name=belief_slot,
                        entrypoint=belief_fn,
                        slot_spec=belief_spec,
                        likelihood_floor=self.likelihood_floor,
                    )
                except Exception as exc:  # noqa: BLE001
                    return OfflineOPEScore(
                        genome_id=genome.genome_id,
                        brier_score=1.0,
                        log_loss=5.0,
                        calibration_utility=0.0,
                        q_ranking_score=0.0,
                        catastrophic_prune_penalty=1.0,
                        combined_score=0.0,
                        valid=False,
                        error=f"{belief_slot}: {type(exc).__name__}: {exc}",
                    )
                if pair is not None:
                    brier_values.append(pair[0])
                    ll_values.append(pair[1])

        mean_brier = sum(brier_values) / len(brier_values) if brier_values else 0.0
        mean_ll = sum(ll_values) / len(ll_values) if ll_values else 0.0
        cal_utility = clamp(1.0 - mean_brier, 0.0, 1.0) if brier_values else 1.0

        leaf_preds: list[float] = []
        leaf_targets: list[float] = []
        if self.leaf_records:
            leaf_slot, leaf_fn = self._slot_spec(SlotRole.LEAF_EVALUATOR)
            leaf_spec = self.schema.slot(leaf_slot)
            for rec in self.leaf_records:
                try:
                    raw_val = runner.call(
                        leaf_slot, leaf_fn, leaf_spec.normalize_payload(rec.payload)
                    )
                    pred = safe_float(raw_val, 0.0)
                except Exception as exc:  # noqa: BLE001
                    return OfflineOPEScore(
                        genome_id=genome.genome_id,
                        brier_score=mean_brier,
                        log_loss=mean_ll,
                        calibration_utility=cal_utility,
                        q_ranking_score=0.0,
                        catastrophic_prune_penalty=1.0,
                        combined_score=0.0,
                        valid=False,
                        error=f"{leaf_slot}: {type(exc).__name__}: {exc}",
                    )
                leaf_preds.append(float(pred))
                leaf_targets.append(float(rec.realized_utility))
        q_ranking = (
            _concordance(leaf_preds, leaf_targets) if len(leaf_preds) >= 2 else 0.5
        )

        prune_penalties: list[float] = []
        frontier_rankings: list[float] = []
        if self.frontier_records:
            frontier_slot, frontier_fn = self._slot_spec(SlotRole.FRONTIER_POLICY)
            for frec in self.frontier_records:
                try:
                    penalty, f_rank = self._replay_frontier_record(
                        runner,
                        frec,
                        slot_name=frontier_slot,
                        entrypoint=frontier_fn,
                    )
                except Exception as exc:  # noqa: BLE001
                    return OfflineOPEScore(
                        genome_id=genome.genome_id,
                        brier_score=mean_brier,
                        log_loss=mean_ll,
                        calibration_utility=cal_utility,
                        q_ranking_score=q_ranking,
                        catastrophic_prune_penalty=1.0,
                        combined_score=0.0,
                        valid=False,
                        error=f"{frontier_slot}: {type(exc).__name__}: {exc}",
                    )
                prune_penalties.append(float(penalty))
                frontier_rankings.append(float(f_rank))
        mean_prune = (
            sum(prune_penalties) / len(prune_penalties) if prune_penalties else 0.0
        )
        mean_frontier_rank = (
            sum(frontier_rankings) / len(frontier_rankings)
            if frontier_rankings
            else 0.5
        )
        if prune_penalties and len(leaf_preds) >= 2:
            combined_q_ranking = 0.65 * q_ranking + 0.35 * mean_frontier_rank
        elif prune_penalties:
            combined_q_ranking = mean_frontier_rank
        else:
            combined_q_ranking = q_ranking

        weighted_sum = 0.0
        weight_total = 0.0
        if brier_values:
            weighted_sum += 0.45 * cal_utility
            weight_total += 0.45
        if len(leaf_preds) >= 2 or prune_penalties:
            weighted_sum += 0.30 * combined_q_ranking
            weight_total += 0.30
        if prune_penalties:
            weighted_sum += 0.25 * (1.0 - mean_prune)
            weight_total += 0.25
        combined = weighted_sum / weight_total if weight_total > 0.0 else 0.5

        return OfflineOPEScore(
            genome_id=genome.genome_id,
            brier_score=float(mean_brier),
            log_loss=float(mean_ll),
            calibration_utility=float(cal_utility),
            q_ranking_score=float(combined_q_ranking),
            catastrophic_prune_penalty=float(mean_prune),
            combined_score=float(combined),
            belief_steps_replayed=len(brier_values),
            leaf_records_replayed=len(leaf_preds),
            frontier_records_replayed=len(prune_penalties),
            valid=True,
        )


__all__ = [
    "OfflineOPEScore",
    "OfflineTraceEvaluator",
    "ReplayBeliefStep",
    "ReplayEpisode",
    "ReplayFrontierRecord",
    "ReplayLeafRecord",
]
