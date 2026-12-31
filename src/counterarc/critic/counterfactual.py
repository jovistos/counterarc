"""Zero-rollout hindsight omniscient counterfactual regret attribution.

Scores planner candidates under typed :class:`~counterarc.core.epistemic_ir.HindsightTarget`
or omniscient entity-label ground truth and attributes positive regret to the
responsible :class:`~counterarc.core.genome.SlotRole`.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any

from counterarc.core.channels import SeatOutcome
from counterarc.core.epistemic_ir import HindsightTarget
from counterarc.core.genome import ReflectiveCase, SlotRole


def _case_id(*parts: Any) -> str:
    digest = hashlib.sha1("|".join(str(part) for part in parts).encode()).hexdigest()
    return f"case_{digest[:12]}"


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _lost(outcome: SeatOutcome | None) -> bool:
    if outcome is None:
        return False
    if int(outcome.losses) > 0:
        return True
    return (
        int(outcome.wins) == 0
        and int(outcome.draws) == 0
        and float(outcome.normalized_utility) < 0.5
    )


def entity_label_matches(
    raw_truth: Any,
    target_labels: set[str],
) -> bool:
    if isinstance(raw_truth, str):
        return raw_truth in target_labels
    if isinstance(raw_truth, (list, tuple, set, frozenset)):
        return any(str(lbl) in target_labels for lbl in raw_truth)
    return False


def score_belief_eval_specs(
    eval_specs: Sequence[Mapping[str, Any]],
    ground_truth_labels: Mapping[str, Any],
) -> float | None:
    """Evaluates domain-general subset/signaling specs under omniscient ``w*``."""
    total = 0.0
    matched = False
    for spec in eval_specs:
        if not isinstance(spec, Mapping):
            continue
        kind = str(spec.get("kind", ""))
        entities = [str(e) for e in (spec.get("entities") or ())]
        target_labels = {str(lbl) for lbl in (spec.get("target_labels") or ())}
        if not entities or not target_labels:
            continue
        if not any(e in ground_truth_labels for e in entities):
            continue
        true_count = sum(
            1
            for e in entities
            if e in ground_truth_labels
            and entity_label_matches(ground_truth_labels[e], target_labels)
        )
        matched = True
        if kind == "signaling_target":
            min_c = int(spec.get("min_count", 1))
            max_raw = spec.get("max_count")
            max_c = len(entities) if max_raw is None else int(max_raw)
            if min_c <= true_count <= max_c:
                total += float(spec.get("scale", 0.0))
        elif kind == "subset_threshold":
            weight = float(spec.get("weight", 1.0))
            threshold = int(spec.get("threshold_count", 1))
            act_rate = max(0.0, min(1.0, float(spec.get("activation_rate", 1.0))))
            below_val = float(spec.get("below_threshold_value", 0.0))
            above_val = float(spec.get("above_threshold_value", 0.0))
            if true_count < threshold:
                p_act = 0.0
            else:
                survival = 0.0
                for k in range(threshold):
                    survival += (
                        math.comb(true_count, k)
                        * (act_rate**k)
                        * ((1.0 - act_rate) ** (true_count - k))
                    )
                p_act = max(0.0, min(1.0, 1.0 - survival))
            total += weight * ((1.0 - p_act) * below_val + p_act * above_val)
    return total if matched else None


def hindsight_score_candidate(
    summary: Mapping[str, Any],
    *,
    lost: bool,
    ground_truth_labels: Mapping[str, Any] | None,
    selected_action_id: str,
    step: int = 0,
    actor_id: str | None = None,
    hindsight_target: HindsightTarget | None = None,
) -> float:
    """Scores a planner candidate under typed ``HindsightTarget`` or omniscient labels."""
    action_id = str(summary.get("action_id", ""))
    cont = float(summary.get("continuation_value", 0.0))
    risk = float(summary.get("expected_risk", 0.0))
    total = float(summary.get("total_value", cont))
    features = summary.get("domain_features")

    # 1. Typed HindsightTarget takes precedence when supplied by the environment.
    if hindsight_target is not None:
        step_utilities = hindsight_target.true_action_utilities(
            int(step), actor_id=actor_id
        )
        if isinstance(step_utilities, Mapping) and action_id in step_utilities:
            return float(step_utilities[action_id])
        optimal_for_step = hindsight_target.optimal_action_id(
            int(step), actor_id=actor_id
        )
        if optimal_for_step is not None:
            return 1.0 if str(optimal_for_step) == action_id else 0.0

    # Merge HindsightTarget.entity_labels with ground_truth_labels for subset specs.
    merged_labels: dict[str, Any] = {}
    if isinstance(ground_truth_labels, Mapping):
        merged_labels.update(ground_truth_labels)
    if hindsight_target is not None and hindsight_target.entity_labels:
        for ent, lbl in hindsight_target.entity_labels.items():
            merged_labels.setdefault(str(ent), lbl)

    if merged_labels:
        eval_specs = summary.get("belief_eval_specs")
        if isinstance(eval_specs, (list, tuple)) and eval_specs:
            truth_score = score_belief_eval_specs(eval_specs, merged_labels)
            if truth_score is not None:
                return float(truth_score)
        if isinstance(features, Mapping):
            target_entity = features.get("target_entity") or features.get("target_id")
            target_lbl = features.get("target_label")
            if (
                target_entity is not None
                and target_lbl is not None
                and str(target_entity) in merged_labels
            ):
                if entity_label_matches(
                    merged_labels[str(target_entity)], {str(target_lbl)}
                ):
                    return total + 1.0

    # Zero-rollout structural hindsight fallback: on a loss, penalize the
    # chosen high-risk branch relative to safer high-continuation options.
    if lost and action_id == selected_action_id:
        return cont - 1.5 * max(0.0, risk) - 0.15
    return cont - 0.5 * max(0.0, risk)


def hindsight_best_action(
    summaries: Sequence[Mapping[str, Any]],
    *,
    lost: bool,
    ground_truth_labels: Mapping[str, Any] | None,
    selected_action_id: str,
    step: int = 0,
    actor_id: str | None = None,
    hindsight_target: HindsightTarget | None = None,
) -> tuple[str, float, float]:
    """Returns ``(best_action_id, best_score, chosen_score)`` across candidates."""
    if not summaries:
        return "", 0.0, 0.0
    scored = [
        (
            str(s.get("action_id", "")),
            hindsight_score_candidate(
                s,
                lost=lost,
                ground_truth_labels=ground_truth_labels,
                selected_action_id=selected_action_id,
                step=step,
                actor_id=actor_id,
                hindsight_target=hindsight_target,
            ),
        )
        for s in summaries
    ]
    best_id, best_score = max(scored, key=lambda pair: pair[1])
    chosen_score = next(
        (score for aid, score in scored if aid == selected_action_id), 0.0
    )
    return best_id, float(best_score), float(chosen_score)


def hindsight_counterfactual_cases(
    trace: Any,
    *,
    outcome: SeatOutcome | None,
    ground_truth_labels: Mapping[str, Any] | None = None,
    hindsight_target: HindsightTarget | None = None,
) -> list[ReflectiveCase]:
    """Emits zero-rollout, role-targeted counterfactual regret cases."""
    cases: list[ReflectiveCase] = []
    lost = _lost(outcome)
    cal_by_step = {
        int(point.step): float(point.brier_error)
        for point in trace.calibration_points
    }
    for turn in trace.planner_turns:
        summaries = tuple(
            item
            for item in (turn.candidate_summaries or ())
            if isinstance(item, Mapping)
        )
        if len(summaries) < 2:
            continue
        selected_id = str(turn.selected_action_id or "")
        surviving = {str(x) for x in turn.surviving_ids}
        dominated = {str(x) for x in turn.dominated_ids}
        catastrophic = {str(x) for x in turn.catastrophic_ids}

        focal_best = max(
            summaries,
            key=lambda s: float(s.get("effective_priority", s.get("total_value", 0.0))),
        )
        best_id, best_h, chosen_h = hindsight_best_action(
            summaries,
            lost=lost,
            ground_truth_labels=ground_truth_labels,
            selected_action_id=selected_id,
            step=int(turn.step),
            actor_id=str(trace.seat_id),
            hindsight_target=hindsight_target,
        )
        focal_best_id = str(focal_best.get("action_id", ""))
        if not best_id or best_id == selected_id:
            continue
        regret = float(best_h - chosen_h)
        if regret <= 1e-4:
            continue
        severity = _clamp(max(0.45, min(0.95, 0.40 + 0.45 * regret)))
        brier_at_step = cal_by_step.get(int(turn.step), 0.0)
        used_llm = bool(turn.used_llm)

        # 1. Prompt Selection Regret -> STRATEGIC_PLAYBOOK
        if used_llm and best_id in surviving and selected_id in surviving:
            cases.append(
                ReflectiveCase(
                    case_id=_case_id("hs-select", turn.step, turn.stage_id, best_id),
                    target_role=SlotRole.STRATEGIC_PLAYBOOK,
                    category="hindsight_selection_regret",
                    summary=(
                        f"Selection regret at step {turn.step}: {best_id!r} was on the "
                        f"frontier alongside chosen {selected_id!r} (regret={regret:.3f})."
                    ),
                    step=int(turn.step),
                    severity=severity,
                    evidence=(
                        f"chosen={selected_id}",
                        f"hindsight_best={best_id}",
                    ),
                    metrics={"hindsight_regret": regret},
                )
            )
        # 2. Shield Regret -> FRONTIER_POLICY
        elif best_id in catastrophic or best_id in dominated:
            cases.append(
                ReflectiveCase(
                    case_id=_case_id("hs-shield", turn.step, turn.stage_id, best_id),
                    target_role=SlotRole.FRONTIER_POLICY,
                    category="hindsight_shield_regret",
                    summary=(
                        f"Shield regret at step {turn.step}: higher-value action {best_id!r} "
                        f"was pruned (catastrophic={best_id in catastrophic}, "
                        f"dominated={best_id in dominated}, regret={regret:.3f})."
                    ),
                    step=int(turn.step),
                    severity=severity,
                    evidence=(
                        f"chosen={selected_id}",
                        f"pruned_best={best_id}",
                    ),
                    metrics={"hindsight_regret": regret},
                )
            )
        # 3. Belief Regret -> BELIEF_MODULATOR
        elif focal_best_id != best_id and brier_at_step >= 0.15:
            cases.append(
                ReflectiveCase(
                    case_id=_case_id("hs-belief", turn.step, turn.stage_id, best_id),
                    target_role=SlotRole.BELIEF_MODULATOR,
                    category="hindsight_belief_regret",
                    summary=(
                        f"Belief regret at step {turn.step}: focal best {focal_best_id!r} "
                        f"diverged from hindsight best {best_id!r} under brier={brier_at_step:.3f} "
                        f"(regret={regret:.3f})."
                    ),
                    step=int(turn.step),
                    severity=severity,
                    evidence=(
                        f"focal_best={focal_best_id}",
                        f"hindsight_best={best_id}",
                    ),
                    metrics={"hindsight_regret": regret, "brier_error": brier_at_step},
                )
            )
        # 4. Valuation Regret -> LEAF_EVALUATOR
        else:
            cases.append(
                ReflectiveCase(
                    case_id=_case_id("hs-value", turn.step, turn.stage_id, best_id),
                    target_role=SlotRole.LEAF_EVALUATOR,
                    category="hindsight_valuation_regret",
                    summary=(
                        f"Valuation regret at step {turn.step}: action {best_id!r} "
                        f"outscored chosen {selected_id!r} in hindsight (regret={regret:.3f})."
                    ),
                    step=int(turn.step),
                    severity=severity,
                    evidence=(
                        f"chosen={selected_id}",
                        f"hindsight_best={best_id}",
                    ),
                    metrics={"hindsight_regret": regret},
                )
            )
    return cases


__all__ = [
    "entity_label_matches",
    "hindsight_best_action",
    "hindsight_counterfactual_cases",
    "hindsight_score_candidate",
    "score_belief_eval_specs",
]
