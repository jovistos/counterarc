"""Offline OPE payload harvester from live cognitive traces.

Harvests belief-modulation, leaf-evaluation, and frontier-policy replay records
from completed deals using real recorded entropies and hindsight counterfactual
scoring, without ever fabricating synthetic leaf records when ``leaf_payloads``
is empty.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from counterarc.core.genome import GenomeSchema, HarnessGenome, ReflectiveCase, SlotRole
from counterarc.critic.counterfactual import hindsight_best_action
from counterarc.league.runner import DealEvaluationResult, EvaluationSummary
from counterarc.optimizers.protocol import BatchEvalResult, ScenarioResult

from .package import EnvironmentPackage

if TYPE_CHECKING:
    from .evaluator import DealSummary


@dataclass(frozen=True, slots=True)
class HarvestedPayloads:
    """Immutable harvested OPE records and planner telemetry for one deal."""

    beliefs: tuple[dict[str, Any], ...] = ()
    leaves: tuple[dict[str, Any], ...] = ()
    frontiers: tuple[dict[str, Any], ...] = ()
    llm_invocations: int = 0
    frontier_sizes: tuple[int, ...] = ()


class PayloadHarvester:
    """Extracts typed offline-replay records from completed deal evaluations."""

    def __init__(
        self,
        schema: GenomeSchema,
        *,
        max_beliefs_per_deal: int = 128,
        max_leaves_per_deal: int = 128,
        max_frontiers_per_deal: int = 64,
        bank_cap_per_slot: int = 256,
    ) -> None:
        self.schema = schema
        self.max_beliefs_per_deal = max(1, int(max_beliefs_per_deal))
        self.max_leaves_per_deal = max(1, int(max_leaves_per_deal))
        self.max_frontiers_per_deal = max(1, int(max_frontiers_per_deal))
        self.bank_cap_per_slot = max(1, int(bank_cap_per_slot))

    def harvest_deal(self, deal: DealEvaluationResult) -> HarvestedPayloads:
        """Harvests belief, leaf, and frontier replay entries from one deal."""
        deal_utility = float(deal.candidate.mean_normalized_utility)
        beliefs: list[dict[str, Any]] = []
        leaves: list[dict[str, Any]] = []
        frontiers: list[dict[str, Any]] = []
        llm_invocations = 0
        frontier_sizes: list[int] = []

        belief_spec = (
            self.schema.slot_for_role(SlotRole.BELIEF_MODULATOR)
            if self.schema.has_role(SlotRole.BELIEF_MODULATOR)
            else None
        )
        leaf_spec = (
            self.schema.slot_for_role(SlotRole.LEAF_EVALUATOR)
            if self.schema.has_role(SlotRole.LEAF_EVALUATOR)
            else None
        )
        frontier_spec = (
            self.schema.slot_for_role(SlotRole.FRONTIER_POLICY)
            if self.schema.has_role(SlotRole.FRONTIER_POLICY)
            else None
        )

        for rot in deal.rotations:
            gt_labels = rot.record.ground_truth_labels or {}
            hindsight_target = rot.record.hindsight_target
            for seat in rot.candidate_seats:
                trace = rot.record.cognitive_traces.get(seat)
                if trace is None:
                    continue
                outcome = rot.record.seat_outcomes.get(seat)
                seat_lost = bool(
                    outcome is not None
                    and (
                        int(outcome.losses) > 0
                        or (
                            int(outcome.wins) == 0
                            and int(outcome.draws) == 0
                            and float(outcome.normalized_utility) < 0.5
                        )
                    )
                )
                for mod_rec in trace.modulation_records:
                    if len(beliefs) >= self.max_beliefs_per_deal:
                        break
                    if not isinstance(mod_rec, Mapping):
                        continue
                    actor_id = str(mod_rec.get("actor_id", ""))
                    labels = [str(x) for x in (mod_rec.get("labels") or ())]
                    raw_true = gt_labels.get(actor_id)
                    true_label = ""
                    if isinstance(raw_true, str) and raw_true in labels:
                        true_label = raw_true
                    elif isinstance(raw_true, (list, tuple, set, frozenset)):
                        matches = [
                            lbl for lbl in labels if lbl in {str(x) for x in raw_true}
                        ]
                        if len(matches) == 1:
                            true_label = matches[0]
                    if not true_label:
                        continue
                    entry = dict(mod_rec)
                    entry["true_label"] = true_label
                    if belief_spec is not None and isinstance(entry.get("payload"), Mapping):
                        entry["payload"] = belief_spec.normalize_payload(entry["payload"])
                    beliefs.append(entry)

                for turn in trace.planner_turns:
                    if turn.used_llm:
                        llm_invocations += 1
                    fsize = int(turn.frontier_size) or len(turn.surviving_ids)
                    frontier_sizes.append(fsize)

                    if len(frontiers) < self.max_frontiers_per_deal and turn.candidate_summaries:
                        raw_actions = [dict(raw_c) for raw_c in turn.candidate_summaries]
                        eligible_actions = [
                            act for act in raw_actions if not bool(act.get("catastrophic", False))
                        ] or raw_actions

                        best_id, _best_score, _chosen_score = hindsight_best_action(
                            turn.candidate_summaries,
                            lost=seat_lost,
                            ground_truth_labels=gt_labels or None,
                            selected_action_id=str(turn.selected_action_id),
                            step=int(turn.step),
                            actor_id=str(seat),
                            hindsight_target=hindsight_target,
                        )
                        if not best_id and deal_utility >= 0.5:
                            best_id = str(turn.selected_action_id)

                        frontier_payload: dict[str, Any] = {
                            "focal_id": str(seat),
                            "actions": eligible_actions,
                            "focal_entropy": float(turn.focal_entropy),
                            "public_entropy": float(turn.public_entropy),
                        }
                        if frontier_spec is not None:
                            frontier_payload = frontier_spec.normalize_payload(
                                frontier_payload
                            )

                        frontiers.append(
                            {
                                "payload": frontier_payload,
                                "chosen_action_id": str(turn.selected_action_id),
                                "best_action_id": str(best_id),
                                "realized_utility": deal_utility,
                            }
                        )

                    for lp in turn.leaf_payloads:
                        if len(leaves) >= self.max_leaves_per_deal:
                            break
                        if isinstance(lp, Mapping):
                            leaf_payload = (
                                leaf_spec.normalize_payload(lp)
                                if leaf_spec is not None
                                else dict(lp)
                            )
                            leaves.append(
                                {
                                    "payload": leaf_payload,
                                    "realized_utility": deal_utility,
                                    "group_id": str(deal.deal_id),
                                }
                            )

        return HarvestedPayloads(
            beliefs=tuple(beliefs),
            leaves=tuple(leaves),
            frontiers=tuple(frontiers),
            llm_invocations=llm_invocations,
            frontier_sizes=tuple(frontier_sizes),
        )

    def persist_to_archive(
        self,
        archive: Any,
        batches: Sequence[HarvestedPayloads],
    ) -> None:
        """Merges harvested payloads into ``archive`` keyed by role-resolved slot names."""
        all_beliefs: list[dict[str, Any]] = []
        all_leaves: list[dict[str, Any]] = []
        all_frontiers: list[dict[str, Any]] = []
        for batch in batches:
            all_beliefs.extend(batch.beliefs)
            all_leaves.extend(batch.leaves)
            all_frontiers.extend(batch.frontiers)
        if not (all_beliefs or all_leaves or all_frontiers):
            return

        belief_slot = (
            self.schema.slot_name_for_role(SlotRole.BELIEF_MODULATOR)
            if self.schema.has_role(SlotRole.BELIEF_MODULATOR)
            else ""
        )
        leaf_slot = (
            self.schema.slot_name_for_role(SlotRole.LEAF_EVALUATOR)
            if self.schema.has_role(SlotRole.LEAF_EVALUATOR)
            else ""
        )
        frontier_slot = (
            self.schema.slot_name_for_role(SlotRole.FRONTIER_POLICY)
            if self.schema.has_role(SlotRole.FRONTIER_POLICY)
            else ""
        )

        try:
            existing_bank = archive.read_payload_bank()
            if belief_slot and all_beliefs:
                existing = list(existing_bank.get(belief_slot, ()))
                existing_bank[belief_slot] = (existing + all_beliefs)[
                    -self.bank_cap_per_slot :
                ]
            if leaf_slot and all_leaves:
                existing = list(existing_bank.get(leaf_slot, ()))
                existing_bank[leaf_slot] = (existing + all_leaves)[
                    -self.bank_cap_per_slot :
                ]
            if frontier_slot and all_frontiers:
                existing = list(existing_bank.get(frontier_slot, ()))
                existing_bank[frontier_slot] = (existing + all_frontiers)[
                    -self.bank_cap_per_slot :
                ]
            archive.write_payload_bank(existing_bank)
        except OSError:
            pass

    def build_batch_eval_result(
        self,
        package: EnvironmentPackage,
        genome: HarnessGenome,
        deal_summaries: Sequence[DealSummary],
        summary: EvaluationSummary,
        compute_usage: Mapping[str, Any],
        *,
        archive: Any | None = None,
        cost_objective: bool = False,
    ) -> BatchEvalResult:
        """Aggregates DealSummary records into a BatchEvalResult and persists OPE bank."""
        scenarios: list[ScenarioResult] = []
        worlds: dict[str, Any] = {}
        grouped: dict[int, list[DealSummary]] = {}
        for item in deal_summaries:
            grouped.setdefault(int(item.deal.preset_index), []).append(item)

        for preset_index in sorted(grouped):
            group = grouped[preset_index]
            scores: list[float] = []
            objective_values: dict[str, list[float]] = {}
            cases: list[ReflectiveCase] = []
            deal_ids: list[str] = []
            opponent_ids: list[str] = []
            for item in group:
                deal = item.deal
                score, objectives = package.extract_objectives(deal)
                worlds.update(item.world_snapshots)
                scores.append(float(score))
                deal_ids.append(deal.deal_id)
                opponent_ids.append(str(deal.opponent_policy_id or "opponent"))
                cases.extend(item.critique_cases)
                for key, value in objectives.items():
                    objective_values.setdefault(str(key), []).append(float(value))
            mean_objectives = {
                key: sum(values) / len(values)
                for key, values in objective_values.items()
            }
            if cost_objective:
                mean_objectives["efficiency_neg_log_tokens"] = -math.log(
                    max(1.0, float(summary.tokens_per_deal))
                )
            scenarios.append(
                ScenarioResult(
                    scenario_id=f"deal_{preset_index:04d}",
                    score=sum(scores) / len(scores),
                    objectives=mean_objectives,
                    reflective_cases=tuple(cases),
                    metadata={
                        "deal_id": deal_ids[0] if len(deal_ids) == 1 else None,
                        "preset_index": int(preset_index),
                        "deal_ids": deal_ids,
                        "opponent_policy_ids": opponent_ids,
                    },
                )
            )

        deals = tuple(item.deal for item in deal_summaries)
        metrics_by_faction = {
            str(faction): aggregate.model_dump(mode="json")
            for faction, aggregate in summary.candidate_by_faction.items()
        }
        anti_cipher_passed = (
            all(
                bool(rot.anti_cipher.passed)
                for deal in deals
                for rot in deal.rotations
            )
            if deals
            else True
        )
        anti_cipher_violations = sorted(
            {
                str(violation)
                for deal in deals
                for rot in deal.rotations
                for violation in rot.anti_cipher.violations
            }
        )

        harvested_batches = tuple(item.harvested for item in deal_summaries)
        llm_invocations = sum(batch.llm_invocations for batch in harvested_batches)
        frontier_sizes = [
            size for batch in harvested_batches for size in batch.frontier_sizes
        ]
        planner_turns_total = len(frontier_sizes)
        llm_selector_rate = (
            llm_invocations / float(planner_turns_total)
            if planner_turns_total > 0
            else 0.0
        )
        mean_frontier_size = (
            sum(frontier_sizes) / float(planner_turns_total)
            if planner_turns_total > 0
            else 0.0
        )

        if archive is not None:
            self.persist_to_archive(archive, harvested_batches)

        return BatchEvalResult.from_scenarios(
            genome.genome_id,
            scenarios,
            metrics_by_faction=metrics_by_faction,
            worlds=worlds,
            metadata={
                "environment": package.name,
                "deals": len(deals),
                "topology": deals[0].topology.model_dump() if deals else {},
                "anti_cipher_passed": anti_cipher_passed,
                "anti_cipher_violations": anti_cipher_violations,
                "tokens_per_deal": round(float(summary.tokens_per_deal), 3),
                "wall_time_s_per_deal": round(float(summary.wall_time_s_per_deal), 6),
                "llm_selector_invocation_rate": round(llm_selector_rate, 6),
                "mean_frontier_size": round(mean_frontier_size, 4),
            },
            compute_usage=dict(compute_usage),
        )


__all__ = ["HarvestedPayloads", "PayloadHarvester"]
