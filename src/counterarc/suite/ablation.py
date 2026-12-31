"""Leave-one-out, add-one-in, and grouped .py-vs-.md Slot Shapley runner."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from counterarc.core.genome import GenomeSchema, HarnessGenome


class SlotAblationRunner:
    """Computes per-slot and grouped code-vs-prompt Shapley attributions."""

    def __init__(self, schema: GenomeSchema) -> None:
        self.schema = schema

    def _slot_kind(self, slot: str, champion: HarnessGenome, baseline: HarnessGenome) -> str:
        spec = self.schema.slots.get(slot)
        if spec is not None:
            return spec.kind
        kind = champion.slot_kinds.get(slot) or baseline.slot_kinds.get(slot)
        if kind in {"python", "markdown"}:
            return kind
        return "markdown"

    def run(
        self,
        champion: HarnessGenome,
        baseline: HarnessGenome,
        *,
        score_fn: Callable[[HarnessGenome], float],
        cache_hits_fn: Callable[[], int] = lambda: 0,
    ) -> dict[str, Any]:
        cache_hits_before = int(cache_hits_fn())
        all_slots = sorted(set(champion.slots) | set(baseline.slots))
        changed_slots = [
            slot
            for slot in all_slots
            if champion.slots.get(slot, "") != baseline.slots.get(slot, "")
        ]
        py_changed = [
            s for s in changed_slots if self._slot_kind(s, champion, baseline) == "python"
        ]
        md_changed = [
            s for s in changed_slots if self._slot_kind(s, champion, baseline) == "markdown"
        ]

        base_score = float(score_fn(baseline))
        champ_score = float(score_fn(champion))
        full_delta = champ_score - base_score

        leave_one_out: dict[str, float] = {}
        add_one_in: dict[str, float] = {}
        for slot in changed_slots:
            if slot in baseline.slots:
                loo_genome = champion.with_slots(
                    {slot: baseline.slots[slot]},
                    genome_id=f"{champion.genome_id}-loo-{slot}",
                )
                leave_one_out[slot] = round(champ_score - float(score_fn(loo_genome)), 6)
            if slot in champion.slots:
                aoi_genome = baseline.with_slots(
                    {slot: champion.slots[slot]},
                    genome_id=f"{baseline.genome_id}-aoi-{slot}",
                )
                add_one_in[slot] = round(float(score_fn(aoi_genome)) - base_score, 6)

        py_only_genome = (
            baseline.with_slots(
                {s: champion.slots[s] for s in py_changed if s in champion.slots},
                genome_id=f"{baseline.genome_id}-py-only",
            )
            if py_changed
            else baseline
        )
        md_only_genome = (
            baseline.with_slots(
                {s: champion.slots[s] for s in md_changed if s in champion.slots},
                genome_id=f"{baseline.genome_id}-md-only",
            )
            if md_changed
            else baseline
        )
        v_empty = base_score
        v_py = float(score_fn(py_only_genome))
        v_md = float(score_fn(md_only_genome))
        v_both = champ_score
        shapley_py = 0.5 * ((v_py - v_empty) + (v_both - v_md))
        shapley_md = 0.5 * ((v_md - v_empty) + (v_both - v_py))
        interaction = (v_both - v_py) - (v_md - v_empty)

        return {
            "baseline_genome_id": baseline.genome_id,
            "champion_genome_id": champion.genome_id,
            "changed_slots": changed_slots,
            "baseline_utility": round(base_score, 6),
            "champion_utility": round(champ_score, 6),
            "full_delta": round(full_delta, 6),
            "leave_one_out": leave_one_out,
            "add_one_in": add_one_in,
            "grouped_shapley": {
                "py_slots": round(shapley_py, 6),
                "md_slots": round(shapley_md, 6),
                "interaction": round(interaction, 6),
                "py_changed": py_changed,
                "md_changed": md_changed,
            },
            "deal_cache_hits": int(cache_hits_fn()) - cache_hits_before,
        }


__all__ = ["SlotAblationRunner"]
