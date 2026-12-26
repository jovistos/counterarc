"""Frontier action selection with a deterministic, domain-neutral fallback.

The selector renders POV timeline facts, calibrated posteriors, the symmetry
coordinator's rank/directive, and the ranked Pareto frontier, then asks the
language model for one legal action id.  If the model is unavailable or returns
an illegal id, the fallback is purely structural:

1. a non-catastrophic coordination action resolved from the typed
   quota/partition directive, else
2. ``TurnContext.preferred_action_id`` when it is on the undominated frontier,
3. the highest-priority undominated action.

No environment-specific action names appear here.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from counterarc.core.channels import StageSpec
from counterarc.core.epistemic_ir import ActionCandidate, CoordinationSpec
from counterarc.core.genome_schema import HarnessGenome
from counterarc.core.llm import LLMClient
from counterarc.core.ports import TurnContext
from counterarc.core.qbr import quantal_frontier_distribution

from .coordinator import CoordinationPlan, SymmetryCoordinator
from .memory import WorldMemoryAdapter, format_episodes
from .planner import PlannedAction, PlanningResult, SpeculativeSignalingPlanner


def _format_interval(point: float, lo: float, hi: float) -> str:
    p = float(point)
    low = float(lo)
    high = float(hi)
    if high - low > 1e-4:
        return f"{p:.3f} [{low:.3f}, {high:.3f}]"
    return f"{p:.3f}"


@dataclass(frozen=True)
class SelectionResult:
    """Chosen action plus the structural facts that produced it."""

    action_id: str
    planning: PlanningResult | None = None
    coordination_action: str | None = None
    fallback_used: bool = False
    used_llm: bool = False
    history_token: str = ""
    coordination_plan: CoordinationPlan | None = None
    allowed_action_ids: tuple[str, ...] = ()
    catastrophic_ids: tuple[str, ...] = ()
    dominated_ids: tuple[str, ...] = ()
    surviving_ids: tuple[str, ...] = ()
    private_plan: str = ""
    action_distribution: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.action_distribution and self.action_id:
            object.__setattr__(self, "action_distribution", {self.action_id: 1.0})
        else:
            object.__setattr__(
                self,
                "action_distribution",
                {str(k): float(v) for k, v in self.action_distribution.items()},
            )


class FrontierActionSelector:
    """LLM action choice with a deterministic frontier/coordination fallback."""

    def __init__(
        self,
        *,
        memory: WorldMemoryAdapter,
        focal_id: str,
        genome: HarnessGenome,
        client: LLMClient,
        planner: SpeculativeSignalingPlanner | None,
        coordinator: SymmetryCoordinator | None,
        use_llm_for_actions: bool = True,
        counters: dict[str, int] | None = None,
        slot_errors: list[str] | None = None,
        frontier_mix_tau: float = 0.0,
        mix_seed: int = 0,
    ) -> None:
        self.memory = memory
        self.focal_id = str(focal_id)
        self.genome = genome
        self.client = client
        self.planner = planner
        self.coordinator = coordinator
        self.use_llm_for_actions = bool(use_llm_for_actions)
        self.counters = counters if counters is not None else {}
        self.slot_errors = slot_errors if slot_errors is not None else []
        self.frontier_mix_tau = max(0.0, float(frontier_mix_tau))
        self.mix_seed = int(mix_seed)

    # -- Prompt context -------------------------------------------------
    def _timeline_text(self, step: int, limit: int = 64) -> str:
        try:
            episodes = self.memory.retrieve_pov_episodes(step, limit=limit)
        except (KeyError, ValueError):
            return "Recent canonarc timeline:\n- unavailable"
        return format_episodes(episodes, limit=limit, max_chars=320)

    def _posterior_text(self) -> str:
        if self.planner is None:
            return "ConstraintSpace posteriors: unavailable."
        tracker = self.planner.tracker
        lines = ["ConstraintSpace posteriors:"]
        entropies = tracker.entropies()
        for space_name in ("public", "focal"):
            marginals = tracker.posterior(space_name)
            lines.append(
                f"  {space_name} "
                f"(normalized entropy={float(entropies.get(space_name, 0.0)):.3f}):"
            )
            for entity in sorted(marginals):
                probabilities = marginals.get(entity, {})
                top = sorted(
                    probabilities.items(),
                    key=lambda item: (-float(item[1]), str(item[0])),
                )[:4]
                if top:
                    lines.append(
                        f"    - {entity}: "
                        + ", ".join(
                            f"{label}={float(probability):.3f}"
                            for label, probability in top
                        )
                    )
        return "\n".join(lines)

    def _coordination_text(
        self,
        plan: CoordinationPlan | None,
        coordination_action: str | None,
    ) -> str:
        lines = ["Symmetry coordination (public-history rotation):"]
        if plan is None:
            lines.append("- no eligible common-knowledge group")
        else:
            for member in plan.ranked_members:
                rank = plan.rank_of(member)
                marker = " <-- you" if member == self.focal_id else ""
                lines.append(f"- rank {rank}: {member}{marker}")
            if self.focal_id in plan.ranked_members:
                lines.append(
                    f"Your rotation rank: {plan.rank_of(self.focal_id)} "
                    f"(rotation index {plan.rotation_index})"
                )
        if coordination_action:
            lines.append(f"Designated coordinated action: {coordination_action}")
        return "\n".join(lines)

    def _planning_text(
        self, planning: PlanningResult, *, advisory: bool = False
    ) -> str:
        if advisory:
            pool = planning.all_candidates or planning.candidates
            ranked_all = sorted(
                pool,
                key=lambda plan: (-float(plan.effective_priority), str(plan.action_id)),
            )
            survivor_ids = {plan.action_id for plan in planning.candidates}
            selected: list[PlannedAction] = []
            seen: set[str] = set()
            for plan in ranked_all[:8]:
                selected.append(plan)
                seen.add(plan.action_id)
            for plan in ranked_all:
                if plan.action_id in survivor_ids and plan.action_id not in seen:
                    selected.append(plan)
                    seen.add(plan.action_id)
            lines = [
                "Advisory heuristic planner ranking "
                "(surface-prior guidance — all available action ids remain selectable "
                "when deeper semantic or multi-hop evidence overrides the surface prior):"
            ]
            for plan in selected:
                id_risk = plan.metadata.get("identification_risk")
                id_risk_str = (
                    f", id_risk={float(id_risk):.3f}"
                    if id_risk is not None
                    else ""
                )
                sig_str = _format_interval(
                    plan.unconditional_signal,
                    plan.unconditional_signal_lower,
                    plan.unconditional_signal_upper,
                )
                cont_str = _format_interval(
                    plan.continuation_value,
                    plan.continuation_lower,
                    plan.continuation_upper,
                )
                voi_str = (
                    f", vo_info={plan.expected_info_gain:.3f}"
                    if plan.expected_info_gain > 0.0
                    else ""
                )
                lines.append(
                    f"- {plan.action_id}: priority={plan.effective_priority:.3f}, "
                    f"total={plan.total_value:.3f}, "
                    f"exposure={plan.public_exposure:.3f}, "
                    f"signal={sig_str}, "
                    f"continuation={cont_str}, "
                    f"risk={plan.expected_risk:.3f}{id_risk_str}{voi_str}, "
                    f"terminal={plan.terminal_transition}"
                )
            return "\n".join(lines)
        ranked = sorted(
            planning.candidates,
            key=lambda plan: (-float(plan.effective_priority), str(plan.action_id)),
        )
        lines = ["Speculative signaling planner (ranked highest priority first):"]
        lines.append(
            "Undominated actions: "
            + (", ".join(plan.action_id for plan in ranked) or "(none)")
        )
        if planning.pruned_action_ids:
            lines.append(
                "Pruned dominated/catastrophic actions: "
                + ", ".join(planning.pruned_action_ids)
            )
        for plan in ranked:
            id_risk = plan.metadata.get("identification_risk")
            id_risk_str = (
                f", id_risk={float(id_risk):.3f}"
                if id_risk is not None
                else ""
            )
            sig_str = _format_interval(
                plan.unconditional_signal,
                plan.unconditional_signal_lower,
                plan.unconditional_signal_upper,
            )
            cont_str = _format_interval(
                plan.continuation_value,
                plan.continuation_lower,
                plan.continuation_upper,
            )
            voi_str = (
                f", vo_info={plan.expected_info_gain:.3f}"
                if plan.expected_info_gain > 0.0
                else ""
            )
            lines.append(
                f"- {plan.action_id}: priority={plan.effective_priority:.3f}, "
                f"total={plan.total_value:.3f}, "
                f"exposure={plan.public_exposure:.3f}, "
                f"signal={sig_str}, "
                f"continuation={cont_str}, "
                f"risk={plan.expected_risk:.3f}{id_risk_str}{voi_str}, "
                f"terminal={plan.terminal_transition}"
            )
        return "\n".join(lines)

    def _action_context_text(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        actor_stimulus: str = "",
    ) -> str:
        options = ", ".join(
            f"{candidate.action_id} ({candidate.label})" for candidate in legal_actions
        )
        stimulus = str(stage.stimulus or "").strip()
        actor_stim = str(actor_stimulus or "").strip()
        parts: list[str] = [f"Stage {stage.stage_id} ({stage.kind})."]
        if stimulus:
            parts.append(stimulus)
        if actor_stim:
            parts.append(actor_stim)
        parts.append(f"Available action ids: {options}.")
        parts.append(
            "Choose one action id. Use only the supplied actions and do not invent hidden facts."
        )
        return "\n".join(parts)

    def _action_prompt_context(
        self,
        *,
        planning: PlanningResult | None,
        coord_plan: CoordinationPlan | None,
        step: int,
        coordination_action: str | None,
        advisory: bool = False,
    ) -> str:
        parts = [self._timeline_text(step), self._posterior_text()]
        parts.append(self._coordination_text(coord_plan, coordination_action))
        if planning is not None:
            parts.append(self._planning_text(planning, advisory=advisory))
        parts.append("PLAYBOOK:\n" + str(self.genome.slots.get("strategic_playbook.md", "")))
        return "\n\n".join(parts)

    # -- LLM choice -----------------------------------------------------
    def _call_action_model(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        context_text: str,
        *,
        actor_stimulus: str = "",
    ) -> tuple[str | None, str]:
        if not self.use_llm_for_actions:
            return None, ""
        if bool(self.client.is_stub) and self.client.stub_responder is None:
            return None, ""
        prompt = (
            "\n\n".join(
                [
                    context_text,
                    self._action_context_text(
                        stage, legal_actions, actor_stimulus=actor_stimulus
                    ),
                ]
            )
            + '\nReturn strict JSON: {"private_plan": "<concise 1-2 sentence evidence/assignment check>", "action_id": "..."}.'
        )
        try:
            with self.client.stage("action"):
                raw_content, _usage = self.client.call_json_api(
                    prompt,
                    system_prompt=(
                        "You are choosing one legal action in a multi-agent game. "
                        "You may include a concise 'private_plan' string (never shown to other players) "
                        "to verify evidence and constraints before deciding. "
                        "Return only JSON with an action_id from the supplied list."
                    ),
                    temperature=0.0,
                )
        except Exception:  # noqa: BLE001 - action fallback must never crash a match
            return None, ""
        clean = re.sub(r"<think>.*?</think>", "", str(raw_content), flags=re.I | re.S)
        clean = re.sub(r"<think>.*", "", clean, flags=re.I | re.S).strip()
        payload: Any = None
        candidates = [clean]
        start = clean.find("{")
        end = clean.rfind("}")
        if start >= 0 and end > start:
            candidates.insert(0, clean[start : end + 1])
        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
            except (TypeError, ValueError):
                continue
            if isinstance(parsed, dict):
                payload = parsed
                break
        if not isinstance(payload, dict):
            return None, ""
        raw_plan = payload.get("private_plan")
        private_plan = raw_plan.strip() if isinstance(raw_plan, str) else ""
        for key in ("action_id", "action", "choice"):
            raw = payload.get(key)
            if isinstance(raw, str) and raw.strip():
                return raw.strip(), private_plan
        return None, private_plan

    # -- Coordination ---------------------------------------------------
    def _resolve_coordination(
        self,
        legal_actions: Sequence[ActionCandidate],
        *,
        history_token: str,
        catastrophic_ids: frozenset[str],
    ) -> tuple[str | None, CoordinationPlan | None]:
        if self.coordinator is None:
            return None, None
        by_id = {candidate.action_id: candidate for candidate in legal_actions}
        first_plan: CoordinationPlan | None = None
        for candidate in legal_actions:
            spec: CoordinationSpec | None = candidate.coordination
            if spec is None:
                continue
            eligible = (
                tuple(spec.eligible_actors)
                if spec.eligible_actors
                else self.coordinator.seat_ids or (self.focal_id,)
            )
            group = self.coordinator.coordination_group(eligible)
            if group is None:
                continue
            plan = self.coordinator.plan(
                group_members=group, history_token=history_token
            )
            if first_plan is None:
                first_plan = plan
            resolved = self.coordinator.resolve_action(
                spec,
                legal_action_ids=[item.action_id for item in legal_actions],
                history_token=history_token,
            )
            if resolved is None:
                continue
            target = by_id.get(resolved)
            if target is None or target.catastrophic or resolved in catastrophic_ids:
                continue
            return resolved, plan
        return None, first_plan

    # -- Main entry -----------------------------------------------------
    def select(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        context: TurnContext,
    ) -> SelectionResult:
        ids = [str(candidate.action_id) for candidate in legal_actions]
        step = int(context.step if context.step else stage.step)
        history_token = (
            self.coordinator.public_history_token() if self.coordinator is not None else ""
        )
        planning: PlanningResult | None = None
        if self.planner is not None:
            try:
                planning = self.planner.evaluate(
                    legal_actions,
                    step=step,
                    actor_id=self.focal_id,
                    legal_actions=ids,
                    history_token=history_token,
                )
            except Exception as exc:  # noqa: BLE001 - reasoning fallback must not crash a match
                self.counters["reasoning_fallbacks"] = (
                    self.counters.get("reasoning_fallbacks", 0) + 1
                )
                self.slot_errors.append(f"planner: {type(exc).__name__}: {exc}")
                planning = None
        catastrophic_ids = (
            frozenset(planning.catastrophic_action_ids)
            if planning is not None
            else frozenset(
                candidate.action_id for candidate in legal_actions if candidate.catastrophic
            )
        )
        coordination_action, coord_plan = self._resolve_coordination(
            legal_actions,
            history_token=history_token,
            catastrophic_ids=catastrophic_ids,
        )
        non_catastrophic = [
            candidate
            for candidate in legal_actions
            if not candidate.catastrophic and candidate.action_id not in catastrophic_ids
        ]
        is_advisory = any(
            candidate.frontier_enforcement == "advisory" for candidate in non_catastrophic
        )
        if coordination_action is not None:
            # Enforce the deterministic symmetry-coordination directive so the
            # action model cannot override a non-catastrophic quota/partition
            # assignment and cause allied collisions.
            allowed_ids = [coordination_action]
        elif is_advisory:
            allowed_ids = [candidate.action_id for candidate in non_catastrophic]
        elif planning is not None and planning.candidates:
            allowed_ids = [plan.action_id for plan in planning.candidates]
        else:
            allowed_ids = [candidate.action_id for candidate in non_catastrophic]
        if not allowed_ids:
            allowed_ids = list(ids)
        allowed_set = set(allowed_ids)
        allowed_actions = [
            candidate for candidate in legal_actions if candidate.action_id in allowed_set
        ] or list(legal_actions)

        if len(allowed_actions) <= 1:
            selected_id = (
                allowed_actions[0].action_id
                if allowed_actions
                else (allowed_ids[0] if allowed_ids else "")
            )
            return SelectionResult(
                action_id=selected_id,
                planning=planning,
                coordination_action=coordination_action,
                fallback_used=False,
                used_llm=False,
                history_token=history_token,
                coordination_plan=coord_plan,
                allowed_action_ids=tuple(allowed_ids),
                catastrophic_ids=tuple(sorted(catastrophic_ids)),
                dominated_ids=(
                    tuple(planning.pruned_action_ids) if planning is not None else ()
                ),
                surviving_ids=(
                    tuple(plan.action_id for plan in planning.candidates)
                    if planning is not None
                    else ()
                ),
            )

        try:
            actor_stim = str(context.actor_stimulus or "").strip()
        except AttributeError:
            actor_stim = ""
        prompt_context = self._action_prompt_context(
            planning=planning,
            coord_plan=coord_plan,
            step=step,
            coordination_action=coordination_action,
            advisory=is_advisory,
        )
        proposed, private_plan = self._call_action_model(
            stage, allowed_actions, prompt_context, actor_stimulus=actor_stim
        )
        used_llm = proposed is not None and proposed in allowed_set
        if used_llm:
            assert proposed is not None
            base_action = proposed
            fallback_used = False
        else:
            fallback_used = True
            base_action = self._fallback(
                planning=planning,
                allowed_ids=allowed_ids,
                coordination_action=coordination_action,
                context=context,
                legal_actions=legal_actions,
            )

        chosen_action = base_action
        action_distribution: dict[str, float] = {base_action: 1.0} if base_action else {}
        if (
            coordination_action is None
            and not is_advisory
            and self.frontier_mix_tau > 0.0
            and planning is not None
        ):
            eligible_plans = [
                plan for plan in planning.candidates if plan.action_id in allowed_set
            ]
            if len(eligible_plans) >= 2:
                priorities = {
                    plan.action_id: float(plan.effective_priority)
                    for plan in eligible_plans
                }
                bounds = {
                    plan.action_id: (
                        float(plan.unconditional_signal_lower + plan.continuation_lower),
                        float(plan.unconditional_signal_upper + plan.continuation_upper),
                    )
                    for plan in eligible_plans
                }
                anchor_id = proposed if used_llm else None
                dist = quantal_frontier_distribution(
                    priorities,
                    bounds,
                    tau=self.frontier_mix_tau,
                    anchor_id=anchor_id,
                )
                if dist:
                    action_distribution = dist
                    if len(dist) >= 2:
                        chosen_action = self._mix_sample(
                            dist,
                            history_token=history_token,
                            step=step,
                        )
                    else:
                        chosen_action = next(iter(dist))

        return SelectionResult(
            action_id=chosen_action,
            planning=planning,
            coordination_action=coordination_action,
            fallback_used=fallback_used,
            used_llm=used_llm,
            history_token=history_token,
            coordination_plan=coord_plan,
            allowed_action_ids=tuple(allowed_ids),
            catastrophic_ids=tuple(sorted(catastrophic_ids)),
            dominated_ids=tuple(planning.pruned_action_ids) if planning is not None else (),
            surviving_ids=(
                tuple(plan.action_id for plan in planning.candidates)
                if planning is not None
                else ()
            ),
            private_plan=private_plan,
            action_distribution=action_distribution,
        )

    def _mix_sample(
        self,
        distribution: Mapping[str, float],
        *,
        history_token: str,
        step: int,
    ) -> str:
        digest = hashlib.sha256(
            f"{self.mix_seed}:{self.focal_id}:{step}:{history_token}".encode()
        ).digest()
        u = int.from_bytes(digest[:8], "big") / float(1 << 64)
        items = sorted(distribution.items(), key=lambda item: str(item[0]))
        cdf = 0.0
        for action_id, prob in items:
            cdf += max(0.0, float(prob))
            if u < cdf:
                return str(action_id)
        return str(items[-1][0])

    def _fallback(
        self,
        *,
        planning: PlanningResult | None,
        allowed_ids: Sequence[str],
        coordination_action: str | None,
        context: TurnContext,
        legal_actions: Sequence[ActionCandidate],
    ) -> str:
        survivors: tuple[PlannedAction, ...] = planning.candidates if planning is not None else ()
        survivor_ids = {plan.action_id for plan in survivors}
        if coordination_action is not None and coordination_action in allowed_ids:
            return coordination_action
        preferred = context.preferred_action_id
        if isinstance(preferred, str) and preferred in allowed_ids:
            if planning is None or preferred in survivor_ids:
                return preferred
        if survivors:
            best = max(
                survivors,
                key=lambda plan: (plan.effective_priority, plan.action_id),
            )
            if best.action_id in allowed_ids:
                return best.action_id
        for candidate in legal_actions:
            if candidate.action_id in allowed_ids:
                return candidate.action_id
        return legal_actions[0].action_id if legal_actions else ""


__all__ = ["FrontierActionSelector", "SelectionResult"]
