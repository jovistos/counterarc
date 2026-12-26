"""CounterArcAgent: the seat-level facade of the 6-slot cognitive runtime.

The facade owns one private ``WorldMemoryAdapter`` and delegates every
responsibility to a cohesive collaborator: belief tracking, symmetry
coordination, speculative planning, credible persuasion, verified speech, and
frontier action selection.  It implements the typed ``EpistemicParticipant``
port directly; there are no optional-method or reflection tunnels.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from counterarc.core.channels import (
    SeatOutcome,
    StageSpec,
    TurnDecision,
    UtteranceSubmission,
)
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    BeliefView,
    EpistemicSeed,
    ObservationEvent,
    normalize_group_space_mode,
)
from counterarc.core.genome_schema import HarnessGenome
from counterarc.core.llm import LLMClient
from counterarc.core.ports import TurnContext
from counterarc.core.sandbox import SandboxedSlotRunner, SandboxExecutionError

from .belief_tracker import HeterogeneousBeliefTracker
from .coordinator import SymmetryCoordinator
from .genome import DEFAULT_COGNITIVE_SCHEMA, GEN0_GENOME
from .memory import WorldMemoryAdapter
from .persuasion import CrediblePersuasionFramer, PersuasionBrief
from .planner import PlanningResult, SpeculativeSignalingPlanner
from .selector import FrontierActionSelector, SelectionResult
from .speech import SpeechOutcome, VerifiedSpeechPipeline
from .trace import EpisodeCognitiveTrace, PlannerTurnTrace, SpeechTurnTrace


class CounterArcAgent:
    """One seat's private epistemic agent implementing ``EpistemicParticipant``."""

    def __init__(
        self,
        seat_id: str,
        *,
        genome: HarnessGenome = GEN0_GENOME,
        client: LLMClient | None = None,
        probe_client: LLMClient | None = None,
        embedder: Any | None = None,
        world: Any | None = None,
        policy: Any | None = None,
        seat_ids: Sequence[str] = (),
        sanitizer: Any | None = None,
        best_of_n: int = 1,
        slot_runner: SandboxedSlotRunner | None = None,
        verification_rules: Sequence[Any] | None = None,
        intent_synthesizer: Any | None = None,
        use_llm_for_actions: bool = True,
        fact_predicates: Sequence[str] = (),
        group_space_mode: str | bool = "all",
        enable_reasoning: bool = True,
        enable_claim_updates: bool = True,
        frontier_mix_tau: float = 0.0,
        mix_seed: int = 0,
    ) -> None:
        self.seat_id = str(seat_id)
        self.participant_id = self.seat_id
        self.genome = genome
        self.group_space_mode = normalize_group_space_mode(group_space_mode)
        ordered_seats = [str(seat) for seat in seat_ids]
        if self.seat_id not in ordered_seats:
            ordered_seats.append(self.seat_id)
        self._seat_ids = tuple(dict.fromkeys(ordered_seats))
        self.enable_reasoning = bool(enable_reasoning)
        self.enable_claim_updates = bool(enable_claim_updates)
        self.frontier_mix_tau = max(0.0, float(frontier_mix_tau))
        self.mix_seed = int(mix_seed)
        self.client = client or LLMClient(provider="stub")
        self.use_llm_for_actions = bool(use_llm_for_actions)
        self.fact_predicates = tuple(str(item) for item in fact_predicates)
        self.best_of_n = max(1, int(best_of_n))
        self.slot_runner = slot_runner or SandboxedSlotRunner(
            genome.slots,
            expected_functions=DEFAULT_COGNITIVE_SCHEMA.expected_functions(),
        )
        self.counters: dict[str, int] = {
            "speeches": 0,
            "actions": 0,
            "verification_sanitizations": 0,
            "reasoning_fallbacks": 0,
        }
        self.slot_errors: list[str] = []
        self.memory = WorldMemoryAdapter(
            self.seat_id,
            seat_ids=self._seat_ids,
            fact_predicates=self.fact_predicates,
            embedder=embedder,
            world=world,
            policy=policy,
        )
        self.speech = VerifiedSpeechPipeline(
            self.memory,
            focal_id=self.seat_id,
            genome=self.genome,
            client=self.client,
            best_of_n=self.best_of_n,
            sanitizer=sanitizer,
            probe_client=probe_client,
            verification_rules=verification_rules,
            intent_synthesizer=intent_synthesizer,
        )
        self.belief_tracker: HeterogeneousBeliefTracker | None = None
        self.coordinator: SymmetryCoordinator | None = None
        self.planner: SpeculativeSignalingPlanner | None = None
        self.persuasion: CrediblePersuasionFramer | None = None
        self.selector: FrontierActionSelector | None = None
        self.last_planning_result: PlanningResult | None = None
        self.last_persuasion_brief: PersuasionBrief | None = None
        self.last_speech_outcome: SpeechOutcome | None = None
        self.last_outcome: SeatOutcome | None = None
        self._speech_turns: list[SpeechTurnTrace] = []
        self._planner_turns: list[PlannerTurnTrace] = []
        self._observed_breaches: list[dict[str, Any]] = []
        self._self_contradictions: tuple[Any, ...] = ()
        self._initialized = False
        self._build_selector(None, None)

    # -- Internal wiring ------------------------------------------------
    def _build_selector(
        self,
        planner: SpeculativeSignalingPlanner | None,
        coordinator: SymmetryCoordinator | None,
    ) -> None:
        self.selector = FrontierActionSelector(
            memory=self.memory,
            focal_id=self.seat_id,
            genome=self.genome,
            client=self.client,
            planner=planner,
            coordinator=coordinator,
            use_llm_for_actions=bool(self.use_llm_for_actions),
            counters=self.counters,
            slot_errors=self.slot_errors,
            frontier_mix_tau=self.frontier_mix_tau,
            mix_seed=self.mix_seed,
        )

    def initialize_epistemics(self, seed: EpistemicSeed) -> None:
        if self._initialized:
            return
        self._initialized = True
        if seed.public_space is not None:
            self.memory.register_entities(tuple(seed.public_space.entities))
        if seed.focal_space is not None:
            self.memory.register_entities(tuple(seed.focal_space.entities))
        if not self.enable_reasoning:
            self._build_selector(None, None)
            return
        if seed.public_space is None or seed.focal_space is None:
            self._build_selector(None, None)
            return
        from canonarc.tom import ConstraintSpace

        if not isinstance(seed.public_space, ConstraintSpace) or not isinstance(
            seed.focal_space, ConstraintSpace
        ):
            self.counters["reasoning_fallbacks"] = (
                self.counters.get("reasoning_fallbacks", 0) + 1
            )
            self.slot_errors.append(
                "belief_tracker: TypeError: HeterogeneousBeliefTracker requires ConstraintSpace"
            )
            self._build_selector(None, None)
            return
        try:
            tracker = HeterogeneousBeliefTracker(
                seed.public_space,
                seed.focal_space,
                focal_id=self.seat_id,
                slot_runner=self.slot_runner,
                actor_ids=self._seat_ids,
                group_spaces=seed.group_spaces,
                group_space_mode=self.group_space_mode,
                enable_claim_updates=self.enable_claim_updates,
            )
        except (KeyError, TypeError, ValueError) as exc:
            self.counters["reasoning_fallbacks"] = (
                self.counters.get("reasoning_fallbacks", 0) + 1
            )
            self.slot_errors.append(f"belief_tracker: {type(exc).__name__}: {exc}")
            self._build_selector(None, None)
            return
        seat_order = {seat: index for index, seat in enumerate(self._seat_ids)}
        coordinator = SymmetryCoordinator(
            self.seat_id, timeline=self.memory.timeline, seat_order=seat_order
        )
        planner = SpeculativeSignalingPlanner(
            self.memory.timeline,
            self.seat_id,
            tracker,
            self.slot_runner,
            active_commitments_provider=self.memory.active_commitments,
        )
        self.belief_tracker = tracker
        self.coordinator = coordinator
        self.planner = planner
        self.persuasion = CrediblePersuasionFramer(
            self.memory.timeline,
            self.seat_id,
            planner,
            tracker,
            self.slot_runner,
            slot_errors=self.slot_errors,
        )
        self._build_selector(planner, coordinator)

    # -- Observation ingestion -----------------------------------------
    def observe(self, events: Sequence[ObservationEvent]) -> None:
        for event in events:
            breaches = self.memory.ingest_event(event)
            breach_actors = frozenset(str(breach.actor_id) for breach in breaches)
            for breach in breaches:
                self._observed_breaches.append(breach.to_dict())
            tracker = self.belief_tracker
            if tracker is None:
                continue
            for actor_id in breach_actors:
                tracker.record_breach(actor_id)
            event_group = (
                tuple(event.group_members)
                if event.scope == "group"
                else tuple(event.chain)
                if event.scope == "chain"
                else ()
            )
            try:
                for op in event.epistemic_ops:
                    try:
                        tracker.apply_op(
                            op,
                            event_scope=event.scope,
                            event_group=event_group,
                            recent_breach_actors=breach_actors,
                        )
                    except SandboxExecutionError as exc:
                        self.counters["reasoning_fallbacks"] = (
                            self.counters.get("reasoning_fallbacks", 0) + 1
                        )
                        slot_label = exc.slot_name or "likelihood_modulator.py"
                        self.slot_errors.append(
                            f"{slot_label}: {type(exc).__name__}: {exc}"
                        )
                    except (KeyError, TypeError, ValueError) as exc:
                        self.counters["reasoning_fallbacks"] = (
                            self.counters.get("reasoning_fallbacks", 0) + 1
                        )
                        self.slot_errors.append(f"belief_update: {type(exc).__name__}: {exc}")
            finally:
                tracker.clear_recent_breaches()

    def belief_view(self) -> BeliefView | None:
        return (
            self.belief_tracker.belief_view()
            if self.belief_tracker is not None
            else None
        )

    def fork(self) -> CounterArcAgent:
        """Creates an isolated clone sharing immutable config and forked C1 state."""
        clone = object.__new__(CounterArcAgent)
        clone.seat_id = self.seat_id
        clone.participant_id = self.participant_id
        clone.genome = self.genome
        clone.group_space_mode = self.group_space_mode
        clone._seat_ids = self._seat_ids
        clone.enable_reasoning = self.enable_reasoning
        clone.enable_claim_updates = self.enable_claim_updates
        clone.frontier_mix_tau = self.frontier_mix_tau
        clone.mix_seed = self.mix_seed
        clone.client = self.client
        clone.use_llm_for_actions = self.use_llm_for_actions
        clone.fact_predicates = self.fact_predicates
        clone.best_of_n = self.best_of_n
        clone.slot_runner = self.slot_runner
        clone.counters = dict(self.counters)
        clone.slot_errors = list(self.slot_errors)
        clone.memory = self.memory.fork()
        clone.speech = VerifiedSpeechPipeline(
            clone.memory,
            focal_id=clone.seat_id,
            genome=clone.genome,
            client=clone.client,
            best_of_n=clone.best_of_n,
            sanitizer=self.speech.sanitizer,
            probe_client=self.speech.probe_client,
            verification_rules=self.speech.verification_rules,
            intent_synthesizer=self.speech.intent_synthesizer,
        )
        clone.belief_tracker = (
            self.belief_tracker.fork()
            if self.belief_tracker is not None
            else None
        )
        seat_order = {seat: index for index, seat in enumerate(clone._seat_ids)}
        if clone.belief_tracker is not None:
            coordinator = SymmetryCoordinator(
                clone.seat_id, timeline=clone.memory.timeline, seat_order=seat_order
            )
            planner = SpeculativeSignalingPlanner(
                clone.memory.timeline,
                clone.seat_id,
                clone.belief_tracker,
                clone.slot_runner,
                active_commitments_provider=clone.memory.active_commitments,
            )
            clone.coordinator = coordinator
            clone.planner = planner
            clone.persuasion = CrediblePersuasionFramer(
                clone.memory.timeline,
                clone.seat_id,
                planner,
                clone.belief_tracker,
                clone.slot_runner,
                slot_errors=clone.slot_errors,
            )
        else:
            clone.coordinator = None
            clone.planner = None
            clone.persuasion = None
        clone._build_selector(clone.planner, clone.coordinator)
        clone.last_planning_result = self.last_planning_result
        clone.last_persuasion_brief = self.last_persuasion_brief
        clone.last_speech_outcome = self.last_speech_outcome
        clone.last_outcome = self.last_outcome
        clone._speech_turns = list(self._speech_turns)
        clone._planner_turns = list(self._planner_turns)
        clone._observed_breaches = list(self._observed_breaches)
        clone._self_contradictions = self._self_contradictions
        clone._initialized = self._initialized
        return clone

    # -- Decision making ------------------------------------------------
    @staticmethod
    def _is_communication_stage(stage: StageSpec) -> bool:
        return stage.channel is not None or stage.modality in {"communication", "joint"}

    def _record_planner_turn(
        self, stage: StageSpec, legal_actions: Sequence[ActionCandidate], selection: SelectionResult
    ) -> None:
        selected = None
        candidate_summaries: list[dict[str, Any]] = []
        if selection.planning is not None:
            all_plans = selection.planning.all_candidates or selection.planning.candidates
            for plan in all_plans:
                if plan.action_id == selection.action_id:
                    selected = plan
                summary = plan.frontier_candidate()
                summary["effective_priority"] = float(plan.effective_priority)
                summary["catastrophic"] = bool(plan.catastrophic)
                summary["commitment_breach_ids"] = list(plan.commitment_breach_ids)
                eval_specs = plan.metadata.get("belief_eval_specs")
                if isinstance(eval_specs, (list, tuple)) and eval_specs:
                    summary["belief_eval_specs"] = [
                        dict(spec) for spec in eval_specs if isinstance(spec, dict)
                    ]
                candidate_summaries.append(summary)
        frontier_size = len(selection.surviving_ids) or len(selection.allowed_action_ids)
        leaf_payloads = (
            self.planner.last_leaf_payloads
            if self.planner is not None
            else ()
        )
        self._planner_turns.append(
            PlannerTurnTrace(
                step=int(stage.step),
                stage_id=stage.stage_id,
                candidates_total=len(legal_actions),
                catastrophic_ids=selection.catastrophic_ids,
                dominated_ids=selection.dominated_ids,
                surviving_ids=selection.surviving_ids,
                selected_action_id=selection.action_id,
                coordinated_action_id=selection.coordination_action,
                fallback_used=bool(selection.fallback_used),
                selected_risk=float(selected.expected_risk) if selected is not None else 0.0,
                selected_continuation=(
                    float(selected.continuation_value) if selected is not None else 0.0
                ),
                selected_terminal=(
                    bool(selected.terminal_transition) if selected is not None else False
                ),
                selected_priority=(
                    float(selected.effective_priority) if selected is not None else 0.0
                ),
                used_llm=bool(selection.used_llm),
                frontier_size=int(frontier_size),
                candidate_summaries=tuple(candidate_summaries),
                leaf_payloads=leaf_payloads,
                private_plan=selection.private_plan,
                action_distribution=selection.action_distribution,
            )
        )
        self.last_planning_result = selection.planning

    def _speak(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        context: TurnContext,
        step: int,
        *,
        planning: PlanningResult | None = None,
    ) -> SpeechOutcome:
        channel = stage.channel
        scope = channel.scope if channel is not None else "public"
        discourse_mode = channel.discourse_mode if channel is not None else "persuasion"
        group_members = (
            tuple(channel.recipients) if channel is not None and channel.scope == "group" else ()
        )
        try:
            actor_stim = str(context.actor_stimulus or "").strip()
        except AttributeError:
            actor_stim = ""
        combined_stimulus = (
            f"{stage.stimulus}\n\n{actor_stim}"
            if actor_stim and str(stage.stimulus or "").strip()
            else (actor_stim or stage.stimulus)
        )
        prepared = self.speech.prepare_turn(
            step, stimulus=stage.stimulus
        )
        brief: PersuasionBrief | None = None
        if self.persuasion is not None:
            try:
                history_token = (
                    self.coordinator.public_history_token()
                    if self.coordinator is not None
                    else None
                )
                brief = self.persuasion.frame(
                    step=step,
                    candidates=legal_actions,
                    options=(
                        context.communication_goals
                        if context.communication_goals
                        else None
                    ),
                    intent=prepared.intent,
                    prepared_turn=prepared,
                    planning=planning,
                    history_token=history_token,
                    audience_space=(
                        channel.audience_space_id if channel is not None else "public"
                    ),
                    channel_id=(
                        channel.channel_id if channel is not None else "public"
                    ),
                    channel_scope=(
                        channel.scope if channel is not None else "public"
                    ),
                    recipients=(
                        tuple(channel.recipients) if channel is not None else ()
                    ),
                    domain_context=dict(stage.domain_context),
                    discourse_mode=discourse_mode,
                )
            except Exception as exc:  # noqa: BLE001 - framing is best-effort
                self.slot_errors.append(f"persuasion: {type(exc).__name__}: {exc}")
                brief = None
        self.last_persuasion_brief = brief
        candidates = (
            [str(context.speech_draft_override)]
            if context.speech_draft_override is not None
            else None
        )
        previous_sanitizer = self.speech.sanitizer
        if context.sanitizer is not None:
            self.speech.sanitizer = context.sanitizer
        try:
            preview_fn = context.speech_preview_fn
        except AttributeError:
            preview_fn = None
        try:
            outcome = self.speech.generate(
                step,
                stage_id=stage.stage_id,
                stimulus=combined_stimulus,
                channel=channel,
                prepared_turn=prepared,
                candidates=candidates,
                action_candidates=legal_actions,
                brief=brief,
                speech_scope=scope,
                group_members=group_members,
                speech_preview_fn=preview_fn,
                belief_tracker=self.belief_tracker,
            )
        finally:
            self.speech.sanitizer = previous_sanitizer
        self.last_speech_outcome = outcome
        if outcome.trace is not None:
            self._speech_turns.append(outcome.trace)
        self.counters["speeches"] = self.counters.get("speeches", 0) + 1
        if outcome.sanitized:
            self.counters["verification_sanitizations"] = (
                self.counters.get("verification_sanitizations", 0) + 1
            )
        if outcome.is_fallback:
            self.counters["speech_fallbacks"] = (
                self.counters.get("speech_fallbacks", 0) + 1
            )
        return outcome

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: TurnContext,
    ) -> TurnDecision:
        self.counters["actions"] = self.counters.get("actions", 0) + 1
        step = int(context.step if context.step else stage.step)
        selector = self.selector
        if selector is None:
            raise RuntimeError("agent selector was not configured")
        selection = selector.select(stage, legal_actions, context)
        self._record_planner_turn(stage, legal_actions, selection)
        if not self._is_communication_stage(stage):
            return TurnDecision(
                actor_id=self.seat_id,
                stage_id=stage.stage_id,
                action_id=selection.action_id,
                reasoning=selection.private_plan,
                metadata={
                    "selected_from": len(legal_actions),
                    "action_distribution": dict(selection.action_distribution),
                },
            )
        outcome = self._speak(
            stage, legal_actions, context, step, planning=selection.planning
        )
        channel_id = (
            stage.channel.channel_id if stage.channel is not None else "public"
        )
        utterance: UtteranceSubmission | None = None
        if outcome.text:
            utterance = UtteranceSubmission(
                text=outcome.text,
                channel_id=channel_id,
                speech_acts=tuple(outcome.speech_acts),
            )
        return TurnDecision(
            actor_id=self.seat_id,
            stage_id=stage.stage_id,
            action_id=selection.action_id,
            utterance=utterance,
            reasoning=(
                selection.private_plan
                or (outcome.trace.private_plan if outcome.trace is not None else "")
                or "speech generated, verified, and committed"
            ),
            metadata={"action_distribution": dict(selection.action_distribution)},
        )

    # -- Participant lifecycle -----------------------------------------
    def finish_match(self, outcome: SeatOutcome) -> None:
        self.last_outcome = outcome
        if self.belief_tracker is not None:
            try:
                final_step = int(self.memory.timeline.info().head_step) + 1
                self.belief_tracker.write_role_credences(
                    self.memory.timeline, step=max(1, final_step)
                )
            except (KeyError, TypeError, ValueError):
                pass
        try:
            self._self_contradictions = self.memory.detect_self_contradictions()
        except (KeyError, TypeError, ValueError):
            self._self_contradictions = ()

    def exported_world(self) -> Any | None:
        return self.memory.world

    def cognitive_trace(self) -> EpisodeCognitiveTrace:
        mod_records = (
            self.belief_tracker.modulation_records
            if self.belief_tracker is not None
            else ()
        )
        return EpisodeCognitiveTrace(
            seat_id=self.seat_id,
            speech_turns=tuple(self._speech_turns),
            planner_turns=tuple(self._planner_turns),
            self_contradictions=tuple(self._self_contradictions),
            observed_opponent_breaches=tuple(self._observed_breaches),
            slot_errors=tuple(self.slot_errors),
            modulation_records=mod_records,
        )


__all__ = ["CounterArcAgent"]
