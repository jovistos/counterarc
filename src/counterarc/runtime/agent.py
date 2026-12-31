"""CounterArcAgent: the seat-level facade of the 6-slot cognitive runtime.

The facade owns an immutable :class:`AgentConfig`, one private
:class:`WorldMemoryAdapter`, and delegates every responsibility to cohesive
collaborators: belief tracking, symmetry coordination, speculative planning,
credible persuasion, verified speech, and frontier action selection.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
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
    GroupSpaceMode,
    ObservationEvent,
    normalize_group_space_mode,
)
from counterarc.core.genome import HarnessGenome, SlotRole
from counterarc.core.llm import LLMClient
from counterarc.core.ports import DraftSanitizer, TurnContext
from counterarc.core.sandbox import SandboxedSlotRunner, SandboxExecutionError
from counterarc.core.telemetry import AgentTelemetry, TurnTelemetryCollector
from counterarc.core.trace import (
    EpisodeCognitiveTrace,
    PlannerTurnTrace,
    SpeechTurnTrace,
)

from .coordinator import SymmetryCoordinator
from .memory import MemorySnapshot, WorldMemoryAdapter
from .persuasion import CrediblePersuasionFramer, PersuasionBrief
from .planner import PlanningResult, SpeculativeSignalingPlanner
from .schema import DEFAULT_COGNITIVE_SCHEMA, GEN0_GENOME
from .selector import FrontierActionSelector, SelectionResult
from .speech import SpeechOutcome, VerifiedSpeechPipeline
from .tom import HeterogeneousBeliefTracker, TrackerSnapshot


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """Immutable configuration shared across a seat agent and its forks."""

    seat_id: str
    genome: HarnessGenome
    client: LLMClient
    slot_runner: SandboxedSlotRunner
    seat_ids: tuple[str, ...]
    group_space_mode: GroupSpaceMode
    enable_reasoning: bool = True
    enable_claim_updates: bool = True
    use_llm_for_actions: bool = True
    fact_predicates: tuple[str, ...] = ()
    best_of_n: int = 1
    frontier_mix_tau: float = 0.0
    mix_seed: int = 0
    sanitizer: DraftSanitizer | None = None
    probe_client: LLMClient | None = None
    verification_rules: tuple[Any, ...] | None = None
    intent_synthesizer: Any | None = None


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
        sanitizer: DraftSanitizer | None = None,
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
        _config: AgentConfig | None = None,
        _memory: WorldMemoryAdapter | None = None,
    ) -> None:
        if _config is not None:
            cfg = _config
        else:
            clean_seat = str(seat_id)
            ordered_seats = [str(seat) for seat in seat_ids]
            if clean_seat not in ordered_seats:
                ordered_seats.append(clean_seat)
            runner = slot_runner or SandboxedSlotRunner(
                genome.slots,
                expected_functions=DEFAULT_COGNITIVE_SCHEMA.expected_functions(),
            )
            cfg = AgentConfig(
                seat_id=clean_seat,
                genome=genome,
                client=client or LLMClient(provider="stub"),
                slot_runner=runner,
                seat_ids=tuple(dict.fromkeys(ordered_seats)),
                group_space_mode=normalize_group_space_mode(group_space_mode),
                enable_reasoning=bool(enable_reasoning),
                enable_claim_updates=bool(enable_claim_updates),
                use_llm_for_actions=bool(use_llm_for_actions),
                fact_predicates=tuple(str(item) for item in fact_predicates),
                best_of_n=max(1, int(best_of_n)),
                frontier_mix_tau=max(0.0, float(frontier_mix_tau)),
                mix_seed=int(mix_seed),
                sanitizer=sanitizer,
                probe_client=probe_client,
                verification_rules=(
                    tuple(verification_rules)
                    if verification_rules is not None
                    else None
                ),
                intent_synthesizer=intent_synthesizer,
            )
        self.config = cfg
        self.seat_id = cfg.seat_id
        self.participant_id = cfg.seat_id
        self.genome = cfg.genome
        self.group_space_mode = cfg.group_space_mode
        self._seat_ids = cfg.seat_ids
        self.enable_reasoning = cfg.enable_reasoning
        self.enable_claim_updates = cfg.enable_claim_updates
        self.frontier_mix_tau = cfg.frontier_mix_tau
        self.mix_seed = cfg.mix_seed
        self.client = cfg.client
        self.use_llm_for_actions = cfg.use_llm_for_actions
        self.fact_predicates = cfg.fact_predicates
        self.best_of_n = cfg.best_of_n
        self.slot_runner = cfg.slot_runner
        self._telemetry = TurnTelemetryCollector()
        self.memory = (
            _memory
            if _memory is not None
            else WorldMemoryAdapter(
                self.seat_id,
                seat_ids=self._seat_ids,
                fact_predicates=self.fact_predicates,
                embedder=embedder,
                world=world,
                policy=policy,
            )
        )
        self.speech = VerifiedSpeechPipeline(
            self.memory,
            focal_id=self.seat_id,
            genome=self.genome,
            client=self.client,
            best_of_n=self.best_of_n,
            sanitizer=cfg.sanitizer,
            probe_client=cfg.probe_client,
            verification_rules=cfg.verification_rules,
            intent_synthesizer=cfg.intent_synthesizer,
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

    @classmethod
    def from_snapshot(
        cls,
        config: AgentConfig,
        memory: WorldMemoryAdapter,
        tracker: HeterogeneousBeliefTracker | None = None,
        *,
        memory_snap: MemorySnapshot | None = None,
        tracker_snap: TrackerSnapshot | None = None,
        telemetry: TurnTelemetryCollector | None = None,
        initialized: bool = True,
        speech_turns: Sequence[SpeechTurnTrace] = (),
        planner_turns: Sequence[PlannerTurnTrace] = (),
        observed_breaches: Sequence[dict[str, Any]] = (),
        self_contradictions: Sequence[Any] = (),
        last_planning_result: PlanningResult | None = None,
        last_persuasion_brief: PersuasionBrief | None = None,
        last_speech_outcome: SpeechOutcome | None = None,
        last_outcome: SeatOutcome | None = None,
    ) -> CounterArcAgent:
        """Reconstructs an isolated :class:`CounterArcAgent` from immutable config and snapshots."""
        if memory_snap is not None:
            memory.restore(memory_snap)
        agent = cls(config.seat_id, _config=config, _memory=memory)
        if telemetry is not None:
            agent._telemetry = telemetry.copy()
        agent._initialized = bool(initialized)
        agent._speech_turns = list(speech_turns)
        agent._planner_turns = list(planner_turns)
        agent._observed_breaches = [dict(item) for item in observed_breaches]
        agent._self_contradictions = tuple(self_contradictions)
        agent.last_planning_result = last_planning_result
        agent.last_persuasion_brief = last_persuasion_brief
        agent.last_speech_outcome = last_speech_outcome
        agent.last_outcome = last_outcome
        if tracker is not None:
            if tracker_snap is not None:
                tracker.restore(tracker_snap)
            agent._wire_epistemic_modules(tracker)
        return agent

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
            telemetry=self._telemetry,
            frontier_mix_tau=self.frontier_mix_tau,
            mix_seed=self.mix_seed,
        )

    def _wire_epistemic_modules(self, tracker: HeterogeneousBeliefTracker) -> None:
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
            telemetry=self._telemetry,
        )
        self._build_selector(planner, coordinator)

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
            self._telemetry.reasoning_fallbacks += 1
            self._telemetry.record_slot_error(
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
            self._telemetry.reasoning_fallbacks += 1
            self._telemetry.record_slot_error(
                f"belief_tracker: {type(exc).__name__}: {exc}"
            )
            self._build_selector(None, None)
            return
        self._wire_epistemic_modules(tracker)

    # -- Observation ingestion -----------------------------------------
    def observe(self, events: Sequence[ObservationEvent]) -> None:
        for event in events:
            breaches = self.memory.ingest_event(event)
            breach_actors = frozenset(str(breach.actor_id) for breach in breaches)
            for breach in breaches:
                self._observed_breaches.append(breach.model_dump())
            tracker = self.belief_tracker
            if tracker is None:
                continue
            for actor_id in breach_actors:
                tracker.record_breach(actor_id)
            event_group = (
                tuple(event.group_members)
                if event.scope == "group"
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
                        self._telemetry.reasoning_fallbacks += 1
                        slot_label = (
                            exc.slot_name
                            or DEFAULT_COGNITIVE_SCHEMA.slot_name_for_role(
                                SlotRole.BELIEF_MODULATOR
                            )
                            or "belief_modulator"
                        )
                        self._telemetry.record_slot_error(
                            f"{slot_label}: {type(exc).__name__}: {exc}"
                        )
                    except (KeyError, TypeError, ValueError) as exc:
                        self._telemetry.reasoning_fallbacks += 1
                        self._telemetry.record_slot_error(
                            f"belief_update: {type(exc).__name__}: {exc}"
                        )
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
        return self.from_snapshot(
            self.config,
            self.memory.fork(),
            self.belief_tracker.fork() if self.belief_tracker is not None else None,
            telemetry=self._telemetry,
            initialized=self._initialized,
            speech_turns=self._speech_turns,
            planner_turns=self._planner_turns,
            observed_breaches=self._observed_breaches,
            self_contradictions=self._self_contradictions,
            last_planning_result=self.last_planning_result,
            last_persuasion_brief=self.last_persuasion_brief,
            last_speech_outcome=self.last_speech_outcome,
            last_outcome=self.last_outcome,
        )

    # -- Decision making ------------------------------------------------
    @staticmethod
    def _is_communication_stage(stage: StageSpec) -> bool:
        return stage.channel is not None or stage.modality in {"communication", "joint"}

    @staticmethod
    def _is_pure_singleton_speech(
        stage: StageSpec, legal_actions: Sequence[ActionCandidate]
    ) -> bool:
        return stage.modality == "communication" and len(legal_actions) == 1

    def _record_planner_turn(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        selection: SelectionResult,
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
            self.planner.last_leaf_payloads if self.planner is not None else ()
        )
        entropies = (
            self.belief_tracker.entropies() if self.belief_tracker is not None else {}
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
                selected_risk=(
                    float(selected.expected_risk) if selected is not None else 0.0
                ),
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
                focal_entropy=float(entropies.get("focal", 0.0)),
                public_entropy=float(entropies.get("public", 0.0)),
                candidate_summaries=tuple(candidate_summaries),
                leaf_payloads=leaf_payloads,
                private_plan=selection.private_plan,
                action_distribution=dict(selection.action_distribution),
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
        history_token: str | None = None,
        selected_action: ActionCandidate | None = None,
    ) -> SpeechOutcome:
        channel = stage.channel
        scope = channel.scope if channel is not None else "public"
        discourse_mode = channel.discourse_mode if channel is not None else "persuasion"
        group_members = (
            tuple(channel.recipients)
            if channel is not None and channel.scope == "group"
            else ()
        )
        actor_stim = str(context.actor_stimulus or "").strip()
        combined_stimulus = (
            f"{stage.stimulus}\n\n{actor_stim}"
            if actor_stim and str(stage.stimulus or "").strip()
            else (actor_stim or stage.stimulus)
        )
        prepared = self.speech.prepare_turn(step, stimulus=stage.stimulus)
        brief: PersuasionBrief | None = None
        if self.persuasion is not None:
            try:
                effective_token = history_token
                if effective_token is None and self.coordinator is not None:
                    effective_token = self.coordinator.public_history_token(
                        step=step, stage_id=stage.stage_id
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
                    history_token=effective_token,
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
                    selected_action=selected_action,
                )
            except Exception as exc:  # noqa: BLE001 - framing is best-effort
                self._telemetry.record_slot_error(
                    f"persuasion: {type(exc).__name__}: {exc}"
                )
                brief = None
        self.last_persuasion_brief = brief
        candidates = (
            [str(context.speech_draft_override)]
            if context.speech_draft_override is not None
            else None
        )
        outcome = self.speech.generate(
            step,
            stage_id=stage.stage_id,
            stimulus=combined_stimulus,
            channel=channel,
            prepared_turn=prepared,
            candidates=candidates,
            brief=brief,
            speech_scope=scope,
            group_members=group_members,
            sanitizer=context.sanitizer,
            speech_preview_fn=context.speech_preview_fn,
            belief_tracker=self.belief_tracker,
            selected_action=selected_action,
        )
        self.last_speech_outcome = outcome
        if outcome.trace is not None:
            self._speech_turns.append(outcome.trace)
        self._telemetry.record_speech(
            sanitized=bool(outcome.sanitized),
            fallback=bool(outcome.is_fallback),
        )
        return outcome

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: TurnContext,
    ) -> TurnDecision:
        step = int(context.step if context.step else stage.step)

        # Short-circuit selector/planner on pure 1-action speech stages so we
        # never waste frontier_policy.py sandbox calls or dilute planner metrics.
        if self._is_pure_singleton_speech(stage, legal_actions):
            action_id = legal_actions[0].action_id
            history_token = (
                self.coordinator.public_history_token(step=step, stage_id=stage.stage_id)
                if self.coordinator is not None
                else ""
            )
            empty_planning = PlanningResult(
                candidates=(),
                pruned_action_ids=(),
                posteriors={},
                public_history_hash=history_token,
            )
            outcome = self._speak(
                stage,
                legal_actions,
                context,
                step,
                planning=empty_planning,
                history_token=history_token,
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
                action_id=action_id,
                utterance=utterance,
                reasoning=(
                    (outcome.trace.private_plan if outcome.trace is not None else "")
                    or "speech generated, verified, and committed"
                ),
                metadata={"action_distribution": {action_id: 1.0}},
            )

        self._telemetry.record_action()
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
        selected_action = next(
            (cand for cand in legal_actions if cand.action_id == selection.action_id),
            None,
        )
        if selected_action is None and selection.action_id:
            selected_action = ActionCandidate(
                action_id=selection.action_id,
                actor_id=self.seat_id,
            )
        outcome = self._speak(
            stage,
            legal_actions,
            context,
            step,
            planning=selection.planning,
            history_token=selection.history_token,
            selected_action=selected_action,
        )
        channel_id = (
            stage.channel.channel_id if stage.channel is not None else "public"
        )
        utterance = None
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

    def telemetry(self) -> AgentTelemetry:
        return self._telemetry.snapshot()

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
            slot_errors=tuple(self._telemetry.slot_errors),
            modulation_records=mod_records,
        )


__all__ = ["AgentConfig", "CounterArcAgent"]
