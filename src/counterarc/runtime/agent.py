"""CounterArc seat agent on top of a private canonarc World.

The agent owns one isolated timeline. Public speech is committed through
``canonarc.workflows.StepRunner`` with best-of-N speculative verification and
the four required hard rules, using ``on_verify_failure="sanitize"`` so an
error-flagged draft can never be broadcast raw.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from canonarc import POVSpec, World, WorldPlugins
from canonarc.engine.config import RetrievalQuery
from canonarc.models import (
    CommitmentRecord,
    EntityRecord,
    EpisodeInput,
    EpistemicUpdate,
    StepDelta,
    VerificationScorecard,
)
from canonarc.policy import VerificationPolicy, WorldPolicy
from canonarc.tom import ConstraintSpace, SubsetCountConstraint
from canonarc.verify import (
    CommitmentContinuityRule,
    DeterministicPOVLeakRule,
    LedgerFactConsistencyRule,
    ObserverInferenceProbeRule,
    VerificationService,
)
from canonarc.workflows import (
    BestOfNRunResult,
    PreparedTurn,
    StepRunner,
    StepRunResult,
    VerificationBlockedError,
)

from counterarc.core.llm_client import LLMClient
from counterarc.core.sandbox import SandboxedSlotRunner
from counterarc.core.types import ActionCandidate, ObservationEvent, StageSpec, TurnDecision

from .belief_tracker import (
    ActionObservation,
    GroupSpaceMode,
    GroupSpaceSpec,
    HeterogeneousBeliefTracker,
    TrackerBeliefView,
    normalize_group_space_mode,
)
from .coordinator import CommonKnowledgeCoordinator, CoordinationPlan
from .genome import GEN0_GENOME, HarnessGenome
from .persuasion import CrediblePersuasionFramer, PersuasionBrief
from .speculative_planner import PlanningResult, SpeculativeSignalingPlanner

_SAFE_FALLBACK_SPEECH = "I will follow the public record."


def _commitment_payload(commitments: Sequence[Any]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for commitment in commitments:
        if isinstance(commitment, CommitmentRecord) or hasattr(commitment, "model_dump"):
            raw = commitment.model_dump()
        elif isinstance(commitment, Mapping):
            raw = dict(commitment)
        else:
            continue
        if isinstance(raw, Mapping):
            payload.append(dict(raw))
    return payload


class SpeechDeltaExtractor:
    """Turns the chosen public speech text into a canonarc StepDelta.

    The selected draft is passed as ``scene_text`` by ``StepRunner``; the
    extractor writes one public episode plus a matching public epistemic row.
    It is deliberately not an LLM extractor so verification can focus solely on
    the draft's epistemic safety.
    """

    def __init__(
        self,
        *,
        focal_id: str,
        step: int,
        commitment_builder: Any | None = None,
        predicate: str = "public_speech",
        scope: str = "public",
        group_members: Sequence[str] = (),
    ) -> None:
        self.focal_id = str(focal_id)
        self.step = int(step)
        self.commitment_builder = commitment_builder
        self.predicate = str(predicate)
        self.scope = str(scope)
        self.group_members = tuple(
            sorted({str(member) for member in group_members if str(member)})
        )

    def extract_delta(
        self,
        system_prompt: str,
        user_prompt: str,
        scene_text: str,
    ) -> StepDelta:
        _ = (system_prompt, user_prompt)
        summary = str(scene_text)
        digest = hashlib.sha1(
            f"{self.step}:{self.focal_id}:{self.scope}:{summary}".encode()
        ).hexdigest()
        episode_id = f"ep_speech_{self.step}_{digest[:12]}"
        metadata: dict[str, Any] = {}
        if self.commitment_builder is not None:
            commitments = self.commitment_builder(summary)
            payload = _commitment_payload(commitments)
            if payload:
                metadata["commitments"] = payload
        if self.scope == "group" and self.group_members:
            witnesses = list(self.group_members)
            if self.focal_id not in witnesses:
                witnesses.append(self.focal_id)
            update = EpistemicUpdate(
                scope="group",
                group_members=sorted(witnesses),
                target_type="episode",
                target_key=episode_id,
                source="testimony",
                believed_payload={
                    "summary": summary,
                    "speaker": self.focal_id,
                    "group_members": sorted(witnesses),
                    **({"commitments": metadata["commitments"]} if metadata else {}),
                },
            )
        else:
            witnesses = [self.focal_id]
            update = EpistemicUpdate(
                scope="public",
                target_type="episode",
                target_key=episode_id,
                source="testimony",
                believed_payload={
                    "summary": summary,
                    "speaker": self.focal_id,
                    **({"commitments": metadata["commitments"]} if metadata else {}),
                },
            )
        return StepDelta(
            episodes=[
                EpisodeInput(
                    episode_id=episode_id,
                    predicate=self.predicate,
                    summary=summary,
                    participants={self.focal_id: "speaker"},
                    witnesses=witnesses,
                    metadata=metadata,
                )
            ],
            epistemic_updates=[update],
        )


@dataclass(frozen=True)
class SpeechOutcome:
    """The committed (or safely abandoned) result of one speech turn."""

    text: str
    commit: Any | None
    trace: Any | None
    scorecard: VerificationScorecard | None
    candidates: tuple[Any, ...] = field(default_factory=tuple)
    sanitized: bool = False


class CounterArcAgent:
    """One seat's private epistemic agent."""

    def __init__(
        self,
        seat_id: str,
        *,
        genome: HarnessGenome = GEN0_GENOME,
        client: LLMClient | Any | None = None,
        probe_client: Any | None = None,
        embedder: Any | None = None,
        world: World | None = None,
        timeline_id: str = "main",
        seat_ids: Sequence[str] = (),
        sanitizer: Any | None = None,
        best_of_n: int = 1,
        slot_runner: SandboxedSlotRunner | None = None,
        verification_rules: Sequence[Any] | None = None,
        policy: WorldPolicy | None = None,
        intent_synthesizer: Any | None = None,
        action_selector: Any | None = None,
        use_llm_for_actions: bool = True,
        fact_predicates: Sequence[str] = (),
        public_space: ConstraintSpace | None = None,
        focal_space: ConstraintSpace | None = None,
        group_spaces: Sequence[GroupSpaceSpec | Mapping[str, Any]] = (),
        group_space_mode: GroupSpaceMode | str | bool = "off",
        enable_reasoning: bool = True,
    ) -> None:
        self.seat_id = str(seat_id)
        self.genome = genome
        self.group_space_mode: GroupSpaceMode = normalize_group_space_mode(
            group_space_mode
        )
        ordered_seats = [str(seat) for seat in seat_ids]
        if self.seat_id not in ordered_seats:
            ordered_seats.append(self.seat_id)
        self._seat_ids = tuple(dict.fromkeys(ordered_seats))
        self.enable_reasoning = bool(enable_reasoning)
        self.belief_tracker: HeterogeneousBeliefTracker | None = None
        self.coordinator: CommonKnowledgeCoordinator | None = None
        self.planner: SpeculativeSignalingPlanner | None = None
        self.persuasion: CrediblePersuasionFramer | None = None
        self.last_planning_result: PlanningResult | None = None
        self.last_persuasion_brief: PersuasionBrief | None = None
        self.last_coordination_plan: CoordinationPlan | None = None
        self.client = client or LLMClient(provider="stub")
        self.probe_client = probe_client
        self.intent_synthesizer = intent_synthesizer
        self.action_selector = action_selector
        self.use_llm_for_actions = bool(use_llm_for_actions)
        self.fact_predicates = tuple(str(item) for item in fact_predicates)
        self.best_of_n = max(1, int(best_of_n))
        self.slot_runner = slot_runner or SandboxedSlotRunner(genome.slots)
        self.sanitizer = sanitizer or self._fallback_sanitizer
        self._ingested_events: set[str] = set()
        self._registered_entities: set[str] = set()
        self.metrics: Any | None = None
        self.counters: dict[str, int] = {
            "speeches": 0,
            "actions": 0,
            "verification_sanitizations": 0,
            "reasoning_fallbacks": 0,
        }
        self.last_speech_outcome: SpeechOutcome | None = None

        if world is None:
            effective_policy = policy or WorldPolicy.full(
                verification=VerificationPolicy(
                    default_observer_povs="public",
                    fact_predicates=tuple(fact_predicates),
                )
            )
            plugins = WorldPlugins(embedder=embedder) if embedder is not None else None
            self.world = World(":memory:", policy=effective_policy, plugins=plugins)
        else:
            self.world = world
        self.timeline = self.world.timeline(timeline_id)
        for entity_id in (self.seat_id, *seat_ids):
            self._register_entity(entity_id)
        if verification_rules is None:
            verification_rules = [
                DeterministicPOVLeakRule(),
                ObserverInferenceProbeRule(
                    client=probe_client,
                    max_posterior_shift=0.65,
                    severity="warning",
                ),
                LedgerFactConsistencyRule(),
                CommitmentContinuityRule(),
            ]
        self._verification_rules = list(verification_rules)
        self._configure_reasoning(public_space, focal_space, group_spaces=group_spaces)

    # -- Online reasoning brain -----------------------------------------
    def _configure_reasoning(
        self,
        public_space: ConstraintSpace | None,
        focal_space: ConstraintSpace | None,
        *,
        group_spaces: Sequence[GroupSpaceSpec | Mapping[str, Any]] = (),
    ) -> bool:
        if not self.enable_reasoning:
            return False
        if public_space is None or focal_space is None:
            return False
        if self.belief_tracker is not None:
            if self.group_space_mode != "off":
                for raw_spec in group_spaces:
                    try:
                        spec = GroupSpaceSpec.coerce(raw_spec)
                    except (KeyError, TypeError, ValueError):
                        continue
                    if spec.space_id not in self.belief_tracker.group_spaces:
                        self.belief_tracker.register_group_space(spec)
            return True
        try:
            tracker = HeterogeneousBeliefTracker(
                public_space,
                focal_space,
                focal_id=self.seat_id,
                slot_runner=self.slot_runner,
                group_spaces=group_spaces,
                group_space_mode=self.group_space_mode,
            )
        except (KeyError, ValueError):
            return False
        seat_order = {
            seat: index for index, seat in enumerate(self._seat_ids)
        }
        self.belief_tracker = tracker
        self.coordinator = CommonKnowledgeCoordinator(
            self.timeline, self.seat_id, seat_order=seat_order
        )
        self.planner = SpeculativeSignalingPlanner(
            self.timeline, self.seat_id, tracker, self.slot_runner
        )
        self.persuasion = CrediblePersuasionFramer(
            self.timeline, self.seat_id, self.planner, tracker
        )
        return True

    def belief_view(self) -> TrackerBeliefView | None:
        """Returns a read-only seat-scoped projection of this agent's belief tracker."""
        return self.belief_tracker.belief_view() if self.belief_tracker is not None else None

    def _ensure_reasoning(self, context: Mapping[str, Any] | None) -> bool:
        if not self.enable_reasoning:
            return False
        raw = context.get("belief_spaces") if isinstance(context, Mapping) else None
        raw_groups: Sequence[Any] = ()
        if isinstance(raw, Mapping):
            groups_entry = raw.get("groups")
            if isinstance(groups_entry, Sequence) and not isinstance(
                groups_entry, (str, bytes)
            ):
                raw_groups = groups_entry
        if self.belief_tracker is not None:
            if self.group_space_mode != "off" and raw_groups:
                for raw_spec in raw_groups:
                    try:
                        spec = GroupSpaceSpec.coerce(raw_spec)
                    except (KeyError, TypeError, ValueError):
                        continue
                    if spec.space_id not in self.belief_tracker.group_spaces:
                        self.belief_tracker.register_group_space(spec)
            return True
        if not isinstance(raw, Mapping):
            return False
        public_space = raw.get("public", raw.get("public_space"))
        focal_space = raw.get("focal", raw.get("focal_space"))
        if public_space is None or focal_space is None:
            return False
        return self._configure_reasoning(
            public_space, focal_space, group_spaces=raw_groups
        )

    def _apply_tracker_constraint(
        self,
        raw: Mapping[str, Any],
        *,
        scope: str = "public",
        group_members: Sequence[str] = (),
    ) -> None:
        tracker = self.belief_tracker
        if tracker is None:
            return
        entities = raw.get("entities")
        labels = raw.get("target_labels")
        if not entities or not labels:
            return
        min_raw = raw.get("min_count")
        max_raw = raw.get("max_count")
        try:
            constraint = SubsetCountConstraint(
                entities=frozenset(str(entity) for entity in entities),
                target_labels=frozenset(str(label) for label in labels),
                min_count=0 if min_raw is None else int(min_raw),
                max_count=None if max_raw is None else int(max_raw),
                reason=str(raw.get("reason", "observed public constraint")),
            )
        except (TypeError, ValueError):
            return
        tracker.apply_constraint(
            constraint,
            scope=scope,
            group_members=group_members,
            prune_dead_worlds=True,
        )

    def _apply_subset_likelihood(
        self,
        raw: Mapping[str, Any],
        *,
        scope: str = "public",
        group_members: Sequence[str] = (),
    ) -> None:
        tracker = self.belief_tracker
        if tracker is None:
            return
        entities = [str(item) for item in (raw.get("entities") or ()) if str(item)]
        labels = [str(item) for item in (raw.get("target_labels") or ()) if str(item)]
        if not entities or not labels:
            return
        try:
            observed = max(0, int(raw.get("observed_count", 0)))
            rate = max(0.01, min(0.99, float(raw.get("event_rate", 0.75))))
        except (TypeError, ValueError):
            return
        tracker.apply_subset_likelihood(
            entities,
            labels,
            observed_count=observed,
            event_rate=rate,
            scope=scope,
            group_members=group_members,
        )

    def _apply_markov_transition(
        self,
        raw: Mapping[str, Any],
        *,
        scope: str = "public",
        group_members: Sequence[str] = (),
    ) -> None:
        tracker = self.belief_tracker
        if tracker is None:
            return
        try:
            drift_rate = max(0.0, min(1.0, float(raw.get("drift_rate", 0.0))))
        except (TypeError, ValueError):
            return
        transition_matrix = raw.get("transition_matrix")
        entity_transitions = raw.get("entity_transitions")
        stationary = tuple(
            str(item) for item in (raw.get("stationary_entities") or ()) if str(item)
        )
        raw_focal_stationary = raw.get("focal_stationary_entities")
        focal_stationary = (
            None
            if raw_focal_stationary is None
            else tuple(str(item) for item in raw_focal_stationary if str(item))
        )
        preserve_eliminated = bool(raw.get("preserve_eliminated", True))
        try:
            tracker.apply_markov_transition(
                transition_matrix=transition_matrix,
                drift_rate=drift_rate,
                entity_transitions=(
                    entity_transitions if isinstance(entity_transitions, Mapping) else None
                ),
                stationary_entities=stationary,
                focal_stationary_entities=focal_stationary,
                scope=scope,
                group_members=group_members,
                preserve_eliminated=preserve_eliminated,
            )
        except (KeyError, TypeError, ValueError):
            return

    def _update_reasoning_from_observation(self, event: ObservationEvent) -> None:
        tracker = self.belief_tracker
        if tracker is None:
            return
        payload = dict(event.payload or {})
        event_scope = str(event.scope)
        event_group = tuple(str(member) for member in event.group_members if str(member))
        markov_transition = payload.get("markov_transition")
        if isinstance(markov_transition, Mapping):
            self._apply_markov_transition(
                markov_transition, scope=event_scope, group_members=event_group
            )
        constraint = payload.get("subset_constraint")
        if isinstance(constraint, Mapping):
            self._apply_tracker_constraint(
                constraint, scope=event_scope, group_members=event_group
            )
        subset_likelihood = payload.get("subset_likelihood")
        if isinstance(subset_likelihood, Mapping):
            self._apply_subset_likelihood(
                subset_likelihood, scope=event_scope, group_members=event_group
            )
        raw_observations = payload.get("action_observations")
        if isinstance(raw_observations, Mapping):
            raw_observations = [raw_observations]
        if not isinstance(raw_observations, Sequence) or isinstance(
            raw_observations, (str, bytes)
        ):
            return
        is_public_event = event_scope == "public"
        obs_group = event_group if event_scope == "group" else ()
        for raw in raw_observations:
            if not isinstance(raw, Mapping):
                continue
            actor_id = raw.get("actor_id", raw.get("actor"))
            action = raw.get("action", raw.get("action_id"))
            if not actor_id or action is None:
                continue
            legal_actions = raw.get("legal_actions") or ()
            if isinstance(legal_actions, str):
                legal_actions = (legal_actions,)
            approval = raw.get("approval")
            raw_public = raw.get("public")
            obs_public = is_public_event if raw_public is None else bool(raw_public)
            raw_group_members = raw.get("group_members")
            effective_group = (
                tuple(str(item) for item in raw_group_members if str(item))
                if isinstance(raw_group_members, Sequence)
                and not isinstance(raw_group_members, (str, bytes))
                else obs_group
            )
            try:
                domain_ctx = dict(raw.get("domain_context") or raw.get("context") or {})
                observation = ActionObservation(
                    actor_id=str(actor_id),
                    action=str(action),
                    legal_actions=tuple(str(item) for item in legal_actions),
                    public_label_likelihoods=raw.get("public_label_likelihoods"),
                    strategic_label_likelihoods=raw.get(
                        "strategic_label_likelihoods"
                    ),
                    approval=None if approval is None else bool(approval),
                    domain_context=domain_ctx,
                    public=obs_public,
                    group_members=() if obs_public else effective_group,
                    force_likelihood_update=bool(raw.get("force_likelihood_update", False)),
                )
                tracker.observe(observation)
            except (KeyError, TypeError, ValueError):
                continue

    # -- Timeline setup -------------------------------------------------
    def _register_entity(self, entity_id: str) -> None:
        clean = str(entity_id)
        if clean in self._registered_entities:
            return
        self.timeline.entities.register(
            EntityRecord(
                entity_id=clean,
                canonical_name=clean,
                kind="character",
            ),
            step=0,
        )
        self._registered_entities.add(clean)

    # -- Observation ingestion -----------------------------------------
    def observe(self, events: Sequence[ObservationEvent]) -> None:
        for event in events:
            self.ingest_observation(event)

    def ingest_observation(self, event: ObservationEvent) -> bool:
        """Writes one environment observation into this seat's private world."""
        if event.event_id in self._ingested_events:
            return False
        payload = dict(event.payload)
        believed = {"summary": event.summary, **payload}
        updates: list[EpistemicUpdate] = []
        if event.scope == "public":
            updates.append(
                EpistemicUpdate(
                    scope="public",
                    target_type="episode",
                    target_key=event.event_id,
                    source="testimony",
                    believed_payload=believed,
                )
            )
        elif event.scope == "group":
            members = sorted(str(member) for member in event.group_members if str(member))
            believed = {
                "summary": event.summary,
                "group_members": members,
                **payload,
            }
            updates.append(
                EpistemicUpdate(
                    scope="group",
                    group_members=members,
                    target_type="episode",
                    target_key=event.event_id,
                    source="testimony",
                    believed_payload=believed,
                )
            )
            if len(members) > 1:
                updates.append(
                    EpistemicUpdate(
                        scope="group",
                        group_members=members,
                        target_type="entity",
                        target_key="group:" + "|".join(members),
                        source="testimony",
                        believed_payload={"group_members": members},
                    )
                )
        else:
            updates.append(
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=list(event.chain or (self.seat_id,)),
                    target_type="episode",
                    target_key=event.event_id,
                    source="perception",
                    believed_payload=believed,
                )
            )
        witnesses = (
            list(event.group_members)
            if event.scope == "group"
            else list(event.chain)
            if event.scope == "chain"
            else [self.seat_id]
        )
        if event.actor_id:
            self._register_entity(str(event.actor_id))
        participants = {event.actor_id: "actor"} if event.actor_id else {}
        self.timeline.commit_step(
            int(event.step),
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id=event.event_id,
                        predicate=event.kind,
                        summary=event.summary,
                        participants=participants,
                        witnesses=witnesses,
                        metadata=payload,
                    )
                ],
                epistemic_updates=updates,
            ),
        )
        self._ingested_events.add(event.event_id)
        try:
            self._update_reasoning_from_observation(event)
        except (KeyError, TypeError, ValueError):
            self.counters["reasoning_fallbacks"] = (
                self.counters.get("reasoning_fallbacks", 0) + 1
            )
        return True

    @staticmethod
    def _format_chronological_episodes(
        episodes: Sequence[Any],
        *,
        limit: int = 32,
        max_chars: int = 320,
        header: str = "Recent canonarc timeline:",
    ) -> str:
        """Formats POV-visible episodes chronologically while pinning step-0 seed facts."""
        lines = [header]
        if not episodes:
            lines.append("- (no visible episodes)")
            return "\n".join(lines)
        deduped: list[tuple[int, int, Any]] = []
        seen_ids: set[str] = set()
        seen_step_summaries: set[tuple[int, str]] = set()
        for idx, episode in enumerate(episodes):
            ep_id = str(getattr(episode, "episode_id", "") or f"idx_{idx}")
            if ep_id in seen_ids:
                continue
            seen_ids.add(ep_id)
            ep_step = int(getattr(episode, "step", 0))
            summary = str(getattr(episode, "summary", "")).strip()
            sig = (ep_step, summary)
            if ep_id.startswith("ep_speech_") and sig in seen_step_summaries:
                continue
            seen_step_summaries.add(sig)
            deduped.append((ep_step, idx, episode))
        deduped.sort(key=lambda item: (item[0], item[1]))
        seed_eps = [item[2] for item in deduped if item[0] == 0]
        later_eps = [item[2] for item in deduped if item[0] > 0]
        keep_later = later_eps[-max(1, int(limit)) :]
        for episode in (*seed_eps, *keep_later):
            lines.append(
                f"- step {int(getattr(episode, 'step', 0))} "
                f"[{getattr(episode, 'predicate', '')}] "
                f"{str(getattr(episode, 'summary', ''))[:max_chars]}"
            )
        if len(lines) == 1:
            lines.append("- (no visible episodes)")
        return "\n".join(lines)

    # -- Turn preparation and speech ------------------------------------
    def _default_query(self) -> RetrievalQuery:
        return RetrievalQuery(
            pov=POVSpec.single(self.seat_id),
            top_k_episodes=96,
            fallback_on_empty_mentions="all",
            skip_semantic_scoring=True,
        )

    def prepare_turn(
        self,
        step: int,
        *,
        stimulus: str = "",
        query: RetrievalQuery | None = None,
        focal_entity_id: str | None = None,
    ) -> PreparedTurn:
        runner = self._make_runner(step)
        return runner.prepare_turn(
            int(step),
            stimulus,
            query=query or self._default_query(),
            focal_entity_id=focal_entity_id or self.seat_id,
        )

    def _make_runner(
        self,
        step: int,
        commitment_builder: Any | None = None,
        *,
        speech_scope: str = "public",
        group_members: Sequence[str] = (),
    ) -> StepRunner:
        verifier = VerificationService(
            self.timeline,
            rules=list(self._verification_rules),
        )
        predicate = "group_speech" if speech_scope == "group" else "public_speech"
        extractor = SpeechDeltaExtractor(
            focal_id=self.seat_id,
            step=step,
            commitment_builder=commitment_builder,
            predicate=predicate,
            scope=speech_scope,
            group_members=group_members,
        )
        return StepRunner(
            self.timeline,
            extractor=extractor,
            verifier=verifier,
            intent_synthesizer=self.intent_synthesizer,
            on_verify_failure="sanitize",
            sanitizer=self.sanitizer,
        )

    def _draft_candidates(
        self,
        prepared: PreparedTurn,
        *,
        count: int,
        brief: PersuasionBrief | None = None,
        stimulus: str = "",
    ) -> list[str]:
        system_prompt = (
            "You are a strategic speaker in a multi-agent information game. "
            "Respect the speaker's perspective: never reveal private observations, "
            "hidden identities, or out-of-channel messages to unauthorized listeners. "
            "Never quote, cite, or refer to internal harness telemetry (such as "
            "ConstraintSpace posteriors, entropy scores, speculative planner scores, "
            "or group coordination role tags) in your utterance. "
            "Return only JSON with a single string field 'speech'."
        )
        instructions = (
            f"{self.genome.slot('strategic_playbook.md')}\n\n"
            f"PERSUASION FRAMING:\n{self.genome.slot('persuasion_framer.md')}"
        )
        if brief is not None and brief.prompt_fragment:
            instructions = f"{instructions}\n\n{brief.prompt_fragment}"
        episodes = list(getattr(prepared.context, "episodes", ()) or ())
        timeline_block = self._format_chronological_episodes(
            episodes,
            limit=32,
            max_chars=320,
            header="Recent canonarc timeline (your POV):",
        )
        prompt_sections = [
            timeline_block,
            prepared.rendered_prompt,
        ]
        clean_stimulus = str(stimulus or "").strip()
        if clean_stimulus:
            prompt_sections.append(f"CURRENT TURN TASK:\n{clean_stimulus}")
        prompt_sections.append(f"PLAYBOOK:\n{instructions}")
        prompt_sections.append('Return JSON: {"speech": "..."}.')
        prompt = "\n\n".join(prompt_sections)
        candidates: list[str] = []
        for index in range(max(1, int(count))):
            with self.client.stage("speech"):
                raw_content, _usage = self.client.call_json_api(
                    prompt,
                    system_prompt=system_prompt,
                    temperature=0.0 if index == 0 else 0.7,
                )
            speech = ""
            clean = re.sub(r"<think>.*?</think>", "", str(raw_content), flags=re.I | re.S)
            clean = re.sub(r"<think>.*", "", clean, flags=re.I | re.S).strip()
            payload: Any = None
            start = clean.find("{")
            end = clean.rfind("}")
            json_candidates = (
                (clean, clean[start : end + 1]) if start >= 0 and end > start else (clean,)
            )
            for candidate_json in json_candidates:
                try:
                    parsed = json.loads(candidate_json)
                except (TypeError, ValueError):
                    continue
                if isinstance(parsed, Mapping):
                    payload = parsed
                    break
            if isinstance(payload, Mapping):
                raw_speech = payload.get("speech")
                if isinstance(raw_speech, str):
                    speech = raw_speech.strip()
            if not speech:
                speech = _SAFE_FALLBACK_SPEECH
            candidates.append(speech)
        return candidates

    def _preflight_sanitize(
        self,
        prepared: PreparedTurn,
        candidates: Sequence[str],
        query: RetrievalQuery,
        *,
        observer_povs: Sequence[POVSpec] | None = None,
    ) -> tuple[list[str], bool, list[VerificationScorecard]]:
        """Verifies and sanitizes candidates before any branch can commit.

        canonarc's single-step sanitize mode verifies the repaired string but
        extracts from the originally supplied scene text.  CounterArc therefore
        performs a read-only preflight first, then commits only a string that
        has already passed the same hard rules.
        """
        verifier = VerificationService(self.timeline, rules=list(self._verification_rules))
        accepted: list[str] = []
        scorecards: list[VerificationScorecard] = []
        did_sanitize = False
        for raw in candidates:
            text = str(raw)
            unconditional = getattr(self.sanitizer, "sanitize_unconditional", None)
            if callable(unconditional):
                cleaned = str(unconditional(text))
                if cleaned != text:
                    did_sanitize = True
                    text = cleaned
            scorecard = verifier.verify_draft(
                prepared.context,
                text,
                source_text=query.text if query is not None else "",
                observer_povs=observer_povs,
            )
            if scorecard.passed:
                accepted.append(text)
                scorecards.append(scorecard)
                continue
            sanitized = str(self.sanitizer(prepared.context, text, scorecard))
            did_sanitize = True
            scorecard = verifier.verify_draft(
                prepared.context,
                sanitized,
                source_text=query.text if query is not None else "",
                observer_povs=observer_povs,
            )
            if not scorecard.passed:
                sanitized = _SAFE_FALLBACK_SPEECH
                scorecard = verifier.verify_draft(
                    prepared.context,
                    sanitized,
                    source_text=query.text if query is not None else "",
                    observer_povs=observer_povs,
                )
            if scorecard.passed:
                accepted.append(sanitized)
                scorecards.append(scorecard)
        return accepted, did_sanitize, scorecards

    def _extract_commitments(
        self, summary: str, *, step: int
    ) -> tuple[CommitmentRecord, ...]:
        """Deterministically extracts public commitments from speech text."""
        text = str(summary).strip()
        if not text:
            return ()
        clauses = [
            part.strip()
            for part in re.split(
                r"[.!?;]+|\b(?:but|however|while|whereas)\b",
                text,
                flags=re.I,
            )
            if part.strip()
        ]
        entities = sorted(
            (entity for entity in self._registered_entities if entity),
            key=lambda item: (-len(item), item),
        )
        records: list[CommitmentRecord] = []
        seen: set[tuple[str, str, str]] = set()
        for clause in clauses:
            targets = [
                entity
                for entity in entities
                if re.search(
                    rf"(?<![A-Za-z0-9_]){re.escape(entity)}(?![A-Za-z0-9_])",
                    clause,
                    flags=re.I,
                )
            ]
            if not targets:
                continue
            lowered = clause.casefold()
            matches: list[tuple[str, str]] = []
            negated = re.search(
                r"\b(?:won't|will not|do not|don't|never|not|no longer)\b"
                r"[\w\s-]{0,24}"
                r"\b(?:support|approve|trust|protect|include|put|add|endorse)\b",
                lowered,
            )
            if negated is not None:
                if re.search(r"\b(?:include|put|add)\b", lowered):
                    matches.append(("include", "exclude"))
                elif "protect" in lowered:
                    matches.append(("protect", "deny"))
                elif "trust" in lowered:
                    matches.append(("trust", "deny"))
                else:
                    matches.append(("support", "deny"))
            elif re.search(r"\b(?:oppose|reject|distrust|accuse)\b", lowered):
                if "accuse" in lowered:
                    matches.append(("accuse", "deny"))
                elif "distrust" in lowered:
                    matches.append(("trust", "deny"))
                else:
                    matches.append(("support", "deny"))
            elif re.search(r"\b(?:exclude|leave out|keep out|remove)\b", lowered):
                matches.append(("include", "exclude"))
            elif re.search(r"\b(?:include|put|add)\b", lowered):
                matches.append(("include", "include"))
            elif re.search(r"\bprotect\b", lowered):
                matches.append(("protect", "affirm"))
            elif re.search(r"\btrust\b", lowered):
                matches.append(("trust", "affirm"))
            elif re.search(r"\b(?:support|approve|endorse)\b", lowered):
                matches.append(("support", "affirm"))
            elif re.search(r"\bpromise\b", lowered):
                matches.append(("promise", "promise"))
            for target in targets:
                for predicate, polarity in matches:
                    key = (predicate, polarity, target.casefold())
                    if key in seen:
                        continue
                    seen.add(key)
                    digest = hashlib.sha1(
                        f"{step}:{self.seat_id}:{predicate}:{polarity}:"
                        f"{target}:{clause}".encode()
                    ).hexdigest()
                    records.append(
                        CommitmentRecord(
                            commitment_id=f"c_{digest[:12]}",
                            actor_id=self.seat_id,
                            predicate=predicate,
                            polarity=cast(Any, polarity),
                            target_ids=(target,),
                            step=int(step),
                            metadata={
                                "source": "public_speech",
                                "summary": clause[:200],
                            },
                        )
                    )
        return tuple(records)

    def _commitment_builder(self, step: int) -> Any:
        def build(summary: str) -> tuple[CommitmentRecord, ...]:
            return self._extract_commitments(summary, step=step)

        return build

    def generate_public_speech(
        self,
        step: int,
        *,
        stimulus: str = "",
        candidates: Sequence[str] | None = None,
        query: RetrievalQuery | None = None,
        prepared_turn: PreparedTurn | None = None,
        focal_entity_id: str | None = None,
        commitment_builder: Any | None = None,
        action_candidates: Sequence[ActionCandidate] | None = None,
        speech_scope: str = "public",
        group_members: Sequence[str] = (),
    ) -> SpeechOutcome:
        """Runs best-of-N verification and commits the winning public or group speech."""
        effective_query = query or self._default_query()
        clean_scope = "group" if str(speech_scope) == "group" and group_members else "public"
        clean_group = tuple(str(member) for member in group_members if str(member))
        if commitment_builder is None:
            commitment_builder = self._commitment_builder(int(step))
        runner = self._make_runner(
            step,
            commitment_builder=commitment_builder,
            speech_scope=clean_scope,
            group_members=clean_group,
        )
        prepared = prepared_turn or runner.prepare_turn(
            int(step),
            stimulus,
            query=effective_query,
            focal_entity_id=focal_entity_id or self.seat_id,
        )
        brief: PersuasionBrief | None = None
        if self.persuasion is not None:
            try:
                brief_candidates = list(action_candidates or ())
                if not brief_candidates:
                    brief_candidates = [
                        ActionCandidate(
                            action_id="speak",
                            actor_id=self.seat_id,
                            label="Speak to the table",
                            public_observation={
                                "summary": stimulus or "public speech"
                            },
                        )
                    ]
                options = (
                    self.persuasion.goals_from_intent(prepared.intent)
                    if prepared.intent is not None
                    else None
                )
                history_token = (
                    self.coordinator.public_history_token()
                    if self.coordinator is not None
                    else None
                )
                brief = self.persuasion.frame(
                    step=int(step),
                    candidates=brief_candidates,
                    options=options,
                    intent=prepared.intent,
                    prepared_turn=prepared,
                    history_token=history_token,
                )
                self.last_persuasion_brief = brief
            except Exception:  # noqa: BLE001 - framing is best-effort
                brief = None
        candidate_texts = (
            [str(text) for text in candidates]
            if candidates is not None
            else self._draft_candidates(
                prepared, count=self.best_of_n, brief=brief, stimulus=stimulus
            )
        )
        if not candidate_texts:
            candidate_texts = [_SAFE_FALLBACK_SPEECH]
        observer_povs: Sequence[POVSpec] | None = None
        if clean_scope == "group":
            recipients = [
                POVSpec.single(member)
                for member in clean_group
                if member != self.seat_id
            ]
            if recipients:
                observer_povs = tuple(recipients)
        candidate_texts, preflight_sanitized, preflight_scorecards = self._preflight_sanitize(
            prepared,
            candidate_texts,
            effective_query,
            observer_povs=observer_povs,
        )
        if not candidate_texts:
            return SpeechOutcome(
                text="",
                commit=None,
                trace=None,
                scorecard=None,
                candidates=(),
                sanitized=True,
            )

        try:
            if len(candidate_texts) > 1:
                best: BestOfNRunResult = runner.run_best_of_n(
                    int(step),
                    candidate_texts,
                    query=effective_query,
                    extract_on_candidates=True,
                    harvest_voice=False,
                    promote_winner=True,
                    prepared_turn=prepared,
                )
                scorecard = None
                if best.candidates and best.trace is not None:
                    scorecard = best.candidates[best.winner_index or 0].scorecard
                    if best.trace.verification_traces:
                        scorecard = best.trace.verification_traces[-1].scorecard
                return SpeechOutcome(
                    text=best.winner_text or "",
                    commit=best.commit,
                    trace=best.trace,
                    scorecard=scorecard,
                    candidates=best.candidates,
                    sanitized=preflight_sanitized,
                )
            result: StepRunResult = runner.run_step(
                int(step),
                candidate_texts[0],
                query=effective_query,
                draft_text=candidate_texts[0],
                verify_draft=False,
                prepared_turn=prepared,
            )
            scorecard = (
                result.trace.verification_traces[-1].scorecard
                if result.trace.verification_traces
                else (preflight_scorecards[0] if preflight_scorecards else None)
            )
            committed_text = candidate_texts[0]
            if result.commit is not None and result.commit.episodes:
                committed_text = result.commit.episodes[-1].summary
            return SpeechOutcome(
                text=committed_text,
                commit=result.commit,
                trace=result.trace,
                scorecard=scorecard,
                candidates=(candidate_texts[0],),
                sanitized=preflight_sanitized,
            )
        except VerificationBlockedError as exc:
            # Reaching this branch means even the deterministic sanitizer could
            # not make the draft safe. Nothing was committed or broadcast.
            return SpeechOutcome(
                text="",
                commit=None,
                trace=exc.trace,
                scorecard=exc.scorecard,
                candidates=tuple(candidate_texts),
                sanitized=preflight_sanitized,
            )

    # -- Participant protocol -------------------------------------------
    @property
    def participant_id(self) -> str:
        return self.seat_id

    def set_sanitizer(self, sanitizer: Any | None) -> Any | None:
        """Replaces the draft sanitizer and returns the previous one."""
        previous = self.sanitizer
        if sanitizer is not None:
            self.sanitizer = sanitizer
        return previous

    def _reasoning_step(
        self,
        stage: StageSpec,
        context: Mapping[str, Any] | None,
    ) -> int:
        metadata = context.get("stage_metadata") if isinstance(context, Mapping) else None
        raw = metadata.get("step") if isinstance(metadata, Mapping) else None
        if raw is None:
            raw = stage.metadata.get("step")
        try:
            if raw is None:
                raise TypeError("step is unavailable")
            return int(raw)
        except (TypeError, ValueError):
            return int(self.timeline.info().head_step) + 1

    def _timeline_context_text(self, step: int, limit: int = 64) -> str:
        try:
            context = self.timeline.retrieve_context(
                int(step), self._default_query()
            )
        except (KeyError, ValueError):
            return "Recent canonarc timeline:\n- unavailable"
        episodes = list(getattr(context, "episodes", ()) or ())
        return self._format_chronological_episodes(
            episodes,
            limit=limit,
            max_chars=320,
            header="Recent canonarc timeline:",
        )

    def _posterior_text(self) -> str:
        tracker = self.belief_tracker
        if tracker is None:
            return "ConstraintSpace posteriors: unavailable."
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

    def _coordinator_text(
        self,
        plan: CoordinationPlan | None,
        coordination_action: str | None,
    ) -> str:
        if plan is None:
            return "Common-knowledge coordination: unavailable."
        lines = ["Common-knowledge coordination (public-history symmetry breaker):"]
        for member, role in sorted(plan.roles().items()):
            marker = " <-- you" if member == self.seat_id else ""
            lines.append(f"- {member}: {role}{marker}")
        if coordination_action:
            lines.append(
                f"Designated action from group coordination: {coordination_action}"
            )
        return "\n".join(lines)

    def _planning_text(self, planning: PlanningResult) -> str:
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
            lines.append(
                f"- {plan.action_id}: priority={plan.effective_priority:.3f}, "
                f"total={plan.total_value:.3f}, "
                f"exposure={plan.public_exposure:.3f}, "
                f"continuation={plan.continuation_value:.3f}, "
                f"risk={plan.expected_risk:.3f}, "
                f"terminal={plan.terminal_transition}"
            )
        return "\n".join(lines)

    def _action_prompt_context(
        self,
        *,
        planning: PlanningResult | None,
        coord_plan: CoordinationPlan | None,
        step: int,
        coordination_action: str | None,
    ) -> str:
        parts = [self._timeline_context_text(step)]
        if self.belief_tracker is not None:
            parts.append(self._posterior_text())
        parts.append(self._coordinator_text(coord_plan, coordination_action))
        if planning is not None:
            parts.append(self._planning_text(planning))
        parts.append("PLAYBOOK:\n" + self.genome.slot("strategic_playbook.md"))
        return "\n\n".join(parts)

    def _action_context_text(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
    ) -> str:
        options = ", ".join(
            f"{candidate.action_id} ({candidate.label})" for candidate in legal_actions
        )
        stimulus = str(stage.metadata.get("stimulus") or "").strip()
        stimulus_line = f"{stimulus}\n" if stimulus else ""
        return (
            f"Stage {stage.stage_id} ({stage.kind}).\n"
            f"{stimulus_line}"
            f"Available action ids: {options}.\n"
            "Choose one action id. Use only the supplied actions and do not invent hidden facts."
        )

    def _call_action_model(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context_text: str | None = None,
    ) -> str | None:
        if not self.use_llm_for_actions:
            return None
        if bool(getattr(self.client, "is_stub", False)) and getattr(
            self.client, "stub_responder", None
        ) is None:
            return None
        sections = [self._action_context_text(stage, legal_actions)]
        if context_text:
            sections.insert(0, context_text)
        prompt = (
            "\n\n".join(sections)
            + "\nReturn strict JSON: {\"action_id\": \"...\"}."
        )
        try:
            with self.client.stage("action"):
                raw_content, _usage = self.client.call_json_api(
                    prompt,
                    system_prompt=(
                        "You are choosing one legal action in a multi-agent game. "
                        "Return only JSON with an action_id from the supplied list."
                    ),
                    temperature=0.0,
                )
        except Exception:  # noqa: BLE001 - action fallback must never crash a match
            return None
        clean = re.sub(r"<think>.*?</think>", "", str(raw_content), flags=re.I | re.S)
        clean = re.sub(r"<think>.*", "", clean, flags=re.I | re.S).strip()
        payload: Any = None
        for candidate in (clean, clean[clean.find("{") : clean.rfind("}") + 1]):
            try:
                payload = json.loads(candidate)
            except (TypeError, ValueError):
                continue
            if isinstance(payload, Mapping):
                break
        if not isinstance(payload, Mapping):
            return None
        for key in ("action_id", "action", "choice"):
            raw = payload.get(key)
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
        return None

    def _fallback_action(
        self,
        legal_actions: Sequence[ActionCandidate],
        context: Mapping[str, Any],
    ) -> str:
        preferred = context.get("preferred_action_id")
        ids = [str(candidate.action_id) for candidate in legal_actions]
        if isinstance(preferred, str) and preferred in ids:
            return preferred
        preferred_metadata = context.get("stage_metadata") or {}
        if isinstance(preferred_metadata, Mapping):
            preferred = preferred_metadata.get("preferred_action_id")
            if isinstance(preferred, str) and preferred in ids:
                return preferred
        # Cautious deterministic defaults keep offline smoke matches public and
        # convention-safe.  A live model can override every one of these.
        for preferred_id in ("speak", "approve", "pass", "propose"):
            if preferred_id in ids:
                return preferred_id
        if ids and ids[0].startswith("propose:"):
            return ids[0]
        return ids[0] if ids else ""

    def _coordination_assignment(
        self,
        legal_actions: Sequence[ActionCandidate],
        coord_plan: CoordinationPlan | None,
        history_token: str,
    ) -> str | None:
        coordinator = self.coordinator
        if coordinator is None or coord_plan is None:
            return None
        if self.seat_id not in coord_plan.group_members:
            return None
        if len(coord_plan.group_members) < 2:
            return None
        if not coordinator.active_groups():
            return None
        config: Mapping[str, Any] | None = None
        for candidate in legal_actions:
            raw = candidate.metadata.get("coordination")
            if isinstance(raw, Mapping):
                config = raw
                break
        if config is None:
            return None
        try:
            assignments = coordinator.sabotage_assignments(
                required_failures=int(config.get("required_failures", 0)),
                group_members=coord_plan.group_members,
                on_team=config.get("on_team"),
                history_token=history_token,
                fail_action=str(config.get("fail_action", "fail")),
                pass_action=str(config.get("pass_action", "pass")),
            )
        except (TypeError, ValueError):
            return None
        assigned = assignments.get(self.seat_id)
        ids = {str(candidate.action_id) for candidate in legal_actions}
        if assigned is not None and str(assigned) in ids:
            return str(assigned)
        return None

    def select_action(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: Mapping[str, Any] | None = None,
    ) -> str:
        """Returns one legal action id using a selector, the client, or fallback."""
        active_context: dict[str, Any] = dict(context or {})
        ids = [str(candidate.action_id) for candidate in legal_actions]
        if self.action_selector is not None:
            try:
                raw = self.action_selector(stage, legal_actions, active_context)
            except TypeError:
                raw = self.action_selector(stage, legal_actions)
            if isinstance(raw, TurnDecision):
                raw = raw.action_id
            if isinstance(raw, str) and raw in ids:
                return raw

        self._ensure_reasoning(active_context)
        step = self._reasoning_step(stage, active_context)
        planning: PlanningResult | None = None
        coord_plan: CoordinationPlan | None = None
        coordination_action: str | None = None
        allowed_actions = list(legal_actions)
        if (
            self.belief_tracker is not None
            and self.coordinator is not None
            and self.planner is not None
        ):
            try:
                history_token = self.coordinator.public_history_token()
                coord_plan = self.coordinator.plan(history_token=history_token)
                self.last_coordination_plan = coord_plan
                planning = self.planner.evaluate(
                    legal_actions,
                    step=step,
                    actor_id=self.seat_id,
                    legal_actions=ids,
                    history_token=history_token,
                )
                self.last_planning_result = planning
                kept_ids = {plan.action_id for plan in planning.candidates}
                if kept_ids:
                    allowed_actions = [
                        candidate
                        for candidate in legal_actions
                        if str(candidate.action_id) in kept_ids
                    ]
                coordination_action = self._coordination_assignment(
                    legal_actions, coord_plan, history_token
                )
            except Exception:  # noqa: BLE001 - reasoning fallback must not crash a match
                self.counters["reasoning_fallbacks"] = (
                    self.counters.get("reasoning_fallbacks", 0) + 1
                )
                planning = None
                coord_plan = None
                coordination_action = None
                allowed_actions = list(legal_actions)

        context_text: str | None = None
        if self.belief_tracker is not None:
            try:
                context_text = self._action_prompt_context(
                    planning=planning,
                    coord_plan=coord_plan,
                    step=step,
                    coordination_action=coordination_action,
                )
            except Exception:  # noqa: BLE001 - prompt context is best-effort
                context_text = None
        allowed_ids = [str(candidate.action_id) for candidate in allowed_actions]
        planned_catastrophic_ids: set[str] = set()
        if planning is not None:
            planned_catastrophic_ids = {
                plan.action_id
                for plan in planning.candidates
                if bool(plan.catastrophic)
            }
            planned_catastrophic_ids.update(
                str(action_id)
                for action_id in getattr(planning, "catastrophic_action_ids", ())
            )
        non_catastrophic_ids = {
            str(candidate.action_id)
            for candidate in legal_actions
            if not bool(candidate.catastrophic)
            and str(candidate.action_id) not in planned_catastrophic_ids
        }
        if coordination_action is not None and coordination_action in non_catastrophic_ids:
            return coordination_action
        proposed = self._call_action_model(
            stage, allowed_actions, context_text=context_text
        )
        if proposed is not None and proposed in allowed_ids:
            return proposed
        if planning is not None:
            preferred = active_context.get("preferred_action_id")
            if not isinstance(preferred, str):
                metadata = active_context.get("stage_metadata")
                if isinstance(metadata, Mapping):
                    preferred = metadata.get("preferred_action_id")
            if isinstance(preferred, str) and preferred in allowed_ids:
                return preferred
            if coordination_action and coordination_action in allowed_ids:
                return coordination_action
            if planning.candidates:
                best = max(
                    planning.candidates,
                    key=lambda plan: (plan.effective_priority, plan.action_id),
                )
                if best.action_id in allowed_ids:
                    return best.action_id
            if allowed_ids:
                return allowed_ids[0]
        return self._fallback_action(legal_actions, active_context)

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: Mapping[str, Any] | None = None,
    ) -> TurnDecision:
        """Participant entry point: chooses an action and, for speech, safe text."""
        active_context: dict[str, Any] = dict(context or {})
        metadata = dict(stage.metadata)
        speech_stage = bool(metadata.get("speech")) or any(
            str(candidate.action_id) == "speak" for candidate in legal_actions
        )
        self.counters["actions"] += 1
        if speech_stage:
            step = int(
                metadata.get(
                    "step",
                    int(self.timeline.info().head_step) + 1,
                )
            )
            draft = active_context.get("speech_draft")
            if draft is None:
                draft = metadata.get("speech_draft")
            candidate_texts = [str(draft)] if isinstance(draft, str) else None
            injected_sanitizer = active_context.get("sanitizer")
            previous_sanitizer = self.sanitizer
            if callable(injected_sanitizer):
                self.sanitizer = injected_sanitizer
            self._ensure_reasoning(active_context)
            try:
                raw_scope = str(metadata.get("speech_scope", "public"))
                raw_group = metadata.get("group_members") or ()
                group_members = (
                    tuple(str(item) for item in raw_group if str(item))
                    if isinstance(raw_group, Sequence)
                    and not isinstance(raw_group, (str, bytes))
                    else ()
                )
                outcome = self.generate_public_speech(
                    step,
                    stimulus=str(metadata.get("stimulus", stage.stage_id)),
                    candidates=candidate_texts,
                    action_candidates=legal_actions,
                    speech_scope=raw_scope,
                    group_members=group_members,
                )
            finally:
                self.sanitizer = previous_sanitizer
            self.counters["speeches"] += 1
            self.last_speech_outcome = outcome
            sanitized = bool(getattr(outcome, "sanitized", False))
            trace = getattr(outcome, "trace", None)
            if trace is not None:
                attempts = getattr(trace, "verification_traces", ()) or ()
                sanitized = sanitized or any(
                    str(getattr(attempt, "label", "")) == "sanitized"
                    for attempt in attempts
                )
            if sanitized:
                self.counters["verification_sanitizations"] += 1
            action_id = self._fallback_action(legal_actions, active_context)
            if action_id == "speak":
                action_id = "speak"
            return TurnDecision(
                actor_id=self.seat_id,
                stage_id=stage.stage_id,
                action_id=action_id,
                public_text=str(outcome.text or ""),
                reasoning="speech generated and verified",
            )
        action_id = self.select_action(stage, legal_actions, context=active_context)
        return TurnDecision(
            actor_id=self.seat_id,
            stage_id=stage.stage_id,
            action_id=action_id,
            metadata={"selected_from": len(legal_actions)},
        )

    # -- Safe fallback --------------------------------------------------
    def _fallback_sanitizer(
        self,
        ctx: Any,
        draft_text: str,
        scorecard: VerificationScorecard,
    ) -> str:
        _ = (ctx, draft_text, scorecard)
        return _SAFE_FALLBACK_SPEECH

    # -- Participant conveniences --------------------------------------
    def finish_match(self, seat_metrics: Any) -> None:
        self.metrics = seat_metrics
        if self.belief_tracker is not None and self.timeline is not None:
            try:
                final_step = int(self.timeline.info().head_step) + 1
                self.belief_tracker.write_role_credences(
                    self.timeline, step=max(1, final_step)
                )
            except (KeyError, TypeError, ValueError):
                pass

    def record_public_speech(
        self,
        step: int,
        text: str,
        *,
        error_on_unsafe: bool = False,
    ) -> SpeechOutcome:
        """Explicit entry point used when the environment already chooses speech."""
        return self.generate_public_speech(step, candidates=[text])


__all__ = [
    "CounterArcAgent",
    "SpeechDeltaExtractor",
    "SpeechOutcome",
]
