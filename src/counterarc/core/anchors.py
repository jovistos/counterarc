"""Universal domain-neutral anchor participants (random, shallow, flat A0 LLM).

Lives in ``core/`` so both ``suite/`` and environment plugins can instantiate
anchor opponents without violating the 5-layer DAG.
"""

from __future__ import annotations

import math
import random
from collections.abc import Collection, Mapping, Sequence

from canonarc.tom import BeliefSpace

from .channels import StageSpec, TurnDecision, UtteranceSubmission
from .epistemic_ir import (
    ActionCandidate,
    BeliefView,
    EpistemicSeed,
    ObservationEvent,
)
from .json_parse import extract_first_json_object
from .llm import LLMClient
from .ports import BaseParticipantMixin, TurnContext
from .topology import SeatId


def _sanitize_utterance(
    text: str,
    context: TurnContext,
    *,
    fallback: str = "I have no comment.",
) -> str:
    clean = str(text or "").strip()
    if context.sanitizer is not None:
        repaired = str(context.sanitizer.sanitize_unconditional(clean)).strip()
        return repaired if repaired else fallback
    return clean if clean else fallback


class RandomParticipant(BaseParticipantMixin):
    """Seeded uniform random baseline over non-catastrophic legal actions."""

    def __init__(self, participant_id: SeatId, *, seed: int = 0) -> None:
        self.participant_id = str(participant_id)
        self._rng = random.Random(int(seed))

    def observe(self, events: Sequence[ObservationEvent]) -> None:  # noqa: ARG002
        return None

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: TurnContext,
    ) -> TurnDecision:
        pool = [cand for cand in legal_actions if not cand.catastrophic] or list(legal_actions)
        chosen = self._rng.choice(pool).action_id if pool else None
        utterance: UtteranceSubmission | None = None
        if stage.channel is not None or stage.modality in {"communication", "joint"}:
            channel_id = stage.channel.channel_id if stage.channel is not None else stage.stage_id
            utterance = UtteranceSubmission(
                text=_sanitize_utterance("", context),
                channel_id=channel_id,
            )
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id=chosen,
            utterance=utterance,
        )


class ShallowParticipant(BaseParticipantMixin):
    """Deterministic greedy-first / preferred-action anchor over non-catastrophic actions."""

    def __init__(
        self,
        participant_id: SeatId,
        *,
        preferred_action_ids: Sequence[str] = (),
    ) -> None:
        self.participant_id = str(participant_id)
        self.preferred_action_ids = tuple(str(aid) for aid in preferred_action_ids)

    def observe(self, events: Sequence[ObservationEvent]) -> None:  # noqa: ARG002
        return None

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: TurnContext,
    ) -> TurnDecision:
        pool = [cand for cand in legal_actions if not cand.catastrophic] or list(legal_actions)
        chosen: str | None = None
        if pool:
            by_id = {cand.action_id: cand for cand in pool}
            for pref in self.preferred_action_ids:
                if pref in by_id:
                    chosen = pref
                    break
            if chosen is None:
                chosen = pool[0].action_id
        utterance: UtteranceSubmission | None = None
        if stage.channel is not None or stage.modality in {"communication", "joint"}:
            channel_id = stage.channel.channel_id if stage.channel is not None else stage.stage_id
            utterance = UtteranceSubmission(
                text=_sanitize_utterance("", context),
                channel_id=channel_id,
            )
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id=chosen,
            utterance=utterance,
        )


class _FlatBeliefView:
    """Lightweight BeliefView for A0 flat-transcript LLM participants."""

    def __init__(
        self,
        focal_id: str,
        *,
        focal_space: BeliefSpace | None = None,
        public_space: BeliefSpace | None = None,
    ) -> None:
        self.focal_id = str(focal_id)
        self._focal_space = focal_space.copy() if focal_space is not None else None
        self._public_space = public_space.copy() if public_space is not None else None
        self._override_marginals: dict[str, dict[str, float]] = {}

    def set_entity_marginals(self, entity_probs: Mapping[str, Mapping[str, float]]) -> None:
        for entity_id, raw_dist in entity_probs.items():
            clean: dict[str, float] = {}
            for label, val in raw_dist.items():
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fval) and fval >= 0.0:
                    clean[str(label)] = fval
            total = sum(clean.values())
            if total > 0.0:
                self._override_marginals[str(entity_id)] = {
                    lbl: prob / total for lbl, prob in clean.items()
                }

    def _space_for(self, space: str) -> BeliefSpace | None:
        if space == "public" and self._public_space is not None:
            return self._public_space
        return self._focal_space if self._focal_space is not None else self._public_space

    def marginals(self, space: str = "focal") -> dict[str, dict[str, float]]:
        target = self._space_for(space)
        base = target.marginals() if target is not None else {}
        if space != "focal" or not self._override_marginals:
            return {entity: dict(dist) for entity, dist in base.items()}
        merged = {entity: dict(dist) for entity, dist in base.items()}
        for entity, dist in self._override_marginals.items():
            merged[entity] = dict(dist)
        return merged

    def group_marginals(
        self, target_labels: Collection[str], *, space: str = "focal"
    ) -> dict[str, float]:
        targets = {str(lbl) for lbl in target_labels}
        return {
            entity: sum(prob for lbl, prob in dist.items() if lbl in targets)
            for entity, dist in self.marginals(space).items()
        }

    def prob_subset_count(
        self,
        entities: Sequence[str],
        target_labels: Collection[str],
        *,
        min_count: int = 0,
        max_count: int | None = None,
        space: str = "focal",
    ) -> float:
        target = self._space_for(space)
        if target is None:
            return 0.0
        return float(
            target.prob_subset_count(
                list(entities),
                set(target_labels),
                min_count=min_count,
                max_count=max_count,
            )
        )

    def entropies(self) -> dict[str, float]:
        result: dict[str, float] = {}
        if self._focal_space is not None:
            result["focal"] = float(self._focal_space.entropy())
        if self._public_space is not None:
            result["public"] = float(self._public_space.entropy())
        return result


class FlatTranscriptLLMParticipant(BaseParticipantMixin):
    """POV-strict flat-transcript LLM baseline (``A0``) with zero domain hacks.

    Safeguards:
    1. Renders ``action_id`` only (never ``candidate.label``) so plugin
       annotations never leak into ``A0``.
    2. Records all delivered ``ObservationEvent``s (``public``, ``group``,
       ``chain``), pins ``step == 0`` private/group seed events outside
       ``max_history`` truncation, and honors ``event.supersedes_kind``.
    3. Renders both ``stage.stimulus`` and ``context.actor_stimulus``.
    4. Passes generated speech through ``context.sanitizer.sanitize_unconditional``.
    5. Exposes an ``EpistemicSeed``-backed :class:`BeliefView` with optional
       JSON belief-probe refresh on configured event kinds.
    """

    def __init__(
        self,
        participant_id: SeatId,
        *,
        client: LLMClient | None = None,
        game_rules_header: str = "",
        max_history: int = 32,
        belief_refresh_kinds: Collection[str] = (),
        seed: int = 0,
    ) -> None:
        self.participant_id = str(participant_id)
        self.client = client or LLMClient(provider="stub")
        self.game_rules_header = str(game_rules_header).strip()
        self.max_history = max(4, int(max_history))
        self.belief_refresh_kinds = frozenset(str(k) for k in belief_refresh_kinds)
        self._rng = random.Random(int(seed))
        self._pinned_events: list[ObservationEvent] = []
        self._history_events: list[ObservationEvent] = []
        self._belief_view: _FlatBeliefView | None = None
        self._entities: tuple[str, ...] = ()
        self._labels: tuple[str, ...] = ()

    def initialize_epistemics(self, seed: EpistemicSeed) -> None:
        if seed.focal_space is None and seed.public_space is None:
            self._belief_view = None
            return
        self._belief_view = _FlatBeliefView(
            self.participant_id,
            focal_space=seed.focal_space,
            public_space=seed.public_space,
        )
        ref = seed.focal_space or seed.public_space
        if ref is not None:
            self._entities = tuple(str(e) for e in ref.entities)
            self._labels = tuple(str(lbl) for lbl in ref.labels)

    def belief_view(self) -> BeliefView | None:
        return self._belief_view

    def observe(self, events: Sequence[ObservationEvent]) -> None:
        should_refresh = False
        for event in events:
            replaced_pinned = False
            if event.supersedes_kind:
                superseded = str(event.supersedes_kind)
                replaced_pinned = any(
                    item.kind == superseded for item in self._pinned_events
                )
                self._pinned_events = [
                    item for item in self._pinned_events if item.kind != superseded
                ]
                self._history_events = [
                    item for item in self._history_events if item.kind != superseded
                ]
            if (
                int(event.step) == 0 or replaced_pinned
            ) and event.scope in {"chain", "group"}:
                self._pinned_events.append(event)
            else:
                self._history_events.append(event)
            if event.kind in self.belief_refresh_kinds:
                should_refresh = True
        if (
            should_refresh
            and self._belief_view is not None
            and (not self.client.is_stub or self.client.stub_responder is not None)
        ):
            self._refresh_beliefs_via_llm()

    def _format_event(self, event: ObservationEvent) -> str:
        prefix = f"[step {event.step}|{event.scope}|{event.kind}]"
        if event.utterance_text:
            speaker = event.actor_id or "speaker"
            return f"{prefix} {speaker}: {event.utterance_text}"
        return f"{prefix} {event.summary or event.event_id}"

    def _render_history(self) -> str:
        lines: list[str] = []
        for event in self._pinned_events:
            lines.append(self._format_event(event))
        tail = self._history_events[-self.max_history :]
        for event in tail:
            lines.append(self._format_event(event))
        return "\n".join(lines)

    def _refresh_beliefs_via_llm(self) -> None:
        if self._belief_view is None or not self._entities or not self._labels:
            return
        others = [e for e in self._entities if e != self.participant_id]
        if not others:
            return
        prompt = (
            f"{self.game_rules_header}\n\n"
            f"You are {self.participant_id}.\n"
            f"Observed history:\n{self._render_history()}\n\n"
            f"Estimate probability distributions over labels {list(self._labels)} "
            f"for entities {others}.\n"
            'Return JSON: {"beliefs": {"<entity>": {"<label>": <prob>, ...}}}'
        )
        try:
            raw, _usage = self.client.call_json_api(prompt)
            parsed = extract_first_json_object(raw)
        except Exception:  # noqa: BLE001
            return
        if isinstance(parsed, Mapping) and isinstance(parsed.get("beliefs"), Mapping):
            self._belief_view.set_entity_marginals(parsed["beliefs"])

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: TurnContext,
    ) -> TurnDecision:
        legal_ids = [cand.action_id for cand in legal_actions]
        non_cat = [cand.action_id for cand in legal_actions if not cand.catastrophic] or legal_ids
        is_comm = stage.channel is not None or stage.modality in {"communication", "joint"}

        prompt_parts: list[str] = []
        if self.game_rules_header:
            prompt_parts.append(self.game_rules_header)
        prompt_parts.append(f"You are seat {self.participant_id} on stage {stage.stage_id} (step {context.step}).")
        history_text = self._render_history()
        if history_text:
            prompt_parts.append(f"Observed events:\n{history_text}")
        if stage.stimulus:
            prompt_parts.append(f"Stage instructions:\n{stage.stimulus}")
        if context.actor_stimulus:
            prompt_parts.append(f"Seat context:\n{context.actor_stimulus}")
        prompt_parts.append(f"Legal action_ids: {legal_ids}")
        if is_comm:
            prompt_parts.append(
                'Return JSON: {"action_id": "<one of legal action_ids>", '
                '"utterance": "<your public or channel message>"}'
            )
        else:
            prompt_parts.append('Return JSON: {"action_id": "<one of legal action_ids>"}')

        chosen = non_cat[0] if non_cat else None
        raw_speech = ""
        if not self.client.is_stub or self.client.stub_responder is not None:
            try:
                raw, _usage = self.client.call_json_api("\n\n".join(prompt_parts))
                parsed = extract_first_json_object(raw) or {}
            except Exception:  # noqa: BLE001
                parsed = {}
            cand_action = parsed.get("action_id")
            if isinstance(cand_action, str) and cand_action in legal_ids:
                chosen = cand_action
            cand_speech = parsed.get("utterance") or parsed.get("speech") or parsed.get("message")
            if isinstance(cand_speech, str):
                raw_speech = cand_speech

        utterance: UtteranceSubmission | None = None
        if is_comm:
            channel_id = stage.channel.channel_id if stage.channel is not None else stage.stage_id
            utterance = UtteranceSubmission(
                text=_sanitize_utterance(raw_speech, context),
                channel_id=channel_id,
            )
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id=chosen,
            utterance=utterance,
        )


__all__ = [
    "FlatTranscriptLLMParticipant",
    "RandomParticipant",
    "ShallowParticipant",
]
