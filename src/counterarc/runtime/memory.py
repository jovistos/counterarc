"""Private canonarc memory, P1 opponent commitment tracking, and breach detection.

``WorldMemoryAdapter`` owns exactly one seat's ``canonarc.World``.  Every
visible observation is committed as a canonical episode plus a scope-correct
epistemic update.  Utterances are parsed into explicit ``CommitmentRecord``
rows, and later observed actions carrying typed ``commitment_effects`` are
checked against still-active commitments.  A breach is only reported when the
actor's own POV contains no intervening justifying episode.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from canonarc import POVSpec, World, WorldPlugins
from canonarc.engine.config import RetrievalQuery
from canonarc.models import (
    CommitmentPolarity,
    CommitmentRecord,
    DirectedEdgeRecord,
    EntityRecord,
    EpisodeInput,
    EpistemicUpdate,
    ObservedBehavior,
    StepDelta,
)
from canonarc.policy import VerificationPolicy, WorldPolicy
from canonarc.store.protocols import TimelineBranchConflictError
from canonarc.tom import ContradictionDetector

from counterarc.core.channels import SpeechActSpec
from counterarc.core.epistemic_ir import (
    ActionLikelihoodOp,
    CommitmentObservedOp,
    ObservationEvent,
    extract_relational_stances,
)


@dataclass(frozen=True)
class OpponentBreachEvent:
    """A newly detected breach or facade reversal by another seat."""

    actor_id: str
    step: int
    commitment_id: str
    predicate: str = ""
    polarity: str = ""
    target_ids: tuple[str, ...] = ()
    channel_scope: str = ""
    summary: str = ""
    kind: str = "commitment_breach"

    def to_dict(self) -> dict[str, Any]:
        return {
            "actor_id": self.actor_id,
            "step": int(self.step),
            "commitment_id": self.commitment_id,
            "predicate": self.predicate,
            "polarity": self.polarity,
            "target_ids": list(self.target_ids),
            "channel_scope": self.channel_scope,
            "summary": self.summary,
            "kind": self.kind,
        }


@dataclass(frozen=True)
class MemorySnapshot:
    """Exact snapshot of :class:`WorldMemoryAdapter` ledgers and timeline step."""

    timeline_id: str
    head_step: int
    registered_entities: frozenset[str]
    ingested_events: frozenset[str]
    commitments: tuple[CommitmentRecord, ...]
    behaviors: tuple[ObservedBehavior, ...]
    seen_commitment_ids: frozenset[str]
    self_speech_steps: frozenset[int]
    active_commitments: dict[tuple[str, str], dict[str, CommitmentRecord]]
    facade_reversals: tuple[Any, ...]


def format_episodes(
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
        episode_id = str(episode.episode_id or f"idx_{idx}")
        if episode_id in seen_ids:
            continue
        seen_ids.add(episode_id)
        episode_step = int(episode.step)
        summary = str(episode.summary).strip()
        signature = (episode_step, summary)
        if episode_id.startswith("ep_speech_") and signature in seen_step_summaries:
            continue
        seen_step_summaries.add(signature)
        deduped.append((episode_step, idx, episode))
    deduped.sort(key=lambda item: (item[0], item[1]))
    superseded_kinds: set[str] = set()
    for _step, _idx, episode in deduped:
        try:
            meta = episode.metadata
        except AttributeError:
            meta = None
        if isinstance(meta, Mapping):
            target = meta.get("supersedes_kind")
            if isinstance(target, str) and target.strip():
                superseded_kinds.add(target.strip())
    latest_by_kind: dict[str, tuple[int, int, Any]] = {}
    if superseded_kinds:
        for item in deduped:
            pred = str(item[2].predicate).strip()
            if pred in superseded_kinds:
                latest_by_kind[pred] = item
    active_episodes = [
        item[2]
        for item in sorted(latest_by_kind.values(), key=lambda entry: (entry[0], entry[1]))
    ]
    historical = [
        item
        for item in deduped
        if str(item[2].predicate).strip() not in superseded_kinds
    ]
    if active_episodes:
        lines.append("Active turn state (latest superseding observations):")
        for episode in active_episodes:
            lines.append(
                f"- step {int(episode.step)} "
                f"[{episode.predicate}] "
                f"{str(episode.summary)[:max_chars]}"
            )
    seed_episodes = [item[2] for item in historical if item[0] == 0]
    later_episodes = [item[2] for item in historical if item[0] > 0]
    keep_later = later_episodes[-max(1, int(limit)) :]
    for episode in (*seed_episodes, *keep_later):
        lines.append(
            f"- step {int(episode.step)} "
            f"[{episode.predicate}] "
            f"{str(episode.summary)[:max_chars]}"
        )
    if len(lines) == 1:
        lines.append("- (no visible episodes)")
    return "\n".join(lines)


class CommitmentParser:
    """Deterministic extraction of explicit commitments from an utterance."""

    _VERBS = (
        "support",
        "approve",
        "endorse",
        "trust",
        "vouch",
        "protect",
        "include",
        "put",
        "add",
        "promise",
        "oppose",
        "reject",
        "distrust",
        "accuse",
        "suspect",
        "exclude",
        "leave out",
        "keep out",
        "remove",
    )

    @classmethod
    def extract_stances(
        cls,
        text: str,
        *,
        actor_id: str,
        entities: Collection[str],
    ) -> tuple[tuple[str, str, str], ...]:
        """Extracts ``(claim_kind, polarity, target_id)`` stances from verified prose."""
        return extract_relational_stances(text, actor_id=actor_id, entities=entities)

    @classmethod
    def extract(
        cls,
        text: str,
        *,
        actor_id: str,
        entities: Collection[str],
        step: int,
    ) -> tuple[CommitmentRecord, ...]:
        clean = str(text).strip()
        if not clean:
            return ()
        clauses = [
            part.strip()
            for part in re.split(
                r"[.!?;]+|\b(?:but|however|while|whereas)\b", clean, flags=re.I
            )
            if part.strip()
        ]
        entity_list = sorted(
            (str(entity) for entity in entities if str(entity)),
            key=lambda item: (-len(item), item),
        )
        records: list[CommitmentRecord] = []
        seen: set[tuple[str, str, str]] = set()
        for clause in clauses:
            targets = [
                entity
                for entity in entity_list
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
                r"\b(?:support|approve|trust|vouch|protect|include|put|add|endorse)\b",
                lowered,
            )
            if negated is not None:
                if re.search(r"\b(?:include|put|add)\b", lowered):
                    matches.append(("include", "exclude"))
                elif "protect" in lowered:
                    matches.append(("protect", "deny"))
                elif "trust" in lowered or "vouch" in lowered:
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
            elif re.search(r"\b(?:trust|vouch)\b", lowered):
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
                        f"{step}:{actor_id}:{predicate}:{polarity}:{target}:{clause}".encode()
                    ).hexdigest()
                    records.append(
                        CommitmentRecord(
                            commitment_id=f"c_{digest[:12]}",
                            actor_id=str(actor_id),
                            predicate=predicate,
                            polarity=cast(CommitmentPolarity, polarity),
                            target_ids=(target,),
                            step=int(step),
                            metadata={
                                "source": "utterance",
                                "summary": clause[:200],
                            },
                        )
                    )
        return tuple(records)

    @classmethod
    def from_speech_acts(
        cls,
        acts: Sequence[SpeechActSpec],
        *,
        actor_id: str,
        step: int,
        source: str = "structured_speech_act",
    ) -> tuple[CommitmentRecord, ...]:
        records: list[CommitmentRecord] = []
        for act in acts:
            for target in act.target_ids or ("",):
                digest = hashlib.sha1(
                    f"{step}:{actor_id}:{act.predicate}:{act.polarity}:{target}".encode()
                ).hexdigest()
                records.append(
                    CommitmentRecord(
                        commitment_id=f"c_{digest[:12]}",
                        actor_id=str(actor_id),
                        predicate=str(act.predicate),
                        polarity=cast(CommitmentPolarity, act.polarity),
                        target_ids=(str(target),) if target else (),
                        step=int(step),
                        metadata={
                            "source": source,
                            "summary": act.summary[:200],
                        },
                    )
                )
        return tuple(records)


class WorldMemoryAdapter:
    """One seat's private canonarc timeline plus P1 commitment bookkeeping."""

    def __init__(
        self,
        focal_id: str,
        *,
        seat_ids: Sequence[str] = (),
        fact_predicates: Sequence[str] = (),
        embedder: Any | None = None,
        world: World | None = None,
        policy: WorldPolicy | None = None,
        timeline_id: str = "main",
    ) -> None:
        self.focal_id = str(focal_id)
        self.fact_predicates = tuple(str(item) for item in fact_predicates)
        if world is None:
            effective_policy = policy or WorldPolicy.full(
                verification=VerificationPolicy(
                    default_observer_povs="public",
                    fact_predicates=self.fact_predicates,
                )
            )
            plugins = WorldPlugins(embedder=embedder) if embedder is not None else None
            self.world = World.ephemeral(policy=effective_policy, plugins=plugins)
        else:
            self.world = world
        self.timeline = self.world.timeline(timeline_id)
        self._registered_entities: set[str] = set()
        self._ingested_events: set[str] = set()
        self._commitments: list[CommitmentRecord] = []
        self._behaviors: list[ObservedBehavior] = []
        self._seen_commitment_ids: set[str] = set()
        self._self_speech_steps: set[int] = set()
        self._active_commitments: dict[tuple[str, str], dict[str, CommitmentRecord]] = {}
        self._facade_reversals: list[Any] = []
        for entity_id in (self.focal_id, *seat_ids):
            self.register_entity(entity_id)

    # -- Snapshots & Forking --------------------------------------------
    def snapshot(self) -> MemorySnapshot:
        """Captures an exact snapshot of adapter ledgers and timeline position."""
        return MemorySnapshot(
            timeline_id=str(self.timeline.timeline_id),
            head_step=int(self.timeline.info().head_step),
            registered_entities=frozenset(self._registered_entities),
            ingested_events=frozenset(self._ingested_events),
            commitments=tuple(self._commitments),
            behaviors=tuple(self._behaviors),
            seen_commitment_ids=frozenset(self._seen_commitment_ids),
            self_speech_steps=frozenset(self._self_speech_steps),
            active_commitments={
                scope_key: dict(bucket)
                for scope_key, bucket in self._active_commitments.items()
            },
            facade_reversals=tuple(self._facade_reversals),
        )

    def restore(self, snap: MemorySnapshot) -> None:
        """Restores adapter ledgers and rolls the timeline back to ``snap.head_step``."""
        if str(self.timeline.timeline_id) != snap.timeline_id:
            self.timeline = self.world.timeline(snap.timeline_id)
        current_head = int(self.timeline.info().head_step)
        if current_head > int(snap.head_step):
            try:
                self.timeline.rollback_to(int(snap.head_step), force=False)
            except TimelineBranchConflictError:
                # Preserve child branches forked past snap.head_step on the
                # shared world by continuing from a clean branch at head_step.
                branch_name = f"{self.focal_id}_restore_{uuid.uuid4().hex[:8]}"
                self.timeline = self.timeline.branch(int(snap.head_step), branch_name)
        self._registered_entities = set(snap.registered_entities)
        self._ingested_events = set(snap.ingested_events)
        self._commitments = list(snap.commitments)
        self._behaviors = list(snap.behaviors)
        self._seen_commitment_ids = set(snap.seen_commitment_ids)
        self._self_speech_steps = set(snap.self_speech_steps)
        self._active_commitments = {
            scope_key: dict(bucket)
            for scope_key, bucket in snap.active_commitments.items()
        }
        self._facade_reversals = list(snap.facade_reversals)

    def fork(self) -> WorldMemoryAdapter:
        """Returns an isolated adapter on a structurally shared branched timeline."""
        snap = self.snapshot()
        branch_name = f"{self.focal_id}_fork_{uuid.uuid4().hex[:8]}"
        branch_tl = self.timeline.branch(snap.head_step, branch_name)
        clone = object.__new__(WorldMemoryAdapter)
        clone.focal_id = self.focal_id
        clone.fact_predicates = self.fact_predicates
        clone.world = self.world
        clone.timeline = branch_tl
        clone._registered_entities = set(snap.registered_entities)
        clone._ingested_events = set(snap.ingested_events)
        clone._commitments = list(snap.commitments)
        clone._behaviors = list(snap.behaviors)
        clone._seen_commitment_ids = set(snap.seen_commitment_ids)
        clone._self_speech_steps = set(snap.self_speech_steps)
        clone._active_commitments = {
            scope_key: dict(bucket)
            for scope_key, bucket in snap.active_commitments.items()
        }
        clone._facade_reversals = list(snap.facade_reversals)
        return clone

    # -- Entities -------------------------------------------------------
    def register_entity(self, entity_id: str) -> None:
        clean = str(entity_id)
        if not clean or clean in self._registered_entities:
            return
        self.timeline.entities.register(
            EntityRecord(entity_id=clean, canonical_name=clean, kind="character"),
            step=0,
        )
        self._registered_entities.add(clean)

    def register_entities(self, entity_ids: Sequence[str]) -> None:
        for entity_id in entity_ids:
            self.register_entity(entity_id)

    @property
    def entities(self) -> frozenset[str]:
        return frozenset(self._registered_entities)

    # -- POV retrieval --------------------------------------------------
    def _query(self, *, public: bool, limit: int) -> RetrievalQuery:
        return RetrievalQuery(
            pov=POVSpec.public() if public else POVSpec.single(self.focal_id),
            top_k_episodes=int(limit),
            top_k_voice=0,
            fallback_on_empty_mentions="all",
            skip_semantic_scoring=True,
            inclusive=True,
        )

    def retrieve_pov_episodes(self, step: int, *, limit: int = 96) -> tuple[Any, ...]:
        context = self.timeline.retrieve_context(
            int(step), self._query(public=False, limit=limit)
        )
        return tuple(context.episodes or ())

    def retrieve_public_episodes(self, step: int, *, limit: int = 96) -> tuple[Any, ...]:
        context = self.timeline.retrieve_context(
            int(step), self._query(public=True, limit=limit)
        )
        return tuple(context.episodes or ())

    # -- Commitment bookkeeping ----------------------------------------
    @property
    def commitments(self) -> tuple[CommitmentRecord, ...]:
        return tuple(self._commitments)

    def active_commitments(
        self,
        actor_id: str | None = None,
        step: int | None = None,
    ) -> tuple[CommitmentRecord, ...]:
        """Returns currently active (unsuperseded, unretired) commitments."""
        target_actor = None if actor_id is None else str(actor_id)
        max_step = None if step is None else int(step)
        records: list[CommitmentRecord] = []
        for (bucket_actor, _scope), bucket in self._active_commitments.items():
            if target_actor is not None and bucket_actor != target_actor:
                continue
            for record in bucket.values():
                if max_step is not None and int(record.step) > max_step:
                    continue
                records.append(record)
        return tuple(records)

    @property
    def observed_behaviors(self) -> tuple[ObservedBehavior, ...]:
        return tuple(self._behaviors)

    @property
    def facade_reversals(self) -> tuple[Any, ...]:
        return tuple(self._facade_reversals)

    def _detect_cross_channel_reversals(
        self,
        records: Sequence[CommitmentRecord],
        *,
        channel_scope: str,
        step: int,
    ) -> list[OpponentBreachEvent]:
        """Detects cross-channel hypocrisy (e.g. bilateral vs summit reversals)."""
        opposite = {
            "affirm": "deny",
            "deny": "affirm",
            "include": "exclude",
            "exclude": "include",
        }
        edges: list[DirectedEdgeRecord] = []
        edge_meta: dict[tuple[str, str, int], tuple[CommitmentRecord, str]] = {}
        new_scope = str(channel_scope or "public")
        for record in records:
            actor = str(record.actor_id)
            if actor == self.focal_id:
                continue
            opp_pol = opposite.get(str(record.polarity))
            if opp_pol is None:
                continue
            key = "|".join(
                (
                    record.predicate,
                    ",".join(sorted(str(target) for target in record.target_ids)),
                )
            )
            for (bucket_actor, bucket_scope), bucket in self._active_commitments.items():
                if bucket_actor != actor or bucket_scope == new_scope:
                    continue
                prior = bucket.get(key)
                if prior is None or str(prior.polarity) != opp_pol:
                    continue
                prior_step = int(prior.step)
                effective_step = int(step)
                if effective_step <= prior_step:
                    effective_step = prior_step + 1
                for target in record.target_ids:
                    t_id = str(target)
                    edges.append(
                        DirectedEdgeRecord(
                            source_id=actor,
                            target_id=t_id,
                            relation_type="facade",
                            state={"stance": str(record.polarity)},
                            prior_state={"stance": str(prior.polarity)},
                            prior_step=prior_step,
                            valid_from_step=effective_step,
                        )
                    )
                    edge_meta[(actor, t_id, effective_step)] = (prior, bucket_scope)
        if not edges:
            return []
        detector = ContradictionDetector(self.timeline)
        detected = detector.detect_facade_reversals(edges, timeline=self.timeline)
        events: list[OpponentBreachEvent] = []
        for contradiction in detected:
            self._facade_reversals.append(contradiction)
            t_id = contradiction.target_ids[0] if contradiction.target_ids else ""
            meta = edge_meta.get(
                (contradiction.actor_id, t_id, int(contradiction.step))
            )
            prior_rec = meta[0] if meta is not None else None
            prior_scope = meta[1] if meta is not None else new_scope
            if prior_rec is not None:
                prior_bucket = self._active_commitments.get(
                    (str(contradiction.actor_id), prior_scope)
                )
                if prior_bucket is not None:
                    prior_key = "|".join(
                        (
                            prior_rec.predicate,
                            ",".join(sorted(str(target) for target in prior_rec.target_ids)),
                        )
                    )
                    if prior_bucket.get(prior_key) is prior_rec:
                        prior_bucket.pop(prior_key, None)
            events.append(
                OpponentBreachEvent(
                    actor_id=str(contradiction.actor_id),
                    step=int(step),
                    commitment_id=(
                        str(prior_rec.commitment_id)
                        if prior_rec is not None
                        else f"facade_{contradiction.actor_id}_{t_id}_{step}"
                    ),
                    predicate=str(prior_rec.predicate) if prior_rec is not None else "",
                    polarity=str(prior_rec.polarity) if prior_rec is not None else "",
                    target_ids=tuple(contradiction.target_ids),
                    channel_scope=f"{prior_scope}->{new_scope}",
                    summary=str(contradiction.summary),
                    kind="facade_reversal",
                )
            )
        return events

    def _store_commitments(self, records: Sequence[CommitmentRecord], channel_scope: str) -> None:
        for record in records:
            if record.commitment_id in self._seen_commitment_ids:
                continue
            self._seen_commitment_ids.add(record.commitment_id)
            self._commitments.append(record)
            actor = str(record.actor_id)
            scope_key = (actor, str(channel_scope or "public"))
            bucket = self._active_commitments.setdefault(scope_key, {})
            # A later statement on the same predicate and targets supersedes
            # the earlier polarity; both can never remain active at once.
            key = "|".join(
                (
                    record.predicate,
                    ",".join(sorted(str(target) for target in record.target_ids)),
                )
            )
            bucket[key] = record

    def _store_behavior(self, behavior: ObservedBehavior) -> None:
        self._behaviors.append(behavior)

    def detect_self_contradictions(self) -> tuple[Any, ...]:
        if not self._commitments or not self._behaviors:
            return ()
        detector = ContradictionDetector(self.timeline)
        return tuple(
            detector.detect_commitment_breaches(
                self._commitments,
                self._behaviors,
                timeline=self.timeline,
                actor_ids=(self.focal_id,),
            )
        )

    # -- Event ingestion -------------------------------------------------
    def ingest_event(self, event: ObservationEvent) -> tuple[OpponentBreachEvent, ...]:
        if event.event_id in self._ingested_events:
            return ()
        metadata = dict(event.metadata)
        if event.channel_id is not None:
            metadata.setdefault("channel_id", event.channel_id)
        if event.utterance_text is not None:
            metadata.setdefault("utterance_text", event.utterance_text)
        if event.supersedes_kind is not None:
            metadata.setdefault("supersedes_kind", str(event.supersedes_kind))
        metadata.setdefault("scope", event.scope)

        commitments: list[CommitmentRecord] = []
        is_self_utterance = bool(
            event.utterance_text
            and event.actor_id is not None
            and str(event.actor_id) == self.focal_id
        )
        already_committed_self = is_self_utterance and int(event.step) in self._self_speech_steps
        if event.utterance_text and event.actor_id and not already_committed_self:
            commitments.extend(
                CommitmentParser.extract(
                    event.utterance_text,
                    actor_id=str(event.actor_id),
                    entities=self._registered_entities,
                    step=int(event.step),
                )
            )
        for op in event.epistemic_ops:
            if not isinstance(op, CommitmentObservedOp):
                continue
            if op.commitments:
                commitments.extend(
                    CommitmentParser.from_speech_acts(
                        op.commitments,
                        actor_id=str(op.actor_id),
                        step=int(event.step),
                    )
                )
            elif op.summary:
                commitments.extend(
                    CommitmentParser.extract(
                        op.summary,
                        actor_id=str(op.actor_id),
                        entities=self._registered_entities,
                        step=int(event.step),
                    )
                )
        if commitments:
            metadata["commitments"] = [record.model_dump() for record in commitments]

        believed = {"summary": event.summary, **metadata}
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
                **{key: value for key, value in metadata.items() if key != "group_members"},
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
                    observer_chain=list(event.chain or (self.focal_id,)),
                    target_type="episode",
                    target_key=event.event_id,
                    source="perception",
                    believed_payload=believed,
                )
            )
        if event.actor_id:
            self.register_entity(str(event.actor_id))
        participants = {event.actor_id: "actor"} if event.actor_id else {}
        witnesses = (
            list(event.group_members)
            if event.scope == "group"
            else list(event.chain)
            if event.scope == "chain"
            else [self.focal_id]
        )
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
                        metadata=metadata,
                    )
                ],
                epistemic_updates=updates,
                commitments=commitments,
            ),
        )
        self._ingested_events.add(event.event_id)

        channel_scope = str(event.channel_id or event.scope)
        breaches: list[OpponentBreachEvent] = []
        if commitments:
            breaches.extend(
                self._detect_cross_channel_reversals(
                    commitments,
                    channel_scope=channel_scope,
                    step=int(event.step),
                )
            )
        self._store_commitments(commitments, channel_scope)

        for op in event.epistemic_ops:
            if not isinstance(op, ActionLikelihoodOp):
                continue
            breaches.extend(
                self._check_action_effects(
                    actor_id=str(op.actor_id),
                    effects=op.commitment_effects,
                    step=int(event.step),
                    channel_scope=channel_scope,
                )
            )
        return tuple(breaches)

    def _check_action_effects(
        self,
        *,
        actor_id: str,
        effects: Sequence[Any],
        step: int,
        channel_scope: str,
    ) -> list[OpponentBreachEvent]:
        _ = channel_scope
        if not effects:
            return []
        detector = ContradictionDetector(self.timeline, require_same_predicate=True)
        found: list[OpponentBreachEvent] = []
        retired: set[tuple[tuple[str, str], str]] = set()
        for effect in effects:
            behavior = ObservedBehavior(
                actor_id=str(actor_id),
                predicate=str(effect.predicate),
                polarity=cast(CommitmentPolarity, effect.polarity),
                target_ids=tuple(str(target) for target in effect.target_ids),
                step=int(step),
            )
            self._store_behavior(behavior)
            if str(actor_id) == self.focal_id:
                continue
            active_for_actor: list[CommitmentRecord] = []
            record_loc: dict[str, tuple[tuple[str, str], str, str]] = {}
            for (b_actor, commitment_scope), bucket in self._active_commitments.items():
                if b_actor != str(actor_id):
                    continue
                for key, record in bucket.items():
                    active_for_actor.append(record)
                    record_loc[str(record.commitment_id)] = (
                        (b_actor, commitment_scope),
                        key,
                        commitment_scope,
                    )
            if not active_for_actor:
                continue
            breaches = detector.detect_commitment_breaches(
                active_for_actor,
                (behavior,),
                actor_ids=(str(actor_id),),
                timeline=self.timeline,
            )
            for contradiction in breaches:
                breached_record = contradiction.commitment
                if breached_record is None:
                    continue
                cid = str(breached_record.commitment_id)
                loc = record_loc.get(cid)
                commitment_scope = loc[2] if loc is not None else "public"
                targets = tuple(sorted(str(t) for t in contradiction.target_ids))
                found.append(
                    OpponentBreachEvent(
                        actor_id=str(actor_id),
                        step=int(step),
                        commitment_id=cid,
                        predicate=str(breached_record.predicate),
                        polarity=str(breached_record.polarity),
                        target_ids=targets,
                        channel_scope=commitment_scope,
                        summary=(
                            f"{actor_id} committed {breached_record.polarity} {breached_record.predicate} "
                            f"on {', '.join(targets)} and then acted against it."
                        ),
                        kind="commitment_breach",
                    )
                )
                if loc is not None:
                    retired.add((loc[0], loc[1]))
        for bucket_key, key in retired:
            self._active_commitments.get(bucket_key, {}).pop(key, None)
        deduped: dict[str, OpponentBreachEvent] = {}
        for breach in found:
            deduped.setdefault(breach.commitment_id, breach)
        return list(deduped.values())

    # -- Direct speech commit -------------------------------------------
    def commit_speech(
        self,
        *,
        step: int,
        text: str,
        channel_id: str,
        scope: str = "public",
        group_members: Sequence[str] = (),
        commitments: Sequence[CommitmentRecord] = (),
    ) -> str:
        """Commits this seat's verified speech to its private timeline."""
        clean = str(text)
        digest = hashlib.sha1(
            f"{step}:{self.focal_id}:{scope}:{channel_id}:{clean}".encode()
        ).hexdigest()
        episode_id = f"ep_speech_{step}_{digest[:12]}"
        metadata: dict[str, Any] = {
            "channel_id": str(channel_id),
            "utterance_text": clean,
            "scope": str(scope),
        }
        if commitments:
            metadata["commitments"] = [record.model_dump() for record in commitments]
        self._self_speech_steps.add(int(step))
        if scope == "group" and group_members:
            members = sorted({str(member) for member in group_members} | {self.focal_id})
            updates = [
                EpistemicUpdate(
                    scope="group",
                    group_members=members,
                    target_type="episode",
                    target_key=episode_id,
                    source="testimony",
                    believed_payload={
                        "summary": clean,
                        "speaker": self.focal_id,
                        "group_members": members,
                        **(
                            {"commitments": metadata["commitments"]}
                            if commitments
                            else {}
                        ),
                    },
                )
            ]
            witnesses = members
        else:
            updates = [
                EpistemicUpdate(
                    scope="public",
                    target_type="episode",
                    target_key=episode_id,
                    source="testimony",
                    believed_payload={
                        "summary": clean,
                        "speaker": self.focal_id,
                        **(
                            {"commitments": metadata["commitments"]}
                            if commitments
                            else {}
                        ),
                    },
                )
            ]
            witnesses = [self.focal_id]
        self.timeline.commit_step(
            int(step),
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id=episode_id,
                        predicate="group_speech" if scope == "group" else "public_speech",
                        summary=clean,
                        participants={self.focal_id: "speaker"},
                        witnesses=witnesses,
                        metadata=metadata,
                    )
                ],
                epistemic_updates=updates,
                commitments=list(commitments),
            ),
        )
        self._store_commitments(commitments, str(channel_id or scope))
        return episode_id


__all__ = [
    "CommitmentParser",
    "MemorySnapshot",
    "format_episodes",
    "OpponentBreachEvent",
    "WorldMemoryAdapter",
]
