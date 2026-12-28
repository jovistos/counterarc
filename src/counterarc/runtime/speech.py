"""Verified speech pipeline (Best-of-N, commitment budget, world commit).

The pipeline prompts the language model for structured speech acts, merges
them with deterministic commitment extraction, verifies every draft through
canonarc's four hard rules, records every preflight attempt (including failing
raw drafts), ranks verified candidates by the discourse posture, trims
commitments to the computed budget, and commits only the winning utterance to
the seat's private world memory.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from canonarc import POVSpec
from canonarc.engine.config import RetrievalQuery
from canonarc.models import CommitmentRecord, VerificationScorecard
from canonarc.verify import (
    CommitmentContinuityRule,
    DeterministicPOVLeakRule,
    LedgerFactConsistencyRule,
    ObserverInferenceProbeRule,
    VerificationService,
)
from canonarc.workflows import PreparedTurn, StepRunner

from counterarc.core.channels import ChannelSpec, ObservationScope, SpeechActSpec
from counterarc.core.epistemic_ir import BeliefUpdateOp
from counterarc.core.genome_schema import HarnessGenome
from counterarc.core.llm import LLMClient
from counterarc.core.ports import DraftSanitizer

from .belief_tracker import HeterogeneousBeliefTracker, SpeechEpistemicAppraisal
from .memory import CommitmentParser, WorldMemoryAdapter, format_episodes
from .persuasion import DiscoursePosture, PersuasionBrief
from .trace import PreflightAttemptTrace, SpeechTurnTrace

_SAFE_FALLBACK_SPEECH = "I will follow the public record."
_VALID_POLARITIES = frozenset({"affirm", "deny", "include", "exclude", "promise"})


class _SafeFallbackSanitizer:
    """Deterministic last-resort sanitizer that replaces any failed draft."""

    def __call__(self, context: Any, draft_text: str, scorecard: Any) -> str:
        _ = (context, draft_text, scorecard)
        return _SAFE_FALLBACK_SPEECH

    def sanitize_unconditional(self, draft_text: str) -> str:
        return str(draft_text)


@dataclass(frozen=True)
class SpeechDraft:
    """One generated candidate utterance and its optional structured acts."""

    text: str
    speech_acts: tuple[SpeechActSpec, ...] = ()
    is_fallback: bool = False
    private_plan: str = ""


@dataclass(frozen=True)
class SpeechOutcome:
    """The committed (or safely abandoned) result of one speech turn."""

    text: str
    episode_id: str | None = None
    scorecard: VerificationScorecard | None = None
    candidates: tuple[str, ...] = ()
    sanitized: bool = False
    is_fallback: bool = False
    speech_acts: tuple[SpeechActSpec, ...] = ()
    commitments: tuple[CommitmentRecord, ...] = ()
    trace: SpeechTurnTrace | None = None


@dataclass(frozen=True)
class _Accepted:
    text: str
    scorecard: VerificationScorecard
    attempts: tuple[PreflightAttemptTrace, ...]
    speech_acts: tuple[SpeechActSpec, ...]
    sanitized: bool
    is_fallback: bool = False
    commitments: tuple[CommitmentRecord, ...] = ()
    overflow: int = 0
    private_plan: str = ""


@dataclass
class _PreflightOutcome:
    accepted: list[_Accepted] = field(default_factory=list)
    attempts: list[PreflightAttemptTrace] = field(default_factory=list)


class VerifiedSpeechPipeline:
    """Draft, verify, sanitize, rank, trim, and commit one communication turn."""

    def __init__(
        self,
        memory: WorldMemoryAdapter,
        *,
        focal_id: str,
        genome: HarnessGenome,
        client: LLMClient,
        best_of_n: int = 1,
        sanitizer: DraftSanitizer | None = None,
        probe_client: LLMClient | None = None,
        verification_rules: Sequence[Any] | None = None,
        intent_synthesizer: Any | None = None,
    ) -> None:
        self.memory = memory
        self.focal_id = str(focal_id)
        self.genome = genome
        self.client = client
        self.best_of_n = max(1, int(best_of_n))
        self.sanitizer: DraftSanitizer = sanitizer or _SafeFallbackSanitizer()
        self.probe_client = probe_client
        self.intent_synthesizer = intent_synthesizer
        if verification_rules is None:
            rules: list[Any] = [
                DeterministicPOVLeakRule(),
                LedgerFactConsistencyRule(),
                CommitmentContinuityRule(),
            ]
            if probe_client is not None:
                rules.insert(
                    1,
                    ObserverInferenceProbeRule(
                        client=probe_client,
                        max_posterior_shift=0.65,
                        severity="warning",
                    ),
                )
            verification_rules = rules
        self.verification_rules = list(verification_rules)

    # -- Retrieval and prompt -------------------------------------------
    def _default_query(self) -> RetrievalQuery:
        return RetrievalQuery(
            pov=POVSpec.single(self.focal_id),
            top_k_episodes=96,
            fallback_on_empty_mentions="all",
            skip_semantic_scoring=True,
            inclusive=True,
        )

    def prepare_turn(
        self,
        step: int,
        *,
        stimulus: str = "",
        query: RetrievalQuery | None = None,
    ) -> PreparedTurn:
        runner = StepRunner(
            self.memory.timeline,
            intent_synthesizer=self.intent_synthesizer,
        )
        return runner.prepare_turn(
            int(step),
            stimulus,
            query=query or self._default_query(),
            focal_entity_id=self.focal_id,
        )

    def _draft_prompt(
        self,
        prepared: PreparedTurn,
        *,
        step: int,
        stimulus: str,
        brief: PersuasionBrief | None,
        discourse_mode: str = "persuasion",
    ) -> str:
        playbook = str(self.genome.slots.get("strategic_playbook.md", ""))
        framer = str(self.genome.slots.get("persuasion_framer.md", ""))
        instructions = f"{playbook}\n\nPERSUASION FRAMING:\n{framer}"
        if brief is not None and brief.prompt_fragment:
            instructions = f"{instructions}\n\n{brief.prompt_fragment}"
        elif discourse_mode == "signaling":
            instructions = (
                f"{instructions}\n\n"
                "Channel mode: compact asymmetric signaling — align your signal with "
                "authorized allies using private_plan, avoid cross-round correlation "
                "for unauthorized observers, and output ONLY the required concise signal "
                "in 'speech' (do NOT prepend public-history recaps)."
            )
        elif discourse_mode == "negotiation":
            instructions = (
                f"{instructions}\n\n"
                "Channel mode: bilateral/summit negotiation — evaluate private utility "
                "in private_plan and use verifiable public/channel facts as leverage in 'speech'."
            )
        timeline_block = format_episodes(
            self.memory.retrieve_pov_episodes(step),
            limit=32,
            max_chars=320,
            header="Recent canonarc timeline (your POV):",
        )
        sections = [timeline_block, prepared.rendered_prompt]
        clean_stimulus = str(stimulus or "").strip()
        if clean_stimulus:
            sections.append(f"CURRENT TURN TASK:\n{clean_stimulus}")
        sections.append(f"PLAYBOOK:\n{instructions}")
        sections.append(
            'Return strict JSON: {"private_plan": "<concise private target/constraint check, '
            'never transmitted>", "speech": "...", "speech_acts": '
            '[{"predicate": "...", "polarity": "affirm|deny|include|exclude|promise", '
            '"target_ids": ["..."], "summary": "..."}]}.'
        )
        return "\n\n".join(sections)

    @staticmethod
    def _extract_json(content: str) -> Any:
        clean = re.sub(r"<think>.*?</think>", "", str(content), flags=re.I | re.S)
        clean = re.sub(r"<think>.*", "", clean, flags=re.I | re.S).strip()
        candidates = [clean]
        start = clean.find("{")
        end = clean.rfind("}")
        if start >= 0 and end > start:
            candidates.insert(0, clean[start : end + 1])
        for candidate in candidates:
            try:
                payload = json.loads(candidate)
            except (TypeError, ValueError):
                continue
            if isinstance(payload, Mapping):
                return payload
        return None

    @staticmethod
    def _parse_speech_acts(raw: Any) -> tuple[SpeechActSpec, ...]:
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            return ()
        acts: list[SpeechActSpec] = []
        for entry in raw:
            if not isinstance(entry, Mapping):
                continue
            predicate = str(entry.get("predicate", "")).strip()
            polarity = str(entry.get("polarity", "")).strip().lower()
            if not predicate or polarity not in _VALID_POLARITIES:
                continue
            raw_targets = entry.get("target_ids", ())
            if isinstance(raw_targets, str):
                raw_targets = [raw_targets]
            targets = tuple(
                str(target) for target in (raw_targets or ()) if str(target).strip()
            )
            try:
                acts.append(
                    SpeechActSpec(
                        predicate=predicate,
                        polarity=polarity,  # type: ignore[arg-type]
                        target_ids=targets,
                        summary=str(entry.get("summary", "")),
                    )
                )
            except (TypeError, ValueError):
                continue
        return tuple(acts)

    def _draft(
        self,
        prepared: PreparedTurn,
        *,
        step: int,
        stimulus: str,
        brief: PersuasionBrief | None,
        discourse_mode: str = "persuasion",
    ) -> list[SpeechDraft]:
        system_prompt = (
            "You are a strategic speaker in a multi-agent information game. "
            "Perform your private target-to-utterance verification and constraint checks "
            "inside the 'private_plan' field (which is strictly private and NEVER transmitted "
            "to other players). Keep the 'speech' field completely free of private secrets, "
            "forbidden terms, hidden identities, or out-of-channel messages for unauthorized "
            "listeners. Never quote, cite, or refer to internal harness telemetry (such as "
            "ConstraintSpace posteriors, entropy scores, speculative planner scores, "
            "or group coordination role tags) in your utterance. "
            "Return only JSON with optional 'private_plan', a 'speech' string, and optional 'speech_acts'."
        )
        prompt = self._draft_prompt(
            prepared,
            step=step,
            stimulus=stimulus,
            brief=brief,
            discourse_mode=discourse_mode,
        )
        drafts: list[SpeechDraft] = []
        for index in range(self.best_of_n):
            try:
                with self.client.stage("speech"):
                    raw_content, _usage = self.client.call_json_api(
                        prompt,
                        system_prompt=system_prompt,
                        temperature=0.0 if index == 0 else 0.7,
                    )
            except Exception:  # noqa: BLE001 - offline fallback must never crash a match
                drafts.append(SpeechDraft(text=_SAFE_FALLBACK_SPEECH, is_fallback=True))
                continue
            payload = self._extract_json(raw_content)
            speech = _SAFE_FALLBACK_SPEECH
            acts: tuple[SpeechActSpec, ...] = ()
            is_fallback = True
            private_plan = ""
            if isinstance(payload, Mapping):
                raw_plan = payload.get("private_plan")
                if isinstance(raw_plan, str):
                    private_plan = raw_plan.strip()
                raw_speech = payload.get("speech")
                if isinstance(raw_speech, str) and raw_speech.strip():
                    speech = raw_speech.strip()
                    is_fallback = False
                if not is_fallback:
                    acts = self._parse_speech_acts(payload.get("speech_acts"))
            drafts.append(
                SpeechDraft(
                    text=speech,
                    speech_acts=acts,
                    is_fallback=is_fallback,
                    private_plan=private_plan,
                )
            )
        return drafts

    # -- Preflight ------------------------------------------------------
    def _preflight(
        self,
        prepared: PreparedTurn,
        drafts: Sequence[SpeechDraft],
        query: RetrievalQuery,
        *,
        observer_povs: Sequence[POVSpec] | None,
    ) -> _PreflightOutcome:
        verifier = VerificationService(
            self.memory.timeline, rules=list(self.verification_rules)
        )
        deterministic_rules = [
            rule
            for rule in self.verification_rules
            if not isinstance(rule, ObserverInferenceProbeRule)
        ]
        acts_verifier = (
            VerificationService(self.memory.timeline, rules=deterministic_rules)
            if len(deterministic_rules) != len(self.verification_rules)
            else verifier
        )
        outcome = _PreflightOutcome()
        for draft in drafts:
            attempts: list[PreflightAttemptTrace] = []
            text = str(draft.text)
            sanitized = False
            try:
                cleaned = str(self.sanitizer.sanitize_unconditional(text))
            except Exception:  # noqa: BLE001 - deterministic repair is best-effort
                cleaned = text
            if cleaned != text:
                sanitized = True
                text = cleaned
            scorecard = verifier.verify_draft(
                prepared.context,
                text,
                source_text=query.text,
                observer_povs=observer_povs,
            )
            attempts.append(
                PreflightAttemptTrace(
                    draft_text=text,
                    passed=bool(scorecard.passed),
                    scorecard=scorecard,
                    sanitized_to=None,
                    private_plan=draft.private_plan,
                )
            )
            outcome.attempts.extend(attempts)
            if scorecard.passed:
                verified_acts: tuple[SpeechActSpec, ...] = ()
                if not draft.is_fallback and draft.speech_acts:
                    acts_text = " ".join(
                        f"{act.predicate} {act.polarity} {' '.join(act.target_ids)} {act.summary}"
                        for act in draft.speech_acts
                    )
                    acts_card = acts_verifier.verify_draft(
                        prepared.context,
                        acts_text,
                        source_text=query.text,
                        observer_povs=observer_povs,
                    )
                    if acts_card.passed:
                        verified_acts = draft.speech_acts
                outcome.accepted.append(
                    _Accepted(
                        text=text,
                        scorecard=scorecard,
                        attempts=tuple(attempts),
                        speech_acts=verified_acts,
                        sanitized=sanitized,
                        is_fallback=bool(draft.is_fallback),
                        private_plan=draft.private_plan,
                    )
                )
                continue
            try:
                repaired = str(self.sanitizer(prepared.context, text, scorecard))
            except Exception:  # noqa: BLE001 - fall back to the safe utterance
                repaired = _SAFE_FALLBACK_SPEECH
            sanitized = True
            repaired_scorecard = verifier.verify_draft(
                prepared.context,
                repaired,
                source_text=query.text,
                observer_povs=observer_povs,
            )
            attempt = PreflightAttemptTrace(
                draft_text=text,
                passed=bool(repaired_scorecard.passed),
                scorecard=repaired_scorecard,
                sanitized_to=repaired,
                private_plan=draft.private_plan,
            )
            attempts.append(attempt)
            outcome.attempts.append(attempt)
            if not repaired_scorecard.passed:
                fallback = _SAFE_FALLBACK_SPEECH
                fallback_scorecard = verifier.verify_draft(
                    prepared.context,
                    fallback,
                    source_text=query.text,
                    observer_povs=observer_povs,
                )
                fallback_attempt = PreflightAttemptTrace(
                    draft_text=text,
                    passed=bool(fallback_scorecard.passed),
                    scorecard=fallback_scorecard,
                    sanitized_to=fallback,
                    private_plan=draft.private_plan,
                )
                attempts.append(fallback_attempt)
                outcome.attempts.append(fallback_attempt)
                if not fallback_scorecard.passed:
                    continue
                outcome.accepted.append(
                    _Accepted(
                        text=fallback,
                        scorecard=fallback_scorecard,
                        attempts=tuple(attempts),
                        # Never carry raw pre-verification speech_acts past a failed draft.
                        speech_acts=(),
                        sanitized=True,
                        is_fallback=True,
                        private_plan=draft.private_plan,
                    )
                )
                continue
            outcome.accepted.append(
                _Accepted(
                    text=repaired,
                    scorecard=repaired_scorecard,
                    attempts=tuple(attempts),
                    # Never carry raw pre-verification speech_acts past a failed draft.
                    speech_acts=(),
                    sanitized=True,
                    is_fallback=(repaired == _SAFE_FALLBACK_SPEECH),
                    private_plan=draft.private_plan,
                )
            )
        return outcome

    # -- Commitment merge and budget ------------------------------------
    def _commitments_for(
        self,
        accepted: _Accepted,
        *,
        step: int,
        budget: int,
    ) -> _Accepted:
        structured = CommitmentParser.from_speech_acts(
            accepted.speech_acts, actor_id=self.focal_id, step=step
        )
        extracted = CommitmentParser.extract(
            accepted.text,
            actor_id=self.focal_id,
            entities=self.memory.entities,
            step=step,
        )
        merged: dict[tuple[str, str, tuple[str, ...]], CommitmentRecord] = {}
        for record in (*structured, *extracted):
            key = (
                record.predicate,
                record.polarity,
                tuple(sorted(str(target) for target in record.target_ids)),
            )
            merged.setdefault(key, record)
        ordered = tuple(merged.values())
        clean_budget = max(0, int(budget))
        overflow = max(0, len(ordered) - clean_budget)
        return _Accepted(
            text=accepted.text,
            scorecard=accepted.scorecard,
            attempts=accepted.attempts,
            speech_acts=accepted.speech_acts,
            sanitized=accepted.sanitized,
            is_fallback=accepted.is_fallback,
            commitments=ordered[:clean_budget],
            overflow=overflow,
            private_plan=accepted.private_plan,
        )

    @staticmethod
    def _word_trigrams(text: str) -> set[tuple[str, str, str]]:
        tokens = [
            match.group(0).casefold()
            for match in re.finditer(r"[A-Za-z0-9_']+", str(text))
        ]
        if len(tokens) < 3:
            return set()
        return {
            (tokens[index], tokens[index + 1], tokens[index + 2])
            for index in range(len(tokens) - 2)
        }

    def _prior_speech_trigrams(self, step: int) -> frozenset[tuple[str, str, str]]:
        seen: set[tuple[str, str, str]] = set()
        for episode in self.memory.retrieve_pov_episodes(step):
            meta = episode.metadata or {}
            utt = meta.get("utterance_text")
            if isinstance(utt, str) and utt.strip():
                seen.update(self._word_trigrams(utt))
            elif str(episode.predicate) in {"public_speech", "group_speech"}:
                seen.update(self._word_trigrams(str(episode.summary)))
        return frozenset(seen)

    # -- Main entry -----------------------------------------------------
    def generate(
        self,
        step: int,
        *,
        stage_id: str,
        stimulus: str = "",
        channel: ChannelSpec | None = None,
        query: RetrievalQuery | None = None,
        prepared_turn: PreparedTurn | None = None,
        candidates: Sequence[str] | None = None,
        action_candidates: Sequence[Any] = (),
        brief: PersuasionBrief | None = None,
        speech_scope: ObservationScope = "public",
        group_members: Sequence[str] = (),
        speech_preview_fn: Callable[[str], tuple[BeliefUpdateOp, ...]] | None = None,
        belief_tracker: HeterogeneousBeliefTracker | None = None,
    ) -> SpeechOutcome:
        effective_query = query or self._default_query()
        scope: ObservationScope = (
            channel.scope if channel is not None else speech_scope
        )
        clean_group = tuple(str(member) for member in group_members if str(member))
        if scope == "group" and not clean_group and channel is not None:
            clean_group = tuple(channel.recipients)
        prepared = prepared_turn or self.prepare_turn(
            int(step), stimulus=stimulus, query=effective_query
        )
        discourse_mode = (
            channel.discourse_mode if channel is not None else "persuasion"
        )
        if candidates is not None and len(candidates) > 0:
            drafts = [SpeechDraft(text=str(text)) for text in candidates]
        else:
            drafts = self._draft(
                prepared,
                step=int(step),
                stimulus=stimulus,
                brief=brief,
                discourse_mode=discourse_mode,
            )
        if not drafts:
            drafts = [SpeechDraft(text=_SAFE_FALLBACK_SPEECH, is_fallback=True)]
        observer_povs: Sequence[POVSpec] | None = None
        if scope == "group":
            recipients = [
                POVSpec.single(member)
                for member in clean_group
                if member != self.focal_id
            ]
            if recipients:
                observer_povs = tuple(recipients)
        preflight = self._preflight(
            prepared,
            drafts,
            effective_query,
            observer_povs=observer_povs,
        )
        posture = brief.discourse_posture if brief is not None else DiscoursePosture()
        posture_payload = posture.to_dict()
        if brief is not None:
            posture_payload["focal_audience_divergence"] = float(
                brief.focal_audience_divergence
            )
            posture_payload["max_observer_shift"] = float(brief.max_observer_shift)
        budget = int(posture.commitment_budget) if brief is not None else 4
        audience_space = (
            channel.audience_space_id if channel is not None else "public"
        )
        fragile_labels: tuple[str, ...] = ()
        if brief is not None and brief.focal_goal is not None:
            fragile_labels = tuple(brief.focal_goal.fragile_labels)
        elif brief is not None:
            fragile_labels = tuple(
                dict.fromkeys(
                    label
                    for goal in brief.ranked_goals
                    for label in goal.fragile_labels
                )
            )
        appraisal_cache: dict[str, SpeechEpistemicAppraisal] = {}
        prior_trigrams = (
            self._prior_speech_trigrams(int(step))
            if len(preflight.accepted) > 1
            else frozenset()
        )
        evaluated: list[tuple[float, _Accepted]] = []
        for accepted in preflight.accepted:
            enriched = self._commitments_for(
                accepted, step=int(step), budget=budget
            )
            epistemic_safety = float(
                enriched.scorecard.scores.get("epistemic_safety", 1.0)
            )
            observer_shift = 1.0 - epistemic_safety
            appraisal = SpeechEpistemicAppraisal()
            if speech_preview_fn is not None and belief_tracker is not None:
                cached_appraisal = appraisal_cache.get(enriched.text)
                if cached_appraisal is None:
                    try:
                        preview_ops = speech_preview_fn(enriched.text)
                        cached_appraisal = (
                            belief_tracker.appraise_speech_ops(
                                preview_ops,
                                audience_space=audience_space,
                                fragile_labels=fragile_labels,
                            )
                            if preview_ops
                            else SpeechEpistemicAppraisal()
                        )
                    except (KeyError, TypeError, ValueError):
                        cached_appraisal = SpeechEpistemicAppraisal()
                    appraisal_cache[enriched.text] = cached_appraisal
                appraisal = cached_appraisal
            repetition_penalty = 0.0
            if prior_trigrams:
                cand_trigrams = self._word_trigrams(enriched.text)
                if cand_trigrams:
                    overlap = len(cand_trigrams & prior_trigrams) / float(
                        len(cand_trigrams)
                    )
                    repetition_penalty = 0.15 * overlap
            score = (
                float(enriched.scorecard.overall_score)
                + float(posture.plausibility_weight) * float(appraisal.ally_alignment)
                - float(posture.observer_shift_penalty)
                * (observer_shift + float(appraisal.adversary_exposure))
                - 0.15 * float(enriched.overflow)
                - (0.25 if enriched.sanitized else 0.0)
                - repetition_penalty
            )
            evaluated.append((score, enriched))
        channel_id = (
            channel.channel_id if channel is not None else "public"
        )
        if not evaluated:
            trace = SpeechTurnTrace(
                step=int(step),
                stage_id=stage_id,
                channel_id=channel_id,
                scope=scope,
                discourse_posture=posture_payload,
                preflight_attempts=tuple(preflight.attempts),
                committed_text="",
                sanitized=True,
                is_fallback=True,
                emitted_commitments=0,
            )
            return SpeechOutcome(text="", sanitized=True, is_fallback=True, trace=trace)
        best_score = max(score for score, _accepted in evaluated)
        winner = next(
            accepted for score, accepted in evaluated if score == best_score
        )
        all_attempts = tuple(preflight.attempts)
        episode_id = self.memory.commit_speech(
            step=int(step),
            text=winner.text,
            channel_id=channel_id,
            scope=scope,
            group_members=clean_group,
            commitments=winner.commitments,
        )
        speech_acts = tuple(
            SpeechActSpec(
                predicate=record.predicate,
                polarity=record.polarity,
                target_ids=tuple(record.target_ids),
                summary=str(record.metadata.get("summary", "")),
            )
            for record in winner.commitments
        )
        trace = SpeechTurnTrace(
            step=int(step),
            stage_id=stage_id,
            channel_id=channel_id,
            scope=scope,
            discourse_posture=posture_payload,
            preflight_attempts=all_attempts,
            committed_text=winner.text,
            sanitized=bool(winner.sanitized),
            is_fallback=bool(winner.is_fallback),
            emitted_commitments=len(winner.commitments),
            private_plan=winner.private_plan,
        )
        return SpeechOutcome(
            text=winner.text,
            episode_id=episode_id,
            scorecard=winner.scorecard,
            candidates=tuple(item.text for item in preflight.accepted),
            sanitized=bool(winner.sanitized),
            is_fallback=bool(winner.is_fallback),
            speech_acts=speech_acts,
            commitments=winner.commitments,
            trace=trace,
        )


__all__ = [
    "SpeechDraft",
    "SpeechOutcome",
    "VerifiedSpeechPipeline",
]
