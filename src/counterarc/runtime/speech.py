"""Verified speech pipeline (Best-of-N, commitment budget, world commit).

The pipeline prompts the language model for structured speech acts, merges
them with deterministic commitment extraction, verifies every draft through
canonarc's four hard rules, records every preflight attempt (including failing
raw drafts), ranks verified candidates by the discourse posture, trims
commitments to the computed budget, and commits only the winning utterance to
the seat's private world memory.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from canonarc import POVSpec, RetrievalQuery
from canonarc.models import CommitmentRecord, VerificationScorecard
from canonarc.verify import (
    CallableVerificationRule,
    CommitmentContinuityRule,
    DeterministicPOVLeakRule,
    LedgerFactConsistencyRule,
    ObserverInferenceProbeRule,
    VerificationIssue,
    VerificationService,
)
from canonarc.workflows import PreparedTurn, StepRunner
from pydantic import BaseModel, ConfigDict

from counterarc.core.channels import (
    ChannelSpec,
    DiscourseMode,
    ObservationScope,
    SpeechActSpec,
)
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    BeliefUpdateOp,
    CommitmentEffectSpec,
    GoalOption,
)
from counterarc.core.genome import HarnessGenome, SlotRole
from counterarc.core.json_parse import extract_first_json_object
from counterarc.core.llm import LLMClient
from counterarc.core.ports import DraftSanitizer
from counterarc.core.trace import PreflightAttemptTrace, SpeechTurnTrace

from .memory import CommitmentParser, WorldMemoryAdapter, format_episodes
from .persuasion import (
    DISCOURSE_MODE_INSTRUCTIONS,
    DiscoursePosture,
    PersuasionBrief,
    format_selected_action_context,
)
from .schema import DEFAULT_COGNITIVE_SCHEMA
from .tom import HeterogeneousBeliefTracker, SpeechEpistemicAppraisal

_SAFE_FALLBACK_SPEECH = "I will follow the public record."
_STRICT_JSON_INSTRUCTION = (
    'Return strict JSON: {"private_plan": "<concise private target/constraint check, '
    'never transmitted>", "speech": "...", "speech_acts": '
    '[{"predicate": "...", "polarity": "affirm|deny|include|exclude|promise", '
    '"target_ids": ["..."], "summary": "..."}]}.'
)
_VALID_POLARITIES = frozenset({"affirm", "deny", "include", "exclude", "promise"})
_POSITIVE_COMMITMENT_POLARITIES = frozenset({"affirm", "include", "promise"})
_NEGATIVE_COMMITMENT_POLARITIES = frozenset({"deny", "exclude"})
_KNOWN_DISCOURSE_MODES = frozenset({"persuasion", "negotiation", "signaling"})


@dataclass(frozen=True, slots=True)
class DraftPostureSpec:
    """Immutable rhetorical posture specification for one Best-of-N speech draft."""

    tag: str
    temperature: float
    directive: str = ""


def _format_action_commitment_guard(action: ActionCandidate | None) -> str:
    """Builds an explicit non-contradiction reminder when ``action`` commits effects."""
    if action is None or not action.commitment_effects:
        return ""
    header = str(action.action_id)
    label = str(action.label or "").strip()
    if label and label != header:
        header = f"{header} ({label})"
    effects_text = ", ".join(
        f"{effect.predicate}:{effect.polarity}({', '.join(effect.target_ids)})"
        if effect.target_ids
        else f"{effect.predicate}:{effect.polarity}"
        for effect in action.commitment_effects
    )
    return (
        f"Do not contradict your committed same-turn action {header} "
        f"[commitment_effects: {effects_text}] in prose or speech_acts."
    )


def _draft_posture_schedule(
    best_of_n: int,
    *,
    discourse_mode: DiscourseMode | str = "persuasion",
    brief: PersuasionBrief | None = None,
    selected_action: ActionCandidate | None = None,
) -> tuple[DraftPostureSpec, ...]:
    """Builds a mode-aware rhetorical posture schedule across ``best_of_n`` drafts."""
    count = max(1, int(best_of_n))
    mode = str(discourse_mode or "persuasion").strip().lower()
    if mode not in _KNOWN_DISCOURSE_MODES:
        mode = "persuasion"

    effective_action = (
        selected_action
        if selected_action is not None
        else (brief.selected_action if brief is not None else None)
    )
    budget = int(brief.discourse_posture.commitment_budget) if brief is not None else 4
    action_guard = _format_action_commitment_guard(effective_action)

    runner_ups: tuple[GoalOption, ...] = ()
    if brief is not None and brief.ranked_goals:
        focal_id = (
            brief.focal_goal.goal_id if brief.focal_goal is not None else None
        )
        runner_ups = tuple(
            goal
            for goal in brief.ranked_goals
            if bool(goal.undominated)
            and (focal_id is None or goal.goal_id != focal_id)
            and goal != brief.focal_goal
        )

    if effective_action is not None:
        constraint_clause = (
            f"within commitment_budget={budget} and aligned with "
            f"selected_action {effective_action.action_id!r}"
        )
    else:
        constraint_clause = f"within commitment_budget={budget}"

    def _with_guard(directive: str) -> str:
        if not action_guard:
            return directive
        return f"{directive} {action_guard}"

    specs: list[DraftPostureSpec] = []
    for index in range(count):
        if index == 0:
            specs.append(DraftPostureSpec(tag="baseline", temperature=0.0, directive=""))
            continue

        if index == 1:
            if mode == "negotiation":
                if budget > 0:
                    base = (
                        "Present a concrete reciprocal offer tied to verifiable channel "
                        f"facts ({constraint_clause})."
                    )
                else:
                    base = (
                        "Present a concrete reciprocal framework tied to verifiable "
                        f"channel facts ({constraint_clause}; emit zero explicit commitments)."
                    )
            elif mode == "signaling":
                base = (
                    "Use a high-precision, ally-salient semantic anchor while strictly "
                    "preserving the concise signal-only output format."
                )
            else:
                if budget > 0:
                    base = (
                        "Take an assertive, evidence-led stance with one concrete "
                        f"proposal or claim ({constraint_clause}) to maximize ally alignment."
                    )
                else:
                    base = (
                        "Take an assertive, evidence-led stance advancing one concrete "
                        f"public line of reasoning ({constraint_clause}; emit zero explicit "
                        "commitments) to maximize ally alignment."
                    )
            specs.append(
                DraftPostureSpec(
                    tag="direct",
                    temperature=0.55,
                    directive=_with_guard(base),
                )
            )
            continue

        if index == 2:
            if mode == "negotiation":
                base = (
                    "Use guarded leverage: withhold unilateral promises "
                    "(speech_acts: [] unless required by selected_action), emphasize "
                    "shared defensive incentives, and probe counterpart intent."
                )
            elif mode == "signaling":
                base = (
                    "Use an oblique, anti-interception association: maximize opacity "
                    "against unauthorized observer cross-round clustering while strictly "
                    "preserving the concise signal-only output format."
                )
            else:
                base = (
                    "Use low-exposure, oblique framing: emit zero new unilateral "
                    "commitments (speech_acts: [] unless required by selected_action) "
                    "and focus on shared public ambiguity or a diagnostic question."
                )
            specs.append(
                DraftPostureSpec(
                    tag="guarded",
                    temperature=0.65,
                    directive=_with_guard(base),
                )
            )
            continue

        # index >= 3
        if mode == "signaling":
            specs.append(
                DraftPostureSpec(
                    tag="alternative",
                    temperature=0.75,
                    directive=_with_guard(
                        "Shift to an orthogonal lexical/domain register distinct from "
                        "prior rounds while never breaking the concise signal-only format."
                    ),
                )
            )
            continue

        if runner_ups:
            secondary = runner_ups[(index - 3) % len(runner_ups)]
            if mode == "negotiation":
                base = (
                    f"Pivot negotiation framing to secondary undominated goal "
                    f"{secondary.goal_id!r}: {secondary.description} "
                    f"(public plausibility {secondary.public_plausibility:.2f}, "
                    f"focal utility {secondary.focal_utility:.2f}), grounded in "
                    "verifiable channel facts."
                )
            else:
                base = (
                    f"Pivot framing to secondary undominated goal "
                    f"{secondary.goal_id!r}: {secondary.description} "
                    f"(public plausibility {secondary.public_plausibility:.2f}, "
                    f"focal utility {secondary.focal_utility:.2f}), grounded in "
                    "public evidence."
                )
            specs.append(
                DraftPostureSpec(
                    tag="alternative",
                    temperature=0.75,
                    directive=_with_guard(base),
                )
            )
        else:
            if mode == "negotiation":
                base = (
                    "Frame a contingent fallback or verifiable information-sharing "
                    "arrangement that probes counterpart reliability without unilateral exposure."
                )
            else:
                base = (
                    "Contrast two plausible public hypotheses grounded in observed facts "
                    "to elicit table tells without over-committing."
                )
            specs.append(
                DraftPostureSpec(
                    tag="probing",
                    temperature=0.75,
                    directive=_with_guard(base),
                )
            )

    return tuple(specs)


def _apply_draft_posture(
    base_prompt: str,
    posture: DraftPostureSpec | None,
) -> str:
    """Injects a non-baseline posture directive while leaving baseline prompts untouched."""
    if posture is None or not posture.directive.strip():
        return base_prompt
    block = f"DRAFT POSTURE ({posture.tag}):\n{posture.directive.strip()}"
    trailing = f"\n\n{_STRICT_JSON_INSTRUCTION}"
    if base_prompt.endswith(trailing):
        prefix = base_prompt[: -len(trailing)]
        return f"{prefix}\n\n{block}{trailing}"
    return f"{base_prompt}\n\n{block}"


def _commitment_polarity_sign(polarity: str) -> int | None:
    clean = str(polarity).strip().lower()
    if clean in _POSITIVE_COMMITMENT_POLARITIES:
        return 1
    if clean in _NEGATIVE_COMMITMENT_POLARITIES:
        return -1
    return None


def _commitment_contradicts_effect(
    record: CommitmentRecord,
    effect: CommitmentEffectSpec,
) -> tuple[str, ...] | None:
    """Returns overlapping target ids if ``record`` contradicts ``effect``, else ``None``."""
    rec_sign = _commitment_polarity_sign(record.polarity)
    eff_sign = _commitment_polarity_sign(effect.polarity)
    if rec_sign is None or eff_sign is None or rec_sign == eff_sign:
        return None
    rec_pred = str(record.predicate).strip().casefold()
    eff_pred = str(effect.predicate).strip().casefold()
    same_predicate = rec_pred == eff_pred
    accuse_vs_positive = rec_pred == "accuse" and rec_sign < 0 and eff_sign > 0
    promise_vs_hostile = (
        rec_pred == "promise"
        and rec_sign > 0
        and eff_pred in {"trust", "protect"}
        and eff_sign < 0
    )
    if not (same_predicate or accuse_vs_positive or promise_vs_hostile):
        return None
    rec_targets = {str(target).strip() for target in record.target_ids if str(target).strip()}
    eff_targets = {str(target).strip() for target in effect.target_ids if str(target).strip()}
    if not rec_targets and not eff_targets:
        return () if rec_pred == eff_pred else None
    overlap = tuple(sorted(rec_targets & eff_targets))
    return overlap if overlap else None


class _SafeFallbackSanitizer:
    """Deterministic last-resort sanitizer that replaces any failed draft."""

    def __call__(self, context: Any, draft_text: str, scorecard: Any) -> str:
        _ = (context, draft_text, scorecard)
        return _SAFE_FALLBACK_SPEECH

    def sanitize_unconditional(self, draft_text: str) -> str:
        return str(draft_text)


class SpeechDraft(BaseModel):
    """One generated candidate utterance and its optional structured acts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    speech_acts: tuple[SpeechActSpec, ...] = ()
    is_fallback: bool = False
    private_plan: str = ""
    posture_tag: str = "baseline"


class SpeechOutcome(BaseModel):
    """The committed (or safely abandoned) result of one speech turn."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    text: str
    episode_id: str | None = None
    scorecard: VerificationScorecard | None = None
    candidates: tuple[str, ...] = ()
    sanitized: bool = False
    is_fallback: bool = False
    speech_acts: tuple[SpeechActSpec, ...] = ()
    commitments: tuple[CommitmentRecord, ...] = ()
    trace: SpeechTurnTrace | None = None


@dataclass(frozen=True, slots=True)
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
    posture_tag: str = "baseline"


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
        selected_action: ActionCandidate | None = None,
        posture: DraftPostureSpec | None = None,
    ) -> str:
        playbook_slot = DEFAULT_COGNITIVE_SCHEMA.slot_name_for_role(
            SlotRole.STRATEGIC_PLAYBOOK
        )
        framer_slot = DEFAULT_COGNITIVE_SCHEMA.slot_name_for_role(
            SlotRole.PERSUASION_FRAMER
        )
        playbook = str(self.genome.slots.get(playbook_slot, ""))
        framer = str(self.genome.slots.get(framer_slot, ""))
        instructions = f"{playbook}\n\nPERSUASION FRAMING:\n{framer}"
        if brief is not None and brief.prompt_fragment:
            instructions = f"{instructions}\n\n{brief.prompt_fragment}"
            if brief.selected_action is None and selected_action is not None:
                instructions = (
                    f"{instructions}\n{format_selected_action_context(selected_action)}"
                )
        else:
            mode_instruction = DISCOURSE_MODE_INSTRUCTIONS.get(
                str(discourse_mode or "").strip().lower()
            )
            if mode_instruction is not None:
                instructions = f"{instructions}\n\n{mode_instruction}"
            effective_action = (
                selected_action
                if selected_action is not None
                else (brief.selected_action if brief is not None else None)
            )
            if effective_action is not None:
                instructions = (
                    f"{instructions}\n\n{format_selected_action_context(effective_action)}"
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
        sections.append(_STRICT_JSON_INSTRUCTION)
        return _apply_draft_posture("\n\n".join(sections), posture)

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
        selected_action: ActionCandidate | None = None,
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
        base_prompt = self._draft_prompt(
            prepared,
            step=step,
            stimulus=stimulus,
            brief=brief,
            discourse_mode=discourse_mode,
            selected_action=selected_action,
        )
        schedule = _draft_posture_schedule(
            self.best_of_n,
            discourse_mode=discourse_mode,
            brief=brief,
            selected_action=selected_action,
        )
        drafts: list[SpeechDraft] = []
        for posture in schedule:
            draft_prompt = _apply_draft_posture(base_prompt, posture)
            try:
                with self.client.stage("speech"):
                    raw_content, _usage = self.client.call_json_api(
                        draft_prompt,
                        system_prompt=system_prompt,
                        temperature=float(posture.temperature),
                    )
            except Exception:  # noqa: BLE001 - offline fallback must never crash a match
                drafts.append(
                    SpeechDraft(
                        text=_SAFE_FALLBACK_SPEECH,
                        is_fallback=True,
                        posture_tag=posture.tag,
                    )
                )
                continue
            payload = extract_first_json_object(str(raw_content))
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
                    posture_tag=posture.tag,
                )
            )
        return drafts

    def _action_alignment_rule(
        self,
        selected_action: ActionCandidate,
        *,
        speech_acts: Sequence[SpeechActSpec] = (),
    ) -> CallableVerificationRule:
        """Builds a verification rule rejecting speech commitments contradicting ``selected_action``."""
        effects = tuple(selected_action.commitment_effects)
        effect_targets = {
            str(target).strip()
            for effect in effects
            for target in effect.target_ids
            if str(target).strip()
        }
        known_entities = frozenset(set(self.memory.entities) | effect_targets)

        def check(ctx: Any) -> Sequence[VerificationIssue]:
            step = int(ctx.step)
            prose_records = CommitmentParser.extract(
                str(ctx.target_text),
                actor_id=self.focal_id,
                entities=known_entities,
                step=step,
            )
            structured_records = (
                CommitmentParser.from_speech_acts(
                    speech_acts, actor_id=self.focal_id, step=step
                )
                if speech_acts
                else ()
            )
            issues: list[VerificationIssue] = []
            seen: set[tuple[str, str, tuple[str, ...], str, str]] = set()
            for record in (*prose_records, *structured_records):
                for effect in effects:
                    overlap = _commitment_contradicts_effect(record, effect)
                    if overlap is None:
                        continue
                    dedup_key = (
                        str(record.predicate),
                        str(record.polarity),
                        overlap,
                        str(effect.predicate),
                        str(effect.polarity),
                    )
                    if dedup_key in seen:
                        continue
                    seen.add(dedup_key)
                    raw_summary = str(record.metadata.get("summary", "")).strip()
                    target_desc = ", ".join(overlap) if overlap else self.focal_id
                    issues.append(
                        VerificationIssue(
                            rule_id="speech_action_alignment",
                            code="speech_action_contradiction",
                            dimension="ledger_consistency",
                            severity="error",
                            step=step,
                            entity_ids=(self.focal_id, *overlap),
                            span=raw_summary or None,
                            repair_hint=(
                                f"Remove or revise commitments on {target_desc} that "
                                f"contradict selected action {selected_action.action_id!r} "
                                f"({effect.predicate}:{effect.polarity})."
                            ),
                            message=(
                                f"Speech commitment ({record.predicate}:{record.polarity} "
                                f"on {target_desc}) contradicts selected same-turn action "
                                f"{selected_action.action_id!r} "
                                f"({effect.predicate}:{effect.polarity})."
                            ),
                            evidence={
                                "contradiction_kind": "speech_action_contradiction",
                                "selected_action_id": selected_action.action_id,
                                "actor_id": self.focal_id,
                                "target_ids": list(overlap),
                                "speech_predicate": str(record.predicate),
                                "speech_polarity": str(record.polarity),
                                "action_predicate": str(effect.predicate),
                                "action_polarity": str(effect.polarity),
                            },
                        )
                    )
            return issues

        return CallableVerificationRule(
            "speech_action_alignment",
            check,
            dimension="ledger_consistency",
        )

    # -- Preflight ------------------------------------------------------
    def _preflight(
        self,
        prepared: PreparedTurn,
        drafts: Sequence[SpeechDraft],
        query: RetrievalQuery,
        *,
        observer_povs: Sequence[POVSpec] | None,
        sanitizer: DraftSanitizer,
        selected_action: ActionCandidate | None = None,
    ) -> _PreflightOutcome:
        has_action_effects = bool(
            selected_action is not None and selected_action.commitment_effects
        )
        base_rules = list(self.verification_rules)
        repair_rules: list[Any] | None = None
        if has_action_effects and selected_action is not None:
            repair_rules = [*base_rules, self._action_alignment_rule(selected_action)]
        verifier = VerificationService(
            self.memory.timeline, rules=repair_rules or base_rules
        )
        deterministic_rules = [
            rule
            for rule in base_rules
            if not isinstance(rule, ObserverInferenceProbeRule)
        ]
        acts_verifier = VerificationService(
            self.memory.timeline, rules=deterministic_rules
        )
        outcome = _PreflightOutcome()
        scorecard_cache: dict[
            tuple[str, tuple[SpeechActSpec, ...]], VerificationScorecard
        ] = {}
        for draft in drafts:
            attempts: list[PreflightAttemptTrace] = []
            text = str(draft.text)
            sanitized = False
            try:
                cleaned = str(sanitizer.sanitize_unconditional(text))
            except Exception:  # noqa: BLE001 - deterministic repair is best-effort
                cleaned = text
            if cleaned != text:
                sanitized = True
                text = cleaned
            effective_acts: tuple[SpeechActSpec, ...] = (
                draft.speech_acts
                if (
                    has_action_effects
                    and selected_action is not None
                    and not draft.is_fallback
                )
                else ()
            )
            cache_key = (text, effective_acts)
            scorecard = scorecard_cache.get(cache_key)
            if scorecard is None:
                draft_rules: list[Any] | None = repair_rules
                if effective_acts and selected_action is not None:
                    draft_rules = [
                        *base_rules,
                        self._action_alignment_rule(
                            selected_action, speech_acts=effective_acts
                        ),
                    ]
                scorecard = verifier.verify_draft(
                    prepared.context,
                    text,
                    source_text=query.text,
                    observer_povs=observer_povs,
                    rules=draft_rules,
                )
                scorecard_cache[cache_key] = scorecard
            attempts.append(
                PreflightAttemptTrace(
                    draft_text=text,
                    passed=bool(scorecard.passed),
                    scorecard=scorecard,
                    sanitized_to=None,
                    private_plan=draft.private_plan,
                    posture_tag=draft.posture_tag,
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
                        posture_tag=draft.posture_tag,
                    )
                )
                continue
            try:
                repaired = str(sanitizer(prepared.context, text, scorecard))
            except Exception:  # noqa: BLE001 - fall back to the safe utterance
                repaired = _SAFE_FALLBACK_SPEECH
            sanitized = True
            repaired_key: tuple[str, tuple[SpeechActSpec, ...]] = (repaired, ())
            repaired_scorecard = scorecard_cache.get(repaired_key)
            if repaired_scorecard is None:
                repaired_scorecard = verifier.verify_draft(
                    prepared.context,
                    repaired,
                    source_text=query.text,
                    observer_povs=observer_povs,
                )
                scorecard_cache[repaired_key] = repaired_scorecard
            attempt = PreflightAttemptTrace(
                draft_text=text,
                passed=bool(repaired_scorecard.passed),
                scorecard=repaired_scorecard,
                sanitized_to=repaired,
                private_plan=draft.private_plan,
                posture_tag=draft.posture_tag,
            )
            attempts.append(attempt)
            outcome.attempts.append(attempt)
            if not repaired_scorecard.passed:
                fallback = _SAFE_FALLBACK_SPEECH
                fallback_key: tuple[str, tuple[SpeechActSpec, ...]] = (fallback, ())
                fallback_scorecard = scorecard_cache.get(fallback_key)
                if fallback_scorecard is None:
                    fallback_scorecard = verifier.verify_draft(
                        prepared.context,
                        fallback,
                        source_text=query.text,
                        observer_povs=observer_povs,
                    )
                    scorecard_cache[fallback_key] = fallback_scorecard
                fallback_attempt = PreflightAttemptTrace(
                    draft_text=text,
                    passed=bool(fallback_scorecard.passed),
                    scorecard=fallback_scorecard,
                    sanitized_to=fallback,
                    private_plan=draft.private_plan,
                    posture_tag=draft.posture_tag,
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
                        speech_acts=(),
                        sanitized=True,
                        is_fallback=True,
                        private_plan=draft.private_plan,
                        posture_tag=draft.posture_tag,
                    )
                )
                continue
            outcome.accepted.append(
                _Accepted(
                    text=repaired,
                    scorecard=repaired_scorecard,
                    attempts=tuple(attempts),
                    speech_acts=(),
                    sanitized=True,
                    is_fallback=(repaired == _SAFE_FALLBACK_SPEECH),
                    private_plan=draft.private_plan,
                    posture_tag=draft.posture_tag,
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
            posture_tag=accepted.posture_tag,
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
        brief: PersuasionBrief | None = None,
        speech_scope: ObservationScope = "public",
        group_members: Sequence[str] = (),
        sanitizer: DraftSanitizer | None = None,
        speech_preview_fn: Callable[[str], tuple[BeliefUpdateOp, ...]] | None = None,
        speech_appraisal_fn: Callable[[str], SpeechEpistemicAppraisal] | None = None,
        belief_tracker: HeterogeneousBeliefTracker | None = None,
        selected_action: ActionCandidate | None = None,
    ) -> SpeechOutcome:
        effective_query = query or self._default_query()
        effective_sanitizer = sanitizer if sanitizer is not None else self.sanitizer
        effective_selected_action = (
            selected_action
            if selected_action is not None
            else (brief.selected_action if brief is not None else None)
        )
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
            drafts = [
                SpeechDraft(text=str(text), posture_tag="explicit")
                for text in candidates
            ]
        else:
            drafts = self._draft(
                prepared,
                step=int(step),
                stimulus=stimulus,
                brief=brief,
                discourse_mode=discourse_mode,
                selected_action=effective_selected_action,
            )
        if not drafts:
            drafts = [
                SpeechDraft(
                    text=_SAFE_FALLBACK_SPEECH,
                    is_fallback=True,
                    posture_tag="fallback",
                )
            ]
        observer_povs: Sequence[POVSpec] | None = None
        if scope == "group":
            recipients = [
                POVSpec.single(member)
                for member in clean_group
                if member != self.focal_id
            ]
            if recipients:
                observer_povs = tuple(recipients)
        if effective_selected_action is not None:
            preflight = self._preflight(
                prepared,
                drafts,
                effective_query,
                observer_povs=observer_povs,
                sanitizer=effective_sanitizer,
                selected_action=effective_selected_action,
            )
        else:
            preflight = self._preflight(
                prepared,
                drafts,
                effective_query,
                observer_povs=observer_povs,
                sanitizer=effective_sanitizer,
            )
        posture = brief.discourse_posture if brief is not None else DiscoursePosture()
        posture_payload = posture.model_dump()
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
        if brief is not None:
            goal_sources: list[GoalOption] = []
            if brief.focal_goal is not None:
                goal_sources.append(brief.focal_goal)
            if len(preflight.accepted) > 1 or brief.focal_goal is None:
                goal_sources.extend(
                    goal
                    for goal in brief.ranked_goals
                    if (goal.undominated or brief.focal_goal is None)
                    and goal not in goal_sources
                )
            fragile_labels = tuple(
                dict.fromkeys(
                    label
                    for goal in goal_sources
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
            enriched = self._commitments_for(accepted, step=int(step), budget=budget)
            epistemic_safety = float(
                enriched.scorecard.scores.get("epistemic_safety", 1.0)
            )
            observer_shift = 1.0 - epistemic_safety
            appraisal = SpeechEpistemicAppraisal()
            if speech_appraisal_fn is not None or (
                speech_preview_fn is not None and belief_tracker is not None
            ):
                cached_appraisal = appraisal_cache.get(enriched.text)
                if cached_appraisal is None:
                    try:
                        if speech_appraisal_fn is not None:
                            cached_appraisal = speech_appraisal_fn(enriched.text)
                        elif speech_preview_fn is not None and belief_tracker is not None:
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
                        else:
                            cached_appraisal = SpeechEpistemicAppraisal()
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
        channel_id = channel.channel_id if channel is not None else "public"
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
                winning_posture="",
            )
            return SpeechOutcome(text="", sanitized=True, is_fallback=True, trace=trace)
        best_score = max(score for score, _accepted in evaluated)
        winner = next(
            accepted for score, accepted in evaluated if score == best_score
        )
        posture_payload["selected_draft_posture"] = winner.posture_tag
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
            winning_posture=winner.posture_tag,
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
    "DraftPostureSpec",
    "SpeechDraft",
    "SpeechOutcome",
    "VerifiedSpeechPipeline",
]
