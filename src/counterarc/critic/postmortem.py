"""Epistemic post-mortem critic using strictly public CanonArc APIs.

Combines public ``timeline.epistemics.{trace_gaps,diff,query_awareness,resolve_pov_batch}``
and ``timeline.overlay(...)`` queries with the runtime's online
:class:`~counterarc.core.trace.EpisodeCognitiveTrace` and emits role-targeted
:class:`~counterarc.core.genome.ReflectiveCase` diagnostics.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from canonarc import POVSpec, World

from counterarc.core.channels import SeatOutcome
from counterarc.core.epistemic_ir import HindsightTarget
from counterarc.core.genome import GenomeSchema, ReflectiveCase, SlotRole

from .counterfactual import (
    hindsight_counterfactual_cases,
    hindsight_score_candidate,
)

DEFAULT_BRIER_ERROR_THRESHOLD = 0.35
DEFAULT_LOG_LOSS_THRESHOLD = 1.0


@runtime_checkable
class CognitiveTraceLike(Protocol):
    """Structural view of ``counterarc.core.trace.EpisodeCognitiveTrace``."""

    seat_id: str
    speech_turns: Sequence[Any]
    planner_turns: Sequence[Any]
    self_contradictions: Sequence[Any]
    observed_opponent_breaches: Sequence[Any]
    calibration_points: Sequence[Any]
    slot_errors: Sequence[str]


@runtime_checkable
class DiagnosticRuleLike(Protocol):
    """Structural view of ``counterarc.suite.package.DiagnosticRule``."""

    def evaluate(self, context: Any) -> Sequence[ReflectiveCase]: ...


@dataclass(frozen=True)
class CritiqueReport:
    """All cases plus the raw diagnostics used to produce them."""

    cases: tuple[ReflectiveCase, ...]
    turning_point_count: int = 0
    issue_count: int = 0
    contradiction_count: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def by_slot(
        self, schema: GenomeSchema | None = None
    ) -> dict[str, tuple[ReflectiveCase, ...]]:
        grouped: dict[str, list[ReflectiveCase]] = {}
        for case in self.cases:
            key = (
                case.resolved_slot(schema)
                if schema is not None
                else (
                    case.target_slot
                    or (case.target_role.value if case.target_role is not None else "")
                )
            )
            grouped.setdefault(key, []).append(case)
        return {slot: tuple(values) for slot, values in grouped.items()}

    def render_markdown(self) -> str:
        lines = ["# Epistemic post-mortems", ""]
        for case in self.cases:
            target = case.target_slot or (
                case.target_role.value if case.target_role is not None else ""
            )
            lines.append(f"## [{case.category}] {case.case_id} -> {target}")
            lines.append(f"- step: {case.step}")
            lines.append(f"- severity: {case.severity:.2f}")
            lines.append(f"- summary: {case.summary}")
            for evidence in case.evidence:
                lines.append(f"- evidence: {evidence}")
            lines.append("")
        if len(lines) == 2:
            lines.append("No failures were recorded for this candidate.")
        return "\n".join(lines)


def _case_id(*parts: Any) -> str:
    digest = hashlib.sha1("|".join(str(part) for part in parts).encode()).hexdigest()
    return f"case_{digest[:12]}"


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _speech_turn_before(trace: CognitiveTraceLike | None, step: int) -> Any | None:
    if trace is None:
        return None
    selected = None
    for turn in trace.speech_turns:
        if int(turn.step) <= int(step):
            selected = turn
    return selected


def _lost(outcome: SeatOutcome | None) -> bool:
    if outcome is None:
        return False
    if int(outcome.losses) > 0:
        return True
    return (
        int(outcome.wins) == 0
        and int(outcome.draws) == 0
        and float(outcome.normalized_utility) < 0.5
    )


_GROUP_ENTITY_PREFIXES: tuple[str, ...] = ("group:", "coalition_")
_INTERNAL_EDGE_TOKENS: tuple[str, ...] = (
    ":inferred_role->",
    ":credence->",
    ":inferred_goal->",
)


class _PublicTimelineMetadata:
    """Resolves episodes and active beliefs strictly via public CanonArc APIs."""

    def __init__(self, timeline: Any, head_step: int, *, focal_id: str) -> None:
        self.timeline = timeline
        self.head_step = int(head_step)
        self.focal_id = str(focal_id or "")
        self._episodes_by_id: dict[str, Any] = {}
        try:
            overlay = timeline.overlay(
                at_step=self.head_step, include_edges=False, include_episodes=True
            )
            for ep in overlay.episodes or ():
                self._episodes_by_id[str(ep.episode_id)] = ep
        except (KeyError, TypeError, ValueError):
            pass
        self._pov_cache: dict[tuple[int, tuple[str, ...]], tuple[Any, ...]] = {}
        self._rows_cache: dict[tuple[str, str, int], tuple[Any, ...]] = {}

    def episode(self, point: Any) -> Any:
        target_type = str(point.target_type)
        target_key = str(point.target_key)
        episode_id = (
            target_key
            if target_type == "episode"
            else str(point.caused_by_episode_id or "")
        )
        return self.episode_by_id(episode_id, cutoff_step=int(point.step or 0))

    def episode_by_id(self, episode_id: str, *, cutoff_step: int) -> Any:
        if not episode_id:
            return None
        record = self._episodes_by_id.get(str(episode_id))
        if record is None or int(record.step) > int(cutoff_step):
            return None
        return record

    def _candidate_chains(
        self, target_type: str, target_key: str, step: int, episode: Any
    ) -> tuple[tuple[str, ...], ...]:
        chains: list[tuple[str, ...]] = []
        if self.focal_id:
            chains.append((self.focal_id,))
        try:
            awareness = self.timeline.epistemics.query_awareness(
                target_type, target_key, at_step=int(step)
            )
            for observer in (
                *(awareness.direct_aware or ()),
                *(awareness.indirect_aware or ()),
            ):
                clean = str(observer).strip()
                if clean:
                    chains.append((clean,))
        except (KeyError, TypeError, ValueError):
            pass
        if episode is not None:
            for attribution in (episode.witnesses or (), episode.participants or {}):
                values = (
                    attribution.keys()
                    if isinstance(attribution, Mapping)
                    else attribution
                )
                for entity_id in values:
                    clean_id = str(entity_id).strip()
                    if clean_id:
                        chains.append((clean_id,))
        ordered: dict[tuple[str, ...], None] = {}
        for chain in chains:
            ordered.setdefault(chain, None)
        return tuple(ordered)

    def belief_rows(
        self,
        *,
        target_type: str,
        target_key: str,
        step: int,
        episode: Any = None,
    ) -> tuple[Any, ...]:
        key = (str(target_type), str(target_key), int(step))
        cached = self._rows_cache.get(key)
        if cached is not None:
            return cached
        chains = self._candidate_chains(target_type, target_key, step, episode)
        uncached = [chain for chain in chains if (int(step), chain) not in self._pov_cache]
        if uncached:
            try:
                batch = self.timeline.epistemics.resolve_pov_batch(
                    [list(chain) for chain in uncached],
                    at_step=int(step),
                    include_episodes=True,
                )
                for chain in uncached:
                    self._pov_cache[(int(step), chain)] = tuple(
                        batch.get(chain, ())
                    )
            except (KeyError, TypeError, ValueError):
                for chain in uncached:
                    self._pov_cache[(int(step), chain)] = ()
        matched: list[Any] = []
        seen_keys: set[tuple[tuple[str, ...], str, str, str]] = set()
        for chain in chains:
            for belief in self._pov_cache.get((int(step), chain), ()):
                if (
                    str(belief.target_type) == str(target_type)
                    and str(belief.target_key) == str(target_key)
                ):
                    sig = (
                        tuple(str(x) for x in belief.observer_chain),
                        str(belief.scope),
                        str(belief.source),
                        str(belief.target_key),
                    )
                    if sig in seen_keys:
                        continue
                    seen_keys.add(sig)
                    matched.append(belief)
        resolved = tuple(matched)
        self._rows_cache[key] = resolved
        return resolved


def _is_internal_inference_edge(target_key: str, rows: Sequence[Any]) -> bool:
    if any(token in target_key for token in _INTERNAL_EDGE_TOKENS):
        return True
    return any(str(row.source) == "inference" for row in rows)


def _is_authorized_group_gap(episode: Any, rows: Sequence[Any]) -> bool:
    if episode is not None:
        if str(episode.predicate) == "group_speech":
            return True
        ep_meta = episode.metadata
        if isinstance(ep_meta, Mapping) and "group_members" in ep_meta:
            return True
    for row in rows:
        if str(row.scope) == "group":
            return True
        payload = row.believed_value
        if isinstance(payload, Mapping) and "group_members" in payload:
            return True
    return False


def _is_dealer_grant(episode: Any, rows: Sequence[Any]) -> bool:
    if episode is not None:
        if not dict(episode.participants or {}):
            return True
        ep_meta = episode.metadata
        if isinstance(ep_meta, Mapping) and ep_meta.get("dealer_grant") is True:
            return True
    for row in rows:
        payload = row.believed_value
        if isinstance(payload, Mapping) and payload.get("dealer_grant") is True:
            return True
    return False


def _keep_turning_point(point: Any, *, episode: Any, rows: Sequence[Any]) -> bool:
    kind = str(point.kind)
    target_type = str(point.target_type)
    target_key = str(point.target_key)
    if target_type == "entity" and target_key.startswith(_GROUP_ENTITY_PREFIXES):
        return False
    if target_type == "edge" and _is_internal_inference_edge(target_key, rows):
        return False
    if kind != "gap_opened":
        return True
    if _is_authorized_group_gap(episode, rows):
        return False
    if _is_dealer_grant(episode, rows):
        return False
    return True


class EpistemicCritic:
    """Compiles public CanonArc traces and online cognitive traces into role cases."""

    def __init__(
        self,
        *,
        max_cases: int = 64,
        brier_error_threshold: float = DEFAULT_BRIER_ERROR_THRESHOLD,
        log_loss_threshold: float = DEFAULT_LOG_LOSS_THRESHOLD,
        schema: GenomeSchema | None = None,
    ) -> None:
        self.max_cases = max(1, int(max_cases))
        self.brier_error_threshold = float(brier_error_threshold)
        self.log_loss_threshold = float(log_loss_threshold)
        self.schema = schema

    def _finalize_case(self, case: ReflectiveCase) -> ReflectiveCase:
        if (
            self.schema is not None
            and not case.target_slot
            and case.target_role is not None
        ):
            resolved = case.resolved_slot(self.schema)
            if resolved:
                return case.model_copy(update={"target_slot": resolved})
        return case

    # -- Public entry ---------------------------------------------------
    def critique_episode(
        self,
        world: World,
        *,
        focal_id: str,
        cognitive_trace: CognitiveTraceLike | None = None,
        outcome: SeatOutcome | None = None,
        diagnostic_rules: Sequence[Any] = (),
        diagnostic_context: Any | None = None,
        ground_truth_labels: Mapping[str, Any] | None = None,
        hindsight_target: HindsightTarget | None = None,
        timeline_id: str = "main",
    ) -> CritiqueReport:
        timeline = world.timeline(timeline_id)
        head = int(timeline.info().head_step)
        omniscient = timeline.epistemics.trace_gaps(
            "omniscient",
            POVSpec.public(),
            from_step=0,
            to_step=head,
            perspective="omniscient",
        )
        focal = timeline.epistemics.trace_gaps(
            POVSpec.single(focal_id),
            POVSpec.public(),
            from_step=0,
            to_step=head,
            perspective="subjective",
        )
        turning_points = (
            *[(point, "omniscient") for point in omniscient.turning_points],
            *[(point, "focal") for point in focal.turning_points],
        )
        metadata = _PublicTimelineMetadata(timeline, head, focal_id=focal_id)
        seen: set[tuple[str, int, str, str]] = set()
        cases: list[ReflectiveCase] = []
        kept = 0
        for point, source in turning_points:
            key = (
                str(point.kind),
                int(point.step),
                str(point.target_key),
                str(point.target_type),
            )
            if key in seen:
                continue
            seen.add(key)
            episode = metadata.episode(point)
            rows = metadata.belief_rows(
                target_type=str(point.target_type),
                target_key=str(point.target_key),
                step=int(point.step or 0),
                episode=episode,
            )
            if not _keep_turning_point(point, episode=episode, rows=rows):
                continue
            kept += 1
            cases.append(
                self._turning_point_case(point, source=source, trace=cognitive_trace)
            )

        issue_count = 0
        if cognitive_trace is not None:
            if kept == 0:
                prev_brier: float | None = None
                for cal in cognitive_trace.calibration_points:
                    brier = float(cal.brier_error)
                    if prev_brier is not None and abs(brier - prev_brier) >= 0.12:
                        kept += 1
                        cases.append(
                            ReflectiveCase(
                                case_id=_case_id("cal-shift", cal.step, focal_id),
                                target_role=SlotRole.BELIEF_MODULATOR,
                                category="epistemic_shift_turning_point",
                                summary=(
                                    f"Belief calibration shifted sharply at step {cal.step} "
                                    f"({prev_brier:.3f} -> {brier:.3f}); review likelihood weights."
                                ),
                                step=int(cal.step),
                                severity=0.60 if brier > prev_brier else 0.45,
                                evidence=(f"delta_brier={brier - prev_brier:+.3f}",),
                                metadata={"source": "cognitive_trace"},
                            )
                        )
                    prev_brier = brier
                for breach in cognitive_trace.observed_opponent_breaches:
                    b_step = int(breach.get("step", 0))
                    kept += 1
                    cases.append(
                        ReflectiveCase(
                            case_id=_case_id(
                                "breach-tp", b_step, breach.get("actor_id", "")
                            ),
                            target_role=SlotRole.BELIEF_MODULATOR,
                            category="commitment_breach_turning_point",
                            summary=(
                                f"Observed commitment breach by {breach.get('actor_id', 'opponent')} "
                                f"at step {b_step}; update credibility discounting."
                            ),
                            step=b_step,
                            severity=0.70,
                            evidence=(str(breach.get("summary", "")),),
                            metadata={"source": "cognitive_trace"},
                        )
                    )
                for turn in cognitive_trace.planner_turns:
                    if turn.dominated_ids and turn.surviving_ids:
                        kept += 1
                        cases.append(
                            ReflectiveCase(
                                case_id=_case_id(
                                    "frontier-tp", turn.step, turn.stage_id
                                ),
                                target_role=SlotRole.FRONTIER_POLICY,
                                category="frontier_pruning_turning_point",
                                summary=(
                                    f"Frontier shield pruned {len(turn.dominated_ids)}/{turn.candidates_total} "
                                    f"actions at step {turn.step} ({turn.stage_id})."
                                ),
                                step=int(turn.step),
                                severity=0.50,
                                evidence=(f"selected={turn.selected_action_id}",),
                                metadata={"source": "cognitive_trace"},
                            )
                        )
                        if kept >= 8:
                            break
            preflight_cases, preflight_issues = self._preflight_cases(cognitive_trace)
            issue_count = preflight_issues
            cases.extend(preflight_cases)
            cases.extend(self._contradiction_cases(cognitive_trace))
            cases.extend(self._opponent_breach_cases(cognitive_trace))
            cases.extend(self._planner_cases(cognitive_trace, outcome))
            cases.extend(
                hindsight_counterfactual_cases(
                    cognitive_trace,
                    outcome=outcome,
                    ground_truth_labels=ground_truth_labels,
                    hindsight_target=hindsight_target,
                )
            )
            cases.extend(self._slot_error_cases(cognitive_trace))
        cases.extend(
            self._epistemic_asymmetry_cases(
                timeline, head, focal_id=focal_id, metadata=metadata
            )
        )
        cases.extend(
            self._calibration_cases(cognitive_trace=cognitive_trace, outcome=outcome)
        )
        for rule in diagnostic_rules:
            cases.extend(self._call_diagnostic_rule(rule, diagnostic_context))

        finalized = [self._finalize_case(case) for case in cases]
        ordered = sorted(
            finalized,
            key=lambda case: (-float(case.severity), int(case.step), case.case_id),
        )[: self.max_cases]
        return CritiqueReport(
            cases=tuple(ordered),
            turning_point_count=kept,
            issue_count=issue_count,
            contradiction_count=(
                len(cognitive_trace.self_contradictions)
                if cognitive_trace is not None
                else 0
            ),
            metadata={
                "start_step": 0,
                "end_step": head,
                "focal_id": focal_id,
                "raw_turning_point_count": len(turning_points),
                "slot_error_count": (
                    len(cognitive_trace.slot_errors)
                    if cognitive_trace is not None
                    else 0
                ),
            },
        )

    # -- Turning points -------------------------------------------------
    def _turning_point_case(
        self,
        point: Any,
        *,
        source: str,
        trace: CognitiveTraceLike | None,
    ) -> ReflectiveCase:
        kind = str(point.kind)
        target_key = str(point.target_key)
        target_type = str(point.target_type)
        step = int(point.step)
        evidence: list[str] = []
        for item in (point.summary_a, point.summary_b, point.caused_by_episode_id):
            if item:
                evidence.append(str(item))
        if kind == "gap_closed":
            speech = _speech_turn_before(trace, step)
            severity = 0.55
            category = "cover_exposure"
            posture_text = "no prior speech posture"
            if speech is not None:
                posture = dict(speech.discourse_posture or {})
                divergence = float(posture.get("focal_audience_divergence", 0.0) or 0.0)
                assertiveness = float(posture.get("assertiveness", 0.0) or 0.0)
                budget = int(posture.get("commitment_budget", 0) or 0)
                posture_text = (
                    f"prior speech at step {speech.step}: "
                    f"focal_audience_divergence={divergence:.2f}, "
                    f"assertiveness={assertiveness:.2f}, commitment_budget={budget}"
                )
                if divergence >= 0.35 and (assertiveness >= 0.5 or budget >= 2):
                    severity = 0.85
                    evidence.append(
                        "high audience divergence with aggressive posture: reduce assertiveness and commitment budget"
                    )
            role = SlotRole.DISCOURSE_POLICY
            summary = (
                f"Public belief cover closed at step {step} on {target_type}:{target_key} "
                f"({source} view; {posture_text})."
            )
        elif kind == "stale_diverged":
            role = SlotRole.BELIEF_MODULATOR
            category = kind
            severity = 0.55
            summary = (
                f"Belief stale divergence at step {step} on {target_type}:{target_key}; "
                "sharpen likelihood modulation on new evidence."
            )
        elif kind in {"gap_opened", "deception_pierced", "deception_started"}:
            role = SlotRole.STRATEGIC_PLAYBOOK
            category = kind
            severity = 0.55 if kind == "gap_opened" else 0.65
            summary = (
                f"{kind} at step {step} on {target_type}:{target_key} "
                f"({source} view); adjust tactical decision policy."
            )
        else:
            role = SlotRole.STRATEGIC_PLAYBOOK
            category = kind
            severity = 0.40
            summary = f"{kind} at step {step} on {target_type}:{target_key} ({source} view)."
        return ReflectiveCase(
            case_id=_case_id("turning", kind, step, target_key, source),
            target_role=role,
            category=category,
            summary=summary,
            step=step,
            severity=severity,
            evidence=tuple(evidence),
            metadata={"source": source, "target_type": target_type},
        )

    # -- Preflight verification ----------------------------------------
    @staticmethod
    def _preflight_role(rule_id: str) -> SlotRole:
        if rule_id in {"deterministic_pov_leak", "ledger_fact_consistency"}:
            return SlotRole.PERSUASION_FRAMER
        if rule_id in {"observer_inference_probe", "commitment_continuity"}:
            return SlotRole.DISCOURSE_POLICY
        return SlotRole.PERSUASION_FRAMER

    def _preflight_cases(
        self, trace: CognitiveTraceLike
    ) -> tuple[list[ReflectiveCase], int]:
        cases: list[ReflectiveCase] = []
        issue_count = 0
        for turn in trace.speech_turns:
            for attempt_index, attempt in enumerate(turn.preflight_attempts):
                scorecard = attempt.scorecard
                if attempt.passed or scorecard is None:
                    continue
                for issue in scorecard.issues or ():
                    issue_count += 1
                    severity_name = str(issue.severity)
                    if severity_name not in {"error", "warning"}:
                        continue
                    rule_id = str(issue.rule_id or issue.code or "verification")
                    code = str(issue.code or rule_id)
                    evidence: list[str] = [f"draft={str(attempt.draft_text)[:300]}"]
                    if attempt.sanitized_to:
                        evidence.append(
                            f"sanitized_to={str(attempt.sanitized_to)[:300]}"
                        )
                    span = issue.span
                    if span:
                        evidence.append(f"span={str(span)[:300]}")
                    repair = str(issue.repair_hint or "")
                    if repair:
                        evidence.append(f"repair_hint={repair[:200]}")
                    cases.append(
                        ReflectiveCase(
                            case_id=_case_id(
                                "preflight",
                                turn.step,
                                attempt_index,
                                rule_id,
                                code,
                            ),
                            target_role=self._preflight_role(rule_id),
                            category=code,
                            summary=str(
                                issue.message or "preflight verification issue"
                            ),
                            step=int(turn.step),
                            severity=0.9 if severity_name == "error" else 0.55,
                            evidence=tuple(evidence),
                            metadata={
                                "rule_id": rule_id,
                                "attempt": attempt_index,
                                "channel_id": str(turn.channel_id),
                                "scope": str(turn.scope),
                            },
                        )
                    )
        return cases, issue_count

    # -- Contradictions and opponent breaches ---------------------------
    def _contradiction_cases(self, trace: CognitiveTraceLike) -> list[ReflectiveCase]:
        cases: list[ReflectiveCase] = []
        for contradiction in trace.self_contradictions:
            kind = str(contradiction.kind)
            actor = str(contradiction.actor_id)
            step = int(contradiction.step or 0)
            speech = _speech_turn_before(trace, step)
            prior_commitments = (
                int(speech.emitted_commitments or 0) if speech is not None else 0
            )
            if prior_commitments > 0:
                role = SlotRole.DISCOURSE_POLICY
                category = "commitment_budget_contradiction"
                summary = (
                    f"{actor} contradicted a prior commitment at step {step} after "
                    f"emitting {prior_commitments} commitment(s); lower the commitment budget."
                )
            else:
                role = SlotRole.STRATEGIC_PLAYBOOK
                category = "action_commitment_contradiction"
                summary = (
                    f"{actor} contradicted a prior commitment or action at step {step}."
                )
            evidence = [
                str(item) for item in contradiction.intervening_episode_ids or ()
            ]
            if speech is not None:
                evidence.append(f"prior_speech_step={speech.step}")
            cases.append(
                ReflectiveCase(
                    case_id=_case_id(
                        "contradiction",
                        kind,
                        actor,
                        step,
                        contradiction.prior_step,
                    ),
                    target_role=role,
                    category=category,
                    summary=str(contradiction.summary or summary),
                    step=step,
                    severity=0.75,
                    evidence=tuple(evidence),
                    metadata={"actor_id": actor},
                )
            )
        return cases

    def _opponent_breach_cases(self, trace: CognitiveTraceLike) -> list[ReflectiveCase]:
        cases: list[ReflectiveCase] = []
        for breach in trace.observed_opponent_breaches:
            actor = str(breach.get("actor_id", "unknown"))
            step = int(breach.get("step", 0) or 0)
            commitment_id = str(breach.get("commitment_id", ""))
            targets = ", ".join(
                str(item) for item in breach.get("target_ids", ()) or ()
            )
            cases.append(
                ReflectiveCase(
                    case_id=_case_id("breach", actor, step, commitment_id),
                    target_role=SlotRole.BELIEF_MODULATOR,
                    category="opponent_breach_adaptation",
                    summary=(
                        f"Opponent {actor} broke commitment {commitment_id} at step {step} "
                        f"on {targets or 'a promised target'}; verify evidence sharpness "
                        "and mixture decay adapted to this tell."
                    ),
                    step=step,
                    severity=0.55,
                    evidence=(
                        *(str(item) for item in breach.get("target_ids", ()) or ()),
                        str(breach.get("summary", "")),
                    ),
                    metadata={"actor_id": actor, "commitment_id": commitment_id},
                )
            )
        return cases

    # -- Planner and slot errors ----------------------------------------
    def _planner_cases(
        self, trace: CognitiveTraceLike, outcome: SeatOutcome | None
    ) -> list[ReflectiveCase]:
        cases: list[ReflectiveCase] = []
        lost = _lost(outcome)
        for turn in trace.planner_turns:
            surviving = tuple(str(item) for item in turn.surviving_ids)
            catastrophic = tuple(str(item) for item in turn.catastrophic_ids)
            dominated = tuple(str(item) for item in turn.dominated_ids)
            if int(turn.candidates_total) > 0 and not surviving:
                cases.append(
                    ReflectiveCase(
                        case_id=_case_id("overpruned", turn.step, turn.stage_id),
                        target_role=SlotRole.FRONTIER_POLICY,
                        category="credal_shield_overpruned",
                        summary=(
                            f"All {turn.candidates_total} candidates at step {turn.step} were pruned "
                            "by the catastrophic/credal shield."
                        ),
                        step=int(turn.step),
                        severity=0.70,
                        evidence=(
                            f"catastrophic={list(catastrophic)}",
                            f"dominated={list(dominated)}",
                        ),
                        metadata={"stage_id": turn.stage_id},
                    )
                )
            coordinated = str(turn.coordinated_action_id or "")
            is_coordinated = bool(
                coordinated and turn.selected_action_id == coordinated
            )
            if (
                not is_coordinated
                and turn.fallback_used
                and surviving
                and turn.selected_action_id
                and turn.selected_action_id not in surviving
            ):
                cases.append(
                    ReflectiveCase(
                        case_id=_case_id(
                            "fallback", turn.step, turn.stage_id, turn.selected_action_id
                        ),
                        target_role=SlotRole.STRATEGIC_PLAYBOOK,
                        category="invalid_action_fallback",
                        summary=(
                            f"Selected action {turn.selected_action_id!r} at step {turn.step} "
                            "was not on the undominated frontier; the action model or fallback "
                            "chose an invalid action."
                        ),
                        step=int(turn.step),
                        severity=0.55,
                        evidence=(f"surviving={list(surviving)}",),
                        metadata={"stage_id": turn.stage_id},
                    )
                )
            if (
                not is_coordinated
                and turn.fallback_used
                and turn.selected_action_id
                and turn.selected_action_id in dominated
            ):
                cases.append(
                    ReflectiveCase(
                        case_id=_case_id(
                            "soft-veto", turn.step, turn.selected_action_id
                        ),
                        target_role=SlotRole.FRONTIER_POLICY,
                        category="soft_veto_blunder",
                        summary=(
                            f"Soft-veto/dominance pruning marked {turn.selected_action_id!r} at "
                            f"step {turn.step} dominated, yet it was selected."
                        ),
                        step=int(turn.step),
                        severity=0.60,
                        evidence=(f"dominated={list(dominated)}",),
                        metadata={"stage_id": turn.stage_id},
                    )
                )
            if lost and (
                float(turn.selected_risk) >= 0.35 or bool(turn.selected_terminal)
            ):
                cases.append(
                    ReflectiveCase(
                        case_id=_case_id("rollout-loss", turn.step, turn.stage_id),
                        target_role=SlotRole.LEAF_EVALUATOR,
                        category="high_risk_branch_loss",
                        summary=(
                            f"Lost after selecting a high-risk action at step {turn.step} "
                            f"(risk={turn.selected_risk:.2f}, terminal={bool(turn.selected_terminal)}, "
                            f"continuation={turn.selected_continuation:.2f}); revalue continuation leaves."
                        ),
                        step=int(turn.step),
                        severity=0.65,
                        evidence=(
                            f"selected={turn.selected_action_id}",
                            f"continuation={turn.selected_continuation:.3f}",
                        ),
                        metadata={"stage_id": turn.stage_id},
                    )
                )
        return cases

    # -- Epistemic asymmetry augmentation -------------------------------
    def _epistemic_asymmetry_cases(
        self,
        timeline: Any,
        head_step: int,
        *,
        focal_id: str,
        metadata: _PublicTimelineMetadata,
    ) -> list[ReflectiveCase]:
        """Augments turning points with public ``epistemics.diff`` / ``query_awareness``."""
        cases: list[ReflectiveCase] = []
        try:
            diff = timeline.epistemics.diff(
                POVSpec.single(focal_id),
                POVSpec.public(),
                at_step=int(head_step),
            )
            entries = list(diff.gaps or ())
        except (KeyError, TypeError, ValueError):
            return []
        for entry in entries:
            target_type = str(entry.target_type)
            target_key = str(entry.target_key)
            if target_type == "entity" and target_key.startswith(
                _GROUP_ENTITY_PREFIXES
            ):
                continue
            if target_type == "edge" and any(
                token in target_key for token in _INTERNAL_EDGE_TOKENS
            ):
                continue
            ep_record = (
                metadata.episode_by_id(target_key, cutoff_step=int(head_step))
                if target_type == "episode"
                else None
            )
            belief_rows = metadata.belief_rows(
                target_type=target_type,
                target_key=target_key,
                step=int(head_step),
                episode=ep_record,
            )
            if target_type == "edge" and _is_internal_inference_edge(
                target_key, belief_rows
            ):
                continue
            if _is_authorized_group_gap(ep_record, belief_rows):
                continue
            if _is_dealer_grant(ep_record, belief_rows):
                continue
            aware_count = 0
            try:
                awareness = timeline.epistemics.query_awareness(
                    target_type,
                    target_key,
                    at_step=int(head_step),
                )
                aware_count = len(
                    set(awareness.direct_aware) | set(awareness.indirect_aware)
                )
            except (KeyError, TypeError, ValueError):
                aware_count = 0
            cases.append(
                ReflectiveCase(
                    case_id=_case_id(
                        "ep-asym", head_step, target_type, target_key, focal_id
                    ),
                    target_role=SlotRole.DISCOURSE_POLICY,
                    category="epistemic_asymmetry",
                    summary=(
                        f"Focal-vs-public epistemic asymmetry on {target_type}:{target_key} "
                        f"at step {head_step} (aware_observers={aware_count})."
                    ),
                    step=int(head_step),
                    severity=0.45,
                    evidence=(
                        f"gap_kind={entry.gap_kind}",
                        f"aware_observers={aware_count}",
                    ),
                    metadata={"source": "epistemic_diff", "target_type": target_type},
                )
            )
            if len(cases) >= 2:
                break
        return cases

    @staticmethod
    def _role_for_error(error: str) -> SlotRole:
        lowered = error.casefold()
        if "frontier" in lowered:
            return SlotRole.FRONTIER_POLICY
        if "leaf" in lowered:
            return SlotRole.LEAF_EVALUATOR
        if "discourse" in lowered:
            return SlotRole.DISCOURSE_POLICY
        if "modulat" in lowered or "belief" in lowered:
            return SlotRole.BELIEF_MODULATOR
        if "persuasion" in lowered:
            return SlotRole.PERSUASION_FRAMER
        if "playbook" in lowered:
            return SlotRole.STRATEGIC_PLAYBOOK
        return SlotRole.FRONTIER_POLICY

    def _slot_error_cases(self, trace: CognitiveTraceLike) -> list[ReflectiveCase]:
        cases: list[ReflectiveCase] = []
        for index, error in enumerate(trace.slot_errors):
            cases.append(
                ReflectiveCase(
                    case_id=_case_id("slot-error", index, error),
                    target_role=self._role_for_error(error),
                    category="slot_runtime_error",
                    summary=f"Slot runtime error: {error}",
                    step=0,
                    severity=0.70,
                    evidence=(str(error),),
                )
            )
        return cases

    # -- Calibration -----------------------------------------------------
    def _calibration_cases(
        self,
        *,
        cognitive_trace: CognitiveTraceLike | None,
        outcome: SeatOutcome | None,
    ) -> list[ReflectiveCase]:
        cases: list[ReflectiveCase] = []
        if cognitive_trace is not None:
            for point in cognitive_trace.calibration_points:
                brier = float(point.brier_error)
                log_loss = float(point.log_loss)
                if (
                    brier <= self.brier_error_threshold
                    and log_loss <= self.log_loss_threshold
                ):
                    continue
                cases.append(
                    ReflectiveCase(
                        case_id=_case_id("calibration", point.step, brier, log_loss),
                        target_role=SlotRole.BELIEF_MODULATOR,
                        category="calibration_error",
                        summary=(
                            f"Belief calibration at step {point.step}: "
                            f"brier={brier:.3f}, log_loss={log_loss:.3f} exceeded threshold."
                        ),
                        step=int(point.step),
                        severity=_clamp(max(0.35, brier, 0.5 * log_loss)),
                        metrics={"brier_error": brier, "log_loss": log_loss},
                    )
                )
        if outcome is not None:
            if int(outcome.brier_count) > 0:
                brier = float(outcome.brier_sum) / float(outcome.brier_count)
                log_loss = float(outcome.log_loss_sum) / float(outcome.brier_count)
                if brier > self.brier_error_threshold:
                    cases.append(
                        ReflectiveCase(
                            case_id=_case_id("outcome-brier", outcome.seat_id, brier),
                            target_role=SlotRole.BELIEF_MODULATOR,
                            category="calibration_error",
                            summary=(
                                f"Aggregate posterior Brier error was {brier:.3f}; recalibrate "
                                "likelihood modulation sharpness and noise blending."
                            ),
                            step=0,
                            severity=_clamp(brier),
                            metrics={"brier_score": brier},
                        )
                    )
                if log_loss > self.log_loss_threshold:
                    cases.append(
                        ReflectiveCase(
                            case_id=_case_id(
                                "outcome-log-loss", outcome.seat_id, log_loss
                            ),
                            target_role=SlotRole.BELIEF_MODULATOR,
                            category="log_loss_spike",
                            summary=(
                                f"Aggregate log loss was {log_loss:.3f}; reduce overconfident "
                                "wrong-way likelihood updates."
                            ),
                            step=0,
                            severity=_clamp(0.5 * log_loss),
                            metrics={"log_loss": log_loss},
                        )
                    )
            if float(outcome.ece) > self.brier_error_threshold:
                cases.append(
                    ReflectiveCase(
                        case_id=_case_id("outcome-ece", outcome.seat_id, outcome.ece),
                        target_role=SlotRole.BELIEF_MODULATOR,
                        category="calibration_error",
                        summary=(
                            f"Expected calibration error was {float(outcome.ece):.3f}; "
                            "the posterior confidence is misaligned with realized accuracy."
                        ),
                        step=0,
                        severity=_clamp(float(outcome.ece)),
                        metrics={"ece": float(outcome.ece)},
                    )
                )
        return cases

    # -- Diagnostic rules ------------------------------------------------
    def _call_diagnostic_rule(
        self, rule: Any, context: Any | None
    ) -> list[ReflectiveCase]:
        try:
            if isinstance(rule, DiagnosticRuleLike):
                result = rule.evaluate(context)
            elif callable(rule):
                result = rule(context)
            else:
                return []
        except (KeyError, TypeError, ValueError):
            return []
        return [case for case in result if isinstance(case, ReflectiveCase)]


__all__ = [
    "CognitiveTraceLike",
    "CritiqueReport",
    "DEFAULT_BRIER_ERROR_THRESHOLD",
    "DEFAULT_LOG_LOSS_THRESHOLD",
    "DiagnosticRuleLike",
    "EpistemicCritic",
    "hindsight_counterfactual_cases",
    "hindsight_score_candidate",
]
