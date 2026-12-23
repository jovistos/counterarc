"""Epistemic post-mortem critic for the 6-slot cognitive genome.

The critic combines canonarc's gap-trajectory turning points with the runtime's
online ``EpisodeCognitiveTrace``: every speech preflight attempt, every planner
frontier, self-contradictions, observed opponent commitment breaches,
calibration points, and slot runtime errors.  Plugin ``DiagnosticRule``
callbacks are invoked with the caller-supplied deal context.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from canonarc import POVSpec, World
from canonarc.epistemics import epistemic_diff, query_awareness, trace_gap_trajectory

from counterarc.core.channels import SeatOutcome
from counterarc.core.genome_schema import ReflectiveCase

DEFAULT_BRIER_ERROR_THRESHOLD = 0.35
DEFAULT_LOG_LOSS_THRESHOLD = 1.0


@runtime_checkable
class CognitiveTraceLike(Protocol):
    """Structural view of ``counterarc.runtime.trace.EpisodeCognitiveTrace``."""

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

    def by_slot(self) -> dict[str, tuple[ReflectiveCase, ...]]:
        grouped: dict[str, list[ReflectiveCase]] = {}
        for case in self.cases:
            grouped.setdefault(case.target_slot, []).append(case)
        return {slot: tuple(values) for slot, values in grouped.items()}

    def render_markdown(self) -> str:
        lines = ["# Epistemic post-mortems", ""]
        for case in self.cases:
            lines.append(f"## [{case.category}] {case.case_id} -> {case.target_slot}")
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


_GROUP_ENTITY_PREFIX = "group:"
_INTERNAL_EDGE_TOKENS: tuple[str, ...] = (
    ":inferred_role->",
    ":credence->",
    ":inferred_goal->",
)


class _TurningPointMetadata:
    """Resolves stored episode and epistemic rows for one turning point."""

    def __init__(self, store: Any, timeline_id: str, *, focal_id: str) -> None:
        self.store = store
        self.timeline_id = timeline_id
        self.focal_id = str(focal_id or "")
        self._chains_by_step: dict[int, tuple[tuple[str, ...], ...]] = {}
        self._episodes: dict[tuple[str, int], Any] = {}
        self._rows: dict[tuple[str, str, int], tuple[Any, ...]] = {}

    def episode(self, point: Any) -> Any:
        target_type = str(point.target_type)
        target_key = str(point.target_key)
        episode_id = (
            target_key
            if target_type == "episode"
            else str(point.caused_by_episode_id or "")
        )
        if not episode_id:
            return None
        step = int(point.step or 0)
        key = (episode_id, step)
        if key in self._episodes:
            return self._episodes[key]
        repository = self.store.episodes
        record = None
        if repository is not None:
            try:
                record = repository.get(self.timeline_id, episode_id, cutoff_step=step)
            except (AttributeError, KeyError, TypeError, ValueError):
                record = None
        self._episodes[key] = record
        return record

    def _probe_chains(self, point: Any, episode: Any) -> tuple[tuple[str, ...], ...]:
        step = int(point.step or 0)
        chains = self._chains_by_step.get(step)
        if chains is None:
            collected: set[tuple[str, ...]] = set()
            repository = self.store.epistemics
            if repository is not None:
                try:
                    for chain in repository.list_observer_chains(self.timeline_id, step):
                        clean = tuple(str(item) for item in chain if str(item).strip())
                        if clean:
                            collected.add(clean)
                except (AttributeError, KeyError, TypeError, ValueError):
                    pass
            chains = tuple(sorted(collected, key=lambda item: (len(item), item)))
            self._chains_by_step[step] = chains
        probes = [chain for chain in chains if chain]
        if self.focal_id:
            probes.append((self.focal_id,))
        if episode is not None:
            for attribution in (
                episode.witnesses or (),
                episode.participants or {},
            ):
                values = (
                    attribution.keys()
                    if isinstance(attribution, Mapping)
                    else attribution
                )
                for entity_id in values:
                    clean_id = str(entity_id).strip()
                    if clean_id:
                        probes.append((clean_id,))
        ordered: dict[tuple[str, ...], None] = {}
        for chain in probes:
            ordered.setdefault(chain, None)
        return tuple(ordered)

    def belief_rows(self, point: Any, episode: Any) -> tuple[Any, ...]:
        target_type = str(point.target_type)
        target_key = str(point.target_key)
        step = int(point.step or 0)
        key = (target_type, target_key, step)
        if key in self._rows:
            return self._rows[key]
        repository = self.store.epistemics
        rows: dict[int, Any] = {}
        if repository is not None:
            for chain in self._probe_chains(point, episode):
                try:
                    beliefs = repository.get_active_beliefs(
                        self.timeline_id,
                        step,
                        list(chain),
                        target_types=(target_type,),
                        target_keys=(target_key,),
                    )
                except (AttributeError, KeyError, TypeError, ValueError):
                    continue
                for row in beliefs:
                    rows[int(row.id if row.id is not None else len(rows))] = row
        resolved = tuple(rows.values())
        self._rows[key] = resolved
        return resolved


def _is_internal_inference_edge(target_key: str, rows: Sequence[Any]) -> bool:
    if any(token in target_key for token in _INTERNAL_EDGE_TOKENS):
        return True
    return any(str(row.source) == "inference" for row in rows)


def _is_authorized_group_gap(episode: Any, rows: Sequence[Any]) -> bool:
    if episode is not None and str(episode.predicate) == "group_speech":
        return True
    for row in rows:
        if str(row.scope) == "group":
            return True
        payload = row.believed_payload
        if isinstance(payload, Mapping) and "group_members" in payload:
            return True
    return False


def _is_dealer_grant(episode: Any, rows: Sequence[Any]) -> bool:
    if episode is not None and not dict(episode.participants or {}):
        return True
    for row in rows:
        payload = row.believed_payload
        if isinstance(payload, Mapping) and payload.get("dealer_grant") is True:
            return True
    return False


def _keep_turning_point(point: Any, *, episode: Any, rows: Sequence[Any]) -> bool:
    kind = str(point.kind)
    target_type = str(point.target_type)
    target_key = str(point.target_key)
    if target_type == "entity" and target_key.startswith(_GROUP_ENTITY_PREFIX):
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
    """Compiles canonarc traces and online cognitive traces into slot cases."""

    def __init__(
        self,
        *,
        max_cases: int = 64,
        brier_error_threshold: float = DEFAULT_BRIER_ERROR_THRESHOLD,
        log_loss_threshold: float = DEFAULT_LOG_LOSS_THRESHOLD,
    ) -> None:
        self.max_cases = max(1, int(max_cases))
        self.brier_error_threshold = float(brier_error_threshold)
        self.log_loss_threshold = float(log_loss_threshold)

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
        timeline_id: str = "main",
    ) -> CritiqueReport:
        timeline = world.timeline(timeline_id)
        head = int(timeline.info().head_step)
        omniscient = trace_gap_trajectory(
            world.store,
            timeline_id,
            start_step=0,
            end_step=head,
            observer_a="omniscient",
            observer_b=POVSpec.public(),
            perspective="omniscient",
        )
        focal = trace_gap_trajectory(
            world.store,
            timeline_id,
            start_step=0,
            end_step=head,
            observer_a=POVSpec.single(focal_id),
            observer_b=POVSpec.public(),
            perspective="subjective",
        )
        turning_points = (
            *[(point, "omniscient") for point in omniscient.turning_points],
            *[(point, "focal") for point in focal.turning_points],
        )
        metadata = _TurningPointMetadata(world.store, timeline_id, focal_id=focal_id)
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
            rows = metadata.belief_rows(point, episode)
            if not _keep_turning_point(point, episode=episode, rows=rows):
                continue
            kept += 1
            cases.append(
                self._turning_point_case(point, source=source, trace=cognitive_trace)
            )

        issue_count = 0
        if cognitive_trace is not None:
            # Synthesize turning points from online cognitive traces when CanonArc
            # gap trajectories yield none (e.g. unique per-event target_keys).
            if kept == 0:
                prev_brier: float | None = None
                for cal in cognitive_trace.calibration_points:
                    brier = float(cal.brier_error)
                    if prev_brier is not None and abs(brier - prev_brier) >= 0.12:
                        kept += 1
                        cases.append(
                            ReflectiveCase(
                                case_id=_case_id("cal-shift", cal.step, focal_id),
                                target_slot="likelihood_modulator.py",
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
                            case_id=_case_id("breach-tp", b_step, breach.get("actor_id", "")),
                            target_slot="likelihood_modulator.py",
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
                                case_id=_case_id("frontier-tp", turn.step, turn.stage_id),
                                target_slot="frontier_policy.py",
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
                self._hindsight_counterfactual_cases(
                    cognitive_trace,
                    outcome=outcome,
                    ground_truth_labels=ground_truth_labels,
                )
            )
            cases.extend(self._slot_error_cases(cognitive_trace))
        cases.extend(
            self._epistemic_asymmetry_cases(
                world, timeline_id, head, focal_id=focal_id, metadata=metadata
            )
        )
        cases.extend(
            self._calibration_cases(cognitive_trace=cognitive_trace, outcome=outcome)
        )
        for rule in diagnostic_rules:
            cases.extend(self._call_diagnostic_rule(rule, diagnostic_context))

        ordered = sorted(
            cases,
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
        for item in (
            point.summary_a,
            point.summary_b,
            point.caused_by_episode_id,
        ):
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
            slot = "discourse_policy.py"
            summary = (
                f"Public belief cover closed at step {step} on {target_type}:{target_key} "
                f"({source} view; {posture_text})."
            )
        elif kind == "stale_diverged":
            slot = "likelihood_modulator.py"
            category = kind
            severity = 0.55
            summary = (
                f"Belief stale divergence at step {step} on {target_type}:{target_key}; "
                "sharpen likelihood modulation on new evidence."
            )
        elif kind in {"gap_opened", "deception_pierced", "deception_started"}:
            slot = "strategic_playbook.md"
            category = kind
            severity = 0.55 if kind == "gap_opened" else 0.65
            summary = (
                f"{kind} at step {step} on {target_type}:{target_key} "
                f"({source} view); adjust tactical decision policy."
            )
        else:
            slot = "strategic_playbook.md"
            category = kind
            severity = 0.40
            summary = f"{kind} at step {step} on {target_type}:{target_key} ({source} view)."
        return ReflectiveCase(
            case_id=_case_id("turning", kind, step, target_key, source),
            target_slot=slot,
            category=category,
            summary=summary,
            step=step,
            severity=severity,
            evidence=tuple(evidence),
            metadata={"source": source, "target_type": target_type},
        )

    # -- Preflight verification ----------------------------------------
    @staticmethod
    def _preflight_slot(rule_id: str) -> str:
        if rule_id in {"deterministic_pov_leak", "ledger_fact_consistency"}:
            return "persuasion_framer.md"
        if rule_id in {"observer_inference_probe", "commitment_continuity"}:
            return "discourse_policy.py"
        return "persuasion_framer.md"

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
                        evidence.append(f"sanitized_to={str(attempt.sanitized_to)[:300]}")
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
                            target_slot=self._preflight_slot(rule_id),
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
                int(speech.emitted_commitments or 0)
                if speech is not None
                else 0
            )
            if prior_commitments > 0:
                slot = "discourse_policy.py"
                category = "commitment_budget_contradiction"
                summary = (
                    f"{actor} contradicted a prior commitment at step {step} after "
                    f"emitting {prior_commitments} commitment(s); lower the commitment budget."
                )
            else:
                slot = "strategic_playbook.md"
                category = "action_commitment_contradiction"
                summary = (
                    f"{actor} contradicted a prior commitment or action at step {step}."
                )
            evidence = [str(item) for item in contradiction.intervening_episode_ids or ()]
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
                    target_slot=slot,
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
            targets = ", ".join(str(item) for item in breach.get("target_ids", ()) or ())
            cases.append(
                ReflectiveCase(
                    case_id=_case_id("breach", actor, step, commitment_id),
                    target_slot="likelihood_modulator.py",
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
                        target_slot="frontier_policy.py",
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
                        case_id=_case_id("fallback", turn.step, turn.stage_id, turn.selected_action_id),
                        target_slot="strategic_playbook.md",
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
                        case_id=_case_id("soft-veto", turn.step, turn.selected_action_id),
                        target_slot="frontier_policy.py",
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
                        target_slot="leaf_evaluator.py",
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

    # -- Hindsight omniscient counterfactuals ---------------------------
    @staticmethod
    def _entity_label_matches(
        raw_truth: Any,
        target_labels: set[str],
    ) -> bool:
        if isinstance(raw_truth, str):
            return raw_truth in target_labels
        if isinstance(raw_truth, (list, tuple, set, frozenset)):
            return any(str(lbl) in target_labels for lbl in raw_truth)
        return False

    @classmethod
    def _score_belief_eval_specs(
        cls,
        eval_specs: Sequence[Mapping[str, Any]],
        ground_truth_labels: Mapping[str, Any],
    ) -> float | None:
        """Evaluates domain-general subset/signaling specs under omniscient w*."""
        total = 0.0
        matched = False
        for spec in eval_specs:
            if not isinstance(spec, Mapping):
                continue
            kind = str(spec.get("kind", ""))
            entities = [str(e) for e in (spec.get("entities") or ())]
            target_labels = {str(lbl) for lbl in (spec.get("target_labels") or ())}
            if not entities or not target_labels:
                continue
            if not any(e in ground_truth_labels for e in entities):
                continue
            true_count = sum(
                1
                for e in entities
                if e in ground_truth_labels
                and cls._entity_label_matches(ground_truth_labels[e], target_labels)
            )
            matched = True
            if kind == "signaling_target":
                min_c = int(spec.get("min_count", 1))
                max_raw = spec.get("max_count")
                max_c = len(entities) if max_raw is None else int(max_raw)
                if min_c <= true_count <= max_c:
                    total += float(spec.get("scale", 0.0))
            elif kind == "subset_threshold":
                weight = float(spec.get("weight", 1.0))
                threshold = int(spec.get("threshold_count", 1))
                act_rate = max(0.0, min(1.0, float(spec.get("activation_rate", 1.0))))
                below_val = float(spec.get("below_threshold_value", 0.0))
                above_val = float(spec.get("above_threshold_value", 0.0))
                if true_count < threshold:
                    p_act = 0.0
                else:
                    survival = 0.0
                    for k in range(threshold):
                        survival += (
                            math.comb(true_count, k)
                            * (act_rate**k)
                            * ((1.0 - act_rate) ** (true_count - k))
                        )
                    p_act = max(0.0, min(1.0, 1.0 - survival))
                total += weight * ((1.0 - p_act) * below_val + p_act * above_val)
        return total if matched else None

    @staticmethod
    def _hindsight_score_candidate(
        summary: Mapping[str, Any],
        *,
        lost: bool,
        ground_truth_labels: Mapping[str, Any] | None,
        selected_action_id: str,
    ) -> float:
        """Scores a planner candidate under ground truth / realized outcome."""
        action_id = str(summary.get("action_id", ""))
        cont = float(summary.get("continuation_value", 0.0))
        risk = float(summary.get("expected_risk", 0.0))
        total = float(summary.get("total_value", cont))
        features = summary.get("domain_features")
        if isinstance(ground_truth_labels, Mapping):
            if isinstance(features, Mapping):
                target = ground_truth_labels.get("winning_action_id") or ground_truth_labels.get(
                    "true_action_id"
                )
                if target is not None and str(target) == action_id:
                    return total + 1.0
                true_code = ground_truth_labels.get("true_code")
                if true_code is not None and str(features.get("code", "")) == str(true_code):
                    return total + 1.0
                true_utility = ground_truth_labels.get("action_utilities")
                if isinstance(true_utility, Mapping) and action_id in true_utility:
                    return float(true_utility[action_id])
            # Evaluate domain-general subset/signaling specs under omniscient
            # plugin labels ``{entity_id: true_label_or_set}``.
            eval_specs = summary.get("belief_eval_specs")
            if isinstance(eval_specs, (list, tuple)) and eval_specs:
                truth_score = EpistemicCritic._score_belief_eval_specs(
                    eval_specs, ground_truth_labels
                )
                if truth_score is not None:
                    return float(truth_score)
            if isinstance(features, Mapping):
                target_entity = features.get("target_entity") or features.get("target_id")
                target_lbl = features.get("target_label")
                if (
                    target_entity is not None
                    and target_lbl is not None
                    and str(target_entity) in ground_truth_labels
                ):
                    if EpistemicCritic._entity_label_matches(
                        ground_truth_labels[str(target_entity)], {str(target_lbl)}
                    ):
                        return total + 1.0
        # Zero-rollout structural hindsight fallback: on a loss, penalize the
        # chosen high-risk branch relative to safer high-continuation options.
        if lost and action_id == selected_action_id:
            return cont - 1.5 * max(0.0, risk) - 0.15
        return cont - 0.5 * max(0.0, risk)

    def _hindsight_counterfactual_cases(
        self,
        trace: CognitiveTraceLike,
        *,
        outcome: SeatOutcome | None,
        ground_truth_labels: Mapping[str, Any] | None,
    ) -> list[ReflectiveCase]:
        """Emits zero-rollout, slot-targeted counterfactual regret cases."""
        cases: list[ReflectiveCase] = []
        lost = _lost(outcome)
        cal_by_step = {
            int(point.step): float(point.brier_error)
            for point in trace.calibration_points
        }
        for turn in trace.planner_turns:
            raw_summaries = turn.candidate_summaries if hasattr(turn, "candidate_summaries") else ()
            summaries = tuple(
                item for item in (raw_summaries or ())
                if isinstance(item, Mapping)
            )
            if len(summaries) < 2:
                continue
            selected_id = str(turn.selected_action_id or "")
            surviving = {str(x) for x in turn.surviving_ids}
            dominated = {str(x) for x in turn.dominated_ids}
            catastrophic = {str(x) for x in turn.catastrophic_ids}

            focal_best = max(
                summaries,
                key=lambda s: float(s.get("effective_priority", s.get("total_value", 0.0))),
            )
            hindsight_best = max(
                summaries,
                key=lambda s: self._hindsight_score_candidate(
                    s,
                    lost=lost,
                    ground_truth_labels=ground_truth_labels,
                    selected_action_id=selected_id,
                ),
            )
            chosen_summary = next(
                (s for s in summaries if str(s.get("action_id", "")) == selected_id),
                None,
            )
            best_id = str(hindsight_best.get("action_id", ""))
            focal_best_id = str(focal_best.get("action_id", ""))
            if not best_id or best_id == selected_id:
                continue
            chosen_h = (
                self._hindsight_score_candidate(
                    chosen_summary,
                    lost=lost,
                    ground_truth_labels=ground_truth_labels,
                    selected_action_id=selected_id,
                )
                if chosen_summary is not None
                else 0.0
            )
            best_h = self._hindsight_score_candidate(
                hindsight_best,
                lost=lost,
                ground_truth_labels=ground_truth_labels,
                selected_action_id=selected_id,
            )
            regret = float(best_h - chosen_h)
            if regret <= 1e-4:
                continue
            severity = _clamp(max(0.45, min(0.95, 0.40 + 0.45 * regret)))
            brier_at_step = cal_by_step.get(int(turn.step), 0.0)
            used_llm = bool(turn.used_llm) if hasattr(turn, "used_llm") else False

            # 1. Prompt Selection Regret -> strategic_playbook.md
            if used_llm and best_id in surviving and selected_id in surviving:
                cases.append(
                    ReflectiveCase(
                        case_id=_case_id("hs-select", turn.step, turn.stage_id, best_id),
                        target_slot="strategic_playbook.md",
                        category="hindsight_selection_regret",
                        summary=(
                            f"Selection regret at step {turn.step}: {best_id!r} was on the "
                            f"frontier alongside chosen {selected_id!r} (regret={regret:.3f})."
                        ),
                        step=int(turn.step),
                        severity=severity,
                        evidence=(
                            f"chosen={selected_id}",
                            f"hindsight_best={best_id}",
                        ),
                        metrics={"hindsight_regret": regret},
                    )
                )
            # 2. Shield / Valuation Regret -> frontier_policy.py / leaf_evaluator.py
            elif best_id in catastrophic or best_id in dominated:
                cases.append(
                    ReflectiveCase(
                        case_id=_case_id("hs-shield", turn.step, turn.stage_id, best_id),
                        target_slot="frontier_policy.py",
                        category="hindsight_shield_regret",
                        summary=(
                            f"Shield regret at step {turn.step}: higher-value action {best_id!r} "
                            f"was pruned (catastrophic={best_id in catastrophic}, "
                            f"dominated={best_id in dominated}, regret={regret:.3f})."
                        ),
                        step=int(turn.step),
                        severity=severity,
                        evidence=(
                            f"chosen={selected_id}",
                            f"pruned_best={best_id}",
                        ),
                        metrics={"hindsight_regret": regret},
                    )
                )
            # 3. Belief Regret -> likelihood_modulator.py
            elif focal_best_id != best_id and brier_at_step >= 0.15:
                cases.append(
                    ReflectiveCase(
                        case_id=_case_id("hs-belief", turn.step, turn.stage_id, best_id),
                        target_slot="likelihood_modulator.py",
                        category="hindsight_belief_regret",
                        summary=(
                            f"Belief regret at step {turn.step}: focal best {focal_best_id!r} "
                            f"diverged from hindsight best {best_id!r} under brier={brier_at_step:.3f} "
                            f"(regret={regret:.3f})."
                        ),
                        step=int(turn.step),
                        severity=severity,
                        evidence=(
                            f"focal_best={focal_best_id}",
                            f"hindsight_best={best_id}",
                        ),
                        metrics={"hindsight_regret": regret, "brier_error": brier_at_step},
                    )
                )
            # 4. Valuation Regret -> leaf_evaluator.py
            else:
                cases.append(
                    ReflectiveCase(
                        case_id=_case_id("hs-value", turn.step, turn.stage_id, best_id),
                        target_slot="leaf_evaluator.py",
                        category="hindsight_valuation_regret",
                        summary=(
                            f"Valuation regret at step {turn.step}: action {best_id!r} "
                            f"outscored chosen {selected_id!r} in hindsight (regret={regret:.3f})."
                        ),
                        step=int(turn.step),
                        severity=severity,
                        evidence=(
                            f"chosen={selected_id}",
                            f"hindsight_best={best_id}",
                        ),
                        metrics={"hindsight_regret": regret},
                    )
                )
        return cases

    # -- Epistemic asymmetry augmentation -------------------------------
    def _epistemic_asymmetry_cases(
        self,
        world: World,
        timeline_id: str,
        head_step: int,
        *,
        focal_id: str,
        metadata: _TurningPointMetadata,
    ) -> list[ReflectiveCase]:
        """Augments turning points with focal-vs-public epistemic_diff / query_awareness."""
        cases: list[ReflectiveCase] = []
        try:
            diff = epistemic_diff(
                world.store,
                timeline_id,
                int(head_step),
                POVSpec.single(focal_id),
                POVSpec.public(),
            )
            entries = list(diff.gaps or ())
        except (AttributeError, KeyError, TypeError, ValueError):
            return []
        for entry in entries:
            target_type = str(entry.target_type)
            target_key = str(entry.target_key)
            if target_type == "entity" and target_key.startswith(_GROUP_ENTITY_PREFIX):
                continue
            if target_type == "edge" and any(
                token in target_key for token in _INTERNAL_EDGE_TOKENS
            ):
                continue
            ep_record = None
            if target_type == "episode" and world.store.episodes is not None:
                try:
                    ep_record = world.store.episodes.get(
                        timeline_id, target_key, cutoff_step=int(head_step)
                    )
                except (AttributeError, KeyError, TypeError, ValueError):
                    ep_record = None
            belief_rows: tuple[Any, ...] = ()
            if world.store.epistemics is not None:
                try:
                    belief_rows = tuple(
                        world.store.epistemics.get_active_beliefs(
                            timeline_id,
                            int(head_step),
                            [focal_id],
                            target_types=(target_type,),  # type: ignore[arg-type]
                            target_keys=(target_key,),
                        )
                    )
                except (AttributeError, KeyError, TypeError, ValueError):
                    belief_rows = ()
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
                awareness = query_awareness(
                    world.store,
                    timeline_id,
                    int(head_step),
                    target_type,  # type: ignore[arg-type]
                    target_key,
                )
                aware_count = len(set(awareness.direct_aware) | set(awareness.indirect_aware))
            except (AttributeError, KeyError, TypeError, ValueError):
                aware_count = 0
            cases.append(
                ReflectiveCase(
                    case_id=_case_id("ep-asym", head_step, target_type, target_key, focal_id),
                    target_slot="discourse_policy.py",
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
    def _slot_for_error(error: str) -> str:
        lowered = error.casefold()
        if "frontier_policy" in lowered:
            return "frontier_policy.py"
        if "leaf_evaluator" in lowered:
            return "leaf_evaluator.py"
        if "discourse_policy" in lowered:
            return "discourse_policy.py"
        if "likelihood_modulator" in lowered:
            return "likelihood_modulator.py"
        if "persuasion_framer" in lowered:
            return "persuasion_framer.md"
        if "strategic_playbook" in lowered:
            return "strategic_playbook.md"
        return "frontier_policy.py"

    def _slot_error_cases(self, trace: CognitiveTraceLike) -> list[ReflectiveCase]:
        cases: list[ReflectiveCase] = []
        for index, error in enumerate(trace.slot_errors):
            cases.append(
                ReflectiveCase(
                    case_id=_case_id("slot-error", index, error),
                    target_slot=self._slot_for_error(error),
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
                        target_slot="likelihood_modulator.py",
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
                            target_slot="likelihood_modulator.py",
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
                            case_id=_case_id("outcome-log-loss", outcome.seat_id, log_loss),
                            target_slot="likelihood_modulator.py",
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
                        target_slot="likelihood_modulator.py",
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
]
