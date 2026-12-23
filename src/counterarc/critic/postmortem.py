"""Epistemic post-mortem critic for the 6-slot cognitive genome.

The critic combines canonarc's gap-trajectory turning points with the runtime's
online ``EpisodeCognitiveTrace``: every speech preflight attempt, every planner
frontier, self-contradictions, observed opponent commitment breaches,
calibration points, and slot runtime errors.  Plugin ``DiagnosticRule``
callbacks are invoked with the caller-supplied deal context.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from canonarc import POVSpec, World
from canonarc.epistemics import trace_gap_trajectory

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
            cases.extend(self._slot_error_cases(cognitive_trace))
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
