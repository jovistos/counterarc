"""Epistemic post-mortem critic.

The critic replays a private world through canonarc's gap-trajectory primitive
twice: omniscient-vs-public for hidden secrets that reached the table, and
focal-vs-public for the agent's own knowledge.  Turning points, verification
failures, contradiction records, and calibration spikes are compiled into
compact, slot-targeted reflective cases for the harness proposer.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from canonarc import POVSpec, World
from canonarc.epistemics import trace_gap_trajectory

from counterarc.optimizers.protocol import ReflectiveCase

from ._routing import slot_for_issue as _slot_for_issue
from ._routing import slot_for_turning_point as _slot_for_turning_point

# Calibration spikes above this absolute error trigger a posterior-feature case.
DEFAULT_BRIER_ERROR_THRESHOLD = 0.25


@dataclass(frozen=True)
class CritiqueReport:
    """All cases plus the raw turning-point counts used to produce them."""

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
            lines.append(
                f"## [{case.category}] {case.case_id} -> {case.target_slot}"
            )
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


def _calibration_points(
    calibration_errors: Mapping[Any, Any] | Sequence[Any] | None,
) -> list[tuple[int, float]]:
    if calibration_errors is None:
        return []
    points: list[tuple[int, float]] = []
    pairs: list[tuple[Any, Any]] = []
    if isinstance(calibration_errors, Mapping):
        pairs.extend(calibration_errors.items())
    else:
        pairs.extend((None, item) for item in calibration_errors)
    for raw_step, raw_value in pairs:
        if isinstance(raw_value, Mapping):
            step = int(raw_step if raw_step is not None else raw_value.get("step", 0))
            value = raw_value.get(
                "calibration_error",
                raw_value.get("brier_error", raw_value.get("brier", raw_value.get("error", 0.0))),
            )
        elif isinstance(raw_value, (tuple, list)) and len(raw_value) == 2:
            step = int(raw_step if raw_step is not None else raw_value[0])
            value = raw_value[1]
        else:
            step = int(raw_step if raw_step is not None else 0)
            value = raw_value
        try:
            points.append((step, float(value)))
        except (TypeError, ValueError):
            continue
    return points


_GROUP_ENTITY_PREFIX = "group:"
_INTERNAL_EDGE_TOKENS: tuple[str, ...] = (
    ":inferred_role->",
    ":credence->",
    ":inferred_goal->",
)


class _TurningPointMetadata:
    """Resolves stored episode and epistemic rows for one turning point.

    All lookups are best-effort and cached per target/step so the post-mortem
    stays a read-only projection of the canonarc store.
    """

    def __init__(self, store: Any, timeline_id: str, *, focal_id: str) -> None:
        self.store = store
        self.timeline_id = timeline_id
        self.focal_id = str(focal_id or "")
        self._chains_by_step: dict[int, tuple[tuple[str, ...], ...]] = {}
        self._episodes: dict[tuple[str, int], Any] = {}
        self._rows: dict[tuple[str, str, int], tuple[Any, ...]] = {}

    def episode(self, point: Any) -> Any:
        target_type = str(getattr(point, "target_type", ""))
        target_key = str(getattr(point, "target_key", ""))
        episode_id = (
            target_key
            if target_type == "episode"
            else str(getattr(point, "caused_by_episode_id", "") or "")
        )
        if not episode_id:
            return None
        step = int(getattr(point, "step", 0) or 0)
        key = (episode_id, step)
        if key in self._episodes:
            return self._episodes[key]
        repository = getattr(self.store, "episodes", None)
        record = None
        if repository is not None:
            try:
                record = repository.get(
                    self.timeline_id, episode_id, cutoff_step=step
                )
            except (AttributeError, KeyError, TypeError, ValueError):
                record = None
        self._episodes[key] = record
        return record

    def _probe_chains(self, point: Any, episode: Any) -> tuple[tuple[str, ...], ...]:
        step = int(getattr(point, "step", 0) or 0)
        chains = self._chains_by_step.get(step)
        if chains is None:
            collected: set[tuple[str, ...]] = set()
            repository = getattr(self.store, "epistemics", None)
            if repository is not None:
                try:
                    for chain in repository.list_observer_chains(
                        self.timeline_id, step
                    ):
                        clean = tuple(
                            str(item) for item in chain if str(item).strip()
                        )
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
                getattr(episode, "witnesses", ()) or (),
                getattr(episode, "participants", {}) or {},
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
        # Deduplicate while preserving deterministic order.
        ordered: dict[tuple[str, ...], None] = {}
        for chain in probes:
            ordered.setdefault(chain, None)
        return tuple(ordered)

    def belief_rows(self, point: Any, episode: Any) -> tuple[Any, ...]:
        target_type = str(getattr(point, "target_type", ""))
        target_key = str(getattr(point, "target_key", ""))
        step = int(getattr(point, "step", 0) or 0)
        key = (target_type, target_key, step)
        if key in self._rows:
            return self._rows[key]
        repository = getattr(self.store, "epistemics", None)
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
                    rows[int(getattr(row, "id", len(rows)))] = row
        resolved = tuple(rows.values())
        self._rows[key] = resolved
        return resolved


def _is_internal_inference_edge(target_key: str, rows: Sequence[Any]) -> bool:
    if any(token in target_key for token in _INTERNAL_EDGE_TOKENS):
        return True
    return any(str(getattr(row, "source", "")) == "inference" for row in rows)


def _is_authorized_group_gap(episode: Any, rows: Sequence[Any]) -> bool:
    if episode is not None and str(getattr(episode, "predicate", "")) == "group_speech":
        return True
    for row in rows:
        if str(getattr(row, "scope", "")) == "group":
            return True
        payload = getattr(row, "believed_payload", None)
        if isinstance(payload, Mapping) and "group_members" in payload:
            return True
    return False


def _is_dealer_grant(episode: Any, rows: Sequence[Any]) -> bool:
    if episode is not None and not dict(getattr(episode, "participants", {}) or {}):
        return True
    for row in rows:
        payload = getattr(row, "believed_payload", None)
        if isinstance(payload, Mapping) and payload.get("dealer_grant") is True:
            return True
    return False


def _keep_turning_point(
    point: Any, *, episode: Any, rows: Sequence[Any]
) -> bool:
    kind = str(getattr(point, "kind", ""))
    target_type = str(getattr(point, "target_type", ""))
    target_key = str(getattr(point, "target_key", ""))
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
    """Compiles canonarc traces into reflective cases for target genome slots."""

    def __init__(
        self,
        *,
        max_cases: int = 64,
        brier_error_threshold: float = DEFAULT_BRIER_ERROR_THRESHOLD,
    ) -> None:
        self.max_cases = max(1, int(max_cases))
        self.brier_error_threshold = float(brier_error_threshold)

    # -- World-based critique ------------------------------------------
    def critique_world(
        self,
        world: World,
        timeline_id: str = "main",
        *,
        focal_id: str,
        scorecards: Sequence[Any] = (),
        contradictions: Sequence[Any] = (),
        calibration_errors: Mapping[Any, Any] | Sequence[Any] | None = None,
        start_step: int = 0,
        end_step: int | None = None,
        metrics: Mapping[str, Any] | None = None,
    ) -> tuple[ReflectiveCase, ...]:
        return self.critique_report(
            world,
            timeline_id,
            focal_id=focal_id,
            scorecards=scorecards,
            contradictions=contradictions,
            calibration_errors=calibration_errors,
            start_step=start_step,
            end_step=end_step,
            metrics=metrics,
        ).cases

    def critique_report(
        self,
        world: World,
        timeline_id: str = "main",
        *,
        focal_id: str,
        scorecards: Sequence[Any] = (),
        contradictions: Sequence[Any] = (),
        calibration_errors: Mapping[Any, Any] | Sequence[Any] | None = None,
        start_step: int = 0,
        end_step: int | None = None,
        metrics: Mapping[str, Any] | None = None,
    ) -> CritiqueReport:
        timeline = world.timeline(timeline_id)
        head = int(timeline.info().head_step) if end_step is None else int(end_step)
        return self._critique_report_from_store(
            world.store,
            timeline_id,
            focal_id=focal_id,
            scorecards=scorecards,
            contradictions=contradictions,
            calibration_errors=calibration_errors,
            start_step=start_step,
            end_step=head,
            metrics=metrics,
        )

    def critique_store(
        self,
        store: Any,
        timeline_id: str = "main",
        *,
        focal_id: str,
        scorecards: Sequence[Any] = (),
        contradictions: Sequence[Any] = (),
        calibration_errors: Mapping[Any, Any] | Sequence[Any] | None = None,
        start_step: int = 0,
        end_step: int | None = None,
        metrics: Mapping[str, Any] | None = None,
    ) -> tuple[ReflectiveCase, ...]:
        info = store.timelines.get(timeline_id)
        if info is None:
            raise KeyError(f"unknown timeline {timeline_id!r}")
        head = int(info.head_step) if end_step is None else int(end_step)
        return self._critique_report_from_store(
            store,
            timeline_id,
            focal_id=focal_id,
            scorecards=scorecards,
            contradictions=contradictions,
            calibration_errors=calibration_errors,
            start_step=start_step,
            end_step=head,
            metrics=metrics,
        ).cases

    def _critique_report_from_store(
        self,
        store: Any,
        timeline_id: str,
        *,
        focal_id: str,
        scorecards: Sequence[Any],
        contradictions: Sequence[Any],
        calibration_errors: Mapping[Any, Any] | Sequence[Any] | None,
        start_step: int,
        end_step: int,
        metrics: Mapping[str, Any] | None,
    ) -> CritiqueReport:
        start = max(0, int(start_step))
        head = max(start, int(end_step))
        omniscient = trace_gap_trajectory(
            store,
            timeline_id,
            start_step=start,
            end_step=head,
            observer_a="omniscient",
            observer_b=POVSpec.public(),
            perspective="omniscient",
        )
        focal = trace_gap_trajectory(
            store,
            timeline_id,
            start_step=start,
            end_step=head,
            observer_a=POVSpec.single(focal_id),
            observer_b=POVSpec.public(),
            perspective="subjective",
        )
        cases: list[ReflectiveCase] = []
        seen_points: set[tuple[str, int, str, str]] = set()
        turning_points = (
            *[(point, "omniscient") for point in omniscient.turning_points],
            *[(point, "focal") for point in focal.turning_points],
        )
        metadata = _TurningPointMetadata(store, timeline_id, focal_id=focal_id)
        kept_turning_points = 0
        for point, source in turning_points:
            key = (
                str(getattr(point, "kind", "")),
                int(getattr(point, "step", 0)),
                str(getattr(point, "target_key", "")),
                str(getattr(point, "target_type", "")),
            )
            if key in seen_points:
                continue
            seen_points.add(key)
            episode = metadata.episode(point)
            rows = metadata.belief_rows(point, episode)
            if not _keep_turning_point(point, episode=episode, rows=rows):
                continue
            kept_turning_points += 1
            cases.append(self._turning_point_case(point, source=source))
        for scorecard in scorecards:
            cases.extend(self._scorecard_cases(scorecard))
        for contradiction in contradictions:
            cases.append(self._contradiction_case(contradiction))
        cases.extend(
            self._calibration_cases(
                calibration_errors=calibration_errors,
                metrics=metrics,
            )
        )
        ordered = sorted(
            cases,
            key=lambda case: (-float(case.severity), int(case.step), case.case_id),
        )[: self.max_cases]
        return CritiqueReport(
            cases=tuple(ordered),
            turning_point_count=kept_turning_points,
            issue_count=sum(len(getattr(obj, "issues", ()) or ()) for obj in scorecards),
            contradiction_count=len(contradictions),
            metadata={
                "start_step": start,
                "end_step": head,
                "focal_id": focal_id,
                "raw_turning_point_count": len(turning_points),
            },
        )

    # -- Convenience facade --------------------------------------------
    def critique(
        self,
        world_or_store: Any,
        timeline_id: str = "main",
        *,
        focal_id: str,
        **kwargs: Any,
    ) -> tuple[ReflectiveCase, ...]:
        if isinstance(world_or_store, World):
            return self.critique_world(
                world_or_store, timeline_id, focal_id=focal_id, **kwargs
            )
        if hasattr(world_or_store, "timelines") or hasattr(
            world_or_store, "list_mutation_steps"
        ):
            return self.critique_store(
                world_or_store, timeline_id, focal_id=focal_id, **kwargs
            )
        raise TypeError(
            "EpistemicCritic.critique requires a canonarc World, Timeline store, "
            "or StorageBackend"
        )

    def critique_verification(
        self,
        scorecards: Sequence[Any],
        *,
        focal_id: str = "",
    ) -> tuple[ReflectiveCase, ...]:
        _ = focal_id
        cases: list[ReflectiveCase] = []
        for scorecard in scorecards:
            cases.extend(self._scorecard_cases(scorecard))
        return tuple(
            sorted(cases, key=lambda case: (-case.severity, case.step, case.case_id))[
                : self.max_cases
            ]
        )

    # -- Case builders --------------------------------------------------
    def _turning_point_case(self, point: Any, *, source: str) -> ReflectiveCase:
        kind = str(getattr(point, "kind", "epistemic_shift"))
        target_key = str(getattr(point, "target_key", ""))
        target_type = str(getattr(point, "target_type", ""))
        step = int(getattr(point, "step", 0))
        severity = {
            "gap_closed": 0.85,
            "deception_started": 0.65,
            "deception_pierced": 0.55,
            "gap_opened": 0.45,
            "stale_diverged": 0.40,
        }.get(kind, 0.40)
        perspective = str(getattr(point, "status_a", ""))
        observer = str(getattr(point, "status_b", ""))
        summary = (
            f"{kind} at step {step} on {target_type}:{target_key} "
            f"({source} view; status A={perspective}, B={observer})."
        )
        evidence = tuple(
            item
            for item in (
                getattr(point, "summary_a", None),
                getattr(point, "summary_b", None),
                getattr(point, "caused_by_episode_id", None),
            )
            if item
        )
        return ReflectiveCase(
            case_id=_case_id("turning", kind, step, target_key, source),
            target_slot=_slot_for_turning_point(kind),
            category=kind,
            summary=summary,
            step=step,
            severity=severity,
            evidence=evidence,
            metrics={},
            metadata={"source": source, "target_type": target_type},
        )

    def _scorecard_cases(self, scorecard: Any) -> list[ReflectiveCase]:
        issues = tuple(getattr(scorecard, "issues", ()) or ())
        cases: list[ReflectiveCase] = []
        for issue in issues:
            severity = str(getattr(issue, "severity", "warning"))
            if severity not in {"error", "warning"}:
                continue
            code = str(getattr(issue, "code", "") or getattr(issue, "rule_id", "verification"))
            dimension = str(getattr(issue, "dimension", "ledger_consistency"))
            step = int(getattr(issue, "step", 0) or 0)
            score = 0.9 if severity == "error" else 0.55
            evidence: list[str] = []
            span = getattr(issue, "span", None)
            if isinstance(span, str) and span.strip():
                evidence.append(span.strip())
            repair = str(getattr(issue, "repair_hint", "") or getattr(issue, "suggestion", ""))
            if repair:
                evidence.append(repair)
            cases.append(
                ReflectiveCase(
                    case_id=_case_id("issue", code, step, getattr(issue, "target_key", "")),
                    target_slot=_slot_for_issue(code, dimension),
                    category=code,
                    summary=str(getattr(issue, "message", "verification issue")),
                    step=step,
                    severity=score,
                    evidence=tuple(evidence),
                    metrics={},
                    metadata={"dimension": dimension, "rule_id": str(getattr(issue, "rule_id", code))},
                )
            )
        return cases

    def _contradiction_case(self, contradiction: Any) -> ReflectiveCase:
        kind = str(getattr(contradiction, "kind", "commitment_breach"))
        actor = str(getattr(contradiction, "actor_id", "unknown"))
        step = int(getattr(contradiction, "step", 0) or 0)
        summary = str(
            getattr(contradiction, "summary", "")
            or f"{actor} produced a {kind} at step {step}."
        )
        slot = "persuasion_framer.md" if kind == "commitment_breach" else "strategic_playbook.md"
        return ReflectiveCase(
            case_id=_case_id("contradiction", kind, actor, step, getattr(contradiction, "prior_step", 0)),
            target_slot=slot,
            category=kind,
            summary=summary,
            step=step,
            severity=0.75,
            evidence=tuple(
                str(item)
                for item in getattr(contradiction, "intervening_episode_ids", ()) or ()
            ),
            metrics={},
            metadata={"actor_id": actor},
        )

    def _calibration_cases(
        self,
        *,
        calibration_errors: Mapping[Any, Any] | Sequence[Any] | None,
        metrics: Mapping[str, Any] | None,
    ) -> list[ReflectiveCase]:
        cases: list[ReflectiveCase] = []
        for step, error in _calibration_points(calibration_errors):
            if error <= self.brier_error_threshold:
                continue
            cases.append(
                ReflectiveCase(
                    case_id=_case_id("calibration", step, error),
                    target_slot="likelihood_modulator.py",
                    category="calibration_error",
                    summary=(
                        f"Belief calibration error {error:.3f} exceeded "
                        f"{self.brier_error_threshold:.2f} at step {step}."
                    ),
                    step=step,
                    severity=_clamp(error),
                    metrics={"calibration_error": error},
                    metadata={},
                )
            )
        if metrics:
            brier = metrics.get("brier_score", metrics.get("posterior_brier"))
            if isinstance(brier, (int, float)) and float(brier) > self.brier_error_threshold:
                cases.append(
                    ReflectiveCase(
                        case_id=_case_id("metrics-brier", brier),
                        target_slot="likelihood_modulator.py",
                        category="calibration_error",
                        summary=(
                            f"Aggregate posterior Brier error was {float(brier):.3f}; "
                            "recalibrate likelihood modulation sharpness and noise blending."
                        ),
                        step=0,
                        severity=_clamp(float(brier)),
                        metrics={"brier_score": float(brier)},
                    )
                )
            for key, value in metrics.items():
                lowered = str(key).casefold()
                if "identification" in lowered and "accuracy" in lowered:
                    if isinstance(value, (int, float)) and float(value) < 0.5:
                        cases.append(
                            ReflectiveCase(
                                case_id=_case_id("terminal-identification", value),
                                target_slot="likelihood_modulator.py",
                                category="terminal_identification_miss",
                                summary=(
                                    "Terminal identification accuracy "
                                    f"{float(value):.3f} on public evidence was below 0.5."
                                ),
                                step=0,
                                severity=_clamp(1.0 - float(value)),
                                metrics={str(key): float(value)},
                            )
                        )
                if not isinstance(value, (int, float)) or float(value) <= 0.0:
                    continue
                if any(token in lowered for token in ("double_fail", "tactical", "dominat")):
                    slot = "frontier_policy.py"
                    category = "tactical_blunder"
                elif "rollout" in lowered:
                    slot = "leaf_evaluator.py"
                    category = "rollout_blunder"
                elif any(token in lowered for token in ("leak", "sanitiz", "contradiction")):
                    slot = "persuasion_framer.md"
                    category = "persuasion_failure"
                elif "self_exclud" in lowered:
                    slot = "strategic_playbook.md"
                    category = "proposal_blunder"
                else:
                    continue
                cases.append(
                    ReflectiveCase(
                        case_id=_case_id("metric", key, value),
                        target_slot=slot,
                        category=category,
                        summary=f"Observed metric {key}={float(value):.3f} indicates a targetable failure.",
                        step=0,
                        severity=min(0.95, 0.4 + 0.1 * float(value)),
                        metrics={str(key): float(value)},
                    )
                )
        return cases


__all__ = [
    "CritiqueReport",
    "DEFAULT_BRIER_ERROR_THRESHOLD",
    "EpistemicCritic",
]
