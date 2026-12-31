"""Thread-safe Meta-Harness filesystem archive with public CanonArc exports.

Each evaluated candidate receives an immutable directory containing its exact
genome snapshot, strictly seat-scoped metrics, reflective post-mortems, and
selected SQLite world snapshots exported via public ``Timeline.export_snapshot``.
An ``RLock``-synchronized in-memory index backs ``O(1)`` ledger, candidate, and
canonical hash lookups, and ``list_pareto_elites`` enforces Deb's feasibility
rules via :func:`counterarc.core.pareto.pareto_front`.
"""

from __future__ import annotations

import difflib
import json
import re
import shutil
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from canonarc import World
from pydantic import BaseModel, ConfigDict, Field

from counterarc.core.genome import HarnessGenome, ReflectiveCase
from counterarc.core.pareto import pareto_front
from counterarc.critic.postmortem import CritiqueReport

_SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return sorted(str(item) for item in value)
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return str(value)


def _to_json_ready(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(key): _to_json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_to_json_ready(item) for item in value]
    return str(value)


def _safe_id(value: str) -> str:
    clean = str(value)
    if not clean or not _SAFE_ID.match(clean) or clean in {".", ".."}:
        raise ValueError(f"unsafe archive identifier: {value!r}")
    return clean


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            _to_json_ready(payload),
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
            default=_json_default,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


class CandidateArchiveRef(BaseModel):
    """Immutable reference to one archived candidate directory."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: str
    generation: int
    index: int
    directory: Path
    genome_id: str
    genome_hash: str
    objectives: dict[str, float] = Field(default_factory=dict)

    @property
    def genome_dir(self) -> Path:
        return self.directory / "genome"


def _row_feasibility(row: Mapping[str, Any]) -> tuple[bool, float]:
    meta = row.get("metadata")
    if not isinstance(meta, Mapping):
        return True, 0.0
    feasible = bool(meta.get("feasible", True))
    feas_dict = meta.get("feasibility")
    violation = (
        float(feas_dict.get("total_violation", 0.0))
        if isinstance(feas_dict, Mapping)
        else (0.0 if feasible else 1.0)
    )
    return feasible, violation


class TraceArchive:
    """Append-only, thread-safe Meta-Harness candidate archive."""

    def __init__(self, root: str | Path, *, run_id: str | None = None) -> None:
        base = Path(root)
        self.root = (
            base / _safe_id(run_id) / "archive" if run_id is not None else base
        )
        self.run_id = run_id
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "candidates").mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.root / "ledger.jsonl"
        self.metagame_path = self.root / "metagame_state.json"
        self.rejected_path = self.root / "rejected_diffs.jsonl"
        if not self.ledger_path.exists():
            self.ledger_path.touch()
        self._lock = threading.RLock()
        self._ledger_rows: list[dict[str, Any]] = []
        self._records_by_id: dict[str, dict[str, Any]] = {}
        self._records_by_genome_id: dict[str, dict[str, Any]] = {}
        self._records_by_hash: dict[str, dict[str, Any]] = {}
        self._rejected_cache: set[str] = set()
        self._load_indexes()

    def _load_indexes(self) -> None:
        with self._lock:
            self._ledger_rows.clear()
            self._records_by_id.clear()
            self._records_by_genome_id.clear()
            self._records_by_hash.clear()
            if self.ledger_path.exists():
                for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    payload = json.loads(line)
                    if isinstance(payload, dict):
                        self._index_row(payload)
            self._rejected_cache.clear()
            if self.rejected_path.exists():
                for line in self.rejected_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        payload = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(payload, dict) and payload.get("signature"):
                        self._rejected_cache.add(str(payload["signature"]))

    def _index_row(self, row: dict[str, Any]) -> None:
        self._ledger_rows.append(row)
        cid = str(row.get("candidate_id", ""))
        if cid:
            self._records_by_id[cid] = row
        gid = str(row.get("genome_id", ""))
        if gid:
            self._records_by_genome_id[gid] = row
        ghash = str(row.get("genome_hash", ""))
        if ghash:
            self._records_by_hash[ghash] = row

    # -- Run layout helpers --------------------------------------------
    @classmethod
    def for_run(cls, run_dir: str | Path) -> TraceArchive:
        return cls(Path(run_dir) / "archive")

    @classmethod
    def create_run(
        cls,
        base_runs_dir: str | Path,
        run_id: str,
        *,
        slug: str | None = None,
    ) -> TraceArchive:
        safe_run = _safe_id(run_id)
        name = f"{safe_run}_{_safe_id(slug)}" if slug else safe_run
        return cls(Path(base_runs_dir) / "runs" / name / "archive")

    def ensure_candidate_id(
        self, generation: int, index: int, *, candidate_id: str | None = None
    ) -> str:
        return (
            _safe_id(candidate_id)
            if candidate_id
            else f"gen_{int(generation):04d}_cand_{int(index):03d}"
        )

    def candidate_dir(self, candidate_id: str) -> Path:
        return self.root / "candidates" / _safe_id(candidate_id)

    # -- Candidate writes ----------------------------------------------
    def write_candidate(
        self,
        genome: HarnessGenome,
        *,
        generation: int = 0,
        index: int = 0,
        candidate_id: str | None = None,
        objectives: Mapping[str, float] | None = None,
        primary_score: float | None = None,
        metrics_by_faction: Mapping[str, Any] | None = None,
        postmortems: str | CritiqueReport | Sequence[ReflectiveCase] | None = None,
        worlds: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        overwrite: bool = False,
    ) -> CandidateArchiveRef:
        with self._lock:
            clean_id = self.ensure_candidate_id(
                generation, index, candidate_id=candidate_id
            )
            directory = self.candidate_dir(clean_id)
            if directory.exists():
                if not overwrite:
                    raise FileExistsError(
                        f"candidate archive already exists: {directory}"
                    )
                shutil.rmtree(directory)
            (directory / "genome").mkdir(parents=True, exist_ok=False)
            for slot, text in sorted(genome.slots.items()):
                safe_name = Path(str(slot)).name
                if not safe_name or safe_name != str(slot):
                    raise ValueError(f"unsafe genome slot name: {slot!r}")
                (directory / "genome" / safe_name).write_text(
                    str(text), encoding="utf-8"
                )
            _write_json(
                directory / "genome.json",
                {
                    "genome_id": genome.genome_id,
                    "generation": int(generation),
                    "parent_ids": list(genome.parent_ids),
                    "content_hash": genome.genome_hash,
                    "slots": sorted(genome.slots),
                },
            )
            _write_json(
                directory / "metrics_by_faction.json",
                _to_json_ready(metrics_by_faction or {}),
            )
            text, case_payloads = self._serialise_postmortems(postmortems)
            _write_text(directory / "epistemic_postmortems.md", text)
            _write_json(directory / "epistemic_postmortems.json", case_payloads)
            if worlds:
                worlds_dir = directory / "worlds"
                worlds_dir.mkdir(parents=True, exist_ok=True)
                for name, source in worlds.items():
                    self._export_world(worlds_dir, str(name), source)
            clean_objectives = {
                str(key): float(value) for key, value in dict(objectives or {}).items()
            }
            record = {
                "candidate_id": clean_id,
                "genome_id": genome.genome_id,
                "generation": int(generation),
                "index": int(index),
                "genome_hash": genome.genome_hash,
                "parent_ids": list(genome.parent_ids),
                "objectives": clean_objectives,
                "primary_score": (
                    float(primary_score)
                    if primary_score is not None
                    else (
                        sum(clean_objectives.values()) / max(1, len(clean_objectives))
                    )
                ),
                "directory": str(directory),
                "archive_ref": str(directory),
                "recorded_at": datetime.now(UTC).isoformat(),
                "metadata": _to_json_ready(metadata or {}),
            }
            with self.ledger_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
                )
            self._index_row(record)
            return CandidateArchiveRef(
                candidate_id=clean_id,
                generation=int(generation),
                index=int(index),
                directory=directory,
                genome_id=genome.genome_id,
                genome_hash=genome.genome_hash,
                objectives=clean_objectives,
            )

    def _export_world(self, worlds_dir: Path, name: str, source: Any) -> None:
        """Exports a world snapshot via public ``Timeline.export_snapshot``."""
        filename = Path(name).name
        if not filename.endswith(".sqlite"):
            filename += ".sqlite"
        target = worlds_dir / filename
        if isinstance(source, (str, Path)):
            shutil.copyfile(Path(source), target)
            return
        if isinstance(source, (bytes, bytearray)):
            target.write_bytes(bytes(source))
            return
        timeline_id = "main"
        world = source
        if isinstance(source, tuple) and len(source) == 2:
            world, raw_tid = source
            timeline_id = str(raw_tid or "main")
        if isinstance(world, World):
            timeline = world.timeline(timeline_id)
            at_step = int(timeline.info().head_step)
            timeline.export_snapshot(target, at_step=at_step)
            return
        raise TypeError(
            "worlds values must be .sqlite paths, bytes, canonarc Worlds, or "
            "(World, timeline_id) pairs"
        )

    def _serialise_postmortems(
        self,
        postmortems: str | CritiqueReport | Sequence[ReflectiveCase] | None,
    ) -> tuple[str, list[dict[str, Any]]]:
        if postmortems is None:
            return "# Epistemic post-mortems\n\nNo post-mortems recorded.\n", []
        if isinstance(postmortems, str):
            return postmortems, []
        if isinstance(postmortems, CritiqueReport):
            return postmortems.render_markdown(), [
                case.model_dump(mode="json") for case in postmortems.cases
            ]
        cases = tuple(postmortems)
        if cases and isinstance(cases[0], ReflectiveCase):
            report = CritiqueReport(cases=cases)
            return report.render_markdown(), [
                case.model_dump(mode="json") for case in cases
            ]
        payload = [_to_json_ready(case) for case in cases]
        return "# Epistemic post-mortems\n\n" + json.dumps(payload, indent=2) + "\n", payload

    # -- O(1) indexed ledger reads -------------------------------------
    def ledger(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(row) for row in self._ledger_rows]

    def seen_hashes(self) -> set[str]:
        """Returns the set of canonical genome hashes recorded in this archive."""
        with self._lock:
            return set(self._records_by_hash)

    def candidate_record(self, candidate_id: str) -> dict[str, Any]:
        clean = _safe_id(candidate_id)
        with self._lock:
            row = self._records_by_id.get(clean)
            if row is not None:
                return dict(row)
        raise KeyError(f"unknown candidate {candidate_id!r}")

    def find_candidate_for_genome(self, genome_id: str) -> str | None:
        with self._lock:
            row = self._records_by_genome_id.get(str(genome_id))
            if row is not None:
                return str(row.get("candidate_id"))
        return None

    def list_candidates(self) -> list[dict[str, Any]]:
        return self.ledger()

    def list_pareto_elites(
        self,
        *,
        objectives: Sequence[str] | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Returns Deb-feasible Pareto-elite rows via ``core.pareto.pareto_front``."""
        rows = self.ledger()
        if not rows:
            return []
        keys = (
            tuple(objectives)
            if objectives is not None
            else tuple(
                sorted(
                    {key for row in rows for key in dict(row.get("objectives") or {})}
                )
            )
        )
        if not keys:
            keys = ("primary_score",)

        def _vec(row: dict[str, Any]) -> tuple[float, ...]:
            raw = dict(row.get("objectives") or {})
            return tuple(
                float(raw[key])
                if key in raw
                else (
                    float(row.get("primary_score", float("-inf")))
                    if key == "primary_score"
                    else float("-inf")
                )
                for key in keys
            )

        def _tie_break(row: dict[str, Any]) -> tuple[float, str]:
            vec = _vec(row)
            return (
                -sum(v for v in vec if v > float("-inf")),
                str(row.get("candidate_id", "")),
            )

        elites = pareto_front(
            rows,
            objectives_fn=_vec,
            feasibility_fn=_row_feasibility,
            tie_break_fn=_tie_break,
        )
        return list(elites[: int(limit)])

    # -- Genome inspection ---------------------------------------------
    def load_genome(self, candidate_id: str) -> HarnessGenome:
        directory = self.candidate_dir(candidate_id)
        genome_dir = directory / "genome"
        if not genome_dir.is_dir():
            raise FileNotFoundError(
                f"candidate {candidate_id!r} has no genome snapshot"
            )
        slots = {
            path.name: path.read_text(encoding="utf-8")
            for path in sorted(genome_dir.iterdir())
            if path.is_file()
        }
        record = self.candidate_record(candidate_id)
        return HarnessGenome(
            genome_id=str(record.get("genome_id", candidate_id)),
            generation=int(record.get("generation", 0)),
            parent_ids=tuple(str(item) for item in record.get("parent_ids", ())),
            slots=slots,
        )

    def diff_genomes(self, candidate_a: str, candidate_b: str) -> dict[str, str]:
        left = self.load_genome(candidate_a)
        right = self.load_genome(candidate_b)
        slots = sorted(set(left.slots) | set(right.slots))
        diffs: dict[str, str] = {}
        for slot in slots:
            before = left.slots.get(slot, "")
            after = right.slots.get(slot, "")
            if before == after:
                continue
            diffs[slot] = "".join(
                difflib.unified_diff(
                    before.splitlines(keepends=True),
                    after.splitlines(keepends=True),
                    fromfile=f"{candidate_a}/{slot}",
                    tofile=f"{candidate_b}/{slot}",
                )
            )
        return diffs

    def read_failure_turning_points(
        self, candidate_id: str, *, limit: int = 20
    ) -> tuple[dict[str, Any], ...]:
        path = self.candidate_dir(candidate_id) / "epistemic_postmortems.json"
        if not path.is_file():
            return ()
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return ()
        return tuple(
            dict(item)
            for item in raw[: max(0, int(limit))]
            if isinstance(item, Mapping)
        )

    def read_postmortem_text(self, candidate_id: str) -> str:
        path = self.candidate_dir(candidate_id) / "epistemic_postmortems.md"
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    def inspect_turning_point_step(
        self, candidate_id: str, step: int
    ) -> tuple[dict[str, Any], ...]:
        return tuple(
            case
            for case in self.read_failure_turning_points(candidate_id, limit=10_000)
            if int(case.get("step", 0)) == int(step)
        )

    # -- Metagame state ------------------------------------------------
    def write_metagame_state(self, league: Any) -> Path:
        with self._lock:
            _write_json(self.metagame_path, league.to_dict())
            return self.metagame_path

    def read_metagame_state(self) -> dict[str, Any]:
        with self._lock:
            if not self.metagame_path.is_file():
                return {}
            payload = json.loads(self.metagame_path.read_text(encoding="utf-8"))
            return payload if isinstance(payload, dict) else {}

    # -- Rung-0 payload bank -------------------------------------------
    def write_payload_bank(
        self, payloads_by_slot: Mapping[str, Sequence[Mapping[str, Any]]]
    ) -> Path:
        with self._lock:
            path = self.root / "payload_bank.json"
            serializable = {
                str(slot): [dict(item) for item in items]
                for slot, items in payloads_by_slot.items()
            }
            _write_json(path, serializable)
            return path

    def read_payload_bank(self) -> dict[str, list[dict[str, Any]]]:
        with self._lock:
            path = self.root / "payload_bank.json"
            if not path.is_file():
                return {}
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return {}
            return {
                str(slot): [dict(item) for item in items if isinstance(item, Mapping)]
                for slot, items in raw.items()
                if isinstance(items, list)
            }

    # -- Rejected-diff memory ------------------------------------------
    def record_rejected_diff(
        self, signature: str, *, metadata: Mapping[str, Any] | None = None
    ) -> None:
        with self._lock:
            clean = str(signature)
            self._rejected_cache.add(clean)
            with self.rejected_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "signature": clean,
                            "metadata": _to_json_ready(metadata or {}),
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    + "\n"
                )

    def rejected_signatures(self) -> set[str]:
        with self._lock:
            return set(self._rejected_cache)


__all__ = [
    "CandidateArchiveRef",
    "TraceArchive",
]
