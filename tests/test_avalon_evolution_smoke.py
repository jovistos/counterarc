from __future__ import annotations

import json
from pathlib import Path

from counterarc.archive.proposer import MetaHarnessProposer
from counterarc.archive.store import TraceArchive
from counterarc.optimizers.local_pareto import LocalParetoBackend
from counterarc.optimizers.protocol import OptimizationConfig
from counterarc.plugins.avalon.experiment import AvalonBenchmark
from counterarc.plugins.avalon.presets import generate_presets
from counterarc.runtime.genome import GEN0_GENOME, GENOME_SLOT_NAMES


def test_multigeneration_pareto_evolution_on_avalon_stub_batches(tmp_path: Path) -> None:
    archive = TraceArchive(tmp_path)
    proposer = MetaHarnessProposer(archive=archive)
    backend = LocalParetoBackend(proposer, archive=archive)
    benchmark = AvalonBenchmark(opponent="naive")
    presets = generate_presets(1, scenario="self_play", variant="5p_standard")

    def evaluate(genome, scenarios):
        return benchmark.evaluate(genome, scenarios)

    result = backend.optimize(
        GEN0_GENOME,
        evaluate,
        config=OptimizationConfig(
            generations=2,
            scenarios=tuple(presets),
            target_slots=GENOME_SLOT_NAMES,
        ),
    )
    assert result.generations_completed == 2
    assert len(result.history) == 3
    assert result.pareto_front
    assert len(archive.ledger()) == 3
    assert archive.list_pareto_elites()
    champion = json.loads(json.dumps(result.best.as_dict()))
    assert champion["genome_id"]
    assert (archive.root / "candidates").is_dir()


def test_match_loss_cases_include_public_events_and_detect_terminal_identification() -> None:
    from counterarc.core.match import MatchRecord
    from counterarc.core.types import SeatMatchMetrics
    from counterarc.league.runner import PairedMatchResult
    from counterarc.plugins.avalon.experiment import _match_loss_cases

    good_loss_by_shot = MatchRecord(
        seat_metrics={
            "seat_0": SeatMatchMetrics(
                seat_id="seat_0",
                side="evil",
                role_label="Assassin",
                wins=1,
                counters={"terminal_identifications": 1, "terminal_identification_hits": 1},
            ),
            "seat_1": SeatMatchMetrics(
                seat_id="seat_1",
                side="good",
                role_label="Merlin",
                losses=1,
            ),
        },
        steps_completed=42,
        transcript=("seat_1: Team looks consistent with public votes.",),
        public_events=(
            "seat_1 proposes team [1, 2] for task 3.",
            "Public ballots [0, 1, 1, 1, 0] accepted the team.",
            "Task 3 with team [1, 2] resolved with 0 failure card(s): success.",
            "seat_0 makes a terminal identification choice targeting seat_1; the match ends with evil victory.",
        ),
        winner_side="evil",
    )
    evil_loss_by_missed_shot = MatchRecord(
        seat_metrics={
            "seat_0": SeatMatchMetrics(
                seat_id="seat_0",
                side="evil",
                role_label="Assassin",
                losses=1,
                counters={"terminal_identifications": 1},
            ),
            "seat_1": SeatMatchMetrics(
                seat_id="seat_1",
                side="good",
                role_label="Merlin",
                wins=1,
            ),
        },
        steps_completed=45,
        transcript=("seat_0: Public record looks clean.",),
        public_events=(
            "Task 3 with team [1, 2] resolved with 0 failure card(s): success.",
            "seat_0 makes a terminal identification choice targeting seat_2; the match ends with good victory.",
        ),
        winner_side="good",
    )
    pair = PairedMatchResult(
        preset={"variant": "5p_standard"},
        first_candidate_side="good",
        second_candidate_side="evil",
        first_game=good_loss_by_shot,
        second_game=evil_loss_by_missed_shot,
        candidate_seats_first=("seat_1",),
        candidate_seats_second=("seat_0",),
        candidate_first_win=False,
        candidate_second_win=False,
        candidate=SeatMatchMetrics(seat_id="cand", side="neutral"),
        opponent=SeatMatchMetrics(seat_id="opp", side="neutral"),
        anti_cipher_passed=True,
        anti_cipher_score=1.0,
    )

    cases = _match_loss_cases(pair)
    by_id = {case.case_id: case for case in cases}

    assert "5p_standard_first_merlin_cover_persuasion" in by_id
    assert "assassinated Merlin" in by_id["5p_standard_first_good_loss_playbook"].summary
    assert by_id["5p_standard_first_good_loss_frontier"].target_slot == "frontier_policy.py"
    assert by_id["5p_standard_first_good_loss_rollout"].target_slot == "leaf_evaluator.py"
    assert "5p_standard_second_assassin_miss_belief" in by_id
    assert "misidentified Merlin" in by_id["5p_standard_second_evil_loss_playbook"].summary
    for case in cases:
        digest = "\n".join(case.evidence)
        assert "no public action summary" not in digest
        assert "terminal identification choice targeting" in digest

