from __future__ import annotations

from typing import Any

import pytest

from counterarc.core.channels import (
    SeatOutcome,
    StageSpec,
)
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    EpistemicSeed,
    ObservationEvent,
)
from counterarc.core.llm import LLMClient
from counterarc.core.match import drive_match
from counterarc.core.ports import TurnContext
from counterarc.core.topology import GameTopology
from counterarc.league.rotation import (
    CooperativeSeatRotationDesign,
    FactionSwapDesign,
    FocalFactionRotationDesign,
    auto_rotation_design,
    candidate_faction,
    candidate_seats,
)
from counterarc.league.runner import (
    DuplicateMatchRunner,
    EvaluationSummary,
)
from counterarc.plugins.decrypto.env import DecryptoEnvPlugin
from counterarc.plugins.welfare_diplomacy.env import WelfareDiplomacyEnvPlugin
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.schema import GEN0_GENOME
from counterarc.suite.registry import PluginRegistry


def test_rotation_designs_are_topology_dispatched() -> None:
    two = GameTopology(
        payoff_kind="team_zero_sum",
        factions=("alpha", "beta"),
        seat_factions={"s0": "alpha", "s1": "beta"},
    )
    three = GameTopology(
        payoff_kind="general_sum",
        factions=("A", "B", "C"),
        seat_factions={"s1": "A", "s2": "B", "s3": "C"},
    )
    assert isinstance(auto_rotation_design(two), FactionSwapDesign)
    assert isinstance(auto_rotation_design(three), FocalFactionRotationDesign)
    swap = auto_rotation_design(two).rotations(
        two, candidate_policy_id="cand", opponent_policy_id="opp"
    )
    focal = auto_rotation_design(three).rotations(
        three, candidate_policy_id="cand", opponent_policy_id="opp"
    )
    assert len(swap) == 2
    assert {candidate_faction(rotation) for rotation in swap} == {"alpha", "beta"}
    assert len(focal) == 3
    assert {candidate_faction(rotation) for rotation in focal} == {"A", "B", "C"}
    for rotation in focal:
        assert len(candidate_seats(rotation)) == 1
    with pytest.raises(ValueError):
        FactionSwapDesign().rotations(
            three, candidate_policy_id="cand", opponent_policy_id="opp"
        )
    with pytest.raises(ValueError):
        FocalFactionRotationDesign().rotations(
            GameTopology(
                payoff_kind="zero_sum",
                factions=("only",),
                seat_factions={"s0": "only"},
            ),
            candidate_policy_id="cand",
            opponent_policy_id="opp",
        )

def test_decrypto_legal_actions_is_pure() -> None:
    package = PluginRegistry().get("decrypto")
    preset = package.default_presets(1, 0)[0]
    env = package.env_factory(preset, 0)
    assert isinstance(env, DecryptoEnvPlugin)
    # Advance hint transmission to enter simultaneous code_guess stage.
    agents = {
        seat: CounterArcAgent(seat, genome=GEN0_GENOME, seat_ids=env.participants())
        for seat in env.participants()
    }
    for seat in env.participants():
        agents[seat].initialize_epistemics(env.epistemic_seed(seat))
    for seat in env.participants():
        visible = [e for e in env.initial_observations() if e.scope == "public" or seat in e.group_members or seat in e.chain]
        if visible:
            agents[seat].observe(visible)
    hint_stage = env.current_stage()
    assert hint_stage is not None
    legal = env.legal_actions("encoder", hint_stage, belief_view=agents["encoder"].belief_view())

    dec = agents["encoder"].decide(
        hint_stage,
        legal,
        context=TurnContext(step=hint_stage.step, participants=env.participants()),
    )
    env.apply((dec,))
    guess_stage = env.current_stage()
    assert guess_stage is not None and guess_stage.kind == "simultaneous"
    before = dict(env._last_round_posteriors)
    _ = env.legal_actions("decoder", guess_stage, belief_view=agents["decoder"].belief_view())
    _ = env.legal_actions("interceptor", guess_stage, belief_view=agents["interceptor"].belief_view())
    assert env._last_round_posteriors == before

def test_drive_match_stage_limit_returns_clean_outcome() -> None:
    package = PluginRegistry().get("avalon")
    preset = package.default_presets(1, 0)[0]
    env = package.env_factory(preset, 0)
    agents = {
        seat: CounterArcAgent(seat, genome=GEN0_GENOME, seat_ids=env.participants())
        for seat in env.participants()
    }
    record = drive_match(env, agents, max_stages=1)
    assert record.termination_reason == "stage_limit"
    assert record.stage_count == 1

@pytest.mark.parametrize("env_name", ["avalon", "decrypto", "leduc", "welfare_diplomacy"])
def test_parallel_simultaneous_decide_matches_serial_all_plugins(env_name: str) -> None:
    package = PluginRegistry().get(env_name)
    presets = package.default_presets(1, 0)

    def run_once(max_parallel_actors: int) -> dict[str, object]:
        env = package.env_factory(presets[0], 7)
        agents = {
            seat: CounterArcAgent(
                seat,
                genome=GEN0_GENOME,
                client=LLMClient(provider="stub"),
                seat_ids=env.participants(),
            )
            for seat in env.participants()
        }
        rec = drive_match(env, agents, max_parallel_actors=max_parallel_actors)
        slot_errs = {
            s: a.telemetry().slot_errors
            for s, a in agents.items()
            if a.telemetry().slot_errors
        }
        assert not slot_errs, f"slot_errors under max_parallel_actors={max_parallel_actors}: {slot_errs}"
        return {
            "outcomes": {
                seat: (round(o.raw_utility, 8), round(o.normalized_utility, 8), o.wins, o.losses)
                for seat, o in rec.seat_outcomes.items()
            },
            "transcript": rec.transcript,
            "steps": rec.steps_completed,
            "stages": rec.stage_count,
            "reason": rec.termination_reason,
        }

    serial = run_once(1)
    parallel = run_once(4)
    assert parallel == serial

def test_profile_table_design_assigns_distinct_n_policy_profiles() -> None:
    from counterarc.core.topology import GameTopology
    from counterarc.league.rotation import ProfileTableDesign, candidate_seats

    topology = GameTopology(
        payoff_kind="general_sum",
        factions=("A", "B", "C"),
        seat_factions={"s0": "A", "s1": "B", "s2": "C"},
    )
    design = ProfileTableDesign(
        [
            {"s0": "pivot", "s1": "opp_a", "s2": "opp_b"},
            {"A": "opp_c", "B": "pivot", "C": "opp_d"},
        ]
    )
    rotations = design.rotations(
        topology,
        candidate_policy_id="pivot",
        opponent_policy_id="unused",
    )
    assert len(rotations) == 2
    assert [assignment.policy_id for assignment in rotations[0]] == [
        "pivot",
        "opp_a",
        "opp_b",
    ]
    assert candidate_seats(rotations[1]) == ("s1",)
    assert [assignment.policy_id for assignment in rotations[1]] == [
        "opp_c",
        "pivot",
        "opp_d",
    ]

def test_crn_preserves_preset_seed_across_rotations() -> None:
    dec0 = DecryptoEnvPlugin({"variant": "standard_8t", "seed": 42}, seed=100)
    dec1 = DecryptoEnvPlugin({"variant": "standard_8t", "seed": 42}, seed=8019)
    assert dec0.seed == dec1.seed == 42
    assert dec0.env.current_code is not None
    assert dec1.env.current_code is not None
    assert list(dec0.env.current_code) == list(dec1.env.current_code)

    wd0 = WelfareDiplomacyEnvPlugin({"map_name": "triad_3p", "seed": 77}, seed=100)
    wd1 = WelfareDiplomacyEnvPlugin({"map_name": "triad_3p", "seed": 77}, seed=8019)
    assert wd0.seed == wd1.seed == 77

def test_cooperative_seat_rotation_and_self_play_fallback() -> None:
    coop_3 = GameTopology(
        payoff_kind="cooperative",
        factions=("team",),
        seat_factions={"p0": "team", "p1": "team", "p2": "team"},
    )
    design = auto_rotation_design(coop_3)
    assert isinstance(design, CooperativeSeatRotationDesign)

    # Distinct candidate vs opponent -> 3 rotations, each 1 candidate + 2 opponents.
    rots = design.rotations(
        coop_3, candidate_policy_id="cand", opponent_policy_id="opp"
    )
    assert len(rots) == 3
    for idx, rot in enumerate(rots):
        cands = [a.seat_id for a in rot if a.owner == "candidate"]
        opps = [a.seat_id for a in rot if a.owner == "opponent"]
        assert cands == [f"p{idx}"]
        assert len(opps) == 2

    # Same policy -> falls back to single homogeneous self-play rotation.
    sp_rots = design.rotations(
        coop_3, candidate_policy_id="same", opponent_policy_id="same"
    )
    assert len(sp_rots) == 1
    assert all(a.owner == "candidate" for a in sp_rots[0])

    # Single-seat game -> CooperativeSeatRotationDesign falls back to homogeneous self-play.
    solo = GameTopology(
        payoff_kind="cooperative",
        factions=("solo",),
        seat_factions={"p0": "solo"},
    )
    solo_rots = auto_rotation_design(solo).rotations(
        solo, candidate_policy_id="cand", opponent_policy_id="opp"
    )
    assert len(solo_rots) == 1
    assert len(solo_rots[0]) == 1
    assert solo_rots[0][0].owner == "candidate"

def test_duplicate_match_runner_self_play_records_neutral_delta() -> None:
    class _SoloEnv:
        name = "solo"

        def reset(self, *, seed: int | None = None) -> None:
            _ = seed

        def topology(self) -> GameTopology:
            return GameTopology(
                payoff_kind="cooperative",
                factions=("solo",),
                seat_factions={"p0": "solo"},
            )

        def participants(self) -> tuple[str, ...]:
            return ("p0",)

        def epistemic_seed(self, seat_id: str) -> EpistemicSeed:
            _ = seat_id
            return EpistemicSeed()

        def initial_observations(self) -> tuple[ObservationEvent, ...]:
            return ()

        def current_stage(self) -> StageSpec | None:
            return None

        def legal_actions(
            self, actor_id: str, stage: StageSpec, *, belief_view: Any = None
        ) -> tuple[ActionCandidate, ...]:
            _ = (actor_id, stage, belief_view)
            return ()

        def sanitizer_for(self, actor_id: str, stage: StageSpec) -> None:
            _ = (actor_id, stage)
            return None

        def communication_goals(
            self, actor_id: str, stage: StageSpec, *, belief_view: Any = None
        ) -> tuple[Any, ...]:
            _ = (actor_id, stage, belief_view)
            return ()

        def advance_chance(self, stage: StageSpec) -> tuple[ObservationEvent, ...]:
            _ = stage
            return ()

        def apply(self, decisions: Any) -> tuple[ObservationEvent, ...]:
            _ = decisions
            return ()

        def is_terminal(self) -> bool:
            return True

        def ground_truth_labels(self) -> dict[str, str]:
            return {}

        def seat_outcomes(self) -> dict[str, SeatOutcome]:
            return {
                "p0": SeatOutcome(
                    seat_id="p0",
                    faction_id="solo",
                    raw_utility=1.0,
                    normalized_utility=1.0,
                    wins=1,
                )
            }

    class _NoopAgent:
        def __init__(self, seat_id: str) -> None:
            self.participant_id = seat_id

        def initialize_epistemics(self, seed: Any) -> None:
            _ = seed

        def observe(self, events: Any) -> None:
            _ = events

        def belief_view(self) -> None:
            return None

        def decide(self, stage: Any, legal_actions: Any, *, context: Any) -> Any:
            raise AssertionError("terminal env should not call decide")

        def finish_match(self, outcome: Any) -> None:
            _ = outcome

        def exported_world(self) -> None:
            return None

        def cognitive_trace(self) -> None:
            return None

        def telemetry(self) -> None:
            return None

    runner = DuplicateMatchRunner(
        env_factory=lambda preset, seed: _SoloEnv(),
        participant_builder=lambda env, assignment, seed: _NoopAgent(
            assignment.seat_id
        ),
    )
    deal = runner.run_deal(
        {},
        deal_id="deal_0",
        deal_index=0,
        candidate_policy_id="cand",
        opponent_policy_id="cand",
    )
    assert len(deal.rotations) == 1
    rot = deal.rotations[0]
    assert rot.opponent_seats == ()
    assert rot.candidate_win is False
    assert rot.opponent_win is False
    assert deal.utility_delta == 0.0

def test_evaluation_summary_cost_metrics() -> None:
    base = EvaluationSummary.from_deals(())
    updated = base.with_cost_metrics(tokens_per_deal=500.0, wall_time_s_per_deal=1.25)
    assert updated.tokens_per_deal == pytest.approx(500.0)
    assert updated.wall_time_s_per_deal == pytest.approx(1.25)
    assert updated.efficiency_neg_log_tokens < 0.0
    as_d = updated.model_dump(mode="json")
    assert "tokens_per_deal" in as_d
    assert "wall_time_s_per_deal" in as_d
    assert "efficiency_neg_log_tokens" in as_d
