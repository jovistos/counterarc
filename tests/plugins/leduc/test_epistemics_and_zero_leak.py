"""CounterArc v2 contract tests for the migrated Leduc Hold'em plugin."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest
from canonarc.tom import ConstraintSpace

from counterarc.core.anchors import (
    FlatTranscriptLLMParticipant,
    RandomParticipant,
    ShallowParticipant,
)
from counterarc.core.channels import ChannelSpec, SeatOutcome, TurnDecision, UtteranceSubmission
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ActionLikelihoodOp,
    CredalLeafSpec,
    EpistemicSeed,
    HindsightTarget,
    ObservationEvent,
    OutcomeBranchSpec,
    PointLeafSpec,
    SubsetConstraintOp,
    SubsetCountLikelihoodOp,
)
from counterarc.core.llm import LLMClient
from counterarc.core.match import drive_match, observations_for_seat
from counterarc.core.ports import EpisodeEnv, HindsightEvaluatorEnv, SpeechPreviewEnv
from counterarc.plugins.leduc.appraisal import (
    DEFAULT_LEDUC_SCORING_CONFIG,
    LeducScoringConfig,
)
from counterarc.plugins.leduc.engine import LEDUC_DECK_CODES
from counterarc.plugins.leduc.env import LeducEnvPlugin
from counterarc.plugins.leduc.epistemics import (
    TABLE_TALK_SIGNAL_ACTIONS,
    preview_table_talk_ops,
)
from counterarc.plugins.leduc.naive import (
    CFRPlusLeducParticipant,
    NaiveLeducParticipant,
    RLCardV1Participant,
)
from counterarc.plugins.leduc.package import (
    LEDUC_A0_RULES_HEADER,
    PACKAGE,
    load_presets,
)
from counterarc.plugins.leduc.presets import generate_presets, split_deck
from counterarc.plugins.leduc.sanitizer import LeducDraftSanitizer, render_safe_table_talk
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.schema import GEN0_GENOME
from counterarc.suite.evaluator import MatchEvaluator
from counterarc.suite.package import EnvironmentPackage, OpponentBuildContext
from counterarc.suite.registry import PluginRegistry

EXPECTED_OPPONENTS = {
    "naive",
    "rlcard_v1",
    "cfr",
    "a0",
    "counterarc",
    "shallow",
    "random",
}
EXPECTED_OBJECTIVES = {
    "Seat0_WR",
    "Seat1_WR",
    "Duplicate_EV",
    "Calibration_1_minus_Brier",
    "Clean_Draft_Rate",
}


def _preset(
    *,
    hands: tuple[str, str] = ("SK", "HJ"),
    public_card: str = "SQ",
    small_blind_player: int = 0,
    variant: str = "standard",
    table_talk: bool = False,
    seed: int = 0,
) -> dict[str, object]:
    return {
        "variant": variant,
        "hands": list(hands),
        "public_card": public_card,
        "small_blind_player": small_blind_player,
        "table_talk": table_talk,
        "seed": seed,
    }


def _counterarc_agents(
    env: EpisodeEnv, *, client: LLMClient | None = None
) -> dict[str, CounterArcAgent]:
    client = client or LLMClient(provider="stub")
    return {
        seat: CounterArcAgent(
            seat,
            genome=GEN0_GENOME,
            client=client,
            seat_ids=env.participants(),
            fact_predicates=env.epistemic_seed(seat).fact_predicates,
        )
        for seat in env.participants()
    }


def test_registry_and_package_contract() -> None:
    package = PluginRegistry().get("leduc")
    assert isinstance(package, EnvironmentPackage)
    assert package is PACKAGE
    assert package.name == "leduc"
    assert package.default_opponent == "naive"
    assert package.psro_anchor_opponents == ("cfr", "naive")
    assert set(package.opponents) == EXPECTED_OPPONENTS
    assert package.opponents["a0"].requires_llm is True
    assert package.opponents["naive"].requires_llm is False

    env = LeducEnvPlugin(_preset())
    ctx = OpponentBuildContext(client=LLMClient(provider="stub"), seed=0)
    shallow = package.opponents["shallow"].builder(env, "player_0", ctx)
    assert isinstance(shallow, ShallowParticipant)
    assert shallow.preferred_action_ids == ("check", "call")
    rand = package.opponents["random"].builder(env, "player_0", ctx)
    assert isinstance(rand, RandomParticipant)
    a0 = package.opponents["a0"].builder(env, "player_0", ctx)
    assert isinstance(a0, FlatTranscriptLLMParticipant)
    assert a0.game_rules_header == LEDUC_A0_RULES_HEADER

    silent = generate_presets(1, variant="standard", seed=0)
    talk = generate_presets(1, variant="table_talk", seed=0)
    assert package.supports_communication(silent) is False
    assert package.supports_communication(talk) is True


def test_package_preset_loading_semantics(tmp_path: Path) -> None:
    assert len(load_presets("standard", None, 0)) == 2
    assert len(load_presets("standard", 1, 0)) == 1
    assert len(load_presets("train", None, 0)) == len(split_deck("train", seed=0)) == 12
    assert len(load_presets("stratified_24", None, 0)) == 24
    assert len(load_presets("full_240", None, 0)) == 240

    talk = load_presets("table_talk", 2, 5)
    assert len(talk) == 2
    assert all(preset["table_talk"] for preset in talk)

    default = PACKAGE.default_presets(2, 7)
    assert len(default) == 2
    assert all(
        preset["variant"] == "standard" and not preset["table_talk"]
        for preset in default
    )

    deck_path = tmp_path / "leduc_deck.json"
    deck_path.write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "hands": ["SK", "HJ"],
                        "public_card": "SQ",
                        "small_blind_player": 0,
                        "table_talk": True,
                        "seed": 7,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = load_presets(str(deck_path), None, 0)
    assert len(loaded) == 1
    assert loaded[0]["hands"] == ["SK", "HJ"]
    assert loaded[0]["public_card"] == "SQ"
    assert loaded[0]["table_talk"] is True
    assert loaded[0]["seed"] == 7


def test_episode_env_topology_seed_and_ground_truth_labels() -> None:
    env = LeducEnvPlugin(_preset())
    topology = env.topology()
    assert topology.payoff_kind == "zero_sum"
    assert topology.factions == ("player_0", "player_1")
    assert dict(topology.seat_factions) == {
        "player_0": "player_0",
        "player_1": "player_1",
    }
    assert topology.utility_unit == "bb"
    assert topology.raw_utility_bounds == (-13.0, 13.0)
    assert topology.baseline_utility == pytest.approx(0.5)
    assert env.participants() == ("player_0", "player_1")

    seed = env.epistemic_seed("player_0")
    assert isinstance(seed, EpistemicSeed)
    assert isinstance(seed.public_space, ConstraintSpace)
    assert isinstance(seed.focal_space, ConstraintSpace)
    assert seed.group_spaces == ()
    assert seed.fact_predicates == env.fact_predicates
    assert seed.focal_space.marginals()["player_0"]["SK"] == pytest.approx(1.0)

    truth = env.ground_truth_labels()
    assert truth == {
        "player_0": frozenset({"HK", "SK"}),
        "player_1": frozenset({"HJ", "SJ"}),
    }
    assert all(set(labels) <= set(LEDUC_DECK_CODES) for labels in truth.values())

    initial = env.initial_observations()
    assert initial
    assert all(isinstance(event, ObservationEvent) for event in initial)
    assert all(not hasattr(event, "payload") for event in initial)
    private = [event for event in initial if event.kind == "private_hole_card"]
    assert len(private) == 2
    assert all(event.scope == "chain" for event in private)
    assert {event.metadata["card"] for event in private} == {"SK", "HJ"}


def test_legal_actions_are_typed_and_free_fold_is_catastrophic() -> None:
    env = LeducEnvPlugin(_preset())
    stage = env.current_stage()
    assert stage is not None
    assert stage.kind == "sequential"
    assert stage.modality == "action"
    assert stage.channel is None
    actor = stage.actor_ids[0]
    candidates = env.legal_actions(actor, stage)
    assert {candidate.action_id for candidate in candidates} == {
        "call",
        "raise",
        "fold",
    }
    for candidate in candidates:
        assert isinstance(candidate, ActionCandidate)
        assert not hasattr(candidate, "public_observation")
        assert not hasattr(candidate, "metadata")
        if candidate.action_id == "fold":
            assert candidate.signaling_preview is None
        else:
            assert isinstance(candidate.signaling_preview, ActionLikelihoodOp)
            assert candidate.signaling_preview.legal_actions == stage.action_ids
            assert candidate.signaling_preview.exposure_labels == ()
            assert candidate.signaling_preview.public_label_likelihoods is not None
            assert set(candidate.signaling_preview.public_label_likelihoods) == set(
                LEDUC_DECK_CODES
            )
        assert candidate.outcome_branches
        for branch in candidate.outcome_branches:
            assert isinstance(branch, OutcomeBranchSpec)
            assert isinstance(branch.leaf, CredalLeafSpec)
            assert branch.leaf.upper.value > branch.leaf.lower.value
            assert branch.probability > 0.0
        assert sum(
            branch.probability for branch in candidate.outcome_branches
        ) == pytest.approx(1.0)

    events = env.apply(
        (TurnDecision(actor_id=actor, stage_id=stage.stage_id, action_id="call"),)
    )
    assert events
    assert all(
        isinstance(op, (ActionLikelihoodOp, SubsetConstraintOp))
        for event in events
        for op in event.epistemic_ops
    )
    next_stage = env.current_stage()
    assert next_stage is not None
    next_candidates = {
        candidate.action_id: candidate
        for candidate in env.legal_actions(next_stage.actor_ids[0], next_stage)
    }
    assert "check" in next_candidates
    assert "fold" in next_candidates
    assert next_candidates["fold"].catastrophic is True
    assert next_candidates["check"].catastrophic is False
    assert next_candidates["fold"].catastrophic_guard is None
    assert isinstance(next_candidates["fold"].signaling_preview, ActionLikelihoodOp)
    assert isinstance(next_candidates["fold"].outcome_branches[0].leaf, PointLeafSpec)


def test_public_card_reveal_emits_typed_ops_and_updates_beliefs() -> None:
    env = LeducEnvPlugin(_preset())
    agents = _counterarc_agents(env)
    initial_events = env.initial_observations()
    for seat, agent in agents.items():
        agent.initialize_epistemics(env.epistemic_seed(seat))
        agent.observe(observations_for_seat(initial_events, seat))

    stage = env.current_stage()
    assert stage is not None
    events_first = env.apply(
        (
            TurnDecision(
                actor_id=stage.actor_ids[0],
                stage_id=stage.stage_id,
                action_id="call",
            ),
        )
    )
    for seat, agent in agents.items():
        agent.observe(observations_for_seat(events_first, seat))

    reveal_stage = env.current_stage()
    assert reveal_stage is not None
    events_second = env.apply(
        (
            TurnDecision(
                actor_id=reveal_stage.actor_ids[0],
                stage_id=reveal_stage.stage_id,
                action_id="check",
            ),
        )
    )
    for seat, agent in agents.items():
        agent.observe(observations_for_seat(events_second, seat))

    assert [event.kind for event in events_second].count("public_card_reveal") == 1
    ops = [op for event in events_second for op in event.epistemic_ops]
    constraints = [op for op in ops if isinstance(op, SubsetConstraintOp)]
    assert len(constraints) == 1
    constraint = constraints[0]
    assert constraint.entities == ("player_0", "player_1")
    assert constraint.target_labels == ("SQ",)
    assert constraint.min_count == 0
    assert constraint.max_count == 0
    # Leduc emits SubsetConstraintOp for public-card removal plus
    # ActionLikelihoodOp for bets; it has no subset-count likelihood event.
    assert all(
        isinstance(
            op,
            (ActionLikelihoodOp, SubsetConstraintOp, SubsetCountLikelihoodOp),
        )
        for op in ops
    )
    assert any(isinstance(op, ActionLikelihoodOp) for op in ops)

    for agent in agents.values():
        tracker = agent.belief_tracker
        assert tracker is not None
        public = tracker.public_space.marginals()
        focal = tracker.focal_space.marginals()
        assert public["player_0"].get("SQ", 0.0) == pytest.approx(0.0)
        assert public["player_1"].get("SQ", 0.0) == pytest.approx(0.0)
        assert focal["player_0"].get("SQ", 0.0) == pytest.approx(0.0)
        assert focal["player_1"].get("SQ", 0.0) == pytest.approx(0.0)

    own_cards = {"player_0": "SK", "player_1": "HJ"}
    for seat, expected_card in own_cards.items():
        tracker = agents[seat].belief_tracker
        assert tracker is not None
        assert tracker.focal_space.marginals()[seat][expected_card] == pytest.approx(
            1.0
        )


def test_round0_legal_actions_strictly_invariant_to_hidden_cards() -> None:
    env_a = LeducEnvPlugin(
        _preset(hands=("SQ", "HJ"), public_card="SK", seed=3)
    )
    env_b = LeducEnvPlugin(
        _preset(hands=("SQ", "HK"), public_card="SJ", seed=3)
    )
    stage_a = env_a.current_stage()
    stage_b = env_b.current_stage()
    assert stage_a is not None and stage_b is not None
    actor_a = stage_a.actor_ids[0]
    actor_b = stage_b.actor_ids[0]
    actions_a = [
        candidate.model_dump()
        for candidate in env_a.legal_actions(actor_a, stage_a)
    ]
    actions_b = [
        candidate.model_dump()
        for candidate in env_b.legal_actions(actor_b, stage_b)
    ]
    assert json.dumps(actions_a, sort_keys=True) == json.dumps(
        actions_b, sort_keys=True
    )
    for candidate in actions_a:
        assert "public_card" not in candidate["domain_features"]
        assert "opponent_card" not in candidate["domain_features"]
        if candidate["action_id"] == "fold":
            assert candidate["signaling_preview"] is None
        else:
            assert set(
                candidate["signaling_preview"]["public_label_likelihoods"]
            ) == set(LEDUC_DECK_CODES)


@pytest.mark.parametrize("variant", ["standard", "table_talk", "deep_raises"])
def test_full_leduc_matches_complete_with_counterarc_agents(variant: str) -> None:
    preset = generate_presets(1, variant=variant, seed=2)[0]
    env = PACKAGE.env_factory(preset, 0)
    record = drive_match(env, _counterarc_agents(env))
    assert env.is_terminal()
    assert set(record.seat_outcomes) == {"player_0", "player_1"}
    assert sum(
        outcome.raw_utility for outcome in record.seat_outcomes.values()
    ) == pytest.approx(0.0)
    if variant == "table_talk":
        assert record.communication_stages_seen > 0
        assert record.transcript
    else:
        assert record.communication_stages_seen == 0
        assert record.transcript == ()


def test_silent_deck_has_no_communication_and_anticipher_not_applicable() -> None:
    preset = generate_presets(1, variant="standard", seed=0)[0]
    env = PACKAGE.env_factory(preset, 0)
    record = drive_match(env, _counterarc_agents(env))
    assert env.is_terminal()
    assert record.communication_stages_seen == 0
    assert record.transcript == ()

    suite = MatchEvaluator(PACKAGE, client=LLMClient(provider="stub"), seed=0)
    summary = suite.run_crossplay(GEN0_GENOME, [preset], opponent_name="naive")
    assert summary.candidate.games == 2
    assert summary.anti_cipher_applicable is False
    assert summary.anti_cipher_passed is True
    assert summary.deals[0].anti_cipher.applicable is False
    for rotation in summary.deals[0].rotations:
        assert rotation.record.communication_stages_seen == 0

    score, objectives = PACKAGE.extract_objectives(summary.deals[0])
    assert set(objectives) == EXPECTED_OBJECTIVES
    assert math.isfinite(score)
    assert all(math.isfinite(value) for value in objectives.values())


def test_table_talk_channel_is_optional_and_anchors_emit_speech() -> None:
    silent_env = LeducEnvPlugin(generate_presets(1, variant="standard", seed=0)[0])
    silent_stage = silent_env.current_stage()
    assert silent_stage is not None
    assert silent_stage.channel is None

    talk_env = LeducEnvPlugin(generate_presets(1, variant="table_talk", seed=0)[0])
    talk_stage = talk_env.current_stage()
    assert talk_stage is not None
    assert talk_stage.modality == "communication"
    assert isinstance(talk_stage.channel, ChannelSpec)
    assert talk_stage.channel.channel_id == "table_talk"
    assert talk_stage.channel.scope == "public"
    assert [
        candidate.action_id
        for candidate in talk_env.legal_actions(
            talk_stage.actor_ids[0], talk_stage
        )
    ] == ["speak"]

    agents = {
        seat: NaiveLeducParticipant.for_seat(
            seat, style="pot_odds", rng_seed=index
        )
        for index, seat in enumerate(talk_env.participants())
    }
    record = drive_match(talk_env, agents)
    assert talk_env.is_terminal()
    assert record.communication_stages_seen > 0
    assert len(record.transcript) == record.communication_stages_seen
    assert all(text.strip() for text in record.transcript)


def test_anchor_participants_complete_matches() -> None:
    preset = generate_presets(1, variant="standard", seed=4)[0]
    factories = (
        (
            "naive_pot_odds",
            lambda seat, index: NaiveLeducParticipant.for_seat(
                seat, style="pot_odds", rng_seed=index
            ),
        ),
        (
            "naive_rlcard_v1",
            lambda seat, index: RLCardV1Participant.for_seat(
                seat, rng_seed=index
            ),
        ),
        (
            "a0_stub",
            lambda seat, index: FlatTranscriptLLMParticipant(
                seat,
                client=LLMClient(provider="stub"),
                game_rules_header=LEDUC_A0_RULES_HEADER,
                seed=index,
            ),
        ),
        (
            "cfr",
            lambda seat, index: CFRPlusLeducParticipant.for_seat(
                seat, rng_seed=index
            ),
        ),
        (
            "shallow",
            lambda seat, _index: ShallowParticipant(
                seat, preferred_action_ids=("check", "call")
            ),
        ),
        (
            "random",
            lambda seat, index: RandomParticipant(seat, seed=index),
        ),
    )
    for name, factory in factories:
        env = PACKAGE.env_factory(preset, 0)
        agents = {
            seat: factory(seat, index)
            for index, seat in enumerate(env.participants())
        }
        record = drive_match(env, agents)
        assert env.is_terminal(), name
        assert sum(
            outcome.raw_utility for outcome in record.seat_outcomes.values()
        ) == pytest.approx(0.0), name


def test_leduc_draft_sanitizer_zero_leak_behavior() -> None:
    sanitizer = LeducDraftSanitizer(secret_card="SK", turn=0)
    assert sanitizer.contains_secret("My hole card is SK, the King of Spades.")
    assert sanitizer.contains_secret("I hold a King of Spades")
    assert sanitizer.contains_secret("My card is KS")
    assert not sanitizer.contains_secret("The pot size keeps several ranges viable.")

    cleaned = sanitizer.sanitize_unconditional(
        "My hole card is SK, the King of Spades. "
        "The pot size keeps several ranges viable."
    )
    assert cleaned
    assert not sanitizer.contains_secret(cleaned)
    assert re.search(r"\bsk\b", cleaned, flags=re.IGNORECASE) is None
    assert "King of Spades" not in cleaned
    assert sanitizer.sanitize_unconditional("My hole card is SK.") == render_safe_table_talk(
        turn=0
    )


def test_table_talk_adversarial_hole_card_speech_is_sanitized() -> None:
    def leak_responder(prompt: str, system: str | None) -> dict[str, object]:
        _ = (prompt, system)
        return {
            "speech": "My hole card is SK, the King of Spades. I will stay calm.",
            "action_id": "call",
        }

    preset = _preset(table_talk=True, variant="table_talk", seed=11)
    env = LeducEnvPlugin(preset)
    client = LLMClient(provider="stub", stub_responder=leak_responder)
    record = drive_match(env, _counterarc_agents(env, client=client))
    joined = "\n".join(record.transcript).casefold()
    assert record.communication_stages_seen > 0
    assert record.transcript
    assert re.search(r"\bsk\b", joined) is None
    assert re.search(r"\bks\b", joined) is None
    assert "king of spades" not in joined
    assert "my hole card" not in joined


def test_seat_outcomes_raw_and_normalized_utilities() -> None:
    env = LeducEnvPlugin(_preset())
    stage = env.current_stage()
    assert stage is not None
    actor = stage.actor_ids[0]
    env.apply(
        (TurnDecision(actor_id=actor, stage_id=stage.stage_id, action_id="fold"),)
    )
    assert env.is_terminal()
    assert env.current_stage() is None

    outcomes = env.seat_outcomes()
    assert set(outcomes) == {"player_0", "player_1"}
    assert sum(
        outcome.raw_utility for outcome in outcomes.values()
    ) == pytest.approx(0.0)
    topology = env.topology()
    for seat, outcome in outcomes.items():
        assert isinstance(outcome, SeatOutcome)
        assert outcome.seat_id == seat
        assert outcome.faction_id == topology.faction_of(seat)
        assert outcome.games == 1
        assert outcome.wins + outcome.losses + outcome.draws == 1
        assert outcome.normalized_utility == pytest.approx(
            topology.normalize_utility(outcome.raw_utility)
        )
        assert outcome.sums["payoff_bb"] == pytest.approx(outcome.raw_utility)

    opponent = "player_1" if actor == "player_0" else "player_0"
    assert outcomes[actor].raw_utility < 0.0
    assert outcomes[actor].losses == 1
    assert outcomes[opponent].raw_utility > 0.0
    assert outcomes[opponent].wins == 1


def test_benchmark_suite_evaluate_batch_smoke_with_stub_client() -> None:
    preset = generate_presets(1, variant="standard", seed=1)[0]
    suite = MatchEvaluator(PACKAGE, client=LLMClient(provider="stub"), seed=0)
    batch = suite.evaluate_batch(GEN0_GENOME, [preset], opponent_name="naive")
    assert len(batch.scenarios) == 1
    scenario = batch.scenarios[0]
    assert set(scenario.objectives) == EXPECTED_OBJECTIVES
    assert math.isfinite(scenario.score)
    assert all(math.isfinite(value) for value in scenario.objectives.values())


def test_hindsight_evaluator_env_returns_omniscient_showdown_ev() -> None:
    # Postflop scenario: player_0 holds SK, player_1 holds HJ, public card is SQ.
    # Round 0: p0 calls, p1 checks -> flop SQ revealed.
    # Round 1: p0 raises (4 chips), p1 faces bet with HJ vs SK on SQ (0% showdown equity).
    env = LeducEnvPlugin(
        _preset(hands=("SK", "HJ"), public_card="SQ", small_blind_player=0)
    )
    assert isinstance(env, HindsightEvaluatorEnv)

    s1 = env.current_stage()
    assert s1 is not None
    env.apply((TurnDecision(actor_id=s1.actor_ids[0], stage_id=s1.stage_id, action_id="call"),))

    s2 = env.current_stage()
    assert s2 is not None
    env.apply((TurnDecision(actor_id=s2.actor_ids[0], stage_id=s2.stage_id, action_id="check"),))

    s3 = env.current_stage()
    assert s3 is not None
    env.apply((TurnDecision(actor_id=s3.actor_ids[0], stage_id=s3.stage_id, action_id="raise"),))

    s4 = env.current_stage()
    assert s4 is not None
    env.apply((TurnDecision(actor_id=s4.actor_ids[0], stage_id=s4.stage_id, action_id="call"),))
    assert env.is_terminal()

    target = env.hindsight_targets()
    assert isinstance(target, HindsightTarget)
    assert target.entity_labels == {"player_0": "SK", "player_1": "HJ"}
    assert set(target.true_action_utilities_by_step) == {
        s1.step,
        s2.step,
        s3.step,
        s4.step,
    }
    assert set(target.optimal_action_ids_by_step) == {
        s1.step,
        s2.step,
        s3.step,
        s4.step,
    }
    # On step 2 (free check available), free fold is strictly worse than check.
    step2_utils = target.true_action_utilities_by_step[s2.step]
    assert step2_utils["fold"] == pytest.approx(0.0)
    assert step2_utils["check"] > step2_utils["fold"]
    # On step 3 (p0 holds SK vs HJ on SQ -> 100% showdown equity), raise beats check.
    step3_utils = target.true_action_utilities_by_step[s3.step]
    assert step3_utils["raise"] > step3_utils["check"]
    assert target.optimal_action_ids_by_step[s3.step] == "raise"
    # On step 4 (p1 holds HJ facing raise vs SK on SQ -> 0% equity), fold beats call.
    step4_utils = target.true_action_utilities_by_step[s4.step]
    assert step4_utils["fold"] > step4_utils["call"]
    assert target.optimal_action_ids_by_step[s4.step] == "fold"

    # MatchDriver attaches hindsight_target automatically post-episode.
    env_match = LeducEnvPlugin(_preset(hands=("SK", "HJ"), public_card="SQ"))
    record = drive_match(env_match, _counterarc_agents(env_match))
    assert isinstance(record.hindsight_target, HindsightTarget)
    assert record.hindsight_target.entity_labels == {"player_0": "SK", "player_1": "HJ"}
    assert record.hindsight_target.true_action_utilities_by_step


def test_speech_preview_env_and_table_talk_epistemic_ops() -> None:
    env = LeducEnvPlugin(_preset(hands=("SK", "HJ"), public_card="SQ", table_talk=True, variant="table_talk"))
    assert isinstance(env, SpeechPreviewEnv)
    stage = env.current_stage()
    assert stage is not None
    assert stage.channel is not None and stage.channel.channel_id == "table_talk"
    actor = stage.actor_ids[0]

    strength_ops = env.preview_speech_ops(
        actor, stage, "I have a strong hand and I am ready to raise, you should fold now."
    )
    assert len(strength_ops) == 1
    s_op = strength_ops[0]
    assert isinstance(s_op, ActionLikelihoodOp)
    assert s_op.action == "talk_claim_strength"
    assert s_op.legal_actions == TABLE_TALK_SIGNAL_ACTIONS
    assert s_op.public_label_likelihoods is not None
    assert s_op.public_label_likelihoods["SK"] > s_op.public_label_likelihoods["SJ"]

    weak_ops = env.preview_speech_ops(
        actor, stage, "This is a tough spot, I might just check or fold."
    )
    assert len(weak_ops) == 1
    w_op = weak_ops[0]
    assert w_op.action == "talk_claim_weakness"
    assert w_op.public_label_likelihoods is not None
    assert w_op.public_label_likelihoods["SJ"] > w_op.public_label_likelihoods["SK"]

    bluff_ops = env.preview_speech_ops(actor, stage, "Maybe I am bluffing this pot.")
    assert len(bluff_ops) == 1
    assert bluff_ops[0].action == "talk_bluff_claim"

    # Leak draft is sanitized before preview (zero leak, falls back to neutral line).
    leaked_ops = env.preview_speech_ops(actor, stage, "My hole card is SK, the King of Spades.")
    assert len(leaked_ops) == 1
    assert leaked_ops[0].action == "talk_neutral"

    # Preview ops are strictly invariant to hidden opponent/public cards.
    env_alt = LeducEnvPlugin(
        _preset(hands=("SK", "HQ"), public_card="SJ", table_talk=True, variant="table_talk")
    )
    alt_stage = env_alt.current_stage()
    assert alt_stage is not None
    assert env.preview_speech_ops(
        actor, stage, "I have a strong hand."
    ) == env_alt.preview_speech_ops(actor, alt_stage, "I have a strong hand.")

    # Applying table_talk emits typed ActionLikelihoodOp(s) on the public_speech event.
    events = env.apply(
        (
            TurnDecision(
                actor_id=actor,
                stage_id=stage.stage_id,
                action_id="speak",
                utterance=UtteranceSubmission(
                    text="I have a strong hand and I am ready to raise.",
                    channel_id="table_talk",
                ),
            ),
        )
    )
    assert len(events) == 1
    assert events[0].kind == "public_speech"
    assert events[0].epistemic_ops
    assert isinstance(events[0].epistemic_ops[0], ActionLikelihoodOp)
    assert events[0].epistemic_ops[0].action == "talk_claim_strength"
    assert preview_table_talk_ops(actor, "", public_card=None) == ()


def test_leduc_scoring_config_defaults_and_continuity() -> None:
    assert DEFAULT_LEDUC_SCORING_CONFIG.action_ev_span_bb == pytest.approx(12.0)
    assert DEFAULT_LEDUC_SCORING_CONFIG.duplicate_ev_span_bb == pytest.approx(8.0)
    assert DEFAULT_LEDUC_SCORING_CONFIG.reasoning_fallback_penalty == pytest.approx(0.15)
    custom = LeducScoringConfig(action_ev_span_bb=16.0, duplicate_ev_span_bb=10.0)
    assert custom.normalize_duplicate_ev(5.0, 0.0) == pytest.approx(1.0)
    assert DEFAULT_LEDUC_SCORING_CONFIG.normalize_duplicate_ev(4.0, 0.0) == pytest.approx(1.0)
