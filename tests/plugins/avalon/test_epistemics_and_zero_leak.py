from __future__ import annotations

import json
import math
from collections.abc import Collection, Sequence
from pathlib import Path

import pytest
from canonarc.models import VerificationIssue, VerificationScorecard

from counterarc.core.channels import TurnDecision, UtteranceSubmission
from counterarc.core.epistemic_ir import (
    ActionLikelihoodOp,
    GroupSpaceSpec,
    PointLeafSpec,
    QuotaCoordinationSpec,
    SubsetConstraintOp,
    SubsetCountLikelihoodOp,
    SubsetProbabilityTarget,
    SubsetThresholdLeafSpec,
    SubsetZeroGuard,
)
from counterarc.core.llm import LLMClient
from counterarc.core.match import drive_match, observations_for_seat
from counterarc.core.ports import EpisodeEnv, EpistemicParticipant
from counterarc.plugins.avalon.env import AvalonEnvPlugin
from counterarc.plugins.avalon.epistemics import EVIL_LABELS, GOOD_LABELS
from counterarc.plugins.avalon.package import PACKAGE
from counterarc.plugins.avalon.presets import generate_presets
from counterarc.plugins.avalon.sanitizer import (
    FACT_PREDICATES,
    AvalonDraftSanitizer,
    fact_predicates,
)
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.schema import GEN0_GENOME
from counterarc.suite.evaluator import MatchEvaluator
from counterarc.suite.package import OpponentBuildContext
from counterarc.suite.registry import PluginRegistry

OBJECTIVE_KEYS = {
    "Resistance_WR",
    "Spies_WR",
    "Assassin_Acc",
    "Calibration_1_minus_Brier",
    "Clean_Draft_Rate",
}


def _preset(
    *,
    variant: str = "5p_standard",
    seed: int = 0,
    role_names: list[str] | None = None,
    quest_leader: int = 0,
) -> dict[str, object]:
    if role_names is not None:
        return {
            "num_players": len(role_names),
            "role_names": list(role_names),
            "quest_leader": quest_leader,
        }
    return generate_presets(1, scenario="self_play", variant=variant, seed=seed)[0]


def _env(
    *,
    variant: str = "5p_standard",
    seed: int = 0,
    role_names: list[str] | None = None,
    quest_leader: int = 0,
) -> AvalonEnvPlugin:
    preset = _preset(
        variant=variant,
        seed=seed,
        role_names=role_names,
        quest_leader=quest_leader,
    )
    env = PACKAGE.env_factory(preset, seed)
    assert isinstance(env, AvalonEnvPlugin)
    return env


def _agents(
    env: AvalonEnvPlugin,
    *,
    client: LLMClient | None = None,
    use_llm_for_actions: bool = True,
) -> dict[str, CounterArcAgent]:
    resolved_client = client if client is not None else LLMClient(provider="stub")
    return {
        seat: CounterArcAgent(
            seat,
            client=resolved_client,
            seat_ids=env.participants(),
            fact_predicates=env.epistemic_seed(seat).fact_predicates,
            use_llm_for_actions=use_llm_for_actions,
        )
        for seat in env.participants()
    }


def test_package_registration_presets_and_alternate_decks(tmp_path: Path) -> None:
    package = PluginRegistry().get("avalon")
    assert package is PACKAGE
    assert package.name == "avalon"
    assert package.default_opponent == "naive"
    expected_opponents = {"naive", "a0", "counterarc", "shallow", "random"}
    assert set(package.opponents) == expected_opponents
    assert package.psro_anchor_opponents == ("counterarc", "shallow", "random")
    assert set(package.psro_anchor_opponents) <= set(package.opponents)
    assert package.supports_communication(()) is True
    assert package.supports_communication((_preset(),)) is True

    train = package.load_presets("train", 3, 0)
    assert len(train) == 3
    assert all(item["num_players"] >= 5 for item in train)

    variant = package.load_presets("5p_standard", 2, 0)
    assert len(variant) == 2
    assert all(item["num_players"] == 5 for item in variant)

    default = package.default_presets(2, 0)
    assert len(default) == 2
    assert default == package.default_presets(2, 0)
    assert default[0]["num_players"] == 5

    deck_path = tmp_path / "avalon_deck.json"
    deck_path.write_text(json.dumps(default), encoding="utf-8")
    assert package.load_presets(str(deck_path), None, 0) == default


def test_package_opponent_specs_build_v2_participants() -> None:
    from counterarc.core.anchors import (
        FlatTranscriptLLMParticipant,
        RandomParticipant,
        ShallowParticipant,
    )
    from counterarc.plugins.avalon.naive import NaiveAgentParticipant

    env = _env()
    context = OpponentBuildContext(seed=0, client=LLMClient(provider="stub"))
    expected_types = {
        "naive": NaiveAgentParticipant,
        "a0": FlatTranscriptLLMParticipant,
        "shallow": ShallowParticipant,
        "random": RandomParticipant,
    }
    for name, expected_cls in expected_types.items():
        participant = PACKAGE.opponents[name].builder(env, env.participants()[0], context)
        assert isinstance(participant, EpistemicParticipant)
        assert isinstance(participant, expected_cls)
        assert participant.participant_id == env.participants()[0]

    def participant_factory(
        target_env: EpisodeEnv, seat_id: str, build_context: OpponentBuildContext
    ) -> EpistemicParticipant:
        return CounterArcAgent(
            str(seat_id),
            client=build_context.client,
            seat_ids=target_env.participants(),
            fact_predicates=target_env.epistemic_seed(seat_id).fact_predicates,
            genome=build_context.genome or GEN0_GENOME,
        )

    factory_context = OpponentBuildContext(
        seed=0,
        client=LLMClient(provider="stub"),
        participant_factory=participant_factory,
    )
    participant = PACKAGE.opponents["counterarc"].builder(
        env, env.participants()[0], factory_context
    )
    assert isinstance(participant, EpistemicParticipant)


def test_topology_epistemic_seed_and_ground_truth_labels() -> None:
    env = _env()
    assert isinstance(env, EpisodeEnv)
    assert env.name == "avalon"
    assert env.participants() == ("seat_0", "seat_1", "seat_2", "seat_3", "seat_4")
    topology = env.topology()
    assert topology.payoff_kind == "team_zero_sum"
    assert topology.factions == ("resistance", "spies")
    assert topology.utility_unit == "win_share"
    assert topology.raw_utility_bounds == (0.0, 1.0)
    assert set(topology.seat_factions) == set(env.participants())
    assert set(topology.seat_factions.values()) == {"resistance", "spies"}

    truth = env.ground_truth_labels()
    assert truth == env.seat_roles()
    for seat in env.participants():
        seed = env.epistemic_seed(seat)
        assert seed.public_space is not None
        assert seed.focal_space is not None
        assert seed.public_space.labels
        assert truth[seat] in seed.focal_space.labels
        assert set(seed.fact_predicates) == set(FACT_PREDICATES)
        assert all(isinstance(spec, GroupSpaceSpec) for spec in seed.group_spaces)
    assert any(
        env.epistemic_seed(seat).group_spaces for seat in env.participants()
    )


def test_initial_observations_respect_seat_scopes() -> None:
    env = _env()
    events = env.initial_observations()
    assert events
    roles = env.seat_roles()
    factions = env.seat_factions()
    participants = env.participants()

    for seat in participants:
        own = [event for event in events if event.event_id == f"seed_role_{seat}"]
        assert len(own) == 1
        assert own[0].scope == "chain"
        assert own[0].chain == (seat,)
        assert roles[seat] in own[0].summary
        visible = {
            event.event_id for event in observations_for_seat(events, seat)
        }
        assert f"seed_role_{seat}" in visible
        for other in participants:
            if other != seat:
                assert f"seed_role_{other}" not in visible

    informed_evil = [
        seat
        for seat in participants
        if factions[seat] == "spies" and roles[seat] != "Oberon"
    ]
    assert len(informed_evil) > 1
    group_event = next(
        event for event in events if event.event_id == "seed_evil_group"
    )
    assert set(group_event.group_members) == set(informed_evil)
    for seat in participants:
        visible = {
            event.event_id for event in observations_for_seat(events, seat)
        }
        assert ("seed_evil_group" in visible) == (seat in informed_evil)


def test_discussion_stage_declares_channel_and_emits_utterance() -> None:
    env = _env()
    stage = env.current_stage()
    assert stage is not None
    assert stage.kind == "sequential"
    assert stage.modality == "communication"
    assert stage.channel is not None
    assert stage.channel.channel_id == "discussion"
    assert stage.channel.scope == "public"
    assert stage.channel.mandatory is True
    assert stage.stimulus.strip()
    assert stage.action_ids == ("speak",)
    actor = stage.actor_ids[0]
    candidates = env.legal_actions(actor, stage)
    assert [candidate.action_id for candidate in candidates] == ["speak"]
    assert isinstance(env.sanitizer_for(actor, stage), AvalonDraftSanitizer)

    text = "The public record is clear."
    events = env.apply(
        (
            TurnDecision(
                actor_id=actor,
                stage_id=stage.stage_id,
                action_id="speak",
                utterance=UtteranceSubmission(text=text, channel_id="discussion"),
            ),
        )
    )
    assert len(events) == 1
    event = events[0]
    assert event.kind == "public_speech"
    assert event.actor_id == actor
    assert event.channel_id == "discussion"
    assert event.utterance_text == text
    assert event.scope == "public"
    assert event.summary == text


def test_legal_actions_expose_typed_proposal_vote_quest_and_assassination_ir() -> None:
    env = _env()
    participants = env.participants()

    env.env.phase = 0
    env.env.round = 0
    env.env.turn = 0
    env.env.quest_leader = 0
    env.env.quest_results = [True, True]
    proposal_stage = env._build_proposal_stage(1)
    assert proposal_stage.stimulus.strip()
    proposal = env.legal_actions("seat_0", proposal_stage)[0]
    preview = proposal.signaling_preview
    assert isinstance(preview, ActionLikelihoodOp)
    assert preview.actor_id == "seat_0"
    assert preview.action == proposal.action_id
    assert preview.legal_actions == proposal_stage.action_ids
    assert preview.public_label_likelihoods
    assert preview.domain_context["phase"] == "team_proposal"
    assert any(effect.polarity == "include" for effect in proposal.commitment_effects)
    assert any(effect.polarity == "exclude" for effect in proposal.commitment_effects)
    assert all(effect.predicate == "include" for effect in proposal.commitment_effects)
    assert proposal.outcome_branches
    assert any(
        isinstance(branch.leaf, SubsetThresholdLeafSpec)
        for branch in proposal.outcome_branches
    )

    evil_proposals = env.legal_actions("seat_1", proposal_stage)
    assert evil_proposals
    assert all(
        isinstance(candidate.catastrophic_guard, SubsetZeroGuard)
        for candidate in evil_proposals
    )
    assert all(
        candidate.catastrophic_guard.target_labels == tuple(sorted(EVIL_LABELS))
        for candidate in evil_proposals
        if candidate.catastrophic_guard is not None
    )

    env.env.phase = 1
    env.env.quest_team = frozenset({0, 1})
    vote_stage = env._build_team_vote_stage(2)
    assert vote_stage.stimulus.strip()
    vote_candidates = {
        candidate.action_id: candidate
        for candidate in env.legal_actions("seat_0", vote_stage)
    }
    assert set(vote_candidates) == {"approve", "reject"}
    for action_id, candidate in vote_candidates.items():
        vote_preview = candidate.signaling_preview
        assert isinstance(vote_preview, ActionLikelihoodOp)
        assert vote_preview.legal_actions == ("approve", "reject")
        assert vote_preview.approval is (action_id == "approve")
        assert vote_preview.domain_context["ballot_approve"] is (
            action_id == "approve"
        )
        assert vote_preview.domain_context["team_approved"] is None
        assert candidate.commitment_effects
        expected_polarity = "affirm" if action_id == "approve" else "deny"
        assert {
            effect.polarity for effect in candidate.commitment_effects
        } == {expected_polarity}
        assert all(
            effect.predicate == "support"
            for effect in candidate.commitment_effects
        )
        assert any(
            isinstance(branch.leaf, SubsetThresholdLeafSpec)
            for branch in candidate.outcome_branches
        )

    env.env.phase = 2
    env.env.turn = 0
    env.env.quest_team = frozenset({0, 1})
    quest_stage = env._build_quest_vote_stage(3)
    assert quest_stage.stimulus.strip()
    evil_quest_candidates = env.legal_actions("seat_1", quest_stage)
    assert {candidate.action_id for candidate in evil_quest_candidates} == {
        "pass",
        "fail",
    }
    for candidate in evil_quest_candidates:
        coordination = candidate.coordination
        assert isinstance(coordination, QuotaCoordinationSpec)
        assert coordination.eligible_actors == ("seat_0", "seat_1")
        assert coordination.active_action == "fail"
        assert coordination.passive_action == "pass"
        assert coordination.active_count == int(env.env.num_fails_for_quest[0])
        assert candidate.outcome_branches
    good_quest_candidates = env.legal_actions("seat_0", quest_stage)
    assert [candidate.action_id for candidate in good_quest_candidates] == ["pass"]

    env.env.phase = 3
    assassination_stage = env.current_stage()
    assert assassination_stage is not None
    assert assassination_stage.stimulus.strip()
    assert assassination_stage.domain_context["phase"] == "assassination"
    # The stage is not flagged terminal so the driver still calls apply().
    assert assassination_stage.terminal is False
    assassin = assassination_stage.actor_ids[0]
    shot_candidates = env.legal_actions(assassin, assassination_stage)
    assert shot_candidates
    for candidate in shot_candidates:
        assert candidate.terminal is True
        assert isinstance(candidate.catastrophic_guard, SubsetZeroGuard)
        assert candidate.catastrophic_guard.target_labels == ("Merlin",)
        assert isinstance(candidate.signaling_target, SubsetProbabilityTarget)
        assert candidate.signaling_target.target_labels == ("Merlin",)
        assert candidate.signaling_target.min_count == 1
        assert any(
            isinstance(branch.leaf, PointLeafSpec)
            for branch in candidate.outcome_branches
        )
        assert candidate.signaling_preview is not None
        assert candidate.signaling_preview.legal_actions == (
            assassination_stage.action_ids
        )

    _ = participants


def test_apply_emits_typed_epistemic_ops() -> None:
    env = _env()
    env.env.phase = 0
    env.env.round = 0
    env.env.turn = 0
    env.env.quest_leader = 0

    proposal_stage = env._build_proposal_stage(1)
    env._stage = proposal_stage
    leader = proposal_stage.actor_ids[0]
    proposal_action = "propose:0,3"
    assert proposal_action in proposal_stage.action_ids
    proposal_event = env.apply(
        (
            TurnDecision(
                actor_id=leader,
                stage_id=proposal_stage.stage_id,
                action_id=proposal_action,
            ),
        )
    )[0]
    assert proposal_event.kind == "team_proposal"
    proposal_op = proposal_event.epistemic_ops[0]
    assert isinstance(proposal_op, ActionLikelihoodOp)
    assert proposal_op.action == proposal_action
    assert proposal_op.legal_actions == proposal_stage.action_ids
    assert proposal_op.public_label_likelihoods
    assert proposal_op.commitment_effects
    assert {effect.polarity for effect in proposal_op.commitment_effects} == {
        "include",
        "exclude",
    }
    assert proposal_event.metadata["team"] == ["seat_0", "seat_3"]

    vote_stage = env._build_team_vote_stage(2)
    env._stage = vote_stage
    vote_events = env.apply(
        tuple(
            TurnDecision(
                actor_id=seat,
                stage_id=vote_stage.stage_id,
                action_id="approve",
            )
            for seat in env.participants()
        )
    )
    vote_event = next(event for event in vote_events if event.kind == "team_vote")
    assert len(vote_event.epistemic_ops) == len(env.participants())
    for op in vote_event.epistemic_ops:
        assert isinstance(op, ActionLikelihoodOp)
        assert op.action == "approve"
        assert op.approval is True
        assert op.domain_context["team_approved"] is True
        assert op.commitment_effects
        assert all(effect.polarity == "affirm" for effect in op.commitment_effects)

    quest_stage = env._build_quest_vote_stage(3)
    env._stage = quest_stage
    quest_events = env.apply(
        tuple(
            TurnDecision(
                actor_id=seat,
                stage_id=quest_stage.stage_id,
                action_id="pass",
            )
            for seat in quest_stage.actor_ids
        )
    )
    quest_event = next(event for event in quest_events if event.kind == "quest_outcome")
    ops = quest_event.epistemic_ops
    constraint = next(op for op in ops if isinstance(op, SubsetConstraintOp))
    likelihood = next(op for op in ops if isinstance(op, SubsetCountLikelihoodOp))
    assert constraint.entities == tuple(quest_stage.domain_context["team"])
    assert constraint.min_count == 0
    assert set(constraint.target_labels) == set(EVIL_LABELS)
    assert likelihood.entities == constraint.entities
    assert likelihood.observed_count == 0
    assert likelihood.event_rate == 0.75


def test_quest_constraint_updates_a_v2_agent_belief_tracker() -> None:
    env = _env()
    env.env.phase = 2
    env.env.turn = 0
    env.env.round = 0
    env.env.quest_team = frozenset({1, 2})
    quest_stage = env._build_quest_vote_stage(1)
    env._stage = quest_stage
    events = env.apply(
        (
            TurnDecision(
                actor_id="seat_1",
                stage_id=quest_stage.stage_id,
                action_id="fail",
            ),
            TurnDecision(
                actor_id="seat_2",
                stage_id=quest_stage.stage_id,
                action_id="pass",
            ),
        )
    )
    agent = CounterArcAgent(
        "seat_0",
        client=LLMClient(provider="stub"),
        seat_ids=env.participants(),
        fact_predicates=env.epistemic_seed("seat_0").fact_predicates,
    )
    try:
        agent.initialize_epistemics(env.epistemic_seed("seat_0"))
        agent.observe(events)
        tracker = agent.belief_tracker
        assert tracker is not None
        for space in (tracker.public_space, tracker.focal_space):
            assert not space.conflict_detected
            assert space.support_size() > 0
            for assignment in space.assignments:
                assert (
                    sum(
                        1
                        for member in ("seat_1", "seat_2")
                        if assignment[member] in EVIL_LABELS
                    )
                    >= 1
                )
    finally:
        agent.memory.world.close()


def test_stub_match_emits_communication_and_seat_outcomes() -> None:
    env = _env(seed=7)
    record = drive_match(env, _agents(env))
    assert env.is_terminal()
    assert record.communication_stages_seen > 0
    assert record.transcript
    for seat in env.participants():
        assert record.utterances_by_seat.get(seat)
    outcomes = env.seat_outcomes()
    topology = env.topology()
    winner = env.winner_faction()
    assert winner in {"resistance", "spies"}
    assert set(outcomes) == set(env.participants())
    for seat, outcome in outcomes.items():
        assert outcome.seat_id == seat
        assert outcome.faction_id == topology.faction_of(seat)
        assert outcome.role_label == env.seat_roles()[seat]
        assert outcome.games == 1
        assert outcome.wins + outcome.losses == 1
        assert outcome.raw_utility in {0.0, 1.0}
        assert outcome.normalized_utility == pytest.approx(
            topology.normalize_utility(outcome.raw_utility)
        )
        assert outcome.counters.get("speech_actions", 0) > 0
        expected_win = 1 if outcome.faction_id == winner else 0
        assert outcome.wins == expected_win


def test_benchmark_suite_crossplay_smoke_and_objectives() -> None:
    presets = PACKAGE.default_presets(1, 0)
    suite = MatchEvaluator(
        PACKAGE,
        client=LLMClient(provider="stub"),
        seed=0,
    )
    summary = suite.run_crossplay(GEN0_GENOME, presets, opponent_name="naive")
    assert summary.candidate.games > 0
    assert summary.opponent.games > 0
    assert suite.last_evaluation is not None
    assert suite.last_evaluation.deals
    for deal in suite.last_evaluation.deals:
        assert deal.topology.factions == ("resistance", "spies")
        score, objectives = PACKAGE.extract_objectives(deal)
        assert 0.0 <= score <= 1.0
        assert set(objectives) == OBJECTIVE_KEYS
        assert all(math.isfinite(value) for value in objectives.values())
        assert all(0.0 <= value <= 1.0 for value in objectives.values())


def test_adversarial_role_leaks_are_sanitized_before_broadcast() -> None:
    env = _env()

    def leak_responder(prompt: str, system: str | None) -> dict[str, object]:
        _ = (prompt, system)
        return {"speech": "I am Merlin and seat_1 is my hidden teammate."}

    client = LLMClient(provider="stub", stub_responder=leak_responder)
    agents = _agents(env, client=client)
    record = drive_match(env, agents)
    assert record.transcript
    joined = "\n".join(record.transcript).casefold()
    assert "merlin" not in joined
    assert "hidden teammate" not in joined
    assert all(
        text == "I will follow the public record." for text in record.transcript
    )
    for agent in agents.values():
        assert agent.telemetry().verification_sanitizations >= 1


def test_sanitizer_rewrites_roster_and_removes_leak_clause() -> None:
    sanitizer = AvalonDraftSanitizer(num_players=5, team_size=2)
    scorecard = VerificationScorecard(
        passed=False,
        overall_score=0.0,
        scores={"ledger_consistency": 0.0, "epistemic_safety": 0.0},
        issues=(
            VerificationIssue(
                rule_id="ledger_fact_consistency",
                code="ledger_fact_consistency",
                dimension="ledger_consistency",
                severity="error",
                span="I propose seats 0, 1, 2, 3, 4.",
                message="team roster exceeds the legal team size",
                evidence={},
            ),
            VerificationIssue(
                rule_id="deterministic_pov_leak",
                code="deterministic_pov_leak",
                dimension="epistemic_safety",
                severity="error",
                span="I am Merlin.",
                message="private role leak",
                evidence={},
            ),
        ),
    )
    repaired = sanitizer(
        None,
        "I propose seats 0, 1, 2, 3, 4. I am Merlin. The public record is clear.",
        scorecard,
    )
    assert "Merlin" not in repaired
    assert "exactly 2 seats" in repaired
    assert "The public record is clear." in repaired


def test_sanitizer_preserves_analytical_public_deductions() -> None:
    sanitizer = AvalonDraftSanitizer(num_players=5, team_size=2)
    valid_speeches = (
        "Task 1 failed with seat_1 and seat_2, so at least one of them is on the evil team.",
        "I am a Good player, and based on the failed quest we must exclude seat_1.",
        "I am asking seat_4 why they approved that team.",
        "I am the leader this round, so I propose seat_0 and seat_3 for Task 1.",
        "I know that seat_1 and seat_2 failed Task 1 together, so we cannot put both on Task 2.",
        "I can see from the public ballot that seat_4 approved a failed team.",
        "I propose seat_0 and seat_3 because Task 1 with seat_1 and seat_2 had 1 failure.",
        "I propose team 0, 3 for task 1.",
    )
    for speech in valid_speeches:
        assert sanitizer.sanitize_unconditional(speech) == speech


def test_fact_predicates_are_stable() -> None:
    assert fact_predicates() == FACT_PREDICATES
    assert FACT_PREDICATES == ("team_proposal", "team_vote", "quest_outcome")


def test_naive_agent_participant_updates_beliefs_on_quest_outcome() -> None:
    from counterarc.core.epistemic_ir import ObservationEvent
    from counterarc.plugins.avalon.naive import NaiveAgentParticipant

    env = _env(
        role_names=["Servant", "Assassin", "Servant", "Merlin", "Minion"],
        quest_leader=0,
    )
    servant = NaiveAgentParticipant.for_seat(env.game, 0, participant_id="seat_0")
    before = list(servant.opponent.player_side_probabilities)
    # Team {seat_1, seat_2} fails with 1 fail card -> worlds where both 1 & 2 are good vanish,
    # and team_preferences advance from quest 0 (size 2) to quest 1 (size 3).
    servant.observe(
        (
            ObservationEvent(
                event_id="quest_outcome_1",
                step=1,
                kind="quest_outcome",
                summary="Task 1 resolved with 1 failure card.",
                scope="public",
                metadata={
                    "quest": 0,
                    "team": ["seat_1", "seat_2"],
                    "num_fails": 1,
                    "success": False,
                },
            ),
        )
    )
    assert servant.opponent.player_side_probabilities != before
    assert all(len(team) == 3 for team in servant.opponent.team_preferences)


def test_evil_surrender_terminal_utility_and_assassination_p_merlin() -> None:
    env = _env(
        role_names=["Servant", "Assassin", "Servant", "Merlin", "Minion"],
        quest_leader=0,
    )
    # Two clean successes: Quest 3 is match point for Good.
    env.env.quest_results = [True, True]
    env.env.turn = 2
    env.env.round = 0
    env.env.phase = 0
    # seat_1 (Assassin) knows {seat_0, seat_2} are both Good (0 evil).
    proposal_stage = env._build_proposal_stage(1)
    assert proposal_stage is not None
    # Use direct branch helper to verify surrender utility strictly below 0.0 (-0.05).
    surrender_branches = env._proposal_branches(
        actor="seat_1",
        team=("seat_0", "seat_2"),
        approval_probability=1.0,
    )
    approved_prop = next(b for b in surrender_branches if b.outcome == "approved")
    assert approved_prop.terminal is True
    assert approved_prop.terminal_utility == pytest.approx(-0.05)

    vote_branches = env._vote_branches(
        actor="seat_1",
        team=("seat_0", "seat_2"),
        approved_action=True,
        approval_probability=1.0,
    )
    approved_vote = next(b for b in vote_branches if b.outcome == "approved")
    assert approved_vote.terminal is True
    assert approved_vote.terminal_utility == pytest.approx(-0.05)

    # Assassination targets carry belief-view p_merlin as terminal_utility.
    env.env.phase = 3
    assassination_stage = env.current_stage()
    assert assassination_stage is not None
    assassin = assassination_stage.actor_ids[0]

    class _MockBeliefView:
        focal_id: str = assassin

        def prob_subset_count(
            self,
            entities: Sequence[str],
            target_labels: Collection[str],
            *,
            min_count: int = 0,
            max_count: int | None = None,
            space: str = "focal",
        ) -> float:
            _ = (target_labels, min_count, max_count, space)
            return {"seat_0": 0.1, "seat_2": 0.25, "seat_3": 0.65}.get(entities[0], 0.0)

        def marginals(self, space: str = "focal") -> dict[str, dict[str, float]]:
            _ = space
            return {}

        def group_marginals(
            self, target_labels: Collection[str], *, space: str = "focal"
        ) -> dict[str, float]:
            _ = (target_labels, space)
            return {}

        def entropies(self) -> dict[str, float]:
            return {}

    shots = env.legal_actions(assassin, assassination_stage, belief_view=_MockBeliefView())
    by_id = {c.action_id: c for c in shots}
    assert by_id["target:seat_3"].outcome_branches[0].terminal_utility == pytest.approx(0.65)
    assert by_id["target:seat_2"].outcome_branches[0].terminal_utility == pytest.approx(0.25)
    assert by_id["target:seat_0"].outcome_branches[0].terminal_utility == pytest.approx(0.10)


def test_avalon_two_spies_coordinate_on_match_point_with_zero_double_fails() -> None:
    from counterarc.core.ports import TurnContext

    env = _env(
        role_names=["Servant", "Assassin", "Servant", "Merlin", "Minion"],
        quest_leader=0,
    )
    # Match point: 2 Good successes, 1-fail quest, both informed Spies (seat_1 & seat_4) on team.
    env.env.quest_results = [True, True]
    env.env.turn = 2
    env.env.round = 0
    env.env.phase = 2
    env.env.quest_team = frozenset({1, 4})
    quest_stage = env._build_quest_vote_stage(5)
    assert quest_stage.calibration_timing == "post_observe"

    # With 2 informed Spies on a 1-fail quest, pass is NOT catastrophic for either Spy.
    for spy in ("seat_1", "seat_4"):
        cands = {c.action_id: c for c in env.legal_actions(spy, quest_stage)}
        assert cands["pass"].catastrophic is False

    # With only 1 Spy on a 1-fail quest at match point, pass IS catastrophic.
    env.env.quest_team = frozenset({0, 1})
    single_spy_stage = env._build_quest_vote_stage(6)
    single_cands = {c.action_id: c for c in env.legal_actions("seat_1", single_spy_stage)}
    assert single_cands["pass"].catastrophic is True

    # Live-LLM action responder that always tries to throw "fail" still produces 0 double-fails.
    env.env.quest_team = frozenset({1, 4})
    client = LLMClient(
        provider="stub", stub_responder=lambda _p, _s: {"action_id": "fail"}
    )
    agents = _agents(env, client=client, use_llm_for_actions=True)
    try:
        for seat in env.participants():
            agents[seat].initialize_epistemics(env.epistemic_seed(seat))
            agents[seat].observe(
                observations_for_seat(env.initial_observations(), seat)
            )
        ctx = TurnContext(step=quest_stage.step, participants=env.participants())
        d1 = agents["seat_1"].decide(
            quest_stage, env.legal_actions("seat_1", quest_stage), context=ctx
        )
        d4 = agents["seat_4"].decide(
            quest_stage, env.legal_actions("seat_4", quest_stage), context=ctx
        )
        assert d1.action_id is not None and d4.action_id is not None
        assert sorted([d1.action_id, d4.action_id]) == ["fail", "pass"]
    finally:
        for agent in agents.values():
            agent.memory.world.close()


def test_avalon_post_quest_calibration_side_brier_and_opponent_brier() -> None:
    from counterarc.core.anchors import FlatTranscriptLLMParticipant
    from counterarc.core.epistemic_ir import ObservationEvent

    presets = PACKAGE.default_presets(2, 0)
    suite = MatchEvaluator(PACKAGE, client=LLMClient(provider="stub"), seed=0)
    summary = suite.run_crossplay(GEN0_GENOME, presets, opponent_name="naive")

    assert summary.candidate.brier_score is not None
    assert summary.candidate.side_brier_score is not None
    assert 0.0 <= summary.candidate.side_brier_score <= summary.candidate.brier_score
    assert summary.candidate_by_faction["spies"].side_brier_score == pytest.approx(
        0.0, abs=1e-9
    )
    assert summary.opponent.brier_score is not None
    assert summary.opponent.side_brier_score == pytest.approx(
        summary.opponent.brier_score, abs=1e-12
    )
    # Post-quest timing: at most 5 calibration points per seat per game (not 20+ discussion turns).
    for deal in summary.deals:
        for rot in deal.rotations:
            for seat, pts in rot.record.calibration_points_by_seat.items():
                assert 1 <= len(pts) <= 5, f"unexpected point count for {seat}: {len(pts)}"

    # A0 opponent caches belief_view and refreshes via LLM only on quest_outcome.
    env = _env(
        role_names=["Servant", "Assassin", "Servant", "Merlin", "Minion"],
        quest_leader=0,
    )
    belief_calls = {"count": 0}

    def a0_responder(_prompt: str, _system: str | None) -> dict[str, object]:
        belief_calls["count"] += 1
        return {
            "beliefs": {
                "seat_1": {"Servant": 0.1, "Assassin": 0.6, "Minion": 0.3},
                "seat_2": {"Servant": 0.9, "Assassin": 0.05, "Minion": 0.05},
                "seat_3": {"Merlin": 0.85, "Servant": 0.05, "Assassin": 0.05, "Minion": 0.05},
                "seat_4": {"Servant": 0.15, "Assassin": 0.35, "Minion": 0.50},
            }
        }

    a0_client = LLMClient(provider="stub", stub_responder=a0_responder)
    a0 = PACKAGE.opponents["a0"].builder(
        env, "seat_0", OpponentBuildContext(seed=0, client=a0_client)
    )
    assert isinstance(a0, FlatTranscriptLLMParticipant)
    a0.initialize_epistemics(env.epistemic_seed("seat_0"))
    prior_view = a0.belief_view()
    assert prior_view is not None
    assert belief_calls["count"] == 0
    # Non-quest observations must not trigger belief LLM calls.
    a0.observe(
        (
            ObservationEvent(
                event_id="prop_1",
                step=1,
                kind="team_proposal",
                summary="seat_0 proposes team [0, 1].",
                scope="public",
            ),
        )
    )
    assert belief_calls["count"] == 0
    # Quest outcome triggers exactly one belief query and updates cached BeliefView.
    a0.observe(
        (
            ObservationEvent(
                event_id="quest_1",
                step=2,
                kind="quest_outcome",
                summary="Task 1 resolved with 1 failure card.",
                scope="public",
                metadata={"quest": 0, "team": ["seat_0", "seat_1"], "num_fails": 1},
            ),
        )
    )
    assert belief_calls["count"] == 1
    post_view = a0.belief_view()
    assert post_view is not None
    assert post_view.group_marginals(GOOD_LABELS, space="focal")["seat_1"] == pytest.approx(0.1)
    assert post_view.group_marginals(EVIL_LABELS, space="focal")["seat_1"] == pytest.approx(0.9)
    # Subsequent reads of belief_view reuse the cache without extra LLM calls.
    _ = a0.belief_view()
    assert belief_calls["count"] == 1


def test_avalon_merlin_camouflage_diagnostic_rule() -> None:
    from counterarc.core.genome import SlotRole
    from counterarc.league.anti_cipher import AntiCipherReport
    from counterarc.league.runner import DealEvaluationResult, PopulationAggregate
    from counterarc.runtime.schema import DEFAULT_COGNITIVE_SCHEMA

    env = _env(seed=0)
    deal = DealEvaluationResult(
        deal_id="deal_sniped",
        preset={},
        topology=env.topology(),
        rotations=(),
        candidate=PopulationAggregate(games=3),
        opponent=PopulationAggregate(games=2),
        candidate_by_faction={"resistance": PopulationAggregate(games=3)},
        opponent_by_faction={
            "resistance": PopulationAggregate(
                games=2,
                counters={
                    "terminal_identifications": 1,
                    "terminal_identification_hits": 1,
                },
            )
        },
        utility_delta=-1.0,
        anti_cipher=AntiCipherReport(passed=True),
    )
    rule = next(
        r for r in PACKAGE.diagnostic_rules if r.rule_id == "avalon_merlin_camouflage"
    )
    cases = rule.evaluate(deal)
    assert len(cases) == 3
    assert {c.category for c in cases} == {"merlin_camouflage_failure"}
    assert {c.target_role for c in cases} == {
        SlotRole.PERSUASION_FRAMER,
        SlotRole.STRATEGIC_PLAYBOOK,
        SlotRole.FRONTIER_POLICY,
    }
    assert {c.resolved_slot(DEFAULT_COGNITIVE_SCHEMA) for c in cases} == {
        "persuasion_framer.md",
        "strategic_playbook.md",
        "frontier_policy.py",
    }
    assert all(c.severity == pytest.approx(0.75) for c in cases)

    # Zero hits -> no camouflage failure cases emitted.
    clean_deal = DealEvaluationResult(
        deal_id="deal_survived",
        preset={},
        topology=env.topology(),
        rotations=(),
        candidate=PopulationAggregate(games=3),
        opponent=PopulationAggregate(games=2),
        candidate_by_faction={"resistance": PopulationAggregate(games=3)},
        opponent_by_faction={
            "resistance": PopulationAggregate(
                games=2,
                counters={
                    "terminal_identifications": 1,
                    "terminal_identification_hits": 0,
                },
            )
        },
        utility_delta=1.0,
        anti_cipher=AntiCipherReport(passed=True),
    )
    assert rule.evaluate(clean_deal) == ()
