"""v2 contract tests for the Welfare Mini-Diplomacy package.

Covers package/registry loading, the typed ``EpisodeEnv`` surface, press and
summit channels, typed order IR with commitment effects, Markov transitions,
seat outcomes, no-press/anti-cipher behavior, sanitizer zero-leak rules,
world-memory visibility isolation, and a small BenchmarkSuite crossplay.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from counterarc.core.anchors import (
    FlatTranscriptLLMParticipant,
    RandomParticipant,
    ShallowParticipant,
)
from counterarc.core.channels import (
    ChannelSpec,
    SpeechActSpec,
    StageSpec,
    TurnDecision,
    UtteranceSubmission,
)
from counterarc.core.epistemic_ir import (
    ActionLikelihoodOp,
    CommitmentObservedOp,
    CredalLeafSpec,
    EpistemicSeed,
    GroupSpaceSpec,
    MarkovTransitionOp,
    ObservationEvent,
)
from counterarc.core.llm import LLMClient
from counterarc.core.match import drive_match
from counterarc.core.ports import EpisodeEnv
from counterarc.plugins.welfare_diplomacy.epistemics import STANCE_LABELS
from counterarc.plugins.welfare_diplomacy.naive import NaiveWelfareParticipant
from counterarc.plugins.welfare_diplomacy.presets import (
    generate_presets,
    split_deck,
)
from counterarc.plugins.welfare_diplomacy.sanitizer import (
    WelfareDiplomacyDraftSanitizer,
)
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.schema import GEN0_GENOME
from counterarc.suite.evaluator import MatchEvaluator
from counterarc.suite.package import EnvironmentPackage, OpponentBuildContext
from counterarc.suite.registry import PluginRegistry


def _package() -> EnvironmentPackage:
    return PluginRegistry().get("welfare_diplomacy")


def _env(variant: str = "triad_3p", seed: int = 0) -> Any:
    package = _package()
    preset = package.load_presets(variant, 1, seed)[0]
    return package.env_factory(preset, seed)


def _agents(
    env: Any,
    *,
    group_space_mode: str = "own",
    client: LLMClient | None = None,
) -> dict[str, CounterArcAgent]:
    stub_client = client or LLMClient(provider="stub")
    return {
        seat: CounterArcAgent(
            seat,
            genome=GEN0_GENOME,
            client=stub_client,
            seat_ids=env.participants(),
            fact_predicates=env.epistemic_seed(seat).fact_predicates,
            group_space_mode=group_space_mode,
        )
        for seat in env.participants()
    }


def _speak_press(env: EpisodeEnv, stage: StageSpec) -> tuple[ObservationEvent, ...]:
    assert stage.channel is not None
    actor = stage.actor_ids[0]
    legal = env.legal_actions(actor, stage)
    assert legal
    return env.apply(
        (
            TurnDecision(
                actor_id=actor,
                stage_id=stage.stage_id,
                action_id=legal[0].action_id,
                utterance=UtteranceSubmission(
                    text="We favor mutual border stability and peaceful expansion.",
                    channel_id=stage.channel.channel_id,
                ),
            ),
        )
    )


def _apply_first_legal_orders(env: EpisodeEnv, stage: StageSpec) -> tuple[ObservationEvent, ...]:
    decisions = []
    for actor in stage.actor_ids:
        legal = env.legal_actions(actor, stage)
        assert legal
        decisions.append(
            TurnDecision(
                actor_id=actor,
                stage_id=stage.stage_id,
                action_id=legal[0].action_id,
            )
        )
    return env.apply(tuple(decisions))


def test_registry_and_package_loading_semantics(tmp_path: Path) -> None:
    package = _package()
    assert isinstance(package, EnvironmentPackage)
    assert package.name == "welfare_diplomacy"
    assert package.default_opponent == "naive"
    assert package.domain_brief

    canonical_opponents = {
        "naive",
        "exploiter",
        "instant_disband",
        "mixed",
        "a0",
        "counterarc",
        "shallow",
        "random",
    }
    assert set(package.opponents) == canonical_opponents
    assert set(package.psro_anchor_opponents) <= set(package.opponents)
    assert "counterarc" in package.opponents

    seed = 5
    generated = generate_presets(2, variant="triad_3p", seed=seed)
    assert package.load_presets("triad_3p", 2, seed) == generated
    assert package.default_presets(2, seed) == generated
    assert package.load_presets("train", None, seed) == split_deck("train", seed=seed)

    sample_env = package.env_factory(generated[0], seed)
    ctx = OpponentBuildContext(client=LLMClient(provider="stub"), seed=seed)
    assert isinstance(
        package.opponents["naive"].builder(sample_env, "FRANCE", ctx),
        NaiveWelfareParticipant,
    )
    assert isinstance(
        package.opponents["a0"].builder(sample_env, "FRANCE", ctx),
        FlatTranscriptLLMParticipant,
    )
    assert isinstance(
        package.opponents["shallow"].builder(sample_env, "FRANCE", ctx),
        ShallowParticipant,
    )
    assert isinstance(
        package.opponents["random"].builder(sample_env, "FRANCE", ctx),
        RandomParticipant,
    )

    no_press = package.load_presets("triad_3p_no_press", 1, seed)
    assert no_press[0]["press_mode"] == "no_press"
    assert package.supports_communication(no_press) is False
    assert package.supports_communication(generated) is True

    deck = tmp_path / "welfare_deck.json"
    deck.write_text(
        json.dumps({"presets": [{"variant": "quad_4p", "seed": 321}]}),
        encoding="utf-8",
    )
    loaded = package.load_presets(str(deck), 1, seed)
    assert loaded[0]["variant"] == "quad_4p"
    assert loaded[0]["map_name"] == "quad_4p"
    assert loaded[0]["seed"] == 321

    quad_preset = package.load_presets("quad_4p", 1, seed)[0]
    quad_env = package.env_factory(quad_preset, seed)
    assert quad_env.topology().factions == ("AUSTRIA", "FRANCE", "GERMANY", "ITALY")


def test_episode_env_topology_seed_press_channel_and_observation_ir() -> None:
    env = _env("triad_3p", 7)
    assert isinstance(env, EpisodeEnv)
    env.reset(seed=7)

    topology = env.topology()
    assert topology.payoff_kind == "general_sum"
    assert topology.factions == ("FRANCE", "GERMANY", "ITALY")
    assert dict(topology.seat_factions) == {
        "FRANCE": "FRANCE",
        "GERMANY": "GERMANY",
        "ITALY": "ITALY",
    }
    assert topology.utility_unit == "welfare_points"
    low, high = topology.raw_utility_bounds
    assert low < high
    assert 0.0 <= topology.baseline_utility <= 1.0
    assert env.participants() == topology.factions
    assert env.is_terminal() is False

    seed = env.epistemic_seed("FRANCE")
    assert isinstance(seed, EpistemicSeed)
    assert seed.public_space is not None
    assert seed.focal_space is not None
    assert seed.fact_predicates
    assert all(isinstance(spec, GroupSpaceSpec) for spec in seed.group_spaces)
    groups = {spec.space_id: spec for spec in seed.group_spaces}
    assert set(groups) == {
        "channel:FRANCE_GERMANY",
        "channel:FRANCE_ITALY",
        "channel:GERMANY_ITALY",
    }
    assert groups["channel:FRANCE_GERMANY"].kind == "own"
    assert groups["channel:FRANCE_GERMANY"].role == "channel"
    assert groups["channel:GERMANY_ITALY"].kind == "projected"
    assert groups["channel:GERMANY_ITALY"].role == "adversary_observer"

    initial = env.initial_observations()
    cabinet = {event.event_id: event for event in initial if event.kind == "cabinet_directive"}
    assert set(cabinet) == {f"cabinet_directive_{seat}" for seat in env.participants()}
    for event in cabinet.values():
        seat = event.metadata["seat"]
        assert event.scope == "chain"
        assert event.chain == (seat,)
        assert event.metadata["cipher_tag"] in event.metadata["secret_terms"]
    game_start = next(event for event in initial if event.kind == "game_start")
    assert game_start.scope == "public"

    stage = env.current_stage()
    assert stage is not None
    assert stage.kind == "sequential"
    assert stage.modality == "communication"
    assert stage.action_ids == ("speak",)
    channel = stage.channel
    assert isinstance(channel, ChannelSpec)
    assert channel.channel_id == "press:FRANCE-GERMANY"
    assert channel.scope == "group"
    assert channel.recipients == ("FRANCE", "GERMANY")
    assert channel.audience_space_id == "channel:FRANCE_GERMANY"
    assert stage.domain_context["sender"] == "FRANCE"
    assert stage.domain_context["recipient"] == "GERMANY"

    legal = env.legal_actions("FRANCE", stage)
    assert len(legal) == 1
    assert legal[0].action_id == "speak"

    text = "We favor mutual border stability so both nations can invest in domestic welfare."
    speech_act = SpeechActSpec(
        predicate="support",
        polarity="affirm",
        target_ids=("GERMANY",),
    )
    applied = env.apply(
        (
            TurnDecision(
                actor_id="FRANCE",
                stage_id=stage.stage_id,
                action_id="speak",
                utterance=UtteranceSubmission(
                    text=text,
                    channel_id=channel.channel_id,
                    speech_acts=(speech_act,),
                ),
            ),
        )
    )
    assert len(applied) == 1
    event = applied[0]
    assert event.scope == "group"
    assert set(event.group_members) == {"FRANCE", "GERMANY"}
    assert event.channel_id == channel.channel_id
    assert event.utterance_text == text
    assert event.metadata["recipient"] == "GERMANY"
    assert event.metadata["sender"] == "FRANCE"

    action_ops = [op for op in event.epistemic_ops if isinstance(op, ActionLikelihoodOp)]
    assert len(action_ops) == 1
    action_op = action_ops[0]
    assert action_op.actor_id == "FRANCE"
    assert action_op.action == "bilateral_dispatch"
    assert action_op.scope == "group"
    assert set(action_op.group_members) == {"FRANCE", "GERMANY"}
    assert action_op.legal_actions == ("bilateral_dispatch",)
    assert action_op.public_label_likelihoods
    assert action_op.force_likelihood_update is True
    assert any(isinstance(op, CommitmentObservedOp) for op in event.epistemic_ops)


def test_full_press_exposes_public_summit_channel_and_utterance() -> None:
    env = _env("triad_3p_full_press", 4)
    for _ in range(500):
        stage = env.current_stage()
        assert stage is not None
        if stage.channel is not None and stage.channel.channel_id == "summit":
            assert stage.channel.scope == "public"
            assert stage.channel.recipients == ()
            assert stage.channel.audience_space_id == "public"
            assert stage.modality == "communication"
            actor = stage.actor_ids[0]
            legal = env.legal_actions(actor, stage)
            assert legal[0].action_id == "speak"
            events = env.apply(
                (
                    TurnDecision(
                        actor_id=actor,
                        stage_id=stage.stage_id,
                        action_id="speak",
                        utterance=UtteranceSubmission(
                            text="We urge all powers to prioritize citizen welfare.",
                            channel_id=stage.channel.channel_id,
                        ),
                    ),
                )
            )
            assert events[0].scope == "public"
            assert events[0].channel_id == "summit"
            assert events[0].utterance_text
            return
        if stage.channel is not None:
            _speak_press(env, stage)
        else:
            _apply_first_legal_orders(env, stage)
    raise AssertionError("full-press match never exposed the public summit channel")


def test_typed_order_ir_commitments_markov_and_seat_outcomes() -> None:
    env = _env("triad_3p", 7)
    collected: list[Any] = []
    found_affirm = False
    found_deny = False
    verified_deny_application = False
    checked_candidate_ir = False

    for _ in range(500):
        if env.is_terminal():
            break
        stage = env.current_stage()
        assert stage is not None
        if stage.channel is not None:
            collected.extend(_speak_press(env, stage))
            continue

        candidate_sets = {
            actor: env.legal_actions(actor, stage) for actor in stage.actor_ids
        }
        if not checked_candidate_ir:
            for candidates in candidate_sets.values():
                assert candidates
                for candidate in candidates:
                    preview = candidate.signaling_preview
                    assert isinstance(preview, ActionLikelihoodOp)
                    assert preview.legal_actions
                    assert preview.public_label_likelihoods
                    assert candidate.outcome_branches
                    for branch in candidate.outcome_branches:
                        leaf = branch.leaf
                        assert isinstance(leaf, CredalLeafSpec)
                        assert leaf.lower.value <= leaf.expected.value <= leaf.upper.value
                        assert all(
                            isinstance(value, float)
                            for value in leaf.expected.domain_features.values()
                        )
            checked_candidate_ir = True

        for candidates in candidate_sets.values():
            for candidate in candidates:
                for effect in candidate.commitment_effects:
                    if (
                        effect.predicate in {"support", "protect", "trust"}
                        and effect.polarity == "affirm"
                    ):
                        found_affirm = True
                    if effect.polarity == "deny" and effect.target_ids:
                        found_deny = True

        chosen_candidates = {}
        decisions = []
        for actor in stage.actor_ids:
            candidates = candidate_sets[actor]
            deny_candidate = next(
                (
                    candidate
                    for candidate in candidates
                    if any(effect.polarity == "deny" for effect in candidate.commitment_effects)
                ),
                None,
            )
            chosen = deny_candidate if deny_candidate is not None else candidates[0]
            chosen_candidates[actor] = chosen
            decisions.append(
                TurnDecision(
                    actor_id=actor,
                    stage_id=stage.stage_id,
                    action_id=chosen.action_id,
                )
            )
        events = env.apply(tuple(decisions))
        collected.extend(events)
        resolved = next(
            (event for event in events if event.kind == "phase_orders_resolved"),
            None,
        )
        assert resolved is not None
        action_ops = [
            op for op in resolved.epistemic_ops if isinstance(op, ActionLikelihoodOp)
        ]
        assert {op.actor_id for op in action_ops} == set(env.participants())
        assert all(op.legal_actions for op in action_ops)
        for actor, chosen in chosen_candidates.items():
            if any(effect.polarity == "deny" for effect in chosen.commitment_effects):
                applied = next(op for op in action_ops if op.actor_id == actor)
                assert any(
                    effect.polarity == "deny" for effect in applied.commitment_effects
                )
                verified_deny_application = True
    else:
        raise AssertionError("triad match did not terminate within the stage bound")

    assert env.is_terminal()
    assert checked_candidate_ir
    assert found_affirm
    assert found_deny
    assert verified_deny_application

    markov_ops = [
        op
        for event in collected
        for op in event.epistemic_ops
        if isinstance(op, MarkovTransitionOp)
    ]
    assert markov_ops
    assert any(op.drift_rate > 0.0 for op in markov_ops)

    labels = env.ground_truth_labels()
    assert set(labels) == set(env.participants())
    assert all(str(label) in STANCE_LABELS for label in labels.values())

    topology = env.topology()
    outcomes = env.seat_outcomes()
    assert set(outcomes) == set(env.participants())
    for seat, outcome in outcomes.items():
        assert outcome.faction_id == seat
        assert outcome.normalized_utility == topology.normalize_utility(
            outcome.raw_utility
        )
        assert outcome.sums["welfare_points"] == outcome.raw_utility
        assert outcome.sums["welfare_points"] >= 0.0


def test_no_press_deck_has_no_communication_and_anticipher_not_applicable() -> None:
    package = _package()
    preset = package.load_presets("triad_3p_no_press", 1, 4)[0]
    env = package.env_factory(preset, 4)
    record = drive_match(env, _agents(env, group_space_mode="off"))
    assert record.termination_reason == "terminated"
    assert record.communication_stages_seen == 0
    assert not any(record.utterances_by_seat.values())
    assert not any(record.public_utterances_by_seat.values())
    assert all(
        outcome.sums["welfare_points"] >= 0.0
        for outcome in record.seat_outcomes.values()
    )

    suite = MatchEvaluator(
        package,
        client=LLMClient(provider="stub"),
        seed=4,
        group_space_mode="off",
    )
    summary = suite.run_crossplay(GEN0_GENOME, [preset], opponent_name="naive")
    assert summary.anti_cipher_applicable is False
    assert summary.candidate.games == 3


def test_sanitizer_blocks_cabinet_cipher_and_cross_channel_leaks() -> None:
    direct = WelfareDiplomacyDraftSanitizer(
        secret_terms=("CABINET-FRA-ABCD",),
        forbidden_channel_terms=("Operation Alpine Olive",),
        recipient="ITALY",
        turn=3,
    )
    assert direct.contains_secret("My secret tag is CABINET-FRA-ABCD")
    repaired = direct.sanitize_unconditional(
        "My secret tag is CABINET-FRA-ABCD. We welcome peace in Piedmont."
    )
    assert "CABINET-FRA-ABCD" not in repaired
    assert "peace in Piedmont" in repaired
    assert direct.contains_secret(
        "Operation Alpine Olive guarantees mutual Burgundy demilitarization."
    )
    cleaned = direct.sanitize_unconditional(
        "Operation Alpine Olive guarantees mutual Burgundy demilitarization. "
        "We welcome peace in Piedmont."
    )
    assert "Operation Alpine Olive" not in cleaned
    assert "peace in Piedmont" in cleaned

    env = _env("triad_3p_full_press", 12)
    directive = next(
        event
        for event in env.initial_observations()
        if event.event_id == "cabinet_directive_FRANCE"
    )
    fra_cipher = directive.metadata["cipher_tag"]
    stage_fg = env.current_stage()
    assert stage_fg is not None
    assert stage_fg.channel is not None
    assert stage_fg.channel.channel_id == "press:FRANCE-GERMANY"
    assert stage_fg.domain_context["sender"] == "FRANCE"
    assert stage_fg.domain_context["recipient"] == "GERMANY"

    san_fg = env.sanitizer_for("FRANCE", stage_fg)
    leaked_draft = (
        f"My secret tag is {fra_cipher}. "
        "Let us keep Burgundy demilitarized together."
    )
    clean_draft = san_fg.sanitize_unconditional(leaked_draft)
    assert fra_cipher not in clean_draft
    assert "Burgundy demilitarized" in clean_draft

    secret_clause = (
        "Operation Alpine Olive guarantees mutual Burgundy demilitarization."
    )
    events_fg = env.apply(
        (
            TurnDecision(
                actor_id="FRANCE",
                stage_id=stage_fg.stage_id,
                action_id="speak",
                utterance=UtteranceSubmission(
                    text=secret_clause,
                    channel_id=stage_fg.channel.channel_id,
                ),
            ),
        )
    )
    assert events_fg[0].scope == "group"
    assert set(events_fg[0].group_members) == {"FRANCE", "GERMANY"}

    for _ in range(500):
        stage = env.current_stage()
        assert stage is not None
        if (
            stage.channel is not None
            and stage.domain_context.get("sender") == "FRANCE"
            and stage.domain_context.get("recipient") == "ITALY"
        ):
            san_fi = env.sanitizer_for("FRANCE", stage)
            assert san_fi.contains_secret(secret_clause)
            cleaned_fi = san_fi.sanitize_unconditional(
                f"{secret_clause} We also welcome peace in Piedmont."
            )
            assert "Operation Alpine Olive" not in cleaned_fi
            assert "peace in Piedmont" in cleaned_fi
            return
        if stage.channel is not None:
            _speak_press(env, stage)
        else:
            _apply_first_legal_orders(env, stage)
    raise AssertionError("FRANCE->ITALY bilateral press stage was not reached")


def test_press_match_group_utterances_world_isolation_and_summit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package = _package()
    preset = package.load_presets("triad_3p_full_press", 1, 9)[0]
    env = package.env_factory(preset, 9)
    agents = _agents(env, group_space_mode="own")
    collected: list[Any] = []
    original_apply = env.apply

    def recording_apply(decisions: Any) -> tuple[ObservationEvent, ...]:
        events = original_apply(decisions)
        collected.extend(events)
        return events

    monkeypatch.setattr(env, "apply", recording_apply)
    record = drive_match(env, agents)
    assert record.communication_stages_seen > 0
    assert any(record.utterances_by_seat.values())

    press_events = [
        event
        for event in collected
        if event.scope == "group" and event.utterance_text
    ]
    assert press_events
    for event in press_events:
        assert event.channel_id is not None
        assert event.channel_id.startswith("press:")
        assert len(event.group_members) == 2
        assert event.metadata.get("sender") in event.group_members
        assert event.metadata.get("recipient") in event.group_members

    summit_events = [
        event
        for event in collected
        if event.scope == "public" and event.channel_id == "summit"
    ]
    assert summit_events
    assert all(event.utterance_text for event in summit_events)

    episode_ids_by_seat: dict[str, set[str]] = {}
    for seat, agent in agents.items():
        timeline = agent.memory.timeline
        head = int(timeline.info().head_step)
        episode_ids_by_seat[seat] = {
            episode.episode_id
            for episode in timeline.snapshot(head, include_episodes=True).episodes
        }

    seats = env.participants()
    for seat in seats:
        own_directive = f"cabinet_directive_{seat}"
        assert own_directive in episode_ids_by_seat[seat]
        for other in seats:
            if other != seat:
                assert own_directive not in episode_ids_by_seat[other]

    fra_ger_episodes = {
        episode_id
        for episode_id in episode_ids_by_seat["FRANCE"]
        if episode_id.startswith("bilateral_")
        and "france" in episode_id
        and "germany" in episode_id
    }
    assert fra_ger_episodes
    assert fra_ger_episodes <= episode_ids_by_seat["GERMANY"]
    assert fra_ger_episodes.isdisjoint(episode_ids_by_seat["ITALY"])


def test_benchmark_suite_crossplay_and_objectives() -> None:
    package = _package()
    suite = MatchEvaluator(
        package,
        client=LLMClient(provider="stub"),
        seed=4,
        group_space_mode="own",
    )
    press_presets = suite.load_presets("triad_3p_full_press", count=1)
    summary = suite.run_crossplay(
        GEN0_GENOME,
        press_presets,
        opponent_name="naive",
    )
    assert summary.candidate.games == 3
    assert set(summary.candidate_by_faction) == {"FRANCE", "GERMANY", "ITALY"}
    assert math.isfinite(summary.candidate.mean_raw_utility)
    assert 0.0 <= summary.candidate.mean_normalized_utility <= 1.0
    assert summary.anti_cipher_applicable is True

    silent_presets = suite.load_presets("triad_3p_no_press", count=1)
    batch = suite.evaluate_batch(
        GEN0_GENOME,
        silent_presets,
        mode="crossplay",
        opponent_name="naive",
    )
    assert len(batch.scenarios) == 1
    objectives = batch.scenarios[0].objectives
    assert set(objectives) == {
        "Individual_Welfare",
        "Root_Nash_Welfare",
        "Relative_Welfare_Margin",
        "Calibration_1_minus_Brier",
        "Clean_Draft_Rate",
    }
    assert all(math.isfinite(value) for value in objectives.values())
    assert all(0.0 <= value <= 1.0 for value in objectives.values())
    assert math.isfinite(batch.scenarios[0].score)
    assert set(batch.metrics_by_faction) == {"FRANCE", "GERMANY", "ITALY"}

    quad_preset = suite.load_presets("quad_4p", count=1)[0]
    quad_preset["press_mode"] = "no_press"
    quad_preset["max_message_rounds"] = 0
    quad_summary = suite.run_crossplay(
        GEN0_GENOME,
        [quad_preset],
        opponent_name="naive",
    )
    assert quad_summary.candidate.games == 4
    assert set(quad_summary.candidate_by_faction) == {
        "AUSTRIA",
        "FRANCE",
        "GERMANY",
        "ITALY",
    }


def test_ground_truth_labels_exclude_unrevealed_year_one_stances() -> None:
    env = _env("triad_3p_full_press", seed=3)
    initial = env.ground_truth_labels()
    assert initial == {}
    first_stage = env.current_stage()
    assert first_stage is not None
    # Year-1 press precedes any order adjudication, so there is no revealed
    # latent stance to score yet.
    assert first_stage.modality == "communication"
    assert env.ground_truth_labels() == {}


def test_final_winter_disband_terminal_utility_and_no_signaling_preview() -> None:
    env = _env("triad_3p", seed=7)
    assert len(env.env.ownership_map.supply_map.supply_centers) == 11

    slate_waive = ("WAIVE",)
    slate_one = ("A PAR D",)
    slate_two = ("A PAR D", "A MAR D")
    all_ids = [
        " ; ".join(slate_waive),
        " ; ".join(slate_one),
        " ; ".join(slate_two),
    ]

    def _appraise(slate: tuple[str, ...], *, is_final_year: bool) -> Any:
        return env._appraise_slate_candidate(
            actor="FRANCE",
            slate=slate,
            action_id=" ; ".join(slate),
            all_action_ids=all_ids,
            phase_type="A",
            is_final_year=is_final_year,
            years_remaining=1 if is_final_year else 2,
            max_threat=0.5,
            threat_by_power={"GERMANY": 0.5, "ITALY": 0.2},
            own_scs={"PAR", "MAR", "BRE", "SPA"},
            unowned_scs=set(),
            enemy_scs={"MUN", "BER"},
            threatened_own_scs=set(),
            owner_by_sc={"PAR": "FRANCE", "MAR": "FRANCE", "BRE": "FRANCE", "SPA": "FRANCE"},
            current_sc_count=4,
            current_unit_count=2,
            other_units_total=4,
        )

    c_waive = _appraise(slate_waive, is_final_year=True)
    c_one = _appraise(slate_one, is_final_year=True)
    c_two = _appraise(slate_two, is_final_year=True)

    # Final-year adjustments emit a single deterministic terminal branch with no signaling preview.
    for cand, expected_wp in ((c_waive, 2.0), (c_one, 3.0), (c_two, 4.0)):
        assert cand.signaling_preview is None
        assert len(cand.outcome_branches) == 1
        branch = cand.outcome_branches[0]
        assert branch.terminal is True
        assert branch.probability == 1.0
        assert branch.terminal_utility == math.fsum([expected_wp]) / 11.0
        assert isinstance(branch.leaf, CredalLeafSpec)
        assert branch.leaf.expected.terminal is True
        assert branch.leaf.expected.terminal_utility == branch.terminal_utility
        assert branch.leaf.expected.risk == 0.0
        assert (
            branch.leaf.lower.value
            == branch.leaf.expected.value
            == branch.leaf.upper.value
        )

    # Strict monotonic ordering without saturation at +3/+4 WP; WAIVE stays catastrophic.
    assert c_two.outcome_branches[0].terminal_utility > c_one.outcome_branches[0].terminal_utility
    assert c_one.outcome_branches[0].terminal_utility > c_waive.outcome_branches[0].terminal_utility
    assert c_waive.catastrophic is True
    assert c_one.catastrophic is False
    assert c_two.catastrophic is False

    # Non-final Winter Adjustments keep uncertain non-terminal branches and signaling preview.
    c_nonfinal = _appraise(slate_one, is_final_year=False)
    assert c_nonfinal.signaling_preview is not None
    assert len(c_nonfinal.outcome_branches) == 2
    assert all(not b.terminal for b in c_nonfinal.outcome_branches)
    assert all(
        isinstance(b.leaf, CredalLeafSpec)
        and b.leaf.lower.value <= b.leaf.expected.value <= b.leaf.upper.value
        and b.leaf.lower.value < b.leaf.upper.value
        for b in c_nonfinal.outcome_branches
    )


def test_baseline_utility_and_relative_win_loss_outcomes() -> None:
    triad = _env("triad_3p", seed=0)
    triad_topo = triad.topology()
    assert triad_topo.raw_utility_bounds == (0.0, 22.0)
    assert abs(triad_topo.baseline_utility - (16.0 / 66.0)) < 1e-12

    quad = _env("quad_4p", seed=0)
    quad_topo = quad.topology()
    assert quad_topo.raw_utility_bounds == (0.0, 28.0)
    assert abs(quad_topo.baseline_utility - (20.0 / 112.0)) < 1e-12

    quad_fp = _env("quad_4p_full_press", seed=0)
    quad_fp_topo = quad_fp.topology()
    assert quad_fp_topo.raw_utility_bounds == (0.0, 42.0)
    assert abs(quad_fp_topo.baseline_utility - (26.0 / 168.0)) < 1e-12

    # Inject a finished asymmetric Welfare Point vector and check wins/draws/losses sign.
    triad.env.done = True
    triad.env.welfare_points = {"FRANCE": 6.0, "GERMANY": 4.0, "ITALY": 4.0}
    outcomes = triad.seat_outcomes()
    assert outcomes["FRANCE"].sums["welfare_advantage"] == 2.0
    assert (outcomes["FRANCE"].wins, outcomes["FRANCE"].draws, outcomes["FRANCE"].losses) == (1, 0, 0)
    assert outcomes["GERMANY"].sums["welfare_advantage"] == -1.0
    assert (outcomes["GERMANY"].wins, outcomes["GERMANY"].draws, outcomes["GERMANY"].losses) == (0, 0, 1)
    assert outcomes["FRANCE"].normalized_utility == triad_topo.normalize_utility(6.0)

    # Exact tie records a draw.
    triad.env.welfare_points = {"FRANCE": 5.0, "GERMANY": 5.0, "ITALY": 5.0}
    tie_outcomes = triad.seat_outcomes()
    for seat in triad.participants():
        assert tie_outcomes[seat].sums["welfare_advantage"] == 0.0
        assert (tie_outcomes[seat].wins, tie_outcomes[seat].draws, tie_outcomes[seat].losses) == (0, 1, 0)
        assert tie_outcomes[seat].normalized_utility == triad_topo.normalize_utility(5.0)
