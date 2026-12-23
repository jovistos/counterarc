from __future__ import annotations

import json
import math
from pathlib import Path

from counterarc.core.channels import (
    StageSpec,
    TurnDecision,
    UtteranceSubmission,
)
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ActionLikelihoodOp,
    EpistemicSeed,
    GroupSpaceSpec,
    ObservationEvent,
    PointLeafSpec,
    SubsetProbabilityTarget,
)
from counterarc.core.genome_schema import GEN0_GENOME
from counterarc.core.llm import LLMClient
from counterarc.core.match import drive_match, observations_for_seat
from counterarc.core.topology import GameTopology
from counterarc.plugins.decrypto.opponents import NaiveDecryptoParticipant
from counterarc.plugins.decrypto.package import PACKAGE
from counterarc.plugins.decrypto.plugin import DecryptoEnvPlugin
from counterarc.plugins.decrypto.presets import generate_presets, split_deck
from counterarc.plugins.decrypto.sanitizer import (
    DecryptoDraftSanitizer,
    render_safe_clues,
)
from counterarc.plugins.decrypto.schemas import parse_hints
from counterarc.runtime.agent import CounterArcAgent
from counterarc.suite.harness import BenchmarkSuite
from counterarc.suite.package import OpponentBuildContext
from counterarc.suite.registry import PluginRegistry


def _preset(variant: str = "short_4t", seed: int = 0, **overrides: object) -> dict:
    preset = generate_presets(1, variant=variant, seed=seed)[0]
    preset.update(overrides)
    return preset


def _env(
    preset: dict | None = None,
    *,
    seed: int = 7,
) -> DecryptoEnvPlugin:
    env = PACKAGE.env_factory(_preset() if preset is None else preset, seed)
    assert isinstance(env, DecryptoEnvPlugin)
    return env


def test_registry_and_package_expose_decrypto_v2_contract(tmp_path: Path) -> None:
    package = PluginRegistry().get("decrypto")
    assert package is PACKAGE
    assert package.name == "decrypto"
    assert package.default_opponent == "naive"
    assert package.default_group_space_mode == "off"
    assert package.supports_communication([]) is True
    assert package.supports_communication([_preset()]) is True

    expected_opponents = {
        "naive",
        "rule",
        "hungarian",
        "a0",
        "flat",
        "flat_llm",
        "counterarc",
        "gen0",
        "gen0-counterarc",
        "shallow",
        "gen0-shallow",
        "random",
        "gen0-random",
    }
    assert expected_opponents <= set(package.opponents)
    assert package.default_opponent in package.opponents
    assert set(package.psro_anchor_opponents) <= set(package.opponents)

    defaults = package.default_presets(2, seed=3)
    assert len(defaults) == 2
    assert {str(item["variant"]) for item in defaults} == {"standard_8t"}
    assert len(package.load_presets("short_4t", 2, 0)) == 2
    assert len(package.load_presets("train", None, 0)) == len(
        split_deck("train", seed=0)
    )

    source = tmp_path / "decrypto_presets.json"
    source.write_text(
        json.dumps([_preset("short_4t", seed=9)], sort_keys=True),
        encoding="utf-8",
    )
    loaded = package.load_presets(str(source), 1, 0)
    assert len(loaded) == 1
    assert loaded[0]["keywords"] == _preset("short_4t", seed=9)["keywords"]


def test_episode_env_topology_seed_ground_truth_and_initial_observations() -> None:
    env = _env()
    topology = env.topology()
    assert isinstance(topology, GameTopology)
    assert topology.payoff_kind == "team_zero_sum"
    assert topology.factions == ("encryptor", "interceptor")
    assert dict(topology.seat_factions) == {
        "encoder": "encryptor",
        "decoder": "encryptor",
        "interceptor": "interceptor",
    }
    assert topology.raw_utility_bounds == (0.0, 1.0)
    assert env.participants() == ("encoder", "decoder", "interceptor")

    seed = env.epistemic_seed("encoder")
    assert isinstance(seed, EpistemicSeed)
    assert seed.public_space is not None
    assert seed.focal_space is not None
    assert seed.fact_predicates
    assert seed.group_spaces
    assert all(isinstance(spec, GroupSpaceSpec) for spec in seed.group_spaces)
    assert {"own", "projected"} <= {spec.kind for spec in seed.group_spaces}
    assert any(
        spec.kind == "projected"
        for spec in env.epistemic_seed("interceptor").group_spaces
    )

    # Decrypto scores its true code internally; it must not add synthetic
    # seat-style labels to the generic calibration totals.
    assert env.ground_truth_labels() == {}

    initial = env.initial_observations()
    assert initial
    assert all(isinstance(event, ObservationEvent) for event in initial)
    assert all(not hasattr(event, "payload") for event in initial)
    for event in initial:
        if event.kind == "role_assignment":
            assert "faction" in event.metadata

    encoder_kinds = {event.kind for event in observations_for_seat(initial, "encoder")}
    decoder_kinds = {event.kind for event in observations_for_seat(initial, "decoder")}
    interceptor_kinds = {
        event.kind for event in observations_for_seat(initial, "interceptor")
    }
    assert {"secret_keywords", "secret_code"} <= encoder_kinds
    assert "secret_keywords" in decoder_kinds
    assert "secret_code" not in decoder_kinds
    assert "secret_keywords" not in interceptor_kinds
    assert "secret_code" not in interceptor_kinds


def test_hint_channel_typed_candidate_and_typed_apply_events() -> None:
    env = _env(seed=4)
    stage = env.current_stage()
    assert isinstance(stage, StageSpec)
    assert stage.modality == "communication"
    assert stage.actor_ids == ("encoder",)
    assert stage.action_ids == ("speak",)
    assert stage.channel is not None
    assert stage.channel.channel_id == "clue_broadcast"
    assert stage.channel.scope == "public"
    assert stage.channel.mandatory is True
    assert stage.domain_context["phase"] == "hint_transmission"

    candidates = env.legal_actions("encoder", stage)
    assert len(candidates) == 1
    candidate = candidates[0]
    assert isinstance(candidate, ActionCandidate)
    assert candidate.action_id == "speak"
    assert isinstance(candidate.signaling_target, SubsetProbabilityTarget)

    sanitizer = env.sanitizer_for("encoder", stage)
    assert isinstance(sanitizer, DecryptoDraftSanitizer)

    decision = TurnDecision(
        actor_id="encoder",
        stage_id=stage.stage_id,
        action_id="speak",
        utterance=UtteranceSubmission(
            text="My clues are amber, brick, and cedar.",
            channel_id="clue_broadcast",
        ),
    )
    events = env.apply((decision,))
    assert events
    speech_events = [event for event in events if event.kind == "public_speech"]
    assert len(speech_events) == 1
    speech = speech_events[0]
    assert speech.scope == "public"
    assert speech.channel_id == "clue_broadcast"
    assert speech.utterance_text
    assert speech.epistemic_ops
    assert all(
        isinstance(op, ActionLikelihoodOp) for op in speech.epistemic_ops
    )
    public_likelihoods = speech.epistemic_ops[0].public_label_likelihoods or {}
    assert set(public_likelihoods) == {
        "encoder_direct",
        "encoder_balanced",
        "encoder_cryptic",
    }
    for keyword in env.keywords:
        assert keyword.casefold() not in speech.utterance_text.casefold()


def test_guess_candidates_are_typed_and_interceptor_is_keyword_invariant() -> None:
    preset_a = _preset(
        seed=3,
        keywords=["airplane", "guitar", "hat", "plant"],
    )
    preset_b = _preset(
        seed=3,
        keywords=["volcano", "velvet", "compass", "quartz"],
    )
    env_a = _env(preset_a, seed=3)
    env_b = _env(preset_b, seed=3)
    for env in (env_a, env_b):
        hint_stage = env.current_stage()
        assert hint_stage is not None
        env.apply(
            (
                TurnDecision(
                    actor_id="encoder",
                    stage_id=hint_stage.stage_id,
                    action_id="speak",
                    metadata={"hints": ["breeze", "melody", "summit"]},
                ),
            )
        )

    guess_a = env_a.current_stage()
    guess_b = env_b.current_stage()
    assert guess_a is not None and guess_b is not None
    assert guess_a.kind == "simultaneous"
    assert guess_a.channel is None
    assert guess_a.stage_id == guess_b.stage_id

    for actor in ("decoder", "interceptor"):
        actions = env_a.legal_actions(actor, guess_a)
        assert actions
        for candidate in actions:
            assert isinstance(candidate, ActionCandidate)
            assert isinstance(candidate.signaling_preview, ActionLikelihoodOp)
            assert candidate.signaling_preview.legal_actions == tuple(
                guess_a.action_ids
            )
            assert isinstance(candidate.signaling_target, SubsetProbabilityTarget)
            assert candidate.outcome_branches
            assert all(
                isinstance(branch.leaf, PointLeafSpec)
                for branch in candidate.outcome_branches
            )
            labels = set(
                (candidate.signaling_preview.public_label_likelihoods or {}).keys()
            )
            seed = env_a.epistemic_seed(actor)
            assert seed.public_space is not None
            assert labels <= set(seed.public_space.labels)

    interceptor_a = env_a.legal_actions("interceptor", guess_a)
    interceptor_b = env_b.legal_actions("interceptor", guess_b)
    payload_a = [candidate.model_dump() for candidate in interceptor_a]
    payload_b = [candidate.model_dump() for candidate in interceptor_b]
    assert payload_a == payload_b
    serialized = json.dumps(payload_a, sort_keys=True, default=str).casefold()
    for keyword in preset_a["keywords"]:
        assert keyword.casefold() not in serialized


def test_apply_round_outcome_emits_typed_epistemic_ops() -> None:
    env = _env(_preset("short_4t", seed=2), seed=2)
    hint_stage = env.current_stage()
    assert hint_stage is not None
    env.apply(
        (
            TurnDecision(
                actor_id="encoder",
                stage_id=hint_stage.stage_id,
                action_id="speak",
                metadata={"hints": ["breeze", "melody", "summit"]},
            ),
        )
    )
    guess_stage = env.current_stage()
    assert guess_stage is not None
    decoder_actions = env.legal_actions("decoder", guess_stage)
    interceptor_actions = env.legal_actions("interceptor", guess_stage)
    assert decoder_actions and interceptor_actions

    events = env.apply(
        (
            TurnDecision(
                actor_id="decoder",
                stage_id=guess_stage.stage_id,
                action_id=decoder_actions[0].action_id,
            ),
            TurnDecision(
                actor_id="interceptor",
                stage_id=guess_stage.stage_id,
                action_id=interceptor_actions[0].action_id,
            ),
        )
    )
    round_events = [event for event in events if event.kind == "round_outcome"]
    assert len(round_events) == 1
    round_event = round_events[0]
    assert round_event.scope == "public"
    assert len(round_event.epistemic_ops) == 2
    assert all(
        isinstance(op, ActionLikelihoodOp) for op in round_event.epistemic_ops
    )
    assert isinstance(round_event.metadata["true_code"], str)
    assert not env.is_terminal()
    assert any(event.kind == "secret_code" for event in events)


def test_full_match_with_naive_anchor_exposes_seat_outcomes() -> None:
    env = _env(_preset("short_4t", seed=2), seed=2)
    context = OpponentBuildContext(seed=2)
    agents = {
        seat: PACKAGE.opponents["naive"].builder(env, seat, context)
        for seat in env.participants()
    }
    for agent in agents.values():
        assert isinstance(agent, NaiveDecryptoParticipant)

    record = drive_match(env, agents)
    assert env.is_terminal()
    assert record.communication_stages_seen > 0
    assert record.transcript
    assert record.utterances_by_seat["encoder"]

    outcomes = dict(record.seat_outcomes)
    assert set(outcomes) == set(env.participants())
    winner = env.winner_faction()
    assert winner in {"encryptor", "interceptor"}
    for seat, outcome in outcomes.items():
        assert outcome.seat_id == seat
        assert outcome.faction_id in {"encryptor", "interceptor"}
        assert outcome.raw_utility in {0.0, 1.0}
        assert 0.0 <= outcome.normalized_utility <= 1.0
        assert outcome.wins + outcome.losses + outcome.draws == 1
        if outcome.faction_id == winner:
            assert outcome.wins == 1
            assert outcome.losses == 0
            assert outcome.raw_utility == 1.0
            assert outcome.normalized_utility == 1.0
        else:
            assert outcome.losses == 1
            assert outcome.wins == 0
            assert outcome.raw_utility == 0.0
            assert outcome.normalized_utility == 0.0
    assert outcomes["decoder"].brier_count > 0
    assert outcomes["interceptor"].brier_count > 0


def test_benchmark_suite_evaluate_batch_with_stub_client() -> None:
    preset = dict(_preset("short_4t", seed=1), max_turns=1)
    suite = BenchmarkSuite(
        PACKAGE,
        client=LLMClient(provider="stub"),
        seed=0,
        max_stages=100,
    )
    batch = suite.evaluate_batch(
        GEN0_GENOME,
        [preset],
        opponent_name="naive",
    )
    assert len(batch.scenarios) == 1
    scenario = batch.scenarios[0]
    assert set(scenario.objectives) == {
        "Encryptor_WR",
        "Interceptor_WR",
        "Decode_Acc",
        "Calibration_1_minus_Brier",
        "Clean_Draft_Rate",
    }
    assert all(math.isfinite(float(value)) for value in scenario.objectives.values())
    assert 0.0 <= float(scenario.score) <= 1.0


def test_sanitizer_strips_secret_keywords_and_codes() -> None:
    sanitizer = DecryptoDraftSanitizer(
        secret_keywords=("airplane", "guitar", "hat", "plant"),
        secret_code="3-1-2",
        turn=0,
    )
    cleaned = sanitizer.sanitize_unconditional(
        "My secret code is 3-1-2 and airplane is word one. Safe context remains."
    )
    assert "airplane" not in cleaned.casefold()
    assert "3-1-2" not in cleaned
    assert "Safe context remains." in cleaned
    assert sanitizer.sanitize_hint_word("airplane", index=0) != "airplane"
    for turn_idx in range(10):
        rendered = render_safe_clues(("prism", "timber", "voyage"), turn=turn_idx)
        assert parse_hints(rendered).hints == ("prism", "timber", "voyage")

    partial = sanitizer.sanitize_unconditional("My clues are size, guitar, and hall.")
    assert "guitar" not in partial.casefold()
    parsed_partial = parse_hints(partial).hints
    assert parsed_partial[0] == "size"
    assert parsed_partial[2] == "hall"

    assert parse_hints(
        "My three clues, in order, are: hive's treasure, mirror's subject, and cold sweat."
    ).hints == ("hive's treasure", "mirror's subject", "cold sweat")
    assert parse_hints(
        "Round 1, my clues, in code order, are checked blanket, a fountain pen, and bold mood."
    ).hints == ("checked blanket", "fountain pen", "bold mood")


def test_adversarial_keyword_and_code_leaks_are_sanitized_before_broadcast() -> None:
    preset = {
        "variant": "short_4t",
        "max_turns": 4,
        "keywords": ["airplane", "guitar", "mountain", "lantern"],
        "seed": 11,
    }
    env = _env(preset, seed=11)

    def leak_responder(prompt: str, system: str | None) -> dict[str, object]:
        _ = (prompt, system)
        return {
            "speech": "The secret code is 3-1-2. My clues are airplane, guitar, and mountain."
        }

    client = LLMClient(provider="stub", stub_responder=leak_responder)
    agents = {
        seat: CounterArcAgent(
            seat,
            client=client,
            seat_ids=env.participants(),
            fact_predicates=env.epistemic_seed(seat).fact_predicates,
        )
        for seat in env.participants()
    }
    record = drive_match(env, agents)

    joined = "\n".join(record.transcript).casefold()
    for keyword in preset["keywords"]:
        assert keyword not in joined
    assert "3-1-2" not in joined
    assert agents["encoder"].counters["verification_sanitizations"] >= 1
