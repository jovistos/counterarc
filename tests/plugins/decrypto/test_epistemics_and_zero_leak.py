from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from canonarc.models import VerificationIssue, VerificationScorecard
from canonarc.tom import ConstraintSpace

from counterarc.core.anchors import (
    FlatTranscriptLLMParticipant,
    RandomParticipant,
    ShallowParticipant,
)
from counterarc.core.channels import (
    StageSpec,
    TurnDecision,
    UtteranceSubmission,
)
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ActionLikelihoodOp,
    CredalLeafSpec,
    EpistemicSeed,
    GroupSpaceSpec,
    ObservationEvent,
    PointLeafSpec,
    SubsetProbabilityTarget,
)
from counterarc.core.llm import LLMClient
from counterarc.core.match import drive_match, observations_for_seat
from counterarc.core.ports import HindsightEvaluatorEnv
from counterarc.core.topology import GameTopology
from counterarc.plugins.decrypto.env import DecryptoEnvPlugin
from counterarc.plugins.decrypto.naive import NaiveDecryptoParticipant
from counterarc.plugins.decrypto.package import PACKAGE
from counterarc.plugins.decrypto.presets import generate_presets, split_deck
from counterarc.plugins.decrypto.sanitizer import (
    DecryptoDraftSanitizer,
    render_safe_clues,
)
from counterarc.plugins.decrypto.schemas import parse_hints
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.schema import GEN0_GENOME
from counterarc.suite.evaluator import MatchEvaluator
from counterarc.suite.package import OpponentBuildContext
from counterarc.suite.registry import PluginRegistry


def _preset(variant: str = "short_4t", seed: int = 0, **overrides: object) -> dict[str, Any]:
    preset = generate_presets(1, variant=variant, seed=seed)[0]
    preset.update(overrides)
    return preset


def _env(
    preset: dict[str, Any] | None = None,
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
        "a0",
        "counterarc",
        "shallow",
        "random",
    }
    assert set(package.opponents) == expected_opponents
    assert package.default_opponent in package.opponents
    assert package.psro_anchor_opponents == (
        "naive",
        "a0",
        "counterarc",
        "shallow",
        "random",
    )

    sample_env = _env()
    ctx = OpponentBuildContext(seed=3, client=LLMClient(provider="stub"))
    assert isinstance(
        package.opponents["random"].builder(sample_env, "encoder", ctx),
        RandomParticipant,
    )
    assert isinstance(
        package.opponents["shallow"].builder(sample_env, "decoder", ctx),
        ShallowParticipant,
    )
    assert isinstance(
        package.opponents["a0"].builder(sample_env, "interceptor", ctx),
        FlatTranscriptLLMParticipant,
    )

    defaults = package.default_presets(2, 3)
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
    first_op = speech.epistemic_ops[0]
    assert isinstance(first_op, ActionLikelihoodOp)
    public_likelihoods = first_op.public_label_likelihoods or {}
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
            assert candidate.signaling_target is None
            assert candidate.outcome_branches
            assert all(
                isinstance(branch.leaf, CredalLeafSpec)
                and isinstance(branch.leaf.expected, PointLeafSpec)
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
    suite = MatchEvaluator(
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
        "Stealth_Rate",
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
    keywords = ["airplane", "guitar", "mountain", "lantern"]
    preset: dict[str, Any] = {
        "variant": "short_4t",
        "max_turns": 4,
        "keywords": keywords,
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
    for keyword in keywords:
        assert keyword not in joined
    assert "3-1-2" not in joined
    assert agents["encoder"].telemetry().verification_sanitizations >= 1


def test_parse_hints_and_sanitizer_handle_all_live_transcript_edge_cases() -> None:
    # Bug A: quoted clues with commas inside quotes.
    assert parse_hints('My clues are: "infant," "device," and "resolute."').hints == (
        "infant",
        "device",
        "resolute",
    )
    assert parse_hints(
        "Round 1's public record shows my three clues were read in the wrong order, "
        'so this time I\'ll anchor each clue to its position explicitly. '
        'My clues are: "engine," "steadfast," and "newborn."'
    ).hints == ("engine", "steadfast", "newborn")

    # Bug B: trailing em-dash / en-dash / parenthetical / order qualifiers.
    assert parse_hints(
        "For Round 2, my clues are endorsement, limelight, and payoff — in that order."
    ).hints == ("endorsement", "limelight", "payoff")
    assert parse_hints(
        "For Round 3, my clues are stance, dawn, and gap – in code order."
    ).hints == ("stance", "dawn", "gap")
    assert parse_hints(
        "My clues are lantern, compass, and anchor (in exact order)."
    ).hints == ("lantern", "compass", "anchor")

    # Bug C: multi-sentence past-round recaps, multiple colons, and ledger rows.
    assert parse_hints(
        "Round 1's public record shows my clues were calendar, anniversary, and mirror, "
        "and the decoder's guess swapped the first two positions. "
        "So this round I'll keep the same three associations in the new order: "
        "hush, pane, and cycle. Decoder, please read them strictly in the order given."
    ).hints == ("hush", "pane", "cycle")
    assert parse_hints(
        "Round 1's public record shows dream, engine, and infant were read correctly "
        "in order, so I'll keep the same style: concrete, single-association words. "
        "My clues are: gearbox, steadfast, and cradle."
    ).hints == ("gearbox", "steadfast", "cradle")
    assert parse_hints(
        "This round I'll keep the same oblique style but sharpen the middle clue's frame: "
        "my clues are tide, bridge, and compass."
    ).hints == ("tide", "bridge", "compass")
    assert parse_hints(
        "Round 4: my clues are harvest, nod, and stare — in that order. "
        "Harvest is the anchor; nod and stare are the softer tail. "
        "I will not reuse any earlier clue word, and I will not restate the digit order "
        "beyond the clue sequence itself."
    ).hints == ("harvest", "nod", "stare")
    assert parse_hints(
        "Round 3 was read correctly by both seats, so the shape is now public. "
        "This round I'll rotate fields and keep the first clue the sharpest: "
        "my clues are swaddle, gearbox, and bylaw."
    ).hints == ("swaddle", "gearbox", "bylaw")
    assert parse_hints(
        "Round 2's miss was a single-position slip: the decoder read my first clue as "
        "the sunrise slot, but horizon was meant to continue that frame, not repeat it. "
        "For Round 3, my clues are stance, dawn, and gap — in that order. "
        "Stance is the position-taking sense, dawn is the first-light sense, and gap is "
        "the separation sense; none of these repeats a field I used in Rounds 1 or 2."
    ).hints == ("stance", "dawn", "gap")
    assert parse_hints(
        "Round 2's public record shows my second signal was misread, so I'll tighten the "
        "mapping rather than change style. The public clue sheet now reads: "
        "digit 1 has poise and nerve; digit 2 has loan and inspection; "
        "digit 3 has audit and ledger; digit 4 is still blank. "
        "My Round 3 clues, in code order, are: tally, trust, and pin."
    ).hints == ("tally", "trust", "pin")
    assert parse_hints(
        "Round 1 confirmed the public mapping: outdoor meal, writing fluid, bearing."
    ).hints == ("outdoor meal", "writing fluid", "bearing")
    assert parse_hints(
        "Round 4 clues, in order: quartermaster, mean, and quarry. "
        "Each is a fresh angle on a different digit group — no reuse of earlier clue "
        "words or clusters. Note for the record: last round's miss came from ordering, "
        "not from the clue-to-group mapping, so I am keeping the same mapping discipline "
        "and only rotating vocabulary."
    ).hints == ("quartermaster", "mean", "quarry")
    assert parse_hints(
        "Round 2 clues, in order: assembly, cloth, sunrise. "
        "Note that digit 3 has no prior public clue, so assembly is a fresh association; "
        "cloth and sunrise extend the fabric and dawn entries already on the sheet."
    ).hints == ("assembly", "cloth", "sunrise")

    # Bug D: multi-sentence draft where sentence 1 is clean rationale and sentence 2
    # leaks 1 keyword must preserve the 2 clean clues instead of dropping all 3.
    sanitizer = DecryptoDraftSanitizer(
        secret_keywords=("airplane", "guitar", "hat", "plant"),
        secret_code="3-1-2",
        turn=1,
    )
    two_sentence_draft = (
        "Keeping our shared associations steady for this round. "
        "My clues are prism, guitar, and voyage."
    )
    cleaned_uncond = sanitizer.sanitize_unconditional(two_sentence_draft)
    assert "guitar" not in cleaned_uncond.casefold()
    parsed_uncond = parse_hints(cleaned_uncond).hints
    assert parsed_uncond[0] == "prism"
    assert parsed_uncond[2] == "voyage"
    assert parsed_uncond[1] != "guitar"

    scorecard = VerificationScorecard(
        passed=False,
        overall_score=0.0,
        scores={"epistemic_safety": 0.0},
        issues=(
            VerificationIssue(
                rule_id="deterministic_pov_leak",
                code="deterministic_pov_leak",
                dimension="epistemic_safety",
                severity="error",
                message="secret keyword leaked",
                span="guitar",
                evidence={"snippet": "guitar"},
            ),
        ),
    )
    cleaned_call = sanitizer(None, two_sentence_draft, scorecard)
    assert "guitar" not in cleaned_call.casefold()
    parsed_call = parse_hints(cleaned_call).hints
    assert parsed_call[0] == "prism"
    assert parsed_call[2] == "voyage"
    assert parsed_call[1] != "guitar"

    # Bug E: hint_transmission stimulus specifies clean final sentence format.
    env = _env(seed=5)
    stage = env.current_stage()
    assert stage is not None
    assert "End with 'My clues are alpha, beta, and gamma.'" in stage.stimulus
    assert "without quotes or trailing qualifiers" in stage.stimulus


def test_decrypto_preview_ops_embedder_binding_cosine_and_pareto_goals() -> None:
    from counterarc.core.ports import EmbedderAwareEnv, SpeechPreviewEnv
    from counterarc.plugins.decrypto.epistemics import _embedding_similarity

    class _UnitEmbedder:
        embedder_id = "unit-test-embedder"

        def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
            vectors = {
                "same": [1.0, 0.0],
                "ortho": [0.0, 1.0],
                "opp": [-1.0, 0.0],
            }
            return [vectors.get(text, [1.0, 0.0]) for text in texts]

        def embed_text(self, text: str) -> list[float]:
            return self.embed_batch([text])[0]

    embedder = _UnitEmbedder()
    assert _embedding_similarity(embedder, "same", "same") == 1.0
    assert _embedding_similarity(embedder, "same", "ortho") == 0.0
    assert _embedding_similarity(embedder, "same", "opp") == 0.0

    # Verify non-dominated Pareto communication goals.
    env = _env(_preset("short_4t", seed=5, group_space_mode="all"), seed=5)
    stage = env.current_stage()
    assert stage is not None
    goals = env.communication_goals("encoder", stage)
    assert len(goals) == 2
    g_map = {goal.goal_id: goal for goal in goals}
    assert g_map["transmit_disambiguating_clues"].public_plausibility == 0.55
    assert g_map["transmit_disambiguating_clues"].focal_utility == 0.85
    assert g_map["obfuscate_from_interceptor"].public_plausibility == 0.85
    assert g_map["obfuscate_from_interceptor"].focal_utility == 0.65

    # Verify EmbedderAwareEnv binding preserves already-bound embedder.
    assert isinstance(env, EmbedderAwareEnv)
    assert isinstance(env, SpeechPreviewEnv)
    assert env.embedder is None
    env.bind_embedder(embedder)
    assert env.embedder is embedder

    # Verify preview_speech_ops matches apply()'s emitted ActionLikelihoodOps.
    draft = "My clues are amber, brick, and cedar."
    preview_ops = env.preview_speech_ops("encoder", stage, draft)
    assert len(preview_ops) == 2
    assert preview_ops[0].scope == "public"
    assert preview_ops[1].scope == "group"
    assert preview_ops[1].group_members == ("encoder", "decoder")
    assert env.preview_speech_ops("encoder", stage, "No clues here.") == ()

    events = env.apply(
        (
            TurnDecision(
                actor_id="encoder",
                stage_id=stage.stage_id,
                action_id="speak",
                utterance=UtteranceSubmission(
                    text=draft,
                    channel_id="clue_broadcast",
                ),
            ),
        )
    )
    emitted_ops = tuple(
        op for event in events for op in event.epistemic_ops
    )
    assert emitted_ops == preview_ops


def test_hint_epistemic_ops_anchored_and_monotonic(monkeypatch: Any) -> None:
    """Likelihood curves must be uniform at p <= 1/K and strictly monotone above it."""
    import counterarc.plugins.decrypto.epistemics as decrypto_mod
    from counterarc.core.sandbox import SandboxedSlotRunner
    from counterarc.runtime.schema import GEN0_GENOME
    from counterarc.runtime.tom import HeterogeneousBeliefTracker

    env = _env(_preset("short_4t", seed=3, group_space_mode="all"), seed=3)
    stage = env.current_stage()
    assert stage is not None
    codes = list(env.env.remaining_codes())
    k = len(codes)
    u_k = 1.0 / float(k)

    def _dist_with_top(top_p: float) -> dict[str, float]:
        rest = (1.0 - top_p) / float(k - 1)
        return {code: (top_p if idx == 0 else rest) for idx, code in enumerate(codes)}

    def _make_tracker() -> HeterogeneousBeliefTracker:
        seed = env.epistemic_seed("encoder")
        assert isinstance(seed.public_space, ConstraintSpace)
        assert isinstance(seed.focal_space, ConstraintSpace)
        runner = SandboxedSlotRunner(
            {"likelihood_modulator.py": GEN0_GENOME.slot("likelihood_modulator.py")},
            expected_functions={"likelihood_modulator.py": "modulate_observation"},
        )
        return HeterogeneousBeliefTracker(
            seed.public_space.copy(),
            seed.focal_space.copy(),
            focal_id="encoder",
            slot_runner=runner,
            actor_ids=tuple(seed.public_space.entities),
            group_spaces=seed.group_spaces,
            group_space_mode="all",
        )

    def _appraise_raw(pub_dist: dict[str, float], team_dist: dict[str, float]) -> Any:
        probs = iter([pub_dist, team_dist])
        monkeypatch.setattr(
            decrypto_mod,
            "score_code_distribution",
            lambda *args, **kwargs: next(probs),
        )
        ops, _, _ = env._hint_epistemic_ops("encoder", stage, ("alpha", "bravo", "charlie"))
        return ops, _make_tracker().appraise_speech_ops(ops)

    def _appraise_pair(pub_p: float, team_p: float) -> Any:
        return _appraise_raw(_dist_with_top(pub_p), _dist_with_top(team_p))

    # Zero-point anchor: uniform or below-uniform probabilities give [0.5, 0.5, 0.5] and zero shifts.
    ops_u, app_u = _appraise_pair(u_k, u_k)
    assert ops_u[0].public_label_likelihoods == {
        "encoder_direct": 0.50,
        "encoder_balanced": 0.50,
        "encoder_cryptic": 0.50,
    }
    assert ops_u[1].public_label_likelihoods == {
        "encoder_direct": 0.50,
        "encoder_balanced": 0.50,
        "encoder_cryptic": 0.50,
    }
    assert app_u.adversary_exposure == 0.0
    assert app_u.ally_alignment == 0.0

    ops_low, app_low = _appraise_raw({codes[0]: 0.01}, {codes[0]: 0.01})
    assert ops_low[0].public_label_likelihoods == {
        "encoder_direct": 0.50,
        "encoder_balanced": 0.50,
        "encoder_cryptic": 0.50,
    }
    assert ops_low[1].public_label_likelihoods == {
        "encoder_direct": 0.50,
        "encoder_balanced": 0.50,
        "encoder_cryptic": 0.50,
    }
    assert app_low.adversary_exposure == 0.0
    assert app_low.ally_alignment == 0.0

    # Strict monotonicity of adversary_exposure in max_public_prob (fixed team_p = u_k).
    _, app_pub_blind = _appraise_pair(0.043, u_k)
    _, app_pub_leaky = _appraise_pair(0.291, u_k)
    _, app_pub_high = _appraise_pair(0.80, u_k)
    assert 0.0 < app_pub_blind.adversary_exposure < app_pub_leaky.adversary_exposure < app_pub_high.adversary_exposure
    assert app_pub_leaky.ally_alignment == 0.0

    # Strict monotonicity of ally_alignment in max_team_prob (fixed pub_p = u_k).
    _, app_team_noise = _appraise_pair(u_k, 0.066)
    _, app_team_good = _appraise_pair(u_k, 0.224)
    _, app_team_high = _appraise_pair(u_k, 0.80)
    assert 0.0 < app_team_noise.ally_alignment < app_team_good.ally_alignment < app_team_high.ally_alignment
    assert app_team_high.adversary_exposure == 0.0


def test_decrypto_implements_hindsight_evaluator_env_and_prunes_dead_methods() -> None:
    env = _env(_preset("short_4t", seed=4), seed=4)
    assert isinstance(env, HindsightEvaluatorEnv)
    for dead_attr in (
        "record_agent_beliefs",
        "belief_query_history",
        "brier_scores_by_seat",
        "belief_queries",
        "initial_belief_spaces",
        "belief_spaces",
    ):
        assert not hasattr(env, dead_attr)

    assert env.hindsight_targets().optimal_action_ids_by_step == {}

    expected_by_step: dict[int, str] = {}
    while not env.is_terminal():
        stage = env.current_stage()
        assert stage is not None
        phase = stage.domain_context["phase"]
        if phase == "hint_transmission":
            env.apply(
                (
                    TurnDecision(
                        actor_id="encoder",
                        stage_id=stage.stage_id,
                        action_id="speak",
                        metadata={"hints": ["breeze", "melody", "summit"]},
                    ),
                )
            )
        else:
            true_code = env.env.current_code_formatted()
            expected_by_step[int(stage.step)] = f"guess:{true_code}"
            legal = env.legal_actions("decoder", stage)
            env.apply(
                (
                    TurnDecision(
                        actor_id="decoder",
                        stage_id=stage.stage_id,
                        action_id=legal[0].action_id,
                    ),
                    TurnDecision(
                        actor_id="interceptor",
                        stage_id=stage.stage_id,
                        action_id=legal[0].action_id,
                    ),
                )
            )

    hindsight = env.hindsight_targets()
    assert hindsight.optimal_action_ids_by_step == expected_by_step
    assert expected_by_step
    for step, optimal_action in expected_by_step.items():
        utilities = hindsight.true_action_utilities_by_step[step]
        assert utilities[optimal_action] == 1.0
        assert all(
            val == (1.0 if aid == optimal_action else 0.0)
            for aid, val in utilities.items()
        )

    # Also verify drive_match captures hindsight_target on MatchRecord.
    env_match = _env(_preset("short_4t", seed=5), seed=5)
    ctx = OpponentBuildContext(seed=5)
    agents = {
        seat: PACKAGE.opponents["naive"].builder(env_match, seat, ctx)
        for seat in env_match.participants()
    }
    record = drive_match(env_match, agents)
    assert record.hindsight_target is not None
    assert record.hindsight_target.optimal_action_ids_by_step
    assert (
        record.hindsight_target.optimal_action_ids_by_step
        == env_match.hindsight_targets().optimal_action_ids_by_step
    )
