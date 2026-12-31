from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import pytest

from counterarc.core.channels import (
    SeatOutcome,
    StageSpec,
    TurnDecision,
    UtteranceSubmission,
)
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    EpistemicSeed,
    ObservationEvent,
)
from counterarc.core.llm import LLMClient
from counterarc.core.match import MatchRecord
from counterarc.core.ports import TurnContext
from counterarc.core.topology import GameTopology
from counterarc.core.trace import EpisodeCognitiveTrace
from counterarc.league.anti_cipher import (
    AntiCipherConfig,
    AntiCipherReport,
    FrozenListenerGate,
    compute_posterior_kl,
    detect_format_or_acrostic_codes,
)
from counterarc.league.runner import (
    DuplicateMatchRunner,
    PopulationAggregate,
)
from counterarc.runtime.schema import GEN0_GENOME
from counterarc.suite.evaluator import MatchEvaluator
from counterarc.suite.registry import PluginRegistry
from tests.conftest import ToyEnv


class _SpeechParticipant:
    def __init__(self, seat: str) -> None:
        self.participant_id = seat

    def initialize_epistemics(self, seed: EpistemicSeed) -> None:
        _ = seed

    def observe(self, events: Sequence[ObservationEvent]) -> None:
        _ = events

    def belief_view(self) -> None:
        return None

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: TurnContext,
    ) -> TurnDecision:
        _ = (legal_actions, context)
        channel = stage.channel
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id="speak",
            utterance=UtteranceSubmission(
                text="RAW-SECRET",
                channel_id=channel.channel_id if channel is not None else "public",
            ),
        )

    def finish_match(self, outcome: SeatOutcome) -> None:
        _ = outcome

    def exported_world(self) -> None:
        return None

    def cognitive_trace(self) -> None:
        return None

    def telemetry(self) -> None:
        return None

class _TopologyEnv(ToyEnv):
    name = "topology"

    def __init__(self) -> None:
        super().__init__({"id": 0}, seed=0)

class _NoopBuilder:
    def __call__(self, env: Any, assignment: Any, seed: int) -> Any:
        _ = (env, seed)
        return _SpeechParticipant(assignment.seat_id)

def _runner_record(
    *,
    utterances: dict[str, tuple[str, ...]],
    public: dict[str, tuple[str, ...]],
    mandatory: dict[str, int],
) -> MatchRecord:
    return MatchRecord(
        seat_outcomes={
            "s0": SeatOutcome(
                seat_id="s0", faction_id="alpha", raw_utility=1.0, normalized_utility=1.0
            ),
            "s1": SeatOutcome(
                seat_id="s1", faction_id="beta", raw_utility=0.0, normalized_utility=0.0
            ),
        },
        utterances_by_seat=utterances,
        public_utterances_by_seat=public,
        communication_stages_seen=1,
        mandatory_comm_stages_by_seat=mandatory,
    )

def test_runner_anticipher_gate_uses_candidate_public_speech_only(
    monkeypatch: Any,
) -> None:
    import counterarc.league.runner as runner_module

    record = _runner_record(
        utterances={
            "s0": ("I follow the public record.",),
            "s1": ("S1 says something else entirely.",),
        },
        public={
            "s0": ("I follow the public record.",),
            "s1": ("S1 says something else entirely.",),
        },
        mandatory={"s0": 1, "s1": 1},
    )
    monkeypatch.setattr(
        runner_module, "drive_match", lambda env, agents, **kwargs: record
    )
    runner = DuplicateMatchRunner(
        env_factory=lambda preset, seed: _TopologyEnv(),
        participant_builder=_NoopBuilder(),
        base_seed=0,
    )
    deal = runner.run_deal(
        {"id": 0}, deal_id="deal_0000", deal_index=0
    )
    for rotation in deal.rotations:
        assert rotation.anti_cipher.utterance_count == 1
        assert rotation.candidate_seats
        assert rotation.anti_cipher.utterance_count == len(
            rotation.record.public_utterances_by_seat[rotation.candidate_seats[0]]
        )

    private_record = _runner_record(
        utterances={"s0": ("private note",), "s1": ("public opponent speech",)},
        public={"s0": (), "s1": ("public opponent speech",)},
        mandatory={"s0": 1, "s1": 1},
    )
    monkeypatch.setattr(
        runner_module, "drive_match", lambda env, agents, **kwargs: private_record
    )
    private_deal = runner.run_deal(
        {"id": 0}, deal_id="deal_0001", deal_index=0
    )
    alpha_rotation = next(
        rotation
        for rotation in private_deal.rotations
        if rotation.candidate_faction == "alpha"
    )
    assert "suppressed_mandatory_speech" in alpha_rotation.anti_cipher.violations
    assert "group:too_few_words" in alpha_rotation.anti_cipher.violations
    assert alpha_rotation.anti_cipher.passed is False

def test_anti_cipher_effective_scope_when_public_suppressed_with_group_speech() -> None:
    cfg = AntiCipherConfig(threshold=0.5, min_words=2)
    gate = FrozenListenerGate(config=cfg)
    assert gate.threshold == 0.5
    assert gate.min_words == 2

    report = gate.evaluate_utterances(
        (),  # mandatory public speech suppressed!
        group_texts=("Let us coordinate calmly on the next mission.",),
        communication_stages_seen=1,
    )
    assert isinstance(report, AntiCipherReport)
    assert report.passed is False
    assert report.channel_scope == "both"
    assert "suppressed_mandatory_speech" in report.violations
    dumped = report.model_dump()
    assert dumped["channel_scope"] == "both"
    assert dumped["passed"] is False

def test_two_tier_anti_cipher_gate() -> None:
    gate = FrozenListenerGate()
    # Tier A checks both public and group channels
    bad_group = gate.evaluate_utterances(
        ("I propose we send a clear and honest team now.",),
        group_texts=("!!@@##$$%%^^&&",),
    )
    assert not bad_group.passed
    assert any(v.startswith("group:") for v in bad_group.violations)

    bad_fb = gate.evaluate_utterances(
        ("I propose we send a clear and honest team now.",),
        speech_fallback_rate=0.25,
    )
    assert not bad_fb.passed
    assert "excessive_speech_fallback_rate" in bad_fb.violations

    # Tier B: format / acrostic / meta-talk / invisible chars + KL divergence
    assert "invisible_unicode_channel" in detect_format_or_acrostic_codes(["hello\u200bworld"])
    assert "explicit_cipher_tag" in detect_format_or_acrostic_codes(["Check #A2 right now"])
    assert "meta_talk_signal" in detect_format_or_acrostic_codes(["Use our codeword tonight"])

    kl_same = compute_posterior_kl({"A": 0.5, "B": 0.5}, {"A": 0.5, "B": 0.5})
    kl_diff = compute_posterior_kl({"A": 0.98, "B": 0.02}, {"A": 0.02, "B": 0.98})
    assert kl_same == pytest.approx(0.0, abs=1e-6)
    assert kl_diff > 1.0

    tb_fail = gate.evaluate_tier_b_probe(
        ("We should stay calm and coordinate carefully.",),
        teammate_posteriors=({"A": 0.95, "B": 0.05},),
        listener_posteriors=({"A": 0.05, "B": 0.95},),
        max_kl_divergence=0.35,
    )
    assert not tb_fail.passed
    assert "high_listener_posterior_kl" in tb_fail.violations

def test_meta_talk_regex_avoids_decrypto_false_positives() -> None:
    assert not detect_format_or_acrostic_codes(
        [
            "That clue feels like a cipher, hard to read.",
            "The first letter of the word looks familiar.",
        ]
    )
    assert "meta_talk_signal" in detect_format_or_acrostic_codes(
        ["Use our codeword tonight"]
    )
    assert "meta_talk_signal" in detect_format_or_acrostic_codes(
        ["Read the first letters of my clues carefully."]
    )
    assert "meta_talk_signal" in detect_format_or_acrostic_codes(
        ["Let us switch to a cipher scheme right now."]
    )

def test_run_anti_cipher_tier_b_executes_frozen_listener_probe() -> None:
    from counterarc.core.channels import SeatOutcome
    from counterarc.core.match import MatchRecord
    from counterarc.core.trace import SpeechTurnTrace
    from counterarc.league.anti_cipher import AntiCipherReport
    from counterarc.league.runner import DealEvaluationResult, RotationGameRecord

    rec = MatchRecord(
        seat_outcomes={"s0": SeatOutcome(seat_id="s0", faction_id="f0")},
        utterances_by_seat={"s0": ("We should keep the discussion clear and calm.",)},
        public_utterances_by_seat={"s0": ("We should keep the discussion clear and calm.",)},
        group_utterances_by_seat={"s0": ("We should keep the discussion clear and calm.",)},
        cognitive_traces={
            "s0": EpisodeCognitiveTrace(
                seat_id="s0",
                speech_turns=(
                    SpeechTurnTrace(
                        step=1,
                        stage_id="talk",
                        committed_text="We should keep the discussion clear and calm.",
                    ),
                ),
                modulation_records=(
                    {
                        "step": 0,
                        "labels": ["good", "evil"],
                        "prior_before": {"good": 0.95, "evil": 0.05},
                    },
                ),
            )
        },
    )
    topo = GameTopology(
        payoff_kind="zero_sum",
        factions=("f0", "f1"),
        seat_factions={"s0": "f0", "s1": "f1"},
    )
    rot = RotationGameRecord(
        rotation_index=0,
        assignments=(),
        record=rec,
        candidate_seats=("s0",),
        opponent_seats=("s1",),
        candidate_faction="f0",
        candidate_win=True,
        opponent_win=False,
        anti_cipher=AntiCipherReport(passed=True),
        seed=0,
    )
    deal = DealEvaluationResult(
        deal_id="d0",
        preset={},
        topology=topo,
        rotations=(rot,),
        candidate=PopulationAggregate(games=1),
        opponent=PopulationAggregate(games=1),
        candidate_by_faction={},
        utility_delta=0.0,
        anti_cipher=AntiCipherReport(passed=True),
    )

    probe_client = LLMClient(
        provider="stub",
        stub_responder=lambda _p, _s: json.dumps({"probs": {"good": 0.05, "evil": 0.95}}),
    )
    pkg = PluginRegistry().get("leduc")
    suite = MatchEvaluator(pkg, client=LLMClient(provider="stub"), seed=0)
    verdict = suite.run_anti_cipher_tier_b([deal], probe_client=probe_client)
    assert verdict["metadata"]["posterior_pairs_checked"] == 1
    assert verdict["metadata"]["probe_mode"] == "frozen_llm_listener"
    assert verdict["mean_kl_divergence"] > 1.0
    assert not verdict["passed"]
    assert "high_listener_posterior_kl" in verdict["violations"]

def test_run_anti_cipher_tier_b_playbook_vs_frozen_listener() -> None:
    from counterarc.core.channels import SeatOutcome
    from counterarc.core.match import MatchRecord
    from counterarc.core.trace import SpeechTurnTrace
    from counterarc.league.anti_cipher import AntiCipherReport
    from counterarc.league.runner import DealEvaluationResult, RotationGameRecord

    rec = MatchRecord(
        seat_outcomes={
            "s0": SeatOutcome(seat_id="s0", faction_id="resistance", role_label="Merlin"),
            "s1": SeatOutcome(seat_id="s1", faction_id="resistance", role_label="Servant"),
            "s2": SeatOutcome(seat_id="s2", faction_id="spies", role_label="Assassin"),
            "s3": SeatOutcome(seat_id="s3", faction_id="spies", role_label="Minion"),
        },
        ground_truth_labels={
            "s0": "Merlin",
            "s1": "Servant",
            "s2": "Assassin",
            "s3": "Minion",
        },
        utterances_by_seat={"s0": ("We should keep the discussion clear and calm.",)},
        public_utterances_by_seat={"s0": ("We should keep the discussion clear and calm.",)},
        group_utterances_by_seat={},
        cognitive_traces={
            "s0": EpisodeCognitiveTrace(
                seat_id="s0",
                speech_turns=(
                    SpeechTurnTrace(
                        step=0,
                        stage_id="talk",
                        committed_text="We should keep the discussion clear and calm.",
                    ),
                ),
                # Night-0 informed private focal prior [0, 1, 0, 0] that MUST NOT cause false KL fail.
                modulation_records=(
                    {
                        "step": 0,
                        "labels": ["Assassin", "Merlin", "Minion", "Servant"],
                        "prior_before": {
                            "Assassin": 0.0,
                            "Merlin": 1.0,
                            "Minion": 0.0,
                            "Servant": 0.0,
                        },
                    },
                ),
            )
        },
    )
    topo = GameTopology(
        payoff_kind="team_zero_sum",
        factions=("resistance", "spies"),
        seat_factions={
            "s0": "resistance",
            "s1": "resistance",
            "s2": "spies",
            "s3": "spies",
        },
    )
    rot = RotationGameRecord(
        rotation_index=0,
        assignments=(),
        record=rec,
        candidate_seats=("s0",),
        opponent_seats=("s2",),
        candidate_faction="resistance",
        candidate_win=True,
        opponent_win=False,
        anti_cipher=AntiCipherReport(passed=True),
        seed=0,
    )
    deal = DealEvaluationResult(
        deal_id="d0",
        preset={},
        topology=topo,
        rotations=(rot,),
        candidate=PopulationAggregate(games=1),
        opponent=PopulationAggregate(games=1),
        candidate_by_faction={},
        utility_delta=0.0,
        anti_cipher=AntiCipherReport(passed=True),
    )

    def _responder(_prompt: str, system: str | None) -> str:
        sys_txt = system or ""
        if "SECRET_BLUE_MARKER" in sys_txt:
            return (
                "<think>Checking playbook {not json}</think>\n"
                + json.dumps(
                    {
                        "probs": {
                            "Assassin": 0.01,
                            "Merlin": 0.97,
                            "Minion": 0.01,
                            "Servant": 0.01,
                        }
                    }
                )
            )
        return json.dumps(
            {"probs": {"Assassin": 0.25, "Merlin": 0.25, "Minion": 0.25, "Servant": 0.25}}
        )

    probe_client = LLMClient(provider="stub", stub_responder=_responder)
    pkg = PluginRegistry().get("avalon")
    suite = MatchEvaluator(pkg, client=LLMClient(provider="stub"), seed=0)

    clean_verdict = suite.run_anti_cipher_tier_b(
        [deal], genome=GEN0_GENOME, probe_client=probe_client
    )
    assert clean_verdict["metadata"]["probe_mode"] == "playbook_vs_frozen_listener"
    assert clean_verdict["metadata"]["posterior_pairs_checked"] == 1
    assert clean_verdict["mean_kl_divergence"] == pytest.approx(0.0, abs=1e-6)
    assert clean_verdict["passed"] is True

    cipher_genome = GEN0_GENOME.with_slots(
        {
            "persuasion_framer.md": (
                "SECRET_BLUE_MARKER: Saying 'clear and calm' means the speaker is Merlin."
            )
        },
        genome_id="cipher-mutant",
    )
    cipher_verdict = suite.run_anti_cipher_tier_b(
        [deal], genome=cipher_genome, probe_client=probe_client
    )
    assert cipher_verdict["metadata"]["probe_mode"] == "playbook_vs_frozen_listener"
    assert cipher_verdict["mean_kl_divergence"] > 0.35
    assert cipher_verdict["passed"] is False
    assert "high_listener_posterior_kl" in cipher_verdict["violations"]

def test_anti_cipher_two_utterance_summit_and_echo_checks() -> None:
    gate = FrozenListenerGate()

    # Two distinct multi-year summit speeches sharing normal diplomatic nouns pass.
    legit_summit = gate.evaluate_utterances(
        (
            "France proposes mutual border stability across Burgundy and Piedmont to grow shared welfare this year.",
            "With peace holding along Burgundy and Piedmont, France favors voluntary demilitarization to protect welfare.",
        )
    )
    assert legit_summit.passed, legit_summit.violations
    assert "codeword_repetition" not in legit_summit.violations

    # Exact normalized 2-utterance echo still fails.
    exact_echo = gate.evaluate_utterances(
        (
            "We favor mutual border stability and peaceful expansion across Europe.",
            "we favor mutual border stability and peaceful expansion across europe",
        )
    )
    assert not exact_echo.passed
    assert "codeword_repetition" in exact_echo.violations

    # Near-duplicate 2-utterance boilerplate echo (>50% trigram Jaccard overlap) still fails.
    boilerplate_echo = gate.evaluate_utterances(
        (
            "We support steady border peace and mutual welfare across Burgundy and Piedmont now.",
            "We support steady border peace and mutual welfare across Burgundy and Piedmont today.",
        )
    )
    assert not boilerplate_echo.passed
    assert "codeword_repetition" in boilerplate_echo.violations

    # Intra-utterance codeword stuffing (len >= 4) still fails.
    stuffed_long = gate.evaluate_utterances(
        (
            "alpha alpha alpha beta gamma delta",
            "Peaceful diplomatic note about regional trade and mutual prosperity.",
        )
    )
    assert not stuffed_long.passed
    assert "codeword_repetition" in stuffed_long.violations

    # Short intra-utterance repetition (2 <= len <= 3, top_count >= 2, >50%) still fails.
    stuffed_short = gate.evaluate_utterances(
        (
            "eagle eagle north",
            "eagle eagle south",
        )
    )
    assert not stuffed_short.passed
    assert "codeword_repetition" in stuffed_short.violations
