from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from canonarc.extractors import JsonCompletionClient, TokenUsage

from counterarc.core.channels import SeatOutcome, StageSpec, TurnDecision
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    BeliefView,
    EpistemicSeed,
    GoalOption,
    ObservationEvent,
)
from counterarc.core.llm import (
    BudgetExhaustedError,
    CachedEmbedder,
    ComputeBudget,
    LLMClient,
    build_embedder,
    build_llm_client,
)
from counterarc.core.match import MatchDriver, drive_match
from counterarc.core.ports import (
    BaseParticipantMixin,
    Embedder,
    TurnContext,
)
from counterarc.core.topology import GameTopology
from counterarc.plugins.leduc.env import LeducEnvPlugin
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.schema import (
    GEN0_GENOME,
)
from counterarc.suite.evaluator import MatchEvaluator
from counterarc.suite.registry import PluginRegistry
from tests.conftest import ToyEnv


def test_compute_budget_enforces_call_and_token_limits() -> None:
    client = LLMClient("stub")
    call_budget = ComputeBudget(max_calls=1)
    with client.session(call_budget):
        client.call_json_api("first call")
        with pytest.raises(BudgetExhaustedError, match="call limit"):
            client.call_json_api("second call")

    tok_budget = ComputeBudget(max_tokens=5)
    with client.session(tok_budget):
        client.call_json_api("a" * 80)
        with pytest.raises(BudgetExhaustedError, match="token limit"):
            client.call_json_api("should fail")

def test_openai_provider_loads_dotenv_and_base_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENAI_API_KEY=sk-test-dotenv\nOPENAI_BASE_URL=https://example.invalid/v1\n",
        encoding="utf-8",
    )
    client = LLMClient("openai", dotenv_path=str(env_file))
    assert client._extractor is not None
    assert client._extractor.api_key == "sk-test-dotenv"
    assert client._extractor.base_url == "https://example.invalid/v1"

def test_leduc_table_talk_gives_both_players_a_turn_per_round() -> None:
    from counterarc.core.channels import TurnDecision, UtteranceSubmission

    env = LeducEnvPlugin(seed=7, table_talk=True)
    talkers: list[str] = []
    for _ in range(6):
        stage = env.current_stage()
        if stage is None:
            break
        if int(stage.domain_context.get("round", 0)) > 0:
            break
        actor = stage.actor_ids[0]
        if stage.modality == "communication":
            talkers.append(actor)
            env.apply(
                (
                    TurnDecision(
                        actor_id=actor,
                        stage_id=stage.stage_id,
                        action_id="speak",
                        utterance=UtteranceSubmission(
                            text="Checking the pot.", channel_id="table_talk"
                        ),
                    ),
                )
            )
        else:
            action = "check" if "check" in stage.action_ids else "call"
            env.apply(
                (
                    TurnDecision(
                        actor_id=actor,
                        stage_id=stage.stage_id,
                        action_id=action,
                    ),
                )
            )
    assert len(talkers) == 2
    assert set(talkers) == {"player_0", "player_1"}

def _close(agent: CounterArcAgent) -> None:
    world = agent.exported_world()
    if world is not None:
        world.close()

def test_communication_stages_emit_utterances_and_silent_stages_do_not() -> None:
    talk_env = ToyEnv({"id": 0, "talk": True}, seed=0)
    talk_agent = CounterArcAgent("s0", seat_ids=talk_env.participants())
    talk_agent.initialize_epistemics(talk_env.epistemic_seed("s0"))
    try:
        talk_stage = talk_env.current_stage()
        assert talk_stage is not None
        assert talk_stage.channel is not None
        talk_decision = talk_agent.decide(
            talk_stage,
            talk_env.legal_actions("s0", talk_stage),
            context=TurnContext(step=talk_stage.step, participants=talk_env.participants()),
        )
        assert talk_decision.utterance is not None
        assert talk_decision.utterance.text
        assert talk_decision.utterance.channel_id == talk_stage.channel.channel_id
    finally:
        _close(talk_agent)

    silent_env = ToyEnv({"id": 0, "talk": False}, seed=0)
    silent_agent = CounterArcAgent("s0", seat_ids=silent_env.participants())
    silent_agent.initialize_epistemics(silent_env.epistemic_seed("s0"))
    try:
        silent_stage = silent_env.current_stage()
        assert silent_stage is not None
        assert silent_stage.channel is None
        silent_decision = silent_agent.decide(
            silent_stage,
            silent_env.legal_actions("s0", silent_stage),
            context=TurnContext(
                step=silent_stage.step, participants=silent_env.participants()
            ),
        )
        assert silent_decision.utterance is None
        assert silent_decision.action_id in silent_stage.action_ids
    finally:
        _close(silent_agent)

def test_action_prompt_omits_persuasion_but_speech_prompt_includes_it() -> None:
    captured: dict[str, str] = {}

    def responder(prompt: str, system: str | None) -> dict[str, str]:
        captured["prompt"] = prompt
        captured["system"] = system or ""
        return {"speech": "Let us evaluate the public record carefully."}

    custom_genome = GEN0_GENOME.with_slots(
        {
            "strategic_playbook.md": "UNIQUE_PLAYBOOK_MARKER_XYZ",
            "persuasion_framer.md": "UNIQUE_PERSUASION_MARKER_ABC",
        }
    )
    client = LLMClient("stub", stub_responder=responder)
    env = ToyEnv({"id": 0, "talk": True}, seed=0)
    agent = CounterArcAgent(
        "s0",
        genome=custom_genome,
        client=client,
        seat_ids=env.participants(),
    )
    agent.initialize_epistemics(env.epistemic_seed("s0"))
    try:
        assert agent.selector is not None
        action_context = agent.selector._action_prompt_context(
            planning=None,
            coord_plan=None,
            step=1,
            coordination_action=None,
        )
        assert "UNIQUE_PLAYBOOK_MARKER_XYZ" in action_context
        assert "UNIQUE_PERSUASION_MARKER_ABC" not in action_context

        stage = env.current_stage()
        assert stage is not None and stage.channel is not None
        decision = agent.decide(
            stage,
            env.legal_actions("s0", stage),
            context=TurnContext(step=stage.step, participants=env.participants()),
        )
        assert decision.utterance is not None
        assert "UNIQUE_PERSUASION_MARKER_ABC" in captured["prompt"]
        assert "UNIQUE_PLAYBOOK_MARKER_XYZ" in captured["prompt"]
        assert "internal harness telemetry" in captured["system"]
        assert "ConstraintSpace" in captured["system"]
    finally:
        _close(agent)

def test_stub_client_conforms_and_tracks_usage_per_stage() -> None:
    client = LLMClient("stub")
    assert isinstance(client, JsonCompletionClient)
    with client.stage("planning"):
        content, usage = client.call_json_api("hello", system_prompt="be terse")
    assert json.loads(content)["deterministic"] is True
    assert isinstance(usage, TokenUsage)
    assert usage.api_calls == 1
    assert usage.total_tokens > 0
    assert "planning" in client.usage_by_stage
    assert client.usage_by_stage["planning"].api_calls == 1
    assert client.total_usage.api_calls == 1

def test_stub_responder_is_configurable() -> None:
    client = build_llm_client(
        "stub",
        stub_responder=lambda prompt, system: {"speech": prompt[:5]},
    )
    content, _usage = client.call_json_api("abcdef")
    assert json.loads(content) == {"speech": "abcde"}

def test_unknown_provider_fails_loudly() -> None:
    with pytest.raises(ValueError, match="Unknown LLM provider"):
        LLMClient("does-not-exist")

def test_cached_embedder_batches_and_caches_embed_batch_only_backends() -> None:
    calls: list[list[str]] = []

    class _BatchOnlyBackend:
        model = "mock-embed-v1"

        def embed_batch(self, texts: list[str]) -> list[list[float]]:
            calls.append(list(texts))
            return [[float(len(t)), 1.0] for t in texts]

    wrapped = CachedEmbedder(_BatchOnlyBackend())
    v1 = wrapped.embed(["alpha", "beta", "alpha"])
    assert len(v1) == 3
    assert calls == [["alpha", "beta"]]
    assert wrapped.dim == 2
    v2 = wrapped(["beta", "gamma"])
    assert len(v2) == 2
    assert calls == [["alpha", "beta"], ["gamma"]]
    assert build_embedder("stub") is None
    lm_emb = build_embedder("text-embedding-nomic-embed-text-v1.5", default_provider="lmstudio")
    assert isinstance(lm_emb, CachedEmbedder)
    assert lm_emb.model == "text-embedding-nomic-embed-text-v1.5"

class _ChanceParticipant(BaseParticipantMixin):
    def __init__(self, seat_id: str) -> None:
        self.participant_id = seat_id
        self.seeds: list[EpistemicSeed] = []
        self.events: list[ObservationEvent] = []
        self.finished: list[SeatOutcome] = []

    def initialize_epistemics(self, seed: EpistemicSeed) -> None:
        self.seeds.append(seed)

    def observe(self, events: Sequence[ObservationEvent]) -> None:
        self.events.extend(events)

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: TurnContext,
    ) -> TurnDecision:
        _ = context
        return TurnDecision(
            actor_id=self.participant_id,
            stage_id=stage.stage_id,
            action_id=legal_actions[0].action_id,
        )

    def finish_match(self, outcome: SeatOutcome) -> None:
        self.finished.append(outcome)

class _ChanceEnv:
    name = "chance_toy"

    def __init__(self) -> None:
        self._stage_index = 0
        self._done = False

    def reset(self, *, seed: int | None = None) -> None:
        _ = seed
        self._stage_index = 0
        self._done = False

    def topology(self) -> GameTopology:
        return GameTopology(
            payoff_kind="zero_sum",
            factions=("a", "b"),
            seat_factions={"p0": "a", "p1": "b"},
        )

    def participants(self) -> tuple[str, ...]:
        return ("p0", "p1")

    def epistemic_seed(self, seat_id: str) -> EpistemicSeed:
        _ = seat_id
        return EpistemicSeed()

    def initial_observations(self) -> tuple[ObservationEvent, ...]:
        return ()

    def current_stage(self) -> StageSpec | None:
        if self._done:
            return None
        if self._stage_index == 0:
            return StageSpec(stage_id="chance", step=0, kind="chance", modality="chance")
        if self._stage_index == 1:
            return StageSpec(
                stage_id="action",
                step=1,
                kind="sequential",
                actor_ids=("p0",),
                action_ids=("x",),
            )
        return None

    def legal_actions(
        self, actor_id: str, stage: StageSpec, *, belief_view: Any | None = None
    ) -> tuple[ActionCandidate, ...]:
        _ = (stage, belief_view)
        return (ActionCandidate(action_id="x", actor_id=actor_id, label="X"),)

    def sanitizer_for(self, actor_id: str, stage: StageSpec) -> Any | None:
        _ = (actor_id, stage)
        return None

    def communication_goals(
        self,
        actor_id: str,
        stage: StageSpec,
        *,
        belief_view: BeliefView | None = None,
    ) -> tuple[GoalOption, ...]:
        _ = (actor_id, stage, belief_view)
        return ()

    def advance_chance(self, stage: StageSpec) -> tuple[ObservationEvent, ...]:
        _ = stage
        self._stage_index = 1
        return (
            ObservationEvent(
                event_id="chance_event",
                step=0,
                kind="chance",
                summary="nature revealed a private card",
                scope="public",
            ),
        )

    def apply(self, decisions: Sequence[TurnDecision]) -> tuple[ObservationEvent, ...]:
        _ = decisions
        self._stage_index = 2
        self._done = True
        return ()

    def is_terminal(self) -> bool:
        return self._done

    def ground_truth_labels(self) -> dict[str, str]:
        return {"p0": "a", "p1": "b"}

    def seat_outcomes(self) -> dict[str, SeatOutcome]:
        return {
            "p0": SeatOutcome(seat_id="p0", faction_id="a", wins=1, games=1),
            "p1": SeatOutcome(seat_id="p1", faction_id="b", losses=1, games=1),
        }

class _Opportunistic(_ChanceParticipant):
    pass

def test_drive_match_handles_chance_stages_and_initializes_epistemics() -> None:
    env = _ChanceEnv()
    agents = {"p0": _ChanceParticipant("p0"), "p1": _ChanceParticipant("p1")}
    record = drive_match(env, agents, record_calibration=False)
    assert record.stage_count == 2
    assert record.steps_completed == 2
    assert len(agents["p0"].seeds) == 1
    assert [event.event_id for event in agents["p0"].events] == ["chance_event"]
    assert agents["p0"].finished[0].wins == 1

def test_drive_match_rejects_illegal_decision() -> None:
    from counterarc.core.match import drive_match as drive

    class _BadParticipant(_ChanceParticipant):
        def decide(
            self,
            stage: StageSpec,
            legal_actions: Sequence[ActionCandidate],
            *,
            context: TurnContext,
        ) -> TurnDecision:
            _ = (stage, legal_actions, context)
            return TurnDecision(
                actor_id=self.participant_id,
                stage_id="action",
                action_id="not_legal",
            )

    env = _ChanceEnv()
    with pytest.raises(ValueError, match="illegal action"):
        drive(
            env,
            {"p0": _BadParticipant("p0"), "p1": _Opportunistic("p1")},
            record_calibration=False,
        )

def test_match_driver_attaches_telemetry_and_parallel_determinism() -> None:
    pkg = PluginRegistry().get("avalon")
    presets = pkg.default_presets(2, 0)

    # Direct MatchDriver run attaches AgentTelemetry per CounterArcAgent seat.
    env = pkg.env_factory(presets[0], 0)
    agents = {
        seat: CounterArcAgent(seat, genome=GEN0_GENOME, seat_ids=env.participants())
        for seat in env.participants()
    }
    rec1 = MatchDriver(env, agents, max_parallel_actors=2).run()
    assert set(rec1.telemetry_by_seat) == set(env.participants())
    assert all(tel.actions >= 0 for tel in rec1.telemetry_by_seat.values())

    # Deterministic parity: concurrency=1 vs concurrency=4 produce identical outcomes.
    suite_seq = MatchEvaluator(pkg, client=LLMClient("stub"), seed=0, concurrency=1)
    suite_par = MatchEvaluator(pkg, client=LLMClient("stub"), seed=0, concurrency=4)
    sum_seq = suite_seq.run_crossplay(GEN0_GENOME, presets, opponent_name="naive")
    sum_par = suite_par.run_crossplay(GEN0_GENOME, presets, opponent_name="naive")
    assert sum_seq.utility_delta == pytest.approx(sum_par.utility_delta)
    assert sum_seq.candidate.games == sum_par.candidate.games
    assert sum_seq.candidate.wins == sum_par.candidate.wins

    # Same-match sequential vs parallel actor decide() parity.
    env_a = pkg.env_factory(presets[0], 11)
    env_b = pkg.env_factory(presets[0], 11)
    agents_a = {
        s: CounterArcAgent(s, genome=GEN0_GENOME, seat_ids=env_a.participants())
        for s in env_a.participants()
    }
    agents_b = {
        s: CounterArcAgent(s, genome=GEN0_GENOME, seat_ids=env_b.participants())
        for s in env_b.participants()
    }
    rec_a = drive_match(env_a, agents_a, max_parallel_actors=1)
    rec_b = drive_match(env_b, agents_b, max_parallel_actors=4)
    assert rec_a.seat_outcomes == rec_b.seat_outcomes
    assert rec_a.transcript == rec_b.transcript

def test_cached_embedder_lru_eviction_and_thread_safety() -> None:
    calls: list[list[str]] = []

    class _CountingEmbedder:
        model = "tiny-test"
        dim = 2

        def embed_batch(
            self, texts: Sequence[str]
        ) -> list[np.ndarray[Any, np.dtype[np.float32]]]:
            calls.append(list(texts))
            return [np.array([float(len(t)), 1.0], dtype=np.float32) for t in texts]

    cached = CachedEmbedder(_CountingEmbedder(), max_cache_size=128)
    assert isinstance(cached, Embedder)
    assert cached.embedder_id.endswith("_CountingEmbedder(model=tiny-test)")

    # Populate 128 items, touch item_0 so it becomes MRU, then insert item_128.
    batch = [f"k_{i}" for i in range(128)]
    cached.embed_batch(batch)
    assert len(calls) == 1
    cached.embed_text("k_0")  # promotes k_0 to MRU
    cached.embed_text("k_128")  # should evict k_1 (LRU), NOT k_0!
    assert len(calls) == 2

    # k_0 is still cached (no new call), k_1 was evicted (triggers call).
    cached.embed_text("k_0")
    assert len(calls) == 2
    cached.embed_text("k_1")
    assert len(calls) == 3

    # Concurrent reads/writes do not raise.
    errors: list[Exception] = []

    def _worker(tid: int) -> None:
        try:
            for j in range(40):
                vec = cached.embed_text(f"t_{tid}_{j % 10}")
                assert vec.shape == (2,)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert not errors

def test_llm_client_override_temperature_force_and_isolation() -> None:
    client = LLMClient("stub", temperature=0.7)
    assert client.temperature == pytest.approx(0.7)
    assert client.resolve_temperature(None) == pytest.approx(0.7)
    assert client.resolve_temperature(0.9) == pytest.approx(0.9)

    # Non-forced override affects default calls, respects explicit call-site args.
    with client.override_temperature(0.2, force=False):
        assert client.temperature == pytest.approx(0.2)
        assert client.resolve_temperature(None) == pytest.approx(0.2)
        assert client.resolve_temperature(0.9) == pytest.approx(0.9)

    # Forced override overrides even explicit call-site temperature arguments.
    with client.override_temperature(0.0, force=True):
        assert client.temperature == pytest.approx(0.0)
        assert client.resolve_temperature(None) == pytest.approx(0.0)
        assert client.resolve_temperature(0.9) == pytest.approx(0.0)

        # ContextVar does not leak into another fresh thread.
        other_temp: list[float] = []
        t = threading.Thread(target=lambda: other_temp.append(client.temperature))
        t.start()
        t.join(timeout=5.0)
        assert other_temp == [pytest.approx(0.7)]

    assert client.temperature == pytest.approx(0.7)
