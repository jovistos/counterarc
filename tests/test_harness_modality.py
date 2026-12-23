"""Tests for harness modality/channel separation and speech confidentiality."""

from __future__ import annotations

from conftest import ToyEnv
from counterarc.core.llm import LLMClient
from counterarc.core.ports import TurnContext
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.genome import GEN0_GENOME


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
