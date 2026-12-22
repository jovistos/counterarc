"""Tests for harness modality separation and speech confidentiality."""

from __future__ import annotations

from contextlib import contextmanager

from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.genome import GEN0_GENOME


def test_modality_separation_and_speech_confidentiality() -> None:
    custom_genome = GEN0_GENOME.with_slots(
        {
            "strategic_playbook.md": "UNIQUE_PLAYBOOK_MARKER_XYZ",
            "persuasion_framer.md": "UNIQUE_PERSUASION_MARKER_ABC",
        }
    )
    agent = CounterArcAgent("seat_0", genome=custom_genome, seat_ids=("seat_0", "seat_1"))
    try:
        # Non-speech action prompt context MUST include strategic_playbook.md and EXCLUDE persuasion_framer.md.
        action_ctx = agent._action_prompt_context(
            planning=None,
            coord_plan=None,
            step=1,
            coordination_action=None,
        )
        assert "UNIQUE_PLAYBOOK_MARKER_XYZ" in action_ctx
        assert "UNIQUE_PERSUASION_MARKER_ABC" not in action_ctx

        # Speech generation prompt MUST include BOTH persuasion_framer.md AND Core confidentiality rules.
        captured_prompts: dict[str, str] = {}

        class _CapturingClient:
            @contextmanager
            def stage(self, _name: str):
                yield self

            def call_json_api(self, prompt: str, *, system_prompt: str = "", **kwargs):
                captured_prompts["prompt"] = prompt
                captured_prompts["system_prompt"] = system_prompt
                return '{"speech": "Let us evaluate the public record carefully."}', None

        agent.client = _CapturingClient()
        agent.generate_public_speech(1)
        assert "UNIQUE_PERSUASION_MARKER_ABC" in captured_prompts["prompt"]
        assert "UNIQUE_PLAYBOOK_MARKER_XYZ" in captured_prompts["prompt"]
        assert "internal harness telemetry" in captured_prompts["system_prompt"]
        assert "ConstraintSpace" in captured_prompts["system_prompt"]
    finally:
        agent.world.close()
