from __future__ import annotations

import json
from pathlib import Path

from canonarc.models import VerificationIssue, VerificationScorecard

from counterarc.core.config import compute_deal_seed
from counterarc.core.json_parse import (
    extract_first_json_object,
    strip_reasoning_blocks,
)
from counterarc.core.presets import PresetDeckSpec, load_deck
from counterarc.core.sanitizers import SentenceFilteringSanitizer
from counterarc.plugins.avalon.presets import AVALON_PRESET_DECK_SPEC
from counterarc.plugins.decrypto.presets import DECRYPTO_DECK_SPEC
from counterarc.plugins.leduc.presets import LEDUC_PRESET_SPEC
from counterarc.plugins.welfare_diplomacy.presets import (
    PRESET_DECK_SPEC as WDIP_PRESET_DECK_SPEC,
)


def test_json_parse_handles_think_blocks_and_trailing_braces() -> None:
    raw = '<think>reasoning {not json}</think>\n```json\n{"action_id": "call"}\n```\ntrailing note {ignored}'
    assert extract_first_json_object(raw) == {"action_id": "call"}
    truncated = '{"action_id": "fold"} <think>cut off mid-thought'
    assert extract_first_json_object(truncated) == {"action_id": "fold"}
    assert strip_reasoning_blocks("<think>unclosed") == ""

def test_sentence_filtering_sanitizer_hooks_and_preset_deep_copy(tmp_path: Path) -> None:
    class _HookSanitizer(SentenceFilteringSanitizer):
        def rewrite_sentence(self, sentence: str, *, issue: VerificationIssue | None = None) -> str | None:
            if issue is not None and issue.code == "bad_roster":
                return "I propose a legal team."
            return None

    san = _HookSanitizer(forbidden_terms=("SECRET",))
    sc = VerificationScorecard(
        passed=False,
        overall_score=0.0,
        scores={"epistemic_safety": 0.0},
        issues=(
            VerificationIssue(
                rule_id="r1",
                code="bad_roster",
                dimension="ledger_consistency",
                severity="error",
                message="bad roster",
                span="Bad roster.",
            ),
            VerificationIssue(
                rule_id="r2",
                code="leak",
                dimension="epistemic_safety",
                severity="error",
                message="leak",
                evidence={"snippet": "my private info"},
            ),
        ),
    )
    out = san(None, "Bad roster. Here is my private info. Public fact.", sc)
    assert out == "I propose a legal team. Public fact."

    base_san = SentenceFilteringSanitizer()
    unlocalized_sc = VerificationScorecard(
        passed=False,
        overall_score=0.0,
        scores={"epistemic_safety": 0.0},
        issues=(
            VerificationIssue(
                rule_id="r_unloc",
                code="observer_inference_probe",
                dimension="epistemic_safety",
                severity="error",
                message="holistic leak without span",
                span=None,
            ),
        ),
    )
    assert (
        base_san(None, "Subtle leak without static keywords. Second sentence.", unlocalized_sc)
        == base_san.fallback_sentence
    )

    cross_split_sc = VerificationScorecard(
        passed=False,
        overall_score=0.0,
        scores={"epistemic_safety": 0.0},
        issues=(
            VerificationIssue(
                rule_id="r_split",
                code="leak",
                dimension="epistemic_safety",
                severity="error",
                message="cross-sentence span",
                span="leaks across. Boundary here",
            ),
        ),
    )
    assert (
        base_san(
            None,
            "First clause leaks across. Boundary here too.",
            cross_split_sc,
        )
        == base_san.fallback_sentence
    )
    assert (
        base_san(
            None,
            "Clean intro. First clause leaks across. Boundary here too. Clean outro.",
            cross_split_sc,
        )
        == "Clean intro. Clean outro."
    )

    # Preset deep copy prevents cache mutation.
    deck_path = tmp_path / "deck.json"
    deck_path.write_text(json.dumps({"presets": [{"id": 1, "nested": {"x": 1}}]}), encoding="utf-8")
    spec = PresetDeckSpec(
        env_name="toy",
        split_loaders={"train": lambda seed: [{"id": seed, "nested": {"v": [1, 2]}}]},
    )
    d1 = load_deck(spec, "train", seed=0)
    d1[0]["nested"]["v"].append(99)
    d2 = load_deck(spec, "train", seed=0)
    assert d2[0]["nested"]["v"] == [1, 2]
    assert load_deck(spec, str(deck_path))[0]["id"] == 1
    assert compute_deal_seed(3, 5) == 3 * 100_003 + 5 * 997

def test_p0_7_preset_deck_spec_default_loader_wired_across_all_plugins() -> None:
    for spec in (
        AVALON_PRESET_DECK_SPEC,
        DECRYPTO_DECK_SPEC,
        WDIP_PRESET_DECK_SPEC,
        LEDUC_PRESET_SPEC,
    ):
        presets = load_deck(spec, "default", count=3, seed=7)
        assert len(presets) == 3
        default_two = load_deck(spec, "default", seed=0)
        assert len(default_two) == 2


def test_sanitize_utterance_never_leaks_when_unconditional_scrubs_to_empty() -> None:
    from counterarc.core.anchors import _sanitize_utterance
    from counterarc.core.ports import TurnContext

    class _StripToEmptySanitizer(SentenceFilteringSanitizer):
        def sanitize_unconditional(self, text: str) -> str:
            return ""

    san = _StripToEmptySanitizer(forbidden_terms=("SECRET_LEAK_TOKEN",))
    ctx = TurnContext(participants=("p0", "p1"), step=1, sanitizer=san)
    out = _sanitize_utterance("SECRET_LEAK_TOKEN", ctx, fallback="Safe fallback.")
    assert out == "Safe fallback."
    assert "SECRET_LEAK_TOKEN" not in out
