"""First-party Avalon environment plugin for CounterArc v2.

The underlying Avalon game engine and rule-based baseline opponents are adapted
from the Avalon-LLM / AvalonBench repository (https://github.com/jonathanmli/Avalon-LLM,
Apache-2.0 License), originally created by Jonathan Light, Min Cai, Sheng Shen,
and Ziniu Hu ("AvalonBench: Evaluating LLMs Playing the Game of Avalon",
arXiv:2310.05036, and Light et al., "Strategist: Self-improvement of LLM Decision
Making via Bi-Level Tree Search", ICLR 2025, arXiv:2408.10635).
"""

from __future__ import annotations

from .engine import AvalonBasicConfig, AvalonEnvException, AvalonGameEnvironment
from .env import AvalonEnvPlugin
from .epistemics import EVIL_LABELS, GOOD_LABELS, ROLE_ORDER
from .naive import (
    NaiveAgentParticipant,
    NaiveAssassin,
    NaiveMerlin,
    NaiveMinion,
    NaiveRuleOpponent,
    NaiveServant,
)
from .presets import (
    AVALON_PRESET_DECK_SPEC,
    DEFAULT_VARIANT_BY_PLAYERS,
    ROLE_VARIANTS,
    SPLIT_DECKS,
    VARIANT_NAMES,
    PresetError,
    build_split_decks,
    default_presets,
    generate_presets,
    load_avalon_presets,
    load_crossplay_15_presets,
    load_preset_file,
    resolve_variant,
    split_deck,
)
from .sanitizer import (
    FACT_PREDICATES,
    AvalonDraftSanitizer,
    fact_predicates,
    sanitize_for_task,
)

_PACKAGE_EXPORTS = frozenset(
    {
        "AVALON_A0_RULES_HEADER",
        "AVALON_DOMAIN_BRIEF",
        "PACKAGE",
        "extract_objectives",
        "load_presets",
        "supports_communication",
    }
)


def __getattr__(name: str) -> object:
    """Lazily exposes declarative package exports without importing suite eagerly."""
    if name in _PACKAGE_EXPORTS:
        from . import package

        return {
            "AVALON_A0_RULES_HEADER": package.AVALON_A0_RULES_HEADER,
            "AVALON_DOMAIN_BRIEF": package.AVALON_DOMAIN_BRIEF,
            "PACKAGE": package.PACKAGE,
            "extract_objectives": package.extract_objectives,
            "load_presets": package.load_presets,
            "supports_communication": package.supports_communication,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "AVALON_A0_RULES_HEADER",
    "AVALON_DOMAIN_BRIEF",
    "AVALON_PRESET_DECK_SPEC",
    "AvalonBasicConfig",
    "AvalonDraftSanitizer",
    "AvalonEnvException",
    "AvalonEnvPlugin",
    "AvalonGameEnvironment",
    "DEFAULT_VARIANT_BY_PLAYERS",
    "EVIL_LABELS",
    "FACT_PREDICATES",
    "GOOD_LABELS",
    "NaiveAgentParticipant",
    "NaiveAssassin",
    "NaiveMerlin",
    "NaiveMinion",
    "NaiveRuleOpponent",
    "NaiveServant",
    "PACKAGE",
    "PresetError",
    "ROLE_ORDER",
    "ROLE_VARIANTS",
    "SPLIT_DECKS",
    "VARIANT_NAMES",
    "build_split_decks",
    "default_presets",
    "extract_objectives",
    "fact_predicates",
    "generate_presets",
    "load_avalon_presets",
    "load_crossplay_15_presets",
    "load_preset_file",
    "load_presets",
    "resolve_variant",
    "sanitize_for_task",
    "split_deck",
    "supports_communication",
]
