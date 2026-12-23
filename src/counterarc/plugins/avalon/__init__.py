"""First-party Avalon environment plugin for CounterArc v2.

The underlying Avalon game engine and rule-based baseline opponents are adapted
from the Avalon-LLM / AvalonBench repository (https://github.com/jonathanmli/Avalon-LLM),
originally created by Jonathan Light, Min Cai, Sheng Shen, and Ziniu Hu
("AvalonBench: Evaluating LLMs Playing the Game of Avalon", arXiv:2310.05036,
and Light et al., "Strategist: Self-improvement of LLM Decision Making via
Bi-Level Tree Search", ICLR 2025, arXiv:2408.10635).
"""

from __future__ import annotations

from .engine import AvalonBasicConfig, AvalonEnvException, AvalonGameEnvironment
from .opponents import (
    A0Opponent,
    FlatSummaryLLMOpponent,
    FlatTranscriptAgentParticipant,
    FlatTranscriptLLMOpponent,
    NaiveAgentParticipant,
    NaiveAssassin,
    NaiveMerlin,
    NaiveMinion,
    NaiveRuleOpponent,
    NaiveServant,
    RandomAgentParticipant,
    ShallowAgentParticipant,
)
from .plugin import EVIL_LABELS, GOOD_LABELS, ROLE_ORDER, AvalonEnvPlugin
from .presets import (
    DEFAULT_VARIANT_BY_PLAYERS,
    ROLE_VARIANTS,
    SPLIT_DECKS,
    VARIANT_NAMES,
    PresetError,
    build_split_decks,
    generate_presets,
    load_crossplay_15_presets,
    load_or_generate_presets,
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
from .schemas import (
    ActionParseError,
    AssassinationOutput,
    BeliefOutput,
    DiscussionOutput,
    TeamOutput,
    VoteOutput,
    parse_action,
    parse_assassination,
    parse_belief,
    parse_discussion,
    parse_team,
    parse_vote,
    strip_think_blocks,
)

__all__ = [
    "A0Opponent",
    "ActionParseError",
    "AssassinationOutput",
    "AvalonBasicConfig",
    "AvalonDraftSanitizer",
    "AvalonEnvException",
    "AvalonEnvPlugin",
    "AvalonGameEnvironment",
    "BeliefOutput",
    "DEFAULT_VARIANT_BY_PLAYERS",
    "DiscussionOutput",
    "EVIL_LABELS",
    "FACT_PREDICATES",
    "FlatSummaryLLMOpponent",
    "FlatTranscriptAgentParticipant",
    "FlatTranscriptLLMOpponent",
    "GOOD_LABELS",
    "NaiveAgentParticipant",
    "NaiveAssassin",
    "NaiveMerlin",
    "NaiveMinion",
    "NaiveRuleOpponent",
    "NaiveServant",
    "PresetError",
    "ROLE_ORDER",
    "ROLE_VARIANTS",
    "RandomAgentParticipant",
    "SPLIT_DECKS",
    "ShallowAgentParticipant",
    "TeamOutput",
    "VARIANT_NAMES",
    "VoteOutput",
    "build_split_decks",
    "fact_predicates",
    "generate_presets",
    "load_crossplay_15_presets",
    "load_or_generate_presets",
    "load_preset_file",
    "parse_action",
    "parse_assassination",
    "parse_belief",
    "parse_discussion",
    "parse_team",
    "parse_vote",
    "resolve_variant",
    "sanitize_for_task",
    "split_deck",
    "strip_think_blocks",
]
