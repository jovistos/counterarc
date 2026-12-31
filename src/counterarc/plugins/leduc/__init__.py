"""First-party Leduc Hold'em Poker environment plugin for CounterArc.

Reuses the pure-Python Leduc Hold'em implementation from ``datamllab/rlcard``
(https://github.com/datamllab/rlcard, commit ``d7d0a957baf4cc7225a50522adb0164bf130a9d0``,
MIT License, Copyright (c) 2019 DATA Lab at Texas A&M University):

    Zha, D., Lai, K.-H., Cao, Y., Huang, S., Wei, R., Guo, J., & Hu, X. (2019).
    "RLCard: A Toolkit for Reinforcement Learning in Card Games."
    arXiv:1910.04376.

    Southey, F., Bowling, M., Larson, B., Piccione, C., Burch, N.,
    Billings, D., & Rayner, C. (2005).
    "Bayes' Bluff: Opponent Modelling in Poker." UAI 2005.
"""

from __future__ import annotations

from .appraisal import (
    DEFAULT_LEDUC_SCORING_CONFIG,
    LeducScoringConfig,
    build_bet_action_candidates,
    hindsight_action_utilities,
)
from .cfr import (
    CHANCE_DEALS,
    RANKS,
    LeducCFRSolver,
    exact_policy_nash_conv,
    get_solved_cfr,
    infoset_key_from_game,
    leduc_infoset_key,
)
from .engine import (
    ACTIONS,
    CARD2INDEX,
    LEDUC_DECK_CODES,
    Card,
    LeducConfig,
    LeducEnvException,
    LeducholdemDealer,
    LeducholdemGame,
    LeducholdemJudger,
    LeducholdemPlayer,
    LeducholdemRound,
    rank2int,
)
from .env import (
    BASELINE_UTILITY,
    FACTIONS,
    RAW_UTILITY_BOUNDS,
    SEAT_FACTIONS,
    SEAT_IDS,
    SEAT_ROLES,
    TABLE_TALK_CHANNEL_ID,
    UTILITY_UNIT,
    LeducEnvPlugin,
)
from .epistemics import (
    TABLE_TALK_SIGNAL_ACTIONS,
    build_leduc_belief_spaces,
    classify_table_talk_signal,
    compare_showdown,
    opponent_card_probs_from_view,
    pov_showdown_equity,
    preview_table_talk_ops,
    public_action_card_likelihoods,
    public_card_removal_op,
    table_talk_card_likelihoods,
)
from .naive import (
    CFRLeducOpponent,
    CFRLeducParticipant,
    CFRPlusLeducParticipant,
    NaiveLeducOpponent,
    NaiveLeducParticipant,
    RLCardV1Participant,
)
from .nash_eval import (
    evaluate_leduc_agent_nash_conv,
    extract_leduc_prefix_policy,
)
from .presets import (
    ALL_CANONICAL_DEALS,
    FULL_240_DECK,
    LEDUC_PRESET_SPEC,
    LEDUC_VARIANTS,
    SPLIT_DECKS,
    SPLIT_NAMES,
    SPLIT_SIZES,
    STRATIFIED_24_DECK,
    VARIANT_NAMES,
    LeducPresetError,
    build_split_decks,
    generate_presets,
    load_leduc_deck,
    load_preset_file,
    resolve_variant,
    split_deck,
    validate_preset_entry,
)
from .sanitizer import (
    FACT_PREDICATES,
    LeducDraftSanitizer,
    fact_predicates,
    render_safe_table_talk,
)

_PACKAGE_EXPORTS = frozenset(
    {
        "LEDUC_A0_RULES_HEADER",
        "LEDUC_DESCRIPTION",
        "LEDUC_DOMAIN_BRIEF",
        "PACKAGE",
        "default_presets",
        "env_factory",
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
            "LEDUC_A0_RULES_HEADER": package.LEDUC_A0_RULES_HEADER,
            "LEDUC_DESCRIPTION": package.LEDUC_DESCRIPTION,
            "LEDUC_DOMAIN_BRIEF": package.LEDUC_DOMAIN_BRIEF,
            "PACKAGE": package.PACKAGE,
            "default_presets": package.default_presets,
            "env_factory": package.env_factory,
            "extract_objectives": package.extract_objectives,
            "load_presets": package.load_presets,
            "supports_communication": package.supports_communication,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "ACTIONS",
    "ALL_CANONICAL_DEALS",
    "BASELINE_UTILITY",
    "CARD2INDEX",
    "CFRLeducOpponent",
    "CFRLeducParticipant",
    "CFRPlusLeducParticipant",
    "CHANCE_DEALS",
    "Card",
    "DEFAULT_LEDUC_SCORING_CONFIG",
    "FACTIONS",
    "FACT_PREDICATES",
    "FULL_240_DECK",
    "LEDUC_A0_RULES_HEADER",
    "LEDUC_DECK_CODES",
    "LEDUC_DESCRIPTION",
    "LEDUC_DOMAIN_BRIEF",
    "LEDUC_PRESET_SPEC",
    "LEDUC_VARIANTS",
    "LeducCFRSolver",
    "LeducConfig",
    "LeducDraftSanitizer",
    "LeducEnvException",
    "LeducEnvPlugin",
    "LeducPresetError",
    "LeducScoringConfig",
    "LeducholdemDealer",
    "LeducholdemGame",
    "LeducholdemJudger",
    "LeducholdemPlayer",
    "LeducholdemRound",
    "NaiveLeducOpponent",
    "NaiveLeducParticipant",
    "PACKAGE",
    "RANKS",
    "RAW_UTILITY_BOUNDS",
    "RLCardV1Participant",
    "SEAT_FACTIONS",
    "SEAT_IDS",
    "SEAT_ROLES",
    "SPLIT_DECKS",
    "SPLIT_NAMES",
    "SPLIT_SIZES",
    "STRATIFIED_24_DECK",
    "TABLE_TALK_CHANNEL_ID",
    "TABLE_TALK_SIGNAL_ACTIONS",
    "UTILITY_UNIT",
    "VARIANT_NAMES",
    "build_bet_action_candidates",
    "build_leduc_belief_spaces",
    "build_split_decks",
    "classify_table_talk_signal",
    "compare_showdown",
    "default_presets",
    "env_factory",
    "evaluate_leduc_agent_nash_conv",
    "exact_policy_nash_conv",
    "extract_leduc_prefix_policy",
    "extract_objectives",
    "fact_predicates",
    "generate_presets",
    "get_solved_cfr",
    "hindsight_action_utilities",
    "infoset_key_from_game",
    "leduc_infoset_key",
    "load_leduc_deck",
    "load_preset_file",
    "load_presets",
    "opponent_card_probs_from_view",
    "pov_showdown_equity",
    "preview_table_talk_ops",
    "public_action_card_likelihoods",
    "public_card_removal_op",
    "rank2int",
    "render_safe_table_talk",
    "resolve_variant",
    "split_deck",
    "supports_communication",
    "table_talk_card_likelihoods",
    "validate_preset_entry",
]
