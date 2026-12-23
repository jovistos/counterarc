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
from .opponents import (
    A0LeducOpponent,
    A0LeducParticipant,
    CFRLeducOpponent,
    CFRLeducParticipant,
    FlatTranscriptLeducOpponent,
    FlatTranscriptLeducParticipant,
    NaiveLeducOpponent,
    NaiveLeducParticipant,
    RandomLeducParticipant,
    ShallowLeducParticipant,
    SimpleLeducParticipant,
)
from .plugin import (
    BASELINE_UTILITY,
    FACTIONS,
    RAW_UTILITY_BOUNDS,
    SEAT_FACTIONS,
    SEAT_IDS,
    SEAT_ROLES,
    UTILITY_UNIT,
    LeducEnvPlugin,
    pov_showdown_equity,
    public_action_card_likelihoods,
)
from .presets import (
    ALL_CANONICAL_DEALS,
    FULL_240_DECK,
    LEDUC_VARIANTS,
    SPLIT_DECKS,
    SPLIT_NAMES,
    SPLIT_SIZES,
    STRATIFIED_24_DECK,
    VARIANT_NAMES,
    LeducPresetError,
    build_split_decks,
    generate_presets,
    load_preset_file,
    resolve_variant,
    split_deck,
)
from .sanitizer import (
    FACT_PREDICATES,
    LeducDraftSanitizer,
    fact_predicates,
    render_safe_table_talk,
)
from .schemas import (
    BetActionOutput,
    LeducAction,
    LeducParseError,
    extract_json_action,
    parse_action,
    strip_think_blocks,
)

__all__ = [
    "A0LeducOpponent",
    "A0LeducParticipant",
    "ACTIONS",
    "ALL_CANONICAL_DEALS",
    "CARD2INDEX",
    "CFRLeducOpponent",
    "CFRLeducParticipant",
    "CHANCE_DEALS",
    "Card",
    "FACT_PREDICATES",
    "FULL_240_DECK",
    "FlatTranscriptLeducOpponent",
    "FlatTranscriptLeducParticipant",
    "LEDUC_DECK_CODES",
    "LEDUC_VARIANTS",
    "LeducAction",
    "LeducCFRSolver",
    "LeducConfig",
    "LeducDraftSanitizer",
    "LeducEnvException",
    "LeducEnvPlugin",
    "LeducParseError",
    "BASELINE_UTILITY",
    "FACTIONS",
    "RAW_UTILITY_BOUNDS",
    "UTILITY_UNIT",
    "LeducPresetError",
    "LeducholdemDealer",
    "LeducholdemGame",
    "LeducholdemJudger",
    "LeducholdemPlayer",
    "LeducholdemRound",
    "NaiveLeducOpponent",
    "NaiveLeducParticipant",
    "RandomLeducParticipant",
    "RANKS",
    "SEAT_FACTIONS",
    "SEAT_IDS",
    "SEAT_ROLES",
    "ShallowLeducParticipant",
    "SimpleLeducParticipant",
    "SPLIT_DECKS",
    "SPLIT_NAMES",
    "SPLIT_SIZES",
    "STRATIFIED_24_DECK",
    "VARIANT_NAMES",
    "BetActionOutput",
    "build_split_decks",
    "exact_policy_nash_conv",
    "extract_json_action",
    "fact_predicates",
    "generate_presets",
    "get_solved_cfr",
    "infoset_key_from_game",
    "leduc_infoset_key",
    "load_preset_file",
    "parse_action",
    "pov_showdown_equity",
    "public_action_card_likelihoods",
    "rank2int",
    "render_safe_table_talk",
    "resolve_variant",
    "split_deck",
    "strip_think_blocks",
]
