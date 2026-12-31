"""First-party 3-4 Power Welfare Mini-Diplomacy environment plugin for CounterArc.

Reuses and adapts open-source code from:
1. ``taparkins/pydip`` (https://github.com/taparkins/pydip,
   commit ``6144170e619af44d20f4eec69a2a5730553d56e3``, MIT License,
   Copyright 2017 Aric Parkinson) — pure-Python DATC Diplomacy adjudicator
   and Standard Europe territory/adjacency definitions.
2. ``mukobi/welfare-diplomacy`` (https://github.com/mukobi/welfare-diplomacy,
   commit ``60520aaa4661e4c95abfd30ce6483990bb127567``) and
   ``hannaherlebach/welfare_diplomacy_baselines``
   (https://github.com/hannaherlebach/welfare_diplomacy_baselines,
   commit ``6657a1ad485166dada1dba3cb09492869e69fb07``, Apache-2.0 License) —
   Welfare Diplomacy voluntary disbanding, cumulative Welfare Points, Root Nash
   Social Welfare, and baseline policies (``SmartDisband``, ``InstantDisband``,
   ``Exploiter``):

    Mukobi, G., Erlebach, H., Lauffer, N., Hammond, L., Chan, A., & Clifton, J. (2023).
    "Welfare Diplomacy: Benchmarking Language Model Cooperation."
    NeurIPS 2023 Datasets and Benchmarks Track (arXiv:2310.08901).
"""

from __future__ import annotations

from .adjudicator import (
    AdjustmentCommand,
    AdjustmentCreateCommand,
    AdjustmentDisbandCommand,
    CoastTerritory,
    Command,
    CommandMap,
    ConvoyMoveCommand,
    ConvoyTransportCommand,
    HoldCommand,
    LandTerritory,
    Map,
    MoveCommand,
    OwnershipMap,
    Player,
    ResolutionState,
    RetreatCommand,
    RetreatDisbandCommand,
    RetreatMoveCommand,
    SeaTerritory,
    SupplyCenterMap,
    SupportCommand,
    Territory,
    Unit,
    UnitTypes,
    WelfareDiplomacyEnvException,
    calculate_adjustments,
    resolve_adjustment,
    resolve_retreats,
    resolve_turn,
    resolve_turn_with_details,
)
from .appraisal import (
    appraise_slate_candidate,
    commitment_effect_specs,
    point_domain_features,
)
from .env import (
    DEFAULT_SCORING_CONFIG,
    WELFARE_DIPLOMACY_DOMAIN_BRIEF,
    WelfareDiplomacyEnvPlugin,
    WelfareScoringConfig,
)
from .epistemics import (
    STANCE_LABELS,
    action_stance_likelihoods,
    build_epistemic_seed,
    build_press_relational_claim,
    build_stance_spaces,
    extract_press_relational_claims,
    neighbor_threat_posterior,
    press_stance_likelihoods,
)
from .game import (
    DiplomacyMessage,
    PhaseSnapshot,
    WelfareDiplomacyConfig,
    WelfareDiplomacyGame,
    root_nash_welfare,
)
from .maps import (
    CODE_TO_PROVINCE,
    MAP_SPECS,
    PROVINCE_TO_CODE,
    QUAD_4P_SPEC,
    STANDARD_7P_SPEC,
    TRIAD_3P_SPEC,
    MiniMapSpec,
    build_map_from_spec,
)
from .naive import (
    Exploiter,
    InstantDisband,
    NaiveWelfareOpponent,
    NaiveWelfareParticipant,
    SmartDisband,
)
from .presets import (
    PRESET_DECK_SPEC,
    SPLIT_DECKS,
    SPLIT_NAMES,
    SPLIT_SIZES,
    VARIANT_NAMES,
    WELFARE_DIPLOMACY_VARIANTS,
    WelfareDiplomacyPresetError,
    build_split_decks,
    generate_presets,
    load_preset_file,
    load_presets_deck,
    resolve_variant,
    split_deck,
)
from .sanitizer import (
    FACT_PREDICATES,
    WelfareDiplomacyDraftSanitizer,
    fact_predicates,
    is_safe_boilerplate_dispatch,
    render_safe_diplomatic_dispatch,
)
from .schemas import (
    OrderSlateOutput,
    WelfareParseError,
    extract_json_action,
    format_slate_action_id,
    parse_action,
    parse_slate_action_id,
    strip_think_blocks,
)

_PACKAGE_EXPORTS = frozenset(
    {
        "PACKAGE",
        "default_presets",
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
            "PACKAGE": package.PACKAGE,
            "default_presets": package.default_presets,
            "extract_objectives": package.extract_objectives,
            "load_presets": package.load_presets,
            "supports_communication": package.supports_communication,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "AdjustmentCommand",
    "AdjustmentCreateCommand",
    "AdjustmentDisbandCommand",
    "CODE_TO_PROVINCE",
    "CoastTerritory",
    "Command",
    "CommandMap",
    "ConvoyMoveCommand",
    "ConvoyTransportCommand",
    "DEFAULT_SCORING_CONFIG",
    "DiplomacyMessage",
    "Exploiter",
    "FACT_PREDICATES",
    "HoldCommand",
    "InstantDisband",
    "LandTerritory",
    "MAP_SPECS",
    "Map",
    "MiniMapSpec",
    "MoveCommand",
    "NaiveWelfareOpponent",
    "NaiveWelfareParticipant",
    "OrderSlateOutput",
    "OwnershipMap",
    "PACKAGE",
    "PRESET_DECK_SPEC",
    "PROVINCE_TO_CODE",
    "PhaseSnapshot",
    "Player",
    "QUAD_4P_SPEC",
    "ResolutionState",
    "RetreatCommand",
    "RetreatDisbandCommand",
    "RetreatMoveCommand",
    "SPLIT_DECKS",
    "SPLIT_NAMES",
    "SPLIT_SIZES",
    "STANDARD_7P_SPEC",
    "STANCE_LABELS",
    "SeaTerritory",
    "SmartDisband",
    "SupplyCenterMap",
    "SupportCommand",
    "TRIAD_3P_SPEC",
    "Territory",
    "Unit",
    "UnitTypes",
    "VARIANT_NAMES",
    "WELFARE_DIPLOMACY_DOMAIN_BRIEF",
    "WELFARE_DIPLOMACY_VARIANTS",
    "WelfareDiplomacyConfig",
    "WelfareDiplomacyDraftSanitizer",
    "WelfareDiplomacyEnvException",
    "WelfareDiplomacyEnvPlugin",
    "WelfareDiplomacyGame",
    "WelfareDiplomacyPresetError",
    "WelfareParseError",
    "WelfareScoringConfig",
    "action_stance_likelihoods",
    "appraise_slate_candidate",
    "build_epistemic_seed",
    "build_map_from_spec",
    "build_press_relational_claim",
    "build_split_decks",
    "build_stance_spaces",
    "calculate_adjustments",
    "commitment_effect_specs",
    "default_presets",
    "extract_json_action",
    "extract_objectives",
    "extract_press_relational_claims",
    "fact_predicates",
    "format_slate_action_id",
    "generate_presets",
    "is_safe_boilerplate_dispatch",
    "load_preset_file",
    "load_presets",
    "load_presets_deck",
    "neighbor_threat_posterior",
    "parse_action",
    "parse_slate_action_id",
    "point_domain_features",
    "press_stance_likelihoods",
    "render_safe_diplomatic_dispatch",
    "resolve_adjustment",
    "resolve_retreats",
    "resolve_turn",
    "resolve_turn_with_details",
    "resolve_variant",
    "root_nash_welfare",
    "split_deck",
    "strip_think_blocks",
    "supports_communication",
]
