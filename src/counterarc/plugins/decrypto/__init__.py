"""First-party Decrypto environment plugin for CounterArc.

Reuses the official Decrypto Python simulation engine and wordlist from
``facebookresearch/decrypto`` (https://github.com/facebookresearch/decrypto),
originally authored by Andrei Lupu, Timon Willi, and Jakob Nicolaus Foerster
(FAIR / Meta AI & University of Oxford):

    Lupu, A., Willi, T., & Foerster, J. N. (2025).
    "The Decrypto Benchmark for Multi-Agent Reasoning and Theory of Mind."
    arXiv:2506.20664 (ICML).
"""

from __future__ import annotations

from .engine import (
    ALL_CODES,
    WORDLIST,
    Decrypto,
    DecryptoConfig,
    DecryptoEnvException,
    format_code,
    load_wordlist,
    parse_code_digits,
)
from .opponents import (
    A0DecryptoOpponent,
    FlatTranscriptDecryptoOpponent,
    FlatTranscriptDecryptoParticipant,
    NaiveDecryptoOpponent,
    NaiveDecryptoParticipant,
    RandomDecryptoParticipant,
    ShallowDecryptoParticipant,
    SimpleDecryptoParticipant,
)
from .plugin import (
    DECRYPTO_DOMAIN_BRIEF,
    SEAT_FACTIONS,
    SEAT_IDS,
    SEAT_ROLES,
    DecryptoEnvPlugin,
    lexical_similarity,
    score_code_distribution,
)
from .presets import (
    DECRYPTO_VARIANTS,
    SPLIT_DECKS,
    SPLIT_NAMES,
    SPLIT_SIZES,
    VARIANT_NAMES,
    DecryptoPresetError,
    build_split_decks,
    generate_presets,
    load_preset_file,
    resolve_variant,
    split_deck,
)
from .sanitizer import (
    FACT_PREDICATES,
    DecryptoDraftSanitizer,
    fact_predicates,
    render_safe_clues,
)
from .schemas import (
    DecryptoParseError,
    GuessOutput,
    HintsOutput,
    KeywordsOutput,
    compare_kw_lists,
    extract_json_answer,
    format_hints_natural_language,
    parse_guess,
    parse_hints,
    parse_keywords,
    strip_think_blocks,
)


def __getattr__(name: str) -> object:
    """Lazily exposes the declarative package without importing the suite eagerly."""
    if name == "PACKAGE":
        from .package import PACKAGE

        return PACKAGE
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "A0DecryptoOpponent",
    "ALL_CODES",
    "DECRYPTO_DOMAIN_BRIEF",
    "DECRYPTO_VARIANTS",
    "Decrypto",
    "DecryptoConfig",
    "DecryptoDraftSanitizer",
    "DecryptoEnvException",
    "DecryptoEnvPlugin",
    "DecryptoParseError",
    "DecryptoPresetError",
    "FACT_PREDICATES",
    "FlatTranscriptDecryptoOpponent",
    "FlatTranscriptDecryptoParticipant",
    "GuessOutput",
    "HintsOutput",
    "KeywordsOutput",
    "NaiveDecryptoOpponent",
    "NaiveDecryptoParticipant",
    "PACKAGE",
    "RandomDecryptoParticipant",
    "SEAT_FACTIONS",
    "SEAT_IDS",
    "SEAT_ROLES",
    "SPLIT_DECKS",
    "SPLIT_NAMES",
    "SPLIT_SIZES",
    "ShallowDecryptoParticipant",
    "SimpleDecryptoParticipant",
    "VARIANT_NAMES",
    "WORDLIST",
    "build_split_decks",
    "compare_kw_lists",
    "extract_json_answer",
    "fact_predicates",
    "format_code",
    "format_hints_natural_language",
    "generate_presets",
    "lexical_similarity",
    "load_preset_file",
    "load_wordlist",
    "parse_code_digits",
    "parse_guess",
    "parse_hints",
    "parse_keywords",
    "render_safe_clues",
    "resolve_variant",
    "score_code_distribution",
    "split_deck",
    "strip_think_blocks",
]
