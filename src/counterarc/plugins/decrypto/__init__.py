"""First-party Decrypto environment plugin for CounterArc.

Reuses the official Decrypto Python simulation engine, Hungarian embedding
baseline, and 680-word bank (``engine.py``, ``naive.py``, ``decrypto_words.txt``)
from ``facebookresearch/decrypto`` (https://github.com/facebookresearch/decrypto)
under the Creative Commons Attribution-NonCommercial 4.0 International License
(CC-BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/ — non-commercial
use only; see root ``NOTICE``), originally authored by Andrei Lupu, Timon Willi,
and Jakob Nicolaus Foerster (FAIR / Meta AI & University of Oxford):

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
from .env import (
    DECRYPTO_DOMAIN_BRIEF,
    SEAT_FACTIONS,
    SEAT_IDS,
    SEAT_ROLES,
    DecryptoEnvPlugin,
)
from .epistemics import (
    embedding_similarity,
    lexical_similarity,
    score_code_distribution,
)
from .naive import (
    NaiveDecryptoOpponent,
    NaiveDecryptoParticipant,
)
from .presets import (
    DECRYPTO_DECK_SPEC,
    DECRYPTO_VARIANTS,
    SPLIT_DECKS,
    SPLIT_NAMES,
    SPLIT_SIZES,
    VARIANT_NAMES,
    DecryptoPresetError,
    build_split_decks,
    default_presets,
    generate_presets,
    load_preset_file,
    load_presets,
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
    parse_guess,
    parse_hints,
    parse_keywords,
)


def __getattr__(name: str) -> object:
    """Lazily exposes the declarative package without importing the suite eagerly."""
    if name == "PACKAGE":
        from .package import PACKAGE

        return PACKAGE
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ALL_CODES",
    "DECRYPTO_DECK_SPEC",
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
    "GuessOutput",
    "HintsOutput",
    "KeywordsOutput",
    "NaiveDecryptoOpponent",
    "NaiveDecryptoParticipant",
    "PACKAGE",
    "SEAT_FACTIONS",
    "SEAT_IDS",
    "SEAT_ROLES",
    "SPLIT_DECKS",
    "SPLIT_NAMES",
    "SPLIT_SIZES",
    "VARIANT_NAMES",
    "WORDLIST",
    "build_split_decks",
    "compare_kw_lists",
    "default_presets",
    "embedding_similarity",
    "extract_json_answer",
    "fact_predicates",
    "format_code",
    "generate_presets",
    "lexical_similarity",
    "load_preset_file",
    "load_presets",
    "load_wordlist",
    "parse_code_digits",
    "parse_guess",
    "parse_hints",
    "parse_keywords",
    "render_safe_clues",
    "resolve_variant",
    "score_code_distribution",
    "split_deck",
]
