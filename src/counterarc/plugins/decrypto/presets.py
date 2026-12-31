# Original wordlist and benchmark protocol from:
#   facebookresearch/decrypto (https://github.com/facebookresearch/decrypto)
#   Andrei Lupu, Timon Willi, and Jakob Nicolaus Foerster (FAIR / Oxford),
#   "The Decrypto Benchmark for Multi-Agent Reasoning and Theory of Mind" (arXiv:2506.20664).

"""Deterministic Decrypto keyword decks and disjoint evaluation splits.

Samples 4-keyword episodes deterministically from the official 680-word
``WORDLIST`` of ``facebookresearch/decrypto`` so that ``train``, ``val``, and
``holdout`` splits have strictly disjoint keyword pools (zero keyword leakage
across splits). Deck loading is backed by
:class:`counterarc.core.presets.PresetDeckSpec` and :func:`load_deck`.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from counterarc.core.presets import PresetDeckSpec, PresetEntry, load_deck

from .engine import WORDLIST

DECRYPTO_VARIANTS: dict[str, dict[str, Any]] = {
    "standard_8t": {
        "max_turns": 8,
        "max_interceptions": 2,
        "max_miscommunications": 2,
    },
    "short_4t": {
        "max_turns": 4,
        "max_interceptions": 2,
        "max_miscommunications": 2,
    },
    "extended_10t": {
        "max_turns": 10,
        "max_interceptions": 2,
        "max_miscommunications": 2,
    },
}
VARIANT_NAMES: tuple[str, ...] = tuple(DECRYPTO_VARIANTS)
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "holdout")
SPLIT_SIZES: dict[str, dict[str, int]] = {
    "train": {"standard_8t": 8},
    "val": {"standard_8t": 4},
    "holdout": {"standard_8t": 12, "extended_10t": 4},
}


class DecryptoPresetError(ValueError):
    """Raised for malformed Decrypto presets, variants, or split names."""


def resolve_variant(variant: str | None = None) -> tuple[str, dict[str, Any]]:
    key = "standard_8t" if variant is None else str(variant).strip()
    if key not in DECRYPTO_VARIANTS:
        raise DecryptoPresetError(
            f"Unknown Decrypto variant {variant!r}; expected one of {', '.join(VARIANT_NAMES)}"
        )
    return key, dict(DECRYPTO_VARIANTS[key])


def generate_presets(
    count: int,
    *,
    variant: str | None = None,
    seed: int = 0,
    word_pool: list[str] | None = None,
) -> list[PresetEntry]:
    """Generates deterministic 4-keyword Decrypto presets."""
    n = int(count)
    if n < 0:
        raise DecryptoPresetError("count must be non-negative")
    variant_name, spec = resolve_variant(variant)
    pool = list(word_pool if word_pool is not None else WORDLIST)
    if len(pool) < 4:
        raise DecryptoPresetError("word_pool must contain at least 4 distinct words")
    rng = random.Random(int(seed))
    shuffled = list(pool)
    rng.shuffle(shuffled)
    presets: list[PresetEntry] = []
    cursor = 0
    for index in range(n):
        if cursor + 4 > len(shuffled):
            rng.shuffle(shuffled)
            cursor = 0
        keywords = shuffled[cursor : cursor + 4]
        cursor += 4
        presets.append(
            {
                "variant": variant_name,
                "max_turns": int(spec["max_turns"]),
                "max_interceptions": int(spec["max_interceptions"]),
                "max_miscommunications": int(spec["max_miscommunications"]),
                "keywords": list(keywords),
                "seed": int(seed) * 10_000 + index,
            }
        )
    return presets


def build_split_decks(*, seed: int = 0) -> dict[str, list[PresetEntry]]:
    """Builds strictly disjoint ``train``, ``val``, and ``holdout`` keyword decks."""
    rng = random.Random(int(seed))
    words = list(WORDLIST)
    rng.shuffle(words)

    # Partition the 680-word official bank into 3 disjoint pools so no keyword
    # ever appears in more than one split.
    n_train = 240
    n_val = 120
    pools: dict[str, list[str]] = {
        "train": words[:n_train],
        "val": words[n_train : n_train + n_val],
        "holdout": words[n_train + n_val :],
    }

    decks: dict[str, list[PresetEntry]] = {}
    split_offsets = {"train": 0, "val": 100, "holdout": 200}
    for split_name in SPLIT_NAMES:
        entries: list[PresetEntry] = []
        pool = list(pools[split_name])
        cursor = 0
        for variant_idx, (variant_name, count) in enumerate(SPLIT_SIZES[split_name].items()):
            _vname, spec = resolve_variant(variant_name)
            for item_idx in range(count):
                keywords = pool[cursor : cursor + 4]
                cursor += 4
                entries.append(
                    {
                        "split": split_name,
                        "variant": variant_name,
                        "max_turns": int(spec["max_turns"]),
                        "max_interceptions": int(spec["max_interceptions"]),
                        "max_miscommunications": int(spec["max_miscommunications"]),
                        "keywords": list(keywords),
                        "seed": int(seed) * 10_000
                        + split_offsets[split_name]
                        + variant_idx * 50
                        + item_idx,
                    }
                )
        decks[split_name] = entries
    return decks


SPLIT_DECKS: dict[str, list[PresetEntry]] = build_split_decks(seed=0)


def split_deck(split: str, *, seed: int = 0) -> list[PresetEntry]:
    key = str(split).strip().lower()
    if key not in SPLIT_NAMES:
        raise DecryptoPresetError(
            f"Unknown Decrypto split {split!r}; expected one of {', '.join(SPLIT_NAMES)}"
        )
    decks = SPLIT_DECKS if int(seed) == 0 else build_split_decks(seed=int(seed))
    return [dict(item, keywords=list(item["keywords"])) for item in decks[key]]


def _validate_preset_entry(entry: Mapping[str, Any]) -> PresetEntry:
    keywords = entry.get("keywords")
    if not isinstance(keywords, list) or len(keywords) != 4:
        raise DecryptoPresetError("Decrypto preset must specify 4 keywords")
    return {
        "variant": str(entry.get("variant", "standard_8t")),
        "max_turns": int(entry.get("max_turns", 8)),
        "max_interceptions": int(entry.get("max_interceptions", 2)),
        "max_miscommunications": int(entry.get("max_miscommunications", 2)),
        "keywords": [str(w).strip() for w in keywords],
        "seed": int(entry.get("seed", 0)),
    }


def _load_variant_deck(
    variant: str, count: int | None, seed: int
) -> list[PresetEntry]:
    return generate_presets(
        count if count is not None and int(count) > 0 else 2,
        variant=variant,
        seed=int(seed),
    )


def default_presets(count: int = 2, seed: int = 0) -> list[PresetEntry]:
    return generate_presets(int(count), variant="standard_8t", seed=int(seed))


DECRYPTO_DECK_SPEC = PresetDeckSpec(
    env_name="decrypto",
    split_loaders={
        split_name: (lambda seed, _name=split_name: split_deck(_name, seed=seed))
        for split_name in SPLIT_NAMES
    },
    variant_names=frozenset(VARIANT_NAMES),
    variant_loader=_load_variant_deck,
    default_loader=default_presets,
    validate_entry=_validate_preset_entry,
)


def load_presets(
    deck: str, count: int | None = None, seed: int = 0
) -> list[PresetEntry]:
    """Loads a Decrypto preset deck by split, variant, or JSON file path."""
    presets = load_deck(DECRYPTO_DECK_SPEC, deck, count=count, seed=seed)
    if not presets:
        raise ValueError(f"deck {deck!r} produced no presets")
    return presets


def load_preset_file(path: str | Path) -> list[PresetEntry]:
    """Loads Decrypto presets from a JSON file via :func:`load_deck`."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Decrypto preset file not found: {target}")
    return load_deck(DECRYPTO_DECK_SPEC, str(target), count=None, seed=0)


__all__ = [
    "DECRYPTO_DECK_SPEC",
    "DECRYPTO_VARIANTS",
    "SPLIT_DECKS",
    "SPLIT_NAMES",
    "SPLIT_SIZES",
    "VARIANT_NAMES",
    "DecryptoPresetError",
    "build_split_decks",
    "default_presets",
    "generate_presets",
    "load_preset_file",
    "load_presets",
    "resolve_variant",
    "split_deck",
]
