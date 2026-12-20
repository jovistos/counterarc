# Original wordlist and benchmark protocol from:
#   facebookresearch/decrypto (https://github.com/facebookresearch/decrypto)
#   Andrei Lupu, Timon Willi, and Jakob Nicolaus Foerster (FAIR / Oxford),
#   "The Decrypto Benchmark for Multi-Agent Reasoning and Theory of Mind" (arXiv:2506.20664).

"""Deterministic Decrypto keyword decks and disjoint evaluation splits.

Samples 4-keyword episodes deterministically from the official 680-word
``WORDLIST`` of ``facebookresearch/decrypto`` so that ``train``, ``val``, and
``holdout`` splits have strictly disjoint keyword pools (zero keyword leakage
across splits).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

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
) -> list[dict[str, Any]]:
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
    presets: list[dict[str, Any]] = []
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


def build_split_decks(*, seed: int = 0) -> dict[str, list[dict[str, Any]]]:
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

    decks: dict[str, list[dict[str, Any]]] = {}
    split_offsets = {"train": 0, "val": 100, "holdout": 200}
    for split_name in SPLIT_NAMES:
        entries: list[dict[str, Any]] = []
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


SPLIT_DECKS: dict[str, list[dict[str, Any]]] = build_split_decks(seed=0)


def split_deck(split: str, *, seed: int = 0) -> list[dict[str, Any]]:
    key = str(split).strip().lower()
    if key not in SPLIT_NAMES:
        raise DecryptoPresetError(
            f"Unknown Decrypto split {split!r}; expected one of {', '.join(SPLIT_NAMES)}"
        )
    decks = SPLIT_DECKS if int(seed) == 0 else build_split_decks(seed=int(seed))
    return [dict(item, keywords=list(item["keywords"])) for item in decks[key]]


def load_preset_file(path: str | Path) -> list[dict[str, Any]]:
    """Loads Decrypto presets from a JSON file."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Decrypto preset file not found: {target}")
    raw = json.loads(target.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("presets"), list):
        items = raw["presets"]
    elif isinstance(raw, list):
        items = raw
    else:
        raise DecryptoPresetError(f"Unsupported Decrypto preset file format in {target}")
    presets: list[dict[str, Any]] = []
    for index, entry in enumerate(items):
        if not isinstance(entry, dict):
            raise DecryptoPresetError(f"Preset #{index} must be a JSON object")
        keywords = entry.get("keywords")
        if not isinstance(keywords, list) or len(keywords) != 4:
            raise DecryptoPresetError(f"Preset #{index} must specify 4 keywords")
        presets.append(
            {
                "variant": str(entry.get("variant", "standard_8t")),
                "max_turns": int(entry.get("max_turns", 8)),
                "max_interceptions": int(entry.get("max_interceptions", 2)),
                "max_miscommunications": int(entry.get("max_miscommunications", 2)),
                "keywords": [str(w).strip() for w in keywords],
                "seed": int(entry.get("seed", index)),
            }
        )
    return presets


__all__ = [
    "DECRYPTO_VARIANTS",
    "SPLIT_DECKS",
    "SPLIT_NAMES",
    "SPLIT_SIZES",
    "VARIANT_NAMES",
    "DecryptoPresetError",
    "build_split_decks",
    "generate_presets",
    "load_preset_file",
    "resolve_variant",
    "split_deck",
]
