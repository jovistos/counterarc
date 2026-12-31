# Original Leduc Hold'em deck and game rules from:
#   datamllab/rlcard (https://github.com/datamllab/rlcard, MIT License)
#   Commit: d7d0a957baf4cc7225a50522adb0164bf130a9d0
#   Zha, D., Lai, K.-H., Cao, Y., Huang, S., Wei, R., Guo, J., & Hu, X. (2019).
#   "RLCard: A Toolkit for Reinforcement Learning in Card Games." arXiv:1910.04376.

"""Deterministic Leduc Hold'em deal decks and disjoint evaluation splits.

Enumerates all 240 canonical 2-player deals ``(p0_card, p1_card, public_card,
small_blind_player)`` from the 6-card Leduc deck and partitions them into
strictly disjoint ``train``, ``val``, and ``holdout`` splits backed by
:class:`counterarc.core.presets.PresetDeckSpec`.
"""

from __future__ import annotations

import itertools
import json
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from counterarc.core.presets import PresetDeckSpec, load_deck

from .engine import LEDUC_DECK_CODES, Card

LEDUC_VARIANTS: dict[str, dict[str, Any]] = {
    "standard": {
        "small_blind": 1,
        "big_blind": 2,
        "raise_amount": 2,
        "allowed_raise_num": 2,
        "table_talk": False,
    },
    "table_talk": {
        "small_blind": 1,
        "big_blind": 2,
        "raise_amount": 2,
        "allowed_raise_num": 2,
        "table_talk": True,
    },
    "deep_raises": {
        "small_blind": 1,
        "big_blind": 2,
        "raise_amount": 2,
        "allowed_raise_num": 3,
        "table_talk": False,
    },
}
VARIANT_NAMES: tuple[str, ...] = tuple(LEDUC_VARIANTS)
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "holdout", "stratified_24", "full_240")
SPLIT_SIZES: dict[str, dict[str, int]] = {
    "train": {"standard": 12},
    "val": {"standard": 6},
    "holdout": {"standard": 16, "deep_raises": 4},
}


class LeducPresetError(ValueError):
    """Raised for malformed Leduc presets, variants, or split names."""


def _all_canonical_deals() -> list[tuple[str, str, str, int]]:
    """All 240 ordered 2-player Leduc deals (6 * 5 * 4 * 2)."""
    deals: list[tuple[str, str, str, int]] = []
    for p0, p1, pub in itertools.permutations(LEDUC_DECK_CODES, 3):
        for sb_player in (0, 1):
            deals.append((p0, p1, pub, sb_player))
    return deals


ALL_CANONICAL_DEALS: tuple[tuple[str, str, str, int], ...] = tuple(_all_canonical_deals())


def resolve_variant(variant: str | None = None) -> tuple[str, dict[str, Any]]:
    key = "standard" if variant is None else str(variant).strip()
    if key not in LEDUC_VARIANTS:
        raise LeducPresetError(
            f"Unknown Leduc variant {variant!r}; expected one of {', '.join(VARIANT_NAMES)}"
        )
    return key, dict(LEDUC_VARIANTS[key])


def generate_presets(
    count: int,
    *,
    variant: str | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Generates deterministic 2-player Leduc Hold'em deal presets."""
    n = int(count)
    if n < 0:
        raise LeducPresetError("count must be non-negative")
    variant_name, spec = resolve_variant(variant)
    rng = random.Random(int(seed))
    pool = list(ALL_CANONICAL_DEALS)
    rng.shuffle(pool)
    presets: list[dict[str, Any]] = []
    cursor = 0
    for index in range(n):
        if cursor >= len(pool):
            rng.shuffle(pool)
            cursor = 0
        p0, p1, pub, sb_player = pool[cursor]
        cursor += 1
        presets.append(
            {
                "variant": variant_name,
                "num_players": 2,
                "small_blind": int(spec["small_blind"]),
                "big_blind": int(spec["big_blind"]),
                "raise_amount": int(spec["raise_amount"]),
                "allowed_raise_num": int(spec["allowed_raise_num"]),
                "table_talk": bool(spec["table_talk"]),
                "hands": [p0, p1],
                "public_card": pub,
                "small_blind_player": int(sb_player),
                "seed": int(seed) * 10_000 + index,
            }
        )
    return presets


def _build_stratified_24() -> list[dict[str, Any]]:
    """24 canonical deals covering every valid (r0, r1, pub_rank) triple once.

    Alternates small_blind_player in {0, 1} deterministically; paired duplicate
    play yields 48 hands covering all 24 rank combinations in both seats.
    """
    spec = LEDUC_VARIANTS["standard"]
    seen_triples: set[tuple[str, str, str]] = set()
    entries: list[dict[str, Any]] = []
    idx = 0
    for p0, p1, pub in itertools.permutations(LEDUC_DECK_CODES, 3):
        triple = (p0[1], p1[1], pub[1])
        if triple in seen_triples:
            continue
        seen_triples.add(triple)
        entries.append(
            {
                "split": "stratified_24",
                "variant": "standard",
                "num_players": 2,
                "small_blind": int(spec["small_blind"]),
                "big_blind": int(spec["big_blind"]),
                "raise_amount": int(spec["raise_amount"]),
                "allowed_raise_num": int(spec["allowed_raise_num"]),
                "table_talk": False,
                "hands": [p0, p1],
                "public_card": pub,
                "small_blind_player": idx % 2,
                "seed": 50_000 + idx,
            }
        )
        idx += 1
    return entries


def _build_full_240() -> list[dict[str, Any]]:
    """All 240 canonical 2-player deals (480 duplicate hands, zero deal luck)."""
    spec = LEDUC_VARIANTS["standard"]
    return [
        {
            "split": "full_240",
            "variant": "standard",
            "num_players": 2,
            "small_blind": int(spec["small_blind"]),
            "big_blind": int(spec["big_blind"]),
            "raise_amount": int(spec["raise_amount"]),
            "allowed_raise_num": int(spec["allowed_raise_num"]),
            "table_talk": False,
            "hands": [p0, p1],
            "public_card": pub,
            "small_blind_player": int(sb_player),
            "seed": 60_000 + idx,
        }
        for idx, (p0, p1, pub, sb_player) in enumerate(ALL_CANONICAL_DEALS)
    ]


def build_split_decks(*, seed: int = 0) -> dict[str, list[dict[str, Any]]]:
    """Builds strictly disjoint ``train``, ``val``, and ``holdout`` deal decks."""
    rng = random.Random(int(seed))
    deals = list(ALL_CANONICAL_DEALS)
    rng.shuffle(deals)

    decks: dict[str, list[dict[str, Any]]] = {}
    cursor = 0
    split_offsets = {"train": 0, "val": 100, "holdout": 200}
    for split_name in ("train", "val", "holdout"):
        entries: list[dict[str, Any]] = []
        for variant_idx, (variant_name, count) in enumerate(
            SPLIT_SIZES[split_name].items()
        ):
            _vname, spec = resolve_variant(variant_name)
            for item_idx in range(count):
                p0, p1, pub, sb_player = deals[cursor]
                cursor += 1
                entries.append(
                    {
                        "split": split_name,
                        "variant": variant_name,
                        "num_players": 2,
                        "small_blind": int(spec["small_blind"]),
                        "big_blind": int(spec["big_blind"]),
                        "raise_amount": int(spec["raise_amount"]),
                        "allowed_raise_num": int(spec["allowed_raise_num"]),
                        "table_talk": bool(spec["table_talk"]),
                        "hands": [p0, p1],
                        "public_card": pub,
                        "small_blind_player": int(sb_player),
                        "seed": int(seed) * 10_000
                        + split_offsets[split_name]
                        + variant_idx * 50
                        + item_idx,
                    }
                )
        decks[split_name] = entries
    return decks


SPLIT_DECKS: dict[str, list[dict[str, Any]]] = build_split_decks(seed=0)
STRATIFIED_24_DECK: list[dict[str, Any]] = _build_stratified_24()
FULL_240_DECK: list[dict[str, Any]] = _build_full_240()


def split_deck(split: str, *, seed: int = 0) -> list[dict[str, Any]]:
    key = str(split).strip().lower()
    if key not in SPLIT_NAMES:
        raise LeducPresetError(
            f"Unknown Leduc split {split!r}; expected one of {', '.join(SPLIT_NAMES)}"
        )
    if key == "stratified_24":
        return [dict(item, hands=list(item["hands"])) for item in STRATIFIED_24_DECK]
    if key == "full_240":
        return [dict(item, hands=list(item["hands"])) for item in FULL_240_DECK]
    decks = SPLIT_DECKS if int(seed) == 0 else build_split_decks(seed=int(seed))
    return [dict(item, hands=list(item["hands"])) for item in decks[key]]


def validate_preset_entry(
    entry: Mapping[str, Any], *, default_seed: int = 0
) -> dict[str, Any]:
    """Validates and normalizes one Leduc JSON preset object."""
    raw_hands = entry.get("hands")
    hands = (
        [Card.from_index(str(c)).get_index() for c in raw_hands]
        if isinstance(raw_hands, list)
        else None
    )
    if hands is not None and len(hands) != 2:
        raise LeducPresetError("Leduc preset must specify 2 hands")
    raw_pub = entry.get("public_card")
    pub = Card.from_index(str(raw_pub)).get_index() if raw_pub is not None else None
    sb_default = int(entry.get("small_blind", 1))
    bb_default = int(entry.get("big_blind", 2 * sb_default))
    return {
        "variant": str(entry.get("variant", "standard")),
        "num_players": 2,
        "small_blind": sb_default,
        "big_blind": bb_default,
        "raise_amount": int(entry.get("raise_amount", bb_default)),
        "allowed_raise_num": int(entry.get("allowed_raise_num", 2)),
        "table_talk": bool(entry.get("table_talk", False)),
        "hands": hands,
        "public_card": pub,
        "small_blind_player": (
            int(entry["small_blind_player"])
            if entry.get("small_blind_player") is not None
            else None
        ),
        "seed": int(entry.get("seed", default_seed)),
    }


def load_preset_file(path: str | Path) -> list[dict[str, Any]]:
    """Loads Leduc Hold'em presets from a JSON file."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Leduc preset file not found: {target}")
    raw = json.loads(target.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("presets"), list):
        items = raw["presets"]
    elif isinstance(raw, list):
        items = raw
    else:
        raise LeducPresetError(f"Unsupported Leduc preset file format in {target}")
    presets: list[dict[str, Any]] = []
    for index, entry in enumerate(items):
        if not isinstance(entry, Mapping):
            raise LeducPresetError(f"Preset #{index} must be a JSON object")
        presets.append(validate_preset_entry(entry, default_seed=index))
    return presets


def _load_variant_deck(
    variant: str, count: int | None, seed: int
) -> list[dict[str, Any]]:
    effective = int(count) if count else 2
    return generate_presets(effective, variant=variant, seed=seed)


LEDUC_PRESET_SPEC = PresetDeckSpec(
    env_name="leduc",
    split_loaders={
        "train": lambda seed: split_deck("train", seed=seed),
        "val": lambda seed: split_deck("val", seed=seed),
        "holdout": lambda seed: split_deck("holdout", seed=seed),
        "stratified_24": lambda seed: split_deck("stratified_24", seed=seed),
        "full_240": lambda seed: split_deck("full_240", seed=seed),
    },
    variant_names=frozenset(VARIANT_NAMES),
    variant_loader=_load_variant_deck,
    default_loader=lambda count, seed: generate_presets(count, variant="standard", seed=seed),
    validate_entry=validate_preset_entry,
)


def load_leduc_deck(
    name_or_path: str,
    *,
    count: int | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Loads any Leduc split, variant, or JSON deck via :func:`core.presets.load_deck`."""
    return load_deck(LEDUC_PRESET_SPEC, name_or_path, count=count, seed=seed)


__all__ = [
    "ALL_CANONICAL_DEALS",
    "FULL_240_DECK",
    "LEDUC_PRESET_SPEC",
    "LEDUC_VARIANTS",
    "SPLIT_DECKS",
    "SPLIT_NAMES",
    "SPLIT_SIZES",
    "STRATIFIED_24_DECK",
    "VARIANT_NAMES",
    "LeducPresetError",
    "build_split_decks",
    "generate_presets",
    "load_leduc_deck",
    "load_preset_file",
    "resolve_variant",
    "split_deck",
    "validate_preset_entry",
]
