"""Deterministic Avalon variant decks and locked splits.

Built on ``counterarc.core.presets.PresetDeckSpec`` and ``load_deck``.
The role compositions and quest schedules match the upstream Avalon-LLM /
AvalonBench variant tables (https://github.com/jonathanmli/Avalon-LLM;
Light et al., 2023, arXiv:2310.05036; Light et al., ICLR 2025,
arXiv:2408.10635). Three disjoint splits are exposed: ``train``, ``val``,
and ``holdout``.
"""

from __future__ import annotations

import itertools
import json
import os
import random
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from counterarc.core.presets import PresetDeckSpec, load_deck

ROLE_VARIANTS: dict[str, dict[str, Any]] = {
    "5p_standard": {
        "num_players": 5,
        "role_counts": {"Merlin": 1, "Assassin": 1, "Minion": 1, "Servant": 2},
        "team_sizes": (2, 3, 2, 3, 3),
        "fails_required": (1, 1, 1, 1, 1),
    },
    "6p_percival_morgana": {
        "num_players": 6,
        "role_counts": {
            "Merlin": 1,
            "Percival": 1,
            "Servant": 2,
            "Assassin": 1,
            "Morgana": 1,
        },
        "team_sizes": (2, 3, 4, 3, 4),
        "fails_required": (1, 1, 1, 1, 1),
    },
    "7p_mordred": {
        "num_players": 7,
        "role_counts": {
            "Merlin": 1,
            "Percival": 1,
            "Servant": 2,
            "Assassin": 1,
            "Morgana": 1,
            "Mordred": 1,
        },
        "team_sizes": (2, 3, 3, 4, 4),
        "fails_required": (1, 1, 1, 2, 1),
    },
    "7p_oberon": {
        "num_players": 7,
        "role_counts": {
            "Merlin": 1,
            "Servant": 3,
            "Assassin": 1,
            "Minion": 1,
            "Oberon": 1,
        },
        "team_sizes": (2, 3, 3, 4, 4),
        "fails_required": (1, 1, 1, 2, 1),
    },
}
VARIANT_NAMES: tuple[str, ...] = tuple(ROLE_VARIANTS)
DEFAULT_VARIANT_BY_PLAYERS: dict[int, str] = {
    5: "5p_standard",
    6: "6p_percival_morgana",
    7: "7p_mordred",
}
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "holdout")
SPLIT_SIZES: dict[str, dict[str, int]] = {
    "train": {"5p_standard": 8, "6p_percival_morgana": 4},
    "val": {"5p_standard": 4, "6p_percival_morgana": 2},
    "holdout": {
        "5p_standard": 15,
        "6p_percival_morgana": 10,
        "7p_oberon": 5,
        "7p_mordred": 5,
    },
}

ROLE_COUNTS: dict[str, int] = dict(ROLE_VARIANTS["5p_standard"]["role_counts"])
SCENARIO_ROLE_AT_ZERO: dict[str, str | None] = {
    "servant": "Servant",
    "assassin": "Assassin",
    "merlin": "Merlin",
    "percival": "Percival",
    "morgana": "Morgana",
    "mordred": "Mordred",
    "oberon": "Oberon",
    "minion": "Minion",
    "self_play": None,
}
DEFAULT_SCENARIOS = tuple(SCENARIO_ROLE_AT_ZERO)


class PresetError(ValueError):
    """Raised for malformed presets, decks, or variant references."""


def resolve_variant(
    variant: str | None = None, *, num_players: int | None = None
) -> tuple[str, dict[str, Any]]:
    if variant is not None:
        key = str(variant).strip()
        if key not in ROLE_VARIANTS:
            raise PresetError(
                f"Unknown variant {variant!r}; expected one of {', '.join(VARIANT_NAMES)}"
            )
        info = ROLE_VARIANTS[key]
        if num_players is not None and int(num_players) != int(info["num_players"]):
            raise PresetError(
                f"Variant {key!r} has {info['num_players']} players, not {num_players}"
            )
        return key, info
    players = 5 if num_players is None else int(num_players)
    resolved_key = DEFAULT_VARIANT_BY_PLAYERS.get(players)
    if resolved_key is None:
        raise PresetError(
            f"CounterArc Avalon supports 5, 6, and 7 players; got {players}"
        )
    return resolved_key, ROLE_VARIANTS[resolved_key]


def _variant_for_counts(counts: dict[str, int], num_players: int) -> str | None:
    for name, info in ROLE_VARIANTS.items():
        if int(info["num_players"]) != int(num_players):
            continue
        if dict(info["role_counts"]) == counts:
            return name
    return None


def validate_preset(
    preset: Mapping[str, Any],
    *,
    num_players: int | None = None,
    variant: str | None = None,
) -> dict[str, Any]:
    if not isinstance(preset, Mapping):
        raise PresetError(f"Preset must be a JSON object, got {type(preset).__name__}")
    for key in ("num_players", "quest_leader", "role_names"):
        if key not in preset:
            raise PresetError(f"Preset is missing required key {key!r}")
    if num_players is None:
        num_players = int(preset["num_players"])
    if int(preset["num_players"]) != int(num_players):
        raise PresetError(
            f"Preset num_players={preset['num_players']} does not match expected {num_players}"
        )
    role_names = [str(role) for role in preset["role_names"]]
    if len(role_names) != int(num_players):
        raise PresetError(
            f"Preset has {len(role_names)} role_names for {num_players} players: {role_names}"
        )
    counts: dict[str, int] = {}
    for role in role_names:
        counts[role] = counts.get(role, 0) + 1
    if variant is None:
        variant = _variant_for_counts(counts, int(num_players))
    if variant is None:
        raise PresetError(
            f"Unsupported {num_players}-player role composition {counts}; expected one of "
            + ", ".join(
                name
                for name in VARIANT_NAMES
                if int(ROLE_VARIANTS[name]["num_players"]) == int(num_players)
            )
        )
    _key, info = resolve_variant(variant, num_players=num_players)
    if counts != dict(info["role_counts"]):
        raise PresetError(
            f"Unsupported role composition {counts} for variant {variant!r}; "
            f"expected {info['role_counts']}"
        )
    leader = int(preset["quest_leader"])
    if leader < 0 or leader >= int(num_players):
        raise PresetError(f"quest_leader {leader} outside 0..{num_players - 1}")
    return {
        "num_players": int(num_players),
        "quest_leader": leader,
        "role_names": role_names,
    }


def load_preset_file(
    path: str | Path, *, num_players: int | None = None, variant: str | None = None
) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.is_file():
        raise PresetError(f"Preset file not found: {source}")
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise PresetError(f"Preset file {source} must contain a JSON list")
    if variant is not None:
        _key, info = resolve_variant(variant)
        if num_players is not None and int(num_players) != int(info["num_players"]):
            raise PresetError(
                f"Variant {variant!r} has {info['num_players']} players, not {num_players}"
            )
        num_players = int(info["num_players"])
    return [
        validate_preset(item, num_players=num_players, variant=variant)
        for item in data
    ]


def _unique_role_multiset(roles: Sequence[str]) -> list[tuple[str, ...]]:
    return sorted(set(itertools.permutations(roles)))


def _variant_roles(variant: str) -> list[str]:
    _key, info = resolve_variant(variant)
    roles: list[str] = []
    for role, count in dict(info["role_counts"]).items():
        roles.extend([role] * int(count))
    return roles


def all_role_permutations(
    *,
    scenario: str = "self_play",
    num_players: int | None = None,
    variant: str | None = None,
) -> list[tuple[str, ...]]:
    """Returns every valid role layout for a scenario and variant."""
    key, _info = resolve_variant(variant, num_players=num_players)
    if scenario not in SCENARIO_ROLE_AT_ZERO:
        raise PresetError(
            f"Unknown scenario {scenario!r}; expected {', '.join(DEFAULT_SCENARIOS)}"
        )
    roles = _variant_roles(key)
    fixed_role = SCENARIO_ROLE_AT_ZERO[scenario]
    if fixed_role is None:
        return _unique_role_multiset(roles)
    if fixed_role not in roles:
        raise PresetError(
            f"Scenario {scenario!r} requires role {fixed_role!r}, absent from {key!r}"
        )
    roles.remove(fixed_role)
    return [(fixed_role, *perm) for perm in _unique_role_multiset(roles)]


def generate_presets(
    num_games: int,
    *,
    scenario: str = "servant",
    seed: int = 0,
    num_players: int | None = None,
    variant: str | None = None,
) -> list[dict[str, Any]]:
    """Builds a deterministic N-game preset list."""
    count = int(num_games)
    if count < 1:
        raise PresetError("num_games must be >= 1")
    key, info = resolve_variant(variant, num_players=num_players)
    players = int(info["num_players"])
    deck = all_role_permutations(scenario=scenario, num_players=players, variant=key)
    rng = random.Random(int(seed))
    rng.shuffle(deck)
    leader_offset = int(seed) % players
    presets: list[dict[str, Any]] = []
    for index in range(count):
        presets.append(
            {
                "num_players": players,
                "quest_leader": (leader_offset + index) % players,
                "role_names": list(deck[index % len(deck)]),
            }
        )
    return presets


def build_split_decks(*, seed: int = 0) -> dict[str, list[dict[str, Any]]]:
    """Builds disjoint deterministic train/val/holdout decks."""
    rng = random.Random(int(seed))
    decks: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLIT_NAMES}
    for variant in VARIANT_NAMES:
        layouts = _unique_role_multiset(_variant_roles(variant))
        rng.shuffle(layouts)
        cursor = 0
        players = int(ROLE_VARIANTS[variant]["num_players"])
        for split in SPLIT_NAMES:
            size = int(SPLIT_SIZES[split].get(variant, 0))
            if size <= 0:
                continue
            if cursor + size > len(layouts):
                raise PresetError(
                    f"Variant {variant!r} has only {len(layouts)} layouts; "
                    f"split {split!r} requested {size} after {cursor}"
                )
            for offset in range(size):
                decks[split].append(
                    {
                        "num_players": players,
                        "quest_leader": (cursor + offset) % players,
                        "role_names": list(layouts[cursor + offset]),
                    }
                )
            cursor += size
    return decks


SPLIT_DECKS: dict[str, list[dict[str, Any]]] = build_split_decks(seed=0)


def _role_counts(role_names: Sequence[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for role in role_names:
        counts[str(role)] = counts.get(str(role), 0) + 1
    return counts


def split_deck(
    split: str, *, seed: int = 0, variant: str | None = None
) -> list[dict[str, Any]]:
    """Returns one split, optionally filtered to a single variant."""
    if split not in SPLIT_NAMES:
        raise PresetError(
            f"Unknown split {split!r}; expected one of {', '.join(SPLIT_NAMES)}"
        )
    decks = SPLIT_DECKS if int(seed) == 0 else build_split_decks(seed=seed)
    presets = decks[split]
    if variant is None:
        return [dict(preset, role_names=list(preset["role_names"])) for preset in presets]
    _key, info = resolve_variant(variant)
    player_count = int(info["num_players"])
    return [
        dict(preset, role_names=list(preset["role_names"]))
        for preset in presets
        if int(preset["num_players"]) == player_count
        and _variant_for_counts(_role_counts(preset["role_names"]), player_count)
        == variant
    ]


def _default_crossplay_path() -> Path:
    configured = os.environ.get("AVALON_LLM_DATA_DIR")
    if configured:
        return Path(configured) / "avalon" / "presets_5p_crossplay_15_seed0.json"
    work_root = Path(__file__).resolve().parents[5]
    return (
        work_root
        / "Avalon-LLM"
        / "data"
        / "avalon"
        / "presets_5p_crossplay_15_seed0.json"
    )


def load_crossplay_15_presets(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Compatibility loader for the 15-preset upstream 5p cross-play deck."""
    source = Path(path) if path is not None else _default_crossplay_path()
    loaded = load_preset_file(source, num_players=5, variant="5p_standard")
    if len(loaded) != 15:
        raise PresetError(
            f"Expected 15 cross-play presets in {source}, found {len(loaded)}"
        )
    return loaded


load_presets_5p_crossplay_15_seed0: Callable[..., list[dict[str, Any]]] = (
    load_crossplay_15_presets
)


def _split_loader(name: str) -> Callable[[int], list[dict[str, Any]]]:
    def _load(seed: int) -> list[dict[str, Any]]:
        return split_deck(name, seed=int(seed))

    return _load


def _load_variant(
    variant: str, count: int | None, seed: int
) -> list[dict[str, Any]]:
    return generate_presets(
        int(count) if count is not None else 2,
        scenario="self_play",
        variant=variant,
        seed=int(seed),
    )


def default_presets(count: int, seed: int = 0) -> list[dict[str, Any]]:
    """Default Avalon benchmark presets: self-play ``5p_standard``."""
    return generate_presets(
        int(count),
        scenario="self_play",
        seed=int(seed),
        variant="5p_standard",
    )


AVALON_PRESET_DECK_SPEC = PresetDeckSpec(
    env_name="avalon",
    split_loaders={name: _split_loader(name) for name in SPLIT_NAMES},
    named_loaders={
        "crossplay15": lambda _count, _seed: load_crossplay_15_presets(),
        "crossplay_15": lambda _count, _seed: load_crossplay_15_presets(),
        "upstream_crossplay_15": lambda _count, _seed: load_crossplay_15_presets(),
    },
    variant_names=frozenset(VARIANT_NAMES),
    variant_loader=_load_variant,
    default_loader=default_presets,
    validate_entry=validate_preset,
)


def load_avalon_presets(
    deck: str, count: int | None = None, seed: int = 0
) -> list[dict[str, Any]]:
    """Loads an Avalon deck by split, variant, named deck, or JSON file path."""
    presets = load_deck(AVALON_PRESET_DECK_SPEC, deck, count=count, seed=int(seed))
    if not presets:
        raise ValueError(f"deck {deck!r} produced no presets")
    return presets


__all__ = [
    "AVALON_PRESET_DECK_SPEC",
    "DEFAULT_SCENARIOS",
    "DEFAULT_VARIANT_BY_PLAYERS",
    "PresetError",
    "ROLE_COUNTS",
    "ROLE_VARIANTS",
    "SCENARIO_ROLE_AT_ZERO",
    "SPLIT_DECKS",
    "SPLIT_NAMES",
    "SPLIT_SIZES",
    "VARIANT_NAMES",
    "all_role_permutations",
    "build_split_decks",
    "default_presets",
    "generate_presets",
    "load_avalon_presets",
    "load_crossplay_15_presets",
    "load_preset_file",
    "load_presets_5p_crossplay_15_seed0",
    "resolve_variant",
    "split_deck",
    "validate_preset",
]
