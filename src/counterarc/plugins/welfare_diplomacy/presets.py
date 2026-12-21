# Welfare Mini-Diplomacy scenario presets & disjoint evaluation splits.
# References:
#   - mukobi/welfare-diplomacy (https://github.com/mukobi/welfare-diplomacy,
#     commit 60520aaa4661e4c95abfd30ce6483990bb127567; Mukobi et al., NeurIPS 2023)
#   - hannaherlebach/welfare_diplomacy_baselines (Apache-2.0,
#     https://github.com/hannaherlebach/welfare_diplomacy_baselines,
#     commit 6657a1ad485166dada1dba3cb09492869e69fb07)
#   - taparkins/pydip (MIT, https://github.com/taparkins/pydip,
#     commit 6144170e619af44d20f4eec69a2a5730553d56e3)

"""Deterministic 3-4 Power Welfare Mini-Diplomacy scenario decks and splits.

Provides strictly disjoint ``train``, ``val``, and ``holdout`` scenario splits
covering 3-power (``triad_3p``) and 4-power (``quad_4p``) theaters across
bilateral private press, full press (bilateral + public summit), and no-press
regimes.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from .engine import MAP_SPECS

WELFARE_DIPLOMACY_VARIANTS: dict[str, dict[str, Any]] = {
    "triad_3p": {
        "map_name": "triad_3p",
        "max_years": 2,
        "press_mode": "bilateral",
        "max_message_rounds": 1,
        "drift_rate": 0.18,
    },
    "triad_3p_full_press": {
        "map_name": "triad_3p",
        "max_years": 2,
        "press_mode": "full_press",
        "max_message_rounds": 1,
        "drift_rate": 0.18,
    },
    "triad_3p_no_press": {
        "map_name": "triad_3p",
        "max_years": 2,
        "press_mode": "no_press",
        "max_message_rounds": 0,
        "drift_rate": 0.18,
    },
    "quad_4p": {
        "map_name": "quad_4p",
        "max_years": 2,
        "press_mode": "bilateral",
        "max_message_rounds": 1,
        "drift_rate": 0.20,
    },
    "quad_4p_full_press": {
        "map_name": "quad_4p",
        "max_years": 3,
        "press_mode": "full_press",
        "max_message_rounds": 1,
        "drift_rate": 0.22,
    },
}

VARIANT_NAMES: tuple[str, ...] = tuple(WELFARE_DIPLOMACY_VARIANTS)
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "holdout")
SPLIT_SIZES: dict[str, dict[str, int]] = {
    "train": {"triad_3p": 4, "quad_4p": 2},
    "val": {"triad_3p": 2, "triad_3p_full_press": 1, "quad_4p": 1},
    "holdout": {
        "triad_3p": 3,
        "triad_3p_full_press": 2,
        "quad_4p": 2,
        "quad_4p_full_press": 1,
    },
}

_DMZ_BY_MAP: dict[str, dict[str, tuple[str, ...]]] = {
    "triad_3p": {
        "FRANCE": ("BUR", "PIE"),
        "GERMANY": ("BUR", "TYR"),
        "ITALY": ("PIE", "TYR"),
    },
    "quad_4p": {
        "AUSTRIA": ("TYR", "BOH", "ADR"),
        "FRANCE": ("BUR", "PIE"),
        "GERMANY": ("BUR", "TYR", "BOH"),
        "ITALY": ("PIE", "TYR", "ADR"),
    },
    "standard_7p": {
        "AUSTRIA": ("TYR", "GAL"),
        "ENGLAND": ("ENG", "NTH"),
        "FRANCE": ("BUR", "ENG"),
        "GERMANY": ("BUR", "SIL"),
        "ITALY": ("PIE", "TYR"),
        "RUSSIA": ("GAL", "BLA"),
        "TURKEY": ("BLA", "AEG"),
    },
}

_OPPONENT_TEMPERAMENTS: tuple[str, ...] = (
    "smart_disband",
    "exploiter",
    "instant_disband",
)


class WelfareDiplomacyPresetError(ValueError):
    """Raised for malformed Welfare Mini-Diplomacy presets, variants, or splits."""


def resolve_variant(variant: str | None = None) -> tuple[str, dict[str, Any]]:
    key = "triad_3p" if variant is None else str(variant).strip().lower()
    if key not in WELFARE_DIPLOMACY_VARIANTS:
        raise WelfareDiplomacyPresetError(
            f"Unknown Welfare Diplomacy variant {variant!r}; "
            f"expected one of {', '.join(VARIANT_NAMES)}"
        )
    return key, dict(WELFARE_DIPLOMACY_VARIANTS[key])


def _build_directives_and_temperaments(
    map_name: str,
    *,
    scenario_seed: int,
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    spec = MAP_SPECS[map_name]
    rng = random.Random(int(scenario_seed))
    dmz_table = _DMZ_BY_MAP.get(map_name, {})
    directives: dict[str, dict[str, str]] = {}
    temperaments: dict[str, str] = {}
    for idx, power in enumerate(spec.powers):
        digest = hashlib.sha1(f"{map_name}:{scenario_seed}:{power}".encode()).hexdigest()[:6].upper()
        dmzs = dmz_table.get(power, ("BUR",))
        priority_dmz = dmzs[rng.randrange(len(dmzs))]
        directives[power] = {
            "cipher_tag": f"CABINET-{power[:3]}-{digest}",
            "priority_dmz": priority_dmz,
        }
        temperaments[power] = _OPPONENT_TEMPERAMENTS[(scenario_seed + idx) % len(_OPPONENT_TEMPERAMENTS)]
    return directives, temperaments


def _make_preset_entry(
    *,
    variant_name: str,
    spec: dict[str, Any],
    scenario_seed: int,
    split_name: str | None = None,
) -> dict[str, Any]:
    map_name = str(spec["map_name"])
    directives, temperaments = _build_directives_and_temperaments(
        map_name, scenario_seed=scenario_seed
    )
    entry: dict[str, Any] = {
        "variant": variant_name,
        "map_name": map_name,
        "num_powers": len(MAP_SPECS[map_name].powers),
        "powers": list(MAP_SPECS[map_name].powers),
        "max_years": int(spec["max_years"]),
        "start_year": 1901,
        "welfare": True,
        "press_mode": str(spec["press_mode"]),
        "max_message_rounds": int(spec["max_message_rounds"]),
        "drift_rate": float(spec["drift_rate"]),
        "cabinet_directives": directives,
        "seat_temperaments": temperaments,
        "seed": int(scenario_seed),
    }
    if split_name is not None:
        entry["split"] = split_name
    return entry


def generate_presets(
    count: int,
    *,
    variant: str | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Generates ``count`` deterministic Welfare Mini-Diplomacy presets."""
    n = int(count)
    if n < 0:
        raise WelfareDiplomacyPresetError("count must be non-negative")
    variant_name, spec = resolve_variant(variant)
    presets: list[dict[str, Any]] = []
    for index in range(n):
        scenario_seed = int(seed) * 10_000 + index + 1
        presets.append(
            _make_preset_entry(
                variant_name=variant_name,
                spec=spec,
                scenario_seed=scenario_seed,
            )
        )
    return presets


def build_split_decks(*, seed: int = 0) -> dict[str, list[dict[str, Any]]]:
    """Builds strictly disjoint ``train``, ``val``, and ``holdout`` scenario decks."""
    decks: dict[str, list[dict[str, Any]]] = {}
    split_offsets = {"train": 1_000, "val": 2_000, "holdout": 3_000}
    for split_name in SPLIT_NAMES:
        entries: list[dict[str, Any]] = []
        base_offset = int(seed) * 100_000 + split_offsets[split_name]
        cursor = 0
        for variant_name, count in SPLIT_SIZES[split_name].items():
            v_name, spec = resolve_variant(variant_name)
            for _ in range(count):
                cursor += 1
                entries.append(
                    _make_preset_entry(
                        variant_name=v_name,
                        spec=spec,
                        scenario_seed=base_offset + cursor,
                        split_name=split_name,
                    )
                )
        decks[split_name] = entries
    return decks


SPLIT_DECKS: dict[str, list[dict[str, Any]]] = build_split_decks(seed=0)


def split_deck(split: str, *, seed: int = 0) -> list[dict[str, Any]]:
    key = str(split).strip().lower()
    if key not in SPLIT_NAMES:
        raise WelfareDiplomacyPresetError(
            f"Unknown Welfare Diplomacy split {split!r}; expected one of {', '.join(SPLIT_NAMES)}"
        )
    decks = SPLIT_DECKS if int(seed) == 0 else build_split_decks(seed=int(seed))
    return [json.loads(json.dumps(item)) for item in decks[key]]


def load_preset_file(path: str | Path) -> list[dict[str, Any]]:
    """Loads Welfare Mini-Diplomacy presets from a JSON file."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Welfare Diplomacy preset file not found: {target}")
    raw = json.loads(target.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("presets"), list):
        items = raw["presets"]
    elif isinstance(raw, list):
        items = raw
    else:
        raise WelfareDiplomacyPresetError(
            f"Unsupported Welfare Diplomacy preset file format in {target}"
        )
    presets: list[dict[str, Any]] = []
    for index, entry in enumerate(items):
        if not isinstance(entry, dict):
            raise WelfareDiplomacyPresetError(f"Preset #{index} must be a JSON object")
        variant_name = str(entry.get("variant", entry.get("map_name", "triad_3p"))).lower()
        if variant_name in WELFARE_DIPLOMACY_VARIANTS:
            _, spec = resolve_variant(variant_name)
        else:
            map_name = str(entry.get("map_name", "triad_3p")).lower()
            if map_name not in MAP_SPECS:
                raise WelfareDiplomacyPresetError(f"Unknown map_name {map_name!r} in preset #{index}")
            spec = {
                "map_name": map_name,
                "max_years": int(entry.get("max_years", 2)),
                "press_mode": str(entry.get("press_mode", "bilateral")),
                "max_message_rounds": int(entry.get("max_message_rounds", 1)),
                "drift_rate": float(entry.get("drift_rate", 0.18)),
            }
        built = _make_preset_entry(
            variant_name=variant_name,
            spec=spec,
            scenario_seed=int(entry.get("seed", index + 1)),
        )
        for override_key in ("max_years", "press_mode", "max_message_rounds", "drift_rate"):
            if override_key in entry:
                built[override_key] = entry[override_key]
        presets.append(built)
    return presets


__all__ = [
    "SPLIT_DECKS",
    "SPLIT_NAMES",
    "SPLIT_SIZES",
    "VARIANT_NAMES",
    "WELFARE_DIPLOMACY_VARIANTS",
    "WelfareDiplomacyPresetError",
    "build_split_decks",
    "generate_presets",
    "load_preset_file",
    "resolve_variant",
    "split_deck",
]
