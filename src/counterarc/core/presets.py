"""Domain-neutral preset deck specification and cached deep-copy loader.

Lives in ``core/`` so both ``plugins/<env>/presets.py`` and ``package.py`` can
import it legally under the 5-layer DAG.
"""

from __future__ import annotations

import copy
import json
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PresetEntry = dict[str, Any]
SplitLoader = Callable[[int], list[PresetEntry]]
VariantLoader = Callable[[str, int | None, int], list[PresetEntry]]
EntryValidator = Callable[[Mapping[str, Any]], PresetEntry]


@dataclass(frozen=True)
class PresetDeckSpec:
    """Declarative split, named-deck, variant, and JSON loader specification."""

    env_name: str
    split_loaders: Mapping[str, SplitLoader] = field(default_factory=dict)
    named_loaders: Mapping[str, Callable[[int | None, int], list[PresetEntry]]] = field(
        default_factory=dict
    )
    variant_names: frozenset[str] = frozenset()
    variant_loader: VariantLoader | None = None
    default_loader: Callable[[int, int], list[PresetEntry]] | None = None
    validate_entry: EntryValidator | None = None
    cache_default_seed: bool = True


_DECK_CACHE_LOCK = threading.Lock()
_DECK_CACHE: dict[tuple[str, str, int | None, int], list[PresetEntry]] = {}


def _load_json_deck(
    path: Path,
    *,
    validate_entry: EntryValidator | None = None,
) -> list[PresetEntry]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, Mapping) and "presets" in raw and isinstance(raw["presets"], list):
        entries = raw["presets"]
    elif isinstance(raw, list):
        entries = raw
    else:
        raise ValueError(
            f"Preset file {path} must contain a JSON list or {{\"presets\": [...]}}"
        )
    result: list[PresetEntry] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError(f"Preset entry in {path} must be a JSON object")
        if validate_entry is not None:
            result.append(dict(validate_entry(entry)))
        else:
            result.append(dict(entry))
    return result


def load_deck(
    spec: PresetDeckSpec,
    name_or_path: str,
    *,
    count: int | None = None,
    seed: int = 0,
) -> list[PresetEntry]:
    """Loads a preset deck by split name, named loader, variant, or JSON file path.

    Caches ``seed == 0`` named/split decks and always returns a deep copy so
    callers cannot mutate shared cached preset dicts.
    """
    raw_name = str(name_or_path).strip()
    lowered = raw_name.casefold()
    limit = None if count is None else max(0, int(count))

    use_cache = spec.cache_default_seed and int(seed) == 0 and not Path(raw_name).is_file()
    cache_key = (spec.env_name, lowered, limit, int(seed))
    if use_cache:
        with _DECK_CACHE_LOCK:
            cached = _DECK_CACHE.get(cache_key)
            if cached is not None:
                return copy.deepcopy(cached)

    split_map = {str(k).casefold(): v for k, v in spec.split_loaders.items()}
    named_map = {str(k).casefold(): v for k, v in spec.named_loaders.items()}
    variant_set = {str(v).casefold() for v in spec.variant_names}

    loaded: list[PresetEntry]
    if lowered in split_map:
        loaded = split_map[lowered](int(seed))
        if limit is not None:
            loaded = loaded[:limit]
    elif lowered in named_map:
        loaded = named_map[lowered](limit, int(seed))
        if limit is not None:
            loaded = loaded[:limit]
    elif lowered in variant_set and spec.variant_loader is not None:
        loaded = spec.variant_loader(lowered, limit, int(seed))
        if limit is not None:
            loaded = loaded[:limit]
    elif lowered in {"", "default"} and spec.default_loader is not None:
        effective_count = 2 if limit is None else limit
        loaded = spec.default_loader(effective_count, int(seed))
        if limit is not None:
            loaded = loaded[:limit]
    else:
        path = Path(raw_name)
        if not raw_name or not path.is_file():
            valid = sorted(
                {
                    *split_map,
                    *named_map,
                    *variant_set,
                    *(("default",) if spec.default_loader is not None else ()),
                }
            )
            raise FileNotFoundError(
                f"Unknown {spec.env_name} preset deck {raw_name!r}; "
                f"expected a JSON path or one of {valid}"
            )
        loaded = _load_json_deck(path, validate_entry=spec.validate_entry)
        if limit is not None:
            loaded = loaded[:limit]

    if use_cache:
        with _DECK_CACHE_LOCK:
            _DECK_CACHE[cache_key] = copy.deepcopy(loaded)
    return copy.deepcopy(loaded)


__all__ = ["PresetDeckSpec", "PresetEntry", "load_deck"]
