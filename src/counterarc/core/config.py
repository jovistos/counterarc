"""Shared deterministic seed and configuration helpers."""

from __future__ import annotations


def compute_deal_seed(base_seed: int, deal_index: int) -> int:
    """Canonical deterministic per-deal seed formula shared across league and suite."""
    return int(base_seed) * 100_003 + int(deal_index) * 997


__all__ = ["compute_deal_seed"]
