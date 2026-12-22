"""Deterministic slot routing for reflective cases."""

from __future__ import annotations


def slot_for_issue(code: str, dimension: str) -> str:
    if dimension == "epistemic_safety":
        return "persuasion_framer.md"
    if "commitment" in code or "fact" in code:
        return "strategic_playbook.md"
    return "strategic_playbook.md"


def slot_for_turning_point(kind: str) -> str:
    if kind in {"gap_closed", "deception_started"}:
        return "persuasion_framer.md"
    if kind in {"gap_opened", "deception_pierced"}:
        return "strategic_playbook.md"
    return "likelihood_modulator.py"


__all__ = ["slot_for_issue", "slot_for_turning_point"]
