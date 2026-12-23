"""The 6-slot cognitive genome (defined in ``counterarc.core.genome_schema``).

The schema and Generation-0 seed content live in core so that the critic,
archive, and optimizers can share them without importing the runtime layer.
This module remains the runtime-facing import location for the cognitive
genome and its slot contracts.
"""

from __future__ import annotations

from counterarc.core.genome_schema import (
    DEFAULT_COGNITIVE_SCHEMA,
    DISCOURSE_POLICY_PY,
    FRONTIER_POLICY_PY,
    GEN0_GENOME,
    GEN0_SLOTS,
    GENOME_SLOT_CONTRACTS,
    GENOME_SLOT_NAMES,
    HARNESS_ARCHITECTURE_OVERVIEW,
    LEAF_EVALUATOR_PY,
    LIKELIHOOD_MODULATOR_PY,
    PERSUASION_FRAMER_MD,
    STRATEGIC_PLAYBOOK_MD,
    HarnessGenome,
)

__all__ = [
    "DEFAULT_COGNITIVE_SCHEMA",
    "DISCOURSE_POLICY_PY",
    "FRONTIER_POLICY_PY",
    "GEN0_GENOME",
    "GEN0_SLOTS",
    "GENOME_SLOT_CONTRACTS",
    "GENOME_SLOT_NAMES",
    "HARNESS_ARCHITECTURE_OVERVIEW",
    "HarnessGenome",
    "LEAF_EVALUATOR_PY",
    "LIKELIHOOD_MODULATOR_PY",
    "PERSUASION_FRAMER_MD",
    "STRATEGIC_PLAYBOOK_MD",
]
