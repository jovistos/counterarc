"""League: rotations, clean evaluation aggregates, meta-solvers, regret, and anti-cipher."""

from __future__ import annotations

from counterarc.core.ports import GenomeProposer

from .anti_cipher import (
    AntiCipherConfig,
    AntiCipherReport,
    FrozenListenerGate,
    FrozenListenerProbeResult,
    compute_posterior_kl,
    detect_format_or_acrostic_codes,
)
from .metagame import (
    MaxEntropyCCESolver,
    MetaEquilibrium,
    MetaGameLeague,
    ZeroSumMinimaxSolver,
)
from .regret import (
    OpponentTendencyDossier,
    RegretReport,
    UnilateralRegretEvaluator,
    spearman_rank_calibration,
)
from .rotation import (
    CoalitionDefenseRotationDesign,
    CooperativeSeatRotationDesign,
    FactionSwapDesign,
    FocalFactionRotationDesign,
    HomogeneousSelfPlayDesign,
    ModeRotationDesign,
    ProfileTableDesign,
    RotationDesign,
    SeatRoleAssignment,
    auto_rotation_design,
    resolve_rotation_design,
)
from .runner import (
    DealEvaluationResult,
    DuplicateMatchRunner,
    EvaluationSummary,
    PopulationAggregate,
    RotationGameRecord,
)
from .stats import (
    mcnemar_paired_p,
    paired_bootstrap_ci,
    paired_sign_flip_p,
    two_sided_mcnemar_p,
)
from .tier_b_probe import build_frozen_listener_posterior_fn, run_anti_cipher_tier_b

__all__ = [
    "AntiCipherConfig",
    "AntiCipherReport",
    "CoalitionDefenseRotationDesign",
    "CooperativeSeatRotationDesign",
    "DealEvaluationResult",
    "DuplicateMatchRunner",
    "EvaluationSummary",
    "FactionSwapDesign",
    "FocalFactionRotationDesign",
    "FrozenListenerGate",
    "FrozenListenerProbeResult",
    "GenomeProposer",
    "HomogeneousSelfPlayDesign",
    "MaxEntropyCCESolver",
    "MetaEquilibrium",
    "MetaGameLeague",
    "ModeRotationDesign",
    "OpponentTendencyDossier",
    "PopulationAggregate",
    "ProfileTableDesign",
    "RegretReport",
    "RotationDesign",
    "RotationGameRecord",
    "SeatRoleAssignment",
    "UnilateralRegretEvaluator",
    "ZeroSumMinimaxSolver",
    "auto_rotation_design",
    "build_frozen_listener_posterior_fn",
    "compute_posterior_kl",
    "detect_format_or_acrostic_codes",
    "mcnemar_paired_p",
    "paired_bootstrap_ci",
    "paired_sign_flip_p",
    "resolve_rotation_design",
    "run_anti_cipher_tier_b",
    "spearman_rank_calibration",
    "two_sided_mcnemar_p",
]
