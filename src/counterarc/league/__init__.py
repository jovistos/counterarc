"""League: rotations, clean evaluation aggregates, meta-solvers, and regret."""

from __future__ import annotations

from .anti_cipher import AntiCipherReport, FrozenListenerGate
from .metagame import (
    MaxEntropyCCESolver,
    MetaEquilibrium,
    MetaGameLeague,
    ZeroSumMinimaxSolver,
)
from .regret import (
    MutationProposer,
    RegretReport,
    UnilateralRegretEvaluator,
)
from .rotation import (
    FactionSwapDesign,
    FocalFactionRotationDesign,
    ProfileTableDesign,
    RotationDesign,
    SeatRoleAssignment,
    auto_rotation_design,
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

__all__ = [
    "AntiCipherReport",
    "DealEvaluationResult",
    "DuplicateMatchRunner",
    "EvaluationSummary",
    "FactionSwapDesign",
    "FocalFactionRotationDesign",
    "FrozenListenerGate",
    "MaxEntropyCCESolver",
    "MetaEquilibrium",
    "MetaGameLeague",
    "MutationProposer",
    "PopulationAggregate",
    "ProfileTableDesign",
    "RegretReport",
    "RotationDesign",
    "RotationGameRecord",
    "SeatRoleAssignment",
    "UnilateralRegretEvaluator",
    "ZeroSumMinimaxSolver",
    "auto_rotation_design",
    "mcnemar_paired_p",
    "paired_bootstrap_ci",
    "paired_sign_flip_p",
    "two_sided_mcnemar_p",
]
