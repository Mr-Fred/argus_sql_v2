"""Public API facade for Argus-SQL multi-tier self-correction engine."""

# Re-export refinement domain exceptions.
from argus_sql.refinement.exceptions import RefinementError
from argus_sql.refinement.exceptions import RepairFailedError

# Re-export multi-tier refiner implementation and tier rewrite helpers.
from argus_sql.refinement.multi_tier_refiner import MultiTierRefinementEngine
from argus_sql.refinement.multi_tier_refiner import apply_tier1_algebraic_repairs
from argus_sql.refinement.multi_tier_refiner import apply_tier2_profile_relaxations
from argus_sql.refinement.multi_tier_refiner import apply_tier3_grain_fanout_repairs
from argus_sql.refinement.multi_tier_refiner import apply_tier4_syntax_recovery

# Re-export refinement data types and protocol interfaces.
from argus_sql.refinement.types import RefinementEnginePort
from argus_sql.refinement.types import RepairResult
from argus_sql.refinement.types import RepairTier

# Explicit symbol export list.
__all__ = [
    "MultiTierRefinementEngine",
    "RefinementEnginePort",
    "RefinementError",
    "RepairFailedError",
    "RepairResult",
    "RepairTier",
    "apply_tier1_algebraic_repairs",
    "apply_tier2_profile_relaxations",
    "apply_tier3_grain_fanout_repairs",
    "apply_tier4_syntax_recovery",
]
