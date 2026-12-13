"""Data contracts and port interfaces for multi-tier self-correction engine."""

import dataclasses
import enum
from typing import Protocol
from typing import runtime_checkable

# Invariant: import contracts for candidate evaluation and schema context.
from argus_sql.contracts.types import ExecutionOutcome
from argus_sql.contracts.types import LinkedSchemaContext
from argus_sql.contracts.types import SQLCandidate


# Invariant: 4-tier functional repair taxonomy.
class RepairTier(str, enum.Enum):
  """Hierarchical repair tiers executed sequentially during self-correction."""

  # Tier 1: Deterministic zero-token algebraic AST rewriting.
  TIER_1_ALGEBRAIC = "tier_1_algebraic"
  # Tier 2: Profile-guided literal casing and domain range relaxation.
  TIER_2_PROFILE = "tier_2_profile"
  # Tier 3: Relational grain fanout deduplication and DISTINCT repair.
  TIER_3_GRAIN = "tier_3_grain"
  # Tier 4: Diagnostic SQLite syntax recovery and LLM repair.
  TIER_4_DIAGNOSTIC = "tier_4_diagnostic"


# Invariant: immutable report capturing repair telemetry and applied tiers.
@dataclasses.dataclass(frozen=True)
class RepairResult:
  """Output of a self-correction pass with telemetry and tier provenance.

  Attributes:
    candidate: The repaired or original SQLCandidate.
    applied_tier: The specific RepairTier that resolved the issue, or None.
    was_modified: True if SQL was altered during refinement.
    latency_ms: Execution duration in milliseconds.
    tokens_consumed: Additional LLM prompt and completion tokens incurred.
  """

  # Provenance and telemetry attributes.
  candidate: SQLCandidate
  applied_tier: RepairTier | None = None
  was_modified: bool = False
  latency_ms: float = 0.0
  tokens_consumed: int = 0


# Invariant: runtime checkable protocol defining self-correction engine port.
@runtime_checkable
class RefinementEnginePort(Protocol):
  """Port interface for self-correction and execution repair engines."""

  def repair_candidate(
      self,
      candidate: SQLCandidate,
      outcome: ExecutionOutcome,
      linked_context: LinkedSchemaContext,
      question: str,
  ) -> SQLCandidate:
    """Repairs an executed SQL candidate using multi-tier diagnostic self-correction.

    Args:
      candidate: Executed SQL candidate hypothesis.
      outcome: Sandbox ExecutionOutcome from SQLite execution.
      linked_context: Grounded schema context with active columns and DDL.
      question: Natural language question or canonical utterance.

    Returns:
      Repaired SQLCandidate contract.
    """
    ...
