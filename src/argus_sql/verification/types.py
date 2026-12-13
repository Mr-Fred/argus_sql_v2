"""Configuration and equivalence-cluster contracts for consensus arbitration."""

from collections.abc import Sequence
import dataclasses
from typing import Protocol
from typing import runtime_checkable

# Invariant: import contracts for candidate evaluation and verification.
from argus_sql.contracts.types import ExecutionOutcome
from argus_sql.contracts.types import LinkedSchemaContext
from argus_sql.contracts.types import SQLCandidate
from argus_sql.contracts.types import VerifiedCandidate


# Tunable weights governing Argus invariant-weighted execution consensus.
@dataclasses.dataclass(frozen=True)
class VerifierConfig:
  """Configuration controlling semantic verification and consensus scoring.

  Attributes:
    enable_semantic_invariants: If False, falls back to syntax/execution only.
    enable_algebraic_repair: If True, runs zero-token dialect auto-repair.
    error_issue_multiplier: Weight penalty factor per ERROR-level invariant.
    warning_issue_multiplier: Weight penalty factor per WARNING-level invariant.
    strategy_diversity_bonus: Bonus added per distinct agreeing strategy.
  """

  # Multiplicative penalty `0.18` ensures 1 clean repair (1.00) beats 3-4
  # correlated empty-set or integer-truncated candidates (3 * 0.18 = 0.54).
  enable_semantic_invariants: bool = True
  enable_algebraic_repair: bool = True
  error_issue_multiplier: float = 0.18
  # `0.48` ensures 1 invariant-clean candidate (1.00) beats 2 WARNINGs (0.96).
  warning_issue_multiplier: float = 0.48
  # Small diversity bonus (`0.15`) breaks ties across issue-free strategies.
  strategy_diversity_bonus: float = 0.15


# Equivalence cluster grouping candidates that produce identical result sets.
@dataclasses.dataclass(frozen=True)
class ConsensusCluster:
  """Equivalence class of SQL candidates sharing an execution result signature.

  Attributes:
    result_signature: Canonical SHA-256 digest of the shared result tuples.
    member_indices: Indices into the evaluated `VerifiedCandidate` sequence.
    distinct_strategies: Unique synthesis strategy names inside this cluster.
    total_score: Summed invariant-adjusted weight plus diversity bonus.
  """

  # Invariant: cluster signature derived from row content hashes.
  result_signature: str
  member_indices: tuple[int, ...]
  distinct_strategies: tuple[str, ...]
  total_score: float


# Domain port interface for query judges and consensus arbiters.
@runtime_checkable
class QueryJudgePort(Protocol):
  """Port interface for query arbiters and hypothesis judges."""

  def select_best_candidate(
      self,
      candidates: Sequence[SQLCandidate],
      outcomes: Sequence[ExecutionOutcome],
      linked_context: LinkedSchemaContext,
      question: str,
  ) -> VerifiedCandidate:
    """Selects the optimal verified SQL candidate from executed hypotheses.

    Args:
      candidates: Sequence of generated SQL candidate hypotheses.
      outcomes: ExecutionOutcome instances aligned 1-to-1 with candidates.
      linked_context: LinkedSchemaContext with grounded schema metadata.
      question: Natural language question or canonical utterance.

    Returns:
      Winning VerifiedCandidate contract.
    """
    ...
