"""Domain exceptions for zero-leakage cloud-context emulation arms.

Defines explicit error contracts for semantic YAML rendering, verified-query
retrieval, zero-leakage LOQO/LODO enforcement, and cloud pattern pipelines.
"""

# Inherit from core ArgusSQLError so callers can catch domain errors cleanly.
from argus_sql.contracts.exceptions import ArgusSQLError


# Base error for all Phase B (RQ3) cloud-context emulation operations.
class CloudPatternError(ArgusSQLError):
  """Raised when cloud-context rendering, scoping, or prediction fails."""


# Hard scientific-rigor guard blocking test-set contamination in VQR retrieval.
class DataLeakageViolationError(CloudPatternError):
  """Raised when a verified query example leaks the target evaluation task.

  Triggered whenever a candidate example shares `target_task.question_id`,
  matches the normalized text of `target_task.question`, or violates strict
  Leave-One-Database-Out (`lodo`) isolation by matching `target_task.db_id`.
  """
