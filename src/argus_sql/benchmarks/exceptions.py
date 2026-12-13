"""Domain exceptions for component benchmark harnesses and runners.

Provides structured error hierarchies distinguishing harness setup failures,
isolated variant execution crashes, and database materialization defects.
"""


# Root domain error ensuring all benchmark-specific exceptions can be caught.
class BenchmarkError(Exception):
  """Base class for all benchmark-related exceptions."""


# Signals catastrophic infrastructure or harness failures during execution.
class HarnessExecutionError(BenchmarkError):
  """Raised when an unexpected runtime fault aborts a benchmark harness."""


# Captures failures isolated within a specific algorithmic variant under test.
class VariantEvaluationError(BenchmarkError):
  """Raised when an individual algorithmic variant fails during evaluation."""


# Flags filesystem or SQLite materialization failures for evaluation databases.
class DatabaseMaterializationError(BenchmarkError):
  """Raised when setting up or materializing benchmark SQLite databases fails."""
