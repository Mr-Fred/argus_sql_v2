"""Domain exception hierarchy for multi-tier self-correction and execution repair."""


# Invariant: root domain exception for all refinement engine errors.
class RefinementError(Exception):
  """Base exception for all self-correction and query repair errors."""


# Invariant: raised when an attempted repair fails to resolve execution or dialect flaws.
class RepairFailedError(RefinementError):
  """Raised when all repair tiers fail to produce a valid executable SQL query."""
