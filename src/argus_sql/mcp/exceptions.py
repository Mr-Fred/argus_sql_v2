"""Domain exception hierarchy for Argus-SQL MCP middleware and Pareto analysis.

Defines explicit, catchable error classes separating MCP JSON-RPC 2.0 protocol
validation errors, runtime guardrail policy blocks, and 4D Pareto frontier
analytics validation errors while chaining cleanly under `ArgusSQLError`.
"""

from argus_sql.contracts.exceptions import ArgusSQLError


# Raised when an incoming MCP JSON-RPC 2.0 request fails schema or tool checks.
class MCPProtocolError(ArgusSQLError):
  """Raised when JSON-RPC 2.0 envelope or MCP tool arguments are invalid.

  Attributes:
    code: Standard JSON-RPC 2.0 numeric error code (e.g., `-32600`, `-32601`,
      `-32602`).
  """

  def __init__(self, message: str, code: int = -32600) -> None:
    """Initializes an MCP protocol error carrying a JSON-RPC 2.0 error code.

    Args:
      message: Human-readable diagnostic describing the protocol violation.
      code: Standard JSON-RPC 2.0 integer error code (`-32600` by default).
    """
    # Preserve standard Exception message behavior while attaching RPC code.
    super().__init__(message)
    self.code: int = code


# Raised when the guardrail middleware rejects a mutation or byte-ceiling query.
class MiddlewareBlockedError(ArgusSQLError):
  """Raised when Argus-SQL guardrail middleware blocks an unsafe SQL query."""


# Raised when Pareto frontier math, cost formulas, or coupling inputs fail.
class ParetoAnalysisError(ArgusSQLError):
  """Raised when 4D Pareto frontier or cloud cost inputs are invalid."""
