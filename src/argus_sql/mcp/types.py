"""Immutable data contracts and structural Protocols for Argus-SQL MCP layer.

Defines decoupled, zero-dependency value objects and narrow `Protocol` ports so
the composable MCP guardrail middleware, BigQuery/GoogleSQL algebraic repairer,
and 4D Pareto frontier analyzer stay completely independent of concrete cloud
SDKs or transport adapters.
"""

import dataclasses
from typing import Any
from typing import Protocol
from typing import runtime_checkable


# Immutable snapshot returned by any BigQuery-compatible dry-run adapter.
@dataclasses.dataclass(frozen=True)
class DryRunReport:
  """Pre-flight cloud SQL dry-run scan estimate and safety audit report.

  Attributes:
    total_bytes_processed: Estimated scan volume in bytes before live execution.
    is_read_only: True when the dry-run backend verified a pure read query.
    exceeds_byte_ceiling: True when estimated bytes exceed the active policy cap.
    unpartitioned_full_scan: True when a partitioned table lacks a filter guard.
    partition_warnings: Human-readable warnings for unguarded partitioned tables.
  """

  # Byte volume and policy flags used by middleware to fail closed before spend.
  total_bytes_processed: int
  is_read_only: bool
  exceeds_byte_ceiling: bool
  unpartitioned_full_scan: bool
  partition_warnings: tuple[str, ...] = ()


# Structural port decoupling middleware from concrete BigQuery REST clients.
@runtime_checkable
class DryRunPort(Protocol):
  """Narrow structural port for dry-running candidate GoogleSQL queries."""

  def dry_run_sql(self, sql: str) -> DryRunReport:
    """Estimates bytes processed and partition safety without live execution.

    Args:
      sql: Candidate GoogleSQL query string to dry-run.

    Returns:
      DryRunReport summarizing estimated bytes and pre-flight safety flags.
    """
    ...


# Immutable policy specifying a table's partition column and default window.
@dataclasses.dataclass(frozen=True)
class PartitionGuardPolicy:
  """Bounded partition-filter policy mitigating `I13_UNPARTITIONED_FULL_SCAN`.

  Attributes:
    table: Target physical table name (bare, `dataset.table`, or full 3-part).
    partition_col: Partitioning column identifier (e.g., `'event_date'`).
    default_window_expr: Default lower-bound expression (e.g.,
      `'DATE_SUB(CURRENT_DATE(), INTERVAL 30 DAY)'`) or full boolean predicate.
  """

  # Identifies which table requires a partition predicate and its safe default.
  table: str
  partition_col: str
  default_window_expr: str


# Convenient union allowing callers to pass either dataclass or 3-tuple specs.
PartitionGuardSpec = PartitionGuardPolicy | tuple[str, str, str]


# Deterministic outcome of GoogleSQL read-only audit and algebraic rewrites.
@dataclasses.dataclass(frozen=True)
class DialectRepairReport:
  """Result of deterministic zero-token BigQuery/GoogleSQL audit and repair.

  Attributes:
    original_sql: Unmodified input SQL string submitted for inspection.
    repaired_sql: Deterministically rewritten SQL string (or original if clean).
    is_read_only: True when the pre-flight mutation firewall passed cleanly.
    invariants_triggered: Ordered tuple of invariant codes flagged during audit.
    repairs_applied: Ordered tuple of algebraic rewrite tags applied to SQL.
    blocked_reason: Non-empty diagnostic explanation when `is_read_only=False`.
  """

  # Tracks exact before/after SQL alongside triggered invariant & rewrite tags.
  original_sql: str
  repaired_sql: str
  is_read_only: bool
  invariants_triggered: tuple[str, ...] = ()
  repairs_applied: tuple[str, ...] = ()
  blocked_reason: str = ""


# Metadata descriptor advertised by the MCP server during `tools/list`.
@dataclasses.dataclass(frozen=True)
class MCPToolDefinition:
  """Model Context Protocol (MCP) tool schema advertised to external clients.

  Attributes:
    name: Stable snake_case tool identifier (e.g., `'argus_repair_sql'`).
    description: Concise summary of what the guardrail tool validates or rewrites.
    input_schema: JSON Schema object defining accepted tool arguments.
  """

  # Exposed directly via MCP JSON-RPC 2.0 `tools/list` discovery responses.
  name: str
  description: str
  input_schema: dict[str, Any]


# Validated inbound MCP `tools/call` invocation request.
@dataclasses.dataclass(frozen=True)
class MCPToolCallRequest:
  """Structured MCP tool invocation parsed from a JSON-RPC 2.0 payload.

  Attributes:
    request_id: Original JSON-RPC 2.0 correlation ID (`str`, `int`, or `None`).
    tool_name: Registered MCP tool name to dispatch.
    arguments: Validated dictionary of tool arguments.
  """

  # Preserves caller request ID for deterministic JSON-RPC 2.0 response pairing.
  request_id: str | int | None
  tool_name: str
  arguments: dict[str, Any]


# Structured outbound MCP tool execution outcome.
@dataclasses.dataclass(frozen=True)
class MCPToolCallResult:
  """Outcome emitted by an MCP tool handler before JSON-RPC 2.0 framing.

  Attributes:
    request_id: Correlation ID copied from the triggering MCPToolCallRequest.
    is_error: True if the tool encountered a policy block or execution error.
    content: Structured JSON-serializable payload describing the tool output.
    error_message: Human-readable explanation populated when `is_error=True`.
  """

  # Encapsulates both structured machine payload and human-readable error state.
  request_id: str | int | None
  is_error: bool
  content: dict[str, Any]
  error_message: str = ""


# Full audit, repair, dry-run byte savings, and latency verdict of middleware.
@dataclasses.dataclass(frozen=True)
class GuardrailDecision:
  """Composable Argus-SQL middleware verdict for a single candidate SQL query.

  Attributes:
    approved: True when the final SQL is read-only and within all byte ceilings.
    original_sql: Raw SQL string emitted by the upstream NL2SQL generator.
    repaired_sql: Algebraically repaired SQL string (equals original if clean).
    invariants_triggered: Ordered tuple of invariant codes detected on input/output.
    repairs_applied: Ordered tuple of deterministic rewrites applied (`0` tokens).
    bytes_before: Dry-run bytes before repair, or `None` if dry-run was skipped.
    bytes_after: Dry-run bytes after repair, or `None` if dry-run was skipped.
    middleware_latency_ms: Pure local middleware + dry-run wall-clock time (`ms`).
    blocked_reason: Non-empty diagnostic reason when `approved=False`.
  """

  # Captures before/after cloud scan bytes and exact local guardrail overhead.
  approved: bool
  original_sql: str
  repaired_sql: str
  invariants_triggered: tuple[str, ...]
  repairs_applied: tuple[str, ...]
  bytes_before: int | None
  bytes_after: int | None
  middleware_latency_ms: float
  blocked_reason: str = ""


# Single system point evaluated in the 4D System-of-Action Pareto space (RQ5).
@dataclasses.dataclass(frozen=True)
class SystemParetoPoint:
  """Multi-objective empirical profile for one NL2SQL system configuration.

  Attributes:
    system_name: Benchmark configuration identifier (e.g., `'Argus-MCP'`).
    ex_pct: Execution Accuracy percentage in `[0.0, 100.0]` (maximize).
    ex_ci95_low: Lower bound of the 95% Wilson score CI in `[0.0, 100.0]`.
    ex_ci95_high: Upper bound of the 95% Wilson score CI in `[0.0, 100.0]`.
    silent_failure_rate_pct: Percentage of queries returning wrong non-error rows.
    uncached_p50_ms: Median uncached inference + execution latency in `ms` (min).
    mean_tokens: Mean prompt + completion tokens consumed per query.
    mean_bytes_scanned_gb: Mean cloud warehouse bytes scanned in GiB (minimize).
    total_cost_usd_per_1k: Combined LLM + cloud scan USD per 1,000 queries (min).
    is_pareto_optimal: True when non-dominated in the 4D `(EX, p50, $, GB)` space.
  """

  # Holds accuracy, reliability, latency, compute scan volume, and unit cost.
  system_name: str
  ex_pct: float
  ex_ci95_low: float
  ex_ci95_high: float
  silent_failure_rate_pct: float
  uncached_p50_ms: float
  mean_tokens: float
  mean_bytes_scanned_gb: float
  total_cost_usd_per_1k: float
  is_pareto_optimal: bool = False
