"""Public API exports for the Argus-SQL MCP guardrail and Pareto package.

Exposes decoupled domain contracts, exceptions, deterministic BigQuery/GoogleSQL
dialect rewriters, the composable MCP JSON-RPC 2.0 guardrail middleware, and
the 4D System-of-Action Pareto frontier analyzer.
"""

# Composable MCP middleware and JSON-RPC 2.0 server dispatcher.
from argus_sql.mcp.argus_guardrail_middleware import ArgusMCPGuardrailMiddleware

# Deterministic zero-token BigQuery/GoogleSQL read-only firewall and rewriters.
from argus_sql.mcp.bigquery_dialect_repair import audit_and_repair_bigquery_sql
from argus_sql.mcp.bigquery_dialect_repair import check_bigquery_read_only
from argus_sql.mcp.bigquery_dialect_repair import detect_and_inject_partition_guards
from argus_sql.mcp.bigquery_dialect_repair import normalize_partition_guards
from argus_sql.mcp.bigquery_dialect_repair import rewrite_bigquery_asc_nulls_last
from argus_sql.mcp.bigquery_dialect_repair import rewrite_bigquery_safe_divide
from argus_sql.mcp.bigquery_dialect_repair import rewrite_bigquery_timestamp_date

# Domain exceptions for MCP protocol, guardrail blocks, and Pareto validation.
from argus_sql.mcp.exceptions import MCPProtocolError
from argus_sql.mcp.exceptions import MiddlewareBlockedError
from argus_sql.mcp.exceptions import ParetoAnalysisError

# 4D System-of-Action Pareto frontier analysis and booktabs LaTeX rendering.
from argus_sql.mcp.pareto_analyzer import compute_cost_breakdown_usd_per_1k
from argus_sql.mcp.pareto_analyzer import compute_latency_bytes_coupling
from argus_sql.mcp.pareto_analyzer import compute_query_cost_usd_per_1k
from argus_sql.mcp.pareto_analyzer import find_dominating_systems
from argus_sql.mcp.pareto_analyzer import identify_pareto_frontier
from argus_sql.mcp.pareto_analyzer import render_bigquery_pareto_latex_table

# Immutable data contracts and narrow structural Protocols (decoupled from I/O).
from argus_sql.mcp.types import DialectRepairReport
from argus_sql.mcp.types import DryRunPort
from argus_sql.mcp.types import DryRunReport
from argus_sql.mcp.types import GuardrailDecision
from argus_sql.mcp.types import MCPToolCallRequest
from argus_sql.mcp.types import MCPToolCallResult
from argus_sql.mcp.types import MCPToolDefinition
from argus_sql.mcp.types import PartitionGuardPolicy
from argus_sql.mcp.types import PartitionGuardSpec
from argus_sql.mcp.types import SystemParetoPoint

# Explicit public API surface controlling star-imports and static analysis.
__all__ = [
    # Core middleware server and JSON-RPC 2.0 dispatcher.
    "ArgusMCPGuardrailMiddleware",
    # Immutable data contracts and structural dry-run port.
    "DialectRepairReport",
    "DryRunPort",
    "DryRunReport",
    "GuardrailDecision",
    "MCPToolCallRequest",
    "MCPToolCallResult",
    "MCPToolDefinition",
    "PartitionGuardPolicy",
    "PartitionGuardSpec",
    "SystemParetoPoint",
    # Explicit domain exceptions for protocol, policy, and Pareto errors.
    "MCPProtocolError",
    "MiddlewareBlockedError",
    "ParetoAnalysisError",
    # Deterministic zero-token BigQuery/GoogleSQL audit and rewrite functions.
    "audit_and_repair_bigquery_sql",
    "check_bigquery_read_only",
    "detect_and_inject_partition_guards",
    "normalize_partition_guards",
    "rewrite_bigquery_asc_nulls_last",
    "rewrite_bigquery_safe_divide",
    "rewrite_bigquery_timestamp_date",
    # 4D System-of-Action Pareto frontier, cost, coupling, and LaTeX helpers.
    "compute_cost_breakdown_usd_per_1k",
    "compute_latency_bytes_coupling",
    "compute_query_cost_usd_per_1k",
    "find_dominating_systems",
    "identify_pareto_frontier",
    "render_bigquery_pareto_latex_table",
]
