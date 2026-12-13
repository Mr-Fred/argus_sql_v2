"""Domain exceptions for Google Cloud BigQuery and Conversational Analytics.

Isolates fail-closed error boundaries for read-only BigQuery SQL fire-walling,
dry-run cost and partition guardrails, Conversational Analytics API transport,
and clean-room Spider 2.0-Lite benchmark loading.
"""

from argus_sql.contracts.exceptions import ArgusSQLError


# Base error unifying all Google Cloud adapter, sandbox, and loader failures.
class CloudGCPError(ArgusSQLError):
  """Base exception for Google Cloud BigQuery, CA API, and Spider 2.0 errors."""


# Raised when BigQuery configuration, dataset scope, or REST transport fails.
class BigQuerySandboxError(CloudGCPError):
  """Raised when BigQuery read-only sandbox validation or execution fails."""


# Raised when pre-flight firewall blocks non-SELECT DDL/DML or stacked SQL.
class BigQueryMutationBlockedError(BigQuerySandboxError):
  """Raised when candidate SQL violates BigQuery read-only SELECT invariants."""


# Raised when dry-run bytes exceed ceiling or trigger I13 unpartitioned scans.
class BigQueryCostCeilingError(BigQuerySandboxError):
  """Raised when BigQuery dry-run violates byte-scan or partition guardrails."""


# Raised when Conversational Analytics payload construction or REST call fails.
class ConversationalAnalyticsError(CloudGCPError):
  """Raised when Google Cloud Conversational Analytics API operations fail."""
