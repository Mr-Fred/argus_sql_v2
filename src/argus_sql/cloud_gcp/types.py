"""Immutable domain contracts for BigQuery sandbox, CA API, and Spider 2.0-Lite.

Defines frozen dataclasses for BigQuery cost/partition policies, dry-run and
execution telemetry, Conversational Analytics API configurations and responses,
and Spider 2.0-Lite BigQuery benchmark tasks with zero third-party dependencies.
"""

import dataclasses
from typing import Any


# Immutable BigQuery execution policy bounding billing, datasets, and scans.
@dataclasses.dataclass(frozen=True)
class BigQueryPolicy:
  """Security, cost-ceiling, and partition-guard policy for BigQuery execution.

  Attributes:
    project_id: Validated Google Cloud project ID billed for BigQuery jobs.
    location: BigQuery multi-region or region (e.g., `'US'`, `'EU'`, `'us-central1'`).
    max_bytes_billed: Hard byte-scan ceiling enforced on dry-run and live jobs.
    allowed_datasets: Optional allow-list of dataset names (`'ds'` or `'proj.ds'`).
    partitioned_tables: Sequence of `(table_name, partition_column)` pairs audited
      by the `I13_UNPARTITIONED_FULL_SCAN` detector.
    timeout_sec: Per-request HTTPS socket timeout in seconds.
    partition_scan_threshold_bytes: Minimum dry-run bytes above which an
      unpartitioned full scan aborts live execution (defaults to `0`, blocking
      any positive-byte full scan of a declared partitioned table).
  """

  # Default to US multi-region and a strict 10 GiB on-demand billing ceiling.
  project_id: str
  location: str = "US"
  max_bytes_billed: int = 10 * 1024**3
  # Optional dataset allow-list and `(table, partition_col)` I13 audit targets.
  allowed_datasets: tuple[str, ...] = ()
  partitioned_tables: tuple[tuple[str, str], ...] = ()
  # Socket timeout and byte floor governing I13 unpartitioned full-scan aborts.
  timeout_sec: float = 60.0
  partition_scan_threshold_bytes: int = 0


# Deterministic pre-execution dry-run metadata and I13 partition diagnostics.
@dataclasses.dataclass(frozen=True)
class BigQueryDryRunResult:
  """Metadata and guardrail verdicts returned by BigQuery `dryRun=True`.

  Attributes:
    total_bytes_processed: Estimated scan volume in bytes reported by BigQuery.
    cache_hit: True if BigQuery indicates the query can be served from cache.
    statement_type: BigQuery compiler statement type (e.g., `'SELECT'`).
    referenced_tables: Normalized `'project.dataset.table'` references touched.
    is_read_only: True when pre-flight firewall and BigQuery agree on SELECT.
    exceeds_byte_ceiling: True when `total_bytes_processed > max_bytes_billed`.
    unpartitioned_full_scan: True when invariant `I13_UNPARTITIONED_FULL_SCAN`
      triggers on one or more configured partitioned tables.
    partition_warnings: Actionable `I13_UNPARTITIONED_FULL_SCAN` warnings.
    dry_run_latency_ms: Wall-clock duration of the dry-run REST call in ms.
  """

  # Mirrors structural DryRunReport fields for composable MCP middleware reuse.
  total_bytes_processed: int
  cache_hit: bool
  statement_type: str
  referenced_tables: tuple[str, ...]
  # Security and cost verdicts evaluated before any live BigQuery job runs.
  is_read_only: bool
  exceeds_byte_ceiling: bool
  unpartitioned_full_scan: bool
  # Actionable I13 warnings and dry-run REST round-trip telemetry.
  partition_warnings: tuple[str, ...] = ()
  dry_run_latency_ms: float = 0.0


# Full execution telemetry and canonical SHA-256 signature from a live BQ job.
@dataclasses.dataclass(frozen=True)
class BigQueryExecutionOutcome:
  """Result rows, billing telemetry, and signature from a BigQuery SELECT job.

  Attributes:
    succeeded: True if BigQuery executed the query without runtime errors.
    rows: Materialized result rows decoded into deterministic Python scalars.
    column_names: Ordered result schema column names.
    row_count: Number of rows materialized in `rows`.
    execution_time_ms: Wall-clock duration of live query execution in ms.
    bytes_processed: Actual bytes processed reported by BigQuery job stats.
    bytes_billed: Actual bytes billed reported by BigQuery job stats.
    dry_run_result: Pre-flight BigQueryDryRunResult executed before live query.
    error_message: Sanitized diagnostic message when execution failed.
    result_signature: Deterministic SHA-256 digest via `compute_result_signature`.
  """

  # Always pairs live execution outcomes with the gating dry-run telemetry.
  succeeded: bool
  rows: tuple[tuple[Any, ...], ...] = ()
  column_names: tuple[str, ...] = ()
  row_count: int = 0
  # Live latency and billing metrics used for RQ5 Pareto cost analysis.
  execution_time_ms: float = 0.0
  bytes_processed: int = 0
  bytes_billed: int = 0
  # Reference dry-run result, error diagnostic, and canonical row SHA-256 hash.
  dry_run_result: BigQueryDryRunResult | None = None
  error_message: str = ""
  result_signature: str = ""


# Request configuration separating GCP-CA-Base from GCP-CA-Catalog arms.
@dataclasses.dataclass(frozen=True)
class ConversationalAnalyticsConfig:
  """Configuration for Google Cloud Conversational Analytics `:chat` requests.

  Attributes:
    project_id: Google Cloud project ID billed for Conversational Analytics.
    location: API routing location (`'global'` or regional slug).
    dataset_tables: BigQuery table references (`'proj.ds.tbl'` or `'ds.tbl'`).
    catalog_context: Knowledge Catalog descriptions and `MIN..MAX` bounds text.
    verified_queries: Optional verified `(question, sql)` pairs (or raw SQL
      demonstrations) attached only in `'catalog'` mode.
    mode: Experimental arm selector: `'base'` (`GCP-CA-Base`, raw tables only)
      or `'catalog'` (`GCP-CA-Catalog`, Knowledge Catalog + verified queries).
    timeout_sec: Per-request HTTPS socket timeout in seconds.
  """

  # Defaults cleanly to the raw-table `GCP-CA-Base` experimental arm.
  project_id: str
  location: str = "global"
  dataset_tables: tuple[str, ...] = ()
  # Catalog context and verified queries are attached strictly in `'catalog'` mode.
  catalog_context: str = ""
  verified_queries: tuple[tuple[str, str] | str, ...] = ()
  mode: str = "base"
  timeout_sec: float = 90.0


# Parsed output and uncached latency telemetry from Conversational Analytics.
@dataclasses.dataclass(frozen=True)
class ConversationalAnalyticsResponse:
  """Structured response extracted from Conversational Analytics `:chat`.

  Attributes:
    generated_sql: Extracted GoogleSQL query (from `generatedSql` or code fence).
    natural_response: Concatenated natural-language text answer from the API.
    uncached_latency_ms: True end-to-end uncached HTTPS round-trip duration (ms).
    prompt_tokens: Prompt token count reported by API usage metadata (or `0`).
    completion_tokens: Completion token count reported by API metadata (or `0`).
    mode: Normalized experimental mode (`'base'` or `'catalog'`).
    raw_trace: Immutable `(stage, summary)` pairs recording systemMessage events.
  """

  # Preserves raw multi-step system traces for post-hoc silent-failure audits.
  generated_sql: str
  natural_response: str = ""
  uncached_latency_ms: float = 0.0
  prompt_tokens: int = 0
  completion_tokens: int = 0
  mode: str = "base"
  raw_trace: tuple[tuple[str, str], ...] = ()


# Clean-room task contract for public Spider 2.0-Lite BigQuery benchmarks.
@dataclasses.dataclass(frozen=True)
class Spider2Task:
  """Single task loaded from the public Spider 2.0-Lite benchmark split.

  Attributes:
    instance_id: Unique Spider 2.0-Lite task ID (e.g., `'bq001'`).
    db_id: Target BigQuery project/dataset identifier from the split JSONL.
    question: Natural language enterprise analytical query.
    external_knowledge: Loaded external domain knowledge markdown/text content.
    dialect: SQL engine dialect (`'bigquery'` by default).
    gold_sql: Optional reference GoogleSQL query when available locally.
  """

  # Keeps benchmark metadata immutable and hashable across evaluation passes.
  instance_id: str
  db_id: str
  question: str
  external_knowledge: str = ""
  dialect: str = "bigquery"
  gold_sql: str = ""
