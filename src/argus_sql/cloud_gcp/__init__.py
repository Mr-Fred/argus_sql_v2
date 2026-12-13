"""Public Google Cloud BigQuery sandbox, Conversational Analytics, and Spider 2.0 package.

Exports read-only BigQuery `dry_run` + `I13_UNPARTITIONED_FULL_SCAN` execution
sandboxing, the pure-stdlib public Conversational Analytics API client
(`GCP-CA-Base` and `GCP-CA-Catalog`), and clean-room Spider 2.0-Lite BigQuery
and BIRD-to-BigQuery schema mapping utilities.
"""

# BigQuery read-only firewall, I13 detector, and dry-run gated sandbox client.
# Guarantees zero mutations and pre-flight byte-ceiling checks before billing.
from argus_sql.cloud_gcp.bigquery_sandbox import BigQueryReadOnlySandbox
from argus_sql.cloud_gcp.bigquery_sandbox import assert_bigquery_read_only
from argus_sql.cloud_gcp.bigquery_sandbox import build_bigquery_jobs_url
from argus_sql.cloud_gcp.bigquery_sandbox import detect_unpartitioned_full_scan

# Google Cloud Conversational Analytics API client and Base/Catalog builders.
# Separates raw-table GCP-CA-Base from enriched GCP-CA-Catalog experimental arms.
from argus_sql.cloud_gcp.conversational_analytics_client import ConversationalAnalyticsClient
from argus_sql.cloud_gcp.conversational_analytics_client import build_ca_chat_payload
from argus_sql.cloud_gcp.conversational_analytics_client import build_ca_chat_url
from argus_sql.cloud_gcp.conversational_analytics_client import extract_ca_response
from argus_sql.cloud_gcp.conversational_analytics_client import normalize_ca_mode

# Domain exception hierarchy for BigQuery, CA API, and Spider 2.0 operations.
from argus_sql.cloud_gcp.exceptions import BigQueryCostCeilingError
from argus_sql.cloud_gcp.exceptions import BigQueryMutationBlockedError
from argus_sql.cloud_gcp.exceptions import BigQuerySandboxError
from argus_sql.cloud_gcp.exceptions import CloudGCPError
from argus_sql.cloud_gcp.exceptions import ConversationalAnalyticsError

# Clean-room Spider 2.0-Lite BigQuery loader and BIRD-to-BigQuery helpers.
from argus_sql.cloud_gcp.spider2_loader import infer_spider2_dialect
from argus_sql.cloud_gcp.spider2_loader import load_spider2_lite_bigquery
from argus_sql.cloud_gcp.spider2_loader import map_bird_schema_to_bq_tables
from argus_sql.cloud_gcp.spider2_loader import render_bq_catalog_context
from argus_sql.cloud_gcp.spider2_loader import resolve_external_knowledge_file
from argus_sql.cloud_gcp.spider2_loader import sanitize_bigquery_identifier

# Immutable domain dataclasses for policies, responses, and benchmark tasks.
from argus_sql.cloud_gcp.types import BigQueryDryRunResult
from argus_sql.cloud_gcp.types import BigQueryExecutionOutcome
from argus_sql.cloud_gcp.types import BigQueryPolicy
from argus_sql.cloud_gcp.types import ConversationalAnalyticsConfig
from argus_sql.cloud_gcp.types import ConversationalAnalyticsResponse
from argus_sql.cloud_gcp.types import Spider2Task

# Explicit public API export manifest for `from argus_sql.cloud_gcp import *`.
__all__ = (
    "BigQueryCostCeilingError",
    "BigQueryDryRunResult",
    "BigQueryExecutionOutcome",
    "BigQueryMutationBlockedError",
    "BigQueryPolicy",
    "BigQueryReadOnlySandbox",
    "BigQuerySandboxError",
    "CloudGCPError",
    "ConversationalAnalyticsClient",
    "ConversationalAnalyticsConfig",
    "ConversationalAnalyticsError",
    "ConversationalAnalyticsResponse",
    "Spider2Task",
    "assert_bigquery_read_only",
    "build_bigquery_jobs_url",
    "build_ca_chat_payload",
    "build_ca_chat_url",
    "detect_unpartitioned_full_scan",
    "extract_ca_response",
    "infer_spider2_dialect",
    "load_spider2_lite_bigquery",
    "map_bird_schema_to_bq_tables",
    "normalize_ca_mode",
    "render_bq_catalog_context",
    "resolve_external_knowledge_file",
    "sanitize_bigquery_identifier",
)
