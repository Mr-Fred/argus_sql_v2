"""Hermetic unit tests for BigQuery sandbox, CA API client, and Spider 2.0 loader.

Verifies zero-network read-only SQL firewalling, dry-run byte-ceiling aborts,
`I13_UNPARTITIONED_FULL_SCAN` detection, Conversational Analytics Base/Catalog
payload isolation and HTTP 503 retries, Spider 2.0-Lite BigQuery JSONL loading,
strict path-traversal rejection, and BIRD-to-BigQuery schema mapping.
"""

import io
import json
import pathlib
import tempfile
import time
import unittest
import urllib.error

# Public package imports verifying `__init__.py` export surface completeness.
from argus_sql.cloud_gcp import BigQueryCostCeilingError
from argus_sql.cloud_gcp import BigQueryMutationBlockedError
from argus_sql.cloud_gcp import BigQueryPolicy
from argus_sql.cloud_gcp import BigQueryReadOnlySandbox
from argus_sql.cloud_gcp import BigQuerySandboxError
from argus_sql.cloud_gcp import CloudGCPError
from argus_sql.cloud_gcp import ConversationalAnalyticsClient
from argus_sql.cloud_gcp import ConversationalAnalyticsConfig
from argus_sql.cloud_gcp import ConversationalAnalyticsError
from argus_sql.cloud_gcp import assert_bigquery_read_only
from argus_sql.cloud_gcp import build_bigquery_jobs_url
from argus_sql.cloud_gcp import build_ca_chat_payload
from argus_sql.cloud_gcp import build_ca_chat_url
from argus_sql.cloud_gcp import detect_unpartitioned_full_scan
from argus_sql.cloud_gcp import load_spider2_lite_bigquery
from argus_sql.cloud_gcp import map_bird_schema_to_bq_tables
from argus_sql.cloud_gcp import render_bq_catalog_context
from argus_sql.cloud_gcp import resolve_external_knowledge_file
from argus_sql.contracts.types import ColumnSchema
from argus_sql.contracts.types import DatabaseSchema
from argus_sql.contracts.types import ForeignKeyEdge
from argus_sql.contracts.types import TableSchema
from argus_sql.sandbox.sqlite_sandbox import compute_result_signature


def _noop_sleep(seconds: float) -> None:
  """No-op sleep callback keeping retry tests instantaneous and deterministic."""
  # Deliberately discard backoff duration so unit tests complete in milliseconds.
  del seconds


def _make_http_error(url: str, code: int, reason: str) -> urllib.error.HTTPError:
  """Constructs a stdlib `HTTPError` fixture without performing network I/O."""
  # Populate synthetic JSON body stream matching Google Cloud REST error format.
  return urllib.error.HTTPError(
      url=url,
      code=code,
      msg=reason,
      hdrs=None,  # type: ignore[arg-type]
      fp=io.BytesIO(b'{"error": {"message": "synthetic"}}'),
  )


class BigQueryFirewallAndI13Test(unittest.TestCase):
  """Tests deterministic BigQuery read-only firewall and I13 partition guards."""

  def test_blocks_all_adversarial_ddl_dml_and_procedural_tokens(self) -> None:
    """Every forbidden DDL/DML/scripting token must raise MutationBlockedError."""
    # Exercise all 19 forbidden keywords across standalone and CTE-wrapped forms.
    # Also verify stacked `;` chains, comment obfuscation, and unclosed literals.
    adversarial_queries = (
        # Standard DML mutations: INSERT, UPDATE, DELETE, MERGE, TRUNCATE.
        "INSERT INTO `proj.ds.t` VALUES (1)",
        "UPDATE `proj.ds.t` SET x = 1 WHERE id = 2",
        "DELETE FROM `proj.ds.t` WHERE id = 1",
        "MERGE `proj.ds.t` USING `proj.ds.s` ON t.id = s.id WHEN MATCHED THEN DELETE",
        "TRUNCATE TABLE `proj.ds.t`",
        # Standard DDL schema mutations: DROP, ALTER, CREATE.
        "DROP TABLE `proj.ds.t`",
        "ALTER TABLE `proj.ds.t` ADD COLUMN y INT64",
        "CREATE TABLE `proj.ds.t2` AS SELECT 1",
        # Access-control DCL statements: GRANT and REVOKE.
        "GRANT `roles/bigquery.dataViewer` ON TABLE `proj.ds.t` TO 'user:a@b.org'",
        "REVOKE `roles/bigquery.dataViewer` ON TABLE `proj.ds.t` FROM 'user:a@b.org'",
        # Data-movement and external exfiltration statements: EXPORT, LOAD, COPY.
        "EXPORT DATA OPTIONS(uri='gs://bucket/*.csv') AS SELECT 1",
        "LOAD DATA INTO `proj.ds.t` FROM FILES(uris=['gs://bucket/a.csv'])",
        "COPY `proj.ds.dst` FROM `proj.ds.src`",
        # Procedural scripting and dynamic SQL: CALL, EXECUTE, BEGIN, DECLARE, SET.
        "CALL `proj.ds.my_proc`()",
        "EXECUTE IMMEDIATE 'SELECT 1'",
        "BEGIN SELECT 1; END",
        "DECLARE x INT64 DEFAULT 1",
        "SET @@dataset_id = 'ds'",
        # Explicit SYSTEM token blocklist verification.
        "SELECT * FROM `proj.ds.t` TABLESAMPLE SYSTEM (10 PERCENT)",
        # CTE-wrapped mutation attempt starting with WITH.
        "WITH c AS (SELECT 1 AS id) DELETE FROM `proj.ds.t` WHERE id IN (SELECT id FROM c)",
        # Comment-obfuscated DDL mutation attempting to merge tokens.
        "DROP/*obfuscated*/TABLE `proj.ds.t`",
        # Stacked multi-statement injection chains.
        "SELECT 1; DROP TABLE `proj.ds.t`",
        "SELECT 1; SELECT 2",
        "SELECT 1;;",
        # Raw-string backslash smuggling attempt.
        r"SELECT r'\'; DROP TABLE `proj.ds.t`'",
        # Unterminated literal and block comment fail-closed checks.
        "SELECT 'unterminated string",
        "SELECT 1 /* unterminated block comment",
        "SELECT `unterminated_ident FROM t",
        # Empty and comment-only payloads must never reach BigQuery.
        "",
        "   -- comment only\n# hash comment only",
    )
    # Assert 100% rejection across every single adversarial mutation vector.
    for bad_sql in adversarial_queries:
      with self.subTest(sql=bad_sql):
        with self.assertRaises(BigQueryMutationBlockedError):
          assert_bigquery_read_only(bad_sql)

  def test_allows_legitimate_readonly_select_with_literals_and_comments(self) -> None:
    """Valid SELECT/WITH queries containing literal keywords and comments pass."""
    # Keywords and semicolons inside string literals or backticks must not trip.
    # Time-travel `SYSTEM_TIME` is distinct from blocked standalone `SYSTEM`.
    valid_queries = (
        # String literal embedding forbidden keywords and semicolon stays safe.
        "SELECT 'DELETE FROM t; DROP TABLE x' AS label;",
        # Backtick-quoted column identifiers named after DML verbs stay safe.
        "SELECT `delete`, `update` FROM `proj.ds.events` WHERE tag = '#safe'",
        # Leading block comment and trailing `--` comment strip cleanly.
        "/* header */ WITH cte AS (SELECT 1 AS v) SELECT v FROM cte; -- tail",
        # Parenthesized UNION ALL query starts with `(` before SELECT.
        "(SELECT 1 AS x) UNION ALL (SELECT 2 AS x)",
        # BigQuery historical time-travel query using `SYSTEM_TIME`.
        "SELECT * FROM `proj.ds.events` FOR SYSTEM_TIME AS OF TIMESTAMP('2025-01-01')",
    )
    # Verify sanitized output is non-empty and stripped of trailing semicolons.
    for good_sql in valid_queries:
      with self.subTest(sql=good_sql):
        cleaned = assert_bigquery_read_only(good_sql)
        self.assertTrue(cleaned)
        self.assertFalse(cleaned.endswith(";"))

  def test_detect_unpartitioned_full_scan_positive_and_negative(self) -> None:
    """Verifies I13_UNPARTITIONED_FULL_SCAN triggers only when filter is absent."""
    # Declare one partitioned table keyed on `event_date`.
    ref_tables = ("demo-project.analytics.events",)
    part_tables = (("analytics.events", "event_date"),)

    # Positive 1: completely missing WHERE clause triggers I13 full-scan warning.
    flagged, warnings = detect_unpartitioned_full_scan(
        "SELECT COUNT(*) FROM `demo-project.analytics.events`",
        ref_tables,
        part_tables,
    )
    self.assertTrue(flagged)
    self.assertEqual(len(warnings), 1)
    self.assertIn("I13_UNPARTITIONED_FULL_SCAN", warnings[0])

    # Positive 2: partition column in SELECT/GROUP BY only (not WHERE/ON).
    flagged_gb, _ = detect_unpartitioned_full_scan(
        "SELECT event_date, COUNT(*) FROM `demo-project.analytics.events` "
        "GROUP BY event_date",
        ref_tables,
        part_tables,
    )
    self.assertTrue(flagged_gb)

    # Positive 3: WHERE filters a non-partition column plus non-pruning IS NOT NULL.
    flagged_non_prune, _ = detect_unpartitioned_full_scan(
        "SELECT COUNT(*) FROM `demo-project.analytics.events` "
        "WHERE country = 'US' AND event_date IS NOT NULL",
        ref_tables,
        part_tables,
    )
    self.assertTrue(flagged_non_prune)

    # Negative 1: explicit WHERE range filter on configured partition column.
    flagged_col, warnings_col = detect_unpartitioned_full_scan(
        "SELECT COUNT(*) FROM `demo-project.analytics.events` "
        "WHERE event_date >= '2025-01-01'",
        ref_tables,
        part_tables,
    )
    self.assertFalse(flagged_col)
    self.assertEqual(warnings_col, ())

    # Negative 2: explicit WHERE predicate on `_PARTITIONDATE` pseudo-column.
    flagged_pdate, _ = detect_unpartitioned_full_scan(
        "SELECT COUNT(*) FROM `demo-project.analytics.events` "
        "WHERE _PARTITIONDATE >= DATE_SUB(CURRENT_DATE(), INTERVAL 7 DAY)",
        ref_tables,
        part_tables,
    )
    self.assertFalse(flagged_pdate)

    # Negative 3: explicit WHERE BETWEEN on `_PARTITIONTIME` pseudo-column.
    flagged_ptime, _ = detect_unpartitioned_full_scan(
        "SELECT COUNT(*) FROM `demo-project.analytics.events` "
        "WHERE _PARTITIONTIME BETWEEN TIMESTAMP('2025-01-01') AND TIMESTAMP('2025-01-07')",
        ref_tables,
        part_tables,
    )
    self.assertFalse(flagged_ptime)

    # Negative 4: partition filter on backticked column inside JOIN ON clause.
    flagged_on, _ = detect_unpartitioned_full_scan(
        "SELECT COUNT(*) FROM `demo-project.analytics.events` e "
        "JOIN `demo-project.analytics.dates` d ON e.`event_date` = d.dt",
        ref_tables,
        part_tables,
    )
    self.assertFalse(flagged_on)

    # Positive 3: OR-poisoned WHERE clause cannot prune partitions -> must flag I13.
    flagged_or_poison, _ = detect_unpartitioned_full_scan(
        "SELECT COUNT(*) FROM `demo-project.analytics.events` "
        "WHERE event_date >= '2025-01-01' OR country = 'US'",
        ref_tables,
        part_tables,
    )
    self.assertTrue(flagged_or_poison)

    # Negative 5: parenthesized OR where EVERY disjunct bounds event_date DOES prune.
    flagged_or_safe, _ = detect_unpartitioned_full_scan(
        "SELECT COUNT(*) FROM `demo-project.analytics.events` "
        "WHERE (event_date = '2025-01-01' OR event_date = '2025-01-02') "
        "AND country = 'US'",
        ref_tables,
        part_tables,
    )
    self.assertFalse(flagged_or_safe)


class BigQueryReadOnlySandboxTest(unittest.TestCase):
  """Tests hermetic dry-run gating, cost aborts, retries, and live execution."""

  def test_dry_run_byte_ceiling_aborts_before_live_execution(self) -> None:
    """Live execution MUST NEVER run when dry_run exceeds max_bytes_billed."""
    # Capture every POST payload so we prove zero live jobs were dispatched.
    calls: list[dict[str, object]] = []

    def _mock_post(
        url: str,
        headers: dict[str, str],
        payload: dict[str, object],
    ) -> dict[str, object]:
      """Records every BigQuery REST POST and returns a 50 GiB dry-run estimate."""
      # Ignore headers/url while recording payload to verify dryRun-only dispatch.
      del url, headers
      calls.append(payload)
      return {
          "statistics": {
              "query": {
                  "totalBytesProcessed": str(50 * 1024**3),
                  "cacheHit": False,
                  "statementType": "SELECT",
                  "referencedTables": [{
                      "projectId": "demo-project",
                      "datasetId": "analytics",
                      "tableId": "events",
                  }],
              }
          }
      }

    # Configure a strict 10 GiB ceiling against the 50 GiB estimated query.
    policy = BigQueryPolicy(
        project_id="demo-project",
        location="US",
        max_bytes_billed=10 * 1024**3,
    )
    sandbox = BigQueryReadOnlySandbox(
        policy=policy,
        http_post_fn=_mock_post,
        sleep_fn=_noop_sleep,
    )
    # Expect hard abort before any live billable query runs.
    with self.assertRaises(BigQueryCostCeilingError):
      sandbox.execute("SELECT * FROM `demo-project.analytics.events`")

    # Proof: exactly ONE REST call occurred, and it was strictly `dryRun=True`.
    self.assertEqual(len(calls), 1)
    cfg = calls[0]["configuration"]
    assert isinstance(cfg, dict)
    self.assertTrue(cfg["dryRun"])

  def test_i13_partition_guard_aborts_and_can_be_toggled(self) -> None:
    """Unpartitioned full scan aborts when guarded, runs when explicitly off."""
    # Track every REST POST call across guarded and unguarded invocations.
    calls: list[dict[str, object]] = []

    def _mock_post(
        url: str,
        headers: dict[str, str],
        payload: dict[str, object],
    ) -> dict[str, object]:
      """Returns a 2 GiB dry-run or inline rows on live execution."""
      del url, headers
      calls.append(payload)
      cfg = payload["configuration"]
      assert isinstance(cfg, dict)
      # Serve 2 GiB metadata on dry-run; serve scalar row count on live job.
      if cfg.get("dryRun"):
        return {
            "statistics": {
                "query": {
                    "totalBytesProcessed": str(2 * 1024**3),
                    "cacheHit": False,
                    "statementType": "SELECT",
                    "referencedTables": [{
                        "projectId": "demo-project",
                        "datasetId": "analytics",
                        "tableId": "events",
                    }],
                }
            }
        }
      return {
          "schema": {"fields": [{"name": "cnt", "type": "INT64"}]},
          "rows": [{"f": [{"v": "7"}]}],
      }

    # 2 GiB is below 10 GiB ceiling, but exceeds 100 MiB I13 partition threshold.
    policy = BigQueryPolicy(
        project_id="demo-project",
        max_bytes_billed=10 * 1024**3,
        partitioned_tables=(("analytics.events", "event_date"),),
        partition_scan_threshold_bytes=100 * 1024**2,
    )
    sandbox = BigQueryReadOnlySandbox(
        policy=policy,
        http_post_fn=_mock_post,
        sleep_fn=_noop_sleep,
    )
    # Default `enforce_partition_guard=True` aborts before live execution.
    with self.assertRaises(BigQueryCostCeilingError) as ctx:
      sandbox.execute(
          "SELECT COUNT(*) FROM `demo-project.analytics.events`",
          enforce_partition_guard=True,
      )
    self.assertIn("I13_UNPARTITIONED_FULL_SCAN", str(ctx.exception))
    self.assertEqual(len(calls), 1)

    # Disabling partition guard allows live execution while preserving warnings.
    outcome = sandbox.execute(
        "SELECT COUNT(*) FROM `demo-project.analytics.events`",
        enforce_partition_guard=False,
    )
    # Confirm live query succeeded and carried dry-run I13 metadata forward.
    self.assertTrue(outcome.succeeded)
    self.assertEqual(outcome.rows, ((7,),))
    assert outcome.dry_run_result is not None
    self.assertTrue(outcome.dry_run_result.unpartitioned_full_scan)
    self.assertEqual(len(calls), 3)

  def test_live_execution_passes_max_bytes_billed_and_hashes_rows(self) -> None:
    """Approved query runs dry_run then live job and hashes normalized rows."""
    # Capture payloads and headers to verify billing headers and byte caps.
    recorded_payloads: list[dict[str, object]] = []
    recorded_headers: list[dict[str, str]] = []

    def _mock_post(
        url: str,
        headers: dict[str, str],
        payload: dict[str, object],
    ) -> dict[str, object]:
      """Handles dryRun=True first, then returns jobId for live execution."""
      # Assert canonical BigQuery REST API v2 `jobs.insert` endpoint URL.
      self.assertEqual(url, build_bigquery_jobs_url("demo-project"))
      recorded_headers.append(headers)
      recorded_payloads.append(payload)
      cfg = payload["configuration"]
      assert isinstance(cfg, dict)
      # Return dry-run stats on call 1 and jobReference handle on call 2.
      if cfg.get("dryRun"):
        return {
            "statistics": {
                "query": {
                    "totalBytesProcessed": "1048576",
                    "cacheHit": False,
                    "statementType": "SELECT",
                    "referencedTables": [{
                        "projectId": "demo-project",
                        "datasetId": "analytics",
                        "tableId": "events",
                    }],
                }
            }
        }
      return {
          "jobReference": {"projectId": "demo-project", "jobId": "job_abc_123"},
          "statistics": {
              "query": {
                  "totalBytesProcessed": "1048576",
                  "totalBytesBilled": "10485760",
              }
          },
      }

    def _mock_get(url: str, headers: dict[str, str]) -> dict[str, object]:
      """Returns BigQuery `queries/{jobId}` typed result rows."""
      del headers
      # Verify GET target resolves to the exact validated `queries/{jobId}` URL.
      self.assertIn("/queries/job_abc_123", url)
      return {
          "schema": {
              "fields": [
                  {"name": "country", "type": "STRING"},
                  {"name": "cnt", "type": "INT64"},
                  {"name": "rate", "type": "FLOAT64"},
              ]
          },
          "rows": [
              {"f": [{"v": "US"}, {"v": "42"}, {"v": "0.75"}]},
              {"f": [{"v": "CA"}, {"v": "10"}, {"v": "0.25"}]},
          ],
      }

    # Combine dataset allow-list, byte cap, and partition guard in one policy.
    policy = BigQueryPolicy(
        project_id="demo-project",
        location="US",
        max_bytes_billed=10 * 1024**3,
        allowed_datasets=("analytics",),
        partitioned_tables=(("analytics.events", "event_date"),),
    )
    sandbox = BigQueryReadOnlySandbox(
        policy=policy,
        http_post_fn=_mock_post,
        http_get_fn=_mock_get,
        sleep_fn=_noop_sleep,
    )
    # Partition-filtered ORDER BY query should pass all three sandbox layers.
    sql = (
        "SELECT country, COUNT(*) AS cnt, AVG(score) AS rate "
        "FROM `demo-project.analytics.events` "
        "WHERE event_date >= '2025-01-01' "
        "GROUP BY country ORDER BY cnt DESC"
    )
    outcome = sandbox.execute(sql, enforce_partition_guard=True)

    # Validate decoded typed rows, billing telemetry, and dry-run attachment.
    self.assertTrue(outcome.succeeded)
    self.assertEqual(outcome.column_names, ("country", "cnt", "rate"))
    self.assertEqual(outcome.rows, (("US", 42, 0.75), ("CA", 10, 0.25)))
    self.assertEqual(outcome.row_count, 2)
    self.assertEqual(outcome.bytes_processed, 1_048_576)
    self.assertEqual(outcome.bytes_billed, 10_485_760)
    self.assertIsNotNone(outcome.dry_run_result)
    assert outcome.dry_run_result is not None
    self.assertFalse(outcome.dry_run_result.unpartitioned_full_scan)

    # Confirm deterministic signature matches SQLite sandbox helper exactly.
    expected_sig = compute_result_signature(outcome.rows, preserve_row_order=True)
    self.assertEqual(outcome.result_signature, expected_sig)

    # Confirm live payload included server-side `maximumBytesBilled` & billing header.
    self.assertEqual(len(recorded_payloads), 2)
    live_cfg = recorded_payloads[1]["configuration"]
    assert isinstance(live_cfg, dict)
    live_q = live_cfg["query"]
    assert isinstance(live_q, dict)
    self.assertEqual(live_q["maximumBytesBilled"], str(10 * 1024**3))
    self.assertEqual(recorded_headers[0]["x-goog-user-project"], "demo-project")

  def test_disallowed_dataset_server_non_select_and_job_error(self) -> None:
    """Blocks disallowed datasets, non-SELECT dry_run, and captures job errors."""
    # Count POST calls to verify firewall aborts before any network dispatch.
    call_count = 0

    def _disallowed_post(
        url: str,
        headers: dict[str, str],
        payload: dict[str, object],
    ) -> dict[str, object]:
      """Returns dry-run referencing an out-of-policy dataset."""
      del url, headers, payload
      nonlocal call_count
      call_count += 1
      return {
          "statistics": {
              "query": {
                  "totalBytesProcessed": "1024",
                  "statementType": "SELECT",
                  "referencedTables": [{
                      "projectId": "demo-project",
                      "datasetId": "restricted_hr",
                      "tableId": "salaries",
                  }],
              }
          }
      }

    sandbox = BigQueryReadOnlySandbox(
        policy=BigQueryPolicy(
            project_id="demo-project",
            allowed_datasets=("analytics",),
        ),
        http_post_fn=_disallowed_post,
        sleep_fn=_noop_sleep,
    )
    # Firewall triggers BEFORE any HTTP request (`call_count` remains 0).
    with self.assertRaises(BigQueryMutationBlockedError):
      sandbox.execute("DROP TABLE `demo-project.analytics.events`")
    self.assertEqual(call_count, 0)

    # Dataset allow-list blocks live execution after dry-run (`call_count == 1`).
    with self.assertRaises(BigQuerySandboxError):
      sandbox.execute("SELECT * FROM `demo-project.restricted_hr.salaries`")
    self.assertEqual(call_count, 1)

    # Server-reported non-SELECT `statementType` must also abort live execution.
    def _script_stmt_post(
        url: str,
        headers: dict[str, str],
        payload: dict[str, object],
    ) -> dict[str, object]:
      """Simulates BigQuery compiler tagging a query as non-SELECT SCRIPT."""
      del url, headers, payload
      return {"statistics": {"query": {"totalBytesProcessed": "0", "statementType": "SCRIPT"}}}

    script_sandbox = BigQueryReadOnlySandbox(
        policy=BigQueryPolicy(project_id="demo-project"),
        http_post_fn=_script_stmt_post,
        sleep_fn=_noop_sleep,
    )
    with self.assertRaises(BigQueryMutationBlockedError):
      script_sandbox.execute("SELECT 1")

    # Live job `status.errorResult` returns `succeeded=False` with sanitized error.
    def _runtime_err_post(
        url: str,
        headers: dict[str, str],
        payload: dict[str, object],
    ) -> dict[str, object]:
      """Approves dry-run then returns a BigQuery runtime division error."""
      del url, headers
      cfg = payload["configuration"]
      assert isinstance(cfg, dict)
      if cfg.get("dryRun"):
        return {"statistics": {"query": {"totalBytesProcessed": "128", "statementType": "SELECT"}}}
      return {"status": {"errorResult": {"message": "Division by zero: 1 / 0"}}}

    err_sandbox = BigQueryReadOnlySandbox(
        policy=BigQueryPolicy(project_id="demo-project"),
        http_post_fn=_runtime_err_post,
        sleep_fn=_noop_sleep,
    )
    outcome = err_sandbox.execute("SELECT 1 / 0")
    # Runtime SQL errors return structured failed outcomes rather than raising.
    self.assertFalse(outcome.succeeded)
    self.assertIn("Division by zero", outcome.error_message)

  def test_bigquery_transient_503_and_401_token_refresh(self) -> None:
    """Retries transient HTTP 503 and refreshes bearer token once on HTTP 401."""
    # Track issued OAuth tokens and total HTTP dispatch attempts.
    tokens_issued = 0
    attempts = 0

    def _token_supplier() -> tuple[str, float]:
      """Issues sequential synthetic bearer tokens on each refresh."""
      nonlocal tokens_issued
      tokens_issued += 1
      return (f"synthetic-token-{tokens_issued}", 3600.0)

    def _flaky_bq_post(
        url: str,
        headers: dict[str, str],
        payload: dict[str, object],
    ) -> dict[str, object]:
      """Raises 401 on attempt 1, 503 on attempt 2, then succeeds on attempt 3."""
      del payload
      nonlocal attempts
      attempts += 1
      # First attempt observes stale token 1 and simulates HTTP 401 eviction.
      if attempts == 1:
        self.assertEqual(headers["Authorization"], "Bearer synthetic-token-1")
        raise _make_http_error(url, 401, "Unauthorized")
      if attempts == 2:
        # Confirm token was evicted and refreshed after HTTP 401.
        self.assertEqual(headers["Authorization"], "Bearer synthetic-token-2")
        raise _make_http_error(url, 503, "Service Unavailable")
      return {"statistics": {"query": {"totalBytesProcessed": "512", "statementType": "SELECT"}}}

    sandbox = BigQueryReadOnlySandbox(
        policy=BigQueryPolicy(project_id="demo-project"),
        max_retries=4,
        token_supplier=_token_supplier,
        http_post_fn=_flaky_bq_post,
        sleep_fn=_noop_sleep,
    )
    # Exercise structural `DryRunPort.dry_run_sql` alias end to end.
    dry_res = sandbox.dry_run_sql("SELECT 1")
    self.assertEqual(attempts, 3)
    self.assertEqual(tokens_issued, 2)
    self.assertEqual(dry_res.total_bytes_processed, 512)


class ConversationalAnalyticsClientTest(unittest.TestCase):
  """Tests GCP-CA-Base vs GCP-CA-Catalog payloads, extraction, retries & timing."""

  def test_base_and_catalog_payload_isolation(self) -> None:
    """Base arm strips catalog/verified context; Catalog arm embeds both."""
    # Supply catalog text + verified queries to Base arm to prove hard stripping.
    base_cfg = ConversationalAnalyticsConfig(
        project_id="demo-project",
        location="global",
        dataset_tables=("analytics.events", "demo-project.analytics.users"),
        catalog_context="event_date DATE -- range: 2024-01-01..2025-12-31",
        verified_queries=(("Count US users", "SELECT COUNT(*) FROM analytics.users"),),
        mode="base",
    )
    base_payload = build_ca_chat_payload("How many events per country?", base_cfg)
    base_ctx = base_payload["inlineContext"]
    assert isinstance(base_ctx, dict)
    # Base arm must keep systemInstruction empty and omit exampleQueries.
    self.assertEqual(base_ctx["systemInstruction"], "")
    self.assertNotIn("exampleQueries", base_ctx)
    # Verify 2-part table refs inherit `config.project_id` cleanly.
    bq_refs = base_ctx["datasourceReferences"]["bq"]["tableReferences"]  # type: ignore[index]
    self.assertEqual(len(bq_refs), 2)
    self.assertEqual(bq_refs[0]["projectId"], "demo-project")
    self.assertEqual(bq_refs[0]["datasetId"], "analytics")
    self.assertEqual(bq_refs[0]["tableId"], "events")

    # Catalog arm embeds Knowledge Catalog context and structured exampleQueries.
    cat_cfg = ConversationalAnalyticsConfig(
        project_id="demo-project",
        location="global",
        dataset_tables=("analytics.events",),
        catalog_context="event_date DATE -- range: 2024-01-01..2025-12-31",
        verified_queries=(("Count events", "SELECT COUNT(*) FROM analytics.events"),),
        mode="catalog",
    )
    cat_payload = build_ca_chat_payload("How many events in 2025?", cat_cfg)
    cat_ctx = cat_payload["inlineContext"]
    assert isinstance(cat_ctx, dict)
    # Assert both `MIN..MAX` bounds and verified queries appear in Catalog arm.
    self.assertIn("2024-01-01..2025-12-31", str(cat_ctx["systemInstruction"]))
    self.assertIn("exampleQueries", cat_ctx)
    self.assertEqual(len(cat_ctx["exampleQueries"]), 1)  # type: ignore[arg-type]

  def test_chat_http_503_retry_sql_extraction_and_uncached_latency(self) -> None:
    """Retries transient HTTP 503, extracts generatedSql, and records latency."""
    # Record attempts and billing headers across transient retry recovery.
    attempts = 0
    seen_headers: list[dict[str, str]] = []

    def _flaky_ca_post(
        url: str,
        headers: dict[str, str],
        payload: dict[str, object],
    ) -> list[object]:
      """Fails with HTTP 503 on attempt 1, then returns streaming CA messages."""
      del payload
      nonlocal attempts
      attempts += 1
      seen_headers.append(headers)
      # Confirm target URL matches public v1alpha `:chat` endpoint format.
      self.assertEqual(url, build_ca_chat_url("demo-project", "global"))
      if attempts == 1:
        raise _make_http_error(url, 503, "Service Unavailable")
      # Sleep 5 ms to guarantee measurably positive `uncached_latency_ms`.
      time.sleep(0.005)
      # Return canonical streaming list of Conversational Analytics messages.
      return [
          {"systemMessage": {"schema": {"result": {"datasources": []}}}},
          {
              "systemMessage": {
                  "data": {
                      "generatedSql": (
                          "SELECT country, COUNT(*) FROM `demo-project.analytics.events` "
                          "WHERE event_date >= '2025-01-01' GROUP BY country;"
                      )
                  }
              }
          },
          {
              "systemMessage": {
                  "text": {"parts": ["Here is the event count by country."]}
              },
              "usageMetadata": {
                  "promptTokenCount": 320,
                  "candidatesTokenCount": 64,
              },
          },
      ]

    # Configure Catalog arm client with bounded retries and hermetic transport.
    cfg = ConversationalAnalyticsConfig(
        project_id="demo-project",
        location="global",
        dataset_tables=("demo-project.analytics.events",),
        mode="catalog",
        catalog_context="events.event_date: DATE (2025-01-01..2025-12-31)",
    )
    client = ConversationalAnalyticsClient(
        config=cfg,
        max_retries=3,
        http_post_fn=_flaky_ca_post,
        sleep_fn=_noop_sleep,
    )
    resp = client.chat("Count events per country in 2025.")

    # Verify retry recovery, header billing attribution, SQL cleanup, and timing.
    self.assertEqual(attempts, 2)
    self.assertEqual(seen_headers[0]["x-goog-user-project"], "demo-project")
    self.assertTrue(resp.generated_sql.startswith("SELECT country"))
    self.assertFalse(resp.generated_sql.endswith(";"))
    self.assertEqual(resp.natural_response, "Here is the event count by country.")
    self.assertEqual(resp.prompt_tokens, 320)
    self.assertEqual(resp.completion_tokens, 64)
    self.assertEqual(resp.mode, "catalog")
    self.assertGreaterEqual(resp.uncached_latency_ms, 4.0)
    self.assertGreaterEqual(len(resp.raw_trace), 3)

  def test_fenced_sql_fallback_batch_chat_and_non_retryable_400(self) -> None:
    """Tests fenced SQL fallback, ordered chat_batch, and fast HTTP 400 failure."""
    def _fenced_post(
        url: str,
        headers: dict[str, str],
        payload: dict[str, object],
    ) -> dict[str, object]:
      """Echoes question index inside a markdown-fenced GoogleSQL block."""
      del url, headers
      # Extract user prompt text to verify order-preserving concurrent batching.
      msgs = payload["messages"]
      assert isinstance(msgs, list)
      q_txt = str(msgs[0]["userMessage"]["text"])  # type: ignore[index]
      return {
          "messages": [{
              "systemMessage": {
                  "text": {
                      "parts": [f"Use:\n```googlesql\nSELECT '{q_txt}' AS q;\n```"]
                  }
              }
          }]
      }

    cfg = ConversationalAnalyticsConfig(
        project_id="demo-project",
        dataset_tables=("analytics.events",),
        mode="base",
    )
    client = ConversationalAnalyticsClient(
        config=cfg,
        http_post_fn=_fenced_post,
        sleep_fn=_noop_sleep,
    )
    # Concurrent `chat_batch` must preserve exact 1-to-1 question alignment.
    batch_res = client.chat_batch(("q1", "q2", "q3"), max_concurrency=3)
    self.assertEqual(
        tuple(r.generated_sql for r in batch_res),
        ("SELECT 'q1' AS q", "SELECT 'q2' AS q", "SELECT 'q3' AS q"),
    )

    # Non-retryable HTTP 400 must fail on attempt 1 without wasting retries.
    bad_attempts = 0

    def _bad_req_post(
        url: str,
        headers: dict[str, str],
        payload: dict[str, object],
    ) -> dict[str, object]:
      """Raises HTTP 400 Bad Request immediately."""
      del headers, payload
      nonlocal bad_attempts
      bad_attempts += 1
      raise _make_http_error(url, 400, "Bad Request")

    bad_client = ConversationalAnalyticsClient(
        config=cfg,
        max_retries=3,
        http_post_fn=_bad_req_post,
        sleep_fn=_noop_sleep,
    )
    with self.assertRaises(ConversationalAnalyticsError):
      bad_client.chat("Broken payload")
    self.assertEqual(bad_attempts, 1)

    # Invalid mode or invalid GCP project ID must fail closed eagerly.
    with self.assertRaises(ConversationalAnalyticsError):
      ConversationalAnalyticsClient(
          config=ConversationalAnalyticsConfig(project_id="demo-project", mode="invalid")
      )


class Spider2LoaderAndBirdMapperTest(unittest.TestCase):
  """Tests Spider 2.0-Lite BigQuery JSONL loading, traversal guards & BIRD map."""

  def test_loads_bigquery_instances_and_external_knowledge(self) -> None:
    """Filters JSONL strictly to BigQuery tasks and loads confined docs/gold."""
    # Stage a synthetic public Spider 2.0-Lite directory inside TemporaryDirectory.
    with tempfile.TemporaryDirectory() as tmp_str:
      root = pathlib.Path(tmp_str)
      docs_dir = root / "documents"
      gold_dir = root / "gold_sql"
      docs_dir.mkdir()
      gold_dir.mkdir()

      # Write valid external knowledge and gold SQL inside confined folders.
      (docs_dir / "ga4_notes.md").write_text(
          "Use event_date partition filter for GA4 tables.\n",
          encoding="utf-8",
      )
      (gold_dir / "bq001.sql").write_text(
          "SELECT COUNT(*) FROM `bigquery-public-data.ga4.events`",
          encoding="utf-8",
      )

      # Mix BigQuery, Snowflake, and SQLite lines to verify dialect filtering.
      lines = [
          json.dumps({
              "instance_id": "bq001",
              "db": "bigquery-public-data.ga4",
              "question": "Count total GA4 events.",
              "external_knowledge": "ga4_notes.md",
          }),
          json.dumps({
              "instance_id": "sf001",
              "db": "snowflake_db",
              "question": "Snowflake task should be filtered out.",
              "external_knowledge": None,
          }),
          json.dumps({
              "instance_id": "local001",
              "db": "sqlite_db",
              "question": "SQLite task should be filtered out.",
          }),
          json.dumps({
              "instance_id": "custom_02",
              "dialect": "bigquery",
              "db": "demo_dataset",
              "question": "Explicit dialect BigQuery task.",
              "gold_sql": "SELECT 1",
          }),
      ]
      (root / "spider2-lite.jsonl").write_text(
          "\n".join(lines) + "\n", encoding="utf-8"
      )

      # Confirm only the 2 BigQuery entries are retained with hydrated docs/SQL.
      tasks = load_spider2_lite_bigquery(root, gold_sql_subdir="gold_sql")
      self.assertEqual(len(tasks), 2)
      self.assertEqual(tasks[0].instance_id, "bq001")
      self.assertEqual(tasks[0].dialect, "bigquery")
      self.assertIn("event_date partition filter", tasks[0].external_knowledge)
      self.assertIn("SELECT COUNT(*)", tasks[0].gold_sql)
      self.assertEqual(tasks[1].instance_id, "custom_02")
      self.assertEqual(tasks[1].gold_sql, "SELECT 1")

  def test_rejects_external_knowledge_path_traversal_and_symlinks(self) -> None:
    """Blocks `..`, absolute paths, backslashes, and symlink escapes."""
    with tempfile.TemporaryDirectory() as outer_str:
      outer = pathlib.Path(outer_str)
      # Create a sensitive file outside `split_dir` that attacks try to read.
      secret_file = outer / "secret.txt"
      secret_file.write_text("CONFIDENTIAL", encoding="utf-8")

      # Build isolated child split root and confined documents directory.
      split_dir = outer / "split"
      docs_dir = split_dir / "documents"
      docs_dir.mkdir(parents=True)

      # Create an adversarial symlink inside `documents/` escaping `split_dir`.
      evil_link = docs_dir / "escape_link.md"
      evil_link.symlink_to(secret_file)

      # Exercise relative parent escapes, absolute paths, backslashes, & symlinks.
      traversal_payloads = (
          "../secret.txt",
          "../../etc/passwd",
          "/etc/passwd",
          "subdir\\..\\secret.txt",
          "escape_link.md",
      )
      # Every traversal vector must fail closed with `CloudGCPError`.
      for bad_ref in traversal_payloads:
        with self.subTest(ref=bad_ref):
          with self.assertRaises(CloudGCPError):
            resolve_external_knowledge_file(split_dir, bad_ref)

      # Also confirm JSONL loader fails closed on a malicious `external_knowledge`.
      (split_dir / "spider2-lite.jsonl").write_text(
          json.dumps({
              "instance_id": "bq999",
              "db": "public_db",
              "question": "Attack test",
              "external_knowledge": "../../secret.txt",
          })
          + "\n",
          encoding="utf-8",
      )
      with self.assertRaises(CloudGCPError):
        load_spider2_lite_bigquery(split_dir)

  def test_map_bird_schema_to_bq_tables_and_catalog_ddl(self) -> None:
    """Deterministically maps BIRD tables (with collisions) and renders DDL."""
    # Construct a BIRD schema with spaces, hyphens, leading digits, and FKs.
    schema = DatabaseSchema(
        db_id="california-schools",
        tables=(
            TableSchema(
                name="frpm",
                columns=(
                    ColumnSchema(
                        name="CDSCode",
                        data_type="TEXT",
                        is_primary_key=True,
                        description="Unique county-district-school code",
                    ),
                    ColumnSchema(
                        name="Enrollment (K-12)",
                        data_type="REAL",
                        value_range=("10.0", "5000.0"),
                        value_examples=("100.0", "250.0"),
                    ),
                ),
            ),
            # Leading digit table name requires deterministic `tbl_` prefixing.
            TableSchema(
                name="2024 sales",
                columns=(ColumnSchema(name="id", data_type="INTEGER"),),
            ),
            # Deliberate collision after punctuation sanitization with `2024 sales`.
            TableSchema(
                name="2024-sales",
                columns=(ColumnSchema(name="id", data_type="INTEGER"),),
            ),
        ),
        foreign_keys=(
            ForeignKeyEdge("2024 sales", "id", "frpm", "CDSCode"),
        ),
    )

    # Verify deterministic identifier sanitization and `_2` collision suffixing.
    mapped = map_bird_schema_to_bq_tables(schema, project_id="demo-project")
    self.assertEqual(
        mapped["frpm"],
        "demo-project.bird_california_schools.frpm",
    )
    self.assertEqual(
        mapped["2024 sales"],
        "demo-project.bird_california_schools.tbl_2024_sales",
    )
    self.assertEqual(
        mapped["2024-sales"],
        "demo-project.bird_california_schools.tbl_2024_sales_2",
    )

    # Verify rendered Knowledge Catalog DDL carries BQ types, ranges, and FKs.
    ddl = render_bq_catalog_context(schema, project_id="demo-project")
    self.assertIn("CREATE TABLE `demo-project.bird_california_schools.frpm`", ddl)
    self.assertIn("FLOAT64", ddl)
    self.assertIn("range: 10.0..5000.0", ddl)
    self.assertIn("Foreign-Key Relationships", ddl)


# Allow direct execution via `python3 -m argus_sql.cloud_gcp.cloud_gcp_test`.
if __name__ == "__main__":
  unittest.main()
