"""Hermetic unit tests for Argus-SQL MCP guardrail middleware and Pareto engine.

Verifies deterministic BigQuery/GoogleSQL read-only firewalling, literal-safe
`SAFE_DIVIDE` rewrites, ascending `ORDER BY ... NULLS LAST` extrema guards,
sub-day timestamp `DATE(col)` wrapping, `I13_UNPARTITIONED_FULL_SCAN` partition
guard injection with dry-run byte reductions, full MCP JSON-RPC 2.0 handshake
and fail-closed validation, and 4D System-of-Action Pareto frontier analytics.
"""

import json
import math
import unittest

from argus_sql.mcp import ArgusMCPGuardrailMiddleware
from argus_sql.mcp import DryRunPort
from argus_sql.mcp import DryRunReport
from argus_sql.mcp import MCPToolCallRequest
from argus_sql.mcp import MiddlewareBlockedError
from argus_sql.mcp import ParetoAnalysisError
from argus_sql.mcp import PartitionGuardPolicy
from argus_sql.mcp import SystemParetoPoint
from argus_sql.mcp import audit_and_repair_bigquery_sql
from argus_sql.mcp import check_bigquery_read_only
from argus_sql.mcp import compute_cost_breakdown_usd_per_1k
from argus_sql.mcp import compute_latency_bytes_coupling
from argus_sql.mcp import compute_query_cost_usd_per_1k
from argus_sql.mcp import find_dominating_systems
from argus_sql.mcp import identify_pareto_frontier
from argus_sql.mcp import render_bigquery_pareto_latex_table
from argus_sql.mcp import rewrite_bigquery_asc_nulls_last
from argus_sql.mcp import rewrite_bigquery_safe_divide
from argus_sql.mcp import rewrite_bigquery_timestamp_date

# Reusable sample DDL with both sub-day timestamp and pure calendar date bounds.
_SAMPLE_BQ_DDL = """
CREATE TABLE `proj.analytics.events` (
  event_id INT64, -- unique event identifier
  event_date DATE, -- calendar date | range: '2024-01-01'..'2024-12-31'
  created_at TIMESTAMP, -- event creation time | range: '2024-01-01 00:00:00'..'2024-12-31 23:59:59'
  program STRING, -- meal program | examples: ['Free/Reduced', 'Standard Paid']
  county STRING -- county name | matched_values: ['Alameda', 'Los Angeles']
);
""".strip()


class _FakeDryRunAdapter:
  """Hermetic in-memory `DryRunPort` simulating BigQuery partition pruning."""

  def __init__(
      self,
      unpartitioned_bytes: int = 50 * (1024**3),
      partitioned_bytes: int = 2 * (1024**3),
      ceiling_bytes: int = 10 * (1024**3),
      force_non_read_only: bool = False,
  ) -> None:
    """Configures deterministic dry-run byte counts and call history."""
    # Store simulated scan sizes so tests verify exact byte reductions offline.
    self._unpartitioned_bytes = unpartitioned_bytes
    self._partitioned_bytes = partitioned_bytes
    self._ceiling_bytes = ceiling_bytes
    self._force_non_read_only = force_non_read_only
    # Record every SQL string passed to `dry_run_sql` for RPC count assertions.
    self.seen_sqls: list[str] = []

  def dry_run_sql(self, sql: str) -> DryRunReport:
    """Returns lower scanned bytes whenever an `event_date` filter is present.

    Args:
      sql: Candidate GoogleSQL query inspected by the fake dry-run backend.

    Returns:
      DryRunReport reflecting partition pruning and configured byte ceilings.
    """
    # Append every inspected query so tests verify mutations never reach dry-run.
    self.seen_sqls.append(sql)
    # Detect whether a bounded partition predicate prunes the events scan.
    has_filter = (
        "event_date >=" in sql.lower()
        or "_partitiondate >=" in sql.lower()
        or "where event_date =" in sql.lower()
    )
    est_bytes = (
        self._partitioned_bytes if has_filter else self._unpartitioned_bytes
    )
    return DryRunReport(
        total_bytes_processed=est_bytes,
        is_read_only=not self._force_non_read_only,
        exceeds_byte_ceiling=est_bytes > self._ceiling_bytes,
        unpartitioned_full_scan=not has_filter,
        partition_warnings=(
            () if has_filter else ("Missing event_date partition filter.",)
        ),
    )


class BigQueryDialectRepairTest(unittest.TestCase):
  """Tests deterministic zero-token BigQuery/GoogleSQL auditing and rewrites."""

  def test_read_only_firewall_blocks_ddl_dml_and_stacked_queries(self) -> None:
    """Rejects DROP, DELETE, UPDATE, MERGE, CALL, and stacked `;` injections."""
    # Adversarial mutation payloads must be rejected deterministically.
    blocked_payloads = (
        "",
        "   ;  ",
        "DROP TABLE analytics.events",
        "DELETE FROM analytics.events WHERE id = 1",
        "INSERT INTO analytics.events VALUES (1)",
        "UPDATE analytics.events SET x = 1",
        "MERGE analytics.events USING src ON TRUE WHEN MATCHED THEN DELETE",
        "CREATE TABLE tmp AS SELECT 1",
        "ALTER TABLE analytics.events ADD COLUMN y INT64",
        "TRUNCATE TABLE analytics.events",
        "EXPORT DATA OPTIONS(uri='gs://b/*.csv') AS SELECT 1",
        "CALL my_dataset.stored_proc()",
        "SELECT 1; DROP TABLE analytics.events",
        "/* safe comment */ DELETE FROM analytics.events",
        "# BigQuery hash comment\nDROP TABLE analytics.events",
        "WITH c AS (SELECT 1) DELETE FROM analytics.events",
    )
    # Verify every adversarial query returns is_read_only=False with a reason.
    for sql in blocked_payloads:
      is_ro, reason = check_bigquery_read_only(sql)
      self.assertFalse(is_ro, f"Expected firewall to block: {sql!r}")
      self.assertTrue(reason)

  def test_read_only_firewall_preserves_safe_selects_and_quoted_literals(
      self,
  ) -> None:
    """Allows SELECT/WITH queries containing mutation words inside quotes."""
    # Strings and backtick identifiers containing DDL words must not false-alarm.
    safe_queries = (
        "SELECT 1;",
        "SELECT 'DELETE FROM foo; DROP TABLE bar' AS msg FROM `drop_events`",
        'SELECT "UPDATE table SET x=1" FROM analytics.events WHERE note != "a;b"',
        "WITH recent AS (SELECT * FROM `proj.ds.events`) SELECT * FROM recent",
        "(SELECT 1 AS a) UNION ALL (SELECT 2 AS a)",
    )
    # Verify every safe analytical query clears the pre-flight firewall.
    for sql in safe_queries:
      is_ro, reason = check_bigquery_read_only(sql)
      self.assertTrue(is_ro, f"Unexpectedly blocked safe SQL {sql!r}: {reason}")
      self.assertEqual(reason, "")

  def test_safe_divide_preserves_literals_backticks_and_existing_calls(
      self,
  ) -> None:
    """Rewrites bare divisions to `SAFE_DIVIDE` without touching string slashes."""
    # String literal `'Free/Reduced'` must stay untouched while ratio rewrites.
    sql = (
        "SELECT free_meals / enrollment AS rate "
        "FROM schools WHERE meal_type = 'Free/Reduced'"
    )
    repaired, changed = rewrite_bigquery_safe_divide(
        sql, question="What is the free meal rate?"
    )
    self.assertTrue(changed)
    self.assertIn("SAFE_DIVIDE(free_meals, enrollment)", repaired)
    self.assertIn("'Free/Reduced'", repaired)

    # Already-guarded `SAFE_DIVIDE(...)` calls must remain completely unchanged.
    already_safe = "SELECT SAFE_DIVIDE(clicks, impressions) FROM ads"
    same_sql, same_changed = rewrite_bigquery_safe_divide(
        already_safe, question="What is the click rate?"
    )
    self.assertFalse(same_changed)
    self.assertEqual(same_sql, already_safe)

    # Backtick identifiers with internal slashes act as atomic column operands.
    bt_sql = "SELECT `Free/Reduced` / `Enrollment (K-12)` FROM schools"
    bt_repaired, bt_changed = rewrite_bigquery_safe_divide(
        bt_sql, question="Compute the free meal ratio"
    )
    self.assertTrue(bt_changed)
    self.assertEqual(
        bt_repaired,
        "SELECT SAFE_DIVIDE(`Free/Reduced`, `Enrollment (K-12)`) FROM schools",
    )

    # Scaled percentage numerator `SUM(a) * 100.0 / SUM(b)` stays unified.
    pct_sql = "SELECT SUM(a) * 100.0 / SUM(b) FROM metrics"
    pct_repaired, pct_changed = rewrite_bigquery_safe_divide(
        pct_sql, question="What percentage of b is a?"
    )
    self.assertTrue(pct_changed)
    self.assertEqual(
        pct_repaired, "SELECT SAFE_DIVIDE(SUM(a) * 100.0, SUM(b)) FROM metrics"
    )

    # Nonzero constant scaling without ratio intent remains untouched.
    const_sql = "SELECT revenue / 1000.0 FROM sales"
    const_out, const_changed = rewrite_bigquery_safe_divide(
        const_sql, question="Show revenue in thousands"
    )
    self.assertFalse(const_changed)
    self.assertEqual(const_out, const_sql)

  def test_order_by_asc_limit_adds_nulls_last(self) -> None:
    """Appends `NULLS LAST` to unguarded ascending extrema queries."""
    # Explicit ASC extrema query receives `NULLS LAST` before `LIMIT`.
    sql_asc = "SELECT school FROM schools ORDER BY sat_score ASC LIMIT 1"
    rep_asc, ch_asc = rewrite_bigquery_asc_nulls_last(sql_asc)
    self.assertTrue(ch_asc)
    self.assertEqual(
        rep_asc,
        "SELECT school FROM schools ORDER BY sat_score ASC NULLS LAST LIMIT 1",
    )

    # Implicit ascending `ORDER BY col LIMIT k` is promoted to `ASC NULLS LAST`.
    sql_implicit = "SELECT school FROM schools ORDER BY sat_score LIMIT 5"
    rep_imp, ch_imp = rewrite_bigquery_asc_nulls_last(sql_implicit)
    self.assertTrue(ch_imp)
    self.assertEqual(
        rep_imp,
        "SELECT school FROM schools ORDER BY sat_score ASC NULLS LAST LIMIT 5",
    )

    # DESC, pre-existing NULLS LAST, and explicit IS NOT NULL stay untouched.
    for untouched in (
        "SELECT school FROM schools ORDER BY sat_score DESC LIMIT 1",
        "SELECT school FROM schools ORDER BY sat_score ASC NULLS LAST LIMIT 1",
        "SELECT school FROM schools WHERE sat_score IS NOT NULL ORDER BY sat_score ASC LIMIT 1",
    ):
      out, changed = rewrite_bigquery_asc_nulls_last(untouched)
      self.assertFalse(changed)
      self.assertEqual(out, untouched)

  def test_timestamp_bare_date_wrapping_uses_ddl_ranges(self) -> None:
    """Wraps sub-day timestamps in `DATE(col)` while sparing pure DATE columns."""
    # Mix sub-day TIMESTAMP column and pure calendar DATE column in one WHERE.
    sql = (
        "SELECT COUNT(*) FROM `proj.analytics.events` AS e "
        "WHERE e.created_at = '2024-06-15' AND e.event_date = '2024-06-15'"
    )
    repaired, changed = rewrite_bigquery_timestamp_date(sql, _SAMPLE_BQ_DDL)
    self.assertTrue(changed)
    self.assertIn("DATE(e.created_at) = '2024-06-15'", repaired)
    # Pure DATE column must NOT be unnecessarily wrapped in `DATE(...)`.
    self.assertIn("AND e.event_date = '2024-06-15'", repaired)

    # Calling a second time must be idempotent (never double-wrap DATE(DATE())).
    again, changed_again = rewrite_bigquery_timestamp_date(repaired, _SAMPLE_BQ_DDL)
    self.assertFalse(changed_again)
    self.assertEqual(again, repaired)

  def test_i13_partition_guard_detection_injection_and_safety(self) -> None:
    """Flags `I13_UNPARTITIONED_FULL_SCAN`, injects safe guards, skips bad ones."""
    guard = PartitionGuardPolicy(
        table="proj.analytics.events",
        partition_col="event_date",
        default_window_expr="DATE_SUB(CURRENT_DATE(), INTERVAL 30 DAY)",
    )
    # Projecting `event_date` in SELECT without WHERE filtering must still flag!
    sql_no_where = (
        "SELECT e.event_date, COUNT(*) AS cnt "
        "FROM `proj.analytics.events` AS e GROUP BY e.event_date"
    )
    report = audit_and_repair_bigquery_sql(
        sql_no_where, partition_guards=(guard,)
    )
    self.assertTrue(report.is_read_only)
    self.assertIn("I13_UNPARTITIONED_FULL_SCAN", report.invariants_triggered)
    self.assertIn(
        "WHERE e.event_date >= DATE_SUB(CURRENT_DATE(), INTERVAL 30 DAY) GROUP BY",
        report.repaired_sql,
    )

    # Existing WHERE with OR must parenthesize existing predicate safely.
    sql_or = (
        "SELECT event_id FROM `proj.analytics.events` "
        "WHERE program = 'Free/Reduced' OR county = 'Alameda' LIMIT 10"
    )
    rep_or = audit_and_repair_bigquery_sql(sql_or, partition_guards=(guard,))
    self.assertIn(
        "WHERE (program = 'Free/Reduced' OR county = 'Alameda') "
        "AND event_date >= DATE_SUB(CURRENT_DATE(), INTERVAL 30 DAY) LIMIT 10",
        rep_or.repaired_sql,
    )

    # Query already filtering on `_PARTITIONDATE` must NOT trigger I13.
    sql_guarded = (
        "SELECT COUNT(*) FROM `proj.analytics.events` "
        "WHERE _PARTITIONDATE >= DATE '2024-06-01'"
    )
    rep_ok = audit_and_repair_bigquery_sql(sql_guarded, partition_guards=(guard,))
    self.assertNotIn("I13_UNPARTITIONED_FULL_SCAN", rep_ok.invariants_triggered)
    self.assertEqual(rep_ok.repaired_sql, sql_guarded)

    # Subquery-only table reference flags I13 without corrupting outer WHERE.
    sql_sub = "SELECT COUNT(*) FROM (SELECT event_id FROM `proj.analytics.events`) AS s"
    rep_sub = audit_and_repair_bigquery_sql(sql_sub, partition_guards=(guard,))
    self.assertIn("I13_UNPARTITIONED_FULL_SCAN", rep_sub.invariants_triggered)
    self.assertEqual(rep_sub.repaired_sql, sql_sub)

    # Unsafe partition window expression containing `; DROP` is never injected.
    malicious_guard = ("proj.analytics.events", "event_date", "DATE '2024-01-01'; DROP TABLE x")
    rep_mal = audit_and_repair_bigquery_sql(sql_no_where, partition_guards=(malicious_guard,))
    self.assertIn("I13_UNPARTITIONED_FULL_SCAN", rep_mal.invariants_triggered)
    self.assertNotIn("DROP", rep_mal.repaired_sql)


class ArgusMCPGuardrailMiddlewareTest(unittest.TestCase):
  """Tests end-to-end middleware dry-run gating and MCP JSON-RPC 2.0 server."""

  def test_partition_guard_injection_reduces_dry_run_bytes_and_approves(
      self,
  ) -> None:
    """Rescues an over-ceiling full scan via `I13` partition injection."""
    fake_bq = _FakeDryRunAdapter(
        unpartitioned_bytes=50 * (1024**3),
        partitioned_bytes=2 * (1024**3),
        ceiling_bytes=10 * (1024**3),
    )
    # Confirm structural Protocol compatibility with `DryRunPort` at runtime.
    self.assertIsInstance(fake_bq, DryRunPort)
    mw = ArgusMCPGuardrailMiddleware(
        dry_run_port=fake_bq,
        max_bytes_billed=10 * (1024**3),
    )
    # Combine unsafe division, unfiltered ASC extrema, and unpartitioned scan.
    sql = (
        "SELECT county, clicks / impressions AS ctr "
        "FROM `proj.analytics.events` ORDER BY ctr ASC LIMIT 5"
    )
    decision = mw.evaluate_and_repair(
        sql=sql,
        question="Find the 5 counties with the lowest click rate",
        ddl_prompt=_SAMPLE_BQ_DDL,
        partition_guards=(
            (
                "proj.analytics.events",
                "event_date",
                "DATE_SUB(CURRENT_DATE(), INTERVAL 30 DAY)",
            ),
        ),
    )
    # Verify all three repairs applied and scan dropped from 50 GiB to 2 GiB.
    self.assertTrue(decision.approved)
    self.assertEqual(decision.bytes_before, 50 * (1024**3))
    self.assertEqual(decision.bytes_after, 2 * (1024**3))
    self.assertLess(decision.bytes_after or 0, decision.bytes_before or 0)
    self.assertGreaterEqual(decision.middleware_latency_ms, 0.0)
    self.assertIn("SAFE_DIVIDE(clicks, impressions)", decision.repaired_sql)
    self.assertIn("ORDER BY ctr ASC NULLS LAST LIMIT 5", decision.repaired_sql)
    self.assertIn("I13_UNPARTITIONED_FULL_SCAN", decision.invariants_triggered)
    self.assertEqual(len(fake_bq.seen_sqls), 2)

  def test_middleware_blocks_over_ceiling_and_never_dry_runs_mutations(
      self,
  ) -> None:
    """Blocks queries exceeding byte caps and short-circuits mutations pre-RPC."""
    fake_bq = _FakeDryRunAdapter(
        unpartitioned_bytes=25 * (1024**3),
        ceiling_bytes=10 * (1024**3),
    )
    mw = ArgusMCPGuardrailMiddleware(
        dry_run_port=fake_bq,
        max_bytes_billed=10 * (1024**3),
    )

    # Mutation must be rejected BEFORE calling `DryRunPort.dry_run_sql`.
    mut_decision = mw.evaluate_and_repair("DELETE FROM `proj.analytics.events`")
    self.assertFalse(mut_decision.approved)
    self.assertIsNone(mut_decision.bytes_before)
    self.assertIsNone(mut_decision.bytes_after)
    self.assertEqual(len(fake_bq.seen_sqls), 0)

    # Unrepaired query exceeding ceiling must fail closed without duplicate RPC.
    over_sql = "SELECT COUNT(*) FROM `proj.analytics.events`"
    over_decision = mw.evaluate_and_repair(over_sql)
    self.assertFalse(over_decision.approved)
    self.assertIn("BYTE_CEILING_EXCEEDED", over_decision.invariants_triggered)
    self.assertEqual(over_decision.bytes_before, 25 * (1024**3))
    self.assertEqual(over_decision.bytes_after, 25 * (1024**3))
    # Unchanged SQL reuses the initial dry-run report instead of double-calling.
    self.assertEqual(len(fake_bq.seen_sqls), 1)

    # Strict callers requesting exception semantics receive MiddlewareBlockedError.
    with self.assertRaises(MiddlewareBlockedError):
      mw.evaluate_and_repair(over_sql, raise_on_block=True)

  def test_mcp_jsonrpc_handshake_list_and_four_tools(self) -> None:
    """Verifies `initialize`, `tools/list`, and all four `tools/call` handlers."""
    fake_bq = _FakeDryRunAdapter(
        unpartitioned_bytes=4 * (1024**3),
        partitioned_bytes=1 * (1024**3),
        ceiling_bytes=10 * (1024**3),
    )
    mw = ArgusMCPGuardrailMiddleware(
        dry_run_port=fake_bq,
        max_bytes_billed=10 * (1024**3),
        known_literals=(("schools", "county", "Los Angeles"),),
    )

    # 1. MCP `initialize`, `notifications/initialized`, and `ping` lifecycle.
    init_resp = mw.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    )
    self.assertEqual(init_resp["id"], 1)
    self.assertIn("protocolVersion", init_resp["result"])
    self.assertIn("tools", init_resp["result"]["capabilities"])
    ping_resp = mw.handle_jsonrpc({"jsonrpc": "2.0", "id": "p1", "method": "ping"})
    self.assertEqual(ping_resp["result"], {})

    # Verify MCP `tools/list` returns exact schemas for all 4 guardrail tools.
    list_resp = mw.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
    )
    tool_names = [t["name"] for t in list_resp["result"]["tools"]]
    # Ensure tool order and names stay stable for external MCP agent clients.
    self.assertEqual(
        tool_names,
        [
            "argus_verify_sql",
            "argus_repair_sql",
            "argus_dry_run_cost_check",
            "argus_ground_literals",
        ],
    )

    # 3. `argus_verify_sql` approves valid read-only SQL and reports latency.
    ver_resp = mw.handle_jsonrpc({
        "jsonrpc": "2.0",
        "id": "req-verify",
        "method": "tools/call",
        "params": {
            "name": "argus_verify_sql",
            "arguments": {"sql": "SELECT 1 FROM `proj.analytics.events`"},
        },
    })
    # Decode text content block to confirm MCP 2024-11-05 wire compatibility.
    self.assertFalse(ver_resp["result"]["isError"])
    ver_data = json.loads(ver_resp["result"]["content"][0]["text"])
    self.assertTrue(ver_data["approved"])

    # 4. `argus_repair_sql` repairs division and verifies byte reduction.
    rep_resp = mw.handle_jsonrpc({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": "argus_repair_sql",
            "arguments": {
                "sql": "SELECT a / b FROM `proj.analytics.events`",
                "question": "What is the ratio of a to b?",
                "partition_guards": [
                    {
                        "table": "proj.analytics.events",
                        "partition_col": "event_date",
                        "default_window_expr": "DATE '2024-01-01'",
                    }
                ],
            },
        },
    })
    # Verify both SAFE_DIVIDE rewrite and before/after byte scan savings.
    self.assertFalse(rep_resp["result"]["isError"])
    rep_struct = rep_resp["result"]["structuredContent"]
    self.assertIn("SAFE_DIVIDE(a, b)", rep_struct["repaired_sql"])
    self.assertEqual(rep_struct["bytes_before"], 4 * (1024**3))
    self.assertEqual(rep_struct["bytes_after"], 1 * (1024**3))

    # 5. `argus_dry_run_cost_check` computes estimated BigQuery scan USD cleanly.
    cost_resp = mw.handle_jsonrpc({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {
            "name": "argus_dry_run_cost_check",
            "arguments": {
                "sql": "SELECT COUNT(*) FROM `proj.analytics.events` WHERE event_date >= DATE '2024-01-01'"
            },
        },
    })
    # Confirm positive on-demand scan cost estimate matching $6.25/TiB rate.
    self.assertFalse(cost_resp["result"]["isError"])
    cost_struct = cost_resp["result"]["structuredContent"]
    self.assertEqual(cost_struct["total_bytes_processed"], 1 * (1024**3))
    self.assertGreater(cost_struct["estimated_cost_usd"], 0.0)

    # 6. `argus_ground_literals` grounds fuzzy entity spans from DDL + catalog.
    ground_resp = mw.handle_jsonrpc({
        "jsonrpc": "2.0",
        "id": 6,
        "method": "tools/call",
        "params": {
            "name": "argus_ground_literals",
            "arguments": {
                "question": "Count Free Reduced meal schools in Alamedaa",
                "ddl_prompt": _SAMPLE_BQ_DDL,
                "top_k": 3,
            },
        },
    })
    # Verify misspelled entity and unslashed phrase resolve to exact DDL cells.
    self.assertFalse(ground_resp["result"]["isError"])
    matched_vals = [
        m["matched_value"]
        for m in ground_resp["result"]["structuredContent"]["matches"]
    ]
    self.assertIn("Free/Reduced", matched_vals)
    self.assertIn("Alameda", matched_vals)

  def test_mcp_jsonrpc_fails_closed_on_malformed_requests_and_unknown_tools(
      self,
  ) -> None:
    """Enforces JSON-RPC 2.0 error codes `-32600`, `-32601`, and `-32602`."""
    mw = ArgusMCPGuardrailMiddleware()

    # `-32600` Invalid Request: non-dict, bad version, bool/list id, no method.
    invalid_envelopes: tuple[object, ...] = (
        "not-an-object",
        {"jsonrpc": "1.0", "id": 1, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": True, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": [1], "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 2},
    )
    for bad in invalid_envelopes:
      resp = mw.handle_jsonrpc(bad)
      self.assertEqual(resp["error"]["code"], -32600)

    # `-32601` Method Not Found for unknown RPC method or unknown MCP tool name.
    unknown_method = mw.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": 10, "method": "tools/delete"}
    )
    self.assertEqual(unknown_method["error"]["code"], -32601)

    unknown_tool = mw.handle_jsonrpc({
        "jsonrpc": "2.0",
        "id": 11,
        "method": "tools/call",
        "params": {"name": "nonexistent_tool", "arguments": {}},
    })
    self.assertEqual(unknown_tool["error"]["code"], -32601)

    # `-32602` Invalid Params for non-object params, missing args, or bad types.
    bad_param_payloads = (
        {"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": "bad"},
        {"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {"name": "argus_verify_sql", "arguments": {}},
        },
        {
            "jsonrpc": "2.0",
            "id": 15,
            "method": "tools/call",
            "params": {"name": "argus_verify_sql", "arguments": {"sql": 123}},
        },
    )
    for payload in bad_param_payloads:
      resp = mw.handle_jsonrpc(payload)
      self.assertEqual(resp["error"]["code"], -32602)

    # Direct `call_tool` on dry-run without DryRunPort fails closed (`is_error`).
    no_port_res = mw.call_tool(
        MCPToolCallRequest(
            request_id=99,
            tool_name="argus_dry_run_cost_check",
            arguments={"sql": "SELECT 1"},
        )
    )
    self.assertTrue(no_port_res.is_error)
    self.assertIn("DryRunPort", no_port_res.error_message)


class ParetoAnalyzerTest(unittest.TestCase):
  """Tests 4D System-of-Action Pareto sorting, cost math, coupling, and LaTeX."""

  def test_query_cost_usd_per_1k_and_context_cache_discount(self) -> None:
    """Verifies exact Vertex Gemini + BigQuery `$6.25/TiB` cost formula math."""
    # 10k prompt ($1.50/1k), 500 completion ($0.30/1k), 1.024 GiB ($6.25/1k).
    uncached = compute_query_cost_usd_per_1k(
        mean_prompt_tokens=10_000,
        mean_completion_tokens=500,
        mean_bytes_scanned_gb=1.024,
    )
    self.assertAlmostEqual(uncached, 8.05, places=6)

    # 75% Vertex Context Cache discount cuts prompt cost from $1.50 to $0.375.
    cached = compute_cost_breakdown_usd_per_1k(
        mean_prompt_tokens=10_000,
        mean_completion_tokens=500,
        mean_bytes_scanned_gb=1.024,
        cache_discount_ratio=0.75,
    )
    self.assertAlmostEqual(cached["prompt_usd"], 0.375, places=6)
    self.assertAlmostEqual(cached["completion_usd"], 0.30, places=6)
    self.assertAlmostEqual(cached["bigquery_scan_usd"], 6.25, places=6)
    self.assertAlmostEqual(cached["total_usd"], 6.925, places=6)

    # Invalid negative counts, NaN, and out-of-range discounts must raise.
    with self.assertRaises(ParetoAnalysisError):
      compute_query_cost_usd_per_1k(-1, 100, 1.0)
    with self.assertRaises(ParetoAnalysisError):
      compute_query_cost_usd_per_1k(100, 100, 1.0, cache_discount_ratio=1.2)
    with self.assertRaises(ParetoAnalysisError):
      compute_query_cost_usd_per_1k(math.nan, 100, 1.0)

  def test_identify_4d_pareto_frontier_and_dominance(self) -> None:
    """Marks non-dominated 4D trade-offs True and strictly dominated rows False."""
    points = (
        # Fast baseline (Pareto optimal: strictly lowest latency).
        SystemParetoPoint("B0_Fast", 65.0, 60.0, 70.0, 18.0, 1200.0, 1500.0, 5.0, 32.0),
        # Strictly dominated by Argus_MCP on ALL 4 objectives!
        SystemParetoPoint("B2_Dominated", 70.0, 65.0, 75.0, 14.0, 5500.0, 8000.0, 12.0, 80.0),
        # High-accuracy, partition-pruned Argus-MCP (Pareto optimal: max EX, min GB).
        SystemParetoPoint("Argus_MCP", 78.0, 73.0, 82.5, 6.0, 4200.0, 6200.0, 2.0, 18.5),
        # Expensive slow baseline dominated by Argus_MCP across all 4 axes.
        SystemParetoPoint("B4_Heavy", 74.0, 69.0, 78.5, 9.0, 9000.0, 14000.0, 6.0, 45.0),
    )
    ranked = identify_pareto_frontier(points)
    by_name = {pt.system_name: pt for pt in ranked}

    # Confirm exact non-dominated frontier vs strictly dominated baselines.
    self.assertTrue(by_name["B0_Fast"].is_pareto_optimal)
    self.assertTrue(by_name["Argus_MCP"].is_pareto_optimal)
    self.assertFalse(by_name["B2_Dominated"].is_pareto_optimal)
    self.assertFalse(by_name["B4_Heavy"].is_pareto_optimal)

    # Verify dominance explainer attributes both inferior arms to Argus_MCP.
    dominators = find_dominating_systems(points)
    self.assertEqual(dominators["B2_Dominated"], ("Argus_MCP",))
    self.assertEqual(dominators["B4_Heavy"], ("Argus_MCP",))
    self.assertNotIn("Argus_MCP", dominators)

    # Identical 4D ties neither dominate each other, so both remain optimal.
    tie_a = SystemParetoPoint("Tie_A", 75.0, 70.0, 80.0, 8.0, 3000.0, 4000.0, 2.0, 15.0)
    tie_b = SystemParetoPoint("Tie_B", 75.0, 70.0, 80.0, 8.0, 3000.0, 4000.0, 2.0, 15.0)
    tie_res = identify_pareto_frontier((tie_a, tie_b))
    self.assertTrue(all(pt.is_pareto_optimal for pt in tie_res))

    # Empty sequence returns empty tuple cleanly.
    self.assertEqual(identify_pareto_frontier(()), ())

  def test_latency_bytes_spearman_coupling_and_latex_table_rendering(
      self,
  ) -> None:
    """Verifies Spearman coupling delegation and booktabs LaTeX rendering."""
    # Perfect monotonic latency-vs-bytes coupling yields Spearman rho = +1.0.
    rho_pos = compute_latency_bytes_coupling(
        [100.0, 250.0, 900.0, 4000.0],
        [0.5, 2.0, 8.0, 32.0],
    )
    self.assertEqual(rho_pos, 1.0)

    # Constant bytes scanned has zero variance, returning 0.0 cleanly.
    self.assertEqual(compute_latency_bytes_coupling([100.0, 200.0], [1.0, 1.0]), 0.0)

    # Mismatched input sequence lengths raise ParetoAnalysisError.
    with self.assertRaises(ParetoAnalysisError):
      compute_latency_bytes_coupling([100.0, 200.0], [1.0])

    # Render booktabs table from unannotated points (auto-computes frontier).
    raw_points = (
        SystemParetoPoint("GCP_CA_Base", 68.0, 63.0, 72.6, 15.0, 6000.0, 5000.0, 14.0, 88.0),
        SystemParetoPoint("Argus_MCP", 79.5, 75.0, 83.4, 5.2, 4100.0, 5800.0, 1.8, 12.4),
    )
    latex = render_bigquery_pareto_latex_table(
        raw_points,
        caption="4D BigQuery System-of-Action Pareto Frontier.",
        label="tab:pareto_cost_frontier",
    )
    # Confirm publication booktabs structure, escaping, and Pareto markers.
    self.assertIn(r"\begin{table*}[t]", latex)
    self.assertIn(r"\toprule", latex)
    self.assertIn(r"\bottomrule", latex)
    self.assertIn(r"\label{tab:pareto_cost_frontier}", latex)
    self.assertIn(r"Argus\_MCP", latex)
    self.assertIn(r"GCP\_CA\_Base", latex)
    self.assertIn(r"$\checkmark$", latex)
    self.assertIn(" & -- \\\\", latex)


if __name__ == "__main__":
  unittest.main()
