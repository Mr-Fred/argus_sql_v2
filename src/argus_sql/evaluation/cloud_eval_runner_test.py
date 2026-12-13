"""Cross-package integration tests for Phase B CLI and Phase C 4-arm BigQuery.

Verifies end-to-end interoperability across `cloud_gcp`, `mcp`, `cloud_patterns`,
and `evaluation` without external network calls:
1. All 4 Google Cloud BigQuery arms (`BQ-Raw`, `GCP-CA-Base`, `GCP-CA-Catalog`,
   `GCP-CA + Argus-MCP`) execute hermetically through `BigQueryReadOnlySandbox`
   and `ArgusMCPGuardrailMiddleware`.
2. `GCP-CA + Argus-MCP` deterministically repairs unsafe division and missing
   partition predicates (`I13_UNPARTITIONED_FULL_SCAN`), cutting scanned bytes,
   eliminating silent failures, landing on the 4D Pareto frontier, and exporting
   publication-ready `booktabs` LaTeX.
3. `--include-cloud-patterns` CLI flag runs all 4 RQ3 arms cleanly offline.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import json
import pathlib
import sqlite3
import tempfile
import unittest
from unittest import mock

from argus_sql.adapters.deterministic_synthesizer import SchemaGuidedDiagnosticSynthesizer
from argus_sql.adapters.types import LLMCompletionRequest
from argus_sql.adapters.types import LLMCompletionResponse
from argus_sql.cloud_gcp.bigquery_sandbox import BigQueryReadOnlySandbox
from argus_sql.cloud_gcp.conversational_analytics_client import ConversationalAnalyticsClient
from argus_sql.cloud_gcp.types import BigQueryPolicy
from argus_sql.cloud_gcp.types import ConversationalAnalyticsConfig
from argus_sql.cloud_gcp.types import Spider2Task
from argus_sql.evaluation.cli import main as eval_cli_main
from argus_sql.evaluation.cloud_eval_runner import ARM_BQ_RAW
from argus_sql.evaluation.cloud_eval_runner import ARM_GCP_CA_ARGUS_MCP
from argus_sql.evaluation.cloud_eval_runner import ARM_GCP_CA_BASE
from argus_sql.evaluation.cloud_eval_runner import ARM_GCP_CA_CATALOG
from argus_sql.evaluation.cloud_eval_runner import evaluate_bigquery_4arm_suite
from argus_sql.mcp.types import PartitionGuardPolicy


class _RawBQStubLLM:
  """Stub `BatchLLMPort` emitting unguarded BigQuery SQL for `BQ-Raw` tests."""

  def batch_complete(
      self,
      requests: Sequence[LLMCompletionRequest],
  ) -> tuple[LLMCompletionResponse, ...]:
    """Emits raw unguarded BigQuery queries missing partition filters.

    Args:
      requests: Batch of `BQ-Raw` completion requests.

    Returns:
      Tuple of deterministic `LLMCompletionResponse` objects.
    """
    # Return unpartitioned bare division SQL triggering both zero-div & I13 risks.
    raw_sql = "SELECT SUM(clicks) / SUM(impressions) AS ctr FROM analytics.events"
    return tuple(
        LLMCompletionResponse(
            request_id=req.request_id,
            sql_text=raw_sql,
            raw_text=f"```sql\n{raw_sql}\n```",
            prompt_tokens=200,
            completion_tokens=40,
            from_cache=False,
            uncached_latency_ms=420.0,
        )
        for req in requests
    )


class CloudEvalRunnerIntegrationTest(unittest.TestCase):
  """End-to-end integration tests uniting Phase B, Phase C, MCP, and stats."""

  def test_four_arm_bigquery_evaluation_repairs_i13_and_ranks_pareto(
      self,
  ) -> None:
    """`GCP-CA + Argus-MCP` fixes silent division + I13 scan and wins Pareto."""
    # Simulate BigQuery dry-run + live REST responses purely in memory.
    # Unpartitioned queries scan 8 GiB; partition-guarded queries scan 0.5 GiB.
    gib = 1024**3
    big_scan_bytes = 8 * gib
    pruned_scan_bytes = int(0.5 * gib)

    # Track last live SQL per mock job ID so `queries/{jobId}` GET returns rows.
    last_job_sql: dict[str, tuple[str, int]] = {}

    def _mock_bq_post(
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, object],
    ) -> dict[str, object]:
      """Simulates BigQuery `jobs` dry-run and live execution endpoints."""
      del url, headers
      # Extract query configuration block to inspect SQL and dryRun flag.
      cfg = payload["configuration"]
      assert isinstance(cfg, dict)
      q_cfg = cfg["query"]
      assert isinstance(q_cfg, dict)
      sql = str(q_cfg["query"])
      is_dry = bool(cfg.get("dryRun", False))
      # Pruned scans filter explicitly on `event_date`; unguarded scans read 8 GiB.
      has_part = "event_date" in sql.lower()
      bytes_proc = pruned_scan_bytes if has_part else big_scan_bytes
      # Dry-run responses supply pre-execution byte estimates for I13 guarding.
      if is_dry:
        return {
            "statistics": {
                "query": {
                    "totalBytesProcessed": str(bytes_proc),
                    "cacheHit": False,
                    "statementType": "SELECT",
                    "referencedTables": [{
                        "projectId": "demo-eval-project-01",
                        "datasetId": "analytics",
                        "tableId": "events",
                    }],
                }
            }
        }
      # Assign monotonic synthetic job IDs so subsequent GET polling succeeds.
      job_id = f"job-mock-{len(last_job_sql) + 1:03d}"
      last_job_sql[job_id] = (sql, bytes_proc)
      return {
          "jobReference": {"jobId": job_id},
          "status": {"state": "DONE"},
          "statistics": {
              "query": {
                  "totalBytesProcessed": str(bytes_proc),
                  "totalBytesBilled": str(bytes_proc),
              }
          },
      }

    def _mock_bq_get(
        url: str,
        headers: Mapping[str, str],
    ) -> dict[str, object]:
      """Simulates BigQuery `queries/{jobId}` row retrieval endpoint."""
      del headers
      # Parse job ID suffix from REST path without hitting external networks.
      job_id = url.rstrip("/").split("/")[-1].split("?")[0]
      sql, bytes_proc = last_job_sql[job_id]
      # Live execution: `SAFE_DIVIDE` returns exact `0.25`; bare `/` returns wrong `0`.
      val = "0.25" if "safe_divide" in sql.lower() else "0"
      return {
          "jobComplete": True,
          "schema": {"fields": [{"name": "ctr", "type": "FLOAT64"}]},
          "rows": [{"f": [{"v": val}]}],
          "totalRows": "1",
          "totalBytesProcessed": str(bytes_proc),
      }

    def _mock_ca_post(
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, object],
    ) -> dict[str, object]:
      """Simulates Google Cloud Conversational Analytics Base vs Catalog modes."""
      del url, headers
      # Inspect inline system instruction to separate Base vs Catalog arms.
      inline = payload.get("inlineContext", {})
      assert isinstance(inline, dict)
      sys_instr = str(inline.get("systemInstruction", ""))
      # Base mode misses table filter & uses bare division; Catalog adds context
      # yet still emits bare division without partition predicate (repaired by MCP!).
      if sys_instr.strip():
        gen_sql = "SELECT SUM(clicks) / SUM(impressions) AS ctr FROM analytics.events"
      else:
        gen_sql = "SELECT COUNT(clicks) / COUNT(impressions) AS ctr FROM analytics.events"
      # Return realistic CA response payload including usage token accounting.
      return {
          "systemMessage": {
              "data": {"generatedSql": gen_sql},
              "text": {"parts": ["Computed click-through rate."]},
          },
          "usageMetadata": {"promptTokenCount": 320, "candidatesTokenCount": 45},
      }

    # Configure read-only BigQuery policy with 10 GiB ceiling & partitioned table.
    policy = BigQueryPolicy(
        project_id="demo-eval-project-01",
        location="US",
        max_bytes_billed=10 * gib,
        allowed_datasets=("analytics",),
        partitioned_tables=(("analytics.events", "event_date"),),
    )
    # Inject synthetic token supplier and HTTP handlers for hermetic testing.
    sandbox = BigQueryReadOnlySandbox(
        policy=policy,
        token_supplier=lambda: ("mock-bq-token", 3600.0),
        http_post_fn=_mock_bq_post,
        http_get_fn=_mock_bq_get,
    )
    # Build separate Base and Catalog Conversational Analytics clients.
    ca_base = ConversationalAnalyticsClient(
        config=ConversationalAnalyticsConfig(
            project_id="demo-eval-project-01",
            location="global",
            dataset_tables=("demo-eval-project-01.analytics.events",),
            mode="base",
        ),
        token_supplier=lambda: ("mock-ca-token", 3600.0),
        http_post_fn=_mock_ca_post,
    )
    # Catalog client enriches system instruction with verified CTR definition.
    ca_catalog = ConversationalAnalyticsClient(
        config=ConversationalAnalyticsConfig(
            project_id="demo-eval-project-01",
            location="global",
            dataset_tables=("demo-eval-project-01.analytics.events",),
            catalog_context="CTR = SAFE_DIVIDE(SUM(clicks), SUM(impressions)).",
            mode="catalog",
        ),
        token_supplier=lambda: ("mock-ca-token", 3600.0),
        http_post_fn=_mock_ca_post,
    )

    # Construct two paired BigQuery ratio tasks testing SAFE_DIVIDE & I13 guards.
    tasks = (
        Spider2Task(
            instance_id="bq-001",
            db_id="analytics",
            question="What is the click-through rate (CTR) ratio?",
            external_knowledge="rate = clicks / impressions",
            gold_sql=(
                "SELECT SAFE_DIVIDE(SUM(clicks), SUM(impressions)) AS ctr "
                "FROM analytics.events WHERE event_date >= DATE_SUB(CURRENT_DATE(), INTERVAL 30 DAY)"
            ),
        ),
        Spider2Task(
            instance_id="bq-002",
            db_id="analytics",
            question="Compute overall click rate over impressions.",
            external_knowledge="click rate = clicks / impressions",
            gold_sql=(
                "SELECT SAFE_DIVIDE(SUM(clicks), SUM(impressions)) AS ctr "
                "FROM analytics.events WHERE event_date >= DATE_SUB(CURRENT_DATE(), INTERVAL 30 DAY)"
            ),
        ),
    )
    # Register deterministic 30-day partition guard policy for `analytics.events`.
    guards_by_db = {
        "analytics": (
            PartitionGuardPolicy(
                table="analytics.events",
                partition_col="event_date",
                default_window_expr="DATE_SUB(CURRENT_DATE(), INTERVAL 30 DAY)",
            ),
        )
    }

    # Execute full 4-arm evaluation suite uniting cloud_gcp + mcp + stats_rigor.
    report = evaluate_bigquery_4arm_suite(
        suite_name="BigQuery 4-Arm Test",
        tasks=tasks,
        sandbox=sandbox,
        raw_llm=_RawBQStubLLM(),
        ca_base_client=ca_base,
        ca_catalog_client=ca_catalog,
        raw_ddl_by_db={"analytics": "CREATE TABLE analytics.events (clicks INT64, impressions INT64, event_date DATE);"},
        partition_guards_by_db=guards_by_db,
    )

    # Verify all 4 arms evaluated and `GCP-CA + Argus-MCP` wins EX, SFR, & bytes!
    by_name = {p.system_name: p for p in report.pareto_points}
    self.assertEqual(
        tuple(by_name.keys()),
        (ARM_BQ_RAW, ARM_GCP_CA_BASE, ARM_GCP_CA_CATALOG, ARM_GCP_CA_ARGUS_MCP),
    )
    # Raw and unguarded Catalog arms suffer 100% silent failure on division mismatch.
    self.assertEqual(by_name[ARM_BQ_RAW].ex_pct, 0.0)
    self.assertEqual(by_name[ARM_BQ_RAW].silent_failure_rate_pct, 100.0)
    self.assertEqual(by_name[ARM_GCP_CA_CATALOG].ex_pct, 0.0)
    # Argus-MCP arm achieves 100% EX, 0% SFR, and Pareto optimality.
    self.assertEqual(by_name[ARM_GCP_CA_ARGUS_MCP].ex_pct, 100.0)
    self.assertEqual(by_name[ARM_GCP_CA_ARGUS_MCP].silent_failure_rate_pct, 0.0)
    self.assertTrue(by_name[ARM_GCP_CA_ARGUS_MCP].is_pareto_optimal)
    # Partition guard cut each task from 8.0 GiB -> 0.5 GiB (15.0 GiB total saved).
    self.assertAlmostEqual(by_name[ARM_GCP_CA_ARGUS_MCP].mean_bytes_scanned_gb, 0.5, places=3)
    self.assertAlmostEqual(report.total_bytes_saved_gb, 15.0, places=2)
    # Confirm publication booktabs LaTeX table renders Pareto checkmarks cleanly.
    self.assertIn(r"\begin{table*}", report.latex_table)
    self.assertIn(r"\checkmark", report.latex_table)
    # Confirm paired Holm-Bonferroni significance covers all 3 baseline arms.
    self.assertEqual(len(report.significance_vs_argus), 3)

  def test_cli_include_cloud_patterns_runs_clean_only_hermetically(self) -> None:
    """`--include-cloud-patterns --clean-only` runs RQ3 arms & exports rigor TeX."""
    with tempfile.TemporaryDirectory() as tmp:
      # Stage isolated BIRD directory hierarchy inside an ephemeral temp root.
      root = pathlib.Path(tmp)
      bird_dir = root / "bird"
      db_dir = bird_dir / "dev_databases" / "demo"
      db_dir.mkdir(parents=True)
      sqlite_path = db_dir / "demo.sqlite"
      # Populate a minimal clean-room SQLite DB with two distinct questions for LOQO.
      conn = sqlite3.connect(sqlite_path)
      try:
        conn.execute("CREATE TABLE schools (id INTEGER PRIMARY KEY, county TEXT, score INTEGER)")
        conn.executemany(
            "INSERT INTO schools VALUES (?, ?, ?)",
            [(1, "Alameda", 95), (2, "Orange", 80)],
        )
        conn.commit()
      finally:
        # Always close SQLite handle deterministically before temp cleanup.
        conn.close()

      # Write official BIRD-formatted tables and 2-question JSON split.
      tables_payload = [{
          "db_id": "demo",
          "table_names_original": ["schools"],
          "column_names_original": [[-1, "*"], [0, "id"], [0, "county"], [0, "score"]],
          "column_types": ["text", "integer", "text", "integer"],
          "primary_keys": [1],
          "foreign_keys": [],
      }]
      # Provide 2 questions on the same DB so LOQO retrieval has 1 legal exemplar.
      questions_payload = [
          {
              "question_id": 1,
              "db_id": "demo",
              "question": "How many schools are in Alameda?",
              "evidence": "",
              "SQL": "SELECT COUNT(*) FROM schools WHERE county = 'Alameda'",
              "difficulty": "simple",
          },
          {
              "question_id": 2,
              "db_id": "demo",
              "question": "What is the maximum score of schools in Orange?",
              "evidence": "",
              "SQL": "SELECT MAX(score) FROM schools WHERE county = 'Orange'",
              "difficulty": "simple",
          },
      ]
      # Persist synthetic schema metadata and task definitions to disk.
      (bird_dir / "dev_tables.json").write_text(json.dumps(tables_payload), encoding="utf-8")
      (bird_dir / "dev.json").write_text(json.dumps(questions_payload), encoding="utf-8")

      # Patch live LLM factory with hermetic diagnostic synthesizer for offline CI.
      latex_dir = root / "tables"
      json_dir = root / "json"
      fb_dir = root / "fb"
      ckpt_dir = root / "ckpt"
      with mock.patch(
          "argus_sql.evaluation.cli.build_live_llm_client",
          return_value=SchemaGuidedDiagnosticSynthesizer(),
      ):
        # Invoke CLI entrypoint in clean-only cloud-pattern mode with single worker.
        rc = eval_cli_main([
            "--mode", "bird",
            "--bird-dir", str(bird_dir),
            "--clean-only",
            "--include-cloud-patterns",
            "--checkpoint-dir", str(ckpt_dir),
            "--latex-out-dir", str(latex_dir),
            "--json-out-dir", str(json_dir),
            "--feedback-out-dir", str(fb_dir),
            "--task-concurrency", "1",
        ])

      # Confirm exit code 0 and presence of all 4 RQ3 arms in rigor LaTeX table.
      self.assertEqual(rc, 0)
      rigor_tex = (latex_dir / "bird_clean_rigor.tex").read_text(encoding="utf-8")
      # Verify LaTeX underscores are properly escaped across all three cloud patterns.
      self.assertIn(r"P\_Snowflake\_SemanticYAML", rigor_tex)
      self.assertIn(r"P\_Databricks\_GrainViews", rigor_tex)
      self.assertIn(r"P\_Google\_KnowledgeCatalog", rigor_tex)
      self.assertIn("Synthesized Argus-SQL", rigor_tex)
