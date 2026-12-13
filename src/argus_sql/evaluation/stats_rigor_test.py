"""Unit tests for Step 0 scientific rigor telemetry and statistical tests.

Verifies exact Wilson 95% CIs, Holm-Bonferroni FWER adjustment, paired Wilcoxon
signed-rank tests (exact DP and tie-corrected normal), Spearman correlation,
uncached latency replay across SHA-256 cache hits, `B0+_EnrichedMDDL_Think`
reasoning-budget isolation, Oracle-Escape / Silent Failure Rate (SFR) tracking,
Clean-Dev rigor LaTeX export, and v1/v2 feedback bundle SHA-256 compatibility.
"""

from collections.abc import Sequence
import json
import pathlib
import sqlite3
import tempfile
import time
import unittest
from unittest import mock

from argus_sql.adapters.types import LLMCompletionRequest
from argus_sql.adapters.types import LLMCompletionResponse
from argus_sql.adapters.vertex_gemini_client import VertexGeminiBatchClient
from argus_sql.contracts.types import ColumnSchema
from argus_sql.contracts.types import DatabaseSchema
from argus_sql.contracts.types import NLQueryTask
from argus_sql.contracts.types import QueryDifficulty
from argus_sql.contracts.types import TableSchema
from argus_sql.evaluation.bird_metrics import adjust_p_values_holm_bonferroni
from argus_sql.evaluation.bird_metrics import compute_spearman_rank_correlation
from argus_sql.evaluation.bird_metrics import compute_wilcoxon_signed_rank_p_value
from argus_sql.evaluation.bird_metrics import compute_wilson_ci_95
from argus_sql.evaluation.bird_metrics import evaluate_prediction
from argus_sql.evaluation.bird_metrics import summarize_system_records
from argus_sql.evaluation.exceptions import EvaluationError
from argus_sql.evaluation.feedback_bundle import FEEDBACK_SCHEMA_VERSION
from argus_sql.evaluation.feedback_bundle import FEEDBACK_SCHEMA_VERSION_V1
from argus_sql.evaluation.feedback_bundle import build_feedback_bundle
from argus_sql.evaluation.feedback_bundle import compute_bundle_sha256
from argus_sql.evaluation.feedback_bundle import parse_and_verify_feedback_bundle
from argus_sql.evaluation.feedback_bundle import serialize_feedback_bundle
from argus_sql.evaluation.feedback_triage import render_feedback_triage_markdown
from argus_sql.evaluation.latex_exporter import render_clean_rigor_latex_table
from argus_sql.evaluation.live_checkpoint import LiveRunCheckpointer
from argus_sql.evaluation.types import BenchmarkSuiteReport
from argus_sql.evaluation.types import TaskEvalRecord
from argus_sql.pipelines.argus_pipeline import ArgusSQLPipeline
from argus_sql.pipelines.baseline_pipelines import EnrichedMDDLPipeline
from argus_sql.pipelines.baseline_pipelines import EnrichedMDDLThinkPipeline
from argus_sql.pipelines.baseline_pipelines import LLMJudgePipeline
from argus_sql.pipelines.baseline_pipelines import ValueMajorityVotePipeline
from argus_sql.pipelines.types import ArgusAblationConfig
from argus_sql.sandbox.sqlite_sandbox import SQLiteReadOnlySandbox
from argus_sql.sandbox.types import SandboxPolicy


class _TruncatedRatioStubLLM:
  """Stub LLM emitting integer-truncated SQLite division on all K candidates."""

  def __init__(self, simulated_latency_ms: float = 250.0) -> None:
    """Initializes stub with deterministic uncached latency reporting."""
    # Emit realistic uncached latency independent of fast in-memory execution.
    self._simulated_latency_ms = simulated_latency_ms

  def batch_complete(
      self,
      requests: Sequence[LLMCompletionRequest],
  ) -> tuple[LLMCompletionResponse, ...]:
    """Returns uncast integer division SQL across all candidates (0/K oracle).

    Args:
      requests: Sequence of LLMCompletionRequest items.

    Returns:
      Tuple of LLMCompletionResponse objects omitting SQLite REAL casts.
    """
    # Every candidate omits `CAST(... AS REAL)`, causing SQLite truncation to 0.
    bad_sql = "SELECT SUM(free_meals) / SUM(enrollment) FROM frpm"
    # Tag every response with deterministic uncached latency for timing checks.
    return tuple(
        LLMCompletionResponse(
            request_id=req.request_id,
            sql_text=bad_sql,
            raw_text=f"```sql\n{bad_sql}\n```",
            prompt_tokens=120,
            completion_tokens=20,
            from_cache=False,
            uncached_latency_ms=self._simulated_latency_ms,
        )
        for req in requests
    )


class StatsRigorAndStep0Test(unittest.TestCase):
  """Tests Step 0 statistical rigor, latency attribution, and control arms."""

  def test_wilson_ci_95_and_validation(self) -> None:
    """Wilson score CI stays bounded inside `[0, 100]` and rejects invalid inputs."""
    # Exact boundary cases (0/N, N/N, 50/100, and 364/498 Clean BIRD slice).
    low_zero, high_zero = compute_wilson_ci_95(0, 100)
    self.assertEqual(low_zero, 0.0)
    self.assertGreater(high_zero, 3.0)
    self.assertLess(high_zero, 4.0)

    low_full, high_full = compute_wilson_ci_95(100, 100)
    self.assertGreater(low_full, 96.0)
    self.assertEqual(high_full, 100.0)

    # Verify N=498 benchmark slice (`364/498 = 73.09%`) yields tight ~+-3.9% CI.
    low_498, high_498 = compute_wilson_ci_95(364, 498)
    self.assertAlmostEqual(low_498, 69.03, delta=0.15)
    self.assertAlmostEqual(high_498, 76.80, delta=0.15)

    # Empty slice returns `(0.0, 0.0)`; impossible counts raise EvaluationError.
    self.assertEqual(compute_wilson_ci_95(0, 0), (0.0, 0.0))
    with self.assertRaises(EvaluationError):
      compute_wilson_ci_95(5, 3)

  def test_holm_bonferroni_step_down_monotonicity(self) -> None:
    """Holm-Bonferroni preserves input order and enforces step-down monotonicity."""
    # Canonical 4-test example: raw [0.01, 0.04, 0.03, 0.005] ->
    # sorted [0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04->max 0.06].
    adj = adjust_p_values_holm_bonferroni([0.01, 0.04, 0.03, 0.005])
    self.assertEqual(adj, (0.03, 0.06, 0.06, 0.02))
    self.assertEqual(adjust_p_values_holm_bonferroni(()), ())
    # Reject out-of-range p-values deterministically.
    with self.assertRaises(EvaluationError):
      adjust_p_values_holm_bonferroni([0.05, 1.2])

  def test_wilcoxon_signed_rank_exact_and_large_sample_and_spearman(self) -> None:
    """Wilcoxon handles exact small-n DP, large-n normal approx, and Spearman."""
    # Exact small sample (n=10 all positive differences): 2 / 2^10 = 0.001953125.
    base_small = [100.0 + i for i in range(10)]
    cand_small = [50.0 + i for i in range(10)]
    p_exact = compute_wilcoxon_signed_rank_p_value(base_small, cand_small)
    self.assertAlmostEqual(p_exact, 2.0 / 1024.0, places=9)

    # Large sample (n=30 strictly lower latencies) triggers normal approx (<1e-5).
    base_big = [200.0 + float(i) for i in range(30)]
    cand_big = [100.0 + float(i) for i in range(30)]
    p_big = compute_wilcoxon_signed_rank_p_value(base_big, cand_big)
    self.assertLess(p_big, 1e-5)

    # Identical paired vectors produce p = 1.0; mismatched lengths raise.
    self.assertEqual(compute_wilcoxon_signed_rank_p_value(base_small, base_small), 1.0)
    with self.assertRaises(EvaluationError):
      compute_wilcoxon_signed_rank_p_value([1.0], [1.0, 2.0])

    # Spearman correlation verifies monotonic +1.0, -1.0, and constant 0.0.
    self.assertEqual(compute_spearman_rank_correlation([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
    self.assertEqual(compute_spearman_rank_correlation([1, 2, 3, 4], [40, 30, 20, 10]), -1.0)
    self.assertEqual(compute_spearman_rank_correlation([5, 5, 5], [1, 2, 3]), 0.0)

  def test_vertex_uncached_latency_replay_and_b0_think_control_isolation(
      self,
  ) -> None:
    """SHA-256 cache replays uncached latency; B0+_Think uses thinkingBudget=2048."""
    # Instantiate Vertex client with injectable OAuth supplier (zero network).
    client = VertexGeminiBatchClient(
        project_id="demo-eval-project-01",
        model_name="gemini-3.7-flash",
        location="global",
        token_supplier=lambda: ("mock-token", 3600.0),
    )
    recorded_budgets: list[int] = []

    def _mock_post(payload_bytes: bytes, bearer_token: str) -> dict[str, object]:
      """Simulates a 25ms Vertex HTTPS response and records `thinkingBudget`."""
      del bearer_token
      body = json.loads(payload_bytes.decode("utf-8"))
      tb = int(body["generationConfig"]["thinkingConfig"]["thinkingBudget"])
      recorded_budgets.append(tb)
      time.sleep(0.025)
      return {
          "candidates": [{
              "content": {
                  "parts": [{"text": "```sql\nSELECT COUNT(*) FROM items\n```"}]
              }
          }],
          "usageMetadata": {
              "promptTokenCount": 90,
              "candidatesTokenCount": 12,
              "thoughtsTokenCount": 40 if tb > 0 else 0,
          },
      }

    with tempfile.TemporaryDirectory() as tmp:
      # Materialize a tiny read-only SQLite table for live baseline execution.
      root = pathlib.Path(tmp)
      db_file = root / "mini.sqlite"
      conn = sqlite3.connect(db_file)
      try:
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, qty INTEGER)")
        conn.executemany("INSERT INTO items VALUES (?, ?)", [(1, 10), (2, 20)])
        conn.commit()
      finally:
        conn.close()

      # Construct typed schema with offline domain range bounds for B0+ M-DDL.
      schema = DatabaseSchema(
          db_id="mini",
          tables=(
              TableSchema(
                  "items",
                  (
                      ColumnSchema("id", "INTEGER", is_primary_key=True),
                      ColumnSchema("qty", "INTEGER", value_range=("10", "20")),
                  ),
              ),
          ),
      )
      # Build simple Clean task shared across B0+, B0+_Think, B3, and B4.
      task = NLQueryTask(
          question_id="q-think",
          db_id="mini",
          question="How many items are there?",
          gold_sql="SELECT COUNT(*) FROM items",
          difficulty=QueryDifficulty.SIMPLE,
      )
      sandbox = SQLiteReadOnlySandbox(SandboxPolicy(allowed_db_root=root))

      # Run B0+ (Think=0) vs B0+_Think (Think=2048), then B3 followed by B4.
      b0_plus = EnrichedMDDLPipeline(client, sandbox)
      b0_think = EnrichedMDDLThinkPipeline(client, sandbox)
      b3_vote = ValueMajorityVotePipeline(client, sandbox)
      b4_judge = LLMJudgePipeline(client, sandbox)

      with mock.patch.object(client, "_post_generate_once", side_effect=_mock_post):
        p_b0p = b0_plus.predict(task, schema, db_file)
        p_b0t = b0_think.predict(task, schema, db_file)
        # Re-running B0+ hits SHA-256 cache yet preserves >= 20ms uncached time!
        p_b0p_cached = b0_plus.predict(task, schema, db_file)
        # Running B4 right after B3 hits cache on all K=3 prompts yet keeps full latency!
        p_b3 = b3_vote.predict(task, schema, db_file)
        p_b4 = b4_judge.predict(task, schema, db_file)

      # Verify B0+ sent thinkingBudget=0 and B0+_Think sent thinkingBudget=2048.
      self.assertEqual(recorded_budgets[:2], [0, 2048])
      self.assertEqual(p_b0p.cache_hit_count, 0)
      self.assertEqual(p_b0t.cache_hit_count, 0)
      self.assertEqual(p_b0p_cached.cache_hit_count, 1)
      # Cached replay wall clock is near-zero, while uncached latency stays >= 20ms!
      self.assertLess(p_b0p_cached.latency_ms, p_b0p_cached.uncached_llm_latency_ms)
      self.assertGreaterEqual(p_b0p_cached.uncached_llm_latency_ms, 20.0)
      # B4 reused B3's K=3 cache (3 hits) yet preserved standalone uncached time!
      self.assertEqual(p_b4.cache_hit_count, 3)
      self.assertGreaterEqual(p_b4.uncached_llm_latency_ms, 20.0)
      self.assertAlmostEqual(
          p_b4.uncached_llm_latency_ms, p_b3.uncached_llm_latency_ms, delta=1.0
      )

  def test_oracle_escape_sfr_checkpoint_rigor_latex_and_v1_v2_bundles(
      self,
  ) -> None:
    """Zero-token algebraic repair records Oracle-Escape; v1/v2 bundles verify."""
    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      db_file = root / "ratio.sqlite"
      conn = sqlite3.connect(db_file)
      try:
        conn.execute(
            "CREATE TABLE frpm (id INTEGER PRIMARY KEY, free_meals INTEGER, "
            "enrollment INTEGER)"
        )
        # Ratio `(150 + 250) / (500 + 500) = 0.4` truncates to `0` if uncast!
        conn.executemany(
            "INSERT INTO frpm VALUES (?, ?, ?)", [(1, 150, 500), (2, 250, 500)]
        )
        conn.commit()
      finally:
        conn.close()

      schema = DatabaseSchema(
          db_id="ratio",
          tables=(
              TableSchema(
                  "frpm",
                  (
                      ColumnSchema("id", "INTEGER", is_primary_key=True),
                      ColumnSchema("free_meals", "INTEGER"),
                      ColumnSchema("enrollment", "INTEGER"),
                  ),
              ),
          ),
      )
      task = NLQueryTask(
          question_id="q-ratio",
          db_id="ratio",
          question="What is the overall free meal rate?",
          evidence="rate = free_meals / enrollment",
          difficulty=QueryDifficulty.CHALLENGING,
          gold_sql="SELECT CAST(SUM(free_meals) AS REAL) / SUM(enrollment) FROM frpm",
      )
      sandbox = SQLiteReadOnlySandbox(SandboxPolicy(allowed_db_root=root))
      stub = _TruncatedRatioStubLLM(simulated_latency_ms=250.0)

      # B3 selects truncated `0` (silent failure!), while Argus repairs at 0 tokens!
      b3_pred = ValueMajorityVotePipeline(stub, sandbox).predict(task, schema, db_file)
      argus_pred = ArgusSQLPipeline(
          stub, sandbox, ArgusAblationConfig(system_name="Argus-SQL")
      ).predict(task, schema, db_file)

      b3_rec = evaluate_prediction(task, b3_pred, db_file, sandbox)
      argus_rec = evaluate_prediction(task, argus_pred, db_file, sandbox)

      # B3 must fail silently (SFR=100%); Argus must achieve a zero-token Oracle-Escape!
      self.assertFalse(b3_rec.ex_correct)
      self.assertEqual(b3_rec.failure_category, "SILENT_SEMANTIC_OR_FORMULA_ERROR")
      self.assertFalse(b3_rec.raw_oracle_hit)
      self.assertFalse(b3_rec.oracle_escape)

      self.assertTrue(argus_rec.ex_correct)
      self.assertFalse(argus_rec.raw_oracle_hit)
      self.assertTrue(argus_rec.oracle_escape)
      self.assertTrue(argus_rec.zero_token_oracle_escape)
      self.assertFalse(argus_rec.llm_repair_invoked)
      self.assertAlmostEqual(argus_rec.uncached_llm_latency_ms, 250.0, delta=0.1)

      # Verify JSONL checkpointer round-trips all Step 0 fields intact.
      ckpt = LiveRunCheckpointer(root / "ckpt.jsonl")
      ckpt.record("BIRD-Dev Clean", "Argus-SQL", argus_rec)
      reloaded = LiveRunCheckpointer(root / "ckpt.jsonl").get(
          "BIRD-Dev Clean", "Argus-SQL", "q-ratio"
      )
      self.assertIsNotNone(reloaded)
      assert reloaded is not None
      self.assertTrue(reloaded.oracle_escape)
      self.assertTrue(reloaded.zero_token_oracle_escape)
      self.assertAlmostEqual(reloaded.uncached_llm_latency_ms, 250.0, delta=0.1)

      # Build Clean suite summaries and confirm SFR, Wilson CI, and LaTeX export.
      b3_sum = summarize_system_records("B3_ValueMajorityVote", (b3_rec,))
      argus_sum = summarize_system_records("Argus-SQL", (argus_rec,))
      self.assertEqual(b3_sum.silent_failure_rate_pct, 100.0)
      self.assertEqual(argus_sum.oracle_escape_count, 1)
      self.assertEqual(argus_sum.zero_token_escape_count, 1)
      self.assertGreaterEqual(argus_sum.median_uncached_latency_ms, 250.0)

      suite = BenchmarkSuiteReport(
          suite_name="BIRD-Dev Clean",
          summaries=(b3_sum, argus_sum),
          records_by_system=(
              ("B3_ValueMajorityVote", (b3_rec,)),
              ("Argus-SQL", (argus_rec,)),
          ),
      )
      rigor_tex = render_clean_rigor_latex_table(
          suite,
          caption="Clean Rigor Test",
          label="tab:clean_rigor_test",
          target_system="Argus-SQL",
      )
      # Assert Clean rigor LaTeX table renders SFR, Holm p-value, and ref row.
      self.assertIn(r"\textbf{SFR (\%)}", rigor_tex)
      self.assertIn(r"\textbf{Holm $p$}", rigor_tex)
      self.assertIn("ref.", rigor_tex)

      # Verify v2 feedback bundle round-trips and triage renders Holm + Wilcoxon.
      v2_bundle = build_feedback_bundle(
          suites=(suite,),
          provider="vertex",
          model_label="gemini-3.7-flash",
          split_name="mini_dev_sqlite.json",
          git_commit="abc123def456",
          created_utc="2026-11-23T00:00:00Z",
      )
      self.assertEqual(v2_bundle.schema_version, FEEDBACK_SCHEMA_VERSION)
      v2_parsed = parse_and_verify_feedback_bundle(
          serialize_feedback_bundle(v2_bundle)
      )
      # Confirm cryptographic integrity digest matches after JSON round-trip.
      self.assertEqual(v2_parsed.payload_sha256, v2_bundle.payload_sha256)
      triage_md = render_feedback_triage_markdown(v2_parsed, target_system="Argus-SQL")
      self.assertIn("Holm-Bonferroni $p$", triage_md)
      self.assertIn("Uncached Latency Wilcoxon $p$", triage_md)

      # Verify synthetic legacy `argus_feedback.v1` bundle still verifies SHA-256!
      v1_header = {
          "schema_version": FEEDBACK_SCHEMA_VERSION_V1,
          "created_utc": "2026-11-11T00:00:00Z",
          "provider": "vertex",
          "model_label": "gemini-3.7-flash",
          "split_name": "mini_dev_sqlite.json",
          "git_commit": "000000000000",
      }
      # Compute historical v1 SHA-256 over the restricted v1 schema allow-list.
      v1_sha = compute_bundle_sha256(v1_header, (suite,))
      v1_payload = {
          **v1_header,
          "suites": json.loads(serialize_feedback_bundle(v2_bundle))["suites"],
          "payload_sha256": v1_sha,
      }
      # Strip v2-only keys from serialized v1 payload to mimic pre-Step-0 files.
      for s_obj in v1_payload["suites"]:
        for summ in s_obj["summaries"]:
          for k in list(summ.keys()):
            if k not in {
                "system_name", "total_tasks", "ex_overall", "ex_simple",
                "ex_moderate", "ex_challenging", "r_ves_overall",
                "median_latency_ms", "p95_latency_ms", "mean_tokens",
                "failure_counts",
            }:
              del summ[k]
        for _, rec_list in s_obj["records_by_system"]:
          for rec_d in rec_list:
            for k in list(rec_d.keys()):
              if k not in {
                  "question_id", "db_id", "difficulty", "is_voice",
                  "ex_correct", "r_ves_score", "latency_ms", "total_tokens",
                  "failure_category", "predicted_sql", "error_summary",
                  "invariant_codes", "was_repaired", "selected_strategy",
              }:
                del rec_d[k]
      v1_verified = parse_and_verify_feedback_bundle(json.dumps(v1_payload))
      self.assertEqual(v1_verified.schema_version, FEEDBACK_SCHEMA_VERSION_V1)
      self.assertEqual(v1_verified.payload_sha256, v1_sha)
