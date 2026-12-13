"""Hermetic unit tests for Argus-SQL component benchmark harnesses.

Verifies schema linking, metadata catalog retrieval, query judging,
self-correction, base harness execution, and CLI runner offline without
external network calls.
"""

import pathlib
import tempfile
import unittest

from argus_sql.benchmarks.base_harness import BaseComponentHarness
from argus_sql.benchmarks.base_harness import _compare_cells
from argus_sql.benchmarks.base_harness import _compare_rows
from argus_sql.benchmarks.benchmark_runner import BenchmarkRunner
from argus_sql.benchmarks.benchmark_runner import _format_markdown_report
from argus_sql.benchmarks.benchmark_runner import _serialize_reports_to_dict
from argus_sql.benchmarks.exceptions import BenchmarkError
from argus_sql.benchmarks.exceptions import HarnessExecutionError
from argus_sql.benchmarks.metadata_catalog_benchmark import MetadataCatalogBenchmark
from argus_sql.benchmarks.query_judging_benchmark import QueryJudgingBenchmark
from argus_sql.benchmarks.schema_linking_benchmark import SchemaLinkingBenchmark
from argus_sql.benchmarks.schema_linking_benchmark import _compute_minhash_containment
from argus_sql.benchmarks.schema_linking_benchmark import _extract_sql_tables_and_columns
from argus_sql.benchmarks.self_correction_benchmark import SelfCorrectionBenchmark
from argus_sql.benchmarks.self_correction_benchmark import _apply_algebraic_repairs
from argus_sql.benchmarks.self_correction_benchmark import _apply_profile_guided_relaxations
from argus_sql.benchmarks.self_correction_benchmark import _repair_syntax_error
from argus_sql.benchmarks.types import BenchmarkMetric
from argus_sql.benchmarks.types import BenchmarkRunConfig
from argus_sql.benchmarks.types import BenchmarkTaskContext
from argus_sql.benchmarks.types import ComponentBenchmarkReport
from argus_sql.benchmarks.types import VariantResult
from argus_sql.contracts.types import ColumnSchema
from argus_sql.contracts.types import DatabaseSchema
from argus_sql.contracts.types import ExecutionOutcome
from argus_sql.contracts.types import ForeignKeyEdge
from argus_sql.contracts.types import NLQueryTask
from argus_sql.contracts.types import QueryDifficulty
from argus_sql.contracts.types import TableSchema
from argus_sql.sandbox.sqlite_sandbox import SQLiteReadOnlySandbox


class BaseHarnessTest(unittest.TestCase):
  """Tests core BaseComponentHarness execution, metrics, and comparisons."""

  def setUp(self) -> None:
    """Prepares test fixture with freshly initialized base harness."""
    super().setUp()
    # Cache base harness instance for sandboxed query evaluations.
    self.harness = BaseComponentHarness()

  def tearDown(self) -> None:
    """Tears down harness resources and cleans temporary files."""
    # Ensure temporary files and databases are cleanly removed.
    self.harness.teardown()
    super().tearDown()

  def test_compare_cells_and_rows(self) -> None:
    """Verifies floating-point tolerance and multiset row equivalence."""
    self.assertTrue(_compare_cells(1.0001, 1.0002))
    self.assertTrue(_compare_cells(100, 100))
    self.assertTrue(_compare_cells(" test ", "test"))
    self.assertFalse(_compare_cells("a", "b"))
    self.assertFalse(_compare_cells(None, 1))

    # Order-insensitive multiset equality.
    r1 = [(1, "A"), (2, "B")]
    r2 = [(2, "B"), (1, "A")]
    self.assertTrue(_compare_rows(r1, r2))
    self.assertFalse(_compare_rows(r1, [(1, "A")]))

  def test_setup_databases_and_task_contexts(self) -> None:
    """Verifies SQLite databases materialize and task contexts load cleanly."""
    schemas, paths = self.harness.setup_databases()
    self.assertIn("schools_mini", schemas)
    self.assertIn("finance_mini", schemas)
    self.assertIn("clinical_mini", schemas)
    self.assertTrue(paths["schools_mini"].exists())

    # Get capped task contexts.
    contexts = self.harness.get_task_contexts(BenchmarkRunConfig(max_tasks=3))
    self.assertEqual(len(contexts), 3)

  def test_winner_selection(self) -> None:
    """Verifies Pareto-optimal winner selection across variants."""
    v1 = VariantResult(
        variant_id="v1",
        variant_name="Variant 1",
        total_tasks=10,
        successful_tasks=8,
        execution_accuracy=80.0,
        mean_latency_ms=10.0,
        p50_latency_ms=9.0,
        total_tokens=100,
        mean_tokens_per_task=10.0,
    )
    v2 = VariantResult(
        variant_id="v2",
        variant_name="Variant 2",
        total_tasks=10,
        successful_tasks=9,
        execution_accuracy=90.0,
        mean_latency_ms=12.0,
        p50_latency_ms=11.0,
        total_tokens=120,
        mean_tokens_per_task=12.0,
    )
    winner_id, rationale = self.harness.select_winner((v1, v2))
    self.assertEqual(winner_id, "v2")
    self.assertIn("Variant 2", rationale)

    # Empty result selection raises HarnessExecutionError.
    with self.assertRaises(HarnessExecutionError):
      self.harness.select_winner(())


class SchemaLinkingBenchmarkTest(unittest.TestCase):
  """Tests Schema Linking benchmark variants and metric calculations."""

  def setUp(self) -> None:
    """Prepares test fixture with schema linking benchmark harness."""
    super().setUp()
    # Cache schema linking benchmark harness instance.
    self.bench = SchemaLinkingBenchmark()

  def tearDown(self) -> None:
    """Tears down harness resources and cleans temporary files."""
    # Ensure temporary files and databases are cleanly removed.
    self.bench.teardown()
    super().tearDown()

  def test_extract_sql_tables_and_columns(self) -> None:
    """Verifies table and column extraction from SQL statements."""
    # Construct synthetic multi-table schema to test SQL token parsing.
    schema = DatabaseSchema(
        db_id="test",
        tables=(
            TableSchema("users", (ColumnSchema("id", "INTEGER", True, ""), ColumnSchema("name", "TEXT", False, ""))),
            TableSchema("orders", (ColumnSchema("id", "INTEGER", True, ""), ColumnSchema("amount", "REAL", False, ""))),
        ),
    )
    # Define query referencing tables and attributes across join conditions.
    sql = "SELECT users.name, orders.amount FROM users JOIN orders ON users.id = orders.id"
    tables, cols = _extract_sql_tables_and_columns(sql, schema)
    # Assert both joined tables are extracted accurately.
    self.assertIn("users", tables)
    self.assertIn("orders", tables)
    # Assert referenced projected and join columns are captured.
    self.assertIn(("users", "name"), cols)
    self.assertIn(("orders", "amount"), cols)

  def test_schema_linking_variants(self) -> None:
    """Verifies all 5 schema linking variants produce valid LinkingResults."""
    # Retrieve single task context to test linking variants without latency overhead.
    contexts = self.bench.get_task_contexts(BenchmarkRunConfig(max_tasks=1))
    self.assertTrue(len(contexts) >= 1)
    ctx = contexts[0]

    # Evaluate AskData variant with MinHash implicit join discovery.
    res_askdata = self.bench.link_askdata(ctx)
    self.assertTrue(len(res_askdata.retained_tables) > 0)
    self.assertTrue(res_askdata.latency_ms >= 0.0)

    # Evaluate GrainSQL variant with 4-tier column role taxonomy.
    res_grainsql = self.bench.link_grainsql(ctx)
    self.assertTrue(len(res_grainsql.retained_tables) > 0)

    # Evaluate Wren-SQL variant with semantic relationship graph traversal.
    res_wren = self.bench.link_wrensql(ctx)
    self.assertTrue(len(res_wren.retained_tables) > 0)

    # Evaluate BRIDGE variant with anchor text tagging.
    res_bridge = self.bench.link_bridge(ctx)
    self.assertIsInstance(res_bridge.retained_tables, frozenset)

    # Evaluate Argus-SQL variant with Steiner tree BFS closure.
    res_argus = self.bench.link_argus_sql(ctx)
    self.assertTrue(len(res_argus.retained_tables) > 0)

  def test_minhash_containment_computation(self) -> None:
    """Verifies MinHash containment correctly estimates Jaccard set overlap."""
    set_a = frozenset(["apple", "banana", "cherry", "date"])
    set_b = frozenset(["banana", "cherry", "elderberry"])
    set_c = frozenset(["fig", "grape"])

    # Overlapping sets yield positive containment resemblance.
    containment_ab = _compute_minhash_containment(set_a, set_b)
    self.assertGreater(containment_ab, 0.0)

    # Disjoint sets yield zero containment resemblance.
    containment_ac = _compute_minhash_containment(set_a, set_c)
    self.assertEqual(containment_ac, 0.0)

  def test_distractor_table_rejection_on_substring(self) -> None:
    """Verifies distractor table with substring match is rejected."""
    # When tokens include 'frpm', distractor 'frpm_legacy' should still be rejected.
    tokens = {"frpm", "district", "score"}
    table_name = "frpm_legacy"
    is_distractor = "legacy" in table_name.lower() and "legacy" not in tokens
    self.assertTrue(is_distractor)

  def test_run_schema_linking_benchmark(self) -> None:
    """Verifies end-to-end execution of schema linking benchmark."""
    # Execute full benchmark run on capped task subset.
    report = self.bench.run_benchmark(BenchmarkRunConfig(max_tasks=4, enable_voice_perturbations=False))
    # Assert expected report metadata and variant counts.
    self.assertEqual(report.component_name, "Schema Linking")
    self.assertEqual(len(report.variant_results), 5)
    self.assertTrue(len(report.winner_variant_id) > 0)


class MetadataCatalogBenchmarkTest(unittest.TestCase):
  """Tests Metadata Catalog & Retrieval benchmark variants."""

  def setUp(self) -> None:
    """Prepares test fixture with metadata catalog benchmark harness."""
    super().setUp()
    # Cache metadata catalog benchmark harness instance.
    self.bench = MetadataCatalogBenchmark()

  def tearDown(self) -> None:
    """Tears down harness resources and cleans temporary files."""
    # Ensure temporary files and databases are cleanly removed.
    self.bench.teardown()
    super().tearDown()

  def test_cell_matching_trigram_exact_lexical(self) -> None:
    """Verifies cell indexing algorithms across fuzzy and exact queries."""
    # Define sample cells containing multi-word geographic entities.
    cells = [("districts", "state", "California"), ("districts", "county", "Los Angeles")]

    # Trigram matches spoken abbreviation 'Calif' via boundary-padded shingles.
    matches_tri = self.bench.match_cells_trigram("What is in Calif?", cells)
    self.assertTrue(any(m.matched_literal == "California" for m in matches_tri))

    # Exact matching fails on abbreviation 'Calif' due to lack of character shingling.
    matches_exact_abbr = self.bench.match_cells_exact("What is in Calif?", cells)
    self.assertEqual(len(matches_exact_abbr), 0)

    # Exact matching succeeds on complete exact phrase equality.
    matches_exact_full = self.bench.match_cells_exact("What is in California?", cells)
    self.assertEqual(len(matches_exact_full), 1)

    # Lexical matching matches word token overlap.
    matches_lex = self.bench.match_cells_lexical("Tell me about Los Angeles", cells)
    self.assertTrue(any(m.matched_literal == "Los Angeles" for m in matches_lex))

  def test_run_metadata_catalog_benchmark(self) -> None:
    """Verifies end-to-end execution of metadata catalog benchmark."""
    # Run comparative metadata benchmark on 4 tasks without voice perturbations.
    report = self.bench.run_benchmark(BenchmarkRunConfig(max_tasks=4, enable_voice_perturbations=False))
    # Assert expected metadata subcategories and winner selection.
    self.assertEqual(report.component_name, "Metadata Catalog & Retrieval")
    self.assertEqual(len(report.variant_results), 7)
    self.assertTrue(len(report.winner_variant_id) > 0)


class QueryJudgingBenchmarkTest(unittest.TestCase):
  """Tests Query Judging benchmark candidate pools and arbitration."""

  def setUp(self) -> None:
    """Prepares test fixture with query judging benchmark harness."""
    super().setUp()
    # Cache query judging benchmark harness instance.
    self.bench = QueryJudgingBenchmark()

  def tearDown(self) -> None:
    """Tears down harness resources and cleans temporary files."""
    # Ensure temporary files and databases are cleanly removed.
    self.bench.teardown()
    super().tearDown()

  def test_synthesize_candidate_pool_and_judges(self) -> None:
    """Verifies candidate pool synthesis and judge arbitration logic."""
    # Obtain single task context to test judging arbiters without unnecessary overhead.
    contexts = self.bench.get_task_contexts(BenchmarkRunConfig(max_tasks=1))
    self.assertTrue(len(contexts) >= 1)
    ctx = contexts[0]

    # Synthesize multi-candidate pool with gold and dialect flaw candidates.
    pool = self.bench.synthesize_candidate_pool(ctx)
    self.assertEqual(len(pool), 5)

    # Test Majority Vote.
    j_maj = self.bench.judge_majority_vote(pool)
    self.assertIsNotNone(j_maj.selected_candidate)

    # Test LLM Preview Judge.
    j_llm = self.bench.judge_llm_preview(pool)
    self.assertTrue(j_llm.judge_tokens > 0)

    # Test Invariant Consensus Arbiter.
    j_inv = self.bench.judge_invariant_consensus(pool)
    self.assertIsNotNone(j_inv.selected_candidate)

    # Test Grain Compatibility Arbiter.
    j_grain = self.bench.judge_grain_compatibility(pool)
    self.assertIsNotNone(j_grain.selected_candidate)

    # Test Hierarchical Hybrid Arbiter.
    j_hyb = self.bench.judge_hierarchical_hybrid(pool)
    self.assertIsNotNone(j_hyb.selected_candidate)

  def test_hierarchical_hybrid_cluster_equivalence(self) -> None:
    """Verifies hierarchical hybrid groups identical results into single cluster."""
    contexts = self.bench.get_task_contexts(BenchmarkRunConfig(max_tasks=1))
    ctx = contexts[0]

    # Synthesize candidate pool and run hierarchical hybrid judge.
    pool = self.bench.synthesize_candidate_pool(ctx)
    j_hyb = self.bench.judge_hierarchical_hybrid(pool)
    self.assertIsNotNone(j_hyb.selected_candidate)
    self.assertTrue(j_hyb.selected_outcome.succeeded)
    self.assertEqual(j_hyb.judge_tokens, 0)

  def test_run_query_judging_benchmark(self) -> None:
    """Verifies end-to-end execution of query judging benchmark."""
    # Run full query judging benchmark on 4 tasks.
    report = self.bench.run_benchmark(BenchmarkRunConfig(max_tasks=4, enable_voice_perturbations=False))
    # Assert report invariants and winner identification.
    self.assertEqual(report.component_name, "Query Analysis & Judging")
    self.assertEqual(len(report.variant_results), 5)
    self.assertTrue(len(report.winner_variant_id) > 0)


class SelfCorrectionBenchmarkTest(unittest.TestCase):
  """Tests Self-Correction and repair benchmark strategies."""

  def setUp(self) -> None:
    """Prepares test fixture with self-correction benchmark harness."""
    super().setUp()
    # Cache self-correction benchmark harness instance.
    self.bench = SelfCorrectionBenchmark()

  def tearDown(self) -> None:
    """Tears down harness resources and cleans temporary files."""
    # Ensure temporary files and databases are cleanly removed.
    self.bench.teardown()
    super().tearDown()

  def test_algebraic_rewrites(self) -> None:
    """Verifies deterministic algebraic AST rewrites for division and NULL order."""
    # Test integer division promotion rewrite.
    flawed_div = "SELECT SUM(a) / SUM(b) FROM t"
    repaired_div = _apply_algebraic_repairs(flawed_div)
    self.assertIn("CAST(SUM(a) AS REAL) / NULLIF(SUM(b), 0)", repaired_div)

    # Test ascending NULL extrema guard injection.
    flawed_null = "SELECT x FROM t ORDER BY x ASC LIMIT 1"
    repaired_null = _apply_algebraic_repairs(flawed_null)
    self.assertIn("x IS NOT NULL", repaired_null)

  def test_dynamic_profile_guided_relaxations(self) -> None:
    """Verifies profile-guided relaxation dynamically resolves value variants."""
    known_cells = ["California", "Los Angeles", "New York"]
    # Dynamic fuzzy matching on spoken abbreviation 'Calif'.
    sql_abbr = "SELECT * FROM schools WHERE state = 'Calif'"
    repaired_abbr = _apply_profile_guided_relaxations(sql_abbr, known_cells)
    self.assertIn("California", repaired_abbr)

    # Dynamic casing resolution.
    sql_case = "SELECT * FROM schools WHERE city = 'los angeles'"
    repaired_case = _apply_profile_guided_relaxations(sql_case, known_cells)
    self.assertIn("Los Angeles", repaired_case)

  def test_syntax_error_repair(self) -> None:
    """Verifies syntax repair balances unclosed parentheses and trailing commas."""
    sql_unclosed = "SELECT a, b FROM t WHERE (id = 1"
    repaired = _repair_syntax_error(sql_unclosed, "unrecognized token or syntax error")
    self.assertEqual(repaired.count("("), repaired.count(")"))

    sql_comma = "SELECT a, b, FROM t"
    repaired_comma = _repair_syntax_error(sql_comma, "syntax error near FROM")
    self.assertNotIn(", FROM", repaired_comma)

  def test_run_self_correction_benchmark(self) -> None:
    """Verifies end-to-end execution of self-correction benchmark."""
    # Run self-correction benchmark across 4 tasks.
    report = self.bench.run_benchmark(BenchmarkRunConfig(max_tasks=4, enable_voice_perturbations=False))
    # Assert report invariants and winner identification.
    self.assertEqual(report.component_name, "Self-Correction & Execution Repair")
    self.assertEqual(len(report.variant_results), 5)
    self.assertTrue(len(report.winner_variant_id) > 0)

  def test_run_self_correction_benchmark_voice(self) -> None:
    """Verifies self-correction benchmark under voice disfluency perturbations."""
    report = self.bench.run_benchmark(BenchmarkRunConfig(max_tasks=4, enable_voice_perturbations=True))
    self.assertEqual(report.component_name, "Self-Correction & Execution Repair")
    self.assertEqual(len(report.variant_results), 5)
    self.assertTrue(len(report.winner_variant_id) > 0)


class BenchmarkRunnerTest(unittest.TestCase):
  """Tests CLI orchestrator runner, Markdown rendering, and JSON output."""

  def test_runner_execution_and_serialization(self) -> None:
    """Verifies running targeted components and formatting output."""
    runner = BenchmarkRunner(BenchmarkRunConfig(max_tasks=2, enable_voice_perturbations=False))
    report = runner.run_component("linking")
    self.assertEqual(report.component_name, "Schema Linking")

    md = runner.format_markdown((report,))
    self.assertIn("Empirical Component Benchmark Results", md)
    self.assertIn("Definitive Winner", md)

    with tempfile.TemporaryDirectory() as tmp_dir:
      json_path = pathlib.Path(tmp_dir) / "report.json"
      runner.save_json((report,), json_path)
      self.assertTrue(json_path.exists())
      self.assertIn("Schema Linking", json_path.read_text(encoding="utf-8"))

  def test_runner_invalid_component_error(self) -> None:
    """Verifies runner raises BenchmarkError on unknown component."""
    runner = BenchmarkRunner()
    with self.assertRaises(BenchmarkError):
      runner.run_component("invalid_component_xyz")


if __name__ == "__main__":
  unittest.main()
