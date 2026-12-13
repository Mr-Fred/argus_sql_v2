"""Unit tests for ArgusSQLPipeline with synthesized enterprise ports."""

from collections.abc import Sequence
import pathlib
import sqlite3
import tempfile
import unittest

# Import contracts and adapters.
from argus_sql.adapters.types import BatchLLMPort
from argus_sql.adapters.types import LLMCompletionRequest
from argus_sql.adapters.types import LLMCompletionResponse
from argus_sql.contracts.types import ColumnSchema
from argus_sql.contracts.types import DatabaseSchema
from argus_sql.contracts.types import ForeignKeyEdge
from argus_sql.contracts.types import NLQueryTask
from argus_sql.contracts.types import TableSchema
from argus_sql.linking.hybrid_grain_linker import HybridGrainLinker
from argus_sql.metadata.catalog_manager import EnterpriseCatalogManager
from argus_sql.pipelines.argus_pipeline import ArgusSQLPipeline
from argus_sql.pipelines.exceptions import PipelineExecutionError
from argus_sql.pipelines.types import ArgusAblationConfig
from argus_sql.refinement.multi_tier_refiner import MultiTierRefinementEngine
from argus_sql.sandbox.sqlite_sandbox import SQLiteReadOnlySandbox
from argus_sql.sandbox.types import SandboxPolicy
from argus_sql.verification.hybrid_arbiter import HierarchicalHybridArbiter


class _MockBatchLLM(BatchLLMPort):
  """Hermetic mock LLM adapter returning preconfigured SQL candidates."""

  def __init__(self, sql_responses: Sequence[str]) -> None:
    """Initializes mock LLM with sequence of SQL text completions.

    Args:
      sql_responses: Sequence of SQL strings returned per request.
    """
    # Adapter invariant: store canned responses.
    self._responses = tuple(sql_responses)

  def batch_complete(
      self, requests: Sequence[LLMCompletionRequest]
  ) -> tuple[LLMCompletionResponse, ...]:
    """Returns canned responses aligned with batch completion requests.

    Args:
      requests: Sequence of LLMCompletionRequest instances.

    Returns:
      Tuple of LLMCompletionResponse objects.
    """
    results: list[LLMCompletionResponse] = []
    # Generation invariant: cycle through responses for incoming requests.
    for idx, req in enumerate(requests):
      sql = self._responses[idx % len(self._responses)]
      results.append(
          LLMCompletionResponse(
              request_id=req.request_id,
              sql_text=sql,
              raw_text=f"```sql\n{sql}\n```",
              prompt_tokens=50,
              completion_tokens=20,
          )
      )
    return tuple(results)


class ArgusPipelineSynthesisTest(unittest.TestCase):
  """Comprehensive test suite for ArgusSQLPipeline with synthesized ports."""

  def setUp(self) -> None:
    """Sets up temporary database and schema fixtures."""
    super().setUp()
    # Test invariant: temporary directory for sandbox database isolation.
    self._temp_dir = tempfile.TemporaryDirectory()
    self._root = pathlib.Path(self._temp_dir.name)
    self._db_path = self._root / "schools_mini.sqlite"

    # Seed realistic relational database with multi-hop join edges.
    conn = sqlite3.connect(self._db_path)
    try:
      conn.execute(
          "CREATE TABLE districts (dist_id INTEGER PRIMARY KEY, state TEXT)"
      )
      conn.execute(
          "CREATE TABLE schools (cds_id INTEGER PRIMARY KEY, dist_id INTEGER,"
          " school_name TEXT)"
      )
      conn.execute(
          "CREATE TABLE frpm (frpm_id INTEGER PRIMARY KEY, cds_id INTEGER,"
          " free_meals INTEGER, enrollment INTEGER)"
      )
      conn.executemany(
          "INSERT INTO districts VALUES (?, ?)",
          [(10, "California"), (20, "Nevada")],
      )
      conn.executemany(
          "INSERT INTO schools VALUES (?, ?, ?)",
          [(1, 10, "Bay High"), (2, 20, "Desert High")],
      )
      conn.executemany(
          "INSERT INTO frpm VALUES (?, ?, ?, ?)",
          [(101, 1, 200, 500), (102, 2, 100, 400)],
      )
      conn.commit()
    finally:
      conn.close()

    # Declare schema contract.
    self._schema = DatabaseSchema(
        db_id="schools_mini",
        tables=(
            TableSchema(
                name="districts",
                columns=(
                    ColumnSchema("dist_id", "INTEGER", is_primary_key=True),
                    ColumnSchema("state", "TEXT", value_examples=("California",)),
                ),
            ),
            TableSchema(
                name="schools",
                columns=(
                    ColumnSchema("cds_id", "INTEGER", is_primary_key=True),
                    ColumnSchema("dist_id", "INTEGER"),
                    ColumnSchema("school_name", "TEXT"),
                ),
            ),
            TableSchema(
                name="frpm",
                columns=(
                    ColumnSchema("frpm_id", "INTEGER", is_primary_key=True),
                    ColumnSchema("cds_id", "INTEGER"),
                    ColumnSchema("free_meals", "INTEGER"),
                    ColumnSchema("enrollment", "INTEGER"),
                ),
            ),
        ),
        foreign_keys=(
            ForeignKeyEdge("schools", "dist_id", "districts", "dist_id"),
            ForeignKeyEdge("frpm", "cds_id", "schools", "cds_id"),
        ),
    )

    # Instantiate sandbox under test policy.
    self._sandbox = SQLiteReadOnlySandbox(
        SandboxPolicy(allowed_db_root=self._root)
    )

  def tearDown(self) -> None:
    """Cleans up temporary resources."""
    # Resource invariant: clean up temporary disk directory.
    self._temp_dir.cleanup()
    super().tearDown()

  def test_full_pipeline_with_all_synthesized_ports(self) -> None:
    """Verifies end-to-end prediction integrating all 4 synthesized domain ports."""
    # 1. Enterprise Metadata Catalog.
    catalog = EnterpriseCatalogManager()
    catalog.hydrate_from_sqlite(
        db_id="schools_mini",
        db_path=self._db_path,
        base_schema=self._schema,
    )

    # 2. Synthesized Schema Linker.
    linker = HybridGrainLinker()

    # 3. Hierarchical Hybrid Arbiter.
    arbiter = HierarchicalHybridArbiter()

    # 4. Multi-Tier Refinement Engine.
    refiner = MultiTierRefinementEngine()

    # Mock LLM generating correct join SQL.
    gold_sql = (
        "SELECT CAST(SUM(frpm.free_meals) AS REAL) / NULLIF(SUM(frpm.enrollment), 0) "
        "FROM frpm JOIN schools ON frpm.cds_id = schools.cds_id "
        "JOIN districts ON schools.dist_id = districts.dist_id "
        "WHERE districts.state = 'California'"
    )
    llm = _MockBatchLLM([gold_sql])

    pipeline = ArgusSQLPipeline(
        llm=llm,
        sandbox=self._sandbox,
        schema_linker=linker,
        metadata_catalog=catalog,
        query_judge=arbiter,
        refinement_engine=refiner,
    )

    task = NLQueryTask(
        question_id="q1",
        db_id="schools_mini",
        question="What is the meal ratio in California?",
        evidence="free_meals / enrollment",
    )

    # Execution invariant: predict without passing explicit schema or retriever.
    prediction = pipeline.predict(
        task=task,
        db_path=self._db_path,
    )

    # Verification invariants.
    self.assertEqual(prediction.question_id, "q1")
    self.assertEqual(prediction.db_id, "schools_mini")
    self.assertIn("schools", prediction.final_sql)
    self.assertIn("California", prediction.final_sql)
    self.assertGreater(prediction.total_tokens, 0)
    self.assertGreater(len(prediction.verified_candidates), 0)

    # Verify output executed correctly inside sandbox.
    outcome = self._sandbox.execute(self._db_path, prediction.final_sql)
    self.assertTrue(outcome.succeeded)
    self.assertEqual(outcome.rows, ((0.4,),))

  def test_pipeline_refines_flawed_majority_via_ports(self) -> None:
    """Verifies that RefinementEnginePort and QueryJudgePort fix integer division."""
    catalog = EnterpriseCatalogManager()
    catalog.register_database("schools_mini", self._schema)

    linker = HybridGrainLinker()
    arbiter = HierarchicalHybridArbiter()
    refiner = MultiTierRefinementEngine()

    # LLM outputs integer division without cast: 200 / 500 = 0 in SQLite!
    flawed_sql = (
        "SELECT SUM(frpm.free_meals) / SUM(frpm.enrollment) "
        "FROM frpm JOIN schools ON frpm.cds_id = schools.cds_id "
        "JOIN districts ON schools.dist_id = districts.dist_id "
        "WHERE districts.state = 'California'"
    )
    llm = _MockBatchLLM([flawed_sql])

    pipeline = ArgusSQLPipeline(
        llm=llm,
        sandbox=self._sandbox,
        schema_linker=linker,
        metadata_catalog=catalog,
        query_judge=arbiter,
        refinement_engine=refiner,
    )

    task = NLQueryTask(
        question_id="q_div",
        db_id="schools_mini",
        question="Calculate free meal ratio in California.",
        evidence="free_meals / enrollment",
    )

    prediction = pipeline.predict(
        task=task,
        db_path=self._db_path,
    )

    # Verification invariant: refinement engine must promote integer division to REAL!
    self.assertIn("CAST(SUM(frpm.free_meals) AS REAL)", prediction.final_sql)
    outcome = self._sandbox.execute(self._db_path, prediction.final_sql)
    self.assertEqual(outcome.rows, ((0.4,),))

  def test_pipeline_raises_error_when_schema_missing(self) -> None:
    """Verifies PipelineExecutionError is raised when schema cannot be resolved."""
    llm = _MockBatchLLM(["SELECT 1"])
    pipeline = ArgusSQLPipeline(llm=llm, sandbox=self._sandbox)

    task = NLQueryTask(
        question_id="q_err",
        db_id="unregistered_db",
        question="Count schools.",
    )

    # Error handling invariant: missing schema without catalog raises error.
    with self.assertRaises(PipelineExecutionError):
      pipeline.predict(task=task, db_path=self._db_path)

  def test_live_bird_cli_wires_only_synthesized_with_real_port_pipeline(
      self,
  ) -> None:
    """Verifies `--mode bird --only-synthesized` constructs and runs synthesized ports."""
    import json
    from unittest import mock
    from argus_sql.evaluation import cli as eval_cli

    # Materialize minimal BIRD directory tree inside a hermetic temporary dir.
    with tempfile.TemporaryDirectory() as tmp:
      # Copy seeded SQLite fixture into BIRD dev_databases/<db_id>/ layout.
      bird_root = pathlib.Path(tmp) / "bird"
      (bird_root / "dev_databases" / "schools_mini").mkdir(parents=True)
      db_file = bird_root / "dev_databases" / "schools_mini" / "schools_mini.sqlite"
      db_file.write_bytes(self._db_path.read_bytes())

      # Serialize BIRD `dev_tables.json` and `dev.json` with a ratio formula task.
      tables_payload = [{
          "db_id": "schools_mini",
          "table_names_original": ["districts", "schools", "frpm"],
          "column_names_original": [
              [-1, "*"],
              [0, "dist_id"],
              [0, "state"],
              [1, "cds_id"],
              [1, "dist_id"],
              [1, "school_name"],
              [2, "frpm_id"],
              [2, "cds_id"],
              [2, "free_meals"],
              [2, "enrollment"],
          ],
          "column_types": [
              "text", "integer", "text", "integer", "integer", "text",
              "integer", "integer", "integer", "integer",
          ],
          "primary_keys": [1, 3, 6],
          "foreign_keys": [[4, 1], [7, 3]],
      }]
      # Include gold ratio query requiring CAST(... AS REAL) floating-point output.
      dev_payload = [{
          "question_id": 1,
          "db_id": "schools_mini",
          "question": "What is the meal ratio in California?",
          "evidence": "free_meals / enrollment",
          "SQL": (
              "SELECT CAST(SUM(frpm.free_meals) AS REAL) / NULLIF(SUM(frpm.enrollment), 0) "
              "FROM frpm JOIN schools ON frpm.cds_id = schools.cds_id "
              "JOIN districts ON schools.dist_id = districts.dist_id "
              "WHERE districts.state = 'California'"
          ),
          "difficulty": "moderate",
      }]
      (bird_root / "dev_tables.json").write_text(json.dumps(tables_payload), encoding="utf-8")
      (bird_root / "dev.json").write_text(json.dumps(dev_payload), encoding="utf-8")

      # Return uncast division so Tier 1 repair proves synthesized port activation.
      mock_sql = (
          "SELECT SUM(frpm.free_meals) / SUM(frpm.enrollment) "
          "FROM frpm JOIN schools ON frpm.cds_id = schools.cds_id "
          "JOIN districts ON schools.dist_id = districts.dist_id "
          "WHERE districts.state = 'California'"
      )
      mock_llm = _MockBatchLLM([mock_sql])
      out_root = pathlib.Path(tmp) / "out"
      # Execute CLI in live BIRD mode targeting Synthesized Argus-SQL alone.
      with (
          mock.patch.object(eval_cli, "build_live_llm_client", return_value=mock_llm),
          mock.patch.object(eval_cli, "build_intent_llm_client", return_value=None),
      ):
        # Invoke CLI entrypoint using hermetic temporary output directories.
        rc = eval_cli.main([
            "--mode",
            "bird",
            "--bird-dir",
            str(bird_root),
            "--only-synthesized",
            "--intent-model",
            "off",
            "--checkpoint-dir",
            str(out_root / "ckpt"),
            "--latex-out-dir",
            str(out_root / "tex"),
            "--json-out-dir",
            str(out_root / "json"),
            "--feedback-out-dir",
            str(out_root / "fb"),
        ])
      # Confirm CLI exited cleanly and persisted Synthesized Argus-SQL telemetry.
      self.assertEqual(rc, 0)
      # Read generated JSON report to assert 100% EX after Tier 1 division repair.
      bench_json = json.loads(
          (out_root / "json" / "bird_live_benchmark.json").read_text(encoding="utf-8")
      )
      clean_summary = bench_json["suites"][0]["summaries"][0]
      self.assertEqual(clean_summary["system_name"], "Synthesized Argus-SQL")
      self.assertEqual(clean_summary["ex_overall"], 100.0)

      # Also verify --clean-only halves suite execution and renders '--' for Voice.
      with (
          mock.patch.object(eval_cli, "build_live_llm_client", return_value=mock_llm),
          mock.patch.object(eval_cli, "build_intent_llm_client", return_value=None),
      ):
        rc_clean = eval_cli.main([
            "--mode",
            "bird",
            "--bird-dir",
            str(bird_root),
            "--only-synthesized",
            "--clean-only",
            "--intent-model",
            "off",
            "--checkpoint-dir",
            str(out_root / "ckpt_clean"),
            "--latex-out-dir",
            str(out_root / "tex_clean"),
            "--json-out-dir",
            str(out_root / "json_clean"),
            "--feedback-out-dir",
            str(out_root / "fb_clean"),
        ])
      self.assertEqual(rc_clean, 0)
      clean_only_json = json.loads(
          (out_root / "json_clean" / "bird_live_benchmark.json").read_text(
              encoding="utf-8"
          )
      )
      self.assertEqual(len(clean_only_json["suites"]), 1)
      self.assertIn("--", (out_root / "tex_clean" / "bird_live.tex").read_text(encoding="utf-8"))


if __name__ == "__main__":
  # Runner invariant: execute unit test suite directly.
  unittest.main()
