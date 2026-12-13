"""Hermetic unit tests for Phase B (RQ3) zero-leakage cloud-context arms.

Verifies:
1. Strict zero-leakage LOQO/LODO verified-query retrieval and hard
   `DataLeakageViolationError` enforcement on `question_id`, normalized
   `question`, and held-out `db_id` violations.
2. Snowflake-style Semantic YAML auto-synthesis and safe prompt isolation.
3. `P_Databricks_GrainViews` hard `<= 5` table scoping on wide schemas while
   retaining multi-hop foreign-key bridge tables and grain constraints.
4. `P_Google_KnowledgeCatalog` EnterpriseCatalogManager hydration, Vertex
   Context Cache manifests, K=3 multi-path synthesis, and invariant-clean
   consensus without Tier 1-3 / LLM repair.
5. Full end-to-end execution across all 24 `Mini-BIRD` Clean tasks using
   `materialize_mini_bird_databases` and `SchemaGuidedDiagnosticSynthesizer`.
"""

from collections.abc import Sequence
import pathlib
import sqlite3
import tempfile
import unittest

from argus_sql.adapters.ddl_prompt_parser import extract_prompt_section
from argus_sql.adapters.deterministic_synthesizer import SchemaGuidedDiagnosticSynthesizer
from argus_sql.adapters.types import BatchLLMPort
from argus_sql.adapters.types import LLMCompletionRequest
from argus_sql.adapters.types import LLMCompletionResponse
from argus_sql.cloud_patterns.cloud_pattern_pipelines import DatabricksPatternPipeline
from argus_sql.cloud_patterns.cloud_pattern_pipelines import GoogleCatalogPatternPipeline
from argus_sql.cloud_patterns.cloud_pattern_pipelines import SnowflakePatternPipeline
from argus_sql.cloud_patterns.cloud_pattern_pipelines import build_cloud_pattern_systems
from argus_sql.cloud_patterns.cloud_pattern_pipelines import build_grain_scoped_context
from argus_sql.cloud_patterns.exceptions import CloudPatternError
from argus_sql.cloud_patterns.exceptions import DataLeakageViolationError
from argus_sql.cloud_patterns.types import CloudPatternConfig
from argus_sql.cloud_patterns.types import VerifiedQueryExample
from argus_sql.cloud_patterns.verified_query_store import ZeroLeakageVerifiedQueryStore
from argus_sql.cloud_patterns.verified_query_store import assert_zero_leakage
from argus_sql.cloud_patterns.verified_query_store import normalize_question_for_leakage
from argus_sql.cloud_patterns.verified_query_store import render_semantic_yaml
from argus_sql.cloud_patterns.verified_query_store import synthesize_semantic_view
from argus_sql.contracts.types import ColumnSchema
from argus_sql.contracts.types import DatabaseSchema
from argus_sql.contracts.types import ForeignKeyEdge
from argus_sql.contracts.types import NLQueryTask
from argus_sql.contracts.types import QueryDifficulty
from argus_sql.contracts.types import TableSchema
from argus_sql.evaluation.mini_bird_databases import materialize_mini_bird_databases
from argus_sql.evaluation.mini_bird_suite import run_benchmark_suite
from argus_sql.evaluation.mini_bird_tasks import build_mini_bird_clean_tasks
from argus_sql.linking.value_retriever import CellValueRetriever
from argus_sql.pipelines.ensemble_baselines import build_uncleaned_intent
from argus_sql.sandbox.sqlite_sandbox import SQLiteReadOnlySandbox
from argus_sql.sandbox.types import SandboxPolicy


class _RecordingStubLLM(BatchLLMPort):
  """Hermetic stub BatchLLMPort recording prompts and simulating cache telemetry."""

  def __init__(
      self,
      sql_responses: Sequence[str],
      from_cache: bool = False,
      uncached_latency_ms: float = 12.5,
  ) -> None:
    """Initializes stub LLM with canned SQLs and optional cache-hit telemetry.

    Args:
      sql_responses: Ordered SQL responses cycled across batch requests.
      from_cache: Whether to mark responses as served from SHA-256 cache.
      uncached_latency_ms: Simulated remote inference duration in milliseconds.
    """
    # Store canned responses and capture every dispatched prompt for assertions.
    self._responses = tuple(sql_responses)
    self._from_cache = from_cache
    self._uncached_ms = uncached_latency_ms
    self.captured_requests: list[LLMCompletionRequest] = []

  def batch_complete(
      self,
      requests: Sequence[LLMCompletionRequest],
  ) -> tuple[LLMCompletionResponse, ...]:
    """Records incoming batch requests and returns deterministic completions.

    Args:
      requests: Sequence of LLMCompletionRequest contracts.

    Returns:
      Tuple of LLMCompletionResponse aligned 1-to-1 with `requests`.
    """
    # Append every incoming request so tests inspect prompts and strategy tags.
    self.captured_requests.extend(requests)
    outputs: list[LLMCompletionResponse] = []
    # Return canned SQL with exact cached/uncached accounting fields.
    for idx, req in enumerate(requests):
      sql = self._responses[idx % len(self._responses)]
      outputs.append(
          LLMCompletionResponse(
              request_id=req.request_id,
              sql_text=sql,
              raw_text=f"```sql\n{sql}\n```",
              prompt_tokens=0 if self._from_cache else 80,
              completion_tokens=0 if self._from_cache else 24,
              from_cache=self._from_cache,
              cached_prompt_tokens=80 if self._from_cache else 0,
              cached_completion_tokens=24 if self._from_cache else 0,
              uncached_latency_ms=self._uncached_ms,
          )
      )
    return tuple(outputs)


class _AdversarialLeakyStore(ZeroLeakageVerifiedQueryStore):
  """Test double deliberately bypassing filter logic to test pipeline guards."""

  def retrieve(
      self,
      target_task: NLQueryTask,
      top_k: int = 3,
      isolation_mode: str = "loqo",
      min_similarity: float = 0.05,
      schema: DatabaseSchema | None = None,
  ) -> tuple[VerifiedQueryExample, ...]:
    """Intentionally returns the target task itself to test pipeline defense.

    Args:
      target_task: Evaluation task being predicted.
      top_k: Ignored by adversarial test double.
      isolation_mode: Ignored by adversarial test double.
      min_similarity: Ignored by adversarial test double.
      schema: Ignored by adversarial test double.

    Returns:
      One-element tuple containing a leaky example matching `target_task`.
    """
    del top_k, isolation_mode, min_similarity, schema
    # Fabricate an intentionally leaky candidate sharing both ID and question.
    return (
        VerifiedQueryExample(
            question_id=target_task.question_id,
            db_id=target_task.db_id,
            question=target_task.question,
            sql="SELECT 1",
        ),
    )


def _build_wide_enterprise_schema(db_path: pathlib.Path) -> DatabaseSchema:
  """Materializes a 10-table enterprise schema with a 5-table FK chain + distractors."""
  # Create 5-hop chain: regions -> countries -> stores -> orders -> order_items,
  # plus 5 distractor tables sharing overlapping keywords and FK edges.
  ddl = """
    CREATE TABLE regions (region_id INTEGER PRIMARY KEY, region_name TEXT);
    CREATE TABLE countries (
      country_id INTEGER PRIMARY KEY, region_id INTEGER, country_name TEXT,
      FOREIGN KEY (region_id) REFERENCES regions(region_id)
    );
    CREATE TABLE stores (
      store_id INTEGER PRIMARY KEY, country_id INTEGER, store_name TEXT,
      FOREIGN KEY (country_id) REFERENCES countries(country_id)
    );
    CREATE TABLE orders (
      order_id INTEGER PRIMARY KEY, store_id INTEGER, order_date DATE, status TEXT,
      FOREIGN KEY (store_id) REFERENCES stores(store_id)
    );
    CREATE TABLE order_items (
      item_id INTEGER PRIMARY KEY, order_id INTEGER, revenue_amount REAL, quantity INTEGER,
      FOREIGN KEY (order_id) REFERENCES orders(order_id)
    );
    CREATE TABLE employees (
      emp_id INTEGER PRIMARY KEY, store_id INTEGER, emp_name TEXT, salary REAL,
      FOREIGN KEY (store_id) REFERENCES stores(store_id)
    );
    CREATE TABLE warehouses (
      wh_id INTEGER PRIMARY KEY, country_id INTEGER, wh_name TEXT, capacity INTEGER,
      FOREIGN KEY (country_id) REFERENCES countries(country_id)
    );
    CREATE TABLE suppliers (
      sup_id INTEGER PRIMARY KEY, country_id INTEGER, supplier_name TEXT,
      FOREIGN KEY (country_id) REFERENCES countries(country_id)
    );
    CREATE TABLE promotions (
      promo_id INTEGER PRIMARY KEY, store_id INTEGER, promo_code TEXT, discount REAL,
      FOREIGN KEY (store_id) REFERENCES stores(store_id)
    );
    CREATE TABLE audit_logs (
      log_id INTEGER PRIMARY KEY, order_id INTEGER, event_note TEXT,
      FOREIGN KEY (order_id) REFERENCES orders(order_id)
    );
  """
  # Populate minimal rows so read-only sandbox queries return valid aggregates.
  conn = sqlite3.connect(db_path)
  try:
    conn.executescript(ddl)
    conn.execute("INSERT INTO regions VALUES (1, 'North America')")
    conn.execute("INSERT INTO countries VALUES (10, 1, 'Canada')")
    conn.execute("INSERT INTO stores VALUES (100, 10, 'Toronto Flagship')")
    conn.execute("INSERT INTO orders VALUES (1000, 100, '2025-05-01', 'PAID')")
    conn.execute("INSERT INTO order_items VALUES (5000, 1000, 420.5, 3)")
    conn.execute("INSERT INTO employees VALUES (1, 100, 'Alex', 90000.0)")
    conn.execute("INSERT INTO warehouses VALUES (1, 10, 'East Hub', 1200)")
    conn.execute("INSERT INTO suppliers VALUES (1, 10, 'Maple Supply')")
    conn.execute("INSERT INTO promotions VALUES (1, 100, 'SPRING', 10.0)")
    conn.execute("INSERT INTO audit_logs VALUES (1, 1000, 'created')")
    conn.commit()
  finally:
    conn.close()

  # Helper tuple builder keeps 10-table schema declaration concise and auditable.
  tables = (
      TableSchema("regions", (ColumnSchema("region_id", "INTEGER", True), ColumnSchema("region_name", "TEXT", False, "Geographic region"))),
      TableSchema("countries", (ColumnSchema("country_id", "INTEGER", True), ColumnSchema("region_id", "INTEGER"), ColumnSchema("country_name", "TEXT"))),
      TableSchema("stores", (ColumnSchema("store_id", "INTEGER", True), ColumnSchema("country_id", "INTEGER"), ColumnSchema("store_name", "TEXT"))),
      TableSchema("orders", (ColumnSchema("order_id", "INTEGER", True), ColumnSchema("store_id", "INTEGER"), ColumnSchema("order_date", "DATE", False, "Order date"), ColumnSchema("status", "TEXT"))),
      TableSchema("order_items", (ColumnSchema("item_id", "INTEGER", True), ColumnSchema("order_id", "INTEGER"), ColumnSchema("revenue_amount", "REAL", False, "Line revenue"), ColumnSchema("quantity", "INTEGER"))),
      TableSchema("employees", (ColumnSchema("emp_id", "INTEGER", True), ColumnSchema("store_id", "INTEGER"), ColumnSchema("emp_name", "TEXT"), ColumnSchema("salary", "REAL"))),
      TableSchema("warehouses", (ColumnSchema("wh_id", "INTEGER", True), ColumnSchema("country_id", "INTEGER"), ColumnSchema("wh_name", "TEXT"), ColumnSchema("capacity", "INTEGER"))),
      TableSchema("suppliers", (ColumnSchema("sup_id", "INTEGER", True), ColumnSchema("country_id", "INTEGER"), ColumnSchema("supplier_name", "TEXT"))),
      TableSchema("promotions", (ColumnSchema("promo_id", "INTEGER", True), ColumnSchema("store_id", "INTEGER"), ColumnSchema("promo_code", "TEXT"), ColumnSchema("discount", "REAL"))),
      TableSchema("audit_logs", (ColumnSchema("log_id", "INTEGER", True), ColumnSchema("order_id", "INTEGER"), ColumnSchema("event_note", "TEXT"))),
  )
  # Return complete 10-table DatabaseSchema graph with all 9 foreign-key edges.
  return DatabaseSchema(
      db_id="retail_wide",
      tables=tables,
      foreign_keys=(
          ForeignKeyEdge("countries", "region_id", "regions", "region_id"),
          ForeignKeyEdge("stores", "country_id", "countries", "country_id"),
          ForeignKeyEdge("orders", "store_id", "stores", "store_id"),
          ForeignKeyEdge("order_items", "order_id", "orders", "order_id"),
          ForeignKeyEdge("employees", "store_id", "stores", "store_id"),
          ForeignKeyEdge("warehouses", "country_id", "countries", "country_id"),
          ForeignKeyEdge("suppliers", "country_id", "countries", "country_id"),
          ForeignKeyEdge("promotions", "store_id", "stores", "store_id"),
          ForeignKeyEdge("audit_logs", "order_id", "orders", "order_id"),
      ),
  )


class ZeroLeakageVerifiedQueryStoreTest(unittest.TestCase):
  """Unit tests covering zero-leakage LOQO/LODO guards and Semantic YAML."""

  def test_loqo_excludes_same_question_id_and_duplicate_normalized_question(
      self,
  ) -> None:
    """Verifies LOQO retrieval drops exact ID matches and re-ID'd duplicates."""
    # Construct target ratio question matching Mini-BIRD challenging tier.
    target = NLQueryTask(
        question_id="mb_17",
        db_id="schools_mini",
        question="What is the overall free meal rate in Calif?",
        evidence="free meal rate = free_meals / enrollment",
        difficulty=QueryDifficulty.CHALLENGING,
    )
    # Build pool with exact target, a cosmetically altered duplicate under new ID,
    # a safe same-DB neighbor, and a safe cross-DB neighbor.
    pool = (
        VerifiedQueryExample("mb_17", "schools_mini", "What is the overall free meal rate in Calif?", "SELECT 1"),
        VerifiedQueryExample("dup_999", "schools_mini", "  what is the OVERALL   free meal rate in calif!!! ", "SELECT 2"),
        VerifiedQueryExample("mb_18", "schools_mini", "What is the overall free meal rate in Los Angeles?", "SELECT 3", "free meal rate = free_meals / enrollment"),
        VerifiedQueryExample("mb_20", "finance_mini", "What is the overall default rate in Calif?", "SELECT 4", "default rate = default_count / installment_count"),
    )
    store = ZeroLeakageVerifiedQueryStore(pool)
    retrieved = store.retrieve(target, top_k=3, isolation_mode="loqo")

    # Confirm both leaky entries were strictly excluded while safe neighbors survived.
    returned_ids = {ex.question_id for ex in retrieved}
    self.assertNotIn("mb_17", returned_ids)
    self.assertNotIn("dup_999", returned_ids)
    self.assertIn("mb_18", returned_ids)
    # Same-DB structural neighbor should rank #1 under LOQO affinity.
    self.assertEqual(retrieved[0].question_id, "mb_18")

  def test_lodo_excludes_entire_target_database_and_transfers_cross_db(
      self,
  ) -> None:
    """Verifies LODO strictly excludes target `db_id` while matching cross-DB."""
    # Index all 24 clean Mini-BIRD tasks across schools/finance/clinical DBs.
    clean_tasks = build_mini_bird_clean_tasks()
    store = ZeroLeakageVerifiedQueryStore.from_tasks(clean_tasks)
    target = next(t for t in clean_tasks if t.question_id == "mb_17")

    # Retrieve strictly under Leave-One-Database-Out isolation.
    lodo_examples = store.retrieve(target, top_k=3, isolation_mode="lodo", min_similarity=0.05)
    self.assertGreater(len(lodo_examples), 0)
    # Every returned demonstration must belong to a different database.
    for ex in lodo_examples:
      self.assertNotEqual(ex.db_id, target.db_id)
      self.assertNotEqual(ex.question_id, target.question_id)

  def test_explicit_leakage_checks_raise_data_leakage_violation_error(
      self,
  ) -> None:
    """Verifies hard `assert_zero_leakage` raises on ID, text, and LODO leaks."""
    target = NLQueryTask(
        question_id="q_42",
        db_id="schools_mini",
        question="What is the total student enrollment?",
    )
    # Case 1: Matching question_id with different question text.
    same_id = VerifiedQueryExample("q_42", "finance_mini", "Completely different question", "SELECT 1")
    with self.assertRaises(DataLeakageViolationError):
      assert_zero_leakage(target, (same_id,), isolation_mode="loqo")

    # Case 2: Different question_id with normalized-identical question text.
    dup_text = VerifiedQueryExample("other_id", "finance_mini", "what is the total student enrollment", "SELECT 1")
    self.assertEqual(
        normalize_question_for_leakage(target.question),
        normalize_question_for_leakage(dup_text.question),
    )
    with self.assertRaises(DataLeakageViolationError):
      assert_zero_leakage(target, (dup_text,), isolation_mode="loqo")

    # Case 3: Different question on same database violates LODO isolation.
    same_db = VerifiedQueryExample("q_99", "schools_mini", "How many districts are in New York?", "SELECT 1")
    # Allowed under LOQO, strictly rejected under LODO.
    assert_zero_leakage(target, (same_db,), isolation_mode="loqo")
    with self.assertRaises(DataLeakageViolationError):
      assert_zero_leakage(target, (same_db,), isolation_mode="lodo")

    # Case 4: Invalid isolation mode fails fast with CloudPatternError.
    with self.assertRaises(CloudPatternError):
      assert_zero_leakage(target, (), isolation_mode="invalid_mode")

  def test_snowflake_pipeline_blocks_adversarial_leaky_store(self) -> None:
    """Verifies SnowflakePatternPipeline enforces zero-leakage at pipeline boundary."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      root = pathlib.Path(tmp_dir)
      schemas, paths = materialize_mini_bird_databases(root)
      sandbox = SQLiteReadOnlySandbox(SandboxPolicy(allowed_db_root=root))
      stub_llm = _RecordingStubLLM(["SELECT 1"])
      # Inject an adversarial store that deliberately leaks target_task.
      leaky_store = _AdversarialLeakyStore()

      pipe = SnowflakePatternPipeline(llm=stub_llm, sandbox=sandbox, verified_store=leaky_store)
      task = build_mini_bird_clean_tasks()[0]
      # Pipeline must abort before touching the LLM if a store leaks target task.
      with self.assertRaises(DataLeakageViolationError):
        pipe.predict(task, schemas[task.db_id], paths[task.db_id])
      self.assertEqual(len(stub_llm.captured_requests), 0)

  def test_semantic_yaml_synthesis_and_prompt_question_isolation(self) -> None:
    """Verifies Semantic YAML emits dimensions/measures/time and isolates Question."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      db_file = pathlib.Path(tmp_dir) / "retail_wide.sqlite"
      wide_schema = _build_wide_enterprise_schema(db_file)
      spec = synthesize_semantic_view(wide_schema)

      # Verify temporal dimension, additive measures, and FK relationships.
      self.assertIn("orders.order_date", spec.time_dimensions)
      measure_names = {m.name for m in spec.measures}
      self.assertIn("sum_revenue_amount", measure_names)
      self.assertGreater(len(spec.relationships), 0)

      # Verify embedded verified_queries never hijack `^Question:` extraction.
      example = VerifiedQueryExample("ex_1", "retail_wide", "How many orders exist?", "SELECT COUNT(*) FROM orders")
      yaml_text = render_semantic_yaml(spec, schema=wide_schema, verified_examples=(example,))
      self.assertIn("verified_queries:", yaml_text)
      self.assertIn("time_dimensions:", yaml_text)
      combined_prompt = (
          f"```yaml\n{yaml_text}\n```\n\n"
          "Question: What is the total revenue_amount in North America?\n"
      )
      self.assertEqual(
          extract_prompt_section(combined_prompt, "Question"),
          "What is the total revenue_amount in North America?",
      )


class CloudPatternPipelinesTest(unittest.TestCase):
  """Unit and end-to-end tests for Snowflake, Databricks, and Google arms."""

  def test_snowflake_lodo_end_to_end_and_cache_telemetry(self) -> None:
    """Verifies Snowflake LODO mode excludes target db_id and propagates cache stats."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      root = pathlib.Path(tmp_dir)
      schemas, paths = materialize_mini_bird_databases(root)
      sandbox = SQLiteReadOnlySandbox(SandboxPolicy(allowed_db_root=root))
      tasks = build_mini_bird_clean_tasks()
      target = next(t for t in tasks if t.question_id == "mb_17")
      # Simulate SHA-256 cached response carrying original uncached latency.
      stub_llm = _RecordingStubLLM(
          [target.gold_sql], from_cache=True, uncached_latency_ms=27.4
      )
      store = ZeroLeakageVerifiedQueryStore.from_tasks(tasks, schemas=schemas)
      pipe = SnowflakePatternPipeline(
          llm=stub_llm,
          sandbox=sandbox,
          verified_store=store,
          config=CloudPatternConfig(isolation_mode="lodo", top_k_verified=3),
      )
      pred = pipe.predict(target, schemas[target.db_id], paths[target.db_id])

      # Confirm cache-hit accounting, uncached latency, and zero same-DB examples.
      self.assertEqual(pred.system_name, "P_Snowflake_SemanticYAML")
      self.assertEqual(pred.cache_hit_count, 1)
      self.assertEqual(pred.uncached_llm_latency_ms, 27.4)
      self.assertGreaterEqual(pred.local_middleware_ms, 0.0)
      meta = dict(pred.metadata)
      self.assertEqual(meta["isolation_mode"], "lodo")
      used_ids = [tok for tok in meta["verified_example_ids"].split(",") if tok]
      self.assertGreater(len(used_ids), 0)
      # Map IDs back to DBs and confirm zero examples came from `schools_mini`.
      db_by_qid = {t.question_id: t.db_id for t in tasks}
      for ex_id in used_ids:
        self.assertNotEqual(db_by_qid[ex_id], target.db_id)

  def test_databricks_grain_views_strictly_caps_wide_schema_preserving_bridges(
      self,
  ) -> None:
    """Verifies P_Databricks_GrainViews enforces <= 5 tables while keeping bridges."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      root = pathlib.Path(tmp_dir)
      db_file = root / "retail_wide.sqlite"
      wide_schema = _build_wide_enterprise_schema(db_file)
      sandbox = SQLiteReadOnlySandbox(SandboxPolicy(allowed_db_root=root))

      # Target query connects top (`regions`) and bottom (`order_items`) of the
      # 5-hop FK chain across a 10-table schema with 5 distractor tables.
      question = (
          "What is the total revenue_amount for regions in North America "
          "across orders and stores?"
      )
      retriever = CellValueRetriever.from_schema_and_sqlite(wide_schema, db_file)
      task = NLQueryTask(
          question_id="wide_01",
          db_id="retail_wide",
          question=question,
          difficulty=QueryDifficulty.CHALLENGING,
      )
      # Even when caller passes max_tables=8, hard cap clamps strictly to <= 5.
      raw_intent = build_uncleaned_intent(question, "", extract_entities=True)
      scoped_ctx, grain_spec = build_grain_scoped_context(
          schema=wide_schema,
          question=question,
          value_matches=retriever.retrieve(raw_intent),
          max_tables=8,
      )
      self.assertLessEqual(len(scoped_ctx.selected_tables), 5)
      selected_set = set(scoped_ctx.selected_tables)
      # Confirm endpoints AND all intermediate FK bridges survived inside <= 5 cap.
      self.assertEqual(
          selected_set,
          {"regions", "countries", "stores", "orders", "order_items"},
      )
      # Confirm grain roles and join constraints appear in rendered view spec.
      self.assertIn("GRAIN_KEY", grain_spec)
      self.assertIn("GRAIN_BRIDGE", grain_spec)
      self.assertIn("MEASURES", grain_spec)
      self.assertIn("Explicit Grain Join Constraints", grain_spec)

      # Verify full DatabricksPatternPipeline.predict emits <= 5 tables & telemetry.
      stub_llm = _RecordingStubLLM(
          [
              "SELECT SUM(order_items.revenue_amount) FROM regions "
              "JOIN countries ON countries.region_id = regions.region_id "
              "JOIN stores ON stores.country_id = countries.country_id "
              "JOIN orders ON orders.store_id = stores.store_id "
              "JOIN order_items ON order_items.order_id = orders.order_id "
              "WHERE regions.region_name = 'North America'"
          ],
          from_cache=True,
          uncached_latency_ms=33.2,
      )
      pipe = DatabricksPatternPipeline(
          llm=stub_llm,
          sandbox=sandbox,
          config=CloudPatternConfig(max_scoped_tables=8),
      )
      pred = pipe.predict(
          task=task, schema=wide_schema, db_path=db_file, value_retriever=retriever
      )
      # Check strict cap telemetry and Step 0 cache/latency fields.
      meta = dict(pred.metadata)
      self.assertEqual(pred.system_name, "P_Databricks_GrainViews")
      self.assertLessEqual(int(meta["scoped_table_count"]), 5)
      self.assertEqual(pred.cache_hit_count, 1)
      self.assertEqual(pred.uncached_llm_latency_ms, 33.2)
      self.assertGreaterEqual(pred.local_middleware_ms, 0.0)
      self.assertEqual(len(pred.raw_candidate_sqls), 1)
      self.assertFalse(pred.llm_repair_invoked)

  def test_databricks_retains_opaque_two_hop_bridge_under_table_cap(self) -> None:
    """Verifies an unmentioned 2-hop FK bridge survives on a 9-table wide schema."""
    # Construct 9-table schema where `opaque_link` bridges `sponsors` and `trials`,
    # surrounded by 6 distractor tables sharing overlapping keywords.
    tables = (
        TableSchema("sponsors", (ColumnSchema("sponsor_id", "INTEGER", True), ColumnSchema("state", "TEXT"))),
        TableSchema("opaque_link", (ColumnSchema("link_id", "INTEGER", True), ColumnSchema("sponsor_id", "INTEGER"), ColumnSchema("trial_id", "INTEGER"))),
        TableSchema("trials", (ColumnSchema("trial_id", "INTEGER", True), ColumnSchema("cured_patients", "INTEGER"))),
        TableSchema("extra_1", (ColumnSchema("e1_id", "INTEGER", True), ColumnSchema("sponsor_id", "INTEGER"), ColumnSchema("state", "TEXT"))),
        TableSchema("extra_2", (ColumnSchema("e2_id", "INTEGER", True), ColumnSchema("sponsor_id", "INTEGER"), ColumnSchema("notes", "TEXT"))),
        TableSchema("extra_3", (ColumnSchema("e3_id", "INTEGER", True), ColumnSchema("trial_id", "INTEGER"), ColumnSchema("notes", "TEXT"))),
        TableSchema("extra_4", (ColumnSchema("e4_id", "INTEGER", True), ColumnSchema("trial_id", "INTEGER"), ColumnSchema("cured_patients", "INTEGER"))),
        TableSchema("extra_5", (ColumnSchema("e5_id", "INTEGER", True), ColumnSchema("sponsor_id", "INTEGER"), ColumnSchema("label", "TEXT"))),
        TableSchema("extra_6", (ColumnSchema("e6_id", "INTEGER", True), ColumnSchema("trial_id", "INTEGER"), ColumnSchema("label", "TEXT"))),
    )
    wide_bridge_schema = DatabaseSchema(
        db_id="clinical_wide",
        tables=tables,
        foreign_keys=(
            ForeignKeyEdge("opaque_link", "sponsor_id", "sponsors", "sponsor_id"),
            ForeignKeyEdge("opaque_link", "trial_id", "trials", "trial_id"),
            ForeignKeyEdge("extra_1", "sponsor_id", "sponsors", "sponsor_id"),
            ForeignKeyEdge("extra_2", "sponsor_id", "sponsors", "sponsor_id"),
            ForeignKeyEdge("extra_3", "trial_id", "trials", "trial_id"),
            ForeignKeyEdge("extra_4", "trial_id", "trials", "trial_id"),
            ForeignKeyEdge("extra_5", "sponsor_id", "sponsors", "sponsor_id"),
            ForeignKeyEdge("extra_6", "trial_id", "trials", "trial_id"),
        ),
    )
    # Question mentions ONLY `sponsors` and `trials` (never `opaque_link`).
    scoped_ctx, _ = build_grain_scoped_context(
        schema=wide_bridge_schema,
        question="What is the total cured_patients for sponsors in state California?",
        max_tables=5,
    )
    self.assertLessEqual(len(scoped_ctx.selected_tables), 5)
    self.assertIn("sponsors", scoped_ctx.selected_tables)
    self.assertIn("trials", scoped_ctx.selected_tables)
    # Confirm the unmentioned FK bridge survived pruning inside the <= 5 budget.
    self.assertIn("opaque_link", scoped_ctx.selected_tables)

  def test_google_catalog_isolates_multipath_consensus_without_tier_repair(
      self,
  ) -> None:
    """Verifies P_Google_KnowledgeCatalog runs K=3 + consensus without Tier repair."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      root = pathlib.Path(tmp_dir)
      schemas, paths = materialize_mini_bird_databases(root)
      sandbox = SQLiteReadOnlySandbox(SandboxPolicy(allowed_db_root=root))
      task = next(t for t in build_mini_bird_clean_tasks() if t.question_id == "mb_17")

      # Case 1: 2 uncast integer-division queries + 1 clean REAL cast query.
      # Invariant-clean consensus must pick the clean REAL-cast candidate.
      uncast_sql = (
          "SELECT SUM(frpm.free_meals) / SUM(frpm.enrollment) "
          "FROM districts JOIN school_bridge ON school_bridge.dist_id = districts.dist_id "
          "JOIN frpm ON frpm.cds_id = school_bridge.cds_id "
          "WHERE districts.state = 'California'"
      )
      clean_sql = (
          "SELECT CAST(SUM(frpm.free_meals) AS REAL) / NULLIF(SUM(frpm.enrollment), 0) "
          "FROM districts JOIN school_bridge ON school_bridge.dist_id = districts.dist_id "
          "JOIN frpm ON frpm.cds_id = school_bridge.cds_id "
          "WHERE districts.state = 'California'"
      )
      stub_mixed = _RecordingStubLLM([uncast_sql, clean_sql, uncast_sql], uncached_latency_ms=45.0)
      google_pipe = GoogleCatalogPatternPipeline(llm=stub_mixed, sandbox=sandbox)
      pred = google_pipe.predict(task, schemas[task.db_id], paths[task.db_id])

      # Assert invariant-clean consensus won and emitted K=3 raw candidates.
      self.assertEqual(pred.system_name, "P_Google_KnowledgeCatalog")
      self.assertEqual(len(pred.raw_candidate_sqls), 3)
      self.assertEqual(pred.final_sql, clean_sql)
      self.assertFalse(pred.llm_repair_invoked)
      self.assertEqual(pred.uncached_llm_latency_ms, 45.0)
      self.assertGreaterEqual(pred.local_middleware_ms, 0.0)
      # Confirm Vertex Context Cache manifest and K=3 strategy tags were sent.
      self.assertEqual(len(stub_mixed.captured_requests), 3)
      # Verify exact multi-path strategy portfolio order across the single batch.
      self.assertEqual(
          tuple(r.strategy_tag for r in stub_mixed.captured_requests),
          ("decomposed_cot", "formula_defensive", "skeleton_minimal"),
      )
      # Confirm Vertex Context Cache manifest header appears in user prompt.
      self.assertIn("Vertex Context Cache Manifest", stub_mixed.captured_requests[0].user_prompt)
      meta = dict(pred.metadata)
      # Confirm catalog display name and profiled MIN..MAX counts are recorded.
      self.assertEqual(meta["cache_display_name"], "argus-cache-schools_mini")
      self.assertGreater(int(meta["catalog_profiles"]), 0)

      # Case 2: All 3 candidates uncast -> P_Google_KnowledgeCatalog does NOT apply
      # Tier 1 algebraic repair, whereas Synthesized Argus-SQL DOES repair!
      stub_all_uncast = _RecordingStubLLM([uncast_sql, uncast_sql, uncast_sql])
      # Build both arms on identical stub LLM to isolate Tier 1-3 repair ablation.
      _, _, g_arm, synth_argus = build_cloud_pattern_systems(
          llm=stub_all_uncast,
          sandbox=sandbox,
          verified_pool=(),
          schemas=schemas,
          sqlite_paths=paths,
      )
      g_pred = g_arm.predict(task, schemas[task.db_id], paths[task.db_id])
      a_pred = synth_argus.predict(task, schemas[task.db_id], paths[task.db_id])
      # Google arm keeps uncast SQL; Synthesized Argus algebraically promotes to REAL.
      self.assertNotIn("CAST(", g_pred.final_sql)
      self.assertIn("CAST(", a_pred.final_sql)

  def test_all_cloud_pattern_arms_end_to_end_on_mini_bird_clean(self) -> None:
    """Runs all 3 cloud pattern arms + Synthesized Argus across 24 Mini-BIRD tasks."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      root = pathlib.Path(tmp_dir)
      schemas, paths = materialize_mini_bird_databases(root)
      sandbox = SQLiteReadOnlySandbox(SandboxPolicy(allowed_db_root=root))
      synth = SchemaGuidedDiagnosticSynthesizer()
      clean_tasks = build_mini_bird_clean_tasks()

      # Construct all 4 RQ3 comparative systems via canonical factory helper.
      systems = build_cloud_pattern_systems(
          llm=synth,
          sandbox=sandbox,
          verified_pool=clean_tasks,
          schemas=schemas,
          sqlite_paths=paths,
      )
      self.assertEqual(
          tuple(sys_pipe.system_name for sys_pipe in systems),
          (
              "P_Snowflake_SemanticYAML",
              "P_Databricks_GrainViews",
              "P_Google_KnowledgeCatalog",
              "Synthesized Argus-SQL",
          ),
      )

      # Pre-build per-DB 3-gram retrievers matching evaluation suite wiring.
      retrievers = {
          db_id: CellValueRetriever.from_schema_and_sqlite(schemas[db_id], paths[db_id])
          for db_id in schemas
      }

      # Execute all 24 Clean tasks across all 3 cloud pattern arms and verify Step 0
      # telemetry, zero-leakage guarantees, and <= 5 table scoping invariants.
      for pipe in systems[:3]:
        for task in clean_tasks:
          pred = pipe.predict(
              task=task,
              schema=schemas[task.db_id],
              db_path=paths[task.db_id],
              value_retriever=retrievers[task.db_id],
          )
          # Validate core prediction identifiers and non-empty SQL synthesis.
          self.assertEqual(pred.question_id, task.question_id)
          self.assertEqual(pred.db_id, task.db_id)
          self.assertTrue(pred.final_sql.strip())
          # Validate Step 0 uncached latency, local middleware, and repair flags.
          self.assertGreaterEqual(pred.uncached_llm_latency_ms, 0.0)
          self.assertGreaterEqual(pred.local_middleware_ms, 0.0)
          self.assertGreaterEqual(pred.cache_hit_count, 0)
          self.assertFalse(pred.llm_repair_invoked)

          # Verify arm-specific structural metadata invariants on every task.
          meta = dict(pred.metadata)
          if pipe.system_name == "P_Snowflake_SemanticYAML":
            # Confirm K=1 raw snapshot and zero target-ID leakage in VQR context.
            self.assertEqual(len(pred.raw_candidate_sqls), 1)
            used_ids = {tok for tok in meta["verified_example_ids"].split(",") if tok}
            self.assertNotIn(task.question_id, used_ids)
          elif pipe.system_name == "P_Databricks_GrainViews":
            # Confirm K=1 raw snapshot and hard <= 5 scoped view ceiling.
            self.assertEqual(len(pred.raw_candidate_sqls), 1)
            self.assertLessEqual(int(meta["scoped_table_count"]), 5)
          elif pipe.system_name == "P_Google_KnowledgeCatalog":
            # Confirm K=3 diverse candidate snapshot and hydrated domain profiles.
            self.assertEqual(len(pred.raw_candidate_sqls), 3)
            self.assertGreater(int(meta["catalog_profiles"]), 0)

      # Also verify full compatibility with `run_benchmark_suite` across all 4 arms.
      suite_rep = run_benchmark_suite(
          "RQ3 Mini-BIRD Clean", clean_tasks, systems, schemas, paths, sandbox
      )
      # Every evaluated system must emit positive EX% and non-negative timings.
      self.assertEqual(len(suite_rep.summaries), 4)
      for summary in suite_rep.summaries:
        self.assertGreater(summary.ex_overall, 0.0)
        self.assertGreaterEqual(summary.median_uncached_latency_ms, 0.0)
        self.assertGreaterEqual(summary.median_middleware_ms, 0.0)


if __name__ == "__main__":
  # Execute hermetic cloud-pattern unit test suite directly.
  unittest.main()
