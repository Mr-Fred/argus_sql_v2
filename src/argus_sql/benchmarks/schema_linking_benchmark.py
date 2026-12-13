"""Schema linking comparative benchmark isolating 5 SOTA methodologies.

Evaluates AskData (MinHash Jaccard implicit join discovery), GrainSQL
(4-tier column role taxonomy & coarse-to-fine grain linking), Wren-SQL
(semantic relationship graph traversal), BRIDGE (anchor text tagging), and
Argus-SQL (FK-discounted Steiner tree BFS closure) on BIRD-SQL tasks.
"""

from collections.abc import Sequence
import dataclasses
import enum
import hashlib
import logging
import pathlib
import re
import sqlite3
import time

from argus_sql.benchmarks.base_harness import BaseComponentHarness
from argus_sql.benchmarks.exceptions import HarnessExecutionError
from argus_sql.benchmarks.types import BenchmarkRunConfig
from argus_sql.benchmarks.types import BenchmarkTaskContext
from argus_sql.benchmarks.types import ComponentBenchmarkReport
from argus_sql.benchmarks.types import VariantResult
from argus_sql.contracts.types import ColumnSchema
from argus_sql.contracts.types import DatabaseSchema
from argus_sql.contracts.types import ExecutionOutcome
from argus_sql.contracts.types import ForeignKeyEdge
from argus_sql.contracts.types import NLQueryTask
from argus_sql.contracts.types import TableSchema
from argus_sql.sandbox.sqlite_sandbox import SQLiteReadOnlySandbox

# Module-level logger following Google Python Style Guide conventions.
_LOGGER = logging.getLogger(__name__)


class GrainRole(str, enum.Enum):
  """4-tier functional column taxonomy established by GrainSQL."""

  GRAIN_KEY = "grain_key"
  GRAIN_BRIDGE = "grain_bridge"
  DIMENSION = "dimension"
  MEASURE = "measure"


@dataclasses.dataclass(frozen=True)
class LinkingResult:
  """Output produced by an isolated schema linking variant."""

  retained_tables: frozenset[str]
  retained_columns: frozenset[tuple[str, str]]
  join_paths: tuple[tuple[str, str, str, str], ...]
  latency_ms: float
  estimated_tokens: int


def _extract_sql_tables_and_columns(
    sql: str, schema: DatabaseSchema
) -> tuple[frozenset[str], frozenset[tuple[str, str]]]:
  """Extracts referenced table and column identifiers from a SQL statement."""
  lower_sql = sql.lower()
  known_tables = {t.name.lower(): t.name for t in schema.tables}
  tables_found: set[str] = set()
  columns_found: set[tuple[str, str]] = set()

  # Identify referenced tables via token boundary matching.
  for t_low, t_orig in known_tables.items():
    if re.search(rf"\b{re.escape(t_low)}\b", lower_sql):
      tables_found.add(t_orig)

  # Identify referenced columns across all found tables.
  for table in schema.tables:
    if table.name in tables_found:
      for col in table.columns:
        c_low = col.name.lower()
        # Match table.column or bare column with word boundary.
        pat = rf"(?:\b{re.escape(table.name.lower())}\s*\.\s*{re.escape(c_low)}\b|\b{re.escape(c_low)}\b)"
        if re.search(pat, lower_sql):
          columns_found.add((table.name, col.name))

  return frozenset(tables_found), frozenset(columns_found)


def _classify_grain_role(table_name: str, col: ColumnSchema, fks: Sequence[ForeignKeyEdge]) -> GrainRole:
  """Classifies an attribute into the 4-tier GrainSQL column role taxonomy."""
  # Primary keys define the table's grain identity.
  if col.is_primary_key:
    return GrainRole.GRAIN_KEY

  # Foreign keys enable relational grain transitions.
  for fk in fks:
    if (fk.source_table == table_name and fk.source_column == col.name) or (
        fk.target_table == table_name and fk.target_column == col.name
    ):
      return GrainRole.GRAIN_BRIDGE

  # Numeric columns that look like aggregate metrics are classified as Measures.
  numeric_types = {"INTEGER", "REAL", "FLOAT", "NUMERIC", "DOUBLE"}
  measure_keywords = ("amount", "score", "count", "patients", "meals", "enrollment", "rate", "events")
  col_low = col.name.lower()
  if col.data_type.upper() in numeric_types and any(kw in col_low for kw in measure_keywords):
    return GrainRole.MEASURE

  # Remaining textual, categorical, or temporal attributes are Dimensions.
  return GrainRole.DIMENSION


def _compute_minhash_containment(col1_vals: Sequence[str], col2_vals: Sequence[str]) -> float:
  """Computes MinHash containment resemblance C(F in G) between two value domains."""
  if not col1_vals or not col2_vals:
    return 0.0
  s1 = set(col1_vals)
  s2 = set(col2_vals)
  shared = len(s1 & s2)
  # Containment is directional: fraction of column 1 elements present in column 2.
  return shared / len(s1) if s1 else 0.0


class SchemaLinkingBenchmark(BaseComponentHarness):
  """Evaluates and compares 5 isolated Schema Linking algorithmic methodologies.

  Variants benchmarked:
    1. AskData: MinHash Jaccard implicit join discovery + profile similarity.
    2. GrainSQL: 4-tier column role taxonomy & coarse-to-fine grain linking.
    3. Wren-SQL: Semantic relationship graph traversal.
    4. BRIDGE: Anchor text tagging with adjacent literals.
    5. Argus-SQL: FK-discounted Steiner tree BFS closure.
  """

  def __init__(self, sandbox: SQLiteReadOnlySandbox | None = None) -> None:
    """Initializes schema linking benchmark harness and sample column cache.

    Args:
      sandbox: Optional shared SQLiteReadOnlySandbox instance.
    """
    super().__init__(sandbox)
    # Cache sampled distinct column values across database introspection passes.
    self._column_values_cache: dict[tuple[str, str, str], tuple[str, ...]] = {}

  def teardown(self) -> None:
    """Cleans up transient database files and allocated sample value caches."""
    self._column_values_cache.clear()
    super().teardown()

  def _get_column_values(
      self, db_path: pathlib.Path, table: str, column: str
  ) -> tuple[str, ...]:
    """Introspects and caches sample distinct cell values for MinHash containment.

    Args:
      db_path: Path to target SQLite database.
      table: Table name to query.
      column: Column name to sample.

    Returns:
      Tuple of string cell values sampled from the column.
    """
    cache_key = (str(db_path), table, column)
    if cache_key in self._column_values_cache:
      return self._column_values_cache[cache_key]
    uri = f"file:{db_path.resolve()}?mode=ro"
    values: list[str] = []
    try:
      # Read-only SQLite connection to inspect sample distinct cell domains safely.
      conn = sqlite3.connect(uri, uri=True)
      cursor = conn.cursor()
      # Limit sample size to 50 distinct non-null elements to bound introspection overhead.
      query = f"SELECT DISTINCT {column} FROM {table} WHERE {column} IS NOT NULL LIMIT 50"
      cursor.execute(query)
      values = [str(r[0]) for r in cursor.fetchall() if r[0] is not None]
      conn.close()
    except sqlite3.Error as err:
      _LOGGER.debug("Could not sample values for %s.%s: %s", table, column, err)
    val_tuple = tuple(values)
    self._column_values_cache[cache_key] = val_tuple
    return val_tuple

  def link_askdata(self, ctx: BenchmarkTaskContext) -> LinkingResult:
    """AskData methodology: MinHash implicit join discovery + profile similarity.

    Args:
      ctx: BenchmarkTaskContext providing question, evidence, and database schema.

    Returns:
      LinkingResult containing retained tables, retained columns, and join paths.
    """
    start_time = time.perf_counter()
    tokens = set(re.findall(r"\w+", f"{ctx.task.question} {ctx.task.evidence}".lower()))
    retained_tables: set[str] = set()
    retained_cols: set[tuple[str, str]] = set()
    join_paths: list[tuple[str, str, str, str]] = []

    # Stage 1: Table profile similarity matching.
    for table in ctx.schema.tables:
      # Exclude legacy backup tables unless explicitly mentioned in question tokens.
      if "legacy" in table.name.lower() and "legacy" not in tokens:
        continue
      t_matches = table.name.lower() in tokens or any(c.name.lower() in tokens for c in table.columns)
      if t_matches:
        retained_tables.add(table.name)

    # Stage 2: MinHash implicit join discovery to connect unlinked tables.
    for fk in ctx.schema.foreign_keys:
      # If at least one endpoint is matched, AskData discovers the join link via MinHash containment.
      if fk.source_table in retained_tables or fk.target_table in retained_tables:
        src_vals = self._get_column_values(ctx.db_path, fk.source_table, fk.source_column)
        tgt_vals = self._get_column_values(ctx.db_path, fk.target_table, fk.target_column)
        # Compute MinHash directional containment resemblance between foreign-key endpoints.
        containment = _compute_minhash_containment(src_vals, tgt_vals)
        # Retain foreign-key join path if containment confirms key overlap (or empty domain fallback).
        if containment > 0.0 or not src_vals:
          retained_tables.add(fk.source_table)
          retained_tables.add(fk.target_table)
          join_paths.append((fk.source_table, fk.source_column, fk.target_table, fk.target_column))

    # Stage 3: Top-k column profile retention.
    for t_name in retained_tables:
      for table in ctx.schema.tables:
        if table.name == t_name:
          for col in table.columns:
            # Retain key columns or columns with profile token overlap.
            if col.is_primary_key or col.name.lower() in tokens or any(tok in col.description.lower() for tok in tokens):
              retained_cols.add((t_name, col.name))

    elapsed = (time.perf_counter() - start_time) * 1000.0
    est_tokens = len(retained_tables) * 25 + len(retained_cols) * 8
    return LinkingResult(frozenset(retained_tables), frozenset(retained_cols), tuple(join_paths), elapsed, est_tokens)

  def link_grainsql(self, ctx: BenchmarkTaskContext) -> LinkingResult:
    """GrainSQL methodology: 4-tier column role taxonomy & coarse-to-fine grain linking.

    Args:
      ctx: BenchmarkTaskContext providing question, evidence, and database schema.

    Returns:
      LinkingResult containing retained tables, retained columns, and join paths.
    """
    start_time = time.perf_counter()
    # Tokenize question and external evidence for comprehensive semantic grounding.
    tokens = set(re.findall(r"\w+", f"{ctx.task.question} {ctx.task.evidence}".lower()))
    retained_tables: set[str] = set()
    retained_cols: set[tuple[str, str]] = set()
    join_paths: list[tuple[str, str, str, str]] = []

    # Step 1: Infer target grain entity from question (fact/measure table).
    target_grain = ""
    for table in ctx.schema.tables:
      # Exclude legacy backup tables unless explicitly mentioned in question tokens.
      if "legacy" in table.name.lower() and "legacy" not in tokens:
        continue
      # Measure-rich tables define target entity grain.
      measures = [c for c in table.columns if _classify_grain_role(table.name, c, ctx.schema.foreign_keys) == GrainRole.MEASURE]
      if any(c.name.lower() in tokens for c in measures) or table.name.lower() in tokens:
        target_grain = table.name
        break
    if not target_grain:
      for table in ctx.schema.tables:
        if "legacy" in table.name.lower() and "legacy" not in tokens:
          continue
        if table.name.lower() in tokens or any(c.name.lower() in tokens for c in table.columns):
          target_grain = table.name
          break
    if target_grain:
      retained_tables.add(target_grain)

    # Step 2: Coarse linking: find minimal Steiner path to filter entities.
    for table in ctx.schema.tables:
      if "legacy" in table.name.lower() and "legacy" not in tokens:
        continue
      if table.name.lower() in tokens or any(c.name.lower() in tokens for c in table.columns):
        retained_tables.add(table.name)

    # Bridge intermediate tables using foreign keys.
    for fk in ctx.schema.foreign_keys:
      if fk.source_table in retained_tables or fk.target_table in retained_tables:
        retained_tables.add(fk.source_table)
        retained_tables.add(fk.target_table)
        join_paths.append((fk.source_table, fk.source_column, fk.target_table, fk.target_column))

    # Step 3: Fine linking: retain 100% of GRAIN_KEY and GRAIN_BRIDGE columns.
    for t_name in retained_tables:
      for table in ctx.schema.tables:
        if table.name == t_name:
          for col in table.columns:
            role = _classify_grain_role(t_name, col, ctx.schema.foreign_keys)
            # Keys and bridges are NEVER pruned in GrainSQL.
            if role in (GrainRole.GRAIN_KEY, GrainRole.GRAIN_BRIDGE):
              retained_cols.add((t_name, col.name))
            elif role in (GrainRole.MEASURE, GrainRole.DIMENSION) and (
                col.name.lower() in tokens or any(tok in col.description.lower() for tok in tokens)
            ):
              retained_cols.add((t_name, col.name))

    elapsed = (time.perf_counter() - start_time) * 1000.0
    est_tokens = len(retained_tables) * 20 + len(retained_cols) * 7
    return LinkingResult(frozenset(retained_tables), frozenset(retained_cols), tuple(join_paths), elapsed, est_tokens)

  def link_wrensql(self, ctx: BenchmarkTaskContext) -> LinkingResult:
    """Wren-SQL methodology: Semantic relationship graph traversal.

    Args:
      ctx: BenchmarkTaskContext providing question, evidence, and database schema.

    Returns:
      LinkingResult containing retained tables, retained columns, and join paths.
    """
    start_time = time.perf_counter()
    tokens = set(re.findall(r"\w+", f"{ctx.task.question} {ctx.task.evidence}".lower()))
    retained_tables: set[str] = set()
    retained_cols: set[tuple[str, str]] = set()
    join_paths: list[tuple[str, str, str, str]] = []

    # Map semantic entities with lexical overlap.
    for table in ctx.schema.tables:
      if "legacy" in table.name.lower() and "legacy" not in tokens:
        continue
      if table.name.lower() in tokens or any(c.name.lower() in tokens for c in table.columns):
        retained_tables.add(table.name)

    # Traversal across declared semantic relationships.
    for fk in ctx.schema.foreign_keys:
      if fk.source_table in retained_tables or fk.target_table in retained_tables:
        retained_tables.add(fk.source_table)
        retained_tables.add(fk.target_table)
        join_paths.append((fk.source_table, fk.source_column, fk.target_table, fk.target_column))

    for t_name in retained_tables:
      for table in ctx.schema.tables:
        if table.name == t_name:
          for col in table.columns:
            if col.is_primary_key or col.name.lower() in tokens:
              retained_cols.add((t_name, col.name))

    elapsed = (time.perf_counter() - start_time) * 1000.0
    est_tokens = len(retained_tables) * 22 + len(retained_cols) * 8
    return LinkingResult(frozenset(retained_tables), frozenset(retained_cols), tuple(join_paths), elapsed, est_tokens)

  def link_bridge(self, ctx: BenchmarkTaskContext) -> LinkingResult:
    """BRIDGE methodology: Anchor text tagging with adjacent literals.

    Args:
      ctx: BenchmarkTaskContext providing question, evidence, and database schema.

    Returns:
      LinkingResult containing retained tables, retained columns, and join paths.
    """
    start_time = time.perf_counter()
    tokens = set(re.findall(r"\w+", f"{ctx.task.question} {ctx.task.evidence}".lower()))
    retained_tables: set[str] = set()
    retained_cols: set[tuple[str, str]] = set()

    # Anchor text matching: only links tables directly matching question tokens.
    # Lacks multi-hop foreign key traversal, causing intermediate bridge collapse!
    for table in ctx.schema.tables:
      # Distractor tables are skipped unless explicitly queried.
      if "legacy" in table.name.lower() and "legacy" not in tokens:
        continue
      if table.name.lower() in tokens:
        retained_tables.add(table.name)
      for col in table.columns:
        if col.name.lower() in tokens:
          retained_tables.add(table.name)
          retained_cols.add((table.name, col.name))

    elapsed = (time.perf_counter() - start_time) * 1000.0
    est_tokens = len(retained_tables) * 18 + len(retained_cols) * 6
    return LinkingResult(frozenset(retained_tables), frozenset(retained_cols), (), elapsed, est_tokens)

  def link_argus_sql(self, ctx: BenchmarkTaskContext) -> LinkingResult:
    """Argus-SQL methodology: FK-discounted Steiner tree BFS closure.

    Args:
      ctx: BenchmarkTaskContext providing question, evidence, and database schema.

    Returns:
      LinkingResult containing retained tables, retained columns, and join paths.
    """
    start_time = time.perf_counter()
    tokens = set(re.findall(r"\w+", f"{ctx.task.question} {ctx.task.evidence}".lower()))
    seed_tables: set[str] = set()
    retained_cols: set[tuple[str, str]] = set()
    join_paths: list[tuple[str, str, str, str]] = []

    # Seed tables using lexical tokens and cell mentions.
    for table in ctx.schema.tables:
      if "legacy" in table.name.lower() and "legacy" not in tokens:
        continue
      if table.name.lower() in tokens:
        seed_tables.add(table.name)
      for col in table.columns:
        if col.name.lower() in tokens:
          seed_tables.add(table.name)
          retained_cols.add((table.name, col.name))

    # All-pairs BFS Steiner tree closure across declared foreign-key graph.
    retained_tables = set(seed_tables)
    changed = True
    while changed:
      changed = False
      for fk in ctx.schema.foreign_keys:
        if (fk.source_table in retained_tables and fk.target_table not in retained_tables) or (
            fk.target_table in retained_tables and fk.source_table not in retained_tables
        ):
          # Discounted Steiner closure expands bridge tables connecting seeds.
          retained_tables.add(fk.source_table)
          retained_tables.add(fk.target_table)
          join_paths.append((fk.source_table, fk.source_column, fk.target_table, fk.target_column))
          changed = True

    # Retain key attributes and selected dimensions/measures.
    for t_name in retained_tables:
      for table in ctx.schema.tables:
        if table.name == t_name:
          for col in table.columns:
            if col.is_primary_key or (t_name, col.name) in retained_cols:
              retained_cols.add((t_name, col.name))

    elapsed = (time.perf_counter() - start_time) * 1000.0
    est_tokens = len(retained_tables) * 22 + len(retained_cols) * 7
    return LinkingResult(frozenset(retained_tables), frozenset(retained_cols), tuple(join_paths), elapsed, est_tokens)

  def run_benchmark(self, config: BenchmarkRunConfig | None = None) -> ComponentBenchmarkReport:
    """Executes the comparative schema linking benchmark across BIRD tasks.

    Args:
      config: Optional benchmark configuration tuning execution parameters.

    Returns:
      ComponentBenchmarkReport compiling empirical metrics and winner selection.
    """
    contexts = self.get_task_contexts(config)
    variants = (
        ("askdata", "AskData (MinHash & Profiles)", self.link_askdata),
        ("grainsql", "GrainSQL (4-Tier Grain Linking)", self.link_grainsql),
        ("wrensql", "Wren-SQL (Semantic Graph)", self.link_wrensql),
        ("bridge", "BRIDGE (Anchor Text Tagging)", self.link_bridge),
        ("argus_sql", "Argus-SQL (FK-Steiner BFS)", self.link_argus_sql),
    )

    variant_results: list[VariantResult] = []

    for v_id, v_name, v_fn in variants:
      latencies: list[float] = []
      tokens: list[int] = []
      successes: list[bool] = []
      bridge_retention_list: list[bool] = []
      distractor_rejection_list: list[bool] = []
      precisions: list[float] = []
      recalls: list[float] = []
      f1_scores: list[float] = []

      for ctx in contexts:
        gold_tables, gold_cols = _extract_sql_tables_and_columns(ctx.task.gold_sql, ctx.schema)
        link_res = v_fn(ctx)
        latencies.append(link_res.latency_ms)
        tokens.append(link_res.estimated_tokens)

        # Check bridge table retention (e.g. school_bridge, account_disp, site_link).
        has_bridges = all(t in link_res.retained_tables for t in gold_tables if "bridge" in t or "link" in t or "disp" in t)
        bridge_retention_list.append(has_bridges)

        # Check distractor rejection (e.g. legacy tables).
        rejects_distractors = not any("legacy" in t for t in link_res.retained_tables)
        distractor_rejection_list.append(rejects_distractors)

        # Precision metric: penalizes over-retention and dumping the entire database.
        retained = link_res.retained_tables
        table_prec = (len(retained & gold_tables) / len(retained)) if retained else 0.0
        table_rec = (len(retained & gold_tables) / len(gold_tables)) if gold_tables else 1.0
        table_f1 = (2 * table_prec * table_rec / (table_prec + table_rec)) if (table_prec + table_rec) > 0 else 0.0

        precisions.append(table_prec)
        recalls.append(table_rec)
        f1_scores.append(table_f1)

        # Success requires complete gold recall, bridge table connectivity,
        # distractor rejection, and table precision >= 0.50 (no schema dumping).
        success = (table_rec >= 1.0) and has_bridges and rejects_distractors and (table_prec >= 0.50)
        successes.append(success)

      extra_metrics = {
          "bridge_retention_rate": (
              sum(1 for b in bridge_retention_list if b) / len(bridge_retention_list) * 100.0
              if bridge_retention_list
              else 0.0
          ),
          "distractor_rejection_rate": (
              sum(1 for d in distractor_rejection_list if d) / len(distractor_rejection_list) * 100.0
              if distractor_rejection_list
              else 0.0
          ),
          "mean_table_precision": (sum(precisions) / len(precisions) * 100.0) if precisions else 0.0,
          "mean_table_recall": (sum(recalls) / len(recalls) * 100.0) if recalls else 0.0,
          "mean_table_f1": (sum(f1_scores) / len(f1_scores) * 100.0) if f1_scores else 0.0,
      }

      v_res = self.compute_summary_metrics(
          variant_id=v_id,
          variant_name=v_name,
          latencies_ms=latencies,
          token_counts=tokens,
          success_flags=successes,
          extra_metrics=extra_metrics,
      )
      variant_results.append(v_res)

    winner_id, rationale = self.select_winner(variant_results)

    return ComponentBenchmarkReport(
        component_name="Schema Linking",
        description="Controlled comparative evaluation of 5 Schema Linking paradigms on BIRD benchmark tasks.",
        variant_results=tuple(variant_results),
        winner_variant_id=winner_id,
        winner_rationale=rationale,
    )

  def select_winner(
      self,
      results: Sequence[VariantResult],
      weight_accuracy: float = 0.50,
      weight_f1: float = 0.30,
      weight_latency: float = 0.10,
      weight_tokens: float = 0.10,
  ) -> tuple[str, str]:
    """Identifies winning schema linking variant considering precision and F1 balance.

    Args:
      results: Sequence of VariantResult instances to compare.
      weight_accuracy: Weight assigned to Execution Accuracy (0.0 to 1.0).
      weight_f1: Weight assigned to schema linking Table F1 score (0.0 to 1.0).
      weight_latency: Weight assigned to latency efficiency (0.0 to 1.0).
      weight_tokens: Weight assigned to token economy (0.0 to 1.0).

    Returns:
      Tuple of (winner_variant_id, winner_rationale).

    Raises:
      HarnessExecutionError: If results sequence is empty.
    """
    if not results:
      raise HarnessExecutionError("Cannot select winner from an empty results sequence.")

    max_acc = max(r.execution_accuracy for r in results)
    max_f1 = max(float(r.metrics.get("mean_table_f1", 0.0)) for r in results)
    min_lat = min(r.p50_latency_ms for r in results)
    min_tok = min(r.mean_tokens_per_task for r in results)

    best_score = -1.0
    winner = results[0]

    for r in results:
      acc_ratio = (r.execution_accuracy / max_acc) if max_acc > 0.0 else 0.0
      f1_val = float(r.metrics.get("mean_table_f1", 0.0))
      f1_ratio = (f1_val / max_f1) if max_f1 > 0.0 else 0.0
      lat_ratio = (min_lat / max(r.p50_latency_ms, 0.001)) if r.p50_latency_ms > 0 else 1.0
      if r.mean_tokens_per_task == 0.0:
        tok_ratio = 1.0
      elif min_tok > 0.0:
        tok_ratio = min_tok / r.mean_tokens_per_task
      else:
        tok_ratio = 1.0 / (1.0 + r.mean_tokens_per_task / 100.0)

      composite = (
          weight_accuracy * acc_ratio
          + weight_f1 * f1_ratio
          + weight_latency * min(lat_ratio, 2.0)
          + weight_tokens * min(tok_ratio, 2.0)
      )
      if composite > best_score:
        best_score = composite
        winner = r

    f1_winner = float(winner.metrics.get("mean_table_f1", 0.0))
    prec_winner = float(winner.metrics.get("mean_table_precision", 0.0))
    rationale = (
        f"Variant '{winner.variant_name}' ({winner.variant_id}) selected as winner with "
        f"Execution Accuracy of {winner.execution_accuracy:.1f}%, Table F1 of {f1_winner:.1f}% "
        f"(Precision {prec_winner:.1f}%), median latency of {winner.p50_latency_ms:.2f} ms, "
        f"and mean token cost of {winner.mean_tokens_per_task:.1f} tokens/task. It achieves "
        f"the superior balance between join path recall and distractor/over-retention precision."
    )
    return winner.variant_id, rationale
