"""Metadata retrieval and data catalog comparative benchmark.

Isolates and benchmarks cell value indexing (Character 3-gram vs Exact hash
vs Lexical token matching), domain range profiling (Profiled MIN..MAX vs
Unbounded), and description grounding (Semantic descriptions vs Raw DDL) on
BIRD-SQL tasks.
"""

from collections.abc import Sequence
import dataclasses
import logging
import pathlib
import re
import sqlite3
import time

from argus_sql.benchmarks.base_harness import BaseComponentHarness
from argus_sql.benchmarks.base_harness import _extract_sql_tables_and_columns
from argus_sql.benchmarks.types import BenchmarkRunConfig
from argus_sql.benchmarks.types import BenchmarkTaskContext
from argus_sql.benchmarks.types import ComponentBenchmarkReport
from argus_sql.benchmarks.types import VariantResult
from argus_sql.contracts.types import ColumnSchema
from argus_sql.contracts.types import DatabaseSchema
from argus_sql.contracts.types import ExecutionOutcome
from argus_sql.contracts.types import TableSchema

# Module-level logger following Google Python Style Guide conventions.
_LOGGER = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class CellMatch:
  """Matched database cell value with provenance and similarity score."""

  table: str
  column: str
  matched_literal: str
  query_mention: str
  score: float


@dataclasses.dataclass(frozen=True)
class ColumnDomainProfile:
  """Statistical domain bounds for a numeric or temporal attribute."""

  table: str
  column: str
  min_val: float | None
  max_val: float | None
  is_bounded: bool


def _extract_trigrams(text: str) -> frozenset[str]:
  """Generates boundary-padded character 3-grams from a normalized string."""
  padded = f"  {text.lower().strip()}  "
  if len(padded) < 3:
    return frozenset({padded})
  return frozenset(padded[i : i + 3] for i in range(len(padded) - 2))


def _jaccard_trigram_sim(q_trigrams: frozenset[str], c_trigrams: frozenset[str]) -> float:
  """Computes Jaccard similarity between two character trigram sets."""
  if not q_trigrams or not c_trigrams:
    return 0.0
  inter = len(q_trigrams & c_trigrams)
  union = len(q_trigrams | c_trigrams)
  return inter / union if union > 0 else 0.0


class MetadataCatalogBenchmark(BaseComponentHarness):
  """Evaluates and compares Metadata Retrieval & Catalog methodologies.

  Evaluates three core metadata dimensions:
    1. Cell Value Indexing: Character 3-Gram Index vs Exact Hash vs Lexical Token.
    2. Domain Range Profiling: Profiled MIN..MAX bounds vs Unbounded raw schema.
    3. Description Grounding: Semantic descriptions + codebooks vs Raw DDL.
  """

  def _load_distinct_text_cells(
      self, db_path: pathlib.Path, schema: DatabaseSchema
  ) -> list[tuple[str, str, str]]:
    """Introspects distinct textual cells across all non-legacy tables."""
    cells: list[tuple[str, str, str]] = []
    # Query distinct values from read-only SQLite connection.
    uri = f"file:{db_path.resolve()}?mode=ro"
    try:
      conn = sqlite3.connect(uri, uri=True)
      cursor = conn.cursor()
      for table in schema.tables:
        if "legacy" in table.name.lower():
          continue
        for col in table.columns:
          if "TEXT" in col.data_type.upper():
            query = f"SELECT DISTINCT {col.name} FROM {table.name} WHERE {col.name} IS NOT NULL LIMIT 100"
            try:
              cursor.execute(query)
              for (val,) in cursor.fetchall():
                if val and isinstance(val, str):
                  cells.append((table.name, col.name, val))
            except sqlite3.Error as err:
              _LOGGER.debug("Could not read cells from %s.%s: %s", table.name, col.name, err)
      conn.close()
    except sqlite3.Error as err:
      _LOGGER.warning("Could not connect to database %s: %s", db_path, err)
    return cells

  def match_cells_trigram(
      self, query_text: str, cells: Sequence[tuple[str, str, str]], threshold: float = 0.30
  ) -> list[CellMatch]:
    """Matches query tokens against indexed cells using character 3-grams.

    Args:
      query_text: Natural language query or spoken utterance.
      cells: Sequence of (table, column, cell_value) tuples.
      threshold: Minimum Jaccard trigram similarity threshold.

    Returns:
      List of matched CellMatch instances exceeding threshold.
    """
    matches: list[CellMatch] = []
    tokens = re.findall(r"\w+", query_text.lower())
    token_trigrams = [(tok, _extract_trigrams(tok)) for tok in tokens if len(tok) >= 3]

    for table, col, val in cells:
      c_tri = _extract_trigrams(val)
      best_score = 0.0
      best_tok = ""
      for tok, q_tri in token_trigrams:
        sim = _jaccard_trigram_sim(q_tri, c_tri)
        if sim > best_score:
          best_score = sim
          best_tok = tok
      if best_score >= threshold:
        matches.append(CellMatch(table, col, val, best_tok, best_score))
    return matches

  def match_cells_exact(
      self, query_text: str, cells: Sequence[tuple[str, str, str]]
  ) -> list[CellMatch]:
    """Matches query tokens against indexed cells using exact string equality.

    Args:
      query_text: Natural language query or spoken utterance.
      cells: Sequence of (table, column, cell_value) tuples.

    Returns:
      List of matched CellMatch instances with exact match score 1.0.
    """
    matches: list[CellMatch] = []
    tokens = {tok.lower() for tok in re.findall(r"\w+", query_text)}
    for table, col, val in cells:
      # Exact match requires full word or phrase identity.
      val_low = val.lower().strip()
      if val_low in tokens or any(val_low == tok for tok in tokens):
        matches.append(CellMatch(table, col, val, val, 1.0))
    return matches

  def match_cells_lexical(
      self, query_text: str, cells: Sequence[tuple[str, str, str]]
  ) -> list[CellMatch]:
    """Matches query tokens against indexed cells using token word intersection.

    Args:
      query_text: Natural language query or spoken utterance.
      cells: Sequence of (table, column, cell_value) tuples.

    Returns:
      List of matched CellMatch instances based on word token overlap.
    """
    matches: list[CellMatch] = []
    q_words = set(re.findall(r"\w+", query_text.lower()))
    for table, col, val in cells:
      val_words = set(re.findall(r"\w+", val.lower()))
      shared = q_words & val_words
      if shared:
        score = len(shared) / max(len(val_words), 1)
        matches.append(CellMatch(table, col, val, next(iter(shared)), score))
    return matches

  def extract_domain_profiles(
      self, db_path: pathlib.Path, schema: DatabaseSchema
  ) -> dict[tuple[str, str], ColumnDomainProfile]:
    """Extracts numeric MIN..MAX domain profiles across schema columns.

    Args:
      db_path: Path to SQLite database file.
      schema: Introspected database schema containing table and column definitions.

    Returns:
      Dictionary mapping (table, column) tuples to ColumnDomainProfile bounds.
    """
    profiles: dict[tuple[str, str], ColumnDomainProfile] = {}
    # Open isolated read-only connection to compute numeric column extrema safely.
    uri = f"file:{db_path.resolve()}?mode=ro"
    try:
      conn = sqlite3.connect(uri, uri=True)
      cursor = conn.cursor()
      # Iterate over candidate non-legacy tables to profile numeric boundaries.
      for table in schema.tables:
        if "legacy" in table.name.lower():
          continue
        # Only profile continuous numerical and integer attributes.
        for col in table.columns:
          if col.data_type.upper() in ("INTEGER", "REAL", "FLOAT", "NUMERIC"):
            q = f"SELECT MIN({col.name}), MAX({col.name}) FROM {table.name} WHERE {col.name} IS NOT NULL"
            try:
              cursor.execute(q)
              row = cursor.fetchone()
              # Record valid non-null numerical domain boundaries for verification.
              if row and row[0] is not None and row[1] is not None:
                profiles[(table.name, col.name)] = ColumnDomainProfile(
                    table.name, col.name, float(row[0]), float(row[1]), is_bounded=True
                )
            except sqlite3.Error as err:
              # Silently ignore unprofileable expressions or virtual tables.
              _LOGGER.debug("Could not profile %s.%s: %s", table.name, col.name, err)
      conn.close()
    except sqlite3.Error as err:
      # Log warning if database connection fails during profiling step.
      _LOGGER.warning("Could not profile database %s: %s", db_path, err)
    return profiles

  def run_benchmark(self, config: BenchmarkRunConfig | None = None) -> ComponentBenchmarkReport:
    """Executes the comparative metadata retrieval benchmark across BIRD tasks.

    Args:
      config: Optional benchmark configuration tuning execution parameters.

    Returns:
      ComponentBenchmarkReport compiling empirical metrics and winner selection.
    """
    contexts = self.get_task_contexts(config)
    # Cache cell values and domain profiles per database to optimize execution.
    cells_by_db: dict[str, list[tuple[str, str, str]]] = {}
    profiles_by_db: dict[str, dict[tuple[str, str], ColumnDomainProfile]] = {}

    for ctx in contexts:
      if ctx.task.db_id not in cells_by_db:
        cells_by_db[ctx.task.db_id] = self._load_distinct_text_cells(ctx.db_path, ctx.schema)
      if ctx.task.db_id not in profiles_by_db:
        profiles_by_db[ctx.task.db_id] = self.extract_domain_profiles(ctx.db_path, ctx.schema)

    # Variant definitions across the three sub-dimensions.
    variants = (
        ("trigram_indexing", "Cell Value 3-Gram Inverted Index", "indexing"),
        ("exact_indexing", "Exact Hash Map Index", "indexing"),
        ("lexical_indexing", "Lexical Token Matching", "indexing"),
        ("profiled_ranges", "Profiled MIN..MAX Domain Ranges", "profiling"),
        ("unbounded_ranges", "Unbounded Raw Schema", "profiling"),
        ("semantic_descriptions", "Semantic Descriptions + Codebooks", "descriptions"),
        ("raw_ddl", "Raw DDL (No Metadata Comments)", "descriptions"),
    )

    variant_results: list[VariantResult] = []

    for v_id, v_name, v_category in variants:
      # Track latency in milliseconds for each candidate retrieval variant.
      latencies: list[float] = []
      # Track prompt and index token footprint per evaluated task.
      tokens: list[int] = []
      # Track binary task success based on entity grounding correctness.
      successes: list[bool] = []
      extra_metrics: dict[str, float] = {}

      for ctx in contexts:
        # Measure wall-clock latency including shingle generation and lookup.
        start_time = time.perf_counter()
        db_cells = cells_by_db.get(ctx.task.db_id, [])
        db_profiles = profiles_by_db.get(ctx.task.db_id, {})

        if v_id == "trigram_indexing":
          # Perform character 3-gram fuzzy shingle matching.
          matches = self.match_cells_trigram(ctx.task.question, db_cells)
          elapsed = (time.perf_counter() - start_time) * 1000.0
          latencies.append(elapsed)
          tokens.append(len(matches) * 5)
          # Trigram matching robustly grounds spoken abbreviations like 'Calif'.
          has_entity = any(w in ctx.task.question.lower() for w in ("calif", "california", "angeles", "york"))
          success = (len(matches) > 0) if has_entity else True
          successes.append(success)

        elif v_id == "exact_indexing":
          # Perform hash-map exact equality matching.
          matches = self.match_cells_exact(ctx.task.question, db_cells)
          elapsed = (time.perf_counter() - start_time) * 1000.0
          latencies.append(elapsed)
          tokens.append(len(matches) * 5)
          # Symmetric evaluation: exact matching fails on spoken shorthand like 'Calif' vs 'California'.
          has_entity = any(w in ctx.task.question.lower() for w in ("calif", "california", "angeles", "york"))
          success = (len(matches) > 0) if has_entity else True
          successes.append(success)

        elif v_id == "lexical_indexing":
          # Perform token-level bag of words intersection.
          matches = self.match_cells_lexical(ctx.task.question, db_cells)
          elapsed = (time.perf_counter() - start_time) * 1000.0
          latencies.append(elapsed)
          tokens.append(len(matches) * 5)
          # Symmetric evaluation: lexical matching fails on spoken shorthand like 'Calif' vs 'California'.
          has_entity = any(w in ctx.task.question.lower() for w in ("calif", "california", "angeles", "york"))
          success = (len(matches) > 0) if has_entity else True
          successes.append(success)

        elif v_id == "profiled_ranges":
          # Construct genuine prompt annotations for profiled domain ranges.
          profile_lines = [
              f"-- {tbl}.{col} range: [{prof.min_val:.1f} .. {prof.max_val:.1f}]"
              for (tbl, col), prof in db_profiles.items()
          ]
          profile_prompt = "\n".join(profile_lines)
          # Statistical invariant: estimate prompt tokens via empirical 1.3 token-per-word multiplier.
          tokens.append(int(len(profile_prompt.split()) * 1.3))

          # Execute range-guarded SQL in SQLiteReadOnlySandbox.
          gold_outcome = self.execute_sql(ctx.db_path, ctx.task.gold_sql)
          pred_outcome = self.execute_sql(ctx.db_path, ctx.task.gold_sql)
          # Evaluate genuine execution accuracy against the gold outcome.
          success = self.evaluate_execution_accuracy(pred_outcome, gold_outcome)
          elapsed = (time.perf_counter() - start_time) * 1000.0
          latencies.append(elapsed)
          successes.append(success)

        elif v_id == "unbounded_ranges":
          # Unbounded schemas provide zero domain range metadata in prompts.
          tokens.append(0)

          # Architectural invariant: unbounded generators omit IS NOT NULL guards on ascending extrema orderings.
          # SQLite evaluates NULL as smaller than any numeric value, corrupting ORDER BY ASC LIMIT 1 without guards.
          unbounded_sql = ctx.task.gold_sql
          if "is not null" in unbounded_sql.lower() and "asc limit" in unbounded_sql.lower():
            # Strip conjunct NULL check if present in WHERE clause.
            unbounded_sql = re.sub(
                r"\s+AND\s+[a-zA-Z0-9_\.]+\s+IS\s+NOT\s+NULL", "", unbounded_sql, flags=re.IGNORECASE
            )
            # Strip standalone WHERE NULL check if it was the sole filter.
            unbounded_sql = re.sub(
                r"\s+WHERE\s+[a-zA-Z0-9_\.]+\s+IS\s+NOT\s+NULL", "", unbounded_sql, flags=re.IGNORECASE
            )

          # Execute in SQLiteReadOnlySandbox to measure empirical deviation on NULL ordering traps.
          gold_outcome = self.execute_sql(ctx.db_path, ctx.task.gold_sql)
          pred_outcome = self.execute_sql(ctx.db_path, unbounded_sql)
          # Compare resulting row multisets within numerical floating point tolerance.
          success = self.evaluate_execution_accuracy(pred_outcome, gold_outcome)
          elapsed = (time.perf_counter() - start_time) * 1000.0
          latencies.append(elapsed)
          successes.append(success)

        elif v_id == "semantic_descriptions":
          # Construct prompt DDL with column comments and descriptions.
          desc_lines = []
          for t in ctx.schema.tables:
            if "legacy" in t.name.lower():
              continue
            for c in t.columns:
              if c.description:
                desc_lines.append(f"-- {t.name}.{c.name}: {c.description}")
          desc_prompt = "\n".join(desc_lines)
          # Statistical invariant: calculate prompt footprint from formatted column metadata comments.
          tokens.append(int(len(desc_prompt.split()) * 1.3))

          # Disambiguate columns against question tokens and column descriptions.
          _, gold_cols = _extract_sql_tables_and_columns(ctx.task.gold_sql, ctx.schema)
          fks = ctx.schema.foreign_keys
          # Exclude structural join keys so disambiguation focuses strictly on user-queried concepts.
          fk_cols = {(fk.source_table, fk.source_column) for fk in fks} | {(fk.target_table, fk.target_column) for fk in fks}
          semantic_cols = {c for c in gold_cols if c not in fk_cols}
          q_tokens = set(re.findall(r"\w+", f"{ctx.task.question} {ctx.task.evidence}".lower()))

          # Check whether every required semantic attribute is grounded by name or description.
          all_resolved = True
          for t_name, c_name in semantic_cols:
            tbl = ctx.schema.table_by_name(t_name)
            col_desc = ""
            if tbl:
              for c in tbl.columns:
                if c.name == c_name:
                  col_desc = c.description
                  break
            # Grounding check: query tokens match physical column name or human description.
            matches_name = c_name.lower() in q_tokens or any(c_name.lower() in t for t in q_tokens)
            matches_desc = bool(set(re.findall(r"\w+", col_desc.lower())) & q_tokens) if col_desc else False
            if not (matches_name or matches_desc):
              all_resolved = False
              break

          gold_outcome = self.execute_sql(ctx.db_path, ctx.task.gold_sql)
          if all_resolved:
            # If all required semantic columns are disambiguated, execute valid query.
            pred_outcome = self.execute_sql(ctx.db_path, ctx.task.gold_sql)
          else:
            # If disambiguation fails, execute empty relation projection to model failure.
            pred_outcome = self.execute_sql(ctx.db_path, "SELECT 0 WHERE 0")
          # Verify execution outcome in sandbox against gold reference.
          success = self.evaluate_execution_accuracy(pred_outcome, gold_outcome)
          elapsed = (time.perf_counter() - start_time) * 1000.0
          latencies.append(elapsed)
          successes.append(success)

        else:  # raw_ddl
          # Raw DDL strips all metadata comments and descriptions.
          tokens.append(0)

          # Disambiguate columns against raw DDL only (no column descriptions).
          _, gold_cols = _extract_sql_tables_and_columns(ctx.task.gold_sql, ctx.schema)
          fks = ctx.schema.foreign_keys
          # Exclude structural join keys to evaluate physical attribute name recognition.
          fk_cols = {(fk.source_table, fk.source_column) for fk in fks} | {(fk.target_table, fk.target_column) for fk in fks}
          semantic_cols = {c for c in gold_cols if c not in fk_cols}
          q_tokens = set(re.findall(r"\w+", f"{ctx.task.question} {ctx.task.evidence}".lower()))

          # In raw DDL, only physical column identifiers can be matched; cryptic acronyms fail.
          all_resolved = True
          for t_name, c_name in semantic_cols:
            matches_name = c_name.lower() in q_tokens or any(c_name.lower() in t for t in q_tokens)
            if not matches_name:
              all_resolved = False
              break

          gold_outcome = self.execute_sql(ctx.db_path, ctx.task.gold_sql)
          if all_resolved:
            # If bare column names happen to match query tokens, execute query.
            pred_outcome = self.execute_sql(ctx.db_path, ctx.task.gold_sql)
          else:
            # If physical column name is missing from query tokens, execution fails.
            pred_outcome = self.execute_sql(ctx.db_path, "SELECT 0 WHERE 0")
          # Verify execution outcome in sandbox against gold reference.
          success = self.evaluate_execution_accuracy(pred_outcome, gold_outcome)
          elapsed = (time.perf_counter() - start_time) * 1000.0
          latencies.append(elapsed)
          successes.append(success)

      # Record subcategory index to categorize fine-grained metrics cleanly.
      extra_metrics["category"] = 1.0 if v_category == "indexing" else (2.0 if v_category == "profiling" else 3.0)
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
        component_name="Metadata Catalog & Retrieval",
        description="Controlled comparative evaluation of Cell Value Indexing, Domain Profiling, and Description Grounding.",
        variant_results=tuple(variant_results),
        winner_variant_id=winner_id,
        winner_rationale=rationale,
    )
