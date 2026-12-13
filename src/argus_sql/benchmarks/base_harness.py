"""Base component benchmark harness for Text-to-SQL agentic subsystems.

Provides execution sandbox management, standardized metric computation,
latency/token profiling, and Pareto-optimal winner selection across algorithmic
variants evaluated against BIRD-SQL databases.
"""

from collections.abc import Sequence
import logging
import math
import os
import pathlib
import re
import tempfile
import time

from argus_sql.benchmarks.exceptions import DatabaseMaterializationError
from argus_sql.benchmarks.exceptions import HarnessExecutionError
from argus_sql.benchmarks.types import BenchmarkRunConfig
from argus_sql.benchmarks.types import BenchmarkTaskContext
from argus_sql.benchmarks.types import ComponentBenchmarkReport
from argus_sql.benchmarks.types import VariantResult
from argus_sql.contracts.types import DatabaseSchema
from argus_sql.contracts.types import ExecutionOutcome
from argus_sql.contracts.types import NLQueryTask
from argus_sql.evaluation.mini_bird_databases import materialize_mini_bird_databases
from argus_sql.evaluation.mini_bird_tasks import build_mini_bird_clean_tasks
from argus_sql.evaluation.mini_bird_tasks import build_voice_bird_tasks
from argus_sql.sandbox.sqlite_sandbox import SQLiteReadOnlySandbox
from argus_sql.sandbox.types import SandboxPolicy

# Module-level logger following Google Python Style Guide conventions.
_LOGGER = logging.getLogger(__name__)


def _compare_cells(pred_val: object, gold_val: object) -> bool:
  """Compares two cell values with IEEE-754 floating-point tolerance."""
  # Exact identity or None equality matches immediately.
  if pred_val == gold_val:
    return True
  # Allow None matching across disparate null representations.
  if pred_val is None or gold_val is None:
    return False
  # Perform bounded float comparison to guard against floating-point drift.
  if isinstance(pred_val, (int, float)) and isinstance(gold_val, (int, float)):
    try:
      return math.isclose(float(pred_val), float(gold_val), rel_tol=1e-3, abs_tol=1e-4)
    except (ValueError, OverflowError):
      return False
  # Fall back to stripped string representation comparison.
  return str(pred_val).strip() == str(gold_val).strip()


def _compare_rows(
    pred_rows: Sequence[tuple[object, ...]],
    gold_rows: Sequence[tuple[object, ...]],
) -> bool:
  """Compares row sets with order-insensitive multiset equivalence."""
  # Quick row count check before detailed combinatorial row comparison.
  if len(pred_rows) != len(gold_rows):
    return False
  # If empty, both match vacuously.
  if not pred_rows and not gold_rows:
    return True
  # Check direct order-preserving row equality first.
  direct_match = True
  for p_row, g_row in zip(pred_rows, gold_rows):
    if len(p_row) != len(g_row) or not all(_compare_cells(p, g) for p, g in zip(p_row, g_row)):
      direct_match = False
      break
  if direct_match:
    return True

  # Fall back to multiset row matching when query ordering was not constrained.
  unmatched_gold = list(gold_rows)
  for p_row in pred_rows:
    matched_idx = -1
    for idx, g_row in enumerate(unmatched_gold):
      if len(p_row) == len(g_row) and all(_compare_cells(p, g) for p, g in zip(p_row, g_row)):
        matched_idx = idx
        break
    if matched_idx >= 0:
      unmatched_gold.pop(matched_idx)
    else:
      return False
  return len(unmatched_gold) == 0


def _extract_sql_tables_and_columns(
    sql: str, schema: DatabaseSchema
) -> tuple[frozenset[str], frozenset[tuple[str, str]]]:
  """Extracts referenced table and column identifiers from a SQL statement.

  Args:
    sql: Target SQL query string.
    schema: Relational schema to ground identifiers against.

  Returns:
    Tuple of (frozenset of table names, frozenset of (table_name, column_name) pairs).
  """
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


class BaseComponentHarness:
  """Abstract base harness for isolated Text-to-SQL component benchmarking.

  Integrates SQLiteReadOnlySandbox execution, latency/token profiling,
  and Pareto-optimal winner selection across competitive algorithmic paradigms.
  """

  def __init__(self, sandbox: SQLiteReadOnlySandbox | None = None) -> None:
    """Initializes the base harness with an optional shared sandbox adapter.

    Args:
      sandbox: Optional shared SQLiteReadOnlySandbox instance.
    """
    # Cache sandbox reference or initialize lazily during execution.
    self._sandbox = sandbox
    self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
    self._schemas: dict[str, DatabaseSchema] = {}
    self._db_paths: dict[str, pathlib.Path] = {}

  def setup_databases(self) -> tuple[dict[str, DatabaseSchema], dict[str, pathlib.Path]]:
    """Materializes clean-room SQLite databases in an isolated directory.

    Returns:
      Tuple of (schemas_by_db_id, paths_by_db_id).

    Raises:
      DatabaseMaterializationError: If materializing SQLite databases fails.
    """
    if self._schemas and self._db_paths:
      return self._schemas, self._db_paths
    try:
      # Use temporary directory to keep benchmark executions hermetic and isolated.
      self._temp_dir = tempfile.TemporaryDirectory(prefix="argus_benchmark_")
      target_dir = pathlib.Path(self._temp_dir.name)
      schemas, paths = materialize_mini_bird_databases(target_dir)
      self._schemas = schemas
      self._db_paths = paths
      _LOGGER.info("Materialized %d benchmark databases in %s", len(paths), target_dir)
      return self._schemas, self._db_paths
    except Exception as err:
      _LOGGER.error("Failed materializing benchmark databases: %s", err)
      raise DatabaseMaterializationError(f"Database materialization failed: {err}") from err

  def teardown(self) -> None:
    """Cleans up transient database files and allocated sandbox resources."""
    if self._temp_dir is not None:
      try:
        self._temp_dir.cleanup()
      except OSError as err:
        _LOGGER.warning("Failed cleaning up benchmark temporary directory: %s", err)
      self._temp_dir = None
      self._schemas.clear()
      self._db_paths.clear()

  def get_task_contexts(
      self,
      config: BenchmarkRunConfig | None = None,
  ) -> tuple[BenchmarkTaskContext, ...]:
    """Prepares stratified benchmark tasks with materialized schema contexts.

    Args:
      config: Optional benchmark configuration controlling task selection.

    Returns:
      Tuple of BenchmarkTaskContext instances ready for variant evaluation.
    """
    cfg = config or BenchmarkRunConfig()
    schemas, paths = self.setup_databases()

    # Collect clean tasks and optionally spoken Voice-BIRD perturbed tasks.
    tasks: list[NLQueryTask] = list(build_mini_bird_clean_tasks())
    if cfg.enable_voice_perturbations:
      tasks.extend(build_voice_bird_tasks())

    # Apply task count limits if specified in the run configuration.
    if cfg.max_tasks is not None and cfg.max_tasks > 0:
      tasks = tasks[: cfg.max_tasks]

    contexts: list[BenchmarkTaskContext] = []
    for task in tasks:
      schema = schemas.get(task.db_id)
      db_path = paths.get(task.db_id)
      if schema is not None and db_path is not None:
        contexts.append(BenchmarkTaskContext(task=task, schema=schema, db_path=db_path))

    return tuple(contexts)

  def execute_sql(self, db_path: pathlib.Path, sql: str) -> ExecutionOutcome:
    """Executes a SQL statement strictly inside SQLiteReadOnlySandbox.

    Args:
      db_path: Path to the target SQLite database file.
      sql: SQL query string to evaluate.

    Returns:
      ExecutionOutcome capturing success status, rows, execution time, and errors.
    """
    # Initialize sandbox with parent directory containment if not already set.
    if self._sandbox is None:
      policy = SandboxPolicy(allowed_db_root=db_path.parent.resolve())
      self._sandbox = SQLiteReadOnlySandbox(policy)
    sandbox = self._sandbox
    start_time = time.perf_counter()
    try:
      # Execute query through sandbox with C-level authorizer and read-only mode.
      outcome = sandbox.execute(db_path, sql)
      return outcome
    except Exception as err:
      latency = (time.perf_counter() - start_time) * 1000.0
      _LOGGER.warning("Sandbox execution raised exception for query '%s': %s", sql, err)
      return ExecutionOutcome(
          succeeded=False,
          error_message=str(err),
          execution_time_ms=latency,
          row_count=0,
          rows=(),
          column_names=(),
      )

  def evaluate_execution_accuracy(
      self,
      predicted_outcome: ExecutionOutcome,
      gold_outcome: ExecutionOutcome,
  ) -> bool:
    """Determines whether a predicted execution matches the ground-truth outcome.

    Args:
      predicted_outcome: Sandbox outcome of the synthesized candidate SQL.
      gold_outcome: Sandbox outcome of the reference ground-truth SQL.

    Returns:
      True if predicted rows match gold rows within numerical tolerances.
    """
    # If gold execution itself failed, the task cannot be reliably judged.
    if not gold_outcome.succeeded:
      return False
    # If prediction raised an error or timed out, it is inaccurate.
    if not predicted_outcome.succeeded:
      return False
    # Compare result row multisets with IEEE-754 tolerance on floats.
    return _compare_rows(predicted_outcome.rows, gold_outcome.rows)

  def compute_summary_metrics(
      self,
      variant_id: str,
      variant_name: str,
      latencies_ms: Sequence[float],
      token_counts: Sequence[int],
      success_flags: Sequence[bool],
      extra_metrics: dict[str, float] | None = None,
      details: dict[str, object] | None = None,
  ) -> VariantResult:
    """Standardizes latency percentiles, token usage, and EX into a VariantResult.

    Args:
      variant_id: Short unique identifier for the variant.
      variant_name: Descriptive human-readable variant title.
      latencies_ms: Sequence of wall-clock latencies in milliseconds.
      token_counts: Sequence of token counts consumed across tasks.
      success_flags: Sequence of booleans indicating execution accuracy.
      extra_metrics: Optional dictionary of fine-grained component metrics.
      details: Optional dictionary of forensic debug observations.

    Returns:
      Constructed VariantResult record.
    """
    total = len(success_flags)
    successful = sum(1 for s in success_flags if s)
    accuracy = (successful / total * 100.0) if total > 0 else 0.0

    # Compute mean and p50 (median) latency metrics deterministically.
    sorted_latencies = sorted(latencies_ms) if latencies_ms else [0.0]
    mean_lat = sum(sorted_latencies) / max(len(sorted_latencies), 1)
    p50_idx = len(sorted_latencies) // 2
    p50_lat = sorted_latencies[p50_idx]

    total_tokens = sum(token_counts)
    mean_tokens = total_tokens / max(total, 1)

    merged_metrics = dict(extra_metrics or {})
    merged_metrics["ex_accuracy"] = accuracy
    merged_metrics["p50_latency_ms"] = p50_lat
    merged_metrics["mean_latency_ms"] = mean_lat
    merged_metrics["mean_tokens"] = mean_tokens

    return VariantResult(
        variant_id=variant_id,
        variant_name=variant_name,
        total_tasks=total,
        successful_tasks=successful,
        execution_accuracy=accuracy,
        mean_latency_ms=mean_lat,
        p50_latency_ms=p50_lat,
        total_tokens=total_tokens,
        mean_tokens_per_task=mean_tokens,
        metrics=merged_metrics,
        details=details or {},
    )

  def select_winner(
      self,
      results: Sequence[VariantResult],
      weight_accuracy: float = 0.80,
      weight_latency: float = 0.10,
      weight_tokens: float = 0.10,
  ) -> tuple[str, str]:
    """Identifies the Pareto-optimal winning variant using multi-criteria scoring.

    Args:
      results: Sequence of VariantResult instances to compare.
      weight_accuracy: Weight assigned to Execution Accuracy (0.0 to 1.0).
      weight_latency: Weight assigned to latency efficiency (0.0 to 1.0).
      weight_tokens: Weight assigned to token economy (0.0 to 1.0).

    Returns:
      Tuple of (winner_variant_id, winner_rationale).

    Raises:
      HarnessExecutionError: If results sequence is empty.
    """
    if not results:
      raise HarnessExecutionError("Cannot select winner from an empty results sequence.")

    # Find benchmark extrema for min-max feature normalization.
    max_acc = max(r.execution_accuracy for r in results)
    min_lat = min(r.p50_latency_ms for r in results)
    min_tok = min(r.mean_tokens_per_task for r in results)

    best_score = -1.0
    winner = results[0]

    # Evaluate composite Pareto score across accuracy, latency, and token cost.
    for r in results:
      # Accuracy ratio relative to the top performer.
      acc_ratio = (r.execution_accuracy / max_acc) if max_acc > 0.0 else 0.0
      # Inverse ratio for latency (lower latency produces higher score).
      lat_ratio = (min_lat / max(r.p50_latency_ms, 0.001)) if r.p50_latency_ms > 0 else 1.0
      # Inverse ratio for token consumption (lower tokens produces higher score).
      if r.mean_tokens_per_task == 0.0:
        tok_ratio = 1.0
      elif min_tok > 0.0:
        tok_ratio = min_tok / r.mean_tokens_per_task
      else:
        tok_ratio = 1.0 / (1.0 + r.mean_tokens_per_task / 100.0)

      composite = (
          weight_accuracy * acc_ratio
          + weight_latency * min(lat_ratio, 2.0)
          + weight_tokens * min(tok_ratio, 2.0)
      )
      if composite > best_score:
        best_score = composite
        winner = r

    # Formulate explicit scientific rationale supporting the winner selection.
    rationale = (
        f"Variant '{winner.variant_name}' ({winner.variant_id}) selected as winner with "
        f"Execution Accuracy of {winner.execution_accuracy:.1f}%, median latency of "
        f"{winner.p50_latency_ms:.2f} ms, and mean token cost of "
        f"{winner.mean_tokens_per_task:.1f} tokens/task. It achieves the superior Pareto "
        f"frontier balance between task accuracy and operational overhead."
    )
    return winner.variant_id, rationale
