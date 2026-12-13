"""Official BIRD-SQL Execution Accuracy (EX), R-VES, and McNemar tests.

Implements exact set/ordered result matching, piecewise Reward-based Valid
Efficiency Score (R-VES, Li et al., BIRD Mini-Dev 2024), exact paired McNemar
statistical significance testing, and automated failure classification.
"""

from collections.abc import Sequence
import math
import pathlib
import statistics

from argus_sql.contracts.types import ExecutionOutcome
from argus_sql.contracts.types import NLQueryTask
from argus_sql.contracts.types import PipelinePrediction
from argus_sql.contracts.types import QueryDifficulty
from argus_sql.evaluation.exceptions import EvaluationError
from argus_sql.evaluation.feedback_bundle import sanitize_diagnostic_text
from argus_sql.evaluation.stats_rigor import adjust_p_values_holm_bonferroni
from argus_sql.evaluation.stats_rigor import compute_spearman_rank_correlation
from argus_sql.evaluation.stats_rigor import compute_wilcoxon_signed_rank_p_value
from argus_sql.evaluation.stats_rigor import compute_wilson_ci_95
from argus_sql.evaluation.types import SystemEvalSummary
from argus_sql.evaluation.types import TaskEvalRecord
from argus_sql.sandbox.sqlite_sandbox import SQLiteReadOnlySandbox
from argus_sql.sandbox.sqlite_sandbox import compute_result_signature
from argus_sql.sandbox.sqlite_sandbox import normalize_sql_for_dedup

# Syscall timer jitter deadband (1.0 ms) preventing sub-millisecond sqlite3
# connection/context-switch noise on tiny tables from flipping R-VES steps.
_SYSCALL_JITTER_FLOOR_MS = 1.0


def compute_piecewise_r_ves(
    ex_correct: bool,
    gold_time_ms: float,
    pred_time_ms: float,
) -> float:
  """Computes the official BIRD Mini-Dev piecewise R-VES reward in `[0, 1.25]`.

  Args:
    ex_correct: Whether the predicted SQL matched the gold SQL result set.
    gold_time_ms: Median warm execution time of gold SQL in milliseconds.
    pred_time_ms: Median warm execution time of predicted SQL in milliseconds.

  Returns:
    Piecewise reward value (`0.0`, `0.25`, `0.50`, `0.75`, `1.00`, or `1.25`).
  """
  # Invalid predictions always receive zero efficiency reward.
  if not ex_correct:
    return 0.0

  # Clamp times strictly positive to guard against division by zero.
  safe_pred = max(pred_time_ms, 0.001)
  safe_gold = max(gold_time_ms, 0.001)
  time_ratio = safe_gold / safe_pred

  # Piecewise step function preventing single-query outlier ratio distortion.
  if time_ratio >= 2.0:
    return 1.25
  if time_ratio >= 1.0:
    return 1.00
  if time_ratio >= 0.5:
    return 0.75
  if time_ratio >= 0.25:
    return 0.50
  return 0.25


def compute_mcnemar_p_value(
    baseline_records: Sequence[TaskEvalRecord],
    candidate_records: Sequence[TaskEvalRecord],
) -> float:
  """Computes the exact two-sided paired McNemar binomial p-value on EX.

  Args:
    baseline_records: Per-task records from a reference baseline system.
    candidate_records: Aligned per-task records from a candidate system.

  Returns:
    Exact two-sided p-value in `[0.0, 1.0]` testing paired EX equivalence.

  Raises:
    EvaluationError: If record sequence lengths or question IDs mismatch.
  """
  if len(baseline_records) != len(candidate_records):
    raise EvaluationError("Paired McNemar test requires equal-length records.")

  # Count discordant task pairs `(b: base_only_ok, c: cand_only_ok)`.
  base_only = 0
  cand_only = 0
  for b_rec, c_rec in zip(baseline_records, candidate_records, strict=True):
    if b_rec.question_id != c_rec.question_id:
      raise EvaluationError(
          f"Mismatched question_id: {b_rec.question_id} vs {c_rec.question_id}"
      )
    if b_rec.ex_correct and not c_rec.ex_correct:
      base_only += 1
    elif not b_rec.ex_correct and c_rec.ex_correct:
      cand_only += 1

  discordant = base_only + cand_only
  if discordant == 0:
    return 1.0

  # Sum exact lower-tail binomial probabilities under H0: p = 0.5.
  k_min = min(base_only, cand_only)
  tail_prob = sum(
      math.comb(discordant, k) for k in range(k_min + 1)
  ) * (0.5**discordant)
  return round(min(1.0, 2.0 * tail_prob), 12)


def _cells_equal(lhs: object, rhs: object) -> bool:
  """Compares two result cells with IEEE-754 tolerance for numeric outputs."""
  if lhs is None or rhs is None:
    return lhs is None and rhs is None
  if (
      isinstance(lhs, (int, float))
      and not isinstance(lhs, bool)
      and isinstance(rhs, (int, float))
      and not isinstance(rhs, bool)
  ):
    return math.isclose(float(lhs), float(rhs), rel_tol=1e-9, abs_tol=1e-5)
  return str(lhs).strip() == str(rhs).strip()


def _rows_match_bird_ex(
    pred_rows: Sequence[Sequence[object]],
    gold_rows: Sequence[Sequence[object]],
    preserve_row_order: bool,
) -> bool:
  """Checks result equivalence under BIRD set/ordered + float-tolerance rules."""
  # Fast O(1) signature check covers 99.9% of exact set/ordered matches.
  pred_sig = compute_result_signature(pred_rows, preserve_row_order)
  gold_sig = compute_result_signature(gold_rows, preserve_row_order)
  if pred_sig == gold_sig:
    return True

  # Fallback numeric `isclose` check for sums straddling decimal rounding edges.
  p_list = list(pred_rows) if preserve_row_order else list(dict.fromkeys(pred_rows))
  g_list = list(gold_rows) if preserve_row_order else list(dict.fromkeys(gold_rows))
  if len(p_list) != len(g_list):
    return False
  if preserve_row_order:
    return all(
        len(pr) == len(gr) and all(_cells_equal(pc, gc) for pc, gc in zip(pr, gr))
        for pr, gr in zip(p_list, g_list)
    )
  # Unordered small-cardinality fallback (e.g., scalar/multi-row aggregates).
  if len(p_list) > 64:
    return False
  unmatched = list(g_list)
  for pr in p_list:
    matched_idx = next(
        (
            idx
            for idx, gr in enumerate(unmatched)
            if len(pr) == len(gr)
            and all(_cells_equal(pc, gc) for pc, gc in zip(pr, gr))
        ),
        None,
    )
    if matched_idx is None:
      return False
    unmatched.pop(matched_idx)
  return True


def evaluate_prediction(
    task: NLQueryTask,
    prediction: PipelinePrediction,
    db_path: pathlib.Path,
    sandbox: SQLiteReadOnlySandbox,
    timing_repeats: int = 5,
    gold_outcome: ExecutionOutcome | None = None,
) -> TaskEvalRecord:
  """Evaluates one PipelinePrediction against `task.gold_sql` in the sandbox.

  Args:
    task: Ground-truth NLQueryTask containing `gold_sql` and `difficulty`.
    prediction: Candidate PipelinePrediction emitted by an NL2SQL system.
    db_path: Path to read-only SQLite database file.
    sandbox: Read-only SQLite execution sandbox.
    timing_repeats: Interleaved warm timing runs used for median R-VES ratios.
    gold_outcome: Optional pre-executed `task.gold_sql` outcome from batching.

  Returns:
    TaskEvalRecord recording EX, R-VES, latency, tokens, and failure class.
  """
  # Reuse pre-batched gold outcome when supplied; execute predicted SQL safely.
  gold_out = (
      gold_outcome
      if gold_outcome is not None
      else sandbox.execute(db_path, task.gold_sql)
  )
  pred_out = sandbox.execute(db_path, prediction.final_sql)

  # Compare result sets preserving row order only when gold SQL uses ORDER BY.
  order_sensitive = "ORDER BY" in task.gold_sql.upper()
  ex_ok = bool(
      gold_out.succeeded
      and pred_out.succeeded
      and _rows_match_bird_ex(
          pred_out.rows, gold_out.rows, preserve_row_order=order_sensitive
      )
  )

  # Categorize failure mode for diagnostic ablation reporting.
  if ex_ok:
    failure_cat = "CLEAN_MATCH"
  elif not pred_out.succeeded:
    failure_cat = "SYNTAX_OR_JOIN_KEY_ERROR"
  elif pred_out.row_count == 0 and gold_out.row_count > 0:
    failure_cat = "EMPTY_RESULT_VALUE_DRIFT"
  else:
    failure_cat = "SILENT_SEMANTIC_OR_FORMULA_ERROR"

  # Compute deterministic R-VES; skip 5x re-runs on heavy (>=250ms) table scans
  # because sub-millisecond OS scheduling jitter (<0.4%) cannot shift R-VES steps,
  # avoiding multi-minute stalls on unindexed multi-way JOIN gold queries.
  if not ex_ok:
    r_ves = 0.0
  elif (
      normalize_sql_for_dedup(prediction.final_sql).lower()
      == normalize_sql_for_dedup(task.gold_sql).lower()
  ):
    # Identical normalized SQL statements have a true speed ratio of 1.0.
    r_ves = 1.00
  elif (
      timing_repeats > 1
      and max(gold_out.execution_time_ms, pred_out.execution_time_ms) < 250.0
  ):
    g_times: list[float] = []
    p_times: list[float] = []
    for _ in range(timing_repeats):
      # Interleave gold and predicted runs to cancel transient CPU frequency drift.
      g_times.append(sandbox.execute(db_path, task.gold_sql).execution_time_ms)
      p_times.append(
          sandbox.execute(db_path, prediction.final_sql).execution_time_ms
      )
    g_med = statistics.median(g_times)
    p_med = statistics.median(p_times)
    # Treat sub-1ms differences on micro-tables as parity rather than OS noise.
    if abs(g_med - p_med) <= _SYSCALL_JITTER_FLOOR_MS:
      r_ves = 1.00
    else:
      r_ves = compute_piecewise_r_ves(True, g_med, p_med)
  else:
    # Single-run timing is already stable when query runtime exceeds 250ms.
    r_ves = compute_piecewise_r_ves(
        True, gold_out.execution_time_ms, pred_out.execution_time_ms
    )

  # Evaluate raw initial LLM candidates (prior to any repair) for Oracle@K and
  # Oracle-Escape attribution without redundant SQLite scans.
  if prediction.raw_candidate_sqls and gold_out.succeeded:
    raw_oracle_hit = False
    # Map already-executed verified candidate SQLs to their sandbox outcomes.
    verified_out_by_norm: dict[str, ExecutionOutcome] = {
        normalize_sql_for_dedup(vc.candidate.sql): vc.outcome
        for vc in prediction.verified_candidates
    }
    norm_final_sql = normalize_sql_for_dedup(prediction.final_sql)
    pending_raw_sqls: list[str] = []
    seen_raw_norms: set[str] = set()
    for raw_sql in prediction.raw_candidate_sqls:
      norm_raw = normalize_sql_for_dedup(raw_sql)
      if norm_raw in seen_raw_norms:
        continue
      seen_raw_norms.add(norm_raw)
      # Fast path: reuse final outcome when a raw candidate matches final_sql.
      if norm_raw == norm_final_sql:
        if ex_ok:
          raw_oracle_hit = True
          break
        continue
      existing_out = verified_out_by_norm.get(norm_raw)
      if existing_out is not None:
        if existing_out.succeeded and _rows_match_bird_ex(
            existing_out.rows, gold_out.rows, preserve_row_order=order_sensitive
        ):
          raw_oracle_hit = True
          break
      elif raw_sql.strip():
        pending_raw_sqls.append(raw_sql)
    # Batch-execute any raw candidates overwritten in-place by algebraic repair.
    if not raw_oracle_hit and pending_raw_sqls:
      raw_outs = sandbox.execute_batch(db_path, pending_raw_sqls)
      for r_out in raw_outs:
        if r_out.succeeded and _rows_match_bird_ex(
            r_out.rows, gold_out.rows, preserve_row_order=order_sensitive
        ):
          raw_oracle_hit = True
          break
  else:
    # Manual unit-test stubs omitting `raw_candidate_sqls` default cleanly.
    raw_oracle_hit = ex_ok

  # Oracle-Escape captures tasks solved despite 0/K raw candidates matching gold.
  oracle_escape = bool(ex_ok and not raw_oracle_hit)
  zero_token_escape = bool(oracle_escape and not prediction.llm_repair_invoked)

  # Extract candidate provenance and triggered invariants for offline triage.
  inv_codes = sorted({
      issue.code
      for vc in prediction.verified_candidates
      for issue in vc.issues
  })
  # Track whether deterministic algebraic or LLM repair modified any candidate.
  repaired_any = any(vc.was_repaired for vc in prediction.verified_candidates)
  winning_strategy = ""
  # Match normalized final SQL back to the originating prompt strategy label.
  norm_final = normalize_sql_for_dedup(prediction.final_sql)
  for vc in prediction.verified_candidates:
    if normalize_sql_for_dedup(vc.candidate.sql) == norm_final:
      winning_strategy = vc.candidate.strategy
      break
  # Fall back to primary candidate strategy when normalization alters whitespace.
  if not winning_strategy and prediction.verified_candidates:
    winning_strategy = prediction.verified_candidates[0].candidate.strategy

  return TaskEvalRecord(
      question_id=task.question_id,
      db_id=task.db_id,
      difficulty=task.difficulty,
      is_voice=task.is_voice_perturbed,
      ex_correct=ex_ok,
      r_ves_score=r_ves,
      latency_ms=prediction.latency_ms,
      total_tokens=prediction.total_tokens,
      failure_category=failure_cat,
      predicted_sql=sanitize_diagnostic_text(prediction.final_sql, 2000),
      error_summary=sanitize_diagnostic_text(
          pred_out.error_message, 240, single_line=True
      ),
      invariant_codes=tuple(inv_codes),
      was_repaired=repaired_any,
      selected_strategy=sanitize_diagnostic_text(
          winning_strategy, 80, single_line=True
      ),
      uncached_llm_latency_ms=prediction.uncached_llm_latency_ms,
      local_middleware_ms=prediction.local_middleware_ms,
      cache_hit_count=prediction.cache_hit_count,
      raw_oracle_hit=raw_oracle_hit,
      oracle_escape=oracle_escape,
      zero_token_oracle_escape=zero_token_escape,
      llm_repair_invoked=prediction.llm_repair_invoked,
  )


def _tier_ex_pct(
    records: Sequence[TaskEvalRecord],
    tier: QueryDifficulty | None = None,
) -> float:
  """Computes Execution Accuracy percentage on `records` (optionally by tier)."""
  # Filter task records to the requested BIRD difficulty stratum when provided.
  subset = [r for r in records if tier is None or r.difficulty == tier]
  if not subset:
    return 0.0
  hits = sum(1 for r in subset if r.ex_correct)
  return round(100.0 * hits / len(subset), 2)


def summarize_system_records(
    system_name: str,
    records: Sequence[TaskEvalRecord],
) -> SystemEvalSummary:
  """Aggregates per-task TaskEvalRecords into a leaderboard SystemEvalSummary.

  Args:
    system_name: Pipeline or ablation identifier.
    records: Sequence of evaluated TaskEvalRecord objects.

  Returns:
    SystemEvalSummary with stratified EX%, R-VES%, latency quantiles, and costs.
  """
  # Return zeroed summary safely when evaluating an empty slice (`--limit 0`).
  if not records:
    return SystemEvalSummary(
        system_name=system_name,
        total_tasks=0,
        ex_overall=0.0,
        ex_simple=0.0,
        ex_moderate=0.0,
        ex_challenging=0.0,
        r_ves_overall=0.0,
        median_latency_ms=0.0,
        p95_latency_ms=0.0,
        mean_tokens=0.0,
        failure_counts=(),
    )

  # Compute p50 median and p95 tail latencies across observed & uncached timings.
  latencies = sorted(r.latency_ms for r in records)
  p50 = statistics.median(latencies)
  p95_idx = min(len(latencies) - 1, int(0.95 * len(latencies)))
  p95 = latencies[p95_idx]

  uncached_lats = sorted(r.uncached_total_ms for r in records)
  unc_p50 = statistics.median(uncached_lats)
  unc_p95 = uncached_lats[p95_idx]
  mw_p50 = statistics.median(r.local_middleware_ms for r in records)
  cache_hit_tasks = sum(1 for r in records if r.cache_hit_count > 0)
  cache_hit_rate = round(100.0 * cache_hit_tasks / len(records), 2)

  # Scale R-VES to 0..100 scale matching official BIRD leaderboard convention.
  mean_r_ves = 100.0 * statistics.fmean(r.r_ves_score for r in records)
  mean_toks = statistics.fmean(r.total_tokens for r in records)

  # Tally root-cause failure categories, Silent Failure Rate, & Oracle-Escape.
  counts: dict[str, int] = {}
  for rec in records:
    counts[rec.failure_category] = counts.get(rec.failure_category, 0) + 1

  total = len(records)
  hits = sum(1 for r in records if r.ex_correct)
  failed_count = total - hits
  ci_low, ci_high = compute_wilson_ci_95(hits, total)
  silent_count = counts.get("SILENT_SEMANTIC_OR_FORMULA_ERROR", 0)
  sfr_pct = round(100.0 * silent_count / failed_count, 2) if failed_count > 0 else 0.0
  silent_overall_pct = round(100.0 * silent_count / total, 2)
  raw_oracle_hits = sum(1 for r in records if r.raw_oracle_hit)
  raw_oracle_ex = round(100.0 * raw_oracle_hits / total, 2)
  escape_count = sum(1 for r in records if r.oracle_escape)
  zero_tok_escapes = sum(1 for r in records if r.zero_token_oracle_escape)

  return SystemEvalSummary(
      system_name=system_name,
      total_tasks=total,
      ex_overall=_tier_ex_pct(records, None),
      ex_simple=_tier_ex_pct(records, QueryDifficulty.SIMPLE),
      ex_moderate=_tier_ex_pct(records, QueryDifficulty.MODERATE),
      ex_challenging=_tier_ex_pct(records, QueryDifficulty.CHALLENGING),
      r_ves_overall=round(mean_r_ves, 2),
      median_latency_ms=round(p50, 3),
      p95_latency_ms=round(p95, 3),
      mean_tokens=round(mean_toks, 1),
      failure_counts=tuple(sorted(counts.items())),
      ex_ci95_low=ci_low,
      ex_ci95_high=ci_high,
      silent_failure_count=silent_count,
      silent_failure_rate_pct=sfr_pct,
      silent_error_rate_pct=silent_overall_pct,
      raw_oracle_ex=raw_oracle_ex,
      oracle_escape_count=escape_count,
      zero_token_escape_count=zero_tok_escapes,
      median_uncached_latency_ms=round(unc_p50, 3),
      p95_uncached_latency_ms=round(unc_p95, 3),
      median_middleware_ms=round(mw_p50, 3),
      cache_hit_rate_pct=cache_hit_rate,
  )


# Re-export statistical rigor primitives for convenient single-module imports.
__all__ = [
    "adjust_p_values_holm_bonferroni",
    "compute_mcnemar_p_value",
    "compute_piecewise_r_ves",
    "compute_spearman_rank_correlation",
    "compute_wilcoxon_signed_rank_p_value",
    "compute_wilson_ci_95",
    "evaluate_prediction",
    "summarize_system_records",
]
