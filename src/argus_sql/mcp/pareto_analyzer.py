"""4D System-of-Action Pareto Frontier Analyzer and cloud cost accounting (RQ5).

Evaluates NL2SQL architectures simultaneously across four operational dimensions:
1. Execution Accuracy (`ex_pct`, maximize)
2. Uncached median latency (`uncached_p50_ms`, minimize)
3. Total USD cost per 1,000 queries combining LLM token spend (with optional
   Vertex AI Context Caching discount) and BigQuery on-demand `$6.25/TiB` scan
   spend (`total_cost_usd_per_1k`, minimize)
4. Mean warehouse bytes scanned (`mean_bytes_scanned_gb`, minimize)

Provides exact non-dominated sorting, dominance explanations, Spearman rank
coupling between execution latency and scanned bytes, and publication-ready
`booktabs` LaTeX table rendering.
"""

from collections.abc import Sequence
import dataclasses
import logging
import math

from argus_sql.evaluation.exceptions import EvaluationError
from argus_sql.evaluation.latex_exporter import escape_latex_text
from argus_sql.evaluation.stats_rigor import compute_spearman_rank_correlation
from argus_sql.mcp.exceptions import ParetoAnalysisError
from argus_sql.mcp.types import SystemParetoPoint

# Module-level logger following Google Python Style Guide lazy-% conventions.
_LOGGER = logging.getLogger(__name__)

# Exact binary gibibytes per tebibyte (`1 TiB = 1024 GiB`) for BigQuery billing.
_GIB_PER_TIB: float = 1024.0

# Scaling constant converting per-query averages into per-1,000-query unit costs.
_QUERIES_PER_UNIT: float = 1_000.0

# Token unit divisor for standard per-1M-token public LLM pricing schedules.
_TOKENS_PER_MILLION: float = 1_000_000.0


def _validate_non_negative_finite(value: float, field_name: str) -> float:
  """Validates that `value` is a finite non-negative number."""
  # Reject booleans explicitly because `bool` subclasses `int` in Python.
  if isinstance(value, bool):
    raise ParetoAnalysisError(f"Field '{field_name}' must be numeric, not bool.")
  fval = float(value)
  # Reject NaN, +/-Inf, and negative physical quantities before downstream math.
  if not math.isfinite(fval) or fval < 0.0:
    raise ParetoAnalysisError(
        f"Field '{field_name}' must be finite and non-negative (got {value!r})."
    )
  return fval


def _validate_pareto_point(point: SystemParetoPoint) -> None:
  """Validates all numeric bounds of a `SystemParetoPoint` before sorting."""
  # Require a human-readable identifier for tables and dominance attribution.
  if not point.system_name or not point.system_name.strip():
    raise ParetoAnalysisError("SystemParetoPoint.system_name must be non-empty.")

  # Verify accuracy, 95% Wilson CI bounds, and Silent Failure Rate lie in [0, 100].
  ex = _validate_non_negative_finite(point.ex_pct, "ex_pct")
  ci_low = _validate_non_negative_finite(point.ex_ci95_low, "ex_ci95_low")
  ci_high = _validate_non_negative_finite(point.ex_ci95_high, "ex_ci95_high")
  sfr = _validate_non_negative_finite(
      point.silent_failure_rate_pct, "silent_failure_rate_pct"
  )
  if ex > 100.0 or ci_low > 100.0 or ci_high > 100.0 or sfr > 100.0:
    raise ParetoAnalysisError(
        f"Percentage fields for '{point.system_name}' must lie in [0.0, 100.0]."
    )
  # Guarantee confidence interval ordering is algebraically consistent.
  if ci_low > ci_high:
    raise ParetoAnalysisError(
        f"Invalid CI bounds for '{point.system_name}': [{ci_low}, {ci_high}]."
    )

  # Validate continuous resource, scan volume, and cost metrics are non-negative.
  _validate_non_negative_finite(point.uncached_p50_ms, "uncached_p50_ms")
  _validate_non_negative_finite(point.mean_tokens, "mean_tokens")
  _validate_non_negative_finite(point.mean_bytes_scanned_gb, "mean_bytes_scanned_gb")
  _validate_non_negative_finite(point.total_cost_usd_per_1k, "total_cost_usd_per_1k")


def compute_cost_breakdown_usd_per_1k(
    mean_prompt_tokens: float,
    mean_completion_tokens: float,
    mean_bytes_scanned_gb: float,
    prompt_usd_per_1m: float = 0.15,
    completion_usd_per_1m: float = 0.60,
    cache_discount_ratio: float = 0.0,
    bq_usd_per_tib: float = 6.25,
) -> dict[str, float]:
  """Computes itemized LLM and BigQuery scan USD cost per 1,000 queries.

  Applies standard public Vertex Gemini token pricing (with optional context
  cache prompt discount) plus BigQuery on-demand scan billing (`$6.25 / TiB`,
  where `1 TiB = 1024 GiB`).

  Args:
    mean_prompt_tokens: Mean input prompt tokens consumed per query.
    mean_completion_tokens: Mean output completion tokens emitted per query.
    mean_bytes_scanned_gb: Mean cloud data warehouse scan volume in GiB/query.
    prompt_usd_per_1m: Public input prompt USD per 1M tokens (default `0.15`).
    completion_usd_per_1m: Public completion USD per 1M tokens (default `0.60`).
    cache_discount_ratio: Prompt-cost discount fraction in `[0.0, 1.0]` (e.g.,
      `0.75` for 75% Vertex Context Caching savings on prompt tokens).
    bq_usd_per_tib: BigQuery on-demand USD per TiB scanned (default `6.25`).

  Returns:
    Dictionary with keys `prompt_usd`, `completion_usd`, `bigquery_scan_usd`,
    and `total_usd` rounded to 6 decimal places.

  Raises:
    ParetoAnalysisError: If any input is negative, non-finite, or if
      `cache_discount_ratio` lies outside `[0.0, 1.0]`.
  """
  # Validate every token volume, scan size, and unit pricing parameter upfront.
  p_toks = _validate_non_negative_finite(mean_prompt_tokens, "mean_prompt_tokens")
  c_toks = _validate_non_negative_finite(mean_completion_tokens, "mean_completion_tokens")
  scan_gb = _validate_non_negative_finite(mean_bytes_scanned_gb, "mean_bytes_scanned_gb")
  p_rate = _validate_non_negative_finite(prompt_usd_per_1m, "prompt_usd_per_1m")
  c_rate = _validate_non_negative_finite(completion_usd_per_1m, "completion_usd_per_1m")
  bq_rate = _validate_non_negative_finite(bq_usd_per_tib, "bq_usd_per_tib")
  discount = _validate_non_negative_finite(cache_discount_ratio, "cache_discount_ratio")
  # Context cache discount cannot exceed 100% of prompt token spend.
  if discount > 1.0:
    raise ParetoAnalysisError(
        f"cache_discount_ratio must lie in [0.0, 1.0] (got {discount})."
    )

  # Apply Vertex Context Cache discount solely to input prompt tokens.
  effective_prompt_rate = p_rate * (1.0 - discount)
  # Convert per-query token averages into per-1,000-query millions of tokens.
  prompt_usd = ((p_toks * _QUERIES_PER_UNIT) / _TOKENS_PER_MILLION) * effective_prompt_rate
  # Output completion tokens are never context-cached and bill at full rate.
  completion_usd = ((c_toks * _QUERIES_PER_UNIT) / _TOKENS_PER_MILLION) * c_rate
  # Convert per-query GiB scanned across 1,000 queries into TiB (`1024 GiB/TiB`).
  bq_scan_usd = ((scan_gb * _QUERIES_PER_UNIT) / _GIB_PER_TIB) * bq_rate
  # Sum LLM inference spend and warehouse data-scan spend into total TCO.
  total_usd = prompt_usd + completion_usd + bq_scan_usd

  # Round to micro-dollar precision (6 decimals) for deterministic assertions.
  return {
      "prompt_usd": round(prompt_usd, 6),
      "completion_usd": round(completion_usd, 6),
      "bigquery_scan_usd": round(bq_scan_usd, 6),
      "total_usd": round(total_usd, 6),
  }


def compute_query_cost_usd_per_1k(
    mean_prompt_tokens: float,
    mean_completion_tokens: float,
    mean_bytes_scanned_gb: float,
    prompt_usd_per_1m: float = 0.15,
    completion_usd_per_1m: float = 0.60,
    cache_discount_ratio: float = 0.0,
    bq_usd_per_tib: float = 6.25,
) -> float:
  """Computes combined LLM + BigQuery on-demand USD cost per 1,000 queries.

  Args:
    mean_prompt_tokens: Mean input prompt tokens consumed per query.
    mean_completion_tokens: Mean output completion tokens emitted per query.
    mean_bytes_scanned_gb: Mean cloud data warehouse scan volume in GiB/query.
    prompt_usd_per_1m: Public input prompt USD per 1M tokens (default `0.15`).
    completion_usd_per_1m: Public completion USD per 1M tokens (default `0.60`).
    cache_discount_ratio: Prompt-cost discount fraction in `[0.0, 1.0]`.
    bq_usd_per_tib: BigQuery on-demand USD per TiB scanned (default `6.25`).

  Returns:
    Combined USD cost per 1,000 queries rounded to 6 decimal places.

  Raises:
    ParetoAnalysisError: If any input fails numeric or range validation.
  """
  # Reuse itemized breakdown so total and component costs stay exact and synced.
  breakdown = compute_cost_breakdown_usd_per_1k(
      mean_prompt_tokens=mean_prompt_tokens,
      mean_completion_tokens=mean_completion_tokens,
      mean_bytes_scanned_gb=mean_bytes_scanned_gb,
      prompt_usd_per_1m=prompt_usd_per_1m,
      completion_usd_per_1m=completion_usd_per_1m,
      cache_discount_ratio=cache_discount_ratio,
      bq_usd_per_tib=bq_usd_per_tib,
  )
  return breakdown["total_usd"]


def _dominates_4d(candidate: SystemParetoPoint, target: SystemParetoPoint) -> bool:
  """Returns True iff `candidate` Pareto-dominates `target` in the 4D space."""
  # Weak dominance: candidate is at least as good on all four RQ5 objectives
  # (maximize EX%; minimize uncached p50 latency, total USD/1k, and GiB scanned).
  at_least_as_good = (
      candidate.ex_pct >= target.ex_pct
      and candidate.uncached_p50_ms <= target.uncached_p50_ms
      and candidate.total_cost_usd_per_1k <= target.total_cost_usd_per_1k
      and candidate.mean_bytes_scanned_gb <= target.mean_bytes_scanned_gb
  )
  if not at_least_as_good:
    return False
  # Strict dominance: candidate beats target strictly on >= 1 of the 4 axes.
  return (
      candidate.ex_pct > target.ex_pct
      or candidate.uncached_p50_ms < target.uncached_p50_ms
      or candidate.total_cost_usd_per_1k < target.total_cost_usd_per_1k
      or candidate.mean_bytes_scanned_gb < target.mean_bytes_scanned_gb
  )


def identify_pareto_frontier(
    points: Sequence[SystemParetoPoint],
) -> tuple[SystemParetoPoint, ...]:
  """Performs exact 4D non-dominated sorting over `SystemParetoPoint` entries.

  Maximizes `ex_pct` while simultaneously minimizing `(uncached_p50_ms,
  total_cost_usd_per_1k, mean_bytes_scanned_gb)`. Preserves input ordering.

  Args:
    points: Sequence of evaluated `SystemParetoPoint` profiles.

  Returns:
    Tuple of immutable `SystemParetoPoint` objects with `is_pareto_optimal`
    updated to True for non-dominated systems and False for dominated ones.

  Raises:
    ParetoAnalysisError: If any point contains invalid or non-finite metrics.
  """
  # Empty evaluation suite trivially yields an empty frontier tuple.
  if not points:
    return ()

  # Validate all input profiles before executing pairwise dominance checks.
  for pt in points:
    _validate_pareto_point(pt)

  # Perform exact O(N^2) pairwise dominance checks; tied optima both remain True.
  annotated: list[SystemParetoPoint] = []
  optimal_count = 0
  for idx, target in enumerate(points):
    # A point is dominated iff at least one peer beats it on all 4D axes.
    dominated = any(
        _dominates_4d(other, target)
        for other_idx, other in enumerate(points)
        if other_idx != idx
    )
    is_optimal = not dominated
    if is_optimal:
      optimal_count += 1
    # Construct new frozen dataclass copy without mutating caller inputs.
    annotated.append(dataclasses.replace(target, is_pareto_optimal=is_optimal))

  # Log summary using lazy-% formatting for zero-overhead disabled logging.
  _LOGGER.debug(
      "Identified %d Pareto-optimal systems out of %d candidates.",
      optimal_count,
      len(points),
  )
  return tuple(annotated)


def find_dominating_systems(
    points: Sequence[SystemParetoPoint],
) -> dict[str, tuple[str, ...]]:
  """Maps each dominated system name to all peer systems that strictly dominate it.

  Args:
    points: Sequence of evaluated `SystemParetoPoint` profiles.

  Returns:
    Dictionary mapping `dominated_system_name -> tuple_of_dominating_names`
    (Pareto-optimal systems are omitted because their dominating set is empty).

  Raises:
    ParetoAnalysisError: If any point fails numeric validation.
  """
  # Validate all systems upfront so dominance diagnostics remain mathematically sound.
  for pt in points:
    _validate_pareto_point(pt)

  # Collect every peer system strictly dominating each inferior configuration.
  dominators: dict[str, tuple[str, ...]] = {}
  for idx, target in enumerate(points):
    beats = tuple(
        other.system_name
        for other_idx, other in enumerate(points)
        if other_idx != idx and _dominates_4d(other, target)
    )
    if beats:
      dominators[target.system_name] = beats
  return dominators


def compute_latency_bytes_coupling(
    latencies_ms: Sequence[float],
    bytes_scanned_gb: Sequence[float],
) -> float:
  """Computes Spearman rank correlation between query latency and scanned bytes.

  Delegates tie-aware rank correlation directly to
  `argus_sql.evaluation.stats_rigor.compute_spearman_rank_correlation`.

  Args:
    latencies_ms: Sequence of per-query latency observations in milliseconds.
    bytes_scanned_gb: Aligned sequence of per-query cloud scan volumes in GiB.

  Returns:
    Spearman rank correlation `rho` in `[-1.0, 1.0]` rounded to 4 decimals.

  Raises:
    ParetoAnalysisError: If lengths mismatch, values are negative/non-finite,
      or the underlying statistical routine rejects the input.
  """
  # Enforce physical non-negativity on both latency and cloud scan vectors.
  for val in latencies_ms:
    _validate_non_negative_finite(val, "latencies_ms")
  for val in bytes_scanned_gb:
    _validate_non_negative_finite(val, "bytes_scanned_gb")

  # Delegate to canonical zero-dependency Spearman implementation and chain errors.
  try:
    return compute_spearman_rank_correlation(latencies_ms, bytes_scanned_gb)
  except EvaluationError as err:
    raise ParetoAnalysisError(
        f"Failed to compute latency-bytes Spearman coupling: {err}"
    ) from err


def render_bigquery_pareto_latex_table(
    points: Sequence[SystemParetoPoint],
    caption: str,
    label: str,
) -> str:
  """Renders a publication-ready 4D BigQuery Pareto `booktabs` LaTeX table.

  Automatically computes exact 4D Pareto optimality if `points` is non-empty
  and no row is marked `is_pareto_optimal=True`. Marks Pareto-optimal systems
  cleanly with `$\\checkmark$` and bold accuracy headers.

  Args:
    points: Sequence of `SystemParetoPoint` rows to render.
    caption: LaTeX caption text describing the benchmark table.
    label: LaTeX reference label (e.g., `'tab:gcp_bigquery_live'` or
      `'tab:pareto_cost_frontier'`).

  Returns:
    Complete two-column `table*` `booktabs` LaTeX snippet ready for `\\input`.

  Raises:
    ParetoAnalysisError: If `caption` or `label` is blank, or any point fails
      metric validation.
  """
  # Reject empty captions or labels so `\ref{...}` links never break compilation.
  if not caption.strip() or not label.strip():
    raise ParetoAnalysisError(
        "LaTeX table rendering requires non-empty caption and label."
    )

  # Validate every system row; auto-compute 4D frontier when flags are all False.
  for pt in points:
    _validate_pareto_point(pt)
  if points and not any(pt.is_pareto_optimal for pt in points):
    resolved_points = identify_pareto_frontier(points)
  else:
    resolved_points = tuple(points)

  # Emit publication-grade two-column `booktabs` header matching latex_exporter.
  lines: list[str] = [
      r"\begin{table*}[t]",
      r"\centering",
      r"\small",
      rf"\caption{{{caption}}}",
      rf"\label{{{label}}}",
      r"\resizebox{\textwidth}{!}{%",
      r"\begin{tabular}{lccccccc}",
      r"\toprule",
      (
          r"\textbf{System / Configuration} & \textbf{EX \% (95\% CI)} & "
          r"\textbf{SFR (\%)} & \textbf{Unc.\ p50 (s)} & "
          r"\textbf{Mean Tokens} & \textbf{Scan (GB)} & "
          r"\textbf{Cost (\$/1k)} & \textbf{Pareto} \\"
      ),
      r"\midrule",
  ]

  # Format each row, escaping LaTeX specials and highlighting Pareto optima.
  for pt in resolved_points:
    name_tex = escape_latex_text(pt.system_name)
    # Pair point-estimate EX% with its 95% Wilson confidence interval bounds.
    ci_str = f"{pt.ex_pct:.1f} [{pt.ex_ci95_low:.1f}, {pt.ex_ci95_high:.1f}]"
    # Report uncached median latency in seconds for compact tabular alignment.
    p50_sec = pt.uncached_p50_ms / 1000.0
    # Mark non-dominated frontier rows with `\checkmark` and dominated with `--`.
    pareto_cell = r"$\checkmark$" if pt.is_pareto_optimal else "--"
    if pt.is_pareto_optimal:
      # Bold system label and EX% CI on Pareto-optimal System-of-Action rows.
      row = (
          rf"\textbf{{{name_tex}}} & \textbf{{{ci_str}}} & "
          f"{pt.silent_failure_rate_pct:.1f} & {p50_sec:.2f} & "
          f"{pt.mean_tokens:.0f} & {pt.mean_bytes_scanned_gb:.2f} & "
          rf"\${pt.total_cost_usd_per_1k:.2f} & {pareto_cell} \\"
      )
    else:
      # Keep standard typography for dominated baseline configurations.
      row = (
          f"{name_tex} & {ci_str} & "
          f"{pt.silent_failure_rate_pct:.1f} & {p50_sec:.2f} & "
          f"{pt.mean_tokens:.0f} & {pt.mean_bytes_scanned_gb:.2f} & "
          rf"\${pt.total_cost_usd_per_1k:.2f} & {pareto_cell} \\"
      )
    lines.append(row)

  # Close booktabs wrapper cleanly for direct `\input{...}` manuscript inclusion.
  lines.extend([
      r"\bottomrule",
      r"\end{tabular}%",
      r"}",
      r"\end{table*}",
      "",
  ])
  return "\n".join(lines)
