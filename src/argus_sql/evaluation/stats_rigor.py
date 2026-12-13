"""Zero-dependency statistical rigor utilities for NL2SQL benchmark evaluation.

Implements exact and distribution-free statistical tests required for
publication-grade empirical reporting without third-party dependencies:
1. 95% Wilson score confidence intervals for binary Execution Accuracy (EX).
2. Step-down Holm-Bonferroni family-wise error rate (FWER) adjustment.
3. Paired two-sided Wilcoxon signed-rank test (exact DP for n <= 20; tie- and
   continuity-corrected normal approximation for n > 20) for continuous latency,
   token, and cloud scan-cost comparisons.
4. Tie-aware Spearman rank correlation coefficient for cost-latency coupling.
"""

from collections.abc import Sequence
import math

from argus_sql.evaluation.exceptions import EvaluationError

# Standard two-sided 95% normal quantile (`Phi^-1(0.975)`).
_Z_95: float = 1.959963984540054

# Threshold below which exact discrete Wilcoxon signed-rank DP is evaluated.
_EXACT_WILCOXON_MAX_N: int = 20


def compute_wilson_ci_95(
    hits: int,
    total: int,
    z_score: float = _Z_95,
) -> tuple[float, float]:
  """Computes the two-sided Wilson score confidence interval scaled to `[0, 100]`.

  Unlike the naive Wald normal approximation, the Wilson score interval remains
  strictly bounded inside `[0.0, 100.0]` and well-calibrated even when accuracy
  approaches `0%` or `100%` or when sample sizes are moderate.

  Args:
    hits: Number of correct executions (`0 <= hits <= total`).
    total: Total evaluated tasks (`total >= 0`).
    z_score: Standard normal critical value (default `1.959964` for 95% CI).

  Returns:
    Pair `(ci_low_pct, ci_high_pct)` rounded to 2 decimal places in `[0.0, 100.0]`.

  Raises:
    EvaluationError: If `total < 0`, `hits < 0`, `hits > total`, or `z_score <= 0`.
  """
  # Validate integer counts and positive critical value upfront.
  if total < 0 or hits < 0 or hits > total:
    raise EvaluationError(
        f"Invalid Wilson CI counts: hits={hits}, total={total}."
    )
  if not math.isfinite(z_score) or z_score <= 0.0:
    raise EvaluationError("Wilson CI z_score must be positive and finite.")
  if total == 0:
    return (0.0, 0.0)

  # Closed-form Wilson score interval around observed proportion `p_hat`.
  p_hat = hits / total
  z2 = z_score * z_score
  denom = 1.0 + (z2 / total)
  center = (p_hat + (z2 / (2.0 * total))) / denom
  rad = (
      z_score
      * math.sqrt((p_hat * (1.0 - p_hat) / total) + (z2 / (4.0 * total * total)))
      / denom
  )
  # Clamp to `[0.0, 100.0]` to guard against floating-point boundary epsilon.
  low_pct = round(max(0.0, 100.0 * (center - rad)), 2)
  high_pct = round(min(100.0, 100.0 * (center + rad)), 2)
  return (low_pct, high_pct)


def adjust_p_values_holm_bonferroni(
    p_values: Sequence[float],
) -> tuple[float, ...]:
  """Applies step-down Holm-Bonferroni multiple-comparison adjustment.

  Controls the family-wise error rate (FWER) across `m` simultaneous baseline
  comparisons without assuming independence among tests.

  Args:
    p_values: Sequence of raw two-sided p-values in `[0.0, 1.0]`.

  Returns:
    Tuple of Holm-Bonferroni adjusted p-values aligned 1-to-1 with `p_values`.

  Raises:
    EvaluationError: If any p-value is non-finite or outside `[0.0, 1.0]`.
  """
  m = len(p_values)
  if m == 0:
    return ()

  # Validate every input p-value strictly before sorting.
  validated: list[float] = []
  for raw_p in p_values:
    val = float(raw_p)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
      raise EvaluationError(f"Invalid p-value '{raw_p}'; expected [0.0, 1.0].")
    validated.append(val)

  # Sort indices by ascending raw p-value; enforce step-down monotonicity.
  order = sorted(range(m), key=lambda idx: validated[idx])
  adjusted = [0.0] * m
  running_max = 0.0
  for rank_zero, orig_idx in enumerate(order):
    # Holm multiplier shrinks from `m` down to `1` across ordered hypotheses.
    multiplier = m - rank_zero
    scaled = min(1.0, validated[orig_idx] * multiplier)
    # Step-down rule: adjusted p-value cannot decrease below earlier ranks.
    running_max = max(running_max, scaled)
    adjusted[orig_idx] = round(running_max, 12)
  return tuple(adjusted)


def _assign_average_ranks(values: Sequence[float]) -> tuple[list[float], list[int]]:
  """Assigns 1-based average ranks with tie-group sizes for rank statistics.

  Args:
    values: Non-empty sequence of finite numeric values to rank ascending.

  Returns:
    Pair `(ranks_aligned_to_input, tie_group_sizes)`.
  """
  # Preserve original indices while sorting values ascending for tie grouping.
  n = len(values)
  indexed = sorted(enumerate(values), key=lambda pair: pair[1])
  ranks = [0.0] * n
  tie_sizes: list[int] = []

  pos = 0
  while pos < n:
    # Advance `end` across all consecutive observations sharing identical values.
    end = pos + 1
    while end < n and indexed[end][1] == indexed[pos][1]:
      end += 1
    # Average 1-based rank across tied span `[pos+1 .. end]`.
    avg_rank = 0.5 * ((pos + 1) + end)
    for k in range(pos, end):
      ranks[indexed[k][0]] = avg_rank
    tie_sizes.append(end - pos)
    pos = end
  return (ranks, tie_sizes)


def _exact_wilcoxon_two_sided_p(
    scaled_ranks: Sequence[int],
    observed_w_scaled: int,
) -> float:
  """Computes exact two-sided Wilcoxon signed-rank p-value via subset-sum DP.

  Uses doubled integer ranks (`2 * R_i`) so half-integer tied ranks stay exact
  integers in dynamic programming over `2^n` sign assignments.

  Args:
    scaled_ranks: Positive integers equal to `round(2 * R_i)` for each pair.
    observed_w_scaled: Observed `min(W+, W-)` scaled by 2.

  Returns:
    Exact two-sided p-value in `(0.0, 1.0]`.
  """
  # DP table counting sign assignments producing each positive-rank sum.
  dp: dict[int, int] = {0: 1}
  for r_val in scaled_ranks:
    # Branch each observation into negative (unchanged sum) or positive (+r_val).
    next_dp: dict[int, int] = dict(dp)
    for cur_sum, cnt in dp.items():
      nxt = cur_sum + r_val
      next_dp[nxt] = next_dp.get(nxt, 0) + cnt
    dp = next_dp

  # Two-sided tail sums both symmetric extremes `s <= W` and `s >= total - W`.
  total_configs = 1 << len(scaled_ranks)
  lower_tail = sum(cnt for s, cnt in dp.items() if s <= observed_w_scaled)
  # Double the one-sided lower tail and clamp to 1.0 for exact two-sided p.
  return round(min(1.0, (2.0 * lower_tail) / total_configs), 12)


def compute_wilcoxon_signed_rank_p_value(
    baseline_values: Sequence[float],
    candidate_values: Sequence[float],
) -> float:
  """Computes paired two-sided Wilcoxon signed-rank p-value on continuous metrics.

  Tests the null hypothesis that paired differences (`candidate - baseline`)
  are symmetrically distributed around zero. Suitable for skewed latency,
  token, and cloud byte-scan distributions where Student's t-test breaks down.

  Args:
    baseline_values: Per-task measurements from the reference baseline.
    candidate_values: Aligned per-task measurements from the candidate system.

  Returns:
    Two-sided p-value in `[0.0, 1.0]`.

  Raises:
    EvaluationError: If lengths differ or any observation is non-finite.
  """
  if len(baseline_values) != len(candidate_values):
    raise EvaluationError(
        "Paired Wilcoxon signed-rank test requires equal-length sequences."
    )

  # Compute non-zero paired differences; identical pairs carry zero rank mass.
  diffs: list[float] = []
  for b_val, c_val in zip(baseline_values, candidate_values, strict=True):
    bf = float(b_val)
    cf = float(c_val)
    if not (math.isfinite(bf) and math.isfinite(cf)):
      raise EvaluationError("Wilcoxon inputs must be finite numeric values.")
    delta = cf - bf
    if delta != 0.0:
      diffs.append(delta)

  # Zero discordant pairs implies exact empirical equivalence (`p = 1.0`).
  n = len(diffs)
  if n == 0:
    return 1.0

  # Partition rank mass into positive and negative signed-rank sums `W+` / `W-`.
  abs_diffs = [abs(d) for d in diffs]
  ranks, tie_sizes = _assign_average_ranks(abs_diffs)
  w_plus = sum(r for d, r in zip(diffs, ranks, strict=True) if d > 0.0)
  w_minus = sum(r for d, r in zip(diffs, ranks, strict=True) if d < 0.0)
  w_stat = min(w_plus, w_minus)

  # Use exact permutation DP when `n <= 20` so small samples never lose power.
  if n <= _EXACT_WILCOXON_MAX_N:
    scaled_ranks = [int(round(2.0 * r)) for r in ranks]
    w_scaled = int(round(2.0 * w_stat))
    return _exact_wilcoxon_two_sided_p(scaled_ranks, w_scaled)

  # Tie-corrected normal approximation with continuity correction for `n > 20`.
  mean_w = n * (n + 1.0) / 4.0
  tie_corr = sum((t * t * t - t) for t in tie_sizes if t > 1) / 48.0
  var_w = (n * (n + 1.0) * (2.0 * n + 1.0) / 24.0) - tie_corr
  if var_w <= 0.0:
    return 1.0

  # Apply 0.5 continuity correction shrinking `|W - E[W]|` toward zero.
  z_abs = max(0.0, abs(w_stat - mean_w) - 0.5) / math.sqrt(var_w)
  p_val = math.erfc(z_abs / math.sqrt(2.0))
  return round(min(1.0, max(0.0, p_val)), 12)


def compute_spearman_rank_correlation(
    xs: Sequence[float],
    ys: Sequence[float],
) -> float:
  """Computes tie-aware Spearman rank correlation coefficient `rho` in `[-1, 1]`.

  Args:
    xs: First sequence of finite observations (e.g., query execution latency).
    ys: Second aligned sequence (e.g., BigQuery bytes scanned or token count).

  Returns:
    Spearman rank correlation `rho` rounded to 4 decimals (`0.0` if degenerate).

  Raises:
    EvaluationError: If sequence lengths mismatch or values are non-finite.
  """
  # Validate equal-length paired inputs and reject degenerate <2-point slices.
  if len(xs) != len(ys):
    raise EvaluationError("Spearman correlation requires equal-length inputs.")
  if len(xs) < 2:
    return 0.0

  # Guard against NaN/Inf before rank sorting so tie grouping stays deterministic.
  x_vals = [float(v) for v in xs]
  y_vals = [float(v) for v in ys]
  if not all(math.isfinite(v) for v in x_vals) or not all(
      math.isfinite(v) for v in y_vals
  ):
    raise EvaluationError("Spearman correlation inputs must be finite.")

  # Pearson correlation over average-ranked vectors handles arbitrary ties cleanly.
  rx, _ = _assign_average_ranks(x_vals)
  ry, _ = _assign_average_ranks(y_vals)
  mean_rx = sum(rx) / len(rx)
  mean_ry = sum(ry) / len(ry)
  num = sum((a - mean_rx) * (b - mean_ry) for a, b in zip(rx, ry, strict=True))
  den_x = math.sqrt(sum((a - mean_rx) ** 2 for a in rx))
  den_y = math.sqrt(sum((b - mean_ry) ** 2 for b in ry))
  # Return 0.0 correlation cleanly if either vector is constant (zero variance).
  if den_x == 0.0 or den_y == 0.0:
    return 0.0
  rho = max(-1.0, min(1.0, num / (den_x * den_y)))
  return round(rho, 4)
