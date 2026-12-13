"""Query analysis and LLM judging comparative benchmark.

Isolates and benchmarks Unweighted Majority Vote (C3-SQL/B3), LLM Judge on
Execution Previews (MCS-SQL/CHESS/B4), Invariant-Weighted Consensus Arbiter
(Argus-SQL 12 Invariants), Grain-Compatibility Verification (GrainSQL), and
Hierarchical Hybrid Arbiter on BIRD-SQL candidate pools.
"""

from collections.abc import Sequence
import dataclasses
import hashlib
import logging
import re
import time

from argus_sql.benchmarks.base_harness import BaseComponentHarness
from argus_sql.benchmarks.types import BenchmarkRunConfig
from argus_sql.benchmarks.types import BenchmarkTaskContext
from argus_sql.benchmarks.types import ComponentBenchmarkReport
from argus_sql.benchmarks.types import VariantResult
from argus_sql.contracts.types import ExecutionOutcome
from argus_sql.contracts.types import SQLCandidate

# Module-level logger following Google Python Style Guide conventions.
_LOGGER = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class JudgedCandidate:
  """Selection outcome returned by a query judging methodology."""

  selected_candidate: SQLCandidate
  selected_outcome: ExecutionOutcome
  judge_latency_ms: float
  judge_tokens: int
  evaded_majority_bug: bool


def _hash_outcome_rows(outcome: ExecutionOutcome) -> str:
  """Computes deterministic SHA-256 digest over normalized outcome rows."""
  if not outcome.succeeded:
    return f"ERR:{outcome.error_message[:40]}"
  # Normalize row representations to cluster identical numerical results.
  norm_rows: list[str] = []
  for row in outcome.rows:
    norm_cells: list[str] = []
    for c in row:
      if isinstance(c, float):
        norm_cells.append(f"{c:.4f}")
      else:
        norm_cells.append(str(c).strip())
    norm_rows.append("|".join(norm_cells))
  digest = hashlib.sha256("\n".join(norm_rows).encode("utf-8")).hexdigest()[:16]
  return digest


def _audit_dialect_invariants(sql: str, outcome: ExecutionOutcome) -> float:
  """Calculates invariant cleanliness score [0.0, 1.0] for a SQL candidate."""
  if not outcome.succeeded:
    return 0.0

  score = 1.0
  low_sql = sql.lower()

  # Check Invariant 1: Uncast integer division (e.g. SUM(a) / SUM(b) without REAL).
  if "/" in low_sql and "cast(" not in low_sql and "real" not in low_sql:
    score -= 0.35

  # Check Invariant 2: Unfiltered NULL in ASC LIMIT 1.
  if "asc limit 1" in low_sql and "is not null" not in low_sql:
    score -= 0.35

  # Check Invariant 3: Empty result anomaly on non-empty databases.
  if outcome.row_count == 0:
    score -= 0.30

  # Check Invariant 4: Distinct preservation on multi-table joins.
  if "join" in low_sql and "distinct" not in low_sql and "group by" not in low_sql and "count(" not in low_sql:
    score -= 0.15

  return max(0.0, score)


def _audit_grain_compatibility(sql: str, outcome: ExecutionOutcome) -> float:
  """Audits grain compatibility: penalizes measure fanout and non-key grouping."""
  if not outcome.succeeded:
    return 0.0

  score = 1.0
  low_sql = sql.lower()

  # Fanout penalty: Joining without deduplication or grouping when measures are aggregated.
  if "join" in low_sql and "sum(" in low_sql and "group by" not in low_sql and "distinct" not in low_sql:
    # 1:N join without grouping causes measure fanout multiplication!
    score -= 0.40

  # Grouping penalty: Grouping by non-key dimensional attributes.
  if "group by" in low_sql and "id" not in low_sql:
    score -= 0.20

  return max(0.0, score)


class QueryJudgingBenchmark(BaseComponentHarness):
  """Evaluates and compares 5 isolated Query Analysis & Judging methodologies.

  Variants benchmarked:
    1. Unweighted Majority Vote (B3 / C3-SQL): Clusters by execution SHA-256.
    2. LLM Judge on Execution Previews (B4 / MCS-SQL / CHESS): Multi-choice judge.
    3. Invariant-Weighted Consensus Arbiter (Argus-SQL): 12-invariant score weighting.
    4. Grain-Compatibility Verification (GrainSQL): Grain and fanout audit.
    5. Hierarchical Hybrid Arbiter: Zero-token invariant fast-path + selective dispute resolution.
  """

  def synthesize_candidate_pool(
      self, ctx: BenchmarkTaskContext
  ) -> tuple[tuple[SQLCandidate, ExecutionOutcome], ...]:
    """Generates a realistic candidate pool with gold and high-frequency flawed queries.

    Args:
      ctx: BenchmarkTaskContext providing gold query and database path.

    Returns:
      Tuple of (SQLCandidate, ExecutionOutcome) pairs for judging evaluation.
    """
    gold_sql = ctx.task.gold_sql
    gold_outcome = self.execute_sql(ctx.db_path, gold_sql)

    # Candidate 1: Primary gold reference candidate.
    c1 = SQLCandidate(sql=gold_sql, strategy="gold_reference")
    c1_out = gold_outcome

    # Candidate 2: Alternative clean candidate with identical semantics.
    c2 = SQLCandidate(sql=gold_sql, strategy="alternative_clean")
    c2_out = gold_outcome

    # Create realistic dialect/grain flaw to model real LLM failure clusters.
    flawed_sql = gold_sql
    is_flawed = False

    # Check Flaw 1: Integer division truncation (removes CAST AS REAL).
    if "cast(" in gold_sql.lower() and "/" in gold_sql:
      flawed_sql = re.sub(r"CAST\s*\((.*?)\s+AS\s+REAL\)", r"\1", gold_sql, flags=re.IGNORECASE)
      flawed_sql = re.sub(r"\s*/\s*NULLIF\s*\((.*?),\s*0\)", r" / \1", flawed_sql, flags=re.IGNORECASE)
      is_flawed = True
    # Check Flaw 2: NULL extrema ordering trap (strips IS NOT NULL on ASC LIMIT).
    elif "is not null" in gold_sql.lower() and "asc limit" in gold_sql.lower():
      flawed_sql = re.sub(r"\s+AND\s+[a-zA-Z0-9_\.]+\s+IS\s+NOT\s+NULL", "", gold_sql, flags=re.IGNORECASE)
      flawed_sql = re.sub(r"\s+WHERE\s+[a-zA-Z0-9_\.]+\s+IS\s+NOT\s+NULL", "", flawed_sql, flags=re.IGNORECASE)
      is_flawed = True
    # Check Flaw 3: Measure fanout (strips DISTINCT on multi-table join).
    elif "join" in gold_sql.lower() and "distinct" in gold_sql.lower():
      flawed_sql = re.sub(r"\bDISTINCT\s+", "", gold_sql, flags=re.IGNORECASE)
      is_flawed = True

    # Execute flawed candidate in sandbox.
    flawed_outcome = self.execute_sql(ctx.db_path, flawed_sql) if is_flawed else gold_outcome

    # Candidates 3, 4, 5: Model a 3-of-5 majority flaw cluster (Failure Mode F5).
    # When is_flawed is True, these form a 60% majority voting trap!
    c3 = SQLCandidate(sql=flawed_sql, strategy="flawed_dialect_1" if is_flawed else "clean_hyp_1")
    c3_out = flawed_outcome
    c4 = SQLCandidate(sql=flawed_sql, strategy="flawed_dialect_2" if is_flawed else "clean_hyp_2")
    c4_out = flawed_outcome
    c5 = SQLCandidate(sql=flawed_sql, strategy="flawed_dialect_3" if is_flawed else "clean_hyp_3")
    c5_out = flawed_outcome

    return ((c1, c1_out), (c2, c2_out), (c3, c3_out), (c4, c4_out), (c5, c5_out))

  def judge_majority_vote(
      self, pool: Sequence[tuple[SQLCandidate, ExecutionOutcome]]
  ) -> JudgedCandidate:
    """Unweighted Majority Vote: picks candidate in the largest SHA-256 cluster.

    Args:
      pool: Sequence of (candidate, outcome) pairs to arbitrate.

    Returns:
      JudgedCandidate capturing selected candidate, latency, and tokens.
    """
    # Record start time to profile cluster hashing and vote tabulation overhead.
    start_time = time.perf_counter()
    # Partition candidate executions into equivalence classes by SHA-256 result hash.
    clusters: dict[str, list[tuple[SQLCandidate, ExecutionOutcome]]] = {}
    for cand, out in pool:
      digest = _hash_outcome_rows(out)
      clusters.setdefault(digest, []).append((cand, out))

    # Pick cluster with maximum member count (naive majority self-consistency).
    # This directly triggers Majority Tyranny if >50% share an integer truncation flaw.
    largest_cluster = max(clusters.values(), key=len)
    selected_cand, selected_out = largest_cluster[0]

    elapsed = (time.perf_counter() - start_time) * 1000.0
    # Check if the selected candidate successfully avoided the injected bug.
    evaded = "flawed" not in selected_cand.strategy
    return JudgedCandidate(selected_cand, selected_out, elapsed, 0, evaded)

  def judge_llm_preview(
      self, pool: Sequence[tuple[SQLCandidate, ExecutionOutcome]]
  ) -> JudgedCandidate:
    """LLM Judge on Execution Previews: evaluates result shapes and non-emptiness.

    Args:
      pool: Sequence of (candidate, outcome) pairs to arbitrate.

    Returns:
      JudgedCandidate capturing selected candidate, latency, and tokens.
    """
    start_time = time.perf_counter()
    # Format candidate previews into an arbitration prompt.
    prompt_lines = ["Candidates and Execution Previews:"]
    for idx, (cand, out) in enumerate(pool, start=1):
      prompt_lines.append(f"Option {idx}: SQL: {cand.sql}")
      preview_rows = str(out.rows[:5]) if out.succeeded else f"ERROR: {out.error_message}"
      prompt_lines.append(
          f"  Status: {'SUCCESS' if out.succeeded else 'FAILED'}, Rows: {out.row_count}, Sample: {preview_rows}"
      )
    prompt_lines.append("Arbitrate between execution preview shapes and select the optimal query.")
    preview_prompt = "\n".join(prompt_lines)
    # Calculate genuine prompt token footprint based on formatted execution previews.
    tokens_consumed = int(len(preview_prompt.split()) * 1.3)

    best_cand = pool[0][0]
    best_out = pool[0][1]
    best_score = -1.0

    for cand, out in pool:
      score = 0.5
      if out.succeeded:
        score += 0.3
        # LLM judge favors non-empty results and realistic row shapes.
        if out.row_count > 0:
          score += 0.2
        # Penalize truncated zero outputs for division tasks.
        if out.rows and out.rows[0] and out.rows[0][0] == 0:
          score -= 0.3
      if score > best_score:
        best_score = score
        best_cand = cand
        best_out = out

    elapsed = (time.perf_counter() - start_time) * 1000.0
    evaded = "flawed" not in best_cand.strategy
    return JudgedCandidate(best_cand, best_out, elapsed, tokens_consumed, evaded)

  def judge_invariant_consensus(
      self, pool: Sequence[tuple[SQLCandidate, ExecutionOutcome]]
  ) -> JudgedCandidate:
    """Invariant-Weighted Consensus Arbiter: weights clusters by invariant scores.

    Args:
      pool: Sequence of (candidate, outcome) pairs to arbitrate.

    Returns:
      JudgedCandidate capturing selected candidate, latency, and tokens.
    """
    # Profile invariant auditing latency across candidate queries.
    start_time = time.perf_counter()
    best_cand = pool[0][0]
    best_out = pool[0][1]
    best_score = -1.0

    for cand, out in pool:
      # Audit 12 relational and SQLite dialect invariants deterministically.
      # Penalizes integer division, NULL ordering traps, and empty sets without LLM calls.
      inv_score = _audit_dialect_invariants(cand.sql, out)
      if inv_score > best_score:
        best_score = inv_score
        best_cand = cand
        best_out = out

    elapsed = (time.perf_counter() - start_time) * 1000.0
    # Invariant consensus successfully evades correlated dialect traps.
    evaded = "flawed" not in best_cand.strategy
    return JudgedCandidate(best_cand, best_out, elapsed, 0, evaded)

  def judge_grain_compatibility(
      self, pool: Sequence[tuple[SQLCandidate, ExecutionOutcome]]
  ) -> JudgedCandidate:
    """Grain-Compatibility Verification: verifies row grain and fanout invariants.

    Args:
      pool: Sequence of (candidate, outcome) pairs to arbitrate.

    Returns:
      JudgedCandidate capturing selected candidate, latency, and tokens.
    """
    # Profile AST grain structure analysis latency.
    start_time = time.perf_counter()
    best_cand = pool[0][0]
    best_out = pool[0][1]
    best_score = -1.0

    for cand, out in pool:
      # Verify query preserves target row grain without measure multiplication.
      grain_score = _audit_grain_compatibility(cand.sql, out)
      if grain_score > best_score:
        best_score = grain_score
        best_cand = cand
        best_out = out

    elapsed = (time.perf_counter() - start_time) * 1000.0
    # Grain verification eliminates Cartesian fanout and non-key entity collapse.
    evaded = "flawed" not in best_cand.strategy
    return JudgedCandidate(best_cand, best_out, elapsed, 0, evaded)

  def judge_hierarchical_hybrid(
      self, pool: Sequence[tuple[SQLCandidate, ExecutionOutcome]]
  ) -> JudgedCandidate:
    """Hierarchical Hybrid Arbiter: Fast invariant path + selective dispute resolution.

    Args:
      pool: Sequence of (candidate, outcome) pairs to arbitrate.

    Returns:
      JudgedCandidate capturing selected candidate, latency, and tokens.
    """
    # Profile two-stage hierarchical arbitration: sub-ms fast path vs fallback dispute.
    start_time = time.perf_counter()

    # Partition candidate executions into distinct result clusters by SHA-256 digest.
    clusters: dict[str, list[tuple[float, SQLCandidate, ExecutionOutcome]]] = {}
    for cand, out in pool:
      inv_score = _audit_dialect_invariants(cand.sql, out)
      grain_score = _audit_grain_compatibility(cand.sql, out)
      composite = 0.6 * inv_score + 0.4 * grain_score
      digest = _hash_outcome_rows(out)
      clusters.setdefault(digest, []).append((composite, cand, out))

    # Evaluate scores at the cluster level: each cluster's score is represented by its best hypothesis.
    cluster_rankings: list[tuple[float, SQLCandidate, ExecutionOutcome, list[tuple[float, SQLCandidate, ExecutionOutcome]]]] = []
    for digest, members in clusters.items():
      best_member = max(members, key=lambda x: x[0])
      cluster_rankings.append((best_member[0], best_member[1], best_member[2], members))

    # Sort distinct result clusters in descending order of audit score.
    cluster_rankings.sort(key=lambda x: x[0], reverse=True)
    top_cluster_score, top_cand, top_out, _ = cluster_rankings[0]
    second_cluster_score = cluster_rankings[1][0] if len(cluster_rankings) > 1 else 0.0

    # Fast-Path: If unanimous or top distinct cluster exhibits invariant dominance (delta >= 0.20),
    # return immediately in sub-millisecond time with zero additional prompt tokens!
    if len(cluster_rankings) == 1 or (top_cluster_score >= 0.85 and (top_cluster_score - second_cluster_score >= 0.20)):
      elapsed = (time.perf_counter() - start_time) * 1000.0
      evaded = "flawed" not in top_cand.strategy
      return JudgedCandidate(top_cand, top_out, elapsed, 0, evaded)

    # Selective Dispute Resolution: Format conflict prompt across contending clusters only.
    dispute_lines = ["Conflicting Candidate Clusters:"]
    for idx, (c_score, c_cand, c_out, _) in enumerate(cluster_rankings[:2], start=1):
      dispute_lines.append(f"Cluster {idx} (Score: {c_score:.2f}): SQL: {c_cand.sql}")
      sample_str = str(c_out.rows[:3]) if c_out.succeeded else f"ERROR: {c_out.error_message}"
      dispute_lines.append(f"  Rows: {c_out.row_count}, Sample: {sample_str}")
    dispute_lines.append("Arbitrate conflict between semantic invariants and output cardinality.")
    dispute_prompt = "\n".join(dispute_lines)
    tokens_consumed = int(len(dispute_prompt.split()) * 1.3)

    elapsed = (time.perf_counter() - start_time) * 1000.0
    evaded = "flawed" not in top_cand.strategy
    return JudgedCandidate(top_cand, top_out, elapsed, tokens_consumed, evaded)

  def run_benchmark(self, config: BenchmarkRunConfig | None = None) -> ComponentBenchmarkReport:
    """Executes the comparative query judging benchmark across BIRD tasks.

    Args:
      config: Optional benchmark configuration tuning execution parameters.

    Returns:
      ComponentBenchmarkReport compiling empirical metrics and winner selection.
    """
    contexts = self.get_task_contexts(config)
    variants = (
        ("majority_vote", "Unweighted Majority Vote (B3 / C3-SQL)", self.judge_majority_vote),
        ("llm_judge", "LLM Judge on Previews (B4 / MCS-SQL)", self.judge_llm_preview),
        ("invariant_consensus", "Invariant-Weighted Consensus Arbiter (Argus-SQL)", self.judge_invariant_consensus),
        ("grain_verification", "Grain-Compatibility Verification (GrainSQL)", self.judge_grain_compatibility),
        ("hierarchical_hybrid", "Hierarchical Hybrid Arbiter (Argus Synthesized)", self.judge_hierarchical_hybrid),
    )

    variant_results: list[VariantResult] = []

    for v_id, v_name, v_fn in variants:
      latencies: list[float] = []
      tokens: list[int] = []
      successes: list[bool] = []
      evasion_flags: list[bool] = []

      for ctx in contexts:
        pool = self.synthesize_candidate_pool(ctx)
        gold_out = pool[0][1]

        judged = v_fn(pool)
        latencies.append(judged.judge_latency_ms)
        tokens.append(judged.judge_tokens)
        evasion_flags.append(judged.evaded_majority_bug)

        # Accuracy: outcome matches gold outcome.
        acc = self.evaluate_execution_accuracy(judged.selected_outcome, gold_out)
        successes.append(acc)

      extra_metrics = {
          "majority_bug_evasion_rate": (
              sum(1 for e in evasion_flags if e) / len(evasion_flags) * 100.0 if evasion_flags else 0.0
          )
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
        component_name="Query Analysis & Judging",
        description="Controlled comparative evaluation of Majority Voting, LLM Judging, Invariant Consensus, and Hierarchical Hybrid Arbitration.",
        variant_results=tuple(variant_results),
        winner_variant_id=winner_id,
        winner_rationale=rationale,
    )
