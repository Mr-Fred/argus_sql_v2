"""Hierarchical Hybrid Arbiter for multi-candidate SQL verification and judging.

Unifies zero-token 12-invariant consensus fast-path, origin-lineage collapsing,
projection-header alignment tie-breaking, GrainSQL grain-compatibility auditing,
and selective LLM execution-preview arbitration with exact token accounting.
"""

from collections.abc import Sequence
import hashlib
import logging
import re
import time

from argus_sql.adapters.types import BatchLLMPort
from argus_sql.adapters.types import LLMCompletionRequest
from argus_sql.contracts.types import ExecutionOutcome
from argus_sql.contracts.types import IntentFrame
from argus_sql.contracts.types import LinkedSchemaContext
from argus_sql.contracts.types import QueryDifficulty
from argus_sql.contracts.types import SQLCandidate
from argus_sql.contracts.types import VerifiedCandidate
from argus_sql.verification.consensus_arbiter import _candidate_rank_key
from argus_sql.verification.consensus_arbiter import _origin_strategy
from argus_sql.verification.consensus_arbiter import _projection_alignment_score
from argus_sql.verification.consensus_arbiter import compute_candidate_weight
from argus_sql.verification.exceptions import VerificationError
from argus_sql.verification.semantic_verifier import audit_candidate_invariants
from argus_sql.verification.types import VerifierConfig

# Module-level logger following Google Python Style Guide lazy-% conventions.
_LOGGER = logging.getLogger(__name__)


def _normalize_sql_compare(sql: str) -> str:
  """Normalizes whitespace, trailing semicolons, and case for SQL comparison."""
  return re.sub(r"\s+", " ", sql.strip().rstrip(";")).lower()


def _hash_outcome_rows(outcome: ExecutionOutcome) -> str:
  """Computes deterministic SHA-256 digest over normalized outcome rows.

  Args:
    outcome: Sandbox execution outcome.

  Returns:
    Hexadecimal string digest clustering identical result tuples.
  """
  # Cluster failed outcomes by truncated error prefix so identical errors group together.
  if not outcome.succeeded:
    return f"ERR:{outcome.error_message[:40]}"
  # Reuse precomputed sandbox result signature when available to avoid re-hashing.
  if outcome.result_signature:
    return outcome.result_signature

  # Round floats to 4 decimal places to normalize IEEE-754 representation noise.
  norm_rows: list[str] = []
  for row in outcome.rows:
    norm_cells: list[str] = []
    for cell in row:
      if isinstance(cell, float):
        norm_cells.append(f"{cell:.4f}")
      else:
        norm_cells.append(str(cell).strip())
    norm_rows.append("|".join(norm_cells))

  return hashlib.sha256("\n".join(norm_rows).encode("utf-8")).hexdigest()[:16]


def _audit_grain_compatibility(
    sql: str,
    outcome: ExecutionOutcome,
    linked_context: LinkedSchemaContext,
) -> float:
  """Audits relational grain compatibility, penalizing measure fanout multiplication.

  Args:
    sql: Candidate SQL query.
    outcome: Sandbox execution outcome.
    linked_context: Grounded schema context with active foreign keys.

  Returns:
    Normalized grain score in [0.0, 1.0].
  """
  del linked_context
  # Failed queries always score zero on relational grain compatibility.
  if not outcome.succeeded:
    return 0.0

  score = 1.0
  low_sql = sql.lower()

  # Relational invariant 1: Cartesian measure fanout penalty.
  # Joining across foreign keys while summing/averaging additive measures without
  # GROUP BY or DISTINCT multiplies metrics by child row multiplicity.
  # Note: COUNT(*) over joins is intentionally allowed (counting child rows).
  has_join = "join" in low_sql or "," in low_sql.split("from")[-1].split("where")[0]
  has_additive_measure = any(agg in low_sql for agg in ("sum(", "avg("))
  has_group_or_distinct = "group by" in low_sql or "distinct" in low_sql
  if has_join and has_additive_measure and not has_group_or_distinct:
    score -= 0.40

  # Relational invariant 2: Grouping by non-key dimensional attributes risks
  # collapsing homonymous entities. Scoped strictly to the GROUP BY clause.
  if "group by" in low_sql:
    gb_match = re.search(
        r"\bgroup\s+by\s+(.*?)(?=\bhaving\b|\bwindow\b|\border\s+by\b|\blimit\b|;|$)",
        low_sql,
        re.DOTALL,
    )
    if gb_match:
      gb_clause = gb_match.group(1)
      # Recognize relational primary/foreign key identifiers across BIRD schemas.
      has_key_in_group_by = any(
          k in gb_clause for k in ("id", "key", "_id", "_pk", "cds", "code", "year", "ym")
      )
      if not has_key_in_group_by:
        score -= 0.15

  # Foreign-key path invariant: penalize unconstrained Cartesian cross joins.
  if (
      re.search(r"\bjoin\b", low_sql)
      and " on " not in low_sql
      and " using" not in low_sql
      and "natural join" not in low_sql
  ):
    score -= 0.35

  return max(0.0, score)


class HierarchicalHybridArbiter:
  """Hierarchical query arbiter combining invariant consensus with preview arbitration."""

  def __init__(
      self,
      llm: BatchLLMPort | None = None,
      config: VerifierConfig | None = None,
  ) -> None:
    """Initializes the arbiter with optional LLM judge port and scoring weights.

    Args:
      llm: Optional BatchLLMPort used solely for ambiguous clean-cluster ties.
      config: Optional VerifierConfig governing penalty multipliers and thresholds.
    """
    # Retain optional LLM port strictly for clean multi-cluster disputes.
    self._llm = llm
    # Default to canonical invariant penalty multipliers and diversity bonus.
    self._config = config or VerifierConfig()

  def _build_minimal_intent(
      self, question: str, linked_context: LinkedSchemaContext
  ) -> IntentFrame:
    """Constructs a semantic IntentFrame when caller omits Stage 1 intent."""
    # Normalize question cues when caller invokes QueryJudgePort without Stage 1 intent.
    del linked_context
    q_low = question.lower()
    # Infer floating-point ratio and extrema expectations from surface terms.
    has_div_cues = any(
        c in q_low for c in ("rate", "ratio", "percent", "average", "proportion")
    )
    has_extrema = any(
        c in q_low
        for c in ("most", "least", "top", "highest", "lowest", "best", "worst")
    )
    # Build minimal IntentFrame preserving semantic verifier compatibility.
    return IntentFrame(
        raw_question=question,
        canonical_question=question.strip(),
        disfluencies_removed=0,
        entities=(),
        requires_floating_division=has_div_cues,
        requires_extrema_order=has_extrema,
        expected_projection_arity=1,
        complexity=QueryDifficulty.MODERATE,
        strict_single_column=False,
        has_followup_projection=False,
        evidence="",
    )

  def format_dispute_prompt(
      self,
      cluster_rankings: Sequence[
          tuple[float, SQLCandidate, ExecutionOutcome, tuple[int, ...]]
      ],
      linked_context: LinkedSchemaContext,
      question: str,
      evidence: str = "",
  ) -> str:
    """Formats an arbitration prompt contrasting contending clean clusters.

    Args:
      cluster_rankings: Sorted sequence of (score, candidate, outcome, indices).
      linked_context: Grounded LinkedSchemaContext.
      question: User question text.
      evidence: Optional external domain knowledge / formula hints.

    Returns:
      Formatted arbitration prompt string for LLM judge pass.
    """
    ev_line = f"\nExternal Evidence: {evidence}" if evidence.strip() else ""
    prompt_lines = [
        "You are an expert relational database arbiter evaluating competing SQL candidates.",
        f"Database Schema:\n{linked_context.ddl_prompt}",
        f"Question: {question}{ev_line}",
        "\nCompeting SQL Candidates and Execution Previews:",
    ]

    for idx, (score, cand, out, _) in enumerate(cluster_rankings[:3], start=1):
      preview_str = (
          str(out.rows[:3]) if out.succeeded else f"ERROR: {out.error_message}"
      )
      prompt_lines.append(f"\n[Candidate {idx}] (Score: {score:.2f})")
      prompt_lines.append(f"SQL: {cand.sql}")
      prompt_lines.append(
          f"Columns: {out.column_names} | Row Count: {out.row_count} | Sample: {preview_str}"
      )

    prompt_lines.append(
        "\nInstruction: Select the single candidate that accurately answers the Question "
        "and follows External Evidence. Reply with `Candidate <N>` and output its SQL in ```sql ... ```."
    )
    return "\n".join(prompt_lines)

  def select_best_candidate(
      self,
      candidates: Sequence[SQLCandidate],
      outcomes: Sequence[ExecutionOutcome],
      linked_context: LinkedSchemaContext,
      question: str,
      intent: IntentFrame | None = None,
      repaired_flags: Sequence[bool] | None = None,
  ) -> VerifiedCandidate:
    """Selects the optimal verified SQL candidate satisfying QueryJudgePort.

    Args:
      candidates: Sequence of generated SQL candidate hypotheses.
      outcomes: ExecutionOutcome instances aligned 1-to-1 with candidates.
      linked_context: LinkedSchemaContext with grounded schema metadata.
      question: Natural language question or canonical utterance.
      intent: Optional Stage 1 IntentFrame for full 12-invariant fidelity.
      repaired_flags: Optional flags marking repaired candidates.

    Returns:
      Winning VerifiedCandidate contract.

    Raises:
      VerificationError: If candidates and outcomes lengths mismatch or pool is empty.
    """
    winner, _, _ = self.select_best_with_telemetry(
        candidates=candidates,
        outcomes=outcomes,
        linked_context=linked_context,
        question=question,
        intent=intent,
        repaired_flags=repaired_flags,
    )
    return winner

  def select_best_with_telemetry(
      self,
      candidates: Sequence[SQLCandidate],
      outcomes: Sequence[ExecutionOutcome],
      linked_context: LinkedSchemaContext,
      question: str,
      intent: IntentFrame | None = None,
      repaired_flags: Sequence[bool] | None = None,
  ) -> tuple[VerifiedCandidate, tuple[VerifiedCandidate, ...], int]:
    """Selects winning candidate and returns `(winner, all_verified, judge_tokens)`.

    Args:
      candidates: Sequence of generated SQL candidate hypotheses.
      outcomes: ExecutionOutcome instances aligned 1-to-1 with candidates.
      linked_context: LinkedSchemaContext with grounded schema metadata.
      question: Natural language question or canonical utterance.
      intent: Optional Stage 1 IntentFrame preserving evidence & projection arity.
      repaired_flags: Optional flags marking repaired candidates.

    Returns:
      Triple `(winning_candidate, all_verified_candidates, judge_tokens_consumed)`.
    """
    # Delegate to full-metrics arbiter while preserving legacy 3-tuple contract.
    winner, all_verified, judge_tokens, _, _, _ = self.select_best_with_metrics(
        candidates=candidates,
        outcomes=outcomes,
        linked_context=linked_context,
        question=question,
        intent=intent,
        repaired_flags=repaired_flags,
    )
    return (winner, all_verified, judge_tokens)

  def select_best_with_metrics(
      self,
      candidates: Sequence[SQLCandidate],
      outcomes: Sequence[ExecutionOutcome],
      linked_context: LinkedSchemaContext,
      question: str,
      intent: IntentFrame | None = None,
      repaired_flags: Sequence[bool] | None = None,
  ) -> tuple[
      VerifiedCandidate,
      tuple[VerifiedCandidate, ...],
      int,
      float,
      float,
      int,
  ]:
    """Selects winner and returns full token, uncached latency, and cache metrics.

    Executes a 3-tier hierarchical arbitration:
    1. Audit all 12 dialect/relational invariants + GrainSQL grain compatibility.
    2. Collapse derived repair lineages (`_origin_strategy`) and gate diversity
       bonuses strictly to invariant-clean equivalence clusters.
    3. Break multi-cluster clean ties via projection header alignment, resorting
       to selective LLM preview arbitration only when clean clusters genuinely conflict.

    Args:
      candidates: Sequence of generated SQL candidate hypotheses.
      outcomes: ExecutionOutcome instances aligned 1-to-1 with candidates.
      linked_context: LinkedSchemaContext with grounded schema metadata.
      question: Natural language question or canonical utterance.
      intent: Optional Stage 1 IntentFrame preserving evidence & projection arity.
      repaired_flags: Optional flags marking repaired candidates.

    Returns:
      Tuple `(winner, all_verified, judge_tokens, observed_ms, uncached_ms,
      cache_hits)`.

    Raises:
      VerificationError: If candidates and outcomes lengths mismatch or pool is empty.
    """
    # Reject empty or misaligned candidate/outcome pools upfront.
    if not candidates or len(candidates) != len(outcomes):
      raise VerificationError(
          f"Candidate pool size ({len(candidates)}) must match outcome pool size"
          f" ({len(outcomes)}) and be non-empty."
      )
    if repaired_flags is not None and len(repaired_flags) != len(candidates):
      raise VerificationError(
          "repaired_flags length must match candidates 1-to-1."
      )

    # Preserve caller-supplied Stage 1 intent (with evidence & arity) when available.
    eff_intent = intent or self._build_minimal_intent(question, linked_context)
    rep_flags = (
        tuple(repaired_flags)
        if repaired_flags is not None
        else tuple("repair" in c.strategy.lower() for c in candidates)
    )

    verified_list: list[VerifiedCandidate] = []
    candidate_scores: list[float] = []
    proj_scores: list[float] = []

    # Score every candidate using both 12 dialect/relational invariants and grain rules.
    for cand, out, is_rep in zip(candidates, outcomes, rep_flags, strict=True):
      issues = audit_candidate_invariants(
          candidate=cand,
          outcome=out,
          intent=eff_intent,
          linked_schema=linked_context,
          enable_semantic_checks=self._config.enable_semantic_invariants,
      )
      inv_score = compute_candidate_weight(
          outcome=out,
          issues_severities=[iss.severity for iss in issues],
          config=self._config,
      )
      grain_score = _audit_grain_compatibility(cand.sql, out, linked_context)
      # Multiplicative grain tie-breaker (97% invariant base + 3% grain modulation):
      # guarantees Theorem 1(b) unconditionally — any issue-free singleton
      # (w >= 0.97 even at grain=0.0) strictly dominates 2 WARNING candidates
      # (w <= 2 * 0.48 = 0.96) while still ranking grain-clean ties higher.
      composite = inv_score * (0.97 + (0.03 * grain_score))
      # Non-executing SQL must never earn non-zero consensus weight from grain score.
      if not out.succeeded:
        composite = 0.0
      candidate_scores.append(composite)

      ver = VerifiedCandidate(
          candidate=cand,
          outcome=out,
          issues=tuple(issues),
          consensus_weight=round(composite, 4),
          was_repaired=is_rep,
      )
      verified_list.append(ver)
      # Score column-header alignment with user question for tie-breaking.
      proj_scores.append(
          _projection_alignment_score(out, eff_intent)
          if self._config.enable_semantic_invariants
          else 0.0
      )

    # Group candidates into execution-equivalence clusters via result digest.
    clusters: dict[str, list[int]] = {}
    for idx, out in enumerate(outcomes):
      digest = _hash_outcome_rows(out)
      clusters.setdefault(digest, []).append(idx)

    clean_indices = {
        i
        for i, vc in enumerate(verified_list)
        if vc.outcome.succeeded
        and not any(iss.severity == "ERROR" for iss in vc.issues)
    }
    clean_scores = [candidate_scores[i] for i in clean_indices]
    min_clean_score = min(clean_scores) if clean_scores else None

    cluster_rankings: list[
        tuple[float, float, SQLCandidate, ExecutionOutcome, tuple[int, ...]]
    ] = []
    for member_indices in clusters.values():
      # Deduplicate strategy support per originating lineage (`_origin_strategy`)
      # so derived repairs never inflate support against independent strategies.
      best_by_origin: dict[str, int] = {}
      for idx in member_indices:
        origin = _origin_strategy(candidates[idx].strategy)
        prev_idx = best_by_origin.get(origin)
        rank_key = _candidate_rank_key(verified_list[idx], proj_scores[idx])
        if prev_idx is None or rank_key > _candidate_rank_key(
            verified_list[prev_idx], proj_scores[prev_idx]
        ):
          best_by_origin[origin] = idx

      best_idx = max(
          member_indices,
          key=lambda i: _candidate_rank_key(verified_list[i], proj_scores[i]),
      )
      best_score = candidate_scores[best_idx]
      has_error = any(
          iss.severity == "ERROR" for iss in verified_list[best_idx].issues
      )

      # Gate diversity bonus strictly to zero-issue (neither ERROR nor WARNING)
      # distinct origin lineages, matching `consensus_arbiter.py` semantics.
      clean_origins = {
          orig
          for orig, idx in best_by_origin.items()
          if verified_list[idx].outcome.succeeded and not verified_list[idx].issues
      }
      diversity_bonus = (
          max(0, len(clean_origins) - 1) * self._config.strategy_diversity_bonus
          if not has_error
          else 0.0
      )
      # Sum clean origin weights + diversity bonus, matching consensus arbiter semantics.
      origin_weight_sum = sum(
          candidate_scores[idx] for idx in best_by_origin.values()
      )
      total_cluster_score = min(1.5, origin_weight_sum + diversity_bonus)

      # Ensure flawed clusters with ERROR invariants never outscore clean ones.
      if (has_error or not outcomes[best_idx].succeeded) and min_clean_score is not None:
        total_cluster_score = min(
            total_cluster_score, max(0.0, min_clean_score - 0.05)
        )

      cluster_rankings.append((
          round(total_cluster_score, 6),
          proj_scores[best_idx],
          candidates[best_idx],
          outcomes[best_idx],
          tuple(member_indices),
      ))

    # Order clusters by (has_any_clean_exec, total_score, projection_alignment, speed).
    cluster_rankings.sort(
        key=lambda row: (
            any(i in clean_indices for i in row[4]),
            row[0],
            row[1],
            -min(outcomes[i].execution_time_ms for i in row[4]),
        ),
        reverse=True,
    )
    top_score, _, _, _, top_indices = cluster_rankings[0]
    second_score = cluster_rankings[1][0] if len(cluster_rankings) > 1 else 0.0

    # Track strictly issue-free candidates so LLM dispute resolution only fires
    # on genuine ties among zero-issue clusters (preserving Theorem 1(b) fast-path).
    issue_free_indices = {
        i
        for i, vc in enumerate(verified_list)
        if vc.outcome.succeeded and not vc.issues
    }
    issue_free_cluster_count = sum(
        1 for row in cluster_rankings if any(i in issue_free_indices for i in row[4])
    )
    # Fall back to error-free clusters only when zero issue-free clusters exist.
    clean_cluster_count = sum(
        1 for row in cluster_rankings if any(i in clean_indices for i in row[4])
    )
    dispute_cluster_count = (
        issue_free_cluster_count
        if issue_free_cluster_count > 0
        else clean_cluster_count
    )
    is_unanimous = len(cluster_rankings) == 1
    is_dominant = top_score >= 0.80 and (top_score - second_score >= 0.15)

    # Fast-Path: Skip LLM dispute call unless 2+ competing clusters genuinely tie.
    if (
        is_unanimous
        or is_dominant
        or dispute_cluster_count < 2
        or self._llm is None
    ):
      best_cand_idx = max(
          top_indices,
          key=lambda i: _candidate_rank_key(verified_list[i], proj_scores[i]),
      )
      return (verified_list[best_cand_idx], tuple(verified_list), 0, 0.0, 0.0, 0)

    # Selective Execution Preview Arbitration via BatchLLMPort on genuine ties.
    # Restrict dispute candidates to issue-free clusters when at least 2 exist.
    eligible_rankings = (
        [
            row
            for row in cluster_rankings
            if any(i in issue_free_indices for i in row[4])
        ]
        if issue_free_cluster_count >= 2
        else cluster_rankings
    )
    dispute_input = [
        (r[0], r[2], r[3], r[4]) for r in eligible_rankings[:3]
    ]
    dispute_prompt = self.format_dispute_prompt(
        dispute_input,
        linked_context,
        eff_intent.canonical_question,
        evidence=eff_intent.evidence,
    )
    request = LLMCompletionRequest(
        request_id=f"judge-{int(time.time() * 1000)}",
        system_prompt=(
            "You are an expert SQLite arbitrator. Compare candidate SQL queries "
            "and execution outputs, then select the best candidate."
        ),
        user_prompt=dispute_prompt,
        strategy_tag="preview_judge",
        temperature=0.0,
    )

    # Track judge LLM wall time, standalone uncached latency, and cache hits.
    judge_tokens = 0
    obs_judge_ms = 0.0
    unc_judge_ms = 0.0
    judge_cache_hits = 0
    t0_ns = time.perf_counter_ns()
    try:
      # Dispatch single deterministic arbitration prompt over competing previews.
      response = self._llm.batch_complete((request,))[0]
      obs_judge_ms = round((time.perf_counter_ns() - t0_ns) / 1_000_000.0, 3)
      judge_cache_hits = 1 if response.from_cache else 0
      # Preserve originating uncached latency across SHA-256 deduplication hits.
      reported_ms = response.effective_latency_ms
      unc_judge_ms = (
          reported_ms
          if reported_ms > 0.0
          else (obs_judge_ms if judge_cache_hits == 0 else 0.0)
      )
      judge_tokens = response.logical_tokens
      # Match normalized SQL if echoed by the LLM judge.
      norm_judge_sql = _normalize_sql_compare(response.sql_text)
      if norm_judge_sql:
        for idx, cand in enumerate(candidates):
          if _normalize_sql_compare(cand.sql) == norm_judge_sql:
            # Return verified candidate matching echoed SQL with full telemetry.
            return (
                verified_list[idx],
                tuple(verified_list),
                judge_tokens,
                obs_judge_ms,
                unc_judge_ms,
                judge_cache_hits,
            )
      # Fallback: match explicit `Candidate <1|2|3>` choice in raw judge response.
      choice_m = re.search(
          r"\bCandidate\s+(\d+)\b", response.raw_text, re.IGNORECASE
      )
      if choice_m is not None:
        chosen_pos = int(choice_m.group(1)) - 1
        if 0 <= chosen_pos < len(dispute_input):
          # Map chosen cluster index back to its highest-ranked clean member.
          chosen_indices = dispute_input[chosen_pos][3]
          chosen_idx = max(
              chosen_indices,
              key=lambda i: _candidate_rank_key(verified_list[i], proj_scores[i]),
          )
          return (
              verified_list[chosen_idx],
              tuple(verified_list),
              judge_tokens,
              obs_judge_ms,
              unc_judge_ms,
              judge_cache_hits,
          )
    except Exception as err:
      # Attribute failed network wait to LLM latency before safe top-cluster fallback.
      obs_judge_ms = round((time.perf_counter_ns() - t0_ns) / 1_000_000.0, 3)
      unc_judge_ms = obs_judge_ms
      _LOGGER.warning(
          "LLM preview arbitration failed: %s; falling back to top cluster.", err
      )

    # Fall back safely to the highest-scoring verified equivalence cluster.
    best_cand_idx = max(
        top_indices,
        key=lambda i: _candidate_rank_key(verified_list[i], proj_scores[i]),
    )
    return (
        verified_list[best_cand_idx],
        tuple(verified_list),
        judge_tokens,
        obs_judge_ms,
        unc_judge_ms,
        judge_cache_hits,
    )
