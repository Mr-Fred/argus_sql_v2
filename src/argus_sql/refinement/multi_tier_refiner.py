"""Multi-Tier Diagnostic Self-Correction and Execution Repair Engine.

Implements RefinementEnginePort orchestrating Tier 1 safe algebraic AST repair,
Tier 2 profile-guided literal relaxation (strictly on empty/NULL results),
Tier 3 grain fanout deduplication, and Tier 4 diagnostic syntax/LLM repair.
"""

import logging
import re
import time

from argus_sql.adapters.types import BatchLLMPort
from argus_sql.adapters.types import LLMCompletionRequest
from argus_sql.contracts.types import ExecutionOutcome
from argus_sql.contracts.types import IntentFrame
from argus_sql.contracts.types import LinkedSchemaContext
from argus_sql.contracts.types import SQLCandidate
from argus_sql.refinement.types import RepairResult
from argus_sql.refinement.types import RepairTier
from argus_sql.verification.dialect_invariants import rewrite_timestamp_bare_date_comparisons
from argus_sql.verification.relational_invariants import find_entity_name_grouping_rewrite
from argus_sql.verification.relational_invariants import mask_outer_sql
from argus_sql.verification.sql_repairer import _rewrite_uncast_divisions

# Module-level logger following Google Python Style Guide lazy-% conventions.
_LOGGER = logging.getLogger(__name__)

# Matches existing float promotion idioms (`CAST(... AS REAL)`, `100.0 *`, `/ 2.0`).
_FLOAT_PROMOTION_RE = re.compile(
    r"\bCAST\s*\([\s\S]+?\bAS\s+(?:REAL|FLOAT|DOUBLE)\s*\)"
    r"|\b(?:AVG|TOTAL)\s*\("
    r"|\b\d+\.\d+\s*[*/]"
    r"|[*/]\s*\d+\.\d+",
    re.IGNORECASE,
)

# Captures `ORDER BY <col> [ASC] LIMIT <k>` (bare, table-qualified, or quoted).
_ORDER_ASC_LIMIT_RE = re.compile(
    r"^(ORDER\s+BY\s+((?:[a-zA-Z_][a-zA-Z0-9_]*\.)?"
    r"(?:`[^`]+`|\"[^\"]+\"|[a-zA-Z_][a-zA-Z0-9_.]*))"
    r"(?:\s+(ASC|DESC))?\s+LIMIT\s+\d+)",
    re.IGNORECASE,
)

# Aggregate/grouping/set-op SQL constructs where blind `SELECT DISTINCT` is unsafe.
_NON_LISTING_SQL_RE = re.compile(
    r"\b(?:DISTINCT|GROUP\s+BY|ORDER\s+BY|UNION|INTERSECT|EXCEPT)\b"
    r"|\b(?:COUNT|SUM|AVG|MIN|MAX|TOTAL)\s*\(",
    re.IGNORECASE,
)


def _extract_trigrams(text: str) -> frozenset[str]:
  """Generates boundary-padded character 3-grams from a normalized string.

  Args:
    text: Input string literal.

  Returns:
    Frozenset of character 3-grams including boundary whitespace shingles.
  """
  # Boundary padding invariant: double spaces ensure prefix and suffix shingles.
  padded = f"  {text.lower().strip()}  "
  if len(padded) < 3:
    return frozenset({padded})
  return frozenset(padded[i : i + 3] for i in range(len(padded) - 2))


def _jaccard_similarity(set_a: frozenset[str], set_b: frozenset[str]) -> float:
  """Computes Jaccard similarity between two character trigram sets.

  Args:
    set_a: First trigram frozenset.
    set_b: Second trigram frozenset.

  Returns:
    Normalized Jaccard coefficient in [0.0, 1.0].
  """
  # Guard empty trigram sets so similarity never divides by zero.
  if not set_a or not set_b:
    return 0.0
  # Compare shared shingles over union size for length-normalized overlap.
  inter = len(set_a & set_b)
  union = len(set_a | set_b)
  return inter / union if union > 0 else 0.0


def _is_empty_or_all_null_outcome(outcome: ExecutionOutcome) -> bool:
  """Returns True when `outcome` returned 0 rows or a single all-NULL row."""
  # Empty result sets indicate overly strict filters or ungrounded literals.
  if outcome.row_count == 0:
    return True
  # Single-row all-NULL scalar aggregates occur when SUM/MAX hits zero matches.
  return (
      outcome.row_count == 1
      and bool(outcome.rows)
      and all(cell is None for cell in outcome.rows[0])
  )


def _inject_outer_not_null_before_clause(
    sql_text: str,
    outer_mask: str,
    order_start: int,
    sort_col: str,
) -> str | None:
  """Safely injects `<sort_col> IS NOT NULL` into outer WHERE before GROUP/ORDER."""
  prefix = sql_text[:order_start].rstrip()
  suffix = sql_text[order_start:]
  prefix_mask = outer_mask[:order_start]

  # Skip compound set operations where outer WHERE semantics span multiple branches.
  if re.search(r"\b(?:UNION|INTERSECT|EXCEPT)\b", prefix_mask, re.IGNORECASE):
    return None

  # Locate outer GROUP BY or HAVING so WHERE/AND always precedes grouping clauses.
  group_m = re.search(r"\bGROUP\s+BY\b", prefix_mask, re.IGNORECASE)
  having_m = re.search(r"\bHAVING\b", prefix_mask, re.IGNORECASE)
  clause_cut = None
  if group_m is not None:
    clause_cut = group_m.start()
  elif having_m is not None:
    clause_cut = having_m.start()

  where_m = re.search(r"\bWHERE\b", prefix_mask, re.IGNORECASE)
  if where_m is not None and (clause_cut is None or where_m.start() < clause_cut):
    # Append into existing outer WHERE clause (before GROUP BY / HAVING / ORDER BY).
    end_idx = clause_cut if clause_cut is not None else len(prefix)
    cond_span = prefix_mask[where_m.end() : end_idx]
    before_cond = prefix[: where_m.end()]
    existing_cond = prefix[where_m.end() : end_idx].strip()
    after_cond = prefix[end_idx:].lstrip()
    if re.search(r"\bOR\b", cond_span, re.IGNORECASE):
      updated_where = f"{before_cond.rstrip()} ({existing_cond}) AND {sort_col} IS NOT NULL"
    else:
      updated_where = f"{prefix[:end_idx].rstrip()} AND {sort_col} IS NOT NULL"
    tail = f" {after_cond}" if after_cond else ""
    return f"{updated_where}{tail} {suffix}"

  # Insert a fresh outer WHERE clause before GROUP BY, HAVING, or ORDER BY.
  if clause_cut is not None:
    head = prefix[:clause_cut].rstrip()
    tail = prefix[clause_cut:].lstrip()
    return f"{head} WHERE {sort_col} IS NOT NULL {tail} {suffix}"
  return f"{prefix} WHERE {sort_col} IS NOT NULL {suffix}"


def apply_tier1_algebraic_repairs(
    sql: str,
    ddl_prompt: str = "",
) -> str:
  """Applies deterministic zero-token AST algebraic rewrites to SQL safely.

  Args:
    sql: Input SQL statement under repair.
    ddl_prompt: Optional DDL containing `range:` timestamp bounds so bare date
      wrapping triggers strictly on sub-day timestamp columns.

  Returns:
    Repaired SQL query with safe division casts, NULL extrema guards, and date casts.
  """
  repaired = sql.strip()
  if not repaired:
    return repaired

  # Mask quoted literals/identifiers before scanning for unquoted operators.
  no_quotes = re.sub(
      r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|`(?:``|[^`])*`|\[[^\]]*\]",
      "__q__",
      repaired,
  )

  # Repair 1: Integer division promotion via quote-aware `_rewrite_uncast_divisions`.
  # Protects quoted identifiers (`Charter School (Y/N)`) and `'2014/01'` literals!
  if "/" in no_quotes and not _FLOAT_PROMOTION_RE.search(no_quotes):
    repaired = _rewrite_uncast_divisions(repaired)

  # Repair 2: Ascending NULL extrema guard on top-level `ORDER BY ... [ASC] LIMIT k`.
  outer = mask_outer_sql(repaired)
  for ob_m in re.finditer(r"\bORDER\s+BY\b", outer, re.IGNORECASE):
    tail_sql = repaired[ob_m.start() :]
    asc_m = _ORDER_ASC_LIMIT_RE.match(tail_sql)
    if asc_m is None:
      continue
    direction = (asc_m.group(3) or "ASC").upper()
    if direction != "ASC":
      continue
    sort_col = asc_m.group(2)
    col_base = sort_col.split(".")[-1].strip('"`[]').lower()
    no_strings = re.sub(r"'(?:''|[^'])*'", "''", repaired).lower()
    if (
        f"{sort_col.lower()} is not null" not in no_strings
        and f"{col_base} is not null" not in no_strings
    ):
      rewritten = _inject_outer_not_null_before_clause(
          repaired, outer, ob_m.start(), sort_col
      )
      if rewritten is not None:
        repaired = rewritten
    break

  # Repair 3: Sub-day timestamp bare `'YYYY-MM-DD'` comparison wrapping.
  if ddl_prompt and "range:" in ddl_prompt:
    repaired = rewrite_timestamp_bare_date_comparisons(repaired, ddl_prompt)
  elif (
      re.search(r"=\s*'\d{4}-\d{2}-\d{2}'", repaired)
      and "date(" not in repaired.lower()
      and not ddl_prompt
  ):
    repaired = re.sub(
        r"([a-zA-Z0-9_\.]*(?:date|time)[a-zA-Z0-9_]*)\s*=\s*'(\d{4}-\d{2}-\d{2})'",
        r"DATE(\1) = '\2'",
        repaired,
        flags=re.IGNORECASE,
    )

  # Repair 4: Rewrite `GROUP BY <alias>.<display_name>` onto unique entity join key.
  gb_rw = find_entity_name_grouping_rewrite(repaired)
  if gb_rw is not None:
    gb_start, gb_end, _, target_key = gb_rw
    repaired = f"{repaired[:gb_start]}{target_key}{repaired[gb_end:]}"

  return repaired


def apply_tier2_profile_relaxations(
    sql: str,
    linked_context: LinkedSchemaContext,
) -> str:
  """Relaxes literal casing and abbreviations based on grounded cell profiles.

  Args:
    sql: Candidate SQL query.
    linked_context: Grounded schema context containing ValueMatch items.

  Returns:
    Repaired SQL with normalized literals aligned to database profiles.
  """
  repaired = sql
  known_values = [m.matched_value for m in linked_context.value_matches]
  if not known_values:
    return repaired

  known_exact = set(known_values)
  known_lower = {v.lower(): v for v in known_values}

  def _replace_literal(match: re.Match[str]) -> str:
    """Rewrites one single-quoted SQL literal against grounded database cells."""
    tok = match.group(0)
    lit = tok[1:-1].replace("''", "'")
    if not lit or lit in known_exact:
      return tok
    # Prefer exact case-insensitive match when casing drifted ('california' -> 'California').
    ci_hit = known_lower.get(lit.lower())
    if ci_hit is not None:
      return "'" + ci_hit.replace("'", "''") + "'"

    lit_trigrams = _extract_trigrams(lit)
    best_sim = 0.0
    best_match = ""
    # Check acronym and prefix matches for spoken shorthands ('Calif', 'NY').
    for cell in known_values:
      words = cell.split()
      is_acronym = (
          2 <= len(lit) <= 4
          and len(words) >= len(lit)
          and all(w[0].lower() == ch.lower() for w, ch in zip(words, lit))
      )
      is_prefix = len(lit) >= 3 and cell.lower().startswith(lit.lower())
      # Fall back to trigram overlap only above 0.55 to avoid false word swaps.
      sim = _jaccard_similarity(lit_trigrams, _extract_trigrams(cell))
      if is_acronym or is_prefix or sim >= 0.55:
        eff_score = max(sim, 0.85 if (is_prefix or is_acronym) else sim)
        if eff_score > best_sim:
          best_sim = eff_score
          best_match = cell

    # Preserve SQLite single-quote escaping when substituting grounded cell literal.
    if best_match and best_match != lit:
      return "'" + best_match.replace("'", "''") + "'"
    return tok

  return re.sub(r"'(?:''|[^'])*'", _replace_literal, repaired)


def apply_tier3_grain_fanout_repairs(sql: str) -> str:
  """Injects `SELECT DISTINCT` on non-aggregated multi-table entity listings.

  Args:
    sql: Candidate SQL query under repair.

  Returns:
    Repaired SQL query with deduplication safeguards when safe.
  """
  repaired = sql.strip()
  no_quotes = re.sub(
      r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|`(?:``|[^`])*`|\[[^\]]*\]",
      "__q__",
      repaired,
  )
  # Never inject DISTINCT into aggregate, grouped, ordered, or UNION queries.
  if (
      re.search(r"\bJOIN\b", no_quotes, re.IGNORECASE)
      and re.match(r"^SELECT\s+", no_quotes, re.IGNORECASE)
      and not _NON_LISTING_SQL_RE.search(no_quotes)
  ):
    return re.sub(
        r"^SELECT\s+", "SELECT DISTINCT ", repaired, count=1, flags=re.IGNORECASE
    )
  return repaired


def apply_tier4_syntax_recovery(sql: str, error_message: str = "") -> str:
  """Repairs common SQLite syntax errors using AST balance and keyword normalization.

  Args:
    sql: Candidate SQL query containing grammatical syntax errors.
    error_message: Optional SQLite error message string.

  Returns:
    Syntactically balanced SQL query.
  """
  del error_message
  repaired = sql

  # Rewrite PostgreSQL-only ILIKE outside single-quoted string literals.
  if re.search(r"\bILIKE\b", repaired, re.IGNORECASE):
    repaired = re.sub(
        r"('(?:''|[^'])*')|\bILIKE\b",
        lambda m: m.group(1) if m.group(1) is not None else "LIKE",
        repaired,
        flags=re.IGNORECASE,
    )

  # Balance outer parentheses while masking quoted literals/identifiers.
  masked_sql = re.sub(r"'(?:''|[^'])*'", "''", repaired)
  open_parens = masked_sql.count("(")
  close_parens = masked_sql.count(")")
  if open_parens > close_parens:
    repaired = repaired + (")" * (open_parens - close_parens))
  elif close_parens > open_parens:
    diff = close_parens - open_parens
    while diff > 0 and repaired.rstrip().endswith(")"):
      repaired = repaired.rstrip()[:-1]
      diff -= 1

  # Remove trailing commas before FROM or WHERE keywords.
  repaired = re.sub(r",\s+(FROM|WHERE)\b", r" \1", repaired, flags=re.IGNORECASE)

  # Normalize common misspelled SQL keywords.
  repaired = re.sub(r"\bSELECTT\b", "SELECT", repaired, flags=re.IGNORECASE)
  repaired = re.sub(r"\bWHEREE\b", "WHERE", repaired, flags=re.IGNORECASE)
  repaired = re.sub(r"\bGROPU\s+BY\b", "GROUP BY", repaired, flags=re.IGNORECASE)
  return repaired


class MultiTierRefinementEngine:
  """Multi-tier diagnostic self-correction engine orchestrating 4 repair tiers."""

  def __init__(
      self,
      llm: BatchLLMPort | None = None,
      enable_llm_repair: bool = True,
  ) -> None:
    """Initializes the multi-tier refiner with optional diagnostic LLM adapter.

    Args:
      llm: Optional BatchLLMPort adapter for Tier 4 diagnostic LLM repair.
      enable_llm_repair: Controls whether Tier 4 issues LLM repair calls when
        deterministic repairs fail; set False when an outer pipeline owns LLM repair.
    """
    self._llm = llm
    self._enable_llm_repair = enable_llm_repair

  def repair_candidate(
      self,
      candidate: SQLCandidate,
      outcome: ExecutionOutcome,
      linked_context: LinkedSchemaContext,
      question: str,
  ) -> SQLCandidate:
    """Repairs an executed SQL candidate using multi-tier diagnostic self-correction.

    Args:
      candidate: Executed SQL candidate hypothesis.
      outcome: Sandbox ExecutionOutcome from SQLite execution.
      linked_context: Grounded schema context with active columns and DDL.
      question: Natural language question or canonical utterance.

    Returns:
      Repaired SQLCandidate contract.
    """
    result = self.repair_with_telemetry(
        candidate=candidate,
        outcome=outcome,
        linked_context=linked_context,
        question=question,
    )
    return result.candidate

  def repair_with_telemetry(
      self,
      candidate: SQLCandidate,
      outcome: ExecutionOutcome,
      linked_context: LinkedSchemaContext,
      question: str,
      intent: IntentFrame | None = None,
  ) -> RepairResult:
    """Repairs an executed candidate and compiles diagnostic repair telemetry.

    Sequentially executes:
    1. Tier 1: Zero-token quote-aware algebraic AST rewriting.
    2. Tier 2: Profile-guided literal relaxation (ONLY on empty or all-NULL results).
    3. Tier 3: Grain fanout deduplication (ONLY when duplicate rows occurred).
    4. Tier 4: Diagnostic SQLite syntax recovery and optional bounded LLM repair.

    Args:
      candidate: Executed SQLCandidate contract.
      outcome: ExecutionOutcome from SQLite execution.
      linked_context: Grounded LinkedSchemaContext.
      question: Natural language question or canonical utterance.
      intent: Optional IntentFrame for finer repair gating.

    Returns:
      RepairResult capturing repaired candidate, applied tier, and timing.
    """
    start_time = time.perf_counter()
    current_sql = candidate.sql
    applied_tier: RepairTier | None = None
    tokens_consumed = 0

    # Check if SQLite already returned genuine native floats (REAL affinity).
    sample_cells = [cell for row in outcome.rows[:5] for cell in row]
    has_float = any(isinstance(c, float) for c in sample_cells)
    has_int = any(
        isinstance(c, int) and not isinstance(c, bool) for c in sample_cells
    )
    native_float_result = outcome.succeeded and has_float and not has_int

    # Tier 1: Zero-Token Algebraic AST Repair.
    if not outcome.succeeded:
      # Fix syntax / ILIKE errors before applying structural algebraic rewrites.
      t4_syntax_sql = apply_tier4_syntax_recovery(
          current_sql, outcome.error_message
      )
      if t4_syntax_sql != current_sql:
        current_sql = t4_syntax_sql
        applied_tier = RepairTier.TIER_4_DIAGNOSTIC

    if not native_float_result or "asc" in current_sql.lower() or "date" in current_sql.lower() or "group by" in current_sql.lower():
      t1_sql = apply_tier1_algebraic_repairs(
          current_sql, ddl_prompt=linked_context.ddl_prompt
      )
      # Skip division rewrite when native REAL column already produced float rows.
      if native_float_result and "CAST(" in t1_sql and "CAST(" not in current_sql:
        t1_sql = current_sql
      if t1_sql != current_sql:
        current_sql = t1_sql
        applied_tier = applied_tier or RepairTier.TIER_1_ALGEBRAIC

    # Tier 2: Profile-Guided Literal Relaxation — ONLY when result is empty/all-NULL!
    # Never mutate string literals inside queries that already produced valid rows.
    if outcome.succeeded and _is_empty_or_all_null_outcome(outcome):
      t2_sql = apply_tier2_profile_relaxations(current_sql, linked_context)
      if t2_sql != current_sql:
        current_sql = t2_sql
        applied_tier = applied_tier or RepairTier.TIER_2_PROFILE

    # Tier 3: Grain Fanout Deduplication — ONLY when >= 5 rows with >= 2x duplicates!
    q_for_check = intent.canonical_question if intent is not None else question
    allow_fanout = not re.search(
        r"\b(?:every|each\s+row|all\s+transactions|all\s+records)\b",
        q_for_check,
        re.IGNORECASE,
    )
    if (
        allow_fanout
        and outcome.succeeded
        and outcome.row_count >= 5
        and len(set(outcome.rows)) <= 0.5 * outcome.row_count
    ):
      t3_sql = apply_tier3_grain_fanout_repairs(current_sql)
      if t3_sql != current_sql:
        current_sql = t3_sql
        applied_tier = applied_tier or RepairTier.TIER_3_GRAIN

    # Tier 4b: Optional bounded LLM Diagnostic Repair on unrecovered errors.
    if (
        not outcome.succeeded
        and self._llm is not None
        and self._enable_llm_repair
        and applied_tier is None
    ):
      try:
        prompt = (
            f"Database Schema:\n{linked_context.ddl_prompt}\n"
            f"Question: {question}\n"
            f"Failed SQL: {current_sql}\n"
            f"Execution Error: {outcome.error_message}\n"
            "Instruction: Fix the SQLite error and output the corrected SQL in ```sql ... ```."
        )
        request = LLMCompletionRequest(
            request_id=f"repair-{int(time.time() * 1000)}",
            system_prompt="You are an expert SQLite repair engineer.",
            user_prompt=prompt,
            strategy_tag="llm_repair",
            temperature=0.0,
        )
        response = self._llm.batch_complete((request,))[0]
        tokens_consumed = response.logical_tokens
        sql_match = re.search(
            r"```sql\s*(.*?)\s*```",
            response.sql_text or response.raw_text,
            re.DOTALL | re.IGNORECASE,
        )
        candidate_sql = (
            sql_match.group(1).strip() if sql_match else response.sql_text.strip()
        )
        # Inject resolved SQLite candidate when Tier 4 LLM produced non-empty SQL.
        if candidate_sql:
          current_sql = candidate_sql
          applied_tier = RepairTier.TIER_4_DIAGNOSTIC
      except Exception as err:
        # Preserve best zero-token deterministic rewrite if LLM request errors out.
        _LOGGER.warning(
            "Tier 4 LLM repair failed: %s; keeping deterministic repair.", err
        )

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    was_modified = current_sql != candidate.sql

    # Suffix strategy once so derived repairs share parent lineage tracking.
    repaired_cand = SQLCandidate(
        sql=current_sql,
        strategy=(
            f"{candidate.strategy}_repaired"
            if was_modified and not candidate.strategy.endswith("_repaired")
            else candidate.strategy
        ),
        prompt_tokens=candidate.prompt_tokens + tokens_consumed,
        completion_tokens=candidate.completion_tokens,
    )
    # Emit immutable repair telemetry contract for ablation tracking.
    return RepairResult(
        candidate=repaired_cand,
        applied_tier=applied_tier,
        was_modified=was_modified,
        latency_ms=round(elapsed_ms, 3),
        tokens_consumed=tokens_consumed,
    )
