"""Deterministic zero-token BigQuery/GoogleSQL dialect auditor and rewriter.

Executes sub-millisecond (`< 1 ms`, `0` LLM tokens) pre-flight security and
algebraic SQL repairs tailored to GoogleSQL / BigQuery semantics:
1. Read-only mutation firewall blocking DDL, DML, procedural statements, and
   stacked multi-statement `;` chains while ignoring quoted string literals.
2. Literal-preserving `SAFE_DIVIDE(a, b)` promotion on ratio/rate divisions
   (keeping string literals like `'Free/Reduced'` and existing `SAFE_DIVIDE`).
3. Explicit `ASC NULLS LAST` extrema guards for ascending `ORDER BY ... LIMIT`
   queries where BigQuery sorts `NULL` before finite minima by default.
4. `DATE(col)` wrapping on sub-day timestamp columns compared against bare
   `'YYYY-MM-DD'` literals using catalog `range:` DDL annotations.
5. `I13_UNPARTITIONED_FULL_SCAN` detection and bounded partition-filter guard
   injection reducing dry-run bytes scanned prior to live execution.
"""

from collections.abc import Sequence
import logging
import re

from argus_sql.mcp.types import DialectRepairReport
from argus_sql.mcp.types import PartitionGuardPolicy
from argus_sql.mcp.types import PartitionGuardSpec

# Module-level logger following Google Python Style Guide lazy-% conventions.
_LOGGER = logging.getLogger(__name__)

# Single-pass BigQuery GoogleSQL tokenizer matching quoted strings and backtick
# identifiers BEFORE comments so `--`, `#`, `/*`, or `;` inside quotes survive.
_BQ_TOKEN_RE = re.compile(
    r"[rR]?'''[\s\S]*?'''"
    r'|[rR]?"""[\s\S]*?"""'
    r"|'(?:\\.|''|[^'\\])*'"
    r'|"(?:\\.|""|[^"\\])*"'
    r"|`(?:\\.|``|[^`\\])*`"
    r"|/\*[\s\S]*?\*/"
    r"|--[^\n]*"
    r"|#[^\n]*",
)

# DDL, DML, and scripting keywords forbidden in strictly read-only BigQuery SQL.
_FORBIDDEN_MUTATION_RE = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|MERGE|TRUNCATE|GRANT|"
    r"REVOKE|EXPORT|LOAD|COPY|CALL|EXECUTE|BEGIN|DECLARE|SET|SYSTEM)\b",
    re.IGNORECASE,
)

# Natural-language and formula evidence cues indicating ratio/rate division.
_RATIO_INTENT_RE = re.compile(
    r"\b(?:ratio|rate|percent(?:age)?|proportion|fraction|per\b|share|"
    r"divided\s+by|quotient|average|avg|margin|yield|conversion|ctr|cvr|"
    r"roas|arpu|density|efficiency)\b|%|/",
    re.IGNORECASE,
)

# SQL clause keywords that cannot serve as bare division operands or function IDs.
_BQ_NON_FN_KW = (
    r"(?:SELECT|DISTINCT|ALL|FROM|WHERE|JOIN|ON|AND|OR|NOT|IN|AS|BY|WHEN|"
    r"THEN|ELSE|CASE|OVER|WITH|UNION|INTERSECT|EXCEPT|HAVING|QUALIFY|LIMIT|"
    r"EXISTS|WINDOW|BETWEEN|ASC|DESC|NULLS|FIRST|LAST|TRUE|FALSE|NULL)"
)

# Atomic token allowed inside balanced parenthesized BigQuery SQL expressions.
_BQ_INNER_ATOM = (
    r"(?:[^()'\"`]|'(?:\\.|''|[^'\\])*'|\"(?:\\.|\"\"|[^\"\\])*\""
    r"|`(?:\\.|``|[^`\\])*`)"
)

# Balanced parenthesized expression up to 3 levels deep for function arguments.
_BQ_NESTED_PARENS = (
    rf"\((?:{_BQ_INNER_ATOM}|\((?:{_BQ_INNER_ATOM}|\({_BQ_INNER_ATOM}*\))*\))*\)"
)

# Atomic BigQuery operand: function/CAST call, parenthesized group, numeric
# literal, or (possibly qualified) backtick/bare column identifier.
_BQ_OPERAND_PAT = (
    rf"(?:(?!\b{_BQ_NON_FN_KW}\b)\b[a-zA-Z_][a-zA-Z0-9_]*\s*{_BQ_NESTED_PARENS}"
    rf"|(?<![a-zA-Z0-9_]){_BQ_NESTED_PARENS}"
    r"|\b\d+(?:\.\d+)?\b"
    r"|(?:(?:[a-zA-Z_][a-zA-Z0-9_]*|`(?:\\.|``|[^`\\])+`)\.)?"
    rf"(?:`(?:\\.|``|[^`\\])+`|\b(?!{_BQ_NON_FN_KW}\b)[a-zA-Z_][a-zA-Z0-9_]*(?!\s*\()))"
)

# Ordered token matcher preserving comments, string literals, standalone
# `SAFE_DIVIDE(...)` calls, and standalone backtick identifiers while rewriting
# unsafe `lhs [* scale] / rhs` divisions into `SAFE_DIVIDE(lhs, rhs)`.
_BQ_QUOTED_OR_DIV_RE = re.compile(
    r"/\*[\s\S]*?\*/|--[^\n]*|#[^\n]*"
    r"|[rR]?'''[\s\S]*?'''|[rR]?\"\"\"[\s\S]*?\"\"\""
    r"|'(?:\\.|''|[^'\\])*'|\"(?:\\.|\"\"|[^\"\\])*\""
    rf"|\bSAFE_DIVIDE\s*{_BQ_NESTED_PARENS}(?!\s*/)"
    rf"|({_BQ_OPERAND_PAT}(?:\s*\*\s*\d+(?:\.\d+)?)?)\s*/\s*({_BQ_OPERAND_PAT})"
    r"|`(?:\\.|``|[^`\\])*`",
    re.IGNORECASE,
)

# Matches `CREATE TABLE <name> ( ... );` supporting bare, double-quoted, and
# BigQuery backtick-quoted project.dataset.table identifiers.
_BQ_DDL_BLOCK_RE = re.compile(
    r"CREATE\s+TABLE\s+"
    r'(?:`((?:``|[^`])+)`|"((?:""|[^"])+)"|([a-zA-Z0-9_.-]+))\s*\('
    r"((?:--[^\n]*|'(?:''|[^'])*'|[^;])*?)\)\s*;",
    re.IGNORECASE | re.DOTALL,
)

# Matches column declaration at the head of a DDL line (bare, `"col"`, `` `col` ``).
_BQ_DDL_COL_HEAD_RE = re.compile(
    r'^(?:`((?:``|[^`])+)`|"((?:""|[^"])+)"|([a-zA-Z0-9_]+))\s+'
)

# Detects sub-day ISO timestamp ranges (`'YYYY-MM-DD HH:MM...'` or `'...T...'`).
_SUBDAY_TS_RANGE_RE = re.compile(
    r"\brange:\s*'\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}"
    r"|\.\.'\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}"
)

# Detects pure calendar date ranges (`'YYYY-MM-DD'..'YYYY-MM-DD'`).
_PURE_DATE_RANGE_RE = re.compile(
    r"\brange:\s*'\d{4}-\d{2}-\d{2}'\.\.'\d{4}-\d{2}-\d{2}'"
)

# Clause keywords excluded from implicit table alias matching after `FROM`/`JOIN`.
_SQL_CLAUSE_KW = (
    r"(?:AS|WHERE|ON|USING|INNER|LEFT|RIGHT|FULL|CROSS|OUTER|NATURAL|JOIN|"
    r"GROUP|ORDER|HAVING|QUALIFY|LIMIT|OFFSET|UNION|INTERSECT|EXCEPT|SET|"
    r"VALUES|WINDOW)"
)

# Captures `FROM/JOIN <table> [[AS] <alias>]` for BigQuery 1/2/3-part names.
_BQ_TABLE_REF_RE = re.compile(
    r"\b(?:FROM|JOIN)\s+"
    r'(?:`((?:``|[^`])+)`|"((?:""|[^"])+)"|([a-zA-Z_][a-zA-Z0-9_.-]*))'
    rf"(?:\s+(?:AS\s+)?(?!{_SQL_CLAUSE_KW}\b)"
    r'(?:`((?:``|[^`])+)`|"((?:""|[^"])+)"|([a-zA-Z_][a-zA-Z0-9_]*)))?',
    re.IGNORECASE,
)

# Captures bare or alias-qualified column expressions compared against bare
# `'YYYY-MM-DD'` literals while skipping comments and quoted strings first.
_BQ_BARE_DATE_CMP_RE = re.compile(
    r"/\*[\s\S]*?\*/|--[^\n]*|#[^\n]*|'(?:\\.|''|[^'\\])*'|\"(?:\\.|\"\"|[^\"\\])*\"|"
    r"(?<![a-zA-Z0-9_.\"`])"
    r"((?:([a-zA-Z_][a-zA-Z0-9_]*)\.)?"
    r"(?:`((?:``|[^`])+)`|([a-zA-Z_][a-zA-Z0-9_]*)))"
    r"\s*(?:(?:=|!=|<>|>=|<=|>|<)\s*'\d{4}-\d{2}-\d{2}'"
    r"|(?:NOT\s+)?BETWEEN\s+'\d{4}-\d{2}-\d{2}'\s+AND\s+'\d{4}-\d{2}-\d{2}'"
    r"|(?:NOT\s+)?IN\s*\(\s*'\d{4}-\d{2}-\d{2}'(?:\s*,\s*'\d{4}-\d{2}-\d{2}')*\s*\))",
    re.IGNORECASE,
)

# Matches an outer SQL clause that terminates a `WHERE` predicate block.
_POST_WHERE_CLAUSE_RE = re.compile(
    r"\b(?:GROUP\s+BY|HAVING|QUALIFY|WINDOW|ORDER\s+BY|LIMIT|OFFSET|"
    r"UNION|INTERSECT|EXCEPT)\b",
    re.IGNORECASE,
)

# Matches comparison/range operators indicating a full boolean predicate string.
_BOOL_PREDICATE_OP_RE = re.compile(
    r"(?:>=|<=|!=|<>|=|>|<|\bBETWEEN\b|\bIN\s*\()",
    re.IGNORECASE,
)


def strip_bigquery_comments(sql: str) -> str:
  """Strips BigQuery `--`, `#`, and `/* ... */` comments while keeping quotes.

  Args:
    sql: Raw GoogleSQL query string.

  Returns:
    Comment-stripped SQL string preserving all quoted literals and identifiers.
  """
  # Preserve quoted strings and backtick identifiers; replace comments with space.
  def _keep_quotes_only(match: re.Match[str]) -> str:
    """Returns matched quoted token verbatim or spaces for SQL comments."""
    tok = match.group(0)
    if tok.startswith(("--", "#", "/*")):
      return " " * len(tok)
    return tok

  return _BQ_TOKEN_RE.sub(_keep_quotes_only, sql)


def mask_bigquery_literals_and_identifiers(sql: str) -> str:
  """Masks comments, string literals, and backtick identifiers with spaces.

  Preserves exact character length so match indices map 1-to-1 back into `sql`.

  Args:
    sql: Raw GoogleSQL query string.

  Returns:
    Equal-length masked SQL string retaining only unquoted SQL syntax tokens.
  """
  # Blank comments and quoted payloads completely so literals never mimic DDL.
  def _mask_token(match: re.Match[str]) -> str:
    """Replaces every comment, string literal, or backtick ID with spaces."""
    return " " * len(match.group(0))

  return _BQ_TOKEN_RE.sub(_mask_token, sql)


def _mask_outer_sql(sql: str) -> str:
  """Masks comments, quoted tokens, and parenthesized groups with equal spaces."""
  # Mask quotes and comments first so parentheses inside strings stay inert.
  masked = mask_bigquery_literals_and_identifiers(sql)
  chars = list(masked)
  depth = 0
  # Blank every character inside `(...)` so only top-level SQL clauses remain.
  for idx, ch in enumerate(chars):
    if ch == "(":
      depth += 1
      chars[idx] = " "
    elif ch == ")":
      depth = max(0, depth - 1)
      chars[idx] = " "
    elif depth > 0:
      chars[idx] = " "
  return "".join(chars)


def check_bigquery_read_only(sql: str) -> tuple[bool, str]:
  """Enforces the deterministic pre-flight BigQuery read-only mutation firewall.

  Rejects empty SQL, stacked multi-statement `;` chains, non-`SELECT`/`WITH`
  entry statements, and any DDL/DML/procedural token outside quoted literals.

  Args:
    sql: Candidate GoogleSQL query string to validate.

  Returns:
    Pair `(is_read_only, blocked_reason)` where `blocked_reason` is empty iff
    `is_read_only` is True.
  """
  # Strip comments safely while retaining string literals and backtick IDs.
  no_comments = strip_bigquery_comments(sql).strip()
  if not no_comments:
    return (False, "Empty SQL statement is prohibited by read-only firewall.")

  # Strip trailing statement terminators before checking for stacked `;` chains.
  body = no_comments.rstrip(";").strip()
  if not body:
    return (False, "Empty SQL statement is prohibited by read-only firewall.")

  # Mask quoted literals and backtick identifiers before inspecting syntax.
  masked = mask_bigquery_literals_and_identifiers(body)
  if ";" in masked:
    return (
        False,
        "Multi-statement SQL containing stacked ';' is prohibited.",
    )

  # Require the top-level statement entrypoint to begin with `SELECT` or `WITH`.
  leading_trimmed = masked.lstrip(" \t\r\n(")
  first_match = re.match(r"([a-zA-Z_][a-zA-Z0-9_]*)", leading_trimmed)
  first_kw = first_match.group(1).upper() if first_match is not None else ""
  if first_kw not in {"SELECT", "WITH"}:
    return (
        False,
        f"Only read-only SELECT or WITH queries are permitted (got '{first_kw}').",
    )

  # Block any DDL/DML/scripting token embedded in CTEs or procedural blocks.
  mut_match = _FORBIDDEN_MUTATION_RE.search(masked)
  if mut_match is not None:
    blocked_kw = mut_match.group(0).upper()
    return (
        False,
        f"Forbidden DDL/DML or scripting keyword '{blocked_kw}' blocked.",
    )

  return (True, "")


def _is_nonzero_numeric_literal(expr: str) -> bool:
  """Returns True when `expr` is a constant numeric literal strictly != 0."""
  # Guard against division-by-zero on `/ 0` while allowing safe `/ 100.0`.
  cleaned = expr.strip()
  if not re.fullmatch(r"\d+(?:\.\d+)?", cleaned):
    return False
  return float(cleaned) != 0.0


def _has_ratio_intent(question: str, evidence: str) -> bool:
  """Returns True when question or formula evidence implies ratio/rate math."""
  # Default to active division safety when no natural-language context is given.
  combined = f"{question} {evidence}".strip()
  if not combined:
    return True
  # Trigger on explicit ratio, percentage, fraction, or formula slash cues.
  return _RATIO_INTENT_RE.search(combined) is not None


def rewrite_bigquery_safe_divide(
    sql: str,
    question: str = "",
    evidence: str = "",
    force: bool = False,
) -> tuple[str, bool]:
  """Rewrites unsafe bare `a / b` divisions into GoogleSQL `SAFE_DIVIDE(a, b)`.

  Preserves string literals (`'Free/Reduced'`), backtick-quoted column slashes
  (`` `Charter School (Y/N)` ``), SQL comments, existing `SAFE_DIVIDE(...)`
  invocations, `NULLIF(..., 0)` denominators, and nonzero constant scaling.

  Args:
    sql: Candidate GoogleSQL query string.
    question: Optional user natural-language question for ratio-intent checks.
    evidence: Optional domain formula evidence string.
    force: When True, rewrites unsafe bare divisions regardless of intent cues.

  Returns:
    Pair `(rewritten_sql, changed)` indicating whether any rewrite occurred.
  """
  # Skip rewriting when caller supplied non-ratio NL context unless forced.
  if not force and not _has_ratio_intent(question, evidence):
    return (sql, False)

  def _replace_division(match: re.Match[str]) -> str:
    """Converts matched bare `lhs / rhs` into `SAFE_DIVIDE(lhs, rhs)`."""
    token = match.group(0)
    # Only the division branch populates capture groups 1 and 2.
    if match.group(1) is None or match.group(2) is None:
      return token
    lhs = match.group(1).strip()
    rhs = match.group(2).strip()
    # Skip nonzero literal constants (e.g., `/ 100.0`) and `NULLIF(..., 0)`.
    if _is_nonzero_numeric_literal(rhs):
      return token
    if re.match(r"^NULLIF\s*\(", rhs, re.IGNORECASE):
      return token
    return f"SAFE_DIVIDE({lhs}, {rhs})"

  # Iterate bounded fixpoint passes to cover chained divisions (`a / b / c`).
  updated = sql
  for _ in range(8):
    next_sql = _BQ_QUOTED_OR_DIV_RE.sub(_replace_division, updated)
    if next_sql == updated:
      break
    updated = next_sql
  return (updated, updated != sql)


def _split_top_level_commas(clause_text: str) -> list[str]:
  """Splits a SQL expression list by top-level commas outside quotes/parens."""
  masked = mask_bigquery_literals_and_identifiers(clause_text)
  items: list[str] = []
  depth = 0
  start = 0
  # Track parenthesis depth on masked text so commas inside calls stay intact.
  for idx, ch in enumerate(masked):
    if ch == "(":
      depth += 1
    elif ch == ")":
      depth = max(0, depth - 1)
    elif ch == "," and depth == 0:
      items.append(clause_text[start:idx].strip())
      start = idx + 1
  items.append(clause_text[start:].strip())
  return [item for item in items if item]


def rewrite_bigquery_asc_nulls_last(sql: str) -> tuple[str, bool]:
  """Adds explicit `ASC NULLS LAST` to unguarded ascending `ORDER BY ... LIMIT`.

  BigQuery sorts `NULL` before all non-null values in ascending order; adding
  `NULLS LAST` prevents `NULL` rows from shadowing true minima.

  Args:
    sql: Candidate GoogleSQL query string.

  Returns:
    Pair `(rewritten_sql, changed)` indicating whether `NULLS LAST` was added.
  """
  # Inspect top-level clauses only so window `OVER (ORDER BY ...)` is untouched.
  outer = _mask_outer_sql(sql)
  order_matches = list(
      re.finditer(
          r"\bORDER\s+BY\s+([\s\S]+?)(?=\s+\bLIMIT\s+\d+\b)",
          outer,
          re.IGNORECASE,
      )
  )
  if not order_matches:
    return (sql, False)

  # Target the final outer `ORDER BY ... LIMIT k` clause of the statement.
  target_match = order_matches[-1]
  body_start, body_end = target_match.start(1), target_match.end(1)
  raw_body = sql[body_start:body_end]
  sort_items = _split_top_level_commas(raw_body)
  if not sort_items:
    return (sql, False)

  # Check existing `<col> IS NOT NULL` guards across the comment-stripped SQL.
  no_strings = re.sub(
      r"'(?:\\.|''|[^'\\])*'|\"(?:\\.|\"\"|[^\"\\])*\"",
      "''",
      strip_bigquery_comments(sql),
  )

  changed = False
  rebuilt_items: list[str] = []
  for item in sort_items:
    # Respect explicit `DESC` or pre-existing `NULLS FIRST|LAST` directives.
    if re.search(r"\bDESC\b|\bNULLS\s+(?:FIRST|LAST)\b", item, re.IGNORECASE):
      rebuilt_items.append(item)
      continue

    # Skip adding `NULLS LAST` when an explicit `<col> IS NOT NULL` exists.
    expr_only = re.sub(r"\s+\bASC\b\s*$", "", item, flags=re.IGNORECASE).strip()
    bare_col = expr_only.split(".")[-1].strip('"`')
    if re.fullmatch(r"[a-zA-Z0-9_ ]+", bare_col):
      not_null_re = re.compile(
          rf"`?{re.escape(bare_col)}`?\s+IS\s+NOT\s+NULL\b",
          re.IGNORECASE,
      )
      if not_null_re.search(no_strings) is not None:
        rebuilt_items.append(item)
        continue

    # Append explicit `NULLS LAST`, normalizing implicit ascending direction too.
    if re.search(r"\bASC\s*$", item, re.IGNORECASE):
      rebuilt_items.append(f"{item} NULLS LAST")
    else:
      rebuilt_items.append(f"{item} ASC NULLS LAST")
    changed = True

  if not changed:
    return (sql, False)
  rebuilt = f"{sql[:body_start]}{', '.join(rebuilt_items)}{sql[body_end:]}"
  return (rebuilt, True)


def _normalize_table_name(raw_name: str) -> str:
  """Strips surrounding quotes/backticks and lowercases a BigQuery table name."""
  return raw_name.strip().strip('`"').replace("``", "`").replace('""', '"').lower()


def _extract_bq_ddl_timestamp_columns(
    ddl_prompt: str,
) -> tuple[set[tuple[str, str]], set[str]]:
  """Extracts `(table_name_lower, col_lower)` sub-day timestamp pairs from DDL."""
  ts_pairs: set[tuple[str, str]] = set()
  pure_date_cols: set[str] = set()
  if "range:" not in ddl_prompt:
    return (ts_pairs, set())

  # Parse each `CREATE TABLE` block and inspect inline `-- ... range:` comments.
  for match in _BQ_DDL_BLOCK_RE.finditer(ddl_prompt):
    raw_tbl = match.group(1) or match.group(2) or match.group(3) or ""
    full_tbl = _normalize_table_name(raw_tbl)
    leaf_tbl = full_tbl.split(".")[-1]
    for raw_line in match.group(4).splitlines():
      if "range:" not in raw_line or "--" not in raw_line:
        continue
      code_part, _, comment_part = raw_line.partition("--")
      col_m = _BQ_DDL_COL_HEAD_RE.match(code_part.strip())
      if col_m is None:
        continue
      raw_col = col_m.group(1) or col_m.group(2) or col_m.group(3) or ""
      col_low = _normalize_table_name(raw_col)
      if _SUBDAY_TS_RANGE_RE.search(comment_part):
        # Register both full (`proj.ds.tbl`) and leaf (`tbl`) table keys.
        ts_pairs.add((full_tbl, col_low))
        ts_pairs.add((leaf_tbl, col_low))
      elif _PURE_DATE_RANGE_RE.search(comment_part):
        pure_date_cols.add(col_low)

  # Unqualified columns are unambiguous when no pure-date column shares the name.
  unambiguous = {col for _, col in ts_pairs} - pure_date_cols
  return (ts_pairs, unambiguous)


def _extract_bq_table_refs(sql: str) -> list[tuple[str, str, str]]:
  """Extracts `(full_table_low, leaf_table_low, alias_or_empty)` from SQL."""
  # Mask string literals and comments while keeping backtick table identifiers.
  def _mask_non_id(match: re.Match[str]) -> str:
    """Keeps backtick identifiers intact while blanking strings and comments."""
    tok = match.group(0)
    if tok.startswith("`"):
      return tok
    return " " * len(tok)

  cleaned = _BQ_TOKEN_RE.sub(_mask_non_id, sql)
  refs: list[tuple[str, str, str]] = []
  for m in _BQ_TABLE_REF_RE.finditer(cleaned):
    raw_tbl = m.group(1) or m.group(2) or m.group(3) or ""
    full_low = _normalize_table_name(raw_tbl)
    if not full_low:
      continue
    leaf_low = full_low.split(".")[-1]
    raw_alias = m.group(4) or m.group(5) or m.group(6) or ""
    alias_clean = raw_alias.strip().strip('`"')
    refs.append((full_low, leaf_low, alias_clean))
  return refs


def rewrite_bigquery_timestamp_date(
    sql: str,
    ddl_prompt: str,
) -> tuple[str, bool]:
  """Wraps sub-day timestamp columns in `DATE(col)` on `'YYYY-MM-DD'` filters.

  Uses inline `-- ... range: 'YYYY-MM-DD HH:MM...'` metadata in `ddl_prompt`
  so pure calendar date columns remain untouched and existing `DATE(col)` calls
  are never double-wrapped.

  Args:
    sql: Candidate GoogleSQL query string.
    ddl_prompt: Rendered DDL string containing optional `range:` metadata.

  Returns:
    Pair `(rewritten_sql, changed)` indicating whether any timestamp was wrapped.
  """
  ts_pairs, unambiguous_cols = _extract_bq_ddl_timestamp_columns(ddl_prompt)
  if not ts_pairs:
    return (sql, False)

  # Map lowercase alias and table identifiers to their resolved table keys.
  alias_map: dict[str, set[str]] = {}
  referenced_tables: set[str] = set()
  for full_tbl, leaf_tbl, alias_raw in _extract_bq_table_refs(sql):
    referenced_tables.add(full_tbl)
    referenced_tables.add(leaf_tbl)
    alias_map.setdefault(full_tbl, set()).update({full_tbl, leaf_tbl})
    alias_map.setdefault(leaf_tbl, set()).update({full_tbl, leaf_tbl})
    if alias_raw:
      alias_map.setdefault(alias_raw.lower(), set()).update({full_tbl, leaf_tbl})

  rewrites: list[tuple[int, int, str]] = []
  for match in _BQ_BARE_DATE_CMP_RE.finditer(sql):
    col_expr = match.group(1)
    if col_expr is None:
      continue
    # Never double-wrap columns already enclosed in `DATE(...)` or `TIMESTAMP(...)`.
    prefix_before = sql[: match.start(1)]
    if re.search(r"\b(?:DATE|TIMESTAMP|DATETIME)\s*\(\s*$", prefix_before, re.IGNORECASE):
      continue

    qual = (match.group(2) or "").lower()
    raw_col = match.group(3) or match.group(4) or ""
    col_low = _normalize_table_name(raw_col)
    if not col_low or col_low in {"and", "or", "not", "where", "on", "when"}:
      continue

    # Resolve qualified alias against DDL ranges; fall back to unambiguous cols.
    is_ts_col = False
    if qual and qual in alias_map:
      is_ts_col = any((t, col_low) in ts_pairs for t in alias_map[qual])
    elif referenced_tables:
      in_ref = any((t, col_low) in ts_pairs for t in referenced_tables)
      is_ts_col = in_ref and col_low in unambiguous_cols
    else:
      is_ts_col = col_low in unambiguous_cols

    if is_ts_col:
      rewrites.append((match.start(1), match.end(1), col_expr))

  if not rewrites:
    return (sql, False)

  # Apply right-to-left so earlier byte offsets stay valid throughout rewrite.
  updated = sql
  for start_idx, end_idx, col_expr in reversed(rewrites):
    updated = f"{updated[:start_idx]}DATE({col_expr}){updated[end_idx:]}"
  return (updated, True)


def normalize_partition_guards(
    partition_guards: Sequence[PartitionGuardSpec],
) -> tuple[PartitionGuardPolicy, ...]:
  """Normalizes `(table, partition_col, default_window_expr)` specs to objects.

  Args:
    partition_guards: Sequence of `PartitionGuardPolicy` or 3-tuple specs.

  Returns:
    Deduplicated tuple of `PartitionGuardPolicy` instances.
  """
  # Convert mixed tuple and dataclass inputs into deduplicated policy objects.
  normalized: list[PartitionGuardPolicy] = []
  seen: set[tuple[str, str]] = set()
  for spec in partition_guards:
    if isinstance(spec, PartitionGuardPolicy):
      policy = spec
    else:
      # Coerce legacy 3-tuple `(table, partition_col, window_expr)` cleanly.
      policy = PartitionGuardPolicy(
          table=str(spec[0]),
          partition_col=str(spec[1]),
          default_window_expr=str(spec[2]),
      )
    # Deduplicate case-insensitively on normalized `(table, partition_col)`.
    key = (_normalize_table_name(policy.table), _normalize_table_name(policy.partition_col))
    if key[0] and key[1] and key not in seen:
      seen.add(key)
      normalized.append(policy)
  return tuple(normalized)


def _table_matches_policy(full_low: str, leaf_low: str, policy_table: str) -> bool:
  """Returns True when a referenced table matches `policy_table` cleanly."""
  # Reject empty policy targets so wildcards cannot match arbitrary tables.
  pol_low = _normalize_table_name(policy_table)
  if not pol_low:
    return False
  # Match exact normalized path, leaf name, or dot-delimited suffix (`ds.tbl`).
  return (
      full_low == pol_low
      or leaf_low == pol_low
      or full_low.endswith(f".{pol_low}")
  )


def _has_partition_filter_predicate(sql: str, partition_col: str) -> bool:
  """Returns True when `WHERE` or `ON` filters on `partition_col` or pseudo-col."""
  # Inspect comment-stripped SQL with string literals normalized to `''`.
  no_comments = strip_bigquery_comments(sql)
  no_strings = re.sub(r"'(?:\\.|''|[^'\\])*'|\"(?:\\.|\"\"|[^\"\\])*\"", "''", no_comments)

  # Extract `WHERE ...` and `ON ...` filter bodies so `SELECT col` never fools us.
  filter_spans = re.findall(
      r"\b(?:WHERE|ON)\b([\s\S]+?)"
      r"(?=\b(?:GROUP\s+BY|HAVING|QUALIFY|WINDOW|ORDER\s+BY|LIMIT|OFFSET|"
      r"UNION|INTERSECT|EXCEPT|INNER\s+JOIN|LEFT\s+(?:OUTER\s+)?JOIN|"
      r"RIGHT\s+(?:OUTER\s+)?JOIN|FULL\s+(?:OUTER\s+)?JOIN|CROSS\s+JOIN|"
      r"JOIN)\b|\)|$)",
      no_strings,
      re.IGNORECASE,
  )
  if not filter_spans:
    return False

  # Accept partition column itself or BigQuery `_PARTITIONDATE`/`_PARTITIONTIME`.
  col_escaped = re.escape(_normalize_table_name(partition_col))
  col_pat = rf"(?:`?{col_escaped}`?|_PARTITIONDATE|_PARTITIONTIME)"
  pred_re = re.compile(
      rf"(?:(?:DATE|TIMESTAMP_TRUNC|DATETIME_TRUNC)\s*\(\s*)?"
      rf"(?:[a-zA-Z_][a-zA-Z0-9_]*\.)?{col_pat}"
      r"(?:\s*,[^)]*)?\)?"
      r"\s*(?:>=|<=|!=|<>|=|>|<|\b(?:NOT\s+)?BETWEEN\b|\b(?:NOT\s+)?IN\s*\()",
      re.IGNORECASE,
  )
  return any(pred_re.search(span) is not None for span in filter_spans)


def _is_safe_window_expr(window_expr: str) -> bool:
  """Verifies a partition-guard window expression carries no SQL injection."""
  # Reject empty expressions, stacked `;`, or DDL/DML keywords in guard config.
  cleaned = strip_bigquery_comments(window_expr).strip()
  if not cleaned:
    return False
  # Mask quoted date strings before scanning for semicolon or mutation tokens.
  masked = mask_bigquery_literals_and_identifiers(cleaned)
  if ";" in masked:
    return False
  return _FORBIDDEN_MUTATION_RE.search(masked) is None


def _build_partition_predicate(policy: PartitionGuardPolicy, alias: str) -> str:
  """Builds a bounded BigQuery partition predicate from `policy` and `alias`."""
  # Attach SQL table alias when present so multi-table joins stay unambiguous.
  window_expr = policy.default_window_expr.strip()
  col_clean = policy.partition_col.strip()
  qual_col = f"{alias}.{col_clean}" if alias else col_clean

  # Support both full boolean predicates (`event_date >= ...`) and RHS bounds.
  masked_expr = mask_bigquery_literals_and_identifiers(window_expr)
  if _BOOL_PREDICATE_OP_RE.search(masked_expr) is not None:
    if alias and not re.search(
        rf"\b{re.escape(alias)}\.{re.escape(col_clean)}\b",
        window_expr,
        re.IGNORECASE,
    ):
      # Qualify bare partition column references with the matched table alias.
      return re.sub(
          rf"(?<![a-zA-Z0-9_.])\b{re.escape(col_clean)}\b",
          qual_col,
          window_expr,
          count=1,
          flags=re.IGNORECASE,
      )
    return window_expr

  # Synthesize lower-bound filter predicate from RHS window expression.
  return f"{qual_col} >= {window_expr}"


def _inject_outer_where_predicate(sql: str, predicate: str) -> str:
  """Injects `predicate` cleanly into the outer query's `WHERE` clause."""
  # Mask parenthesized subqueries/CTEs so outer clause offsets stay exact.
  outer = _mask_outer_sql(sql)
  # Locate where the outer `WHERE` (or `FROM`/`JOIN`) section terminates.
  term_match = _POST_WHERE_CLAUSE_RE.search(outer)
  split_idx = term_match.start() if term_match is not None else len(sql)
  prefix = sql[:split_idx].rstrip()
  suffix = sql[split_idx:].lstrip()
  outer_prefix = outer[: len(prefix)]

  # Insert a fresh WHERE clause or conjoin safely onto an existing outer WHERE.
  where_match = re.search(r"\bWHERE\b", outer_prefix, re.IGNORECASE)
  if where_match is None:
    updated_prefix = f"{prefix} WHERE {predicate}"
  else:
    # Wrap existing `WHERE` conditions in parens whenever top-level `OR` exists.
    cond_start = where_match.end()
    outer_cond = outer_prefix[cond_start:]
    if re.search(r"\bOR\b", outer_cond, re.IGNORECASE) is not None:
      before_where = prefix[: where_match.start()].rstrip()
      existing_cond = prefix[cond_start:].strip()
      updated_prefix = f"{before_where} WHERE ({existing_cond}) AND {predicate}"
    else:
      updated_prefix = f"{prefix} AND {predicate}"

  # Reattach GROUP BY / ORDER BY / LIMIT suffix preserving single-space margin.
  return f"{updated_prefix} {suffix}".strip() if suffix else updated_prefix


def detect_and_inject_partition_guards(
    sql: str,
    partition_guards: Sequence[PartitionGuardSpec],
    inject_guards: bool = True,
) -> tuple[str, bool, tuple[str, ...]]:
  """Detects `I13_UNPARTITIONED_FULL_SCAN` and optionally injects safe filters.

  Args:
    sql: Candidate GoogleSQL query string.
    partition_guards: Sequence of `(table, partition_col, default_window_expr)`
      policies specifying partitioned tables and safe default windows.
    inject_guards: When True, injects bounded `WHERE` predicates for unguarded
      partitioned tables referenced in outer query scope.

  Returns:
    Tuple `(rewritten_sql, i13_triggered, injected_guard_labels)`.
  """
  policies = normalize_partition_guards(partition_guards)
  if not policies:
    return (sql, False, ())

  # Collect both full-query table refs (for detection) and outer-scope refs.
  all_refs = _extract_bq_table_refs(sql)
  # Mask strings/comments while keeping backticks so anchored outer matching
  # resolves real BigQuery table names without bleeding into subqueries.
  cleaned_for_refs = _BQ_TOKEN_RE.sub(
      lambda m: m.group(0) if m.group(0).startswith("`") else " " * len(m.group(0)),
      sql,
  )
  outer_mask = _mask_outer_sql(sql)
  outer_scope_refs: list[tuple[str, str, str]] = []
  for fm in re.finditer(r"\b(?:FROM|JOIN)\b", outer_mask, re.IGNORECASE):
    # Anchor at `fm.start()` so `FROM (SELECT ...)` never matches inner tables.
    ref_m = _BQ_TABLE_REF_RE.match(cleaned_for_refs, pos=fm.start())
    if ref_m is None:
      continue
    raw_tbl = ref_m.group(1) or ref_m.group(2) or ref_m.group(3) or ""
    full_low = _normalize_table_name(raw_tbl)
    if not full_low:
      continue
    raw_alias = ref_m.group(4) or ref_m.group(5) or ref_m.group(6) or ""
    outer_scope_refs.append((full_low, full_low.split(".")[-1], raw_alias.strip().strip('`"')))

  updated_sql = sql
  i13_triggered = False
  applied_labels: list[str] = []

  for policy in policies:
    matched_any = any(
        _table_matches_policy(full_t, leaf_t, policy.table)
        for full_t, leaf_t, _ in all_refs
    )
    if not matched_any:
      continue
    # Pass cleanly if the query already filters on the partition column.
    if _has_partition_filter_predicate(updated_sql, policy.partition_col):
      continue

    i13_triggered = True
    if not inject_guards or not policy.default_window_expr.strip():
      continue
    if not _is_safe_window_expr(policy.default_window_expr):
      _LOGGER.warning(
          "Skipped unsafe partition window expression for table '%s'.",
          policy.table,
      )
      continue

    # Inject into outer `WHERE` only when the partitioned table is in outer scope.
    outer_hit = next(
        (
            alias
            for full_t, leaf_t, alias in outer_scope_refs
            if _table_matches_policy(full_t, leaf_t, policy.table)
        ),
        None,
    )
    if outer_hit is None:
      continue

    predicate = _build_partition_predicate(policy, outer_hit)
    updated_sql = _inject_outer_where_predicate(updated_sql, predicate)
    applied_labels.append(f"I13_PARTITION_GUARD:{policy.table}.{policy.partition_col}")

  return (updated_sql, i13_triggered, tuple(applied_labels))


def audit_and_repair_bigquery_sql(
    sql: str,
    question: str = "",
    evidence: str = "",
    ddl_prompt: str = "",
    partition_guards: Sequence[PartitionGuardSpec] = (),
    inject_partition_guards: bool = True,
) -> DialectRepairReport:
  """Runs the complete deterministic BigQuery/GoogleSQL audit and repair pass.

  Executes in `< 1 ms` with zero LLM tokens:
  1. Pre-flight read-only mutation firewall (blocks DDL/DML/stacked `;`).
  2. `SAFE_DIVIDE(a, b)` promotion on ratio-intent bare divisions.
  3. `ASC NULLS LAST` extrema guard on ascending `ORDER BY ... LIMIT k`.
  4. `DATE(col)` wrapping on sub-day timestamp predicates via DDL `range:`.
  5. `I13_UNPARTITIONED_FULL_SCAN` detection and optional partition injection.

  Args:
    sql: Candidate GoogleSQL query string.
    question: Optional natural-language question for intent-aware rewrites.
    evidence: Optional domain formula evidence string.
    ddl_prompt: Optional DDL context with inline `range:` column bounds.
    partition_guards: Optional sequence of partitioned-table filter policies.
    inject_partition_guards: When True, injects default bounded partition guards.

  Returns:
    Immutable DialectRepairReport detailing safety status, triggered invariants,
    applied repairs, and rewritten GoogleSQL text.
  """
  # 1. Fail closed immediately on any DDL/DML/procedural/stacked-SQL violation.
  is_ro, blocked_reason = check_bigquery_read_only(sql)
  if not is_ro:
    _LOGGER.warning("Blocked non-read-only BigQuery SQL: %s", blocked_reason)
    return DialectRepairReport(
        original_sql=sql,
        repaired_sql=sql,
        is_read_only=False,
        invariants_triggered=("READ_ONLY_MUTATION_BLOCKED",),
        repairs_applied=(),
        blocked_reason=blocked_reason,
    )

  # Normalize trailing semicolon cleanly before deterministic algebraic passes.
  repaired = sql.strip().rstrip(";").strip()
  invariants: list[str] = []
  repairs: list[str] = []

  # 2. Promote unsafe bare division `a / b` to `SAFE_DIVIDE(a, b)`.
  repaired, div_changed = rewrite_bigquery_safe_divide(
      repaired, question=question, evidence=evidence
  )
  if div_changed:
    invariants.append("UNSAFE_BARE_DIVISION")
    repairs.append("SAFE_DIVIDE_REWRITE")

  # 3. Guard ascending `ORDER BY ... LIMIT k` extrema with `NULLS LAST`.
  repaired, nulls_changed = rewrite_bigquery_asc_nulls_last(repaired)
  if nulls_changed:
    invariants.append("UNFILTERED_NULL_ASC_LIMIT")
    repairs.append("ORDER_BY_NULLS_LAST")

  # 4. Wrap sub-day timestamp comparisons against bare `'YYYY-MM-DD'` in `DATE()`.
  if ddl_prompt:
    repaired, ts_changed = rewrite_bigquery_timestamp_date(repaired, ddl_prompt)
    if ts_changed:
      invariants.append("TIMESTAMP_BARE_DATE_COMPARISON")
      repairs.append("TIMESTAMP_DATE_WRAP")

  # 5. Detect and optionally guard `I13_UNPARTITIONED_FULL_SCAN` full table scans.
  if partition_guards:
    repaired, i13_hit, guard_labels = detect_and_inject_partition_guards(
        repaired,
        partition_guards=partition_guards,
        inject_guards=inject_partition_guards,
    )
    if i13_hit:
      invariants.append("I13_UNPARTITIONED_FULL_SCAN")
      repairs.extend(guard_labels)

  _LOGGER.debug(
      "Audited BigQuery SQL: triggered=%d repairs=%d",
      len(invariants),
      len(repairs),
  )
  return DialectRepairReport(
      original_sql=sql,
      repaired_sql=repaired,
      is_read_only=True,
      invariants_triggered=tuple(invariants),
      repairs_applied=tuple(repairs),
      blocked_reason="",
  )
