"""Read-only BigQuery execution sandbox with dry-run cost and I13 partition guards.

Enforces three fail-closed safety layers before any live Google Cloud BigQuery
query executes: (1) a deterministic single-pass lexical firewall rejecting
multi-statement chains and all non-SELECT DDL/DML/procedural keywords, (2) a
mandatory `dryRun=True` metadata pre-flight enforcing `max_bytes_billed`,
dataset allow-listing, and invariant `I13_UNPARTITIONED_FULL_SCAN`, and (3) a
hard `maximumBytesBilled` ceiling on live REST execution with canonical row
hashing via `compute_result_signature`.
"""

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import http.client
import json
import logging
import pathlib
import re
import secrets
import ssl
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from argus_sql.adapters.exceptions import LLMAdapterAuthError
from argus_sql.adapters.vertex_auth import VertexTokenResolver
from argus_sql.adapters.vertex_auth import validate_gcp_location
from argus_sql.adapters.vertex_auth import validate_gcp_project_id
from argus_sql.cloud_gcp.exceptions import BigQueryCostCeilingError
from argus_sql.cloud_gcp.exceptions import BigQueryMutationBlockedError
from argus_sql.cloud_gcp.exceptions import BigQuerySandboxError
from argus_sql.cloud_gcp.types import BigQueryDryRunResult
from argus_sql.cloud_gcp.types import BigQueryExecutionOutcome
from argus_sql.cloud_gcp.types import BigQueryPolicy
from argus_sql.sandbox.sqlite_sandbox import compute_result_signature

# Module-level logger following Google Python Style Guide lazy-% conventions.
_LOGGER = logging.getLogger(__name__)

# Canonical public Google Cloud BigQuery REST API v2 base URL.
_BIGQUERY_API_BASE = "https://bigquery.googleapis.com/bigquery/v2"

# Transient HTTP status codes eligible for bounded exponential backoff retry.
_RETRYABLE_HTTP_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})

# Strict BigQuery job ID allow-list preventing URL path traversal on GET calls.
_BQ_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,1024}$")

# Non-SELECT DDL, DML, data-movement, and scripting keywords blocked pre-flight.
# Checked against unquoted tokens so literal text and backtick columns stay safe.
_FORBIDDEN_SQL_TOKENS: frozenset[str] = frozenset({
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "MERGE",
    "TRUNCATE",
    "GRANT",
    "REVOKE",
    "EXPORT",
    "LOAD",
    "COPY",
    "CALL",
    "EXECUTE",
    "BEGIN",
    "DECLARE",
    "SET",
    "SYSTEM",
})

# Clauses terminating a `WHERE` filter span at the same parenthesis depth.
_WHERE_TERMINATORS: frozenset[str] = frozenset({
    "GROUP",
    "HAVING",
    "ORDER",
    "LIMIT",
    "QUALIFY",
    "WINDOW",
    "UNION",
    "INTERSECT",
    "EXCEPT",
    "FETCH",
})

# Clauses terminating a `JOIN ... ON` filter span at the same parenthesis depth.
_ON_TERMINATORS: frozenset[str] = _WHERE_TERMINATORS | frozenset({
    "WHERE",
    "INNER",
    "LEFT",
    "RIGHT",
    "FULL",
    "CROSS",
    "OUTER",
    "JOIN",
    "USING",
    "FROM",
})

# Comparison and membership operators capable of triggering partition pruning.
# Excludes `!=`, `<>`, and `IS NOT NULL` which cannot prune BigQuery partitions.
_PARTITION_PRUNE_OP_RE = re.compile(
    r"(?:>=|<=|(?<![!<>])=(?!=)|(?<!<)>(?!=)|<(?!>|=)|\bBETWEEN\b|\bIN\b)",
    re.IGNORECASE,
)

# SQL keyword/identifier tokenizer for parenthesis-aware clause extraction.
_CLAUSE_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[()]")

# Type alias for injectable hermetic HTTPS POST transport callbacks.
HttpPostFn = Callable[
    [str, dict[str, str], dict[str, object]],
    dict[str, object],
]

# Type alias for injectable hermetic HTTPS GET transport callbacks.
HttpGetFn = Callable[
    [str, dict[str, str]],
    dict[str, object],
]


def _scan_bigquery_sql(sql: str) -> tuple[str, str, str]:
  """Scans GoogleSQL once to strip comments and safely mask quoted literals.

  Returns three aligned representations:
  1. `comment_stripped`: Comments removed, literals and identifiers preserved.
  2. `firewall_masked`: Comments removed, strings -> `''`, backticks -> `__IDENT__`.
  3. `predicate_masked`: Comments removed, strings -> `''`, backticks unquoted.

  Args:
    sql: Raw candidate GoogleSQL query string.

  Returns:
    Triple `(comment_stripped, firewall_masked, predicate_masked)`.

  Raises:
    BigQueryMutationBlockedError: On unterminated string/identifier literals or
      unclosed `/* ... */` block comments (fail-closed against smuggling).
  """
  # Emit character chunks into three parallel buffers for O(n) single-pass scan.
  stripped_buf: list[str] = []
  firewall_buf: list[str] = []
  pred_buf: list[str] = []
  n = len(sql)
  i = 0

  # Walk characters sequentially so string delimiters take priority over comments.
  while i < n:
    ch = sql[i]

    # Strip `--` and `#` single-line comments while preserving token separation.
    # Replacing with a space prevents `DROP/*x*/TABLE` from fusing identifiers.
    if ch == "#" or (ch == "-" and i + 1 < n and sql[i + 1] == "-"):
      nl = sql.find("\n", i)
      i = n if nl == -1 else nl + 1
      stripped_buf.append(" ")
      firewall_buf.append(" ")
      pred_buf.append(" ")
      continue

    # Strip `/* ... */` block comments; fail closed if unclosed before EOF.
    # Unclosed block comments are rejected to block comment-smuggling payloads.
    if ch == "/" and i + 1 < n and sql[i + 1] == "*":
      end_idx = sql.find("*/", i + 2)
      if end_idx == -1:
        raise BigQueryMutationBlockedError(
            "Unterminated block comment in candidate BigQuery SQL."
        )
      i = end_idx + 2
      stripped_buf.append(" ")
      firewall_buf.append(" ")
      pred_buf.append(" ")
      continue

    # Detect optional GoogleSQL raw/byte string prefixes (`r`, `b`, `rb`, `br`).
    # Require a non-identifier boundary so trailing `r`/`b` in keywords stay raw.
    is_raw = False
    prefix_len = 0
    prev_is_ident = i > 0 and (sql[i - 1].isalnum() or sql[i - 1] == "_")
    if not prev_is_ident and ch in ("r", "R", "b", "B"):
      two = sql[i : i + 2].lower()
      if two in ("rb", "br") and i + 2 < n and sql[i + 2] in ("'", '"'):
        prefix_len = 2
        is_raw = True
      elif i + 1 < n and sql[i + 1] in ("'", '"'):
        prefix_len = 1
        is_raw = ch in ("r", "R")

    # Parse single-quoted, double-quoted, and triple-quoted GoogleSQL literals.
    quote_pos = i + prefix_len
    if quote_pos < n and sql[quote_pos] in ("'", '"'):
      q_char = sql[quote_pos]
      # Match triple-quoted strings (`'''` / `"""`) before single delimiters.
      is_triple = sql[quote_pos : quote_pos + 3] == q_char * 3
      delim = q_char * 3 if is_triple else q_char
      j = quote_pos + len(delim)
      closed = False
      while j < n:
        # Honor backslash escapes only in non-raw literals so `r'\'; DROP'` fails.
        if not is_raw and sql[j] == "\\" and j + 1 < n:
          j += 2
          continue
        if sql[j : j + len(delim)] == delim:
          # Standard SQL doubled-quote escape (`''` or `""`) in non-triple strings.
          if not is_triple and not is_raw and j + 1 < n and sql[j + 1] == q_char:
            j += 2
            continue
          j += len(delim)
          closed = True
          break
        j += 1
      # Fail closed on unterminated strings rather than guessing quote boundaries.
      if not closed:
        raise BigQueryMutationBlockedError(
            "Unterminated string literal in candidate BigQuery SQL."
        )
      # Preserve exact literal in `stripped_buf`; mask to `''` in analysis views.
      stripped_buf.append(sql[i:j])
      firewall_buf.append("''")
      pred_buf.append("''")
      i = j
      continue

    # Handle BigQuery backtick-quoted identifiers (e.g. `` `proj.ds.tbl` ``).
    if ch == "`":
      j = i + 1
      closed = False
      while j < n:
        # Honor escaped backticks inside quoted GoogleSQL identifiers.
        if sql[j] == "\\" and j + 1 < n:
          j += 2
          continue
        if sql[j] == "`":
          j += 1
          closed = True
          break
        j += 1
      # Reject unclosed backtick identifiers before keyword analysis runs.
      if not closed:
        raise BigQueryMutationBlockedError(
            "Unterminated backtick identifier in candidate BigQuery SQL."
        )
      stripped_buf.append(sql[i:j])
      # Mask identifier text for firewall so columns like `` `delete` `` pass.
      firewall_buf.append("__IDENT__")
      # Unquote identifier text for partition predicate matching.
      pred_buf.append(sql[i + 1 : j - 1])
      i = j
      continue

    # Copy ordinary SQL syntax characters across all three buffers verbatim.
    stripped_buf.append(ch)
    firewall_buf.append(ch)
    pred_buf.append(ch)
    i += 1

  return ("".join(stripped_buf), "".join(firewall_buf), "".join(pred_buf))


def assert_bigquery_read_only(sql: str) -> str:
  """Validates that `sql` is a single read-only GoogleSQL SELECT/WITH query.

  Strips comments and masks quoted literals safely, then hard-rejects empty
  inputs, stacked multi-statement `;` chains, non-SELECT entrypoints, and any
  unquoted DDL, DML, data-movement, or procedural keyword.

  Args:
    sql: Untrusted candidate GoogleSQL query string.

  Returns:
    Comment-stripped single-statement SQL string without a trailing semicolon.

  Raises:
    BigQueryMutationBlockedError: If `sql` is empty, malformed, multi-statement,
      or contains any non-SELECT DDL/DML/procedural token.
  """
  # Fail closed on non-string or empty candidate payloads.
  if not isinstance(sql, str) or not sql.strip():
    raise BigQueryMutationBlockedError("Empty SQL query is not permitted.")

  # Run single-pass lexical scanner to neutralize comments and quoted strings.
  comment_stripped, firewall_masked, _ = _scan_bigquery_sql(sql)
  masked_body = firewall_masked.strip()
  clean_body = comment_stripped.strip()
  if not masked_body or not clean_body:
    raise BigQueryMutationBlockedError("SQL query is empty after comment strip.")

  # Permit at most a single trailing semicolon; reject any stacked `;` chains.
  # Removing only one trailing `;` ensures `SELECT 1;;` still fails closed.
  if masked_body.endswith(";"):
    masked_body = masked_body[:-1].strip()
  if clean_body.endswith(";"):
    clean_body = clean_body[:-1].strip()
  if not masked_body:
    raise BigQueryMutationBlockedError("Empty SQL statement before semicolon.")
  if ";" in masked_body:
    raise BigQueryMutationBlockedError(
        "Multi-statement SQL chains are blocked in BigQuery read-only sandbox."
    )

  # Allow-list strictly SELECT and WITH CTE entrypoints (allowing leading `(`).
  # Parenthesized set operations like `(SELECT 1) UNION ALL (SELECT 2)` pass.
  leading = masked_body.lstrip("( \t\r\n")
  first_match = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", leading)
  first_tok = first_match.group(1).upper() if first_match else ""
  if first_tok not in {"SELECT", "WITH"}:
    raise BigQueryMutationBlockedError(
        f"Only read-only SELECT or WITH queries are permitted (got '{first_tok}')."
    )

  # Scan every unquoted keyword token against the forbidden mutation blocklist.
  # Word-boundary matching ensures `OFFSET` and `SYSTEM_TIME` stay distinct.
  for token in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", masked_body):
    upper_tok = token.upper()
    if upper_tok in _FORBIDDEN_SQL_TOKENS:
      raise BigQueryMutationBlockedError(
          f"Blocked forbidden non-read-only BigQuery SQL token '{upper_tok}'."
      )
  return clean_body


def _normalize_table_parts(table_ref: str) -> tuple[str, ...]:
  """Normalizes a BigQuery table reference into lowercase `(proj, ds, tbl)` parts."""
  # Strip backticks and unify legacy `project:dataset.table` colon separators.
  cleaned = table_ref.strip().replace("`", "").replace(":", ".").lower()
  return tuple(part.strip() for part in cleaned.split(".") if part.strip())


def _table_reference_matches(referenced: str, configured: str) -> bool:
  """Returns True when a BigQuery referenced table matches a configured target."""
  # Normalize both sides before comparing trailing `(dataset, table)` segments.
  ref_parts = _normalize_table_parts(referenced)
  cfg_parts = _normalize_table_parts(configured)
  if not ref_parts or not cfg_parts or len(cfg_parts) > len(ref_parts):
    return False
  # Match suffix segments so `table`, `ds.table`, and `proj.ds.table` all work.
  return ref_parts[-len(cfg_parts) :] == cfg_parts


def _extract_filter_clauses(predicate_masked_sql: str) -> tuple[str, ...]:
  """Extracts all `WHERE` and `ON` predicate spans across subqueries and CTEs."""
  # Track open clause spans as `(clause_kind, content_start_idx, paren_depth)`.
  active: list[tuple[str, int, int]] = []
  completed: list[str] = []
  depth = 0

  # Walk keywords and parentheses so inner subqueries/windows keep proper depth.
  for match in _CLAUSE_TOKEN_RE.finditer(predicate_masked_sql):
    tok = match.group(0)
    pos = match.start()

    # Track nested parentheses so window `ORDER BY` never closes an outer `WHERE`.
    if tok == "(":
      depth += 1
      continue
    if tok == ")":
      # Close any clause opened inside the exiting parenthesis scope.
      still_open: list[tuple[str, int, int]] = []
      for kind, start_idx, open_depth in active:
        if open_depth == depth:
          completed.append(predicate_masked_sql[start_idx:pos])
        else:
          still_open.append((kind, start_idx, open_depth))
      active = still_open
      depth = max(0, depth - 1)
      continue

    upper = tok.upper()
    # Close active clauses at the current depth when hitting a terminator token.
    next_active: list[tuple[str, int, int]] = []
    for kind, start_idx, open_depth in active:
      terminators = _WHERE_TERMINATORS if kind == "WHERE" else _ON_TERMINATORS
      if open_depth == depth and upper in terminators:
        completed.append(predicate_masked_sql[start_idx:pos])
      else:
        next_active.append((kind, start_idx, open_depth))
    active = next_active

    # Start capturing whenever entering a `WHERE` or `JOIN ... ON` predicate.
    if upper in {"WHERE", "ON"}:
      active.append((upper, match.end(), depth))

  # Flush clauses extending through the end of the SQL statement.
  for _, start_idx, _ in active:
    completed.append(predicate_masked_sql[start_idx:])
  return tuple(chunk.strip() for chunk in completed if chunk.strip())


def _split_top_level_boolean(expr: str, operator: str) -> tuple[str, ...]:
  """Splits a SQL boolean expression on top-level `AND` or `OR` outside parens.

  Args:
    expr: Comment-stripped SQL predicate fragment.
    operator: Uppercase boolean keyword (`"AND"` or `"OR"`).

  Returns:
    Tuple of non-empty top-level subexpressions.
  """
  parts: list[str] = []
  depth = 0
  start = 0
  # Match whole-word boolean operators while scanning parenthesis nesting depth.
  token_re = re.compile(rf"\(|\)|\b{re.escape(operator)}\b", re.IGNORECASE)
  for match in token_re.finditer(expr):
    tok = match.group(0)
    if tok == "(":
      depth += 1
    elif tok == ")":
      depth = max(0, depth - 1)
    elif depth == 0:
      chunk = expr[start : match.start()].strip()
      if chunk:
        parts.append(chunk)
      start = match.end()
  # Append final trailing predicate segment after the last top-level operator.
  tail = expr[start:].strip()
  if tail:
    parts.append(tail)
  return tuple(parts)


def _strip_outer_parens(expr: str) -> str:
  """Removes redundant balanced outer parentheses wrapping an entire expression."""
  text = expr.strip()
  while text.startswith("(") and text.endswith(")"):
    depth = 0
    # Only peel outer parens when depth stays > 0 until the final closing paren.
    for idx, ch in enumerate(text):
      depth += 1 if ch == "(" else (-1 if ch == ")" else 0)
      if depth == 0 and idx < len(text) - 1:
        return text
    text = text[1:-1].strip()
  return text


def _expr_prunes_partition(
    expr: str,
    col_patterns: Sequence[re.Pattern[str]],
) -> bool:
  """Soundly checks whether a boolean predicate enforces a partition bound.

  In SQL, a disjunction `A OR B` prunes partitions only if EVERY branch prunes
  the partition column, whereas a conjunction `A AND B` prunes if ANY branch
  prunes the partition column.

  Args:
    expr: SQL predicate expression stripped of string literals and comments.
    col_patterns: Compiled identifier regexes for the partition column/pseudo-cols.

  Returns:
    True when the boolean structure guarantees partition pruning.
  """
  cleaned = _strip_outer_parens(expr)
  if not cleaned:
    return False
  # Disjunction rule: every top-level OR branch must independently prune partitions.
  or_branches = _split_top_level_boolean(cleaned, "OR")
  if len(or_branches) > 1:
    return all(_expr_prunes_partition(branch, col_patterns) for branch in or_branches)
  # Conjunction rule: at least one top-level AND conjunct must prune partitions.
  and_branches = _split_top_level_boolean(cleaned, "AND")
  if len(and_branches) > 1:
    return any(_expr_prunes_partition(branch, col_patterns) for branch in and_branches)
  # Atomic predicate must include both a pruning operator and target partition column.
  if not _PARTITION_PRUNE_OP_RE.search(cleaned):
    return False
  return any(pat.search(cleaned) for pat in col_patterns)


def _clauses_prune_partition(
    clauses: Sequence[str],
    target_columns: frozenset[str],
) -> bool:
  """Returns True when any `WHERE`/`ON` clause soundly prunes a target column."""
  # Compile exact identifier patterns for the partition column and pseudo-columns.
  col_patterns = tuple(
      re.compile(rf"(?<![A-Za-z0-9_]){re.escape(col)}(?![A-Za-z0-9_])", re.IGNORECASE)
      for col in sorted(target_columns)
  )
  # Any single WHERE/ON clause that soundly constrains the partition column suffices.
  return any(_expr_prunes_partition(clause, col_patterns) for clause in clauses)


def detect_unpartitioned_full_scan(
    sql: str,
    referenced_tables: Sequence[str],
    partitioned_tables: Sequence[tuple[str, str]],
) -> tuple[bool, tuple[str, ...]]:
  """Audits invariant `I13_UNPARTITIONED_FULL_SCAN` on referenced tables.

  Checks whether any BigQuery table referenced by `sql` and registered in
  `partitioned_tables` as `(table_name, partition_column)` lacks a `WHERE` or
  `ON` pruning predicate on `partition_column`, `_PARTITIONDATE`, or
  `_PARTITIONTIME`.

  Args:
    sql: Candidate GoogleSQL query string.
    referenced_tables: Table identifiers reported by BigQuery dry-run.
    partitioned_tables: Configured `(table_name, partition_column)` pairs.

  Returns:
    Pair `(unpartitioned_full_scan_detected, partition_warnings_tuple)`.
  """
  # Short-circuit cleanly when no referenced or partitioned tables are declared.
  if not referenced_tables or not partitioned_tables:
    return (False, ())

  # Reuse single-pass lexical scanner to strip comments and unquote backticks.
  _, _, predicate_masked = _scan_bigquery_sql(sql)
  filter_clauses = _extract_filter_clauses(predicate_masked)

  # Cross-check every dry-run referenced table against declared partitioned tables.
  warnings: list[str] = []
  seen: set[tuple[str, str]] = set()
  for ref_table in referenced_tables:
    for cfg_table, part_col in partitioned_tables:
      if not _table_reference_matches(ref_table, cfg_table):
        continue
      cleaned_col = part_col.strip().strip("`")
      # Always allow BigQuery's native `_PARTITIONDATE`/`_PARTITIONTIME` filters.
      target_cols = frozenset(
          col.lower()
          for col in (cleaned_col, "_PARTITIONDATE", "_PARTITIONTIME")
          if col
      )
      # Emit deduplicated I13 diagnostic when no pruning predicate matches.
      if not _clauses_prune_partition(filter_clauses, target_cols):
        dedup_key = (ref_table.lower(), cleaned_col.lower())
        if dedup_key not in seen:
          seen.add(dedup_key)
          display_col = cleaned_col or "_PARTITIONDATE"
          warnings.append(
              f"I13_UNPARTITIONED_FULL_SCAN: table '{ref_table}' partitioned on "
              f"'{display_col}' lacks a WHERE/ON predicate on '{display_col}' "
              "(or _PARTITIONDATE/_PARTITIONTIME)."
          )
  return (bool(warnings), tuple(warnings))


def _validate_bq_project_id(project_id: str) -> str:
  """Validates `project_id` and chains any auth error into `BigQuerySandboxError`."""
  # Delegate syntax validation to shared `vertex_auth` to guarantee SSRF parity.
  try:
    return validate_gcp_project_id(project_id)
  except LLMAdapterAuthError as err:
    raise BigQuerySandboxError(
        "Invalid Google Cloud project ID for BigQuery sandbox."
    ) from err


def build_bigquery_jobs_url(project_id: str) -> str:
  """Constructs the validated BigQuery REST API v2 `jobs.insert` HTTPS URL.

  Args:
    project_id: Google Cloud project ID billed for BigQuery jobs.

  Returns:
    Validated `https://bigquery.googleapis.com/bigquery/v2/projects/{p}/jobs` URL.

  Raises:
    BigQuerySandboxError: If `project_id` fails GCP allow-list validation.
  """
  # Validate project ID via shared allow-list before interpolating the REST URL.
  proj = _validate_bq_project_id(project_id)
  return f"{_BIGQUERY_API_BASE}/projects/{proj}/jobs"


def _normalize_bq_location(location: str) -> str:
  """Validates BigQuery location and preserves canonical `'US'`/`'EU'` casing."""
  # Enforce strict ASCII allow-list via `vertex_auth` before normalizing case.
  try:
    loc = validate_gcp_location(location)
  except LLMAdapterAuthError as err:
    raise BigQuerySandboxError("Invalid BigQuery location identifier.") from err
  # Canonicalize BigQuery multi-region slugs (`US`, `EU`) per REST API docs.
  if loc in {"us", "eu"}:
    return loc.upper()
  return loc


def _coerce_nonneg_int(raw_val: object, default: int = 0) -> int:
  """Safely coerces BigQuery int64 JSON string/int fields to non-negative ints."""
  if raw_val is None:
    return default
  # Reject bool explicitly because bool subclasses int in Python.
  if isinstance(raw_val, bool):
    raise BigQuerySandboxError("Unexpected boolean in BigQuery integer field.")
  # BigQuery encodes 64-bit byte counts as decimal JSON strings (`"1048576"`).
  try:
    parsed = raw_val if isinstance(raw_val, int) else int(str(raw_val).strip(), 10)
  except (TypeError, ValueError) as err:
    raise BigQuerySandboxError("Malformed integer field in BigQuery response.") from err
  # Reject negative byte counters so malformed responses cannot bypass ceilings.
  if parsed < 0:
    raise BigQuerySandboxError("Negative integer field in BigQuery response.")
  return parsed


def _extract_referenced_tables(query_stats: Mapping[str, object]) -> tuple[str, ...]:
  """Extracts normalized `'project.dataset.table'` tuples from dry-run stats."""
  raw_refs = query_stats.get("referencedTables")
  if not isinstance(raw_refs, list):
    return ()
  # Accept both canonical BigQuery `TableReference` dicts and pre-formatted strings.
  refs: list[str] = []
  for item in raw_refs:
    if isinstance(item, str) and item.strip():
      refs.append(item.strip())
    elif isinstance(item, dict):
      proj = str(item.get("projectId", "")).strip()
      ds = str(item.get("datasetId", "")).strip()
      tbl = str(item.get("tableId", "")).strip()
      parts = [p for p in (proj, ds, tbl) if p]
      if parts:
        refs.append(".".join(parts))
  return tuple(refs)


def _decode_bq_cell(raw_val: object, field_type: str) -> Any:
  """Decodes a BigQuery REST cell value into a deterministic Python scalar."""
  if raw_val is None:
    return None
  upper_type = field_type.upper()
  if isinstance(raw_val, (dict, list)):
    # Serialize nested STRUCT/ARRAY values canonically for hash stability.
    return json.dumps(raw_val, sort_keys=True)
  # Coerce integer columns to Python `int` to match SQLite EX signature types.
  if upper_type in {"INT64", "INTEGER"}:
    try:
      return int(str(raw_val).strip())
    except ValueError:
      return str(raw_val)
  # Coerce floating and numeric columns to `float` for canonical rounding parity.
  if upper_type in {"FLOAT64", "FLOAT", "NUMERIC", "BIGNUMERIC"}:
    try:
      return float(str(raw_val).strip())
    except ValueError:
      return str(raw_val)
  # Normalize REST string booleans (`"true"`/`"false"`) to Python `bool`.
  if upper_type in {"BOOL", "BOOLEAN"}:
    if isinstance(raw_val, bool):
      return raw_val
    return str(raw_val).strip().lower() == "true"
  return str(raw_val)


def _decode_bq_rows(
    payload: Mapping[str, object],
    max_returned_rows: int,
) -> tuple[tuple[str, ...], tuple[tuple[Any, ...], ...]]:
  """Parses BigQuery REST `schema.fields` and `rows` into canonical tuples."""
  # Extract ordered column names and BigQuery types from response schema.
  schema = payload.get("schema")
  fields = schema.get("fields", []) if isinstance(schema, dict) else []
  col_names: list[str] = []
  col_types: list[str] = []
  if isinstance(fields, list):
    for fld in fields:
      if isinstance(fld, dict):
        col_names.append(str(fld.get("name", "")))
        col_types.append(str(fld.get("type", "STRING")))

  # Return empty row tuple cleanly when BigQuery returns a zero-row result set.
  raw_rows = payload.get("rows")
  if not isinstance(raw_rows, list):
    return (tuple(col_names), ())

  # Cap materialized row count to prevent memory exhaustion on wide analytical results.
  decoded: list[tuple[Any, ...]] = []
  for row_obj in raw_rows[:max_returned_rows]:
    # Support canonical BigQuery `{"f": [{"v": ...}]}` and plain list mocks.
    if isinstance(row_obj, dict) and isinstance(row_obj.get("f"), list):
      cells = row_obj["f"]
      vals = [
          _decode_bq_cell(
              cell.get("v") if isinstance(cell, dict) else cell,
              col_types[idx] if idx < len(col_types) else "STRING",
          )
          for idx, cell in enumerate(cells)
      ]
      decoded.append(tuple(vals))
    elif isinstance(row_obj, (list, tuple)):
      vals = [
          _decode_bq_cell(
              val,
              col_types[idx] if idx < len(col_types) else "STRING",
          )
          for idx, val in enumerate(row_obj)
      ]
      decoded.append(tuple(vals))
  return (tuple(col_names), tuple(decoded))


def _is_dataset_allowed(
    referenced_table: str,
    allowed_datasets: Sequence[str],
) -> bool:
  """Returns True when `referenced_table` belongs to `allowed_datasets`."""
  parts = _normalize_table_parts(referenced_table)
  # Require at least `(dataset, table)` segments to evaluate dataset scope.
  if len(parts) < 2:
    return False
  ref_ds = parts[-2]
  ref_proj_ds = f"{parts[-3]}.{parts[-2]}" if len(parts) >= 3 else ref_ds
  # Support both bare `dataset` allow-list entries and `project.dataset` entries.
  for allowed in allowed_datasets:
    norm = allowed.strip().replace("`", "").replace(":", ".").lower()
    if not norm:
      continue
    if "." in norm and ref_proj_ds == norm:
      return True
    if "." not in norm and ref_ds == norm:
      return True
  return False


class BigQueryReadOnlySandbox:
  """Pure-stdlib HTTPS read-only sandbox for Google Cloud BigQuery REST v2.

  Attributes:
    policy: Validated immutable `BigQueryPolicy` governing cost and scans.
    project_id: Validated Google Cloud project ID.
    location: Validated BigQuery routing location (`'US'`, `'EU'`, or regional).
    jobs_url: Validated HTTPS `jobs.insert` endpoint URL.
  """

  def __init__(
      self,
      policy: BigQueryPolicy,
      max_retries: int = 3,
      max_returned_rows: int = 10_000,
      adc_file: pathlib.Path | None = None,
      token_supplier: Callable[[], tuple[str, float]] | None = None,
      http_post_fn: HttpPostFn | None = None,
      http_get_fn: HttpGetFn | None = None,
      sleep_fn: Callable[[float], None] = time.sleep,
  ) -> None:
    """Initializes the BigQuery sandbox with TLS 1.2+ and OAuth2 ADC auth.

    Args:
      policy: Immutable `BigQueryPolicy` specifying project, ceiling, and guards.
      max_retries: Bounded retry count for transient 429/5xx HTTP errors.
      max_returned_rows: Maximum materialized rows returned from live execution.
      adc_file: Optional path override for Google Cloud ADC credentials JSON.
      token_supplier: Optional injectable `(token, ttl_sec)` supplier for tests.
      http_post_fn: Optional injectable HTTPS POST callable for hermetic tests.
      http_get_fn: Optional injectable HTTPS GET callable for result paging.
      sleep_fn: Optional injectable sleep callable for fast retry testing.

    Raises:
      BigQuerySandboxError: If policy project, location, or bounds are invalid.
    """
    # Validate all identifiers and numeric bounds eagerly so bad config fails fast.
    self.project_id = _validate_bq_project_id(policy.project_id)
    self.location = _normalize_bq_location(policy.location)
    if isinstance(policy.max_bytes_billed, bool) or policy.max_bytes_billed < 0:
      raise BigQuerySandboxError("max_bytes_billed must be a non-negative int.")
    if isinstance(policy.timeout_sec, bool) or policy.timeout_sec <= 0.0:
      raise BigQuerySandboxError("timeout_sec must be strictly positive.")
    if (
        isinstance(policy.partition_scan_threshold_bytes, bool)
        or policy.partition_scan_threshold_bytes < 0
    ):
      raise BigQuerySandboxError(
          "partition_scan_threshold_bytes must be a non-negative int."
      )

    # Clamp retries and row ceiling to safe operational bounds.
    self.policy = policy
    self.jobs_url = build_bigquery_jobs_url(self.project_id)
    self._max_retries = max(1, min(max_retries, 6))
    self._max_returned_rows = max(1, max_returned_rows)
    self._http_post_fn = http_post_fn
    self._http_get_fn = http_get_fn
    self._sleep_fn = sleep_fn

    # Enforce verified TLS 1.2+ certificates on all Google Cloud HTTPS traffic.
    self._ssl_ctx = ssl.create_default_context()
    self._ssl_ctx.minimum_version = ssl.TLSVersion.TLSv1_2

    # Avoid invoking local ADC or `gcloud` CLI during hermetic injected tests.
    eff_supplier = token_supplier
    if eff_supplier is None and http_post_fn is not None:
      eff_supplier = _hermetic_stub_token
    self._auth = VertexTokenResolver(
        ssl_ctx=self._ssl_ctx,
        adc_file=adc_file,
        token_supplier=eff_supplier,
    )

  def _post_json_once(
      self,
      url: str,
      payload: dict[str, object],
      bearer_token: str,
  ) -> dict[str, object]:
    """Executes one HTTPS POST request to BigQuery REST API v2."""
    # Never log headers because `Authorization` carries live bearer material.
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {bearer_token}",
        "x-goog-user-project": self.project_id,
    }
    # Short-circuit through injectable test transport when configured.
    if self._http_post_fn is not None:
      parsed = self._http_post_fn(url, headers, payload)
      if not isinstance(parsed, dict):
        raise BigQuerySandboxError("BigQuery POST response must be a JSON object.")
      return parsed

    # Serialize UTF-8 JSON body and execute verified TLS 1.2+ HTTPS POST.
    body_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body_bytes,
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(
        req, timeout=self.policy.timeout_sec, context=self._ssl_ctx
    ) as resp:
      parsed = json.loads(resp.read().decode("utf-8"))
    if not isinstance(parsed, dict):
      raise BigQuerySandboxError("BigQuery REST API returned non-object JSON.")
    return parsed

  def _get_json_once(
      self,
      url: str,
      bearer_token: str,
  ) -> dict[str, object]:
    """Executes one HTTPS GET request to fetch BigQuery `queries/{jobId}` rows."""
    # Attach OAuth2 bearer token and user-project billing header in memory only.
    headers = {
        "Authorization": f"Bearer {bearer_token}",
        "x-goog-user-project": self.project_id,
    }
    # Support hermetic GET injection for result-paging unit tests.
    if self._http_get_fn is not None:
      parsed = self._http_get_fn(url, headers)
      if not isinstance(parsed, dict):
        raise BigQuerySandboxError("BigQuery GET response must be a JSON object.")
      return parsed

    # Execute verified TLS 1.2+ HTTPS GET against BigQuery query results URL.
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(
        req, timeout=self.policy.timeout_sec, context=self._ssl_ctx
    ) as resp:
      parsed = json.loads(resp.read().decode("utf-8"))
    if not isinstance(parsed, dict):
      raise BigQuerySandboxError("BigQuery GET API returned non-object JSON.")
    return parsed

  def _request_with_retry(
      self,
      method: str,
      url: str,
      payload: dict[str, object] | None = None,
  ) -> dict[str, object]:
    """Sends a BigQuery REST request with bounded retry on 429/5xx and 401."""
    # Resolve OAuth2 bearer token once prior to entering bounded retry loop.
    try:
      bearer_token = self._auth.get_bearer_token()
    except LLMAdapterAuthError as err:
      raise BigQuerySandboxError("BigQuery OAuth2 authentication failed.") from err

    refreshed_on_401 = False
    last_err: Exception | None = None
    # Retry transient upstream errors while failing fast on 400/403/404 responses.
    for attempt in range(self._max_retries):
      try:
        if method == "POST":
          return self._post_json_once(url, payload or {}, bearer_token)
        return self._get_json_once(url, bearer_token)
      except urllib.error.HTTPError as err:
        last_err = err
        # Evict stale OAuth token once on HTTP 401 and retry immediately.
        if err.code == 401 and not refreshed_on_401 and attempt + 1 < self._max_retries:
          refreshed_on_401 = True
          self._auth.invalidate_token()
          try:
            bearer_token = self._auth.get_bearer_token()
          except LLMAdapterAuthError as auth_err:
            raise BigQuerySandboxError(
                "BigQuery OAuth2 token refresh failed."
            ) from auth_err
          continue
        # Fail closed without further retries on permanent HTTP status codes.
        if err.code not in _RETRYABLE_HTTP_CODES or attempt + 1 >= self._max_retries:
          _LOGGER.warning("BigQuery %s request failed with HTTP %d.", method, err.code)
          raise BigQuerySandboxError(
              f"BigQuery REST {method} request failed (HTTP {err.code})."
          ) from err
      except (
          urllib.error.URLError,
          http.client.HTTPException,
          OSError,
          TimeoutError,
          json.JSONDecodeError,
          UnicodeDecodeError,
      ) as err:
        last_err = err
        # Chain transport exception when bounded retry budget is exhausted.
        if attempt + 1 >= self._max_retries:
          _LOGGER.warning("BigQuery %s transport exhausted retries.", method)
          raise BigQuerySandboxError(
              f"BigQuery REST {method} transport failed."
          ) from err

      # Exponential backoff with OS CSPRNG jitter on transient 429/5xx bursts.
      jitter_sec = secrets.randbelow(250) / 1000.0
      self._sleep_fn((2.0**attempt) + jitter_sec)

    raise BigQuerySandboxError("BigQuery REST request exhausted retries.") from last_err

  def dry_run(self, sql: str) -> BigQueryDryRunResult:
    """Runs pre-flight firewall + BigQuery `dryRun=True` metadata analysis.

    Args:
      sql: Candidate GoogleSQL query string.

    Returns:
      BigQueryDryRunResult carrying estimated bytes, referenced tables, ceiling
      verdict, and `I13_UNPARTITIONED_FULL_SCAN` diagnostics.

    Raises:
      BigQueryMutationBlockedError: If `sql` fails the read-only firewall.
      BigQuerySandboxError: If BigQuery REST communication fails.
    """
    # Always enforce deterministic pre-flight read-only firewall before I/O.
    sanitized_sql = assert_bigquery_read_only(sql)
    # Build BigQuery `jobs.insert` dry-run payload using GoogleSQL (`useLegacySql=False`).
    payload: dict[str, object] = {
        "configuration": {
            "dryRun": True,
            "query": {
                "query": sanitized_sql,
                "useLegacySql": False,
            },
        },
        "jobReference": {
            "projectId": self.project_id,
            "location": self.location,
        },
    }
    # Measure dry-run metadata compilation latency with monotonic nanosecond clock.
    start_ns = time.perf_counter_ns()
    resp = self._request_with_retry("POST", self.jobs_url, payload=payload)
    elapsed_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 3)

    # Extract nested `statistics.query` metadata defensively against sparse mocks.
    stats = resp.get("statistics")
    stats_dict = stats if isinstance(stats, dict) else {}
    q_stats = stats_dict.get("query")
    q_stats_dict = q_stats if isinstance(q_stats, dict) else {}

    # Prefer `statistics.query.totalBytesProcessed`, falling back to job level.
    raw_bytes = q_stats_dict.get(
        "totalBytesProcessed", stats_dict.get("totalBytesProcessed", 0)
    )
    total_bytes = _coerce_nonneg_int(raw_bytes, default=0)
    cache_hit = bool(q_stats_dict.get("cacheHit", False))
    stmt_type = str(q_stats_dict.get("statementType", "SELECT")).strip().upper()
    referenced = _extract_referenced_tables(q_stats_dict)

    # Confirm BigQuery compiler agrees the query is purely a read-only SELECT.
    is_read_only = not stmt_type or stmt_type == "SELECT"
    exceeds_ceiling = total_bytes > self.policy.max_bytes_billed
    # Evaluate invariant I13 against referenced tables and configured partitions.
    unpart_scan, part_warnings = detect_unpartitioned_full_scan(
        sanitized_sql,
        referenced,
        self.policy.partitioned_tables,
    )

    # Log structured dry-run telemetry via lazy %-formatting.
    _LOGGER.debug(
        "BigQuery dry_run completed in %.2f ms (%d bytes, tables=%d, i13=%s).",
        elapsed_ms,
        total_bytes,
        len(referenced),
        unpart_scan,
    )
    return BigQueryDryRunResult(
        total_bytes_processed=total_bytes,
        cache_hit=cache_hit,
        statement_type=stmt_type or "SELECT",
        referenced_tables=referenced,
        is_read_only=is_read_only,
        exceeds_byte_ceiling=exceeds_ceiling,
        unpartitioned_full_scan=unpart_scan,
        partition_warnings=part_warnings,
        dry_run_latency_ms=elapsed_ms,
    )

  def dry_run_sql(self, sql: str) -> BigQueryDryRunResult:
    """Structural `DryRunPort` alias delegating directly to `dry_run(sql)`.

    Args:
      sql: Candidate GoogleSQL query string.

    Returns:
      BigQueryDryRunResult satisfying `DryRunPort` middleware contracts.
    """
    # Keeps BigQueryReadOnlySandbox plug-compatible with MCP middleware ports.
    return self.dry_run(sql)

  def execute(
      self,
      sql: str,
      enforce_partition_guard: bool = True,
      partition_threshold_bytes: int | None = None,
  ) -> BigQueryExecutionOutcome:
    """Executes a read-only BigQuery SELECT strictly after dry-run approval.

    Always executes `dry_run(sql)` first, aborting BEFORE any live query job is
    submitted if read-only verification fails, an unapproved dataset is touched,
    estimated bytes exceed `policy.max_bytes_billed`, or invariant
    `I13_UNPARTITIONED_FULL_SCAN` triggers above the byte threshold.

    Args:
      sql: Candidate GoogleSQL query string.
      enforce_partition_guard: When True, aborts unpartitioned full scans whose
        dry-run volume exceeds `partition_threshold_bytes`.
      partition_threshold_bytes: Optional override for
        `policy.partition_scan_threshold_bytes`.

    Returns:
      BigQueryExecutionOutcome carrying decoded rows, billing stats, dry-run
      telemetry, and canonical `result_signature`.

    Raises:
      BigQueryMutationBlockedError: If pre-flight firewall or dry-run rejects SQL.
      BigQueryCostCeilingError: If byte ceiling or I13 partition guard triggers.
      BigQuerySandboxError: If dataset allow-list or REST transport fails.
    """
    # Step 1: Mandatory dry-run pre-flight gate before any billable execution.
    sanitized_sql = assert_bigquery_read_only(sql)
    dry_res = self.dry_run(sanitized_sql)

    # Reject any statement the BigQuery compiler does not classify as SELECT.
    if not dry_res.is_read_only:
      raise BigQueryMutationBlockedError(
          f"BigQuery dry_run reported non-SELECT statement '{dry_res.statement_type}'."
      )

    # Step 2: Enforce optional dataset allow-list against dry-run referenced tables.
    if self.policy.allowed_datasets:
      for ref in dry_res.referenced_tables:
        if not _is_dataset_allowed(ref, self.policy.allowed_datasets):
          raise BigQuerySandboxError(
              f"Referenced table '{ref}' lies outside allowed BigQuery datasets."
          )

    # Step 3: Enforce hard byte ceiling BEFORE dispatching any live job.
    if dry_res.exceeds_byte_ceiling:
      raise BigQueryCostCeilingError(
          f"BigQuery dry_run estimated {dry_res.total_bytes_processed} bytes, "
          f"exceeding max_bytes_billed={self.policy.max_bytes_billed}."
      )

    # Step 4: Enforce I13_UNPARTITIONED_FULL_SCAN guard BEFORE live execution.
    eff_part_threshold = (
        self.policy.partition_scan_threshold_bytes
        if partition_threshold_bytes is None
        else partition_threshold_bytes
    )
    if (
        enforce_partition_guard
        and dry_res.unpartitioned_full_scan
        and dry_res.total_bytes_processed > eff_part_threshold
    ):
      raise BigQueryCostCeilingError(
          "BigQuery execution aborted by I13_UNPARTITIONED_FULL_SCAN guard: "
          + "; ".join(dry_res.partition_warnings)
      )

    # Step 5: Submit live read-only job with hard server-side `maximumBytesBilled`.
    live_payload: dict[str, object] = {
        "configuration": {
            "dryRun": False,
            "query": {
                "query": sanitized_sql,
                "useLegacySql": False,
                "maximumBytesBilled": str(self.policy.max_bytes_billed),
            },
        },
        "jobReference": {
            "projectId": self.project_id,
            "location": self.location,
        },
    }
    exec_start_ns = time.perf_counter_ns()
    live_resp = self._request_with_retry("POST", self.jobs_url, payload=live_payload)

    # Handle BigQuery job-level runtime errors without raising transport errors.
    status = live_resp.get("status")
    err_result = status.get("errorResult") if isinstance(status, dict) else None
    if isinstance(err_result, dict):
      elapsed_ms = round((time.perf_counter_ns() - exec_start_ns) / 1_000_000.0, 3)
      msg = str(err_result.get("message", "BigQuery job failed."))[:240]
      return BigQueryExecutionOutcome(
          succeeded=False,
          execution_time_ms=elapsed_ms,
          bytes_processed=dry_res.total_bytes_processed,
          bytes_billed=0,
          dry_run_result=dry_res,
          error_message=msg,
      )

    # Fetch rows via `queries/{jobId}` when `jobs.insert` omits inline rows.
    # Validate `jobId` against strict allow-list to block REST path traversal.
    result_payload: Mapping[str, object] = live_resp
    if "rows" not in live_resp and "schema" not in live_resp:
      job_ref = live_resp.get("jobReference")
      job_id = str(job_ref.get("jobId", "")).strip() if isinstance(job_ref, dict) else ""
      if job_id:
        if not _BQ_JOB_ID_RE.match(job_id):
          raise BigQuerySandboxError("Invalid BigQuery jobId returned by server.")
        timeout_ms = int(self.policy.timeout_sec * 1000)
        q_url = (
            f"{_BIGQUERY_API_BASE}/projects/{self.project_id}/queries/{job_id}"
            f"?location={urllib.parse.quote(self.location, safe='')}"
            f"&maxResults={self._max_returned_rows}&timeoutMs={timeout_ms}"
        )
        result_payload = self._request_with_retry("GET", q_url)

    # Decode typed rows and capture total live execution wall-clock latency.
    elapsed_ms = round((time.perf_counter_ns() - exec_start_ns) / 1_000_000.0, 3)
    col_names, rows = _decode_bq_rows(result_payload, self._max_returned_rows)

    # Extract actual billing stats, falling back to dry-run estimate if omitted.
    live_stats = live_resp.get("statistics")
    live_stats_dict = live_stats if isinstance(live_stats, dict) else {}
    live_q_stats = live_stats_dict.get("query")
    live_q_dict = live_q_stats if isinstance(live_q_stats, dict) else {}
    bytes_proc = _coerce_nonneg_int(
        live_q_dict.get(
            "totalBytesProcessed",
            result_payload.get("totalBytesProcessed", dry_res.total_bytes_processed),
        ),
        default=dry_res.total_bytes_processed,
    )
    bytes_billed = _coerce_nonneg_int(
        live_q_dict.get("totalBytesBilled", result_payload.get("totalBytesBilled", 0)),
        default=0,
    )

    # Hash normalized result rows identically to SQLiteReadOnlySandbox for EX parity.
    has_order_by = "ORDER BY" in sanitized_sql.upper()
    sig = compute_result_signature(rows, preserve_row_order=has_order_by)
    return BigQueryExecutionOutcome(
        succeeded=True,
        rows=rows,
        column_names=col_names,
        row_count=len(rows),
        execution_time_ms=elapsed_ms,
        bytes_processed=bytes_proc,
        bytes_billed=bytes_billed,
        dry_run_result=dry_res,
        error_message="",
        result_signature=sig,
    )


def _hermetic_stub_token() -> tuple[str, float]:
  """Supplies a non-sensitive in-memory stub token for hermetic injected tests."""
  # Static synthetic placeholder avoids disk ADC probes during offline tests.
  return ("hermetic-test-token", 3600.0)
