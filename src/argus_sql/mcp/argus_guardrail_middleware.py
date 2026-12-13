"""Composable Argus-SQL MCP guardrail middleware and JSON-RPC 2.0 dispatcher.

Wraps any external NL2SQL generator (e.g., Google Cloud Conversational
Analytics API, Gemini, or MCP Toolbox for Databases) behind a deterministic
pre-execution safety and cost-control boundary:
1. Read-only mutation firewall rejecting DDL/DML/stacked statements before any
   cloud dry-run or live query is dispatched.
2. Zero-token BigQuery/GoogleSQL algebraic repair (`SAFE_DIVIDE`, `NULLS LAST`,
   `DATE(col)`, and `I13_UNPARTITIONED_FULL_SCAN` bounded partition injection).
3. Optional `DryRunPort` before/after byte-scan verification enforcing a hard
   maximum byte ceiling while avoiding redundant round-trips on unchanged SQL.
4. Strict Model Context Protocol (MCP) JSON-RPC 2.0 server exposing four tools:
   `argus_verify_sql`, `argus_repair_sql`, `argus_dry_run_cost_check`, and
   `argus_ground_literals`.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import difflib
import json
import logging
import re
import time
from typing import Any

from argus_sql.mcp.bigquery_dialect_repair import audit_and_repair_bigquery_sql
from argus_sql.mcp.bigquery_dialect_repair import check_bigquery_read_only
from argus_sql.mcp.bigquery_dialect_repair import normalize_partition_guards
from argus_sql.mcp.exceptions import MCPProtocolError
from argus_sql.mcp.exceptions import MiddlewareBlockedError
from argus_sql.mcp.types import DryRunPort
from argus_sql.mcp.types import GuardrailDecision
from argus_sql.mcp.types import MCPToolCallRequest
from argus_sql.mcp.types import MCPToolCallResult
from argus_sql.mcp.types import MCPToolDefinition
from argus_sql.mcp.types import PartitionGuardPolicy
from argus_sql.mcp.types import PartitionGuardSpec

# Module-level logger following Google Python Style Guide lazy-% conventions.
_LOGGER = logging.getLogger(__name__)

# Standard JSON-RPC 2.0 error codes enforced on malformed or unknown requests.
_JSONRPC_INVALID_REQUEST: int = -32600
_JSONRPC_METHOD_NOT_FOUND: int = -32601
_JSONRPC_INVALID_PARAMS: int = -32602

# Default BigQuery byte ceiling (10 GiB) and public on-demand rate ($6.25/TiB).
_DEFAULT_MAX_BYTES_BILLED: int = 10 * (1024**3)
_BYTES_PER_TIB: float = float(1024**4)
_DEFAULT_BQ_USD_PER_TIB: float = 6.25

# Stopwords skipped when generating unigram query spans for literal grounding.
_GROUNDING_STOPWORDS: frozenset[str] = frozenset({
    "all", "and", "are", "average", "between", "by", "count", "find", "for",
    "from", "get", "give", "has", "have", "highest", "how", "in", "is", "list",
    "lowest", "many", "most", "number", "of", "on", "or", "per", "rate",
    "ratio", "return", "show", "sum", "than", "that", "the", "their", "this",
    "to", "top", "total", "was", "were", "what", "when", "where", "which",
    "who", "with",
})

# Regex capturing DDL `CREATE TABLE` blocks for `-- examples:` literal extraction.
_DDL_BLOCK_RE = re.compile(
    r"CREATE\s+TABLE\s+"
    r'(?:`((?:``|[^`])+)`|"((?:""|[^"])+)"|([a-zA-Z0-9_.-]+))\s*\('
    r"((?:--[^\n]*|'(?:''|[^'])*'|[^;])*?)\)\s*;",
    re.IGNORECASE | re.DOTALL,
)

# Regex capturing column names at the start of rendered DDL lines.
_DDL_COL_HEAD_RE = re.compile(
    r'^(?:`((?:``|[^`])+)`|"((?:""|[^"])+)"|([a-zA-Z0-9_]+))\s+'
)

# Regex capturing inline `-- ... examples: [...]` or `matched_values: [...]`.
_DDL_VALUES_LIST_RE = re.compile(
    r"\b(?:examples|matched_values)\s*:\s*\[([^\]]*)\]",
    re.IGNORECASE,
)


def _is_valid_jsonrpc_id(value: Any) -> bool:
  """Returns True when `value` is a legal JSON-RPC 2.0 correlation ID."""
  # Reject bool explicitly because Python `bool` is a subclass of `int`.
  if isinstance(value, bool):
    return False
  return value is None or isinstance(value, (str, int))


def _is_strict_int(value: Any) -> bool:
  """Returns True when `value` is a non-boolean integer."""
  # Guard integer validation against True/False masquerading as 1/0.
  return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_number(value: Any) -> bool:
  """Returns True when `value` is a non-boolean int or float."""
  # Guard numeric validation against booleans in decoded JSON payloads.
  return isinstance(value, (int, float)) and not isinstance(value, bool)


def _compute_trigrams(text: str) -> frozenset[str]:
  """Extracts boundary-padded character 3-grams from normalized lowercase text."""
  # Normalize whitespace and pad edges so prefix/suffix tokens carry full weight.
  norm = " ".join(text.lower().strip().split())
  padded = f"  {norm}  "
  # Short 1-character literals degenerate into a single padded trigram set.
  if len(padded) < 3:
    return frozenset({padded})
  return frozenset(padded[idx : idx + 3] for idx in range(len(padded) - 2))


def _literal_similarity(query_span: str, catalog_value: str) -> float:
  """Computes blended 3-gram Jaccard and SequenceMatcher similarity in `[0, 1]`."""
  # Canonicalize casing and repeated whitespace before similarity scoring.
  q_norm = " ".join(query_span.lower().strip().split())
  v_norm = " ".join(catalog_value.lower().strip().split())
  if not q_norm or not v_norm:
    return 0.0
  # Exact case-insensitive equality always receives a perfect `1.0` score.
  if q_norm == v_norm:
    return 1.0

  # Blend character 3-gram Jaccard (0.6) with edit sequence alignment (0.4).
  q_tri = _compute_trigrams(q_norm)
  v_tri = _compute_trigrams(v_norm)
  union_len = len(q_tri | v_tri)
  jaccard = (len(q_tri & v_tri) / union_len) if union_len else 0.0
  seq_ratio = difflib.SequenceMatcher(None, q_norm, v_norm).ratio()
  return round((0.6 * jaccard) + (0.4 * seq_ratio), 4)


def _extract_ddl_catalog_literals(ddl_prompt: str) -> list[tuple[str, str, str]]:
  """Parses `(table, column, sample_value)` triples from DDL inline comments."""
  extracted: list[tuple[str, str, str]] = []
  # Short-circuit immediately when DDL lacks inline catalog value annotations.
  if not ddl_prompt or (
      "examples:" not in ddl_prompt and "matched_values:" not in ddl_prompt
  ):
    return extracted

  # Scan each CREATE TABLE block for `-- ... examples: ['a', 'b']` annotations.
  for blk in _DDL_BLOCK_RE.finditer(ddl_prompt):
    tbl_name = (blk.group(1) or blk.group(2) or blk.group(3) or "").strip()
    # Inspect each column line independently to bind values to physical columns.
    for raw_line in blk.group(4).splitlines():
      if "--" not in raw_line:
        continue
      code_part, _, comment_part = raw_line.partition("--")
      col_m = _DDL_COL_HEAD_RE.match(code_part.strip())
      if col_m is None:
        continue
      col_name = (col_m.group(1) or col_m.group(2) or col_m.group(3) or "").strip()
      # Unescape quoted literals inside bracketed value lists.
      for val_m in _DDL_VALUES_LIST_RE.finditer(comment_part):
        for quoted in re.findall(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"", val_m.group(1)):
          val = quoted[1:-1].replace("''", "'").replace('""', '"').strip()
          if val:
            extracted.append((tbl_name, col_name, val))
  return extracted


def _extract_query_spans(question: str) -> list[str]:
  """Extracts quoted phrases and 1..3-word candidate spans from `question`."""
  spans: list[str] = []
  seen: set[str] = set()

  # Prioritize explicitly quoted entity literals appearing in the question.
  for quoted in re.findall(r"'([^']+)'|\"([^\"]+)\"", question):
    cand = (quoted[0] or quoted[1]).strip()
    if cand and cand.lower() not in seen:
      seen.add(cand.lower())
      spans.append(cand)

  # Generate 3-, 2-, and 1-token sliding spans while skipping pure stopwords.
  tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9_./-]*", question)
  for width in (3, 2, 1):
    # Longer multi-word phrases precede unigrams to favor full entity names.
    for start in range(0, max(0, len(tokens) - width + 1)):
      chunk = tokens[start : start + width]
      if width == 1 and (len(chunk[0]) < 3 or chunk[0].lower() in _GROUNDING_STOPWORDS):
        continue
      if all(tok.lower() in _GROUNDING_STOPWORDS for tok in chunk):
        continue
      phrase = " ".join(chunk)
      if phrase.lower() not in seen:
        seen.add(phrase.lower())
        spans.append(phrase)
  return spans


def _parse_partition_guards_arg(raw_value: Any) -> tuple[PartitionGuardPolicy, ...]:
  """Validates and normalizes `partition_guards` from JSON-RPC tool arguments."""
  # Treat omitted partition_guards as an empty policy tuple rather than an error.
  if raw_value is None:
    return ()
  if not isinstance(raw_value, list):
    raise MCPProtocolError(
        "Parameter 'partition_guards' must be a JSON array.",
        code=_JSONRPC_INVALID_PARAMS,
    )

  # Accept both JSON objects `{table, partition_col, default_window_expr}` and
  # compact 3-string tuples `[table, partition_col, default_window_expr]`.
  parsed: list[PartitionGuardPolicy] = []
  for item in raw_value:
    # Object representation provides explicit field names for MCP tool clients.
    if isinstance(item, Mapping):
      tbl, col, win = item.get("table"), item.get("partition_col"), item.get("default_window_expr", "")
      if not all(isinstance(v, str) for v in (tbl, col, win)):
        raise MCPProtocolError(
            "partition_guard object requires string table, partition_col, and default_window_expr.",
            code=_JSONRPC_INVALID_PARAMS,
        )
      parsed.append(PartitionGuardPolicy(str(tbl), str(col), str(win)))
    # Compact 3-tuple representation aligns with Python API ergonomics.
    elif isinstance(item, (list, tuple)) and len(item) == 3 and all(isinstance(v, str) for v in item):
      parsed.append(PartitionGuardPolicy(item[0], item[1], item[2]))
    else:
      # Fail closed on unrecognized element shapes with JSON-RPC `-32602`.
      raise MCPProtocolError(
          "Invalid partition_guards entry; expected 3-string list or object.",
          code=_JSONRPC_INVALID_PARAMS,
      )
  return normalize_partition_guards(parsed)


def _require_str_arg(
    arguments: Mapping[str, Any],
    key: str,
    required: bool = True,
    default: str = "",
) -> str:
  """Extracts and type-validates a string parameter from MCP tool arguments."""
  # Fail closed with JSON-RPC `-32602` whenever a required param is absent/wrong.
  if key not in arguments or arguments[key] is None:
    if required:
      raise MCPProtocolError(f"Missing required string parameter '{key}'.", code=_JSONRPC_INVALID_PARAMS)
    return default
  val = arguments[key]
  if not isinstance(val, str):
    raise MCPProtocolError(f"Parameter '{key}' must be a string.", code=_JSONRPC_INVALID_PARAMS)
  return val


def _build_mcp_tool_definitions() -> tuple[MCPToolDefinition, ...]:
  """Constructs immutable MCP JSON Schema tool definitions for discovery."""
  # Shared JSON Schema object reused by both verification and repair tools.
  guard_prop: dict[str, Any] = {"type": "array", "items": {"type": ["object", "array"]}}
  sql_props: dict[str, Any] = {
      "sql": {"type": "string", "description": "Candidate GoogleSQL statement."},
      "question": {"type": "string", "description": "User natural-language question."},
      "evidence": {"type": "string", "description": "Optional domain formula evidence."},
      "ddl_prompt": {"type": "string", "description": "Optional DDL with range metadata."},
      "partition_guards": guard_prop,
  }
  # Advertise all four deterministic Argus-SQL MCP guardrail capabilities.
  return (
      MCPToolDefinition(
          name="argus_verify_sql",
          description="Audits candidate GoogleSQL against read-only firewall, dialect invariants, and dry-run byte caps.",
          input_schema={"type": "object", "properties": sql_props, "required": ["sql"], "additionalProperties": False},
      ),
      MCPToolDefinition(
          name="argus_repair_sql",
          description="Applies zero-token BigQuery algebraic repairs (SAFE_DIVIDE, NULLS LAST, DATE, I13 guards) with dry-run verification.",
          input_schema={"type": "object", "properties": sql_props, "required": ["sql"], "additionalProperties": False},
      ),
      MCPToolDefinition(
          name="argus_dry_run_cost_check",
          description="Runs read-only firewall and dry-run byte estimation to enforce hard cost ceilings pre-execution.",
          input_schema={
              "type": "object",
              "properties": {
                  "sql": {"type": "string", "description": "Candidate GoogleSQL statement."},
                  "max_bytes_billed": {"type": "integer", "description": "Optional byte ceiling override."},
                  "bq_usd_per_tib": {"type": "number", "description": "BigQuery USD per TiB (default 6.25)."},
              },
              "required": ["sql"],
              "additionalProperties": False,
          },
      ),
      MCPToolDefinition(
          name="argus_ground_literals",
          description="Grounds natural-language entity spans against catalog cell values via 3-gram similarity.",
          input_schema={
              "type": "object",
              "properties": {
                  "question": {"type": "string", "description": "User natural-language question."},
                  "ddl_prompt": {"type": "string", "description": "Optional DDL with example values."},
                  "catalog_values": {"type": "array", "description": "Optional strings or {table,column,value} objects."},
                  "top_k": {"type": "integer", "description": "Maximum matches to return."},
                  "min_similarity": {"type": "number", "description": "Minimum similarity in [0.0, 1.0]."},
              },
              "required": ["question"],
              "additionalProperties": False,
          },
      ),
  )


class ArgusMCPGuardrailMiddleware:
  """Composable Argus-SQL MCP guardrail middleware for any SQL generator.

  Wraps external SQL producers behind deterministic read-only enforcement,
  zero-token GoogleSQL algebraic repair, before/after dry-run byte-ceiling
  verification, and a strict MCP JSON-RPC 2.0 tool server.
  """

  def __init__(
      self,
      dry_run_port: DryRunPort | None = None,
      max_bytes_billed: int = _DEFAULT_MAX_BYTES_BILLED,
      default_partition_guards: Sequence[PartitionGuardSpec] = (),
      known_literals: Sequence[tuple[str, str, str]] = (),
      server_name: str = "argus-sql-mcp-guardrail",
      server_version: str = "1.0.0",
      protocol_version: str = "2024-11-05",
  ) -> None:
    """Initializes the composable guardrail middleware and MCP dispatcher.

    Args:
      dry_run_port: Optional structural `DryRunPort` for byte estimation.
      max_bytes_billed: Hard byte ceiling above which queries are blocked.
      default_partition_guards: Default partitioned-table guard policies.
      known_literals: Optional `(table, column, value)` catalog literal triples.
      server_name: MCP `serverInfo.name` identifier for `initialize`.
      server_version: MCP `serverInfo.version` string for `initialize`.
      protocol_version: MCP protocol revision advertised in `initialize`.

    Raises:
      ValueError: If `max_bytes_billed` is negative.
    """
    # Enforce non-negative byte ceiling so cost enforcement is always well-defined.
    if max_bytes_billed < 0:
      raise ValueError("max_bytes_billed must be non-negative.")
    # Store optional decoupled DryRunPort and hard pre-execution cost ceiling.
    self._dry_run_port: DryRunPort | None = dry_run_port
    self._max_bytes_billed: int = max_bytes_billed
    # Normalize default partition guards once so every call runs in O(1) setup.
    self._default_partition_guards: tuple[PartitionGuardPolicy, ...] = normalize_partition_guards(default_partition_guards)
    # Retain immutable catalog literals and MCP protocol identity metadata.
    self._known_literals: tuple[tuple[str, str, str], ...] = tuple(known_literals)
    self._server_name: str = server_name
    self._server_version: str = server_version
    self._protocol_version: str = protocol_version
    # Build static MCP tool descriptors once for fast `tools/list` responses.
    self._tool_defs: tuple[MCPToolDefinition, ...] = _build_mcp_tool_definitions()

  def _merge_partition_guards(
      self,
      partition_guards: Sequence[PartitionGuardSpec],
  ) -> tuple[PartitionGuardPolicy, ...]:
    """Combines per-call partition guards with configured default guards."""
    # Per-call guards precede defaults so task-specific windows take priority.
    return normalize_partition_guards([*partition_guards, *self._default_partition_guards])

  def evaluate_and_repair(
      self,
      sql: str,
      question: str = "",
      evidence: str = "",
      ddl_prompt: str = "",
      partition_guards: Sequence[PartitionGuardSpec] = (),
      raise_on_block: bool = False,
  ) -> GuardrailDecision:
    """Runs mutation firewall, BigQuery algebraic repair, and dry-run gating.

    Args:
      sql: Candidate SQL emitted by any upstream NL2SQL agent or API.
      question: Optional user natural-language question.
      evidence: Optional external formula / business-rule evidence.
      ddl_prompt: Optional rendered DDL containing `range:` column bounds.
      partition_guards: Optional `(table, partition_col, default_window_expr)`
        policies for `I13_UNPARTITIONED_FULL_SCAN` protection.
      raise_on_block: When True, raises `MiddlewareBlockedError` if rejected.

    Returns:
      Immutable GuardrailDecision with approval status, repaired SQL, exact
      `bytes_before`/`bytes_after`, triggered invariants, and latency in `ms`.

    Raises:
      MiddlewareBlockedError: When `raise_on_block=True` and SQL is blocked.
    """
    # Track total middleware + dry-run latency monotonically in nanoseconds.
    start_ns = time.perf_counter_ns()

    # Stage 1: Fail closed on any DDL/DML/stacked SQL BEFORE calling DryRunPort.
    is_ro, blocked_reason = check_bigquery_read_only(sql)
    if not is_ro:
      elapsed_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 4)
      decision = GuardrailDecision(
          approved=False, original_sql=sql, repaired_sql=sql,
          invariants_triggered=("READ_ONLY_MUTATION_BLOCKED",), repairs_applied=(),
          bytes_before=None, bytes_after=None,
          middleware_latency_ms=elapsed_ms, blocked_reason=blocked_reason,
      )
      _LOGGER.warning("Middleware blocked mutation SQL: %s", blocked_reason)
      if raise_on_block:
        raise MiddlewareBlockedError(blocked_reason)
      return decision

    # Stage 2: Optional pre-repair dry-run captures exact baseline bytes scanned.
    bytes_before: int | None = None
    bytes_after: int | None = None
    invariants: list[str] = []
    before_report = None

    if self._dry_run_port is not None:
      before_report = self._dry_run_port.dry_run_sql(sql)
      bytes_before = before_report.total_bytes_processed
      # Fail closed if the cloud planner itself classifies SQL as non-read-only.
      if not before_report.is_read_only:
        elapsed_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 4)
        reason = "Dry-run backend classified candidate SQL as non-read-only."
        decision = GuardrailDecision(
            approved=False, original_sql=sql, repaired_sql=sql,
            invariants_triggered=("READ_ONLY_MUTATION_BLOCKED",), repairs_applied=(),
            bytes_before=bytes_before, bytes_after=bytes_before,
            middleware_latency_ms=elapsed_ms, blocked_reason=reason,
        )
        if raise_on_block:
          raise MiddlewareBlockedError(reason)
        return decision
      if before_report.unpartitioned_full_scan:
        invariants.append("I13_UNPARTITIONED_FULL_SCAN")

    # Stage 3: Execute deterministic zero-token BigQuery/GoogleSQL repair pass.
    effective_guards = self._merge_partition_guards(partition_guards)
    repair_report = audit_and_repair_bigquery_sql(
        sql, question=question, evidence=evidence, ddl_prompt=ddl_prompt,
        partition_guards=effective_guards, inject_partition_guards=True,
    )
    for code in repair_report.invariants_triggered:
      if code not in invariants:
        invariants.append(code)
    repaired_sql = repair_report.repaired_sql

    # Stage 4: Verify repaired SQL via DryRunPort (reuse report when unchanged).
    approved = True
    final_block_reason = ""
    if self._dry_run_port is not None and before_report is not None:
      normalized_orig = sql.strip().rstrip(";").strip()
      # Avoid redundant network round-trips when SQL required no algebraic change.
      after_report = (
          self._dry_run_port.dry_run_sql(repaired_sql)
          if repaired_sql != normalized_orig
          else before_report
      )
      bytes_after = after_report.total_bytes_processed
      if not after_report.is_read_only:
        approved = False
        if "READ_ONLY_MUTATION_BLOCKED" not in invariants:
          invariants.append("READ_ONLY_MUTATION_BLOCKED")
        final_block_reason = "Repaired SQL failed dry-run read-only verification."
      elif after_report.exceeds_byte_ceiling or after_report.total_bytes_processed > self._max_bytes_billed:
        # Enforce hard byte ceiling pre-execution so runaway scans cannot bill.
        approved = False
        if "BYTE_CEILING_EXCEEDED" not in invariants:
          invariants.append("BYTE_CEILING_EXCEEDED")
        final_block_reason = (
            f"Dry-run scan ({after_report.total_bytes_processed} bytes) "
            f"exceeds hard byte ceiling ({self._max_bytes_billed} bytes)."
        )

    elapsed_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 4)
    _LOGGER.debug(
        "Middleware evaluated SQL: approved=%s repairs=%d latency_ms=%.3f",
        approved, len(repair_report.repairs_applied), elapsed_ms,
    )
    decision = GuardrailDecision(
        approved=approved, original_sql=sql, repaired_sql=repaired_sql,
        invariants_triggered=tuple(invariants), repairs_applied=repair_report.repairs_applied,
        bytes_before=bytes_before, bytes_after=bytes_after,
        middleware_latency_ms=elapsed_ms, blocked_reason=final_block_reason,
    )
    if not approved and raise_on_block:
      raise MiddlewareBlockedError(final_block_reason)
    return decision

  def list_tools(self) -> tuple[MCPToolDefinition, ...]:
    """Returns immutable MCP tool definitions advertised by this server.

    Returns:
      Tuple of four `MCPToolDefinition` descriptors for `tools/list`.
    """
    return self._tool_defs

  def _handle_verify_sql_tool(self, request: MCPToolCallRequest) -> MCPToolCallResult:
    """Executes `argus_verify_sql` audit without mutating caller SQL."""
    # Measure pure verification wall-clock time for middleware latency accounting.
    start_ns = time.perf_counter_ns()
    args = request.arguments
    # Extract required SQL text and optional natural-language/DDL context.
    sql = _require_str_arg(args, "sql", required=True)
    question = _require_str_arg(args, "question", required=False)
    evidence = _require_str_arg(args, "evidence", required=False)
    ddl_prompt = _require_str_arg(args, "ddl_prompt", required=False)
    guards = self._merge_partition_guards(_parse_partition_guards_arg(args.get("partition_guards")))

    # Audit read-only safety and dialect invariants without injecting rewrites.
    report = audit_and_repair_bigquery_sql(
        sql, question=question, evidence=evidence, ddl_prompt=ddl_prompt,
        partition_guards=guards, inject_partition_guards=False,
    )
    invariants = list(report.invariants_triggered)
    approved, blocked_reason = report.is_read_only, report.blocked_reason
    bytes_est: int | None = None
    exceeds_ceiling = False

    # Run dry-run byte estimation only after static read-only check succeeds.
    if report.is_read_only and self._dry_run_port is not None:
      dr = self._dry_run_port.dry_run_sql(sql)
      bytes_est = dr.total_bytes_processed
      # Fail closed if the planner rejects the statement as non-read-only.
      if not dr.is_read_only:
        approved, blocked_reason = False, "Dry-run backend classified SQL as non-read-only."
        if "READ_ONLY_MUTATION_BLOCKED" not in invariants:
          invariants.append("READ_ONLY_MUTATION_BLOCKED")
      # Surface backend-detected unpartitioned scans alongside static I13 hits.
      if dr.unpartitioned_full_scan and "I13_UNPARTITIONED_FULL_SCAN" not in invariants:
        invariants.append("I13_UNPARTITIONED_FULL_SCAN")
      # Reject queries whose pre-flight byte estimate breaches the hard cap.
      if dr.exceeds_byte_ceiling or dr.total_bytes_processed > self._max_bytes_billed:
        exceeds_ceiling, approved = True, False
        if "BYTE_CEILING_EXCEEDED" not in invariants:
          invariants.append("BYTE_CEILING_EXCEEDED")
        blocked_reason = f"Dry-run scan ({dr.total_bytes_processed} bytes) exceeds ceiling ({self._max_bytes_billed} bytes)."

    # Package immutable verification telemetry for JSON-RPC serialization.
    elapsed_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 4)
    payload: dict[str, Any] = {
        "approved": approved, "is_read_only": report.is_read_only,
        "invariants_triggered": list(invariants), "bytes_estimated": bytes_est,
        "exceeds_byte_ceiling": exceeds_ceiling, "middleware_latency_ms": elapsed_ms,
        "blocked_reason": blocked_reason,
    }
    return MCPToolCallResult(
        request_id=request.request_id, is_error=not approved,
        content=payload, error_message=blocked_reason,
    )

  def _handle_repair_sql_tool(self, request: MCPToolCallRequest) -> MCPToolCallResult:
    """Executes `argus_repair_sql` via `evaluate_and_repair`."""
    # Validate inputs strictly before invoking deterministic repair + dry-run.
    args = request.arguments
    decision = self.evaluate_and_repair(
        sql=_require_str_arg(args, "sql", required=True),
        question=_require_str_arg(args, "question", required=False),
        evidence=_require_str_arg(args, "evidence", required=False),
        ddl_prompt=_require_str_arg(args, "ddl_prompt", required=False),
        partition_guards=_parse_partition_guards_arg(args.get("partition_guards")),
    )
    # Serialize GuardrailDecision fields cleanly for external MCP consumers.
    payload: dict[str, Any] = {
        "approved": decision.approved, "original_sql": decision.original_sql,
        "repaired_sql": decision.repaired_sql,
        "invariants_triggered": list(decision.invariants_triggered),
        "repairs_applied": list(decision.repairs_applied),
        "bytes_before": decision.bytes_before, "bytes_after": decision.bytes_after,
        "middleware_latency_ms": decision.middleware_latency_ms,
        "blocked_reason": decision.blocked_reason,
    }
    return MCPToolCallResult(
        request_id=request.request_id, is_error=not decision.approved,
        content=payload, error_message=decision.blocked_reason,
    )

  def _handle_dry_run_cost_tool(self, request: MCPToolCallRequest) -> MCPToolCallResult:
    """Executes `argus_dry_run_cost_check` with pre-flight safety & USD math."""
    args = request.arguments
    sql = _require_str_arg(args, "sql", required=True)
    # Allow per-call byte cap overrides while rejecting negative or bool values.
    raw_cap = args.get("max_bytes_billed")
    if raw_cap is None:
      byte_cap = self._max_bytes_billed
    elif _is_strict_int(raw_cap) and raw_cap >= 0:
      byte_cap = int(raw_cap)
    else:
      raise MCPProtocolError("Parameter 'max_bytes_billed' must be a non-negative integer.", code=_JSONRPC_INVALID_PARAMS)

    # Validate optional BigQuery on-demand TiB rate (defaults to $6.25/TiB).
    raw_rate = args.get("bq_usd_per_tib", _DEFAULT_BQ_USD_PER_TIB)
    if not _is_strict_number(raw_rate) or float(raw_rate) < 0.0:
      raise MCPProtocolError("Parameter 'bq_usd_per_tib' must be a non-negative number.", code=_JSONRPC_INVALID_PARAMS)
    usd_per_tib = float(raw_rate)

    # Always enforce static mutation firewall before touching DryRunPort.
    is_ro, reason = check_bigquery_read_only(sql)
    if not is_ro:
      return MCPToolCallResult(
          request_id=request.request_id, is_error=True,
          content={"approved": False, "is_read_only": False, "blocked_reason": reason},
          error_message=reason,
      )

    # Fail closed cleanly whenever no cloud DryRunPort adapter is attached.
    if self._dry_run_port is None:
      msg = "Dry-run cost check unavailable: no DryRunPort configured."
      return MCPToolCallResult(
          request_id=request.request_id, is_error=True,
          content={"approved": False, "error": msg}, error_message=msg,
      )

    # Compute exact BigQuery on-demand USD estimate and enforce byte cap.
    dr = self._dry_run_port.dry_run_sql(sql)
    exceeds = dr.exceeds_byte_ceiling or dr.total_bytes_processed > byte_cap
    est_usd = round((dr.total_bytes_processed / _BYTES_PER_TIB) * usd_per_tib, 6)
    approved = dr.is_read_only and not exceeds
    block_msg = (
        "Dry-run backend classified query as non-read-only."
        if not dr.is_read_only
        else (f"Estimated {dr.total_bytes_processed} bytes exceeds ceiling {byte_cap} bytes." if exceeds else "")
    )
    # Return full cost breakdown and partition warnings to caller agents.
    payload: dict[str, Any] = {
        "approved": approved, "total_bytes_processed": dr.total_bytes_processed,
        "estimated_cost_usd": est_usd, "is_read_only": dr.is_read_only,
        "exceeds_byte_ceiling": exceeds, "unpartitioned_full_scan": dr.unpartitioned_full_scan,
        "partition_warnings": list(dr.partition_warnings), "blocked_reason": block_msg,
    }
    return MCPToolCallResult(
        request_id=request.request_id, is_error=not approved,
        content=payload, error_message=block_msg,
    )

  def _handle_ground_literals_tool(self, request: MCPToolCallRequest) -> MCPToolCallResult:
    """Executes `argus_ground_literals` fuzzy cell-value matching."""
    args = request.arguments
    question = _require_str_arg(args, "question", required=True)
    ddl_prompt = _require_str_arg(args, "ddl_prompt", required=False)

    # Validate top_k and similarity threshold bounds strictly.
    raw_top_k = args.get("top_k", 5)
    if not _is_strict_int(raw_top_k) or raw_top_k <= 0:
      raise MCPProtocolError("Parameter 'top_k' must be a positive integer.", code=_JSONRPC_INVALID_PARAMS)
    raw_min_sim = args.get("min_similarity", 0.45)
    if not _is_strict_number(raw_min_sim) or not (0.0 <= float(raw_min_sim) <= 1.0):
      raise MCPProtocolError("Parameter 'min_similarity' must be a number in [0.0, 1.0].", code=_JSONRPC_INVALID_PARAMS)
    top_k, min_sim = int(raw_top_k), float(raw_min_sim)

    # Aggregate catalog entries from middleware config, DDL comments, and args.
    catalog_entries: list[tuple[str, str, str]] = [
        *self._known_literals,
        *_extract_ddl_catalog_literals(ddl_prompt),
    ]
    raw_catalog = args.get("catalog_values")
    if raw_catalog is not None:
      if not isinstance(raw_catalog, list):
        raise MCPProtocolError("Parameter 'catalog_values' must be a JSON array.", code=_JSONRPC_INVALID_PARAMS)
      for entry in raw_catalog:
        if isinstance(entry, str):
          catalog_entries.append(("", "", entry))
        elif isinstance(entry, Mapping) and isinstance(entry.get("value"), str):
          catalog_entries.append((str(entry.get("table", "")), str(entry.get("column", "")), str(entry["value"])))
        else:
          raise MCPProtocolError(
              "Each catalog_values entry must be a string or {table,column,value}.",
              code=_JSONRPC_INVALID_PARAMS,
          )

    # Score candidate question spans against every catalog value via 3-grams.
    best_by_entry: dict[tuple[str, str, str], tuple[float, str]] = {}
    for span in _extract_query_spans(question):
      for tbl, col, val in catalog_entries:
        score = _literal_similarity(span, val)
        if score < min_sim:
          continue
        key = (tbl, col, val)
        prev = best_by_entry.get(key)
        if prev is None or score > prev[0]:
          best_by_entry[key] = (score, span)

    # Rank grounded literals deterministically by descending similarity score.
    ranked = sorted(
        best_by_entry.items(),
        key=lambda item: (-item[1][0], item[0][2].lower(), item[0][0], item[0][1]),
    )[:top_k]
    matches = [
        {"table": tbl, "column": col, "matched_value": val, "query_span": span, "similarity": score}
        for (tbl, col, val), (score, span) in ranked
    ]
    return MCPToolCallResult(
        request_id=request.request_id, is_error=False,
        content={"matches": matches, "total_candidates_scanned": len(catalog_entries)},
    )

  def call_tool(self, request: MCPToolCallRequest) -> MCPToolCallResult:
    """Dispatches a validated `MCPToolCallRequest` to its registered handler.

    Args:
      request: Typed `MCPToolCallRequest` specifying tool name and arguments.

    Returns:
      Structured `MCPToolCallResult` emitted by the tool handler.

    Raises:
      MCPProtocolError: With `-32601` for unknown tools or `-32602` for invalid
        parameter schemas.
    """
    # Map registered MCP tool identifiers to their bound handler methods.
    handlers = {
        "argus_verify_sql": self._handle_verify_sql_tool,
        "argus_repair_sql": self._handle_repair_sql_tool,
        "argus_dry_run_cost_check": self._handle_dry_run_cost_tool,
        "argus_ground_literals": self._handle_ground_literals_tool,
    }
    handler = handlers.get(request.tool_name)
    if handler is None:
      raise MCPProtocolError(f"Unknown MCP tool: '{request.tool_name}'.", code=_JSONRPC_METHOD_NOT_FOUND)
    return handler(request)

  def _jsonrpc_error(self, request_id: str | int | None, code: int, message: str) -> dict[str, Any]:
    """Formats a standards-compliant JSON-RPC 2.0 error response dictionary."""
    # Emit canonical JSON-RPC 2.0 error envelope preserving caller correlation ID.
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}

  def handle_jsonrpc(self, payload: Any) -> dict[str, Any]:
    """Handles one inbound MCP JSON-RPC 2.0 request dictionary fail-closed.

    Supports `initialize`, `notifications/initialized`, `ping`, `tools/list`,
    and `tools/call`. Rejects malformed envelopes with `-32600`, unknown
    methods/tools with `-32601`, and malformed parameters with `-32602`.

    Args:
      payload: Decoded JSON-RPC 2.0 request object (expected to be a Mapping).

    Returns:
      JSON-serializable JSON-RPC 2.0 response dictionary.
    """
    # 1. Validate JSON-RPC 2.0 outer envelope strictly before dispatching.
    if not isinstance(payload, Mapping):
      return self._jsonrpc_error(None, _JSONRPC_INVALID_REQUEST, "JSON-RPC request must be an object.")
    # Reject invalid request IDs (`bool`, `list`, `dict`) per JSON-RPC 2.0 spec.
    raw_id = payload.get("id")
    if not _is_valid_jsonrpc_id(raw_id):
      return self._jsonrpc_error(None, _JSONRPC_INVALID_REQUEST, "JSON-RPC 'id' must be a string, integer, or null.")
    req_id: str | int | None = raw_id
    # Enforce exact JSON-RPC 2.0 protocol version tag on every message.
    if payload.get("jsonrpc") != "2.0":
      return self._jsonrpc_error(req_id, _JSONRPC_INVALID_REQUEST, "JSON-RPC 'jsonrpc' field must equal '2.0'.")
    # Require a non-empty string RPC method name before routing.
    method = payload.get("method")
    if not isinstance(method, str) or not method.strip():
      return self._jsonrpc_error(req_id, _JSONRPC_INVALID_REQUEST, "JSON-RPC 'method' must be a non-empty string.")

    # Validate optional `params` container is a JSON object (Mapping) when set.
    raw_params = payload.get("params")
    if raw_params is None:
      params: Mapping[str, Any] = {}
    elif isinstance(raw_params, Mapping):
      params = raw_params
    else:
      return self._jsonrpc_error(req_id, _JSONRPC_INVALID_PARAMS, "JSON-RPC 'params' must be a JSON object.")

    # 2. Handle MCP lifecycle handshake (`initialize`, `ping`, notification).
    if method == "initialize":
      # Advertise static tool capabilities and server version metadata.
      return {
          "jsonrpc": "2.0",
          "id": req_id,
          "result": {
              "protocolVersion": self._protocol_version,
              "capabilities": {"tools": {"listChanged": False}},
              "serverInfo": {"name": self._server_name, "version": self._server_version},
          },
      }
    # Acknowledge client post-initialize notification cleanly.
    if method == "notifications/initialized":
      return {"jsonrpc": "2.0", "id": req_id, "result": {"acknowledged": True}}
    # Respond to liveness probes with an empty JSON-RPC result object.
    if method == "ping":
      return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    # 3. Advertise registered guardrail tools on `tools/list`.
    if method == "tools/list":
      # Convert internal `MCPToolDefinition` records to MCP camelCase `inputSchema`.
      tools_payload = [
          {"name": t.name, "description": t.description, "inputSchema": t.input_schema}
          for t in self._tool_defs
      ]
      return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools_payload}}

    # 4. Validate and execute `tools/call` against registered guardrail tools.
    if method == "tools/call":
      # Require explicit non-empty tool name and JSON object arguments payload.
      tool_name = params.get("name")
      if not isinstance(tool_name, str) or not tool_name.strip():
        return self._jsonrpc_error(req_id, _JSONRPC_INVALID_PARAMS, "MCP 'tools/call' requires non-empty string 'params.name'.")
      raw_args = params.get("arguments", {})
      if not isinstance(raw_args, Mapping):
        return self._jsonrpc_error(req_id, _JSONRPC_INVALID_PARAMS, "MCP 'tools/call' requires 'params.arguments' to be an object.")
      # Dispatch typed call and convert protocol errors into JSON-RPC errors.
      tool_req = MCPToolCallRequest(request_id=req_id, tool_name=tool_name, arguments=dict(raw_args))
      try:
        tool_res = self.call_tool(tool_req)
      except MCPProtocolError as err:
        return self._jsonrpc_error(req_id, err.code, str(err))

      # Emit standard MCP text content plus structuredContent for consumers.
      result_body: dict[str, Any] = {
          "content": [{"type": "text", "text": json.dumps(tool_res.content, sort_keys=True)}],
          "structuredContent": tool_res.content,
          "isError": tool_res.is_error,
      }
      # Preserve diagnostic block reasons alongside the MCP `isError` flag.
      if tool_res.error_message:
        result_body["errorMessage"] = tool_res.error_message
      return {"jsonrpc": "2.0", "id": req_id, "result": result_body}

    # 5. Fail closed on any unrecognized JSON-RPC method with `-32601`.
    return self._jsonrpc_error(req_id, _JSONRPC_METHOD_NOT_FOUND, f"Method not found: '{method}'.")
