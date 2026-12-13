"""Pure-stdlib HTTPS client for Google Cloud's public Conversational Analytics API.

Constructs cleanly isolated `GCP-CA-Base` (raw BigQuery table references with
empty context) and `GCP-CA-Catalog` (Knowledge Catalog schema/column metadata,
`MIN..MAX` bounds, and verified query examples) payloads targeting the public
`geminidataanalytics.googleapis.com/v1alpha` `:chat` endpoint with TLS 1.2+,
`x-goog-user-project` billing attribution, bounded retry on 429/5xx, and true
uncached wall-clock latency instrumentation.
"""

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import logging
import pathlib
import re
import secrets
import ssl
import time
import urllib.error
import urllib.request

from argus_sql.adapters.exceptions import LLMAdapterAuthError
from argus_sql.adapters.vertex_auth import VertexTokenResolver
from argus_sql.adapters.vertex_auth import validate_gcp_location
from argus_sql.adapters.vertex_auth import validate_gcp_project_id
from argus_sql.cloud_gcp.exceptions import ConversationalAnalyticsError
from argus_sql.cloud_gcp.types import ConversationalAnalyticsConfig
from argus_sql.cloud_gcp.types import ConversationalAnalyticsResponse

# Module-level logger following Google Python Style Guide lazy-% conventions.
_LOGGER = logging.getLogger(__name__)

# Public Google Cloud Conversational Analytics REST API v1alpha host.
_CA_API_BASE = "https://geminidataanalytics.googleapis.com/v1alpha"

# Transient HTTP status codes eligible for bounded exponential retry.
_RETRYABLE_HTTP_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})

# Strict identifier allow-list for BigQuery project/dataset/table reference parts.
# Blocks whitespace, quotes, slashes, and control characters from payload refs.
_BQ_IDENT_PART_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_$-]{0,1023}$")

# Regex matching markdown-fenced GoogleSQL/BigQuery/SQL blocks in text fallback.
_GOOGLESQL_FENCE_RE = re.compile(
    r"```(?:googlesql|bigquery|bq|sql)\s*(.*?)```",
    re.IGNORECASE | re.DOTALL,
)

# Type alias for injectable hermetic HTTPS POST transport callbacks.
# Real `:chat` REST responses may arrive as a JSON list of messages or a dict.
CAHttpPostFn = Callable[
    [str, dict[str, str], dict[str, object]],
    dict[str, object] | list[object],
]


def normalize_ca_mode(mode: str) -> str:
  """Normalizes and validates the Conversational Analytics experimental arm mode.

  Args:
    mode: Arm identifier (`'base'`, `'gcp-ca-base'`, `'catalog'`, or
      `'gcp-ca-catalog'`).

  Returns:
    Canonical mode string (`'base'` or `'catalog'`).

  Raises:
    ConversationalAnalyticsError: If `mode` is unrecognized.
  """
  # Map friendly paper labels onto canonical `'base'` / `'catalog'` keys.
  cleaned = mode.strip().lower()
  if cleaned in {"base", "gcp-ca-base"}:
    return "base"
  if cleaned in {"catalog", "gcp-ca-catalog"}:
    return "catalog"
  # Fail closed on unrecognized arm selectors so experiments never drift silently.
  raise ConversationalAnalyticsError(
      f"Unsupported Conversational Analytics mode '{mode}'; "
      "expected 'base' or 'catalog'."
  )


def build_ca_chat_url(project_id: str, location: str = "global") -> str:
  """Constructs a validated HTTPS Conversational Analytics `:chat` endpoint URL.

  Args:
    project_id: Google Cloud project ID billed for Conversational Analytics.
    location: API location slug (`'global'` or regional slug).

  Returns:
    Validated `https://geminidataanalytics.googleapis.com/v1alpha/...:chat` URL.

  Raises:
    ConversationalAnalyticsError: If `project_id` or `location` is invalid.
  """
  # Validate project and location via vertex_auth allow-lists to prevent SSRF.
  try:
    proj = validate_gcp_project_id(project_id)
    loc = validate_gcp_location(location)
  except LLMAdapterAuthError as err:
    raise ConversationalAnalyticsError(
        "Invalid Google Cloud project ID or location for Conversational Analytics."
    ) from err
  # Construct canonical public `:chat` URL targeting the validated project path.
  return f"{_CA_API_BASE}/projects/{proj}/locations/{loc}:chat"


def _parse_bq_table_reference(
    raw_ref: str,
    default_project_id: str,
) -> dict[str, str]:
  """Parses a BigQuery table identifier into `{projectId, datasetId, tableId}`."""
  # Normalize backtick quoting and legacy `project:dataset.table` colon syntax.
  cleaned = raw_ref.strip().replace("`", "").replace(":", ".")
  parts = [part.strip() for part in cleaned.split(".") if part.strip()]
  # Support both 2-part (`dataset.table`) and 3-part (`project.dataset.table`).
  if len(parts) == 2:
    proj_id, dataset_id, table_id = default_project_id, parts[0], parts[1]
  elif len(parts) == 3:
    proj_id, dataset_id, table_id = parts[0], parts[1], parts[2]
  else:
    raise ConversationalAnalyticsError(
        f"Invalid BigQuery table reference '{raw_ref}'; expected "
        "'dataset.table' or 'project.dataset.table'."
    )

  # Fail closed if any table reference segment contains unsafe characters.
  for segment in (proj_id, dataset_id, table_id):
    if not _BQ_IDENT_PART_RE.match(segment):
      raise ConversationalAnalyticsError(
          f"Unsafe BigQuery table reference segment '{segment}'."
      )
  # Return canonical BigQuery `BigQueryTableReference` JSON schema object.
  return {
      "projectId": proj_id,
      "datasetId": dataset_id,
      "tableId": table_id,
  }


def _format_catalog_instruction_and_examples(
    catalog_context: str,
    verified_queries: Sequence[tuple[str, str] | str],
) -> tuple[str, list[dict[str, str]]]:
  """Formats Knowledge Catalog context and verified queries for `GCP-CA-Catalog`."""
  sections: list[str] = []
  # Attach Knowledge Catalog descriptions and `MIN..MAX` bounds when supplied.
  cleaned_catalog = catalog_context.strip()
  if cleaned_catalog:
    sections.append(
        "Knowledge Catalog Metadata & Value Bounds:\n" + cleaned_catalog
    )

  # Convert verified `(question, sql)` pairs into API `exampleQueries` objects.
  # Also mirror concise examples inside `systemInstruction` for full grounding.
  example_queries: list[dict[str, str]] = []
  rendered_examples: list[str] = []
  for item in verified_queries:
    if isinstance(item, tuple) and len(item) == 2:
      q_text = str(item[0]).strip()
      sql_text = str(item[1]).strip()
      if sql_text:
        example_queries.append({
            "naturalLanguageQuestion": q_text,
            "sqlQuery": sql_text,
        })
        rendered_examples.append(f"Q: {q_text}\nSQL: {sql_text}")
    elif isinstance(item, str) and item.strip():
      # Accept bare verified SQL strings when no paired NL question is attached.
      sql_text = item.strip()
      example_queries.append({
          "naturalLanguageQuestion": "",
          "sqlQuery": sql_text,
      })
      rendered_examples.append(f"SQL: {sql_text}")

  if rendered_examples:
    sections.append(
        "Verified Reference Queries:\n" + "\n\n".join(rendered_examples)
    )
  return ("\n\n".join(sections), example_queries)


def build_ca_chat_payload(
    question: str,
    config: ConversationalAnalyticsConfig,
) -> dict[str, object]:
  """Builds a Conversational Analytics `:chat` JSON payload for Base or Catalog.

  In `'base'` mode (`GCP-CA-Base`), attaches ONLY raw BigQuery table references
  with an explicitly empty `systemInstruction` and zero verified queries so the
  raw-table control arm remains strictly uncontaminated. In `'catalog'` mode
  (`GCP-CA-Catalog`), enriches `inlineContext` with Knowledge Catalog column
  descriptions, `MIN..MAX` bounds, and verified query examples.

  Args:
    question: User natural language analytical question.
    config: ConversationalAnalyticsConfig specifying mode, tables, and context.

  Returns:
    JSON-serializable Conversational Analytics `ChatRequest` dictionary.

  Raises:
    ConversationalAnalyticsError: If `question`, identifiers, mode, or table
      references fail validation.
  """
  # Reject empty or whitespace-only user prompts prior to payload assembly.
  cleaned_q = question.strip()
  if not cleaned_q:
    raise ConversationalAnalyticsError("Question must not be empty.")

  # Validate project, location, and arm selector before building request JSON.
  try:
    proj = validate_gcp_project_id(config.project_id)
    loc = validate_gcp_location(config.location)
  except LLMAdapterAuthError as err:
    raise ConversationalAnalyticsError(
        "Invalid project ID or location in ConversationalAnalyticsConfig."
    ) from err
  norm_mode = normalize_ca_mode(config.mode)

  # Parse every BigQuery table reference against strict identifier allow-lists.
  table_refs = [
      _parse_bq_table_reference(tbl, proj) for tbl in config.dataset_tables
  ]
  inline_context: dict[str, object] = {
      "datasourceReferences": {
          "bq": {
              "tableReferences": table_refs,
          }
      },
      # Keep Python code-interpreter off so evaluation measures pure SQL synthesis.
      "options": {
          "analysis": {
              "python": {"enabled": False},
          }
      },
  }

  # Enforce strict experimental separation between Base and Catalog arms.
  # Even if `config` holds catalog fields, `'base'` mode strips them cleanly.
  if norm_mode == "base":
    inline_context["systemInstruction"] = ""
  else:
    sys_instr, example_queries = _format_catalog_instruction_and_examples(
        config.catalog_context,
        config.verified_queries,
    )
    inline_context["systemInstruction"] = sys_instr
    # Attach structured `exampleQueries` only when verified pairs exist.
    if example_queries:
      inline_context["exampleQueries"] = example_queries

  # Assemble canonical `ChatRequest` envelope with validated resource parent.
  return {
      "parent": f"projects/{proj}/locations/{loc}",
      "messages": [{"userMessage": {"text": cleaned_q}}],
      "inlineContext": inline_context,
  }


def _extract_fenced_googlesql(text: str) -> str:
  """Extracts a GoogleSQL statement from markdown code fences or bare SQL."""
  if not text or not text.strip():
    return ""
  # Prefer explicit markdown fenced blocks (` ```sql `, ` ```googlesql `, ` ```bigquery `).
  matches = _GOOGLESQL_FENCE_RE.findall(text)
  if matches:
    # Take the final SQL block when multi-step reasoning includes revisions.
    candidate = matches[-1].strip()
    return candidate.rstrip(";").strip()
  # Fall back to bare SQL only when the entire trimmed text starts as a query.
  # Requiring `WITH <ident>` prevents false matches on English prose starting with "with".
  stripped = text.strip()
  if re.match(r"^(?:SELECT\b|WITH\s+[A-Za-z_`])", stripped, re.IGNORECASE):
    return stripped.rstrip(";").strip()
  return ""


def _coerce_nonneg_int(raw_val: object) -> int:
  """Safely parses an optional non-negative token counter from API metadata."""
  # Ignore omitted, null, or boolean metadata values cleanly.
  if raw_val is None or isinstance(raw_val, bool):
    return 0
  try:
    parsed = raw_val if isinstance(raw_val, int) else int(str(raw_val).strip(), 10)
  except (TypeError, ValueError):
    return 0
  return parsed if parsed > 0 else 0


def _collect_usage_tokens(obj: Mapping[str, object]) -> tuple[int, int]:
  """Extracts `(prompt_tokens, completion_tokens)` from optional usageMetadata."""
  usage = obj.get("usageMetadata")
  if not isinstance(usage, dict):
    return (0, 0)
  # Support both camelCase GCP REST fields and snake_case fallback fields.
  p_tok = _coerce_nonneg_int(
      usage.get("promptTokenCount", usage.get("prompt_tokens"))
  )
  # Include reasoning thought tokens alongside visible candidate tokens.
  c_tok = _coerce_nonneg_int(
      usage.get(
          "candidatesTokenCount",
          usage.get("completionTokenCount", usage.get("completion_tokens")),
      )
  ) + _coerce_nonneg_int(usage.get("thoughtsTokenCount"))
  return (p_tok, c_tok)


def extract_ca_response(
    raw_payload: Mapping[str, object] | Sequence[object],
    mode: str = "base",
    uncached_latency_ms: float = 0.0,
) -> ConversationalAnalyticsResponse:
  """Parses a Conversational Analytics `:chat` JSON payload into a response.

  Handles both streaming JSON arrays (`[{"systemMessage": ...}, ...]`) returned
  by live REST calls and single/wrapped dict responses (`{"messages": [...]}` or
  `{"systemMessage": ...}`).

  Args:
    raw_payload: Decoded JSON list or dictionary returned by `:chat`.
    mode: Experimental arm selector (`'base'` or `'catalog'`).
    uncached_latency_ms: Measured uncached HTTPS round-trip duration in ms.

  Returns:
    Immutable `ConversationalAnalyticsResponse` containing extracted SQL, text,
    usage tokens, latency, and trace events.

  Raises:
    ConversationalAnalyticsError: If `raw_payload` is malformed.
  """
  # Validate arm label and initialize response accumulators.
  norm_mode = normalize_ca_mode(mode)
  prompt_tokens = 0
  completion_tokens = 0
  generated_sql = ""
  text_chunks: list[str] = []
  trace: list[tuple[str, str]] = []

  # Normalize list, wrapped `{"messages": [...]}`, or single dict into a sequence.
  if isinstance(raw_payload, Mapping):
    top_p, top_c = _collect_usage_tokens(raw_payload)
    prompt_tokens += top_p
    completion_tokens += top_c
    # Support direct top-level `generatedSql` in simplified single-object mocks.
    direct_sql = raw_payload.get("generatedSql") or raw_payload.get("generated_sql")
    if isinstance(direct_sql, str) and direct_sql.strip():
      generated_sql = direct_sql.strip().rstrip(";").strip()
    nested = raw_payload.get("messages")
    messages: list[object] = list(nested) if isinstance(nested, list) else [raw_payload]
  elif isinstance(raw_payload, Sequence) and not isinstance(raw_payload, (str, bytes)):
    messages = list(raw_payload)
  else:
    raise ConversationalAnalyticsError(
        "Conversational Analytics response must be a JSON object or array."
    )

  # Walk every `systemMessage` event preserving order and capturing final SQL.
  for msg in messages:
    if not isinstance(msg, Mapping):
      continue
    msg_p, msg_c = _collect_usage_tokens(msg)
    prompt_tokens += msg_p
    completion_tokens += msg_c

    sys_msg = msg.get("systemMessage")
    if not isinstance(sys_msg, Mapping):
      continue

    # Record schema-resolution steps for latency & silent-failure auditing.
    if isinstance(sys_msg.get("schema"), Mapping):
      trace.append(("schema", "schema_resolved"))

    # Capture canonical `systemMessage.data.generatedSql` (latest wins on retry).
    data_block = sys_msg.get("data")
    if isinstance(data_block, Mapping):
      sql_val = data_block.get("generatedSql") or data_block.get("generated_sql")
      if isinstance(sql_val, str) and sql_val.strip():
        generated_sql = sql_val.strip().rstrip(";").strip()
        trace.append(("data.generatedSql", generated_sql[:200]))
      elif data_block.get("result") is not None:
        trace.append(("data.result", "rows_returned"))

    # Accumulate natural language answer parts across streamed text frames.
    text_block = sys_msg.get("text")
    if isinstance(text_block, Mapping):
      parts = text_block.get("parts")
      if isinstance(parts, list):
        joined = "\n".join(str(p) for p in parts if isinstance(p, str) and p.strip())
        if joined:
          text_chunks.append(joined)
          trace.append(("text", joined[:200]))
    elif isinstance(text_block, str) and text_block.strip():
      text_chunks.append(text_block.strip())
      trace.append(("text", text_block.strip()[:200]))

    # Preserve inline API error frames inside `raw_trace` for diagnostics.
    err_block = sys_msg.get("error")
    if isinstance(err_block, Mapping):
      err_text = str(err_block.get("text", err_block.get("message", "error")))
      trace.append(("error", err_text[:200]))

  natural_response = "\n".join(text_chunks).strip()
  # Fall back to fenced SQL extraction when `generatedSql` was omitted by API.
  if not generated_sql and natural_response:
    generated_sql = _extract_fenced_googlesql(natural_response)

  # Clamp negative clocks safely to 0.0 and return immutable response dataclass.
  return ConversationalAnalyticsResponse(
      generated_sql=generated_sql,
      natural_response=natural_response,
      uncached_latency_ms=round(max(0.0, float(uncached_latency_ms)), 3),
      prompt_tokens=prompt_tokens,
      completion_tokens=completion_tokens,
      mode=norm_mode,
      raw_trace=tuple(trace),
  )


class ConversationalAnalyticsClient:
  """Zero-dependency HTTPS client for Google Cloud Conversational Analytics API.

  Attributes:
    config: Default immutable `ConversationalAnalyticsConfig`.
    project_id: Validated Google Cloud project ID.
    location: Validated Conversational Analytics API location.
    endpoint_url: Constructed HTTPS `:chat` endpoint URL.
  """

  def __init__(
      self,
      config: ConversationalAnalyticsConfig,
      max_retries: int = 3,
      adc_file: pathlib.Path | None = None,
      token_supplier: Callable[[], tuple[str, float]] | None = None,
      http_post_fn: CAHttpPostFn | None = None,
      sleep_fn: Callable[[float], None] = time.sleep,
  ) -> None:
    """Initializes the Conversational Analytics client with TLS 1.2+ & OAuth2.

    Args:
      config: Immutable `ConversationalAnalyticsConfig` for this client.
      max_retries: Bounded retry attempts on transient 429/5xx HTTP errors.
      adc_file: Optional path override for Google Cloud ADC credentials JSON.
      token_supplier: Optional injectable `(token, ttl_sec)` provider for tests.
      http_post_fn: Optional injectable HTTPS POST callable for hermetic tests.
      sleep_fn: Optional injectable sleep callable for fast retry tests.

    Raises:
      ConversationalAnalyticsError: If config project, location, mode, or
        timeout fails validation.
    """
    # Validate identifiers, mode, and timeout eagerly so misconfigs fail closed.
    try:
      self.project_id = validate_gcp_project_id(config.project_id)
      self.location = validate_gcp_location(config.location)
    except LLMAdapterAuthError as err:
      raise ConversationalAnalyticsError(
          "Invalid Google Cloud project ID or location for CA client."
      ) from err
    normalize_ca_mode(config.mode)
    if isinstance(config.timeout_sec, bool) or config.timeout_sec <= 0.0:
      raise ConversationalAnalyticsError("timeout_sec must be strictly positive.")

    # Store validated endpoint and clamp retry budget within `[1, 6]`.
    self.config = config
    self.endpoint_url = build_ca_chat_url(self.project_id, self.location)
    self._max_retries = max(1, min(max_retries, 6))
    self._http_post_fn = http_post_fn
    self._sleep_fn = sleep_fn

    # Enforce verified TLS 1.2+ certificates on all Google Cloud HTTPS traffic.
    self._ssl_ctx = ssl.create_default_context()
    self._ssl_ctx.minimum_version = ssl.TLSVersion.TLSv1_2

    # Avoid probing local ADC or `gcloud` CLI during hermetic injected tests.
    eff_supplier = token_supplier
    if eff_supplier is None and http_post_fn is not None:
      eff_supplier = _hermetic_ca_stub_token
    self._auth = VertexTokenResolver(
        ssl_ctx=self._ssl_ctx,
        adc_file=adc_file,
        token_supplier=eff_supplier,
    )

  def _post_chat_once(
      self,
      url: str,
      payload: dict[str, object],
      bearer_token: str,
      project_id: str,
      timeout_sec: float,
  ) -> dict[str, object] | list[object]:
    """Executes one HTTPS POST request to Conversational Analytics `:chat`."""
    # Always pass `x-goog-user-project` for proper GCP API quota attribution.
    # Never log request headers because `Authorization` holds live bearer tokens.
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {bearer_token}",
        "x-goog-user-project": project_id,
    }
    # Dispatch through injectable callback when executing hermetic unit tests.
    if self._http_post_fn is not None:
      parsed = self._http_post_fn(url, headers, payload)
      if not isinstance(parsed, (dict, list)):
        raise ConversationalAnalyticsError(
            "Conversational Analytics response must be a JSON dict or list."
        )
      return parsed

    # Serialize UTF-8 JSON body and execute TLS 1.2+ stdlib HTTPS POST.
    body_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body_bytes,
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(
        req, timeout=timeout_sec, context=self._ssl_ctx
    ) as resp:
      parsed = json.loads(resp.read().decode("utf-8"))
    if not isinstance(parsed, (dict, list)):
      raise ConversationalAnalyticsError(
          "Conversational Analytics API returned non-object/non-array JSON."
      )
    return parsed

  def _send_with_retry(
      self,
      url: str,
      payload: dict[str, object],
      project_id: str,
      timeout_sec: float,
  ) -> dict[str, object] | list[object]:
    """Dispatches a `:chat` POST with bounded exponential retry on 429/5xx."""
    # Acquire OAuth2 bearer credential once before entering the retry loop.
    try:
      bearer_token = self._auth.get_bearer_token()
    except LLMAdapterAuthError as err:
      raise ConversationalAnalyticsError(
          "Conversational Analytics OAuth2 authentication failed."
      ) from err

    refreshed_on_401 = False
    last_err: Exception | None = None
    # Retry transient 429/5xx bursts, socket errors, or one stale-token 401.
    for attempt in range(self._max_retries):
      try:
        return self._post_chat_once(
            url, payload, bearer_token, project_id, timeout_sec
        )
      except urllib.error.HTTPError as err:
        last_err = err
        # Refresh expired bearer token once on HTTP 401 before retrying.
        if err.code == 401 and not refreshed_on_401 and attempt + 1 < self._max_retries:
          refreshed_on_401 = True
          self._auth.invalidate_token()
          try:
            bearer_token = self._auth.get_bearer_token()
          except LLMAdapterAuthError as auth_err:
            raise ConversationalAnalyticsError(
                "Conversational Analytics OAuth2 token refresh failed."
            ) from auth_err
          continue
        # Fail immediately on non-retryable 4xx client errors (400/403/404).
        if err.code not in _RETRYABLE_HTTP_CODES or attempt + 1 >= self._max_retries:
          _LOGGER.warning(
              "Conversational Analytics :chat failed with HTTP %d.", err.code
          )
          raise ConversationalAnalyticsError(
              f"Conversational Analytics :chat failed (HTTP {err.code})."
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
        # Exhausted retry budget on persistent network or stream decode errors.
        if attempt + 1 >= self._max_retries:
          _LOGGER.warning("Conversational Analytics :chat transport failed.")
          raise ConversationalAnalyticsError(
              "Conversational Analytics :chat transport failed."
          ) from err

      # Apply bounded exponential backoff with OS CSPRNG jitter.
      jitter_sec = secrets.randbelow(250) / 1000.0
      self._sleep_fn((2.0**attempt) + jitter_sec)

    raise ConversationalAnalyticsError(
        "Conversational Analytics :chat exhausted retries."
    ) from last_err

  def chat(
      self,
      question: str,
      config_override: ConversationalAnalyticsConfig | None = None,
  ) -> ConversationalAnalyticsResponse:
    """Sends one question to Conversational Analytics `:chat` and parses SQL.

    Args:
      question: Natural language analytical question to synthesize.
      config_override: Optional per-call `ConversationalAnalyticsConfig` override.

    Returns:
      ConversationalAnalyticsResponse with extracted GoogleSQL and true
      `uncached_latency_ms` measured via `time.perf_counter_ns()`.

    Raises:
      ConversationalAnalyticsError: On invalid config, HTTP error, or malformed
        API response.
    """
    # Resolve active arm configuration and validate timeout on override configs.
    active_cfg = config_override if config_override is not None else self.config
    if isinstance(active_cfg.timeout_sec, bool) or active_cfg.timeout_sec <= 0.0:
      raise ConversationalAnalyticsError("timeout_sec must be strictly positive.")
    norm_mode = normalize_ca_mode(active_cfg.mode)
    target_url = build_ca_chat_url(active_cfg.project_id, active_cfg.location)
    payload = build_ca_chat_payload(question, active_cfg)

    # Measure full uncached end-to-end latency including transient retries.
    start_ns = time.perf_counter_ns()
    raw_resp = self._send_with_retry(
        url=target_url,
        payload=payload,
        project_id=validate_gcp_project_id(active_cfg.project_id),
        timeout_sec=active_cfg.timeout_sec,
    )
    elapsed_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 3)

    # Extract GoogleSQL, natural response, token counts, and trace steps.
    parsed = extract_ca_response(
        raw_resp,
        mode=norm_mode,
        uncached_latency_ms=elapsed_ms,
    )
    # Log concise latency telemetry without leaking prompt/data contents.
    _LOGGER.debug(
        "CA API (%s) completed in %.2f ms (sql_len=%d).",
        norm_mode,
        elapsed_ms,
        len(parsed.generated_sql),
    )
    return parsed

  def chat_batch(
      self,
      questions: Sequence[str],
      max_concurrency: int = 8,
  ) -> tuple[ConversationalAnalyticsResponse, ...]:
    """Executes a batch of questions concurrently via `ThreadPoolExecutor.map`.

    Args:
      questions: Sequence of natural language analytical questions.
      max_concurrency: Maximum concurrent HTTPS `:chat` requests.

    Returns:
      Tuple of ConversationalAnalyticsResponse aligned 1-to-1 with `questions`.
    """
    # Short-circuit empty batches cleanly without acquiring credentials.
    if not questions:
      return ()
    # Warm OAuth token once before fanning out across concurrent workers.
    try:
      self._auth.get_bearer_token()
    except LLMAdapterAuthError as err:
      raise ConversationalAnalyticsError(
          "Conversational Analytics OAuth2 authentication failed."
      ) from err
    # Cap pool concurrency to prevent API quota storms during batch benchmarks.
    workers = max(1, min(max_concurrency, len(questions), 16))
    with ThreadPoolExecutor(max_workers=workers) as pool:
      results = list(pool.map(self.chat, questions))
    return tuple(results)


def _hermetic_ca_stub_token() -> tuple[str, float]:
  """Supplies a non-sensitive in-memory stub token for hermetic injected tests."""
  # Static synthetic placeholder avoids disk ADC probes during offline tests.
  return ("hermetic-ca-test-token", 3600.0)
