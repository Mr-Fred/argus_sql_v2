"""Loopback-enforced batch LLM adapter for local GPU servers (vLLM, Ollama, llama.cpp).

Provides a zero-cloud-spend `BatchLLMPort` adapter targeting local OpenAI-
compatible inference servers running on workstation or Google Colab GPUs.
Enforces strict loopback-only host validation (`127.0.0.1`, `localhost`, `::1`),
concurrent GPU continuous batching via `ThreadPoolExecutor`, SHA-256 prompt
deduplication with uncached latency preservation, `/v1/models` health probing,
bounded retry backoff, and open-weight reasoning-model (`<think>`) handling.
"""

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import dataclasses
import hashlib
import http.client
import json
import logging
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from argus_sql.adapters.exceptions import LLMAdapterAuthError
from argus_sql.adapters.exceptions import LLMAdapterTransportError
from argus_sql.adapters.llm_batch_client import extract_sql_from_completion
from argus_sql.adapters.types import LLMCompletionRequest
from argus_sql.adapters.types import LLMCompletionResponse

# Module-level logger using lazy %-formatting per Google Python Style Guide.
_LOGGER = logging.getLogger(__name__)

# Strict loopback host allow-list proving zero accidental remote cloud billing.
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

# Transient HTTP status codes safe to retry against overloaded local GPU queues.
_RETRYABLE_HTTP_CODES: frozenset[int] = frozenset({429, 502, 503, 504})

# Type aliases for injectable HTTP transport callables supporting hermetic tests.
_HttpPostFn = Callable[[str, Mapping[str, str], Mapping[str, object], float], dict[str, object]]
_HttpGetFn = Callable[[str, Mapping[str, str], float], dict[str, object]]


@dataclasses.dataclass(frozen=True)
class LocalBackendPreset:
  """Default connection and batching settings for a local GPU serving runtime.

  Attributes:
    backend_name: Canonical runtime slug (`'vllm'`, `'ollama'`, `'llamacpp'`).
    chat_url: Default loopback OpenAI-compatible `/v1/chat/completions` URL.
    default_model: Default open-weight SQL-strong model slug for this backend.
    default_concurrency: Safe parallel request budget tuned to backend batching.
    default_timeout_sec: Default per-request read timeout in seconds.
    startup_hint: Actionable command hint emitted when server health fails.
  """

  # Immutable runtime preset parameters decoupling CLI defaults from adapters.
  backend_name: str
  chat_url: str
  default_model: str
  default_concurrency: int
  default_timeout_sec: float
  startup_hint: str


# Built-in Gemma 4 presets tuned for free Colab T4 (16 GiB) / L4 (24 GiB) / A100 GPUs.
LOCAL_BACKEND_PRESETS: dict[str, LocalBackendPreset] = {
    "vllm": LocalBackendPreset(
        backend_name="vllm",
        chat_url="http://127.0.0.1:8000/v1/chat/completions",
        default_model="google/gemma-4-E4B-it",
        default_concurrency=4,
        default_timeout_sec=180.0,
        startup_hint=(
            "Start vLLM locally: `vllm serve google/gemma-4-E4B-it "
            "--host 127.0.0.1 --port 8000 --reasoning-parser gemma4 --max-model-len 16384`"
        ),
    ),
    "ollama": LocalBackendPreset(
        backend_name="ollama",
        chat_url="http://127.0.0.1:11434/v1/chat/completions",
        default_model="gemma4:e4b",
        default_concurrency=2,
        default_timeout_sec=180.0,
        startup_hint=(
            "Start Ollama locally: `OLLAMA_HOST=127.0.0.1:11434 "
            "OLLAMA_CONTEXT_LENGTH=16384 ollama serve` and `ollama pull gemma4:e4b`"
        ),
    ),
    "llamacpp": LocalBackendPreset(
        backend_name="llamacpp",
        chat_url="http://127.0.0.1:8080/v1/chat/completions",
        default_model="gemma-4-e4b-it",
        default_concurrency=2,
        default_timeout_sec=180.0,
        startup_hint=(
            "Start llama-server locally: `llama-server -m <gemma-4.gguf> "
            "--host 127.0.0.1 --port 8080 -ngl 99 -c 16384 --parallel 2`"
        ),
    ),
}


def resolve_local_backend_preset(backend: str = "vllm") -> LocalBackendPreset:
  """Resolves a canonical local inference backend preset by name.

  Args:
    backend: Runtime identifier (`'vllm'`, `'ollama'`, or `'llamacpp'`).

  Returns:
    Matching immutable `LocalBackendPreset`.

  Raises:
    LLMAdapterAuthError: If `backend` is not a supported local runtime slug.
  """
  # Normalize caller slug and reject unrecognized backend names fail-closed.
  norm = backend.strip().lower()
  # Accept dotted or hyphenated `llama.cpp` spellings cleanly.
  if norm in {"llama.cpp", "llama-cpp", "llama_cpp"}:
    norm = "llamacpp"
  if norm not in LOCAL_BACKEND_PRESETS:
    supported = ", ".join(sorted(LOCAL_BACKEND_PRESETS))
    raise LLMAdapterAuthError(
        f"Unsupported local backend '{backend}'. Choose from: {supported}."
    )
  return LOCAL_BACKEND_PRESETS[norm]


def validate_local_loopback_url(endpoint_url: str) -> str:
  """Validates that `endpoint_url` targets strictly a local loopback host.

  Blocks every remote hostname, cloud API domain, wildcard `0.0.0.0`, and
  non-HTTP(S) scheme so `--provider local` carries a formal zero-cloud-spend
  guarantee even if cloud credentials remain set in the environment.

  Args:
    endpoint_url: Candidate local OpenAI-compatible chat completions URL.

  Returns:
    Validated endpoint URL string.

  Raises:
    LLMAdapterAuthError: If the URL targets any non-loopback host or bad scheme.
  """
  # Trim surrounding whitespace before parsing scheme and hostname components.
  cleaned = endpoint_url.strip()
  parsed = urllib.parse.urlparse(cleaned)
  host = (parsed.hostname or "").lower()
  # Permit only HTTP/HTTPS schemes to prevent file:// or custom-scheme SSRF.
  if parsed.scheme not in {"http", "https"}:
    raise LLMAdapterAuthError(
        "Local LLM endpoint must use 'http://' or 'https://' loopback URL."
    )
  # Fail closed on any remote host or wildcard bind address (`0.0.0.0`).
  if host not in _LOOPBACK_HOSTS:
    raise LLMAdapterAuthError(
        f"Local LLM provider strictly forbids non-loopback host '{host or '<empty>'}' "
        "to guarantee zero cloud API spend. Use 127.0.0.1, localhost, or [::1]."
    )
  return cleaned


def derive_local_models_url(chat_endpoint_url: str) -> str:
  """Derives the sibling `/v1/models` health/discovery URL from a chat URL.

  Args:
    chat_endpoint_url: Validated loopback `/v1/chat/completions` URL.

  Returns:
    Validated loopback `/v1/models` URL on the same host and port.

  Raises:
    LLMAdapterAuthError: If `chat_endpoint_url` is not a valid loopback URL.
  """
  # Re-validate loopback boundary before synthesizing sibling discovery path.
  validated = validate_local_loopback_url(chat_endpoint_url)
  parsed = urllib.parse.urlparse(validated)
  path = parsed.path.rstrip("/")
  # Replace trailing `/chat/completions` cleanly while preserving any prefix.
  if path.endswith("/chat/completions"):
    models_path = path[: -len("/chat/completions")] + "/models"
  elif path.endswith("/v1"):
    models_path = path + "/models"
  else:
    models_path = "/v1/models"
  # Strip query parameters and fragments when targeting `/v1/models`.
  return urllib.parse.urlunparse(parsed._replace(path=models_path, query="", fragment=""))


def _default_http_json_get(
    url: str,
    headers: Mapping[str, str],
    timeout_sec: float,
) -> dict[str, object]:
  """Executes a stdlib loopback HTTP(S) GET request returning parsed JSON."""
  # Construct GET request strictly from stdlib urllib (zero third-party SDKs).
  req = urllib.request.Request(url, headers=dict(headers), method="GET")
  # Enforce TLS 1.2+ whenever a local HTTPS proxy is configured.
  ssl_ctx: ssl.SSLContext | None = None
  if url.startswith("https://"):
    ssl_ctx = ssl.create_default_context()
    ssl_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
  # Decode UTF-8 response body and assert a top-level JSON mapping contract.
  with urllib.request.urlopen(req, timeout=timeout_sec, context=ssl_ctx) as resp:
    raw = json.loads(resp.read().decode("utf-8"))
  if not isinstance(raw, dict):
    raise LLMAdapterTransportError("Local server GET response must be a JSON object.")
  return raw


def _default_http_json_post(
    url: str,
    headers: Mapping[str, str],
    payload: Mapping[str, object],
    timeout_sec: float,
) -> dict[str, object]:
  """Executes a stdlib loopback HTTP(S) POST request returning parsed JSON."""
  # Serialize JSON completion payload deterministically as UTF-8 bytes.
  body_bytes = json.dumps(payload).encode("utf-8")
  req = urllib.request.Request(
      url,
      data=body_bytes,
      headers=dict(headers),
      method="POST",
  )
  # Enforce TLS 1.2+ whenever a local HTTPS endpoint is configured.
  ssl_ctx: ssl.SSLContext | None = None
  if url.startswith("https://"):
    ssl_ctx = ssl.create_default_context()
    ssl_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
  # Execute single request inside bounded socket timeout and parse JSON response.
  with urllib.request.urlopen(req, timeout=timeout_sec, context=ssl_ctx) as resp:
    raw = json.loads(resp.read().decode("utf-8"))
  if not isinstance(raw, dict):
    raise LLMAdapterTransportError("Local server POST response must be a JSON object.")
  return raw


def discover_local_models(
    chat_endpoint_url: str,
    timeout_sec: float = 5.0,
    http_get_fn: _HttpGetFn | None = None,
    backend_hint: str = "vllm",
) -> tuple[str, ...]:
  """Queries the local server's `/v1/models` endpoint to list loaded models.

  Args:
    chat_endpoint_url: Validated loopback `/v1/chat/completions` URL.
    timeout_sec: Short health-probe socket timeout in seconds.
    http_get_fn: Optional injectable GET function for hermetic unit tests.
    backend_hint: Backend preset slug used to format actionable error hints.

  Returns:
    Tuple of loaded model identifier strings reported by the local server.

  Raises:
    LLMAdapterAuthError: If `chat_endpoint_url` is not a loopback address.
    LLMAdapterTransportError: If the local server is unreachable or malformed.
  """
  # Derive loopback `/v1/models` URL and resolve backend-specific recovery hint.
  models_url = derive_local_models_url(chat_endpoint_url)
  getter = http_get_fn or _default_http_json_get
  preset = resolve_local_backend_preset(backend_hint)
  try:
    # Probe model registry with a short timeout so offline servers fail fast.
    body = getter(models_url, {"Accept": "application/json"}, timeout_sec)
  except (
      urllib.error.URLError,
      http.client.HTTPException,
      TimeoutError,
      OSError,
      json.JSONDecodeError,
  ) as err:
    # Surface an actionable startup command so Colab/local setup fails clearly.
    _LOGGER.warning("Local LLM health probe failed at %s.", models_url)
    raise LLMAdapterTransportError(
        f"Local {preset.backend_name} server unreachable at '{models_url}'. "
        f"{preset.startup_hint}"
    ) from err

  # Parse standard OpenAI `{"data": [{"id": "..."}]}` model listing payload.
  raw_data = body.get("data", [])
  if not isinstance(raw_data, list):
    raise LLMAdapterTransportError("Malformed `/v1/models` JSON payload from local server.")
  # Filter empty IDs while preserving the server's reported model ordering.
  model_ids = tuple(
      str(item["id"]).strip()
      for item in raw_data
      if isinstance(item, Mapping) and str(item.get("id", "")).strip()
  )
  return model_ids


class LocalGPUOpenAIBatchClient:
  """Zero-cloud-spend batch LLM adapter for local GPU OpenAI-compatible servers.

  Supports vLLM, Ollama, and `llama-server` (`llama.cpp`) over loopback HTTP(S),
  saturating GPU continuous batching via `ThreadPoolExecutor.map` while tracking
  SHA-256 prompt cache deduplication and true standalone uncached latency.

  Attributes:
    provider_name: Fixed provider tag `'local'` recorded in checkpoints/bundles.
    backend_name: Selected local runtime (`'vllm'`, `'ollama'`, or `'llamacpp'`).
    endpoint_url: Validated loopback `/v1/chat/completions` URL.
    model_name: Target local open-weight model identifier.
    max_concurrency: Bounded parallel worker pool size for batch dispatch.
  """

  def __init__(
      self,
      model_name: str = "auto",
      backend: str = "vllm",
      endpoint_url: str | None = None,
      max_concurrency: int | None = None,
      timeout_sec: float | None = None,
      max_retries: int = 3,
      enable_thinking_control: bool = False,
      max_output_tokens_floor: int = 1024,
      probe_on_init: bool = False,
      http_post_fn: _HttpPostFn | None = None,
      http_get_fn: _HttpGetFn | None = None,
      sleep_fn: Callable[[float], None] = time.sleep,
  ) -> None:
    """Initializes the loopback GPU batch client and validates zero-spend safety.

    Args:
      model_name: Loaded model slug, or `'auto'` to discover via `/v1/models`
        (falling back to the backend preset default if probing is disabled).
      backend: Local runtime preset (`'vllm'`, `'ollama'`, or `'llamacpp'`).
      endpoint_url: Optional explicit loopback `/v1/chat/completions` URL.
      max_concurrency: Optional parallel HTTP worker cap (defaults per backend).
      timeout_sec: Optional per-request socket timeout in seconds (`180.0` def).
      max_retries: Maximum retry attempts on transient 429/502/503/504 errors.
      enable_thinking_control: When True, forwards vLLM `chat_template_kwargs`
        `{"enable_thinking": budget > 0}` for thinking-capable open models.
      max_output_tokens_floor: Minimum `max_tokens` sent so reasoning traces and
        complex SQL queries are not prematurely truncated on local servers.
      probe_on_init: When True (or when `model_name == 'auto'` with a live
        server), probes `/v1/models` to verify health and auto-detect model ID.
      http_post_fn: Optional injectable POST handler for hermetic testing.
      http_get_fn: Optional injectable GET handler for hermetic testing.
      sleep_fn: Optional injectable sleep function for deterministic backoff tests.

    Raises:
      LLMAdapterAuthError: If `backend` is invalid or `endpoint_url` is remote.
      LLMAdapterTransportError: If `probe_on_init=True` and server is offline.
    """
    # Resolve preset defaults and clamp concurrency/timeouts to safe bounds.
    preset = resolve_local_backend_preset(backend)
    self.provider_name = "local"
    self.backend_name = preset.backend_name
    # Enforce loopback-only URL before storing or issuing any HTTP call.
    self.endpoint_url = validate_local_loopback_url(endpoint_url or preset.chat_url)
    eff_conc = preset.default_concurrency if max_concurrency is None else max_concurrency
    self.max_concurrency = max(1, min(int(eff_conc), 32))
    # Honor long default socket timeout (`180s`) for Colab T4/L4 GPU batches.
    self._timeout_sec = (
        preset.default_timeout_sec if timeout_sec is None else max(5.0, float(timeout_sec))
    )
    self._max_retries = max(1, int(max_retries))
    self._enable_thinking_control = bool(enable_thinking_control)
    self._max_output_tokens_floor = max(256, int(max_output_tokens_floor))
    # Bind injectable transport/sleep hooks so unit tests run hermetically.
    self._http_post_fn = http_post_fn or _default_http_json_post
    self._http_get_fn = http_get_fn or _default_http_json_get
    self._sleep_fn = sleep_fn

    # Resolve model slug: auto-discover from `/v1/models` when requested.
    cleaned_model = model_name.strip()
    if not cleaned_model or cleaned_model.lower() == "auto":
      self.model_name = self._resolve_auto_model(preset, strict=probe_on_init)
    else:
      self.model_name = cleaned_model
      # Fail fast on startup when caller requests eager server health probing.
      if probe_on_init:
        self.check_health()

    # Thread-safe SHA-256 prompt cache storing `(raw, p_tok, c_tok, call_ms)`.
    self._cache: dict[str, tuple[str, int, int, float]] = {}
    self._cache_lock = threading.Lock()
    # Semaphore caps in-flight requests to avoid saturating GPU KV-cache memory.
    self._inflight_sem = threading.Semaphore(self.max_concurrency)
    _LOGGER.info(
        "Initialized LocalGPUOpenAIBatchClient (backend=%s, model=%s, concurrency=%d).",
        self.backend_name,
        self.model_name,
        self.max_concurrency,
    )

  def _resolve_auto_model(
      self,
      preset: LocalBackendPreset,
      strict: bool,
  ) -> str:
    """Auto-discovers the active model from `/v1/models` or falls back to preset."""
    try:
      # Prefer the exact model slug currently loaded in local GPU VRAM.
      discovered = discover_local_models(
          self.endpoint_url,
          http_get_fn=self._http_get_fn,
          backend_hint=preset.backend_name,
      )
      if discovered:
        _LOGGER.info("Auto-discovered local GPU model: %s.", discovered[0])
        return discovered[0]
    except LLMAdapterTransportError:
      # Re-raise only when strict startup probing was explicitly requested.
      if strict:
        raise
      _LOGGER.info(
          "Local server not reachable during lazy init; defaulting model to %s.",
          preset.default_model,
      )
    return preset.default_model

  def check_health(self) -> tuple[str, ...]:
    """Verifies local GPU server reachability and returns loaded model IDs.

    Returns:
      Tuple of model identifiers exposed by the loopback `/v1/models` endpoint.

    Raises:
      LLMAdapterTransportError: If the local inference server is unreachable.
    """
    # Delegate directly to `/v1/models` discovery using configured transport.
    return discover_local_models(
        self.endpoint_url,
        http_get_fn=self._http_get_fn,
        backend_hint=self.backend_name,
    )

  def _cache_key(self, req: LLMCompletionRequest) -> str:
    """Computes SHA-256 digest over model, decode params, thinking mode, and prompt."""
    # Include thinking_budget in digest so T=0 and T=2048 runs never collide.
    think_key = "default" if req.thinking_budget is None else str(req.thinking_budget)
    raw = (
        f"local|{self.backend_name}|{self.model_name}|"
        f"{req.temperature:.3f}|{req.max_tokens}|{think_key}|"
        f"{req.system_prompt}|{req.user_prompt}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

  def build_chat_payload(self, req: LLMCompletionRequest) -> dict[str, object]:
    """Builds the OpenAI-compatible JSON request payload for one local prompt.

    Args:
      req: Immutable `LLMCompletionRequest` to serialize.

    Returns:
      JSON-serializable dictionary targeting `/v1/chat/completions`.
    """
    # Expand token floor when thinking mode is active so Gemma 4 reasoning
    # traces never exhaust max_tokens before emitting the final SQL query.
    think_active = bool(
        self._enable_thinking_control
        and req.thinking_budget is not None
        and req.thinking_budget > 0
    )
    min_tokens = max(self._max_output_tokens_floor, 4096) if think_active else self._max_output_tokens_floor
    eff_max_tokens = max(req.max_tokens, min_tokens)
    payload: dict[str, object] = {
        "model": self.model_name,
        "temperature": req.temperature,
        "max_tokens": eff_max_tokens,
        "messages": [
            {"role": "system", "content": req.system_prompt},
            {"role": "user", "content": req.user_prompt},
        ],
    }
    # Forward per-request thinking toggle (`chat_template_kwargs` on vLLM,
    # `think` on Ollama) to cleanly isolate T=0 vs T=2048 arms on Gemma 4.
    if self._enable_thinking_control and req.thinking_budget is not None:
      enable_think = req.thinking_budget > 0
      if self.backend_name == "ollama":
        payload["think"] = enable_think
      else:
        payload["chat_template_kwargs"] = {"enable_thinking": enable_think}
    return payload

  def _send_single_http_request(
      self,
      req: LLMCompletionRequest,
  ) -> tuple[str, int, int, float]:
    """Executes one loopback POST request with bounded retry backoff."""
    # Serialize payload once and reuse across any transient retry attempts.
    payload = self.build_chat_payload(req)
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    call_start_ns = time.perf_counter_ns()
    last_err: Exception | None = None

    # Retry transient local queue/overload errors with capped exponential sleep.
    for attempt in range(self._max_retries):
      try:
        # Bound concurrent sockets so single-GPU VRAM queues stay stable.
        with self._inflight_sem:
          body = self._http_post_fn(
              self.endpoint_url, headers, payload, self._timeout_sec
          )
        break
      except urllib.error.HTTPError as err:
        last_err = err
        # Back off only on retryable overload codes; fail fast on 400/404.
        if err.code in _RETRYABLE_HTTP_CODES and attempt + 1 < self._max_retries:
          delay = min(8.0, 0.5 * (2**attempt))
          _LOGGER.warning(
              "Local LLM HTTP %d on %s (attempt %d/%d); retrying in %.1fs.",
              err.code,
              req.request_id,
              attempt + 1,
              self._max_retries,
              delay,
          )
          self._sleep_fn(delay)
          continue
        # Read a short sanitized error body excerpt so HTTP 400 causes are visible.
        detail_snippet = ""
        try:
          raw_err = err.read()
          if raw_err:
            detail_snippet = raw_err.decode("utf-8", errors="replace").strip()[:240]
        except OSError:
          detail_snippet = ""
        suffix = f" ({detail_snippet})" if detail_snippet else ""
        raise LLMAdapterTransportError(
            f"Local LLM HTTP {err.code} on request '{req.request_id}'{suffix}."
        ) from err
      except (
          urllib.error.URLError,
          http.client.HTTPException,
          TimeoutError,
          OSError,
          json.JSONDecodeError,
      ) as err:
        last_err = err
        # Retry transient socket resets when local GPU servers warm up.
        if attempt + 1 < self._max_retries:
          delay = min(8.0, 0.5 * (2**attempt))
          _LOGGER.warning(
              "Local LLM transport failure on %s (attempt %d/%d); retrying.",
              req.request_id,
              attempt + 1,
              self._max_retries,
          )
          self._sleep_fn(delay)
          continue
        raise LLMAdapterTransportError(
            f"Local LLM request '{req.request_id}' failed at '{self.endpoint_url}'."
        ) from err
    else:
      raise LLMAdapterTransportError(
          f"Local LLM request '{req.request_id}' exhausted retries."
      ) from last_err

    # Extract final assistant message text and token usage metadata.
    try:
      choices = body["choices"]
      assert isinstance(choices, list) and choices
      first_choice = choices[0]
      assert isinstance(first_choice, Mapping)
      message = first_choice["message"]
      assert isinstance(message, Mapping)
      # Prefer primary `content`; fall back to vLLM `reasoning` / `reasoning_content`
      # only if the assistant content field is empty.
      raw_content = message.get("content")
      raw_out = str(raw_content) if raw_content is not None else ""
      if not raw_out.strip():
        fallback_reason = message.get("reasoning") or message.get("reasoning_content")
        if fallback_reason:
          raw_out = str(fallback_reason)
      # Fall back to ~4 chars/token heuristic when a local server omits `usage`.
      usage = body.get("usage", {})
      usage_map = usage if isinstance(usage, Mapping) else {}
      p_tok = int(usage_map.get("prompt_tokens", len(req.user_prompt) // 4))
      c_tok = int(usage_map.get("completion_tokens", max(1, len(raw_out) // 4)))
    except (AssertionError, KeyError, IndexError, TypeError, ValueError) as err:
      raise LLMAdapterTransportError(
          "Malformed completion JSON schema returned by local LLM server."
      ) from err

    # Preserve exact uncached local GPU latency for standalone benchmarking.
    call_ms = round((time.perf_counter_ns() - call_start_ns) / 1_000_000.0, 3)
    return (raw_out, p_tok, c_tok, call_ms)

  def batch_complete(
      self,
      requests: Sequence[LLMCompletionRequest],
  ) -> tuple[LLMCompletionResponse, ...]:
    """Executes `requests` concurrently as a deduplicated GPU batch.

    Args:
      requests: Sequence of `LLMCompletionRequest` items to complete.

    Returns:
      Tuple of `LLMCompletionResponse` items aligned 1-to-1 with `requests`.
    """
    # Short-circuit empty batches cleanly without spawning worker threads.
    if not requests:
      return ()

    # Deduplicate identical prompts in-memory so shared strategies bill 0ms extra.
    pending_by_hash: dict[str, LLMCompletionRequest] = {}
    req_hashes: list[str] = []
    cached_hits: set[str] = set()

    with self._cache_lock:
      for req in requests:
        digest = self._cache_key(req)
        req_hashes.append(digest)
        # Separate already-cached requests from unique prompts needing GPU work.
        if digest in self._cache:
          cached_hits.add(digest)
        elif digest not in pending_by_hash:
          pending_by_hash[digest] = req

    # Dispatch unique prompts concurrently so vLLM/Ollama batch them on GPU.
    if pending_by_hash:
      unique_hashes = list(pending_by_hash.keys())
      unique_reqs = [pending_by_hash[h] for h in unique_hashes]
      workers = min(self.max_concurrency, len(unique_reqs))
      with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(self._send_single_http_request, unique_reqs))
      # Commit newly computed completions into the shared cache under lock.
      with self._cache_lock:
        for digest, quad in zip(unique_hashes, results, strict=True):
          self._cache[digest] = quad

    # Reconstruct ordered responses with faithful uncached latency telemetry.
    responses: list[LLMCompletionResponse] = []
    with self._cache_lock:
      for req, digest in zip(requests, req_hashes, strict=True):
        raw_text, p_tok, c_tok, call_ms = self._cache[digest]
        is_hit = digest in cached_hits
        # Zero billed tokens on hits while retaining standalone cached counts.
        responses.append(
            LLMCompletionResponse(
                request_id=req.request_id,
                sql_text=extract_sql_from_completion(raw_text),
                raw_text=raw_text,
                prompt_tokens=0 if is_hit else p_tok,
                completion_tokens=0 if is_hit else c_tok,
                from_cache=is_hit,
                cached_prompt_tokens=p_tok if is_hit else 0,
                cached_completion_tokens=c_tok if is_hit else 0,
                uncached_latency_ms=call_ms,
            )
        )
    return tuple(responses)
