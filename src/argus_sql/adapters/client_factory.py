"""Provider-routing factory and safe `.env` reader for live batch LLM clients.

Resolves non-secret runtime environment defaults (such as `GOOGLE_CLOUD_PROJECT`,
`GOOGLE_CLOUD_LOCATION`, `GOOGLE_GENAI_USE_ENTERPRISE`, and
`ARGUS_THINKING_BUDGET`) and constructs the appropriate `BatchLLMPort` adapter
(`VertexGeminiBatchClient` or `OpenAICompatibleBatchClient`).
"""

from collections.abc import Mapping
import logging
import os
import pathlib

from argus_sql.adapters.exceptions import LLMAdapterAuthError
from argus_sql.adapters.llm_batch_client import OpenAICompatibleBatchClient
from argus_sql.adapters.local_llm_client import LocalGPUOpenAIBatchClient
from argus_sql.adapters.types import BatchLLMPort
from argus_sql.adapters.vertex_gemini_client import VertexGeminiBatchClient
from argus_sql.adapters.vertex_gemini_client import parse_thinking_budget

# Module-level logger following Google Python Style Guide lazy-% conventions.
_LOGGER = logging.getLogger(__name__)

# Maximum `.env` byte size parsed to prevent accidental large-file ingestion.
_MAX_DOTENV_BYTES = 65536

# Truthy string literals recognized for boolean feature flags in `.env` / env.
_TRUTHY_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})


def load_dotenv_defaults(
    dotenv_path: pathlib.Path | None = None,
) -> dict[str, str]:
  """Reads key-value defaults from a local `.env` merged under `os.environ`.

  Process environment variables always override `.env` entries so explicit CLI
  exports take precedence without mutating global `os.environ` state.

  Args:
    dotenv_path: Optional `.env` path; defaults to `./.env` in working dir.

  Returns:
    Merged string mapping of `.env` defaults overlaid with `os.environ`.
  """
  merged: dict[str, str] = {}
  target = dotenv_path if dotenv_path is not None else pathlib.Path(".env")

  # Refuse symlinks or oversized files to maintain strict local file safety.
  if (
      not target.is_symlink()
      and target.is_file()
      and target.stat().st_size <= _MAX_DOTENV_BYTES
  ):
    # Use `utf-8-sig` so Windows Notepad / PowerShell 5.1 UTF-8 BOMs strip cleanly.
    try:
      raw_text = target.read_text(encoding="utf-8-sig")
    except OSError:
      raw_text = ""
    for raw_line in raw_text.splitlines():
      line = raw_line.strip()
      # Skip blank lines and '#' comment annotations.
      if not line or line.startswith("#") or "=" not in line:
        continue
      if line.startswith("export "):
        line = line[len("export ") :].strip()
      key, val = line.split("=", 1)
      clean_key = key.strip()
      clean_val = val.strip().strip("'\"")
      if clean_key:
        merged[clean_key] = clean_val

  # Overlay live process environment variables on top of `.env` defaults.
  for env_k, env_v in os.environ.items():
    merged[env_k] = env_v
  return merged


# Template placeholder project IDs treated as unset in `.env` files.
_PLACEHOLDER_PROJECTS: frozenset[str] = frozenset({
    "your-personal-gcp-project-id",
    "your-gcp-project-id",
    "<your-gcp-project-id>",
})

# Default public OpenAI chat completions HTTPS endpoint.
_DEFAULT_OPENAI_ENDPOINT = "https://api.openai.com/v1/chat/completions"


def _resolve_provider_and_credentials(
    provider: str,
    gcp_project: str | None,
    cfg: Mapping[str, str],
) -> tuple[str, str, str]:
  """Resolves canonical provider (`'local'`, `'vertex'`, or `'openai'`)."""
  # Normalize provider flag and reject unknown backend strings early.
  norm_provider = provider.strip().lower()
  if norm_provider not in {"auto", "openai", "vertex", "local"}:
    raise LLMAdapterAuthError(f"Unsupported LLM provider '{provider}'.")

  # Allow `.env` `ARGUS_LLM_PROVIDER=local` to lock `--provider auto` to zero-spend.
  env_provider = cfg.get("ARGUS_LLM_PROVIDER", "").strip().lower()
  if norm_provider == "auto" and env_provider == "local":
    return ("local", "", "")
  if norm_provider == "local":
    # Never resolve cloud credentials when explicit zero-spend local mode is active.
    return ("local", "", "")

  # Ignore unedited `.env` template placeholders when resolving GCP project ID.
  explicit_proj = (gcp_project or "").strip()
  valid_explicit_proj = (
      "" if explicit_proj.lower() in _PLACEHOLDER_PROJECTS else explicit_proj
  )
  raw_project = (valid_explicit_proj or cfg.get("GOOGLE_CLOUD_PROJECT", "")).strip()
  resolved_project = (
      "" if raw_project.lower() in _PLACEHOLDER_PROJECTS else raw_project
  )
  enterprise_on = (
      cfg.get("GOOGLE_GENAI_USE_ENTERPRISE", "").strip().lower() in _TRUTHY_VALUES
      or cfg.get("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower() in _TRUTHY_VALUES
  )
  resolved_api_key = (
      cfg.get("ARGUS_LLM_API_KEY", "").strip()
      or cfg.get("OPENAI_API_KEY", "").strip()
  )
  if norm_provider == "auto":
    # Prefer OpenAI when an API key is supplied without Vertex Enterprise/project.
    use_vertex = bool(
        valid_explicit_proj
        or (enterprise_on and resolved_project)
        or (resolved_project and not resolved_api_key)
        or (enterprise_on and not resolved_api_key)
    )
    norm_provider = "vertex" if use_vertex else "openai"
  return (norm_provider, resolved_project, resolved_api_key)


def _parse_optional_positive_int(raw: str | None, env_name: str) -> int | None:
  """Parses an optional positive integer setting from environment or `.env`."""
  if raw is None or not raw.strip():
    return None
  try:
    val = int(raw.strip())
  except ValueError as err:
    raise LLMAdapterAuthError(f"Invalid integer for '{env_name}': '{raw}'.") from err
  if val <= 0:
    raise LLMAdapterAuthError(f"'{env_name}' must be > 0 (got {val}).")
  return val


def _parse_optional_positive_float(raw: str | None, env_name: str) -> float | None:
  """Parses an optional positive float setting from environment or `.env`."""
  if raw is None or not raw.strip():
    return None
  try:
    val = float(raw.strip())
  except ValueError as err:
    raise LLMAdapterAuthError(f"Invalid float for '{env_name}': '{raw}'.") from err
  if val <= 0.0:
    raise LLMAdapterAuthError(f"'{env_name}' must be > 0 (got {val}).")
  return val


def _resolve_validated_thinking_budget(
    thinking_budget: int | None,
    cfg: Mapping[str, str],
) -> int:
  """Validates explicit `thinking_budget` or `ARGUS_THINKING_BUDGET` eagerly."""
  # Prefer explicit caller argument; otherwise inspect `.env` / `os.environ`.
  # Validating before provider routing ensures `-5`, `True`, and `'abc'` fail
  # closed even when `provider='openai'` or `fallback_to_none=True`.
  raw_budget: int | str | None = (
      thinking_budget
      if thinking_budget is not None
      else cfg.get("ARGUS_THINKING_BUDGET", "").strip() or None
  )
  return parse_thinking_budget(raw_budget)


def build_live_llm_client(
    provider: str = "auto",
    model_name: str = "auto",
    endpoint_url: str | None = None,
    gcp_project: str | None = None,
    gcp_location: str | None = None,
    dotenv_path: pathlib.Path | None = None,
    thinking_budget: int | None = None,
    local_backend: str | None = None,
    local_max_concurrency: int | None = None,
    local_timeout_sec: float | None = None,
    local_thinking_control: bool | None = None,
    probe_local_server: bool = False,
) -> BatchLLMPort:
  """Constructs a `BatchLLMPort` client for local GPU, OpenAI, or Vertex Gemini.

  Args:
    provider: `'auto'`, `'local'`, `'vertex'`, or `'openai'`.
    model_name: Model slug (`'auto'` selects `'gemini-3.7-flash'` on Vertex AI,
      auto-discovers loaded GPU model on `'local'`, or `'gpt-4o-mini'` on OpenAI).
    endpoint_url: Chat completions URL when `provider` resolves to `'openai'` or
      explicit loopback override when `provider` resolves to `'local'`.
    gcp_project: Optional GCP project override for Vertex AI / Gemini Enterprise.
    gcp_location: Optional Vertex AI location override (defaults to `'global'`).
    dotenv_path: Optional `.env` file path for non-secret local defaults.
    thinking_budget: Optional Gemini `thinkingBudget` override; falls back to
      `ARGUS_THINKING_BUDGET` in environment / `.env` (`2048` default).
    local_backend: Local GPU runtime (`'vllm'`, `'ollama'`, `'llamacpp'`) when
      `provider` resolves to `'local'`.
    local_max_concurrency: Optional parallel HTTP worker cap for local GPU mode.
    local_timeout_sec: Optional per-request socket timeout for local GPU mode.
    local_thinking_control: Optional vLLM `chat_template_kwargs` thinking toggle.
    probe_local_server: When True, verifies `/v1/models` reachability on init.

  Returns:
    Configured `BatchLLMPort` instance ready for concurrent batch execution.

  Raises:
    LLMAdapterAuthError: If `provider` or `thinking_budget` is invalid, or if
      required credentials/settings are absent or non-loopback in local mode.
  """
  cfg = load_dotenv_defaults(dotenv_path)
  # Validate `thinking_budget` / `ARGUS_THINKING_BUDGET` eagerly before
  # provider resolution so invalid budgets fail closed on every backend.
  resolved_budget = _resolve_validated_thinking_budget(thinking_budget, cfg)
  norm_provider, resolved_project, resolved_api_key = (
      _resolve_provider_and_credentials(provider, gcp_project, cfg)
  )

  # Handle zero-cloud-spend local GPU serving (vLLM, Ollama, llama.cpp).
  if norm_provider == "local":
    eff_backend = (
        local_backend or cfg.get("ARGUS_LOCAL_BACKEND", "") or "vllm"
    ).strip()
    # Honor any explicit caller endpoint (including rejecting remote URLs),
    # else fall back to `ARGUS_LOCAL_ENDPOINT_URL` or the backend preset URL.
    eff_local_url = (
        endpoint_url
        if endpoint_url is not None
        else (cfg.get("ARGUS_LOCAL_ENDPOINT_URL", "").strip() or None)
    )
    # Honor explicit CLI slug, then `ARGUS_LOCAL_MODEL`, else `'auto'` discovery.
    raw_local_model = model_name.strip()
    eff_local_model = (
        cfg.get("ARGUS_LOCAL_MODEL", "").strip() or "auto"
        if (not raw_local_model or raw_local_model.lower() == "auto")
        else raw_local_model
    )
    eff_conc = (
        local_max_concurrency
        if (local_max_concurrency is not None and local_max_concurrency > 0)
        else _parse_optional_positive_int(
            cfg.get("ARGUS_LOCAL_CONCURRENCY"), "ARGUS_LOCAL_CONCURRENCY"
        )
    )
    eff_timeout = (
        local_timeout_sec
        if (local_timeout_sec is not None and local_timeout_sec > 0.0)
        else _parse_optional_positive_float(
            cfg.get("ARGUS_LOCAL_TIMEOUT_SEC"), "ARGUS_LOCAL_TIMEOUT_SEC"
        )
    )
    eff_think_ctrl = (
        local_thinking_control
        if local_thinking_control is not None
        else cfg.get("ARGUS_LOCAL_THINKING_CONTROL", "").strip().lower()
        in _TRUTHY_VALUES
    )
    return LocalGPUOpenAIBatchClient(
        model_name=eff_local_model,
        backend=eff_backend,
        endpoint_url=eff_local_url,
        max_concurrency=eff_conc,
        timeout_sec=eff_timeout,
        enable_thinking_control=eff_think_ctrl,
        probe_on_init=probe_local_server,
    )

  # Resolve model slug from explicit CLI flag, `ARGUS_LLM_MODEL`, or provider default.
  raw_model = model_name.strip()
  if not raw_model or raw_model.lower() == "auto":
    env_model = cfg.get("ARGUS_LLM_MODEL", "").strip()
    # Reserve `gemini-3.7-flash` as the Vertex default for core SQL synthesis.
    default_slug = "gemini-3.7-flash" if norm_provider == "vertex" else "gpt-4o-mini"
    resolved_model = env_model or default_slug
  else:
    resolved_model = raw_model

  if norm_provider == "vertex":
    # Fail closed immediately when Vertex AI lacks an explicit billing project.
    if not resolved_project:
      raise LLMAdapterAuthError(
          "Vertex AI requires `--gcp-project` or a real `GOOGLE_CLOUD_PROJECT`."
      )
    # Default Vertex AI / Gemini Enterprise routing to the `global` endpoint.
    resolved_loc = (
        gcp_location or cfg.get("GOOGLE_CLOUD_LOCATION", "") or "global"
    ).strip()
    # Log non-secret routing metadata via lazy-% formatting.
    _LOGGER.info(
        "Initialized VertexGeminiBatchClient (location=%s, model=%s, budget=%d).",
        resolved_loc,
        resolved_model,
        resolved_budget,
    )
    return VertexGeminiBatchClient(
        project_id=resolved_project,
        model_name=resolved_model,
        location=resolved_loc,
        thinking_budget=resolved_budget,
    )

  # Allow `.env` `ARGUS_LLM_ENDPOINT_URL` to target local loopback vLLM servers.
  eff_endpoint = (
      endpoint_url
      if (endpoint_url is not None and endpoint_url != _DEFAULT_OPENAI_ENDPOINT)
      else (cfg.get("ARGUS_LLM_ENDPOINT_URL", "").strip() or _DEFAULT_OPENAI_ENDPOINT)
  )

  # Default fallback constructs the OpenAI-compatible HTTPS/loopback client.
  _LOGGER.info("Initialized OpenAICompatibleBatchClient (model=%s).", resolved_model)
  return OpenAICompatibleBatchClient(
      model_name=resolved_model,
      endpoint_url=eff_endpoint,
      api_key=resolved_api_key or None,
  )


def build_intent_llm_client(
    provider: str = "auto",
    model_name: str = "auto",
    endpoint_url: str | None = None,
    gcp_project: str | None = None,
    gcp_location: str | None = None,
    dotenv_path: pathlib.Path | None = None,
    fallback_to_none: bool = True,
    thinking_budget: int | None = None,
    local_backend: str | None = None,
    local_max_concurrency: int | None = None,
    local_timeout_sec: float | None = None,
) -> BatchLLMPort | None:
  """Constructs a lightweight `BatchLLMPort` for Stage 1 intent routing.

  In hermetic or unconfigured offline environments, returns `None` when
  `fallback_to_none=True` so Stage 1 automatically uses the deterministic FSM.

  Args:
    provider: `'auto'`, `'local'`, `'vertex'`, or `'openai'`.
    model_name: Intent model slug (`'auto'` selects `'gemini-2.5-flash'` on
      Vertex AI, auto-discovered GPU model on `'local'`, or `'gpt-4o-mini'` on
      OpenAI, overridden by `ARGUS_INTENT_LLM_MODEL`).
    endpoint_url: Chat completions URL when `provider` resolves to `'openai'` or
      loopback override when `provider` resolves to `'local'`.
    gcp_project: Optional GCP project override for Vertex AI.
    gcp_location: Optional Vertex AI location override.
    dotenv_path: Optional `.env` file path for non-secret local defaults.
    fallback_to_none: Return `None` on missing credentials instead of raising.
    thinking_budget: Optional `thinkingBudget` override passed to Vertex client.
    local_backend: Local GPU runtime (`'vllm'`, `'ollama'`, `'llamacpp'`).
    local_max_concurrency: Optional parallel HTTP worker cap for local GPU mode.
    local_timeout_sec: Optional per-request socket timeout for local GPU mode.

  Returns:
    Configured `BatchLLMPort` or `None` when offline fallback applies.

  Raises:
    LLMAdapterAuthError: If `provider` or `thinking_budget` is invalid, or if
      `fallback_to_none=False` and credentials are absent.
  """
  cfg = load_dotenv_defaults(dotenv_path)
  # Validate `thinking_budget` / `ARGUS_THINKING_BUDGET` eagerly before
  # provider routing or `fallback_to_none` catching so bad budgets never
  # silently return `None` in offline environments.
  resolved_budget = _resolve_validated_thinking_budget(thinking_budget, cfg)
  # Share exact provider auto-detection logic with `build_live_llm_client`.
  norm_provider, _, _ = _resolve_provider_and_credentials(
      provider, gcp_project, cfg
  )

  raw_model = model_name.strip()
  if not raw_model or raw_model.lower() == "auto":
    env_intent_model = cfg.get("ARGUS_INTENT_LLM_MODEL", "").strip()
    if norm_provider == "local":
      # Reuse active local GPU model unless a separate intent slug is configured.
      resolved_model = env_intent_model or "auto"
    else:
      # Route Vertex AI Stage 1 intent extraction to `gemini-2.5-flash` per R4.
      is_vertex = norm_provider == "vertex"
      resolved_model = env_intent_model or (
          "gemini-2.5-flash" if is_vertex else "gpt-4o-mini"
      )
  else:
    resolved_model = raw_model

  # Delegate construction while gracefully returning `None` offline if enabled.
  try:
    return build_live_llm_client(
        provider=norm_provider,
        model_name=resolved_model,
        endpoint_url=endpoint_url,
        gcp_project=gcp_project,
        gcp_location=gcp_location,
        dotenv_path=dotenv_path,
        thinking_budget=resolved_budget,
        local_backend=local_backend,
        local_max_concurrency=local_max_concurrency,
        local_timeout_sec=local_timeout_sec,
    )
  except LLMAdapterAuthError as err:
    if not fallback_to_none:
      raise
    _LOGGER.info(
        "Intent LLM unavailable (%s); falling back to deterministic FSM.",
        type(err).__name__,
    )
    return None
