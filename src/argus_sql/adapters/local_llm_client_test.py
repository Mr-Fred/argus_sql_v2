"""Hermetic unit and CLI integration tests for local GPU LLM serving support.

Verifies:
1. Strict loopback-only zero-cloud-spend firewall blocking all remote hosts.
2. Backend presets (`vllm`, `ollama`, `llamacpp`) and `/v1/models` discovery.
3. `<think>`/`<thought>` reasoning block stripping and multi-fence SQL extraction.
4. Concurrent GPU batching, SHA-256 deduplication, uncached latency replay,
   thinking-control payload injection, and HTTP 503 retry recovery.
5. Factory zero-spend lock-out: `--provider local` and `ARGUS_LLM_PROVIDER=local`
   never route to Vertex AI even when GCP variables exist in `.env`.
6. End-to-end `evaluation.cli --provider local --clean-only` execution.
"""

from collections.abc import Mapping
import io
import json
import pathlib
import sqlite3
import tempfile
import unittest
from unittest import mock
import urllib.error

from argus_sql.adapters.client_factory import build_intent_llm_client
from argus_sql.adapters.client_factory import build_live_llm_client
from argus_sql.adapters.exceptions import LLMAdapterAuthError
from argus_sql.adapters.exceptions import LLMAdapterTransportError
from argus_sql.adapters.llm_batch_client import extract_sql_from_completion
from argus_sql.adapters.local_llm_client import LocalGPUOpenAIBatchClient
from argus_sql.adapters.local_llm_client import derive_local_models_url
from argus_sql.adapters.local_llm_client import discover_local_models
from argus_sql.adapters.local_llm_client import resolve_local_backend_preset
from argus_sql.adapters.local_llm_client import validate_local_loopback_url
from argus_sql.adapters.types import LLMCompletionRequest
from argus_sql.evaluation.cli import main as eval_cli_main


def _make_http_error(url: str, code: int, reason: str) -> urllib.error.HTTPError:
  """Constructs a stdlib `HTTPError` for deterministic retry unit tests."""
  # Supply an empty BytesIO body so HTTPError cleans up cleanly without sockets.
  return urllib.error.HTTPError(
      url=url,
      code=code,
      msg=reason,
      hdrs=None,  # type: ignore[arg-type]
      fp=io.BytesIO(b"{}"),
  )


class LocalLLMClientTest(unittest.TestCase):
  """Tests loopback zero-spend firewall, reasoning SQL extraction, and batching."""

  def test_loopback_firewall_blocks_all_remote_and_cloud_hosts(self) -> None:
    """Loopback URLs succeed; every remote/cloud/wildcard URL fails closed."""
    # Verify all canonical IPv4/hostname/IPv6 loopback forms pass validation.
    for ok_url in (
        "http://127.0.0.1:8000/v1/chat/completions",
        "http://localhost:11434/v1/chat/completions",
        "http://[::1]:8080/v1/chat/completions",
        "https://localhost:8443/v1/chat/completions",
    ):
      # Each loopback host returns unchanged to guarantee local-only routing.
      self.assertEqual(validate_local_loopback_url(ok_url), ok_url)

    # Confirm billable cloud domains, wildcard binds, and bad schemes raise AuthError.
    for blocked_url in (
        "https://aiplatform.googleapis.com/v1beta1/projects/p/locations/global",
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "https://api.openai.com/v1/chat/completions",
        "http://0.0.0.0:8000/v1/chat/completions",
        "http://10.0.0.5:8000/v1/chat/completions",
        "file:///etc/passwd",
    ):
      # Non-loopback URLs must fail closed before any socket can open.
      with self.assertRaises(LLMAdapterAuthError):
        validate_local_loopback_url(blocked_url)

  def test_backend_presets_and_models_url_derivation(self) -> None:
    """Backend presets resolve canonical ports, models, and `/v1/models` URLs."""
    # Check built-in Gemma 4 presets for vLLM, Ollama, and llama.cpp normalization.
    vllm = resolve_local_backend_preset("vllm")
    ollama = resolve_local_backend_preset("ollama")
    llama = resolve_local_backend_preset("llama.cpp")
    # Assert canonical loopback chat endpoints and Gemma 4 defaults match.
    self.assertEqual(vllm.chat_url, "http://127.0.0.1:8000/v1/chat/completions")
    self.assertEqual(vllm.default_model, "google/gemma-4-E4B-it")
    self.assertEqual(ollama.chat_url, "http://127.0.0.1:11434/v1/chat/completions")
    self.assertEqual(ollama.default_model, "gemma4:e4b")
    self.assertEqual(llama.backend_name, "llamacpp")
    # Verify sibling `/v1/models` derivation preserves host and port verbatim.
    self.assertEqual(
        derive_local_models_url(vllm.chat_url), "http://127.0.0.1:8000/v1/models"
    )
    self.assertEqual(
        derive_local_models_url(ollama.chat_url), "http://127.0.0.1:11434/v1/models"
    )
    # Unknown runtime names must fail closed with LLMAdapterAuthError.
    with self.assertRaises(LLMAdapterAuthError):
      resolve_local_backend_preset("unknown_engine")

  def test_extract_sql_strips_think_blocks_and_prefers_final_fence(self) -> None:
    """Open-weight `<think>` traces with draft SQL never shadow the final SQL."""
    # Draft SQL inside `<think>` must be discarded in favor of final fenced SQL.
    reasoning_out = (
        "<think>\nLet me try:\n```sql\nSELECT wrong_col FROM wrong_tbl;\n```\n"
        "Wait, that misses the filter.\n</think>\n"
        "Here is the verified query:\n"
        "```sql\nSELECT COUNT(*) FROM schools WHERE county = 'Alameda';\n```"
    )
    self.assertEqual(
        extract_sql_from_completion(reasoning_out),
        "SELECT COUNT(*) FROM schools WHERE county = 'Alameda'",
    )

    # Unfenced final SQL after `<thought>...</thought>` extracts cleanly too.
    thought_out = (
        "<thought>Consider SELECT bad FROM nope</thought>\n"
        "SQL: SELECT MAX(score) FROM schools;"
    )
    self.assertEqual(
        extract_sql_from_completion(thought_out),
        "SELECT MAX(score) FROM schools",
    )

    # Gemma 4 native `<|channel>thought ... <channel|>` trace strips cleanly too.
    gemma4_out = (
        "<|channel>thought\nDraft: SELECT wrong FROM draft_tbl;\n<channel|>\n"
        "```sql\nSELECT COUNT(*) FROM schools WHERE county = 'Orange';\n```"
    )
    self.assertEqual(
        extract_sql_from_completion(gemma4_out),
        "SELECT COUNT(*) FROM schools WHERE county = 'Orange'",
    )

    # Multiple post-thought code fences select the final revised SQL statement.
    multi_fence = (
        "Draft:\n```sql\nSELECT 1;\n```\nFinal:\n```sql\nSELECT 2;\n```"
    )
    self.assertEqual(extract_sql_from_completion(multi_fence), "SELECT 2")

  def test_batch_complete_dedup_thinking_toggle_and_503_retry(self) -> None:
    """Retries transient HTTP 503, forwards thinking toggle, and replays latency."""
    # Record every dispatched payload and simulate one transient 503 overload.
    seen_payloads: list[dict[str, object]] = []
    attempts = 0
    slept: list[float] = []

    def _mock_get(
        url: str,
        headers: Mapping[str, str],
        timeout_sec: float,
    ) -> dict[str, object]:
      """Returns one discovered Gemma 4 model from loopback `/v1/models`."""
      del url, headers, timeout_sec
      return {"data": [{"id": "google/gemma-4-26B-A4B-it"}]}

    def _mock_post(
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, object],
        timeout_sec: float,
    ) -> dict[str, object]:
      """Fails with HTTP 503 once, then returns reasoning + final SQL response."""
      del url, headers, timeout_sec
      nonlocal attempts
      attempts += 1
      seen_payloads.append(dict(payload))
      # Inject a retryable HTTP 503 on the first call to verify backoff recovery.
      if attempts == 1:
        raise _make_http_error(
            "http://127.0.0.1:8000/v1/chat/completions", 503, "Overloaded"
        )
      return {
          "choices": [{
              "message": {
                  "content": (
                      "<think>SELECT bad FROM draft;</think>\n"
                      "```sql\nSELECT COUNT(*) FROM schools;\n```"
                  )
              }
          }],
          "usage": {"prompt_tokens": 210, "completion_tokens": 35},
      }

    client = LocalGPUOpenAIBatchClient(
        model_name="auto",
        backend="vllm",
        enable_thinking_control=True,
        probe_on_init=True,
        http_post_fn=_mock_post,
        http_get_fn=_mock_get,
        sleep_fn=slept.append,
    )
    # Confirm `/v1/models` auto-discovery selected the active Gemma 4 GPU slug.
    self.assertEqual(client.model_name, "google/gemma-4-26B-A4B-it")
    self.assertEqual(client.provider_name, "local")

    # Submit two identical prompts + one distinct thinking_budget=0 prompt.
    req_think_a = LLMCompletionRequest(
        "r1", "sys", "Count schools?", thinking_budget=2048
    )
    req_think_b = LLMCompletionRequest(
        "r2", "sys", "Count schools?", thinking_budget=2048
    )
    req_nothink = LLMCompletionRequest(
        "r3", "sys", "Count schools?", thinking_budget=0
    )
    resps = client.batch_complete((req_think_a, req_think_b, req_nothink))

    # Verify 1-to-1 ordering, `<think>` stripping, and retry backoff executed.
    self.assertEqual(len(resps), 3)
    self.assertEqual(resps[0].sql_text, "SELECT COUNT(*) FROM schools")
    self.assertEqual(resps[1].sql_text, "SELECT COUNT(*) FROM schools")
    self.assertEqual(slept, [0.5])
    # Repeat call hits SHA-256 cache cleanly with zero billed tokens & preserved ms.
    resps_cached = client.batch_complete((req_think_a,))
    self.assertTrue(resps_cached[0].from_cache)
    self.assertEqual(resps_cached[0].prompt_tokens, 0)
    self.assertEqual(resps_cached[0].cached_prompt_tokens, 210)
    self.assertGreaterEqual(resps_cached[0].uncached_latency_ms, 0.0)
    # Verify both `enable_thinking=True` and `enable_thinking=False` were sent.
    think_flags = {
        bool(p["chat_template_kwargs"]["enable_thinking"])  # type: ignore[index]
        for p in seen_payloads
        if "chat_template_kwargs" in p
    }
    self.assertEqual(think_flags, {True, False})
    # Verify Ollama backend forwards native top-level `"think"` boolean toggle.
    ollama_client = LocalGPUOpenAIBatchClient(
        model_name="gemma4:26b",
        backend="ollama",
        enable_thinking_control=True,
    )
    self.assertTrue(ollama_client.build_chat_payload(req_think_a)["think"])
    self.assertFalse(ollama_client.build_chat_payload(req_nothink)["think"])
    self.assertGreaterEqual(
        int(ollama_client.build_chat_payload(req_think_a)["max_tokens"]),  # type: ignore[arg-type]
        4096,
    )

  def test_discover_local_models_offline_error_includes_startup_hint(self) -> None:
    """Unreachable local server raises transport error with actionable hint."""

    def _failing_get(
        url: str, headers: Mapping[str, str], timeout_sec: float
    ) -> dict[str, object]:
      """Simulates ConnectionRefusedError when vLLM/Ollama is not running."""
      del url, headers, timeout_sec
      raise urllib.error.URLError("Connection refused")

    with self.assertRaises(LLMAdapterTransportError) as ctx:
      discover_local_models(
          "http://127.0.0.1:11434/v1/chat/completions",
          http_get_fn=_failing_get,
          backend_hint="ollama",
      )
    # Confirm operator receives exact Ollama recovery instructions.
    self.assertIn("ollama serve", str(ctx.exception))

  def test_client_factory_local_mode_locks_out_vertex_cloud_spend(self) -> None:
    """`provider='local'` & `ARGUS_LLM_PROVIDER=local` never touch Vertex AI."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      # Populate a `.env` containing live Vertex AI settings from prior cloud runs.
      dotenv = pathlib.Path(tmp_dir) / ".env"
      dotenv.write_text(
          "GOOGLE_CLOUD_PROJECT=my-billed-gcp-project\n"
          "GOOGLE_GENAI_USE_VERTEXAI=true\n"
          "ARGUS_LLM_PROVIDER=local\n"
          "ARGUS_LOCAL_BACKEND=ollama\n"
          "ARGUS_LOCAL_MODEL=gemma4:26b\n"
          "ARGUS_LOCAL_CONCURRENCY=3\n"
          "ARGUS_LOCAL_TIMEOUT_SEC=240\n",
          encoding="utf-8",
      )
      with mock.patch.dict("os.environ", {}, clear=True):
        # Even with `provider='auto'`, `ARGUS_LLM_PROVIDER=local` blocks Vertex!
        auto_client = build_live_llm_client(provider="auto", dotenv_path=dotenv)
        self.assertIsInstance(auto_client, LocalGPUOpenAIBatchClient)
        assert isinstance(auto_client, LocalGPUOpenAIBatchClient)
        self.assertEqual(auto_client.backend_name, "ollama")
        self.assertEqual(auto_client.model_name, "gemma4:26b")
        self.assertEqual(auto_client.max_concurrency, 3)

        # Explicit `provider='local'` with remote URL fails closed immediately.
        with self.assertRaises(LLMAdapterAuthError):
          build_live_llm_client(
              provider="local",
              endpoint_url="https://api.openai.com/v1/chat/completions",
              dotenv_path=dotenv,
          )

        # Stage 1 intent client also resolves cleanly to loopback local mode.
        intent_client = build_intent_llm_client(
            provider="local", dotenv_path=dotenv
        )
        self.assertIsInstance(intent_client, LocalGPUOpenAIBatchClient)

  def test_evaluation_cli_runs_end_to_end_with_provider_local(self) -> None:
    """`evaluation.cli --provider local --clean-only` runs offline with $0 spend."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      root = pathlib.Path(tmp_dir)
      bird_dir = root / "bird"
      db_dir = bird_dir / "dev_databases" / "demo"
      db_dir.mkdir(parents=True)
      sqlite_path = db_dir / "demo.sqlite"
      # Create a minimal clean-room SQLite DB and close handle explicitly.
      conn = sqlite3.connect(sqlite_path)
      try:
        conn.execute(
            "CREATE TABLE schools (id INTEGER PRIMARY KEY, county TEXT)"
        )
        conn.execute("INSERT INTO schools VALUES (1, 'Alameda')")
        conn.commit()
      finally:
        conn.close()

      # Write official BIRD-shaped schema and 1-question split JSON files.
      tables = [{
          "db_id": "demo",
          "table_names_original": ["schools"],
          "column_names_original": [[-1, "*"], [0, "id"], [0, "county"]],
          "column_types": ["text", "integer", "text"],
          "primary_keys": [1],
          "foreign_keys": [],
      }]
      questions = [{
          "question_id": 1,
          "db_id": "demo",
          "question": "How many schools are in Alameda?",
          "evidence": "",
          "SQL": "SELECT COUNT(*) FROM schools WHERE county = 'Alameda'",
          "difficulty": "simple",
      }]
      (bird_dir / "dev_tables.json").write_text(json.dumps(tables), encoding="utf-8")
      (bird_dir / "dev.json").write_text(json.dumps(questions), encoding="utf-8")

      # Patch low-level loopback HTTP transport so zero real sockets are opened.
      mock_resp: dict[str, object] = {
          "choices": [{
              "message": {
                  "content": (
                      "<think>Count matching county rows.</think>\n"
                      "```sql\nSELECT COUNT(*) FROM schools WHERE county = 'Alameda'\n```"
                  )
              }
          }],
          "usage": {"prompt_tokens": 120, "completion_tokens": 22},
      }
      with mock.patch(
          "argus_sql.adapters.local_llm_client._default_http_json_post",
          return_value=mock_resp,
      ):
        rc = eval_cli_main([
            "--mode", "bird",
            "--bird-dir", str(bird_dir),
            "--provider", "local",
            "--local-backend", "vllm",
            "--model", "google/gemma-4-E4B-it",
            "--clean-only",
            "--only-synthesized",
            "--checkpoint-dir", str(root / "ckpt"),
            "--latex-out-dir", str(root / "tables"),
            "--json-out-dir", str(root / "json"),
            "--feedback-out-dir", str(root / "fb"),
            "--task-concurrency", "1",
        ])

      # Confirm exit code 0, 100% EX match, and local provider tag in JSON output.
      self.assertEqual(rc, 0)
      rigor_tex = (root / "tables" / "bird_clean_rigor.tex").read_text(
          encoding="utf-8"
      )
      self.assertIn("100.0", rigor_tex)
      bundle = json.loads(
          (root / "fb" / "bird_feedback_bundle.json").read_text(encoding="utf-8")
      )
      self.assertEqual(bundle["provider"], "local")


if __name__ == "__main__":
  unittest.main()
