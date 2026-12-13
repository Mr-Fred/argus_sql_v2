# Zero-Cloud-Spend Gemma 4 Local GPU Evaluation Guide (Google Colab & Workstation)

Run **Argus-SQL** (`Phase A` controlled operator ladder and `Phase B` zero-leakage cloud-context emulation) at **$0.00/token** using **Gemma 4** on a Google Colab GPU or local NVIDIA workstation.

## 1. Hard Zero-Spend Safety & Native Gemma 4 Support

Passing `--provider local` (or setting `ARGUS_LLM_PROVIDER=local` in `.env`) routes all inference through `LocalGPUOpenAIBatchClient`:

- **Loopback-Only Firewall:** Strictly permits `127.0.0.1`, `localhost`, or `[::1]`. Any remote hostname (including Vertex AI or OpenAI URLs) fails closed with `LLMAdapterAuthError` before any network socket opens.
- **Cloud Credential Lock-Out:** Even if `GOOGLE_CLOUD_PROJECT` or `GOOGLE_GENAI_USE_VERTEXAI=true` remain in `.env`, `--provider local` and `ARGUS_LLM_PROVIDER=local` never route to Google Cloud.
- **Native Gemma 4 Thinking & Channel Parsing:**
  - Automatically strips Gemma 4's `<|channel>thought ... <channel|>` blocks (as well as `<think>...</think>`) before extracting the final SQL block, and reads vLLM's `--reasoning-parser gemma4` `message.content` cleanly.
  - Passing `--local-thinking-control` forwards `chat_template_kwargs.enable_thinking` (on `vllm`) or `think` (on `ollama`) per request while raising the output token floor to `4096` when thinking is active—cleanly isolating `B0+_EnrichedMDDL` (`T=0`) vs `B0+_EnrichedMDDL_Think` (`T=2048`) on Gemma 4.
- **Exact Telemetry Parity:** Retains SHA-256 prompt deduplication with standalone `uncached_llm_latency_ms` replay and Drive-backed JSONL crash recovery.

## 2. Recommended Gemma 4 Variants by GPU VRAM

| Colab / Local GPU | VRAM | Recommended `ollama` Tag (Q4, Zero HF Token) | Recommended `vllm` Repo (`--reasoning-parser gemma4`) | Safe `--task-concurrency` |
| :--- | :---: | :--- | :--- | :---: |
| **Colab Free T4** | 16 GiB | `gemma4:e4b` (~5.6 GiB Q4, `OLLAMA_CONTEXT_LENGTH=16384`) | `google/gemma-4-E4B-it` (`--max-model-len 16384`) | `2` (Ollama) / `4` (vLLM) |
| **Colab L4** | 24 GiB | `gemma4:26b` (26B MoE / 4B active, ~16.5 GiB Q4 — best speed/quality) | `google/gemma-4-E4B-it` (BF16) | `2` (Ollama) / `4` (vLLM) |
| **Colab A100 (40–80 GiB)** | 40–80 GiB | `gemma4:31b` (~19.5 GiB Q4) or `gemma4:26b` | `google/gemma-4-26B-A4B-it` (MoE, 80 GiB BF16) or `google/gemma-4-31B-it` | `4` (Ollama) / `6` (vLLM) |

> **Important VRAM & Context Notes for Gemma 4:**
> 1. **Ollama Context Length:** Always set `OLLAMA_CONTEXT_LENGTH=16384` (or `32768`) before starting `ollama serve`; Ollama's default 4K context will truncate enriched M-Schema prompts.
> 2. **vLLM SWA Cache:** Gemma 4 uses Sliding Window Attention (SWA); keep `--task-concurrency` moderate (`4–6`) on single GPUs to avoid KV-cache OOMs.
> 3. **Scientific Separation:** Keep Gemma 4 runs in their own checkpoint directory and report them as a clean cross-family open-weight benchmark rather than mixing them into the existing `gemini-3.7-flash` rows in Table 8 of `paper/main.tex`.

## 3. Quick Start in Google Colab (Auto-Setup & BIRD Download)

1. Upload `notebooks/colab_local_gpu_eval.ipynb` to Google Colab and select **Runtime → Change runtime type → T4 / L4 / A100 GPU**.
2. Run **Cell 1** (mounts Google Drive, clones `research/argus-agentic-data`, locks `ARGUS_LLM_PROVIDER=local`).
3. Run **Cell 2** — invokes `python3 -m argus_sql.evaluation.colab_setup`, which verifies Python 3.11+, detects your GPU VRAM, picks the matching Gemma 4 model, and **automatically downloads, Zip-Slip-checks, extracts, and verifies `BIRD Mini-Dev`** into `/content/drive/MyDrive/bird_mini_dev` if it is not already there.
4. Run **Cells 3–4** to start Gemma 4 on `127.0.0.1` and execute a 10-task smoke test (`$0.00` spend), then run **Cells 5–6** for resumable Phase A & Phase B runs persisted on Google Drive.

You can also run the environment verifier and dataset downloader standalone from any terminal:

```bash
PYTHONPATH=src python3 -m argus_sql.evaluation.colab_setup \
  --bird-dir data/bird_mini_dev \
  --check-server --local-backend ollama
```

## 4. Direct CLI Commands (Local Workstation or Colab Terminal)

### Option A: Ollama (Recommended on T4 16 GiB & L4 24 GiB)

```bash
# One-time prerequisite on Debian/Ubuntu/Colab (required by Ollama's installer):
command -v zstd >/dev/null 2>&1 || (sudo apt-get update && sudo apt-get install -y zstd)

# Terminal 1: launch loopback-only Ollama with 16K context & pull Gemma 4
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NUM_PARALLEL=2 OLLAMA_CONTEXT_LENGTH=16384 ollama serve &
OLLAMA_HOST=127.0.0.1:11434 ollama pull gemma4:e4b   # or gemma4:26b on L4 24 GiB!

# Terminal 2: run Argus-SQL Phase A with native Gemma 4 thinking control
PYTHONPATH=src python3 -m argus_sql.evaluation.cli \
  --mode bird \
  --bird-dir data/bird_mini_dev \
  --questions-filename mini_dev_sqlite.json \
  --tables-filename dev_tables.json \
  --provider local \
  --local-backend ollama \
  --local-thinking-control \
  --model gemma4:e4b \
  --probe-local-server \
  --clean-only \
  --include-synthesized \
  --task-concurrency 2 \
  --checkpoint-dir results/live_runs_gemma4 \
  --latex-out-dir paper/tables/phase_a_gemma4 \
  --json-out-dir results/phase_a_gemma4 \
  --feedback-out-dir results/feedback_phase_a_gemma4
```

### Option B: vLLM (Recommended on A100 80 GiB — Continuous Batching)

```bash
# Terminal 1: launch loopback-only vLLM with native Gemma 4 reasoning parser
vllm serve google/gemma-4-26B-A4B-it \
  --host 127.0.0.1 --port 8000 \
  --reasoning-parser gemma4 \
  --max-model-len 32768 --gpu-memory-utilization 0.90

# Terminal 2: run Argus-SQL Phase B (`--model auto` discovers loaded Gemma 4 slug)
PYTHONPATH=src python3 -m argus_sql.evaluation.cli \
  --mode bird \
  --bird-dir data/bird_mini_dev \
  --questions-filename mini_dev_sqlite.json \
  --tables-filename dev_tables.json \
  --provider local \
  --local-backend vllm \
  --local-thinking-control \
  --model auto \
  --probe-local-server \
  --clean-only \
  --include-cloud-patterns \
  --task-concurrency 6 \
  --checkpoint-dir results/live_runs_gemma4 \
  --latex-out-dir paper/tables/phase_b_gemma4 \
  --json-out-dir results/phase_b_gemma4 \
  --feedback-out-dir results/feedback_phase_b_gemma4
```

## 5. Environment Variable Reference (`.env` Safe Lock-Out)

Add these non-secret settings to your local `.env` to lock every default CLI invocation to `$0.00` local Gemma 4 inference:

```bash
ARGUS_LLM_PROVIDER=local
ARGUS_LOCAL_BACKEND=ollama
ARGUS_LOCAL_MODEL=gemma4:e4b
ARGUS_LOCAL_CONCURRENCY=2
ARGUS_LOCAL_TIMEOUT_SEC=180
ARGUS_LOCAL_THINKING_CONTROL=true
```
