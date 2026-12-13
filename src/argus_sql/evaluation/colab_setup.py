"""Colab & local GPU environment verifier and safe BIRD Mini-Dev downloader.

Provides a zero-dependency stdlib CLI (`python3 -m argus_sql.evaluation.colab_setup`)
that prepares a Google Colab GPU or local Linux workstation for `$0.00` Gemma 4
benchmarking:
1. Verifies Python 3.11+ runtime, repository imports, and zero-spend env lock.
2. Detects NVIDIA GPU VRAM via `nvidia-smi` and recommends the optimal Gemma 4
   backend (`ollama` / `vllm`), model slug, context window, and concurrency.
3. Validates an existing BIRD Mini-Dev directory via `load_bird_split`, or
   securely streams and extracts the official public archive (`minidev.zip`)
   with strict TLS 1.2+, Zip-Slip path confinement, symlink blocking, and
   zip-bomb byte ceilings.
4. Optionally probes a local loopback Gemma 4 server (`/v1/models`).
"""

import argparse
from collections.abc import Callable
from collections.abc import Sequence
import dataclasses
import json
import logging
import os
import pathlib
import shutil
import ssl
import stat
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile

from argus_sql.adapters.exceptions import LLMAdapterAuthError
from argus_sql.adapters.exceptions import LLMAdapterTransportError
from argus_sql.adapters.local_llm_client import discover_local_models
from argus_sql.adapters.local_llm_client import resolve_local_backend_preset
from argus_sql.evaluation.bird_loader import _parse_questions_payload
from argus_sql.evaluation.bird_loader import resolve_bird_root
from argus_sql.evaluation.exceptions import BenchmarkDatasetError

# Module-level logger following Google Python Style Guide lazy-% conventions.
_LOGGER = logging.getLogger(__name__)

# Official SQLite3 binary file magic header checked during fast verification.
_SQLITE_MAGIC_HEADER: bytes = b"SQLite format 3\x00"

# Official public BIRD Mini-Dev archive URL (contains SQLite DBs & JSON splits).
DEFAULT_BIRD_MINIDEV_URL: str = (
    "https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip"
)

# Streaming download chunk size (1 MiB) preventing large archives from OOMing RAM.
_DOWNLOAD_CHUNK_BYTES: int = 1024 * 1024

# Hard uncompressed archive ceiling (4 GiB) defending against zip-bomb payloads.
_MAX_UNCOMPRESSED_BYTES: int = 4 * (1024**3)

# Hard per-file member cap (10,000 entries) guarding against inode exhaustion.
_MAX_ZIP_MEMBERS: int = 10_000


@dataclasses.dataclass(frozen=True)
class GpuRecommendation:
  """Detected NVIDIA GPU hardware and recommended Gemma 4 serving profile.

  Attributes:
    gpu_name: GPU model reported by `nvidia-smi` (or `'CPU-only'` if absent).
    vram_mib: Total GPU VRAM in MiB (`0` when running without a GPU).
    recommended_backend: Optimal local runtime (`'ollama'` or `'vllm'`).
    recommended_ollama_model: Recommended Ollama Gemma 4 tag for this VRAM.
    recommended_vllm_model: Recommended Hugging Face Gemma 4 repo for vLLM.
    recommended_context_len: Recommended context window preventing truncation.
    recommended_concurrency: Safe parallel request budget for this VRAM tier.
  """

  # Immutable GPU hardware profile driving Colab notebook defaults cleanly.
  gpu_name: str
  vram_mib: int
  recommended_backend: str
  recommended_ollama_model: str
  recommended_vllm_model: str
  recommended_context_len: int
  recommended_concurrency: int


@dataclasses.dataclass(frozen=True)
class BirdDatasetStatus:
  """Verification summary for a local BIRD Mini-Dev SQLite directory.

  Attributes:
    ready: True when questions JSON, tables JSON, and SQLite DBs all load cleanly.
    bird_root: Resolved directory containing `dev_tables.json` and `dev_databases/`.
    questions_filename: Resolved questions filename (`mini_dev_sqlite.json` / `dev.json`).
    task_count: Number of clean tasks mapped to materialized `.sqlite` databases.
    database_count: Number of materialized `.sqlite` database files discovered.
    downloaded: True if this setup invocation downloaded and extracted the archive.
    detail: Human-readable status or error diagnostic message.
  """

  # Immutable dataset verification report consumed by CLI and Colab cells.
  ready: bool
  bird_root: str
  questions_filename: str
  task_count: int
  database_count: int
  downloaded: bool = False
  detail: str = ""


@dataclasses.dataclass(frozen=True)
class ColabSetupReport:
  """Aggregated environment, GPU, zero-spend, dataset, and server readiness report.

  Attributes:
    python_version: Active Python `major.minor.micro` string.
    python_ok: True when Python version is `>= 3.11`.
    zero_spend_locked: True when `ARGUS_LLM_PROVIDER=local` or cloud env is unset.
    zero_spend_warning: Warning text when cloud project env vars are present unlocked.
    gpu: Detected `GpuRecommendation` profile.
    dataset: Verified `BirdDatasetStatus` summary.
    local_server_ready: True when `/v1/models` probe succeeded (or False if skipped/down).
    loaded_models: Discovered local model IDs from `/v1/models` when probed.
  """

  # Full structured readiness summary serializable to JSON for notebooks.
  python_version: str
  python_ok: bool
  zero_spend_locked: bool
  zero_spend_warning: str
  gpu: GpuRecommendation
  dataset: BirdDatasetStatus
  local_server_ready: bool = False
  loaded_models: tuple[str, ...] = ()


def recommend_gemma4_for_vram(gpu_name: str, vram_mib: int) -> GpuRecommendation:
  """Selects the optimal Gemma 4 variant and runtime for a given GPU VRAM tier.

  Args:
    gpu_name: Detected GPU name string.
    vram_mib: Total GPU VRAM in MiB (`0` for CPU-only environments).

  Returns:
    Immutable `GpuRecommendation` tuned to fit cleanly with KV-cache headroom.
  """
  # A100 80 GiB / H100: full BF16 Gemma 4 26B MoE (4B active) on vLLM.
  if vram_mib >= 70_000:
    return GpuRecommendation(
        gpu_name=gpu_name,
        vram_mib=vram_mib,
        recommended_backend="vllm",
        recommended_ollama_model="gemma4:31b",
        recommended_vllm_model="google/gemma-4-26B-A4B-it",
        recommended_context_len=32_768,
        recommended_concurrency=6,
    )
  # Colab L4 (24 GiB) or A100 40 GiB: Ollama Q4 26B MoE (~16.5 GiB) fits cleanly.
  if vram_mib >= 22_000:
    return GpuRecommendation(
        gpu_name=gpu_name,
        vram_mib=vram_mib,
        recommended_backend="ollama",
        recommended_ollama_model="gemma4:26b",
        recommended_vllm_model="google/gemma-4-E4B-it",
        recommended_context_len=16_384,
        recommended_concurrency=2,
    )
  # Colab free T4 (15-16 GiB) or smaller GPU: Ollama Q4 E4B (~5.6 GiB) fits 32K ctx cleanly.
  return GpuRecommendation(
      gpu_name=gpu_name,
      vram_mib=vram_mib,
      recommended_backend="ollama",
      recommended_ollama_model="gemma4:e4b",
      recommended_vllm_model="google/gemma-4-E4B-it",
      recommended_context_len=32_768,
      recommended_concurrency=2,
  )


def detect_gpu_recommendation(
    runner: Callable[..., str] | None = None,
) -> GpuRecommendation:
  """Queries `nvidia-smi` to detect GPU VRAM and choose a Gemma 4 configuration.

  Args:
    runner: Optional injectable command runner returning stdout text for tests.

  Returns:
    `GpuRecommendation` matching the host GPU (or CPU-only fallback if absent).
  """
  # Parse the first CSV GPU entry (`name, memory MiB`) for primary Colab GPU.
  cmd = [
      "nvidia-smi",
      "--query-gpu=name,memory.total",
      "--format=csv,noheader",
  ]
  try:
    # Invoke `nvidia-smi` without shell expansion for strict command safety.
    if runner is not None:
      raw_out = runner(cmd)
    else:
      raw_out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
    # Extract GPU model label and integer MiB capacity from CSV line 0.
    first_line = raw_out.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    gpu_name = parts[0] if parts else "Unknown GPU"
    vram_mib = int(parts[1].split()[0]) if len(parts) >= 2 else 0
    return recommend_gemma4_for_vram(gpu_name, vram_mib)
  except (OSError, subprocess.SubprocessError, IndexError, ValueError):
    # Degrade gracefully when running on a CPU-only machine or offline sandbox.
    _LOGGER.info("No NVIDIA GPU detected via nvidia-smi; using CPU-safe defaults.")
    return recommend_gemma4_for_vram("CPU-only (no GPU detected)", 0)


def validate_https_download_url(url: str) -> str:
  """Validates that a dataset download URL uses encrypted HTTPS and a real host.

  Args:
    url: Candidate archive download URL.

  Returns:
    Trimmed, validated HTTPS URL string.

  Raises:
    ValueError: If the URL is non-HTTPS, missing a host, or targets `0.0.0.0`.
  """
  # Trim whitespace and parse URL components before enforcing HTTPS transport.
  cleaned = url.strip()
  parsed = urllib.parse.urlparse(cleaned)
  host = (parsed.hostname or "").lower()
  # Fail closed on plaintext HTTP, `file://`, or wildcard/empty hosts.
  if parsed.scheme != "https" or not host or host == "0.0.0.0":
    raise ValueError(
        f"Dataset download URL must use 'https://' with a valid host (got '{url}')."
    )
  return cleaned


def safe_extract_zip(
    zip_path: pathlib.Path,
    dest_dir: pathlib.Path,
    max_uncompressed_bytes: int = _MAX_UNCOMPRESSED_BYTES,
    max_members: int = _MAX_ZIP_MEMBERS,
) -> int:
  """Safely extracts `zip_path` inside `dest_dir` with Zip-Slip & bomb guards.

  Blocks `..` traversal, absolute paths, Windows backslash escapes, archive
  symlinks, excessive entry counts, and zip-bomb uncompressed byte inflation.

  Args:
    zip_path: Path to the local `.zip` archive to extract.
    dest_dir: Confined destination directory root.
    max_uncompressed_bytes: Hard ceiling on cumulative extracted bytes.
    max_members: Maximum number of archive members allowed.

  Returns:
    Count of regular files extracted inside `dest_dir`.

  Raises:
    BenchmarkDatasetError: If any archive entry violates confinement or ceilings.
  """
  # Canonicalize destination root once so every extracted path shares one anchor.
  resolved_dest = dest_dir.resolve()
  resolved_dest.mkdir(parents=True, exist_ok=True)
  extracted_files = 0
  total_bytes = 0

  try:
    with zipfile.ZipFile(zip_path, "r") as zf:
      infos = zf.infolist()
      # Enforce member count ceiling before iterating entries.
      if len(infos) > max_members:
        raise BenchmarkDatasetError(
            f"Archive contains {len(infos)} entries, exceeding cap {max_members}."
        )
      for info in infos:
        raw_name = info.filename
        # Skip macOS metadata resource forks safely without cluttering disk.
        if raw_name.startswith("__MACOSX/") or "/__MACOSX/" in raw_name:
          continue
        # Block Windows backslashes, NUL bytes, and absolute paths upfront.
        if "\x00" in raw_name or "\\" in raw_name or raw_name.startswith("/"):
          raise BenchmarkDatasetError(f"Unsafe zip member path rejected: '{raw_name}'.")
        pure = pathlib.PurePosixPath(raw_name)
        if any(part == ".." for part in pure.parts):
          raise BenchmarkDatasetError(f"Zip-Slip traversal rejected: '{raw_name}'.")
        # Reject archive-embedded symlinks via POSIX Unix mode bits.
        unix_mode = info.external_attr >> 16
        if stat.S_ISLNK(unix_mode):
          raise BenchmarkDatasetError(f"Symlink zip member rejected: '{raw_name}'.")

        # Verify resolved filesystem destination stays strictly inside `dest_dir`.
        target = (resolved_dest / pathlib.Path(*pure.parts)).resolve()
        if not target.is_relative_to(resolved_dest):
          raise BenchmarkDatasetError(f"Zip member escapes target directory: '{raw_name}'.")
        # Create directory entries eagerly without opening file descriptors.
        if info.is_dir():
          target.mkdir(parents=True, exist_ok=True)
          continue

        # Stream each file in bounded chunks while enforcing cumulative byte ceiling.
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info, "r") as src, target.open("wb") as dst:
          while True:
            chunk = src.read(_DOWNLOAD_CHUNK_BYTES)
            if not chunk:
              break
            total_bytes += len(chunk)
            # Abort immediately if archive expansion exceeds the 4 GiB bomb cap.
            if total_bytes > max_uncompressed_bytes:
              raise BenchmarkDatasetError(
                  f"Archive uncompressed size exceeded safety ceiling ({max_uncompressed_bytes} B)."
              )
            dst.write(chunk)
        extracted_files += 1
  except zipfile.BadZipFile as err:
    # Wrap corrupt archive errors in our domain exception for uniform handling.
    raise BenchmarkDatasetError(f"Corrupt zip archive: '{zip_path.name}'.") from err

  return extracted_files


def _stream_https_to_file(
    url: str,
    dest_file: pathlib.Path,
    timeout_sec: float = 120.0,
) -> int:
  """Streams an HTTPS resource to `dest_file` in 1 MiB chunks over TLS 1.2+."""
  # Re-verify HTTPS scheme and valid hostname before opening any socket.
  valid_url = validate_https_download_url(url)
  # Enforce TLS 1.2+ certificate verification on all remote dataset downloads.
  ssl_ctx = ssl.create_default_context()
  ssl_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
  req = urllib.request.Request(
      valid_url,
      headers={"User-Agent": "argus-sql-colab-setup/1.0"},
      method="GET",
  )
  bytes_written = 0
  next_report_bytes = 50 * 1024 * 1024
  try:
    # Stream archive in 1 MiB slices so ~800 MB downloads never spike memory.
    with urllib.request.urlopen(req, timeout=timeout_sec, context=ssl_ctx) as resp:
      total_len = int(resp.headers.get("Content-Length", "0") or "0")
      with dest_file.open("wb") as out:
        while True:
          chunk = resp.read(_DOWNLOAD_CHUNK_BYTES)
          if not chunk:
            break
          out.write(chunk)
          bytes_written += len(chunk)
          # Emit periodic 50 MiB progress lines so Colab cells never look hung.
          if bytes_written >= next_report_bytes:
            mb_done = bytes_written / (1024**2)
            mb_tot = total_len / (1024**2) if total_len > 0 else 0.0
            _LOGGER.info(
                "Download progress: %.0f / %.0f MiB ...", mb_done, mb_tot
            )
            next_report_bytes += 50 * 1024 * 1024
  except (urllib.error.URLError, TimeoutError, OSError) as err:
    # Surface clean domain error without leaking internal stack or credentials.
    raise BenchmarkDatasetError(
        f"Failed downloading BIRD archive from '{valid_url}'."
    ) from err
  return bytes_written


def _detect_questions_filename(bird_root: pathlib.Path) -> str:
  """Detects the canonical BIRD questions JSON filename present under `bird_root`."""
  # Prefer official SQLite Mini-Dev filenames before generic `dev.json`.
  for name in (
      "mini_dev_sqlite.json",
      "mini_dev_sqlite.jsonl",
      "sqlite/mini_dev_sqlite.json",
      "dev.json",
  ):
    if (bird_root / name).is_file():
      return name
  return "mini_dev_sqlite.json"


def _is_valid_sqlite_file(path: pathlib.Path) -> bool:
  """Verifies a file exists and starts with the 16-byte SQLite3 magic header."""
  if not path.is_file():
    return False
  try:
    # Reading only 16 bytes avoids multi-minute full-table FUSE scans on Drive.
    with path.open("rb") as fh:
      return fh.read(16) == _SQLITE_MAGIC_HEADER
  except OSError:
    return False


def verify_bird_dataset(
    bird_dir: pathlib.Path,
    questions_filename: str = "auto",
    tables_filename: str = "dev_tables.json",
    databases_subdir: str = "dev_databases",
) -> BirdDatasetStatus:
  """Validates that `bird_dir` contains a complete, loadable BIRD SQLite split.

  Performs fast O(1)-per-DB validation (parsing JSON metadata and checking the
  16-byte SQLite3 magic header on every database) without running heavy
  full-table `MIN..MAX` scans, so verification completes in <1 s even over FUSE.

  Args:
    bird_dir: Candidate BIRD Mini-Dev directory path.
    questions_filename: Expected questions JSON filename or `'auto'`.
    tables_filename: Expected schema tables filename (`dev_tables.json`).
    databases_subdir: Subdirectory containing `<db_id>/<db_id>.sqlite`.

  Returns:
    `BirdDatasetStatus` reporting verified task and database counts.
  """
  # Return early with clean diagnostic when the target folder is not yet created.
  if not bird_dir.exists():
    return BirdDatasetStatus(
        ready=False,
        bird_root=str(bird_dir),
        questions_filename=questions_filename,
        task_count=0,
        database_count=0,
        detail="BIRD directory does not exist yet.",
    )
  # Resolve nested `MINIDEV/` wrappers and detect exact questions filename.
  outer_root = bird_dir.resolve()
  resolved_root = resolve_bird_root(outer_root, tables_filename=tables_filename)
  eff_q = (
      _detect_questions_filename(resolved_root)
      if questions_filename == "auto"
      else questions_filename
  )
  q_path = (resolved_root / eff_q).resolve()
  t_path = (resolved_root / tables_filename).resolve()
  db_root = (resolved_root / databases_subdir).resolve()
  # Confine all dataset metadata paths strictly inside `bird_dir`.
  for req_path in (q_path, t_path, db_root):
    if not req_path.is_relative_to(outer_root) or not req_path.exists():
      return BirdDatasetStatus(
          ready=False,
          bird_root=str(resolved_root),
          questions_filename=eff_q,
          task_count=0,
          database_count=0,
          detail=f"Missing or invalid BIRD path: {req_path.name}",
      )

  try:
    # Parse tasks & schema index JSON without opening heavy SQLite table scans.
    raw_tasks = _parse_questions_payload(q_path.read_text(encoding="utf-8"))
    raw_schemas = json.loads(t_path.read_text(encoding="utf-8"))
    if not isinstance(raw_schemas, list):
      raise BenchmarkDatasetError("Expected JSON list in BIRD tables file.")
  except (OSError, json.JSONDecodeError, BenchmarkDatasetError) as err:
    return BirdDatasetStatus(
        ready=False,
        bird_root=str(resolved_root),
        questions_filename=eff_q,
        task_count=0,
        database_count=0,
        detail=f"Failed parsing BIRD JSON metadata: {err}",
    )

  # Confirm each declared `db_id` has a confined, valid SQLite3 database header.
  valid_dbs: set[str] = set()
  for entry in raw_schemas:
    if not isinstance(entry, dict) or "db_id" not in entry:
      continue
    db_id = str(entry["db_id"])
    db_folder = (db_root / db_id).resolve()
    if db_folder.is_relative_to(db_root) and _is_valid_sqlite_file(
        db_folder / f"{db_id}.sqlite"
    ):
      valid_dbs.add(db_id)

  # Count only tasks whose backing `.sqlite` database is physically present.
  active_count = sum(
      1 for item in raw_tasks if str(item.get("db_id", "")) in valid_dbs
  )
  is_ready = active_count > 0 and len(valid_dbs) > 0
  return BirdDatasetStatus(
      ready=is_ready,
      bird_root=str(resolved_root),
      questions_filename=eff_q,
      task_count=active_count,
      database_count=len(valid_dbs),
      detail=(
          f"Verified {active_count} tasks across {len(valid_dbs)} SQLite DBs."
          if is_ready
          else "BIRD directory loaded zero materialized SQLite tasks."
      ),
  )


def ensure_bird_minidev_dataset(
    bird_dir: pathlib.Path,
    download_if_missing: bool = True,
    download_url: str = DEFAULT_BIRD_MINIDEV_URL,
    questions_filename: str = "auto",
    tables_filename: str = "dev_tables.json",
    databases_subdir: str = "dev_databases",
    download_fn: Callable[[str, pathlib.Path], int] | None = None,
) -> BirdDatasetStatus:
  """Verifies BIRD Mini-Dev locally, downloading and extracting it if missing.

  Args:
    bird_dir: Target directory holding (or receiving) BIRD Mini-Dev files.
    download_if_missing: When True, streams & unpacks `download_url` if missing.
    download_url: Official HTTPS URL for `minidev.zip`.
    questions_filename: Expected questions JSON filename or `'auto'`.
    tables_filename: Expected tables JSON filename (`dev_tables.json`).
    databases_subdir: Expected SQLite subdirectory name (`dev_databases`).
    download_fn: Optional injectable download function for hermetic unit tests.

  Returns:
    Final verified `BirdDatasetStatus`.
  """
  # Skip network download completely when a valid BIRD split is already on disk.
  existing = verify_bird_dataset(
      bird_dir,
      questions_filename=questions_filename,
      tables_filename=tables_filename,
      databases_subdir=databases_subdir,
  )
  if existing.ready or not download_if_missing:
    return existing

  # Stream archive into a temporary zip inside `bird_dir`, extract safely, and clean up.
  bird_dir.mkdir(parents=True, exist_ok=True)
  tmp_zip = bird_dir / ".minidev_download.zip"
  fetcher = download_fn or _stream_https_to_file
  try:
    _LOGGER.info("Downloading public BIRD Mini-Dev archive into %s ...", bird_dir)
    nbytes = fetcher(download_url, tmp_zip)
    _LOGGER.info("Downloaded %.1f MiB; extracting safely ...", nbytes / (1024**2))
    safe_extract_zip(tmp_zip, bird_dir)
    # Unpack nested `dev_databases.zip` if the upstream archive bundled DBs zipped.
    resolved_root = resolve_bird_root(bird_dir, tables_filename=tables_filename)
    nested_db_zip = resolved_root / "dev_databases.zip"
    if nested_db_zip.is_file() and not (resolved_root / databases_subdir).is_dir():
      _LOGGER.info("Extracting nested dev_databases.zip ...")
      safe_extract_zip(nested_db_zip, resolved_root)
      nested_db_zip.unlink(missing_ok=True)
  finally:
    # Always delete the temporary downloaded zip so Drive quota isn't wasted.
    tmp_zip.unlink(missing_ok=True)

  verified = verify_bird_dataset(
      bird_dir,
      questions_filename=questions_filename,
      tables_filename=tables_filename,
      databases_subdir=databases_subdir,
  )
  return dataclasses.replace(verified, downloaded=True)


def run_colab_setup(
    bird_dir: pathlib.Path,
    download_bird: bool = True,
    bird_url: str = DEFAULT_BIRD_MINIDEV_URL,
    check_server: bool = False,
    local_backend: str = "ollama",
    gpu_runner: Callable[..., str] | None = None,
    download_fn: Callable[[str, pathlib.Path], int] | None = None,
) -> ColabSetupReport:
  """Runs full Colab/local GPU pre-flight verification and BIRD provisioning.

  Args:
    bird_dir: Local or Google Drive directory for BIRD Mini-Dev SQLite files.
    download_bird: Automatically download BIRD Mini-Dev when missing.
    bird_url: Official HTTPS URL for `minidev.zip`.
    check_server: When True, probes local loopback `/v1/models` readiness.
    local_backend: Local runtime slug (`'ollama'`, `'vllm'`, or `'llamacpp'`).
    gpu_runner: Optional injectable `nvidia-smi` runner for tests.
    download_fn: Optional injectable download callable for tests.

  Returns:
    Structured `ColabSetupReport` summarizing all checks.
  """
  # 1. Verify Python 3.11+ runtime requirement.
  py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
  py_ok = sys.version_info >= (3, 11)

  # 2. Check zero-cloud-spend lock status so GCP billing cannot trigger silently.
  env_provider = os.environ.get("ARGUS_LLM_PROVIDER", "").strip().lower()
  has_gcp_env = bool(
      os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
      or os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").strip()
  )
  zero_spend_locked = (env_provider == "local") or (not has_gcp_env)
  zero_spend_warn = (
      ""
      if zero_spend_locked
      else (
          "GCP env vars detected without ARGUS_LLM_PROVIDER=local; "
          "set `export ARGUS_LLM_PROVIDER=local` or always pass `--provider local`."
      )
  )

  # 3. Detect GPU VRAM and compute Gemma 4 recommendation.
  gpu_rec = detect_gpu_recommendation(runner=gpu_runner)

  # 4. Verify or download BIRD Mini-Dev SQLite split.
  ds_status = ensure_bird_minidev_dataset(
      bird_dir,
      download_if_missing=download_bird,
      download_url=bird_url,
      download_fn=download_fn,
  )

  # 5. Optionally probe local loopback GPU server readiness.
  srv_ready = False
  loaded: tuple[str, ...] = ()
  if check_server:
    try:
      preset = resolve_local_backend_preset(local_backend)
      loaded = discover_local_models(preset.chat_url, backend_hint=local_backend)
      srv_ready = len(loaded) > 0
    except (LLMAdapterAuthError, LLMAdapterTransportError):
      srv_ready = False
      loaded = ()

  return ColabSetupReport(
      python_version=py_ver,
      python_ok=py_ok,
      zero_spend_locked=zero_spend_locked,
      zero_spend_warning=zero_spend_warn,
      gpu=gpu_rec,
      dataset=ds_status,
      local_server_ready=srv_ready,
      loaded_models=loaded,
  )


def _build_parser() -> argparse.ArgumentParser:
  """Constructs CLI argument parser for `argus_sql.evaluation.colab_setup`."""
  # Configure BIRD target path, download toggle, server probe, and JSON output.
  parser = argparse.ArgumentParser(
      description="Verify Colab/local GPU environment and provision BIRD Mini-Dev."
  )
  parser.add_argument(
      "--bird-dir",
      type=pathlib.Path,
      required=True,
      help="Directory holding (or receiving) public BIRD Mini-Dev SQLite files.",
  )
  parser.add_argument(
      "--no-download",
      action="store_true",
      help="Verify only; fail instead of downloading BIRD Mini-Dev if missing.",
  )
  parser.add_argument(
      "--bird-url",
      type=str,
      default=DEFAULT_BIRD_MINIDEV_URL,
      help="Official HTTPS URL for the public BIRD Mini-Dev zip archive.",
  )
  # Optional loopback `/v1/models` health probe for running Ollama/vLLM servers.
  parser.add_argument(
      "--check-server",
      action="store_true",
      help="Also probe loopback `/v1/models` to confirm local Gemma 4 is serving.",
  )
  parser.add_argument(
      "--local-backend",
      choices=("ollama", "vllm", "llamacpp"),
      default="ollama",
      help="Backend runtime to probe when `--check-server` is set.",
  )
  parser.add_argument(
      "--json-out",
      type=pathlib.Path,
      default=None,
      help="Optional path to write machine-readable setup summary JSON.",
  )
  return parser


def main(argv: Sequence[str] | None = None) -> int:
  """CLI entrypoint executing Colab/local GPU setup and dataset verification.

  Args:
    argv: Optional CLI argument sequence.

  Returns:
    Exit code `0` when Python and BIRD Mini-Dev are ready, else `1`.
  """
  # Parse CLI arguments without mutating global root logging state in library mode.
  args = _build_parser().parse_args(argv)
  # Check disk space warning when downloading into a fresh folder.
  if not args.no_download and args.bird_dir.parent.exists():
    free_gb = shutil.disk_usage(args.bird_dir.parent).free / (1024**3)
    if free_gb < 3.0:
      sys.stderr.write(
          f"[WARN] Low free disk space ({free_gb:.1f} GiB); BIRD Mini-Dev needs ~2.5 GiB.\n"
      )

  # Execute full environment, GPU, zero-spend, and dataset provisioning checks.
  report = run_colab_setup(
      bird_dir=args.bird_dir,
      download_bird=not args.no_download,
      bird_url=args.bird_url,
      check_server=args.check_server,
      local_backend=args.local_backend,
  )

  # Print concise human-readable verification checklist to stdout.
  sys.stdout.write(
      f"[Setup] Python     : {report.python_version} "
      f"({'OK' if report.python_ok else 'FAIL: requires >= 3.11'})\n"
  )
  sys.stdout.write(
      f"[Setup] GPU        : {report.gpu.gpu_name} ({report.gpu.vram_mib} MiB)\n"
  )
  sys.stdout.write(
      f"[Setup] Gemma 4    : backend={report.gpu.recommended_backend} | "
      f"ollama={report.gpu.recommended_ollama_model} | "
      f"vllm={report.gpu.recommended_vllm_model} | "
      f"ctx={report.gpu.recommended_context_len}\n"
  )
  sys.stdout.write(
      f"[Setup] Zero-Spend : {'LOCKED' if report.zero_spend_locked else 'WARN: ' + report.zero_spend_warning}\n"
  )
  sys.stdout.write(
      f"[Setup] BIRD Split : {'READY' if report.dataset.ready else 'MISSING'} "
      f"({report.dataset.detail}) -> {report.dataset.bird_root} "
      f"[{report.dataset.questions_filename}]\n"
  )
  if args.check_server:
    sys.stdout.write(
        f"[Setup] Local LLM  : {'READY ' + str(report.loaded_models) if report.local_server_ready else 'NOT RUNNING YET'}\n"
    )

  # Persist optional JSON manifest so Colab notebook cells read exact resolved paths.
  if args.json_out is not None:
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(dataclasses.asdict(report), indent=2) + "\n",
        encoding="utf-8",
    )

  # Exit 0 strictly when both Python 3.11+ and BIRD Mini-Dev SQLite DBs are ready.
  return 0 if (report.python_ok and report.dataset.ready) else 1


if __name__ == "__main__":
  # Configure INFO progress logs strictly when invoked directly as a CLI script.
  logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
  sys.exit(main())
