"""Hermetic unit tests for Colab GPU environment verification & BIRD downloader.

Tests GPU VRAM tier recommendations, HTTPS-only URL validation, Zip-Slip /
symlink / zip-bomb extraction defenses, automatic download + nested archive
unpacking (`minidev/MINIDEV/` + `dev_databases.zip`), zero-spend env warnings,
and CLI JSON output without touching external networks.
"""

import json
import pathlib
import sqlite3
import tempfile
import unittest
from unittest import mock
import zipfile

from argus_sql.evaluation.colab_setup import detect_gpu_recommendation
from argus_sql.evaluation.colab_setup import ensure_bird_minidev_dataset
from argus_sql.evaluation.colab_setup import main as colab_setup_main
from argus_sql.evaluation.colab_setup import recommend_gemma4_for_vram
from argus_sql.evaluation.colab_setup import run_colab_setup
from argus_sql.evaluation.colab_setup import safe_extract_zip
from argus_sql.evaluation.colab_setup import validate_https_download_url
from argus_sql.evaluation.exceptions import BenchmarkDatasetError


def _build_synthetic_minidev_zip(zip_path: pathlib.Path) -> None:
  """Builds a realistic nested `minidev/MINIDEV/` zip containing `dev_databases.zip`."""
  with tempfile.TemporaryDirectory() as stage_dir:
    stage = pathlib.Path(stage_dir)
    # Materialize a clean-room 1-table SQLite DB and close handle explicitly.
    sqlite_file = stage / "demo.sqlite"
    conn = sqlite3.connect(sqlite_file)
    try:
      conn.execute("CREATE TABLE schools (id INTEGER PRIMARY KEY, county TEXT)")
      conn.execute("INSERT INTO schools VALUES (1, 'Alameda')")
      conn.commit()
    finally:
      conn.close()

    # Bundle `dev_databases/demo/demo.sqlite` into a nested `dev_databases.zip`.
    nested_db_zip = stage / "dev_databases.zip"
    with zipfile.ZipFile(nested_db_zip, "w") as db_zf:
      db_zf.write(sqlite_file, arcname="dev_databases/demo/demo.sqlite")

    # Write BIRD-formatted schema and question payloads into `minidev/MINIDEV/`.
    tables_json = json.dumps([{
        "db_id": "demo",
        "table_names_original": ["schools"],
        "column_names_original": [[-1, "*"], [0, "id"], [0, "county"]],
        "column_types": ["text", "integer", "text"],
        "primary_keys": [1],
        "foreign_keys": [],
    }])
    questions_json = json.dumps([{
        "question_id": 1,
        "db_id": "demo",
        "question": "How many schools are in Alameda?",
        "evidence": "",
        "SQL": "SELECT COUNT(*) FROM schools WHERE county = 'Alameda'",
        "difficulty": "simple",
    }])
    # Write outer archive matching upstream `minidev.zip` wrapper layout.
    with zipfile.ZipFile(zip_path, "w") as outer_zf:
      outer_zf.writestr("minidev/MINIDEV/dev_tables.json", tables_json)
      outer_zf.writestr("minidev/MINIDEV/mini_dev_sqlite.json", questions_json)
      outer_zf.write(nested_db_zip, arcname="minidev/MINIDEV/dev_databases.zip")
      # Include macOS metadata junk to verify clean filtering during extraction.
      outer_zf.writestr("__MACOSX/._junk", b"ignored")


class ColabSetupTest(unittest.TestCase):
  """Tests Colab pre-flight verification, GPU selection, and safe BIRD setup."""

  def test_gpu_vram_tiers_select_expected_gemma4_profiles(self) -> None:
    """T4, L4, A100, and CPU-only hosts map to safe Gemma 4 VRAM profiles."""
    # Free Colab T4 (15 GiB): Ollama Q4 `gemma4:e4b` leaves headroom for 32K ctx.
    t4 = detect_gpu_recommendation(runner=lambda _cmd: "Tesla T4, 15360 MiB\n")
    self.assertEqual(t4.recommended_backend, "ollama")
    self.assertEqual(t4.recommended_ollama_model, "gemma4:e4b")
    self.assertEqual(t4.recommended_context_len, 32_768)

    # Colab L4 (24 GiB): Ollama Q4 `gemma4:26b` MoE (4B active) fits cleanly.
    l4 = recommend_gemma4_for_vram("NVIDIA L4", 23_034)
    self.assertEqual(l4.recommended_backend, "ollama")
    self.assertEqual(l4.recommended_ollama_model, "gemma4:26b")

    # Colab A100 80 GiB: full BF16 vLLM `google/gemma-4-26B-A4B-it` MoE.
    a100 = recommend_gemma4_for_vram("NVIDIA A100-SXM4-80GB", 81_920)
    self.assertEqual(a100.recommended_backend, "vllm")
    self.assertEqual(a100.recommended_vllm_model, "google/gemma-4-26B-A4B-it")
    self.assertEqual(a100.recommended_context_len, 32_768)

    # Missing `nvidia-smi` degrades gracefully to CPU-only fallback without crashing.
    def _missing_smi(_cmd: list[str]) -> str:
      """Simulates absent `nvidia-smi` binary on CPU-only machines."""
      raise FileNotFoundError("nvidia-smi not found")

    cpu = detect_gpu_recommendation(runner=_missing_smi)
    self.assertEqual(cpu.vram_mib, 0)
    self.assertIn("CPU-only", cpu.gpu_name)

  def test_https_url_validation_and_zip_slip_bomb_defenses(self) -> None:
    """Plain HTTP URLs, Zip-Slip paths, symlinks, and zip bombs fail closed."""
    # HTTPS download URLs pass; plaintext HTTP and file schemes raise ValueError.
    self.assertTrue(
        validate_https_download_url("https://example.org/minidev.zip").startswith(
            "https://"
        )
    )
    for bad_url in (
        "http://example.org/minidev.zip",
        "file:///tmp/minidev.zip",
        "https://0.0.0.0/minidev.zip",
    ):
      with self.assertRaises(ValueError):
        validate_https_download_url(bad_url)

    with tempfile.TemporaryDirectory() as tmp_dir:
      root = pathlib.Path(tmp_dir)
      # Zip-Slip `../escape.txt` payload must raise BenchmarkDatasetError.
      slip_zip = root / "slip.zip"
      with zipfile.ZipFile(slip_zip, "w") as zf:
        zf.writestr("../escape.txt", "owned")
      with self.assertRaises(BenchmarkDatasetError):
        safe_extract_zip(slip_zip, root / "out_slip")

      # Symlink entry encoded in POSIX Unix mode bits (`0o120777`) must be blocked.
      sym_zip = root / "symlink.zip"
      with zipfile.ZipFile(sym_zip, "w") as zf:
        info = zipfile.ZipInfo("evil_link")
        info.external_attr = 0o120777 << 16
        zf.writestr(info, "/etc/passwd")
      with self.assertRaises(BenchmarkDatasetError):
        safe_extract_zip(sym_zip, root / "out_sym")

      # Uncompressed byte bomb exceeding ceiling must abort extraction immediately.
      bomb_zip = root / "bomb.zip"
      with zipfile.ZipFile(bomb_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("big.txt", b"A" * 4096)
      with self.assertRaises(BenchmarkDatasetError):
        safe_extract_zip(bomb_zip, root / "out_bomb", max_uncompressed_bytes=1024)

  def test_auto_downloads_nested_minidev_and_skips_on_second_run(self) -> None:
    """Missing BIRD downloads/unpacks once; subsequent runs skip download."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      root = pathlib.Path(tmp_dir)
      bird_dir = root / "bird_mini_dev"
      downloads = 0

      def _fake_download(url: str, dest: pathlib.Path) -> int:
        """Writes a synthetic nested `minidev.zip` without opening sockets."""
        nonlocal downloads
        downloads += 1
        self.assertTrue(url.startswith("https://"))
        _build_synthetic_minidev_zip(dest)
        return dest.stat().st_size

      # First run downloads, unpacks `minidev/MINIDEV/` + `dev_databases.zip`, verifies.
      first = ensure_bird_minidev_dataset(
          bird_dir, download_if_missing=True, download_fn=_fake_download
      )
      self.assertTrue(first.ready)
      self.assertTrue(first.downloaded)
      self.assertEqual(downloads, 1)
      self.assertEqual(first.task_count, 1)
      self.assertEqual(first.database_count, 1)
      self.assertEqual(first.questions_filename, "mini_dev_sqlite.json")
      # Temporary archive and nested `dev_databases.zip` are cleaned up automatically.
      self.assertFalse((bird_dir / ".minidev_download.zip").exists())

      # Second run finds verified dataset on disk and skips download completely.
      second = ensure_bird_minidev_dataset(
          bird_dir, download_if_missing=True, download_fn=_fake_download
      )
      self.assertTrue(second.ready)
      self.assertFalse(second.downloaded)
      self.assertEqual(downloads, 1)

  def test_run_colab_setup_zero_spend_warning_and_cli_json_manifest(self) -> None:
    """Detects unlocked GCP env vars and exports machine-readable JSON manifest."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      root = pathlib.Path(tmp_dir)
      bird_dir = root / "bird"
      json_out = root / "setup_report.json"

      def _fake_download(_url: str, dest: pathlib.Path) -> int:
        """Stages synthetic BIRD zip into destination path."""
        _build_synthetic_minidev_zip(dest)
        return dest.stat().st_size

      # Unlocked GCP project env triggers explicit zero-spend lock warning.
      with mock.patch.dict(
          "os.environ", {"GOOGLE_CLOUD_PROJECT": "demo-billed-proj"}, clear=True
      ):
        rep_warn = run_colab_setup(
            bird_dir,
            download_bird=True,
            gpu_runner=lambda _c: "Tesla T4, 15360 MiB\n",
            download_fn=_fake_download,
        )
        self.assertFalse(rep_warn.zero_spend_locked)
        self.assertIn("ARGUS_LLM_PROVIDER=local", rep_warn.zero_spend_warning)
        self.assertTrue(rep_warn.dataset.ready)

      # With `ARGUS_LLM_PROVIDER=local`, CLI exits 0 and writes clean JSON manifest.
      with mock.patch.dict(
          "os.environ", {"ARGUS_LLM_PROVIDER": "local"}, clear=True
      ):
        rc = colab_setup_main([
            "--bird-dir",
            str(bird_dir),
            "--no-download",
            "--json-out",
            str(json_out),
        ])
      self.assertEqual(rc, 0)
      manifest = json.loads(json_out.read_text(encoding="utf-8"))
      self.assertTrue(manifest["zero_spend_locked"])
      self.assertTrue(manifest["dataset"]["ready"])
      self.assertEqual(manifest["dataset"]["task_count"], 1)


if __name__ == "__main__":
  unittest.main()
