"""CLI and orchestrator runner for component-level comparative benchmarks.

Executes Schema Linking, Metadata Catalog & Retrieval, Query Judging, and
Self-Correction benchmark harnesses across BIRD-SQL evaluation tasks,
aggregates empirical metrics, and formats publication-grade summary reports.
"""

import argparse
from collections.abc import Sequence
import json
import logging
import os
import pathlib
import sys
import time

from argus_sql.benchmarks.base_harness import BaseComponentHarness
from argus_sql.benchmarks.exceptions import BenchmarkError
from argus_sql.benchmarks.metadata_catalog_benchmark import MetadataCatalogBenchmark
from argus_sql.benchmarks.query_judging_benchmark import QueryJudgingBenchmark
from argus_sql.benchmarks.schema_linking_benchmark import SchemaLinkingBenchmark
from argus_sql.benchmarks.self_correction_benchmark import SelfCorrectionBenchmark
from argus_sql.benchmarks.types import BenchmarkRunConfig
from argus_sql.benchmarks.types import ComponentBenchmarkReport
from argus_sql.benchmarks.types import VariantResult

# Module-level logger following Google Python Style Guide conventions.
_LOGGER = logging.getLogger(__name__)


def _format_markdown_report(reports: Sequence[ComponentBenchmarkReport]) -> str:
  """Formats a sequence of component benchmark reports into a Markdown summary."""
  # Build structured markdown header establishing clean-room evaluation provenance.
  lines: list[str] = [
      "# Empirical Component Benchmark Results: BIRD-SQL Comparative Evaluation",
      "",
      "**Status**: Experimental Benchmark Matrix  ",
      "**Evaluation Backing**: Clean-Room Stratified BIRD Micro-Suite (Clean & Voice)  ",
      "**Execution Sandbox**: SQLite Read-Only Sandbox (mode=ro, C-Authorizer, Step Limits)  ",
      "",
      "---",
      "",
  ]

  # Format comparative tables for each evaluated component subsystem.
  for report in reports:
    lines.extend([
        f"## Component: {report.component_name}",
        "",
        report.description,
        "",
        "| Algorithmic Variant | EX Accuracy (%) | p50 Latency (ms) | Mean Tokens | Successful / Total |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    # Render quantitative performance rows for each algorithmic candidate.
    for v in report.variant_results:
      lines.append(
          f"| **{v.variant_name}** | {v.execution_accuracy:.1f}% | {v.p50_latency_ms:.2f} ms | "
          f"{v.mean_tokens_per_task:.1f} | {v.successful_tasks} / {v.total_tasks} |"
      )
    # Render definitive winner selection and scientific architectural rationale.
    lines.extend([
        "",
        f"**Definitive Winner**: `{report.winner_variant_id}`  ",
        f"**Selection Rationale**: {report.winner_rationale}",
        "",
        "---",
        "",
    ])

  return "\n".join(lines)


def _serialize_reports_to_dict(reports: Sequence[ComponentBenchmarkReport]) -> dict[str, object]:
  """Converts component benchmark reports into a JSON-serializable dictionary."""
  # Initialize root dictionary with timestamp and component containers.
  out: dict[str, object] = {
      "timestamp": time.time(),
      "components": {},
  }
  comps: dict[str, object] = {}
  for r in reports:
    # Serialize fine-grained metrics for each variant within the component.
    comps[r.component_name] = {
        "description": r.description,
        "winner_variant_id": r.winner_variant_id,
        "winner_rationale": r.winner_rationale,
        "variants": [
            {
                "variant_id": v.variant_id,
                "variant_name": v.variant_name,
                "execution_accuracy": v.execution_accuracy,
                "p50_latency_ms": v.p50_latency_ms,
                "mean_latency_ms": v.mean_latency_ms,
                "mean_tokens": v.mean_tokens_per_task,
                "successful_tasks": v.successful_tasks,
                "total_tasks": v.total_tasks,
                "metrics": v.metrics,
            }
            for v in r.variant_results
        ],
    }
  out["components"] = comps
  return out


class BenchmarkRunner:
  """Orchestrates multi-component benchmark executions and output formatting."""

  def __init__(self, config: BenchmarkRunConfig | None = None) -> None:
    """Initializes the benchmark runner with execution configuration.

    Args:
      config: Optional BenchmarkRunConfig tuning task volume and voice mode.
    """
    self._config = config or BenchmarkRunConfig()

  def run_component(self, component_name: str) -> ComponentBenchmarkReport:
    """Executes a single specified component benchmark harness.

    Args:
      component_name: Name of the component ('linking', 'metadata', 'judging', 'correction').

    Returns:
      ComponentBenchmarkReport compiling results and winner selection.

    Raises:
      BenchmarkError: If component_name is unrecognized.
    """
    # Normalize input component identifier to canonical lookup key.
    name_low = component_name.lower().strip()
    harness: BaseComponentHarness
    # Instantiate the dedicated single-responsibility benchmark harness.
    if name_low in ("linking", "schema_linking"):
      harness = SchemaLinkingBenchmark()
    elif name_low in ("metadata", "metadata_catalog"):
      harness = MetadataCatalogBenchmark()
    elif name_low in ("judging", "query_judging"):
      harness = QueryJudgingBenchmark()
    elif name_low in ("correction", "self_correction", "refinement"):
      harness = SelfCorrectionBenchmark()
    else:
      raise BenchmarkError(f"Unrecognized component benchmark: '{component_name}'")

    try:
      # Execute the benchmark suite with configured task volumes and parameters.
      _LOGGER.info("Starting benchmark for component '%s'", component_name)
      report = harness.run_benchmark(self._config)
      _LOGGER.info("Completed benchmark for component '%s' (Winner: %s)", component_name, report.winner_variant_id)
      return report
    finally:
      # Ensure all transient SQLite databases are cleanly detached and purged.
      harness.teardown()

  def run_all(self) -> tuple[ComponentBenchmarkReport, ...]:
    """Executes all four component benchmark harnesses in sequence.

    Returns:
      Tuple of ComponentBenchmarkReport instances across all four components.
    """
    reports: list[ComponentBenchmarkReport] = []
    # Run all 4 component benchmarks in deterministic order across components.
    for comp in ("linking", "metadata", "judging", "correction"):
      # Execute individual component harness safely within try/finally scope.
      rep = self.run_component(comp)
      reports.append(rep)
    return tuple(reports)

  def format_markdown(self, reports: Sequence[ComponentBenchmarkReport]) -> str:
    """Formats benchmark results into a publication-grade Markdown string.

    Args:
      reports: Sequence of ComponentBenchmarkReport instances.

    Returns:
      Markdown document string.
    """
    # Delegate to clean markdown renderer function.
    return _format_markdown_report(reports)

  def save_json(self, reports: Sequence[ComponentBenchmarkReport], output_path: pathlib.Path) -> None:
    """Saves serialized benchmark reports to a JSON file.

    Args:
      reports: Sequence of ComponentBenchmarkReport instances.
      output_path: Path to target output JSON file.
    """
    # Serialize benchmark objects into JSON-compatible nested dictionaries.
    data = _serialize_reports_to_dict(reports)
    # Ensure destination parent directory exists before writing report JSON.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    _LOGGER.info("Saved benchmark report JSON to %s", output_path)


def main(argv: Sequence[str] | None = None) -> int:
  """Main CLI entrypoint for running Argus-SQL component benchmarks.

  Args:
    argv: Optional sequence of command-line arguments.

  Returns:
    Exit code (0 on success, non-zero on failure).
  """
  # Parse CLI arguments supporting targeted component or full-suite runs.
  parser = argparse.ArgumentParser(description="Argus-SQL Component Benchmark Suite")
  parser.add_argument(
      "--component",
      type=str,
      default="all",
      choices=("all", "linking", "metadata", "judging", "correction"),
      help="Which component harness to run (default: all)",
  )
  parser.add_argument("--max-tasks", type=int, default=None, help="Optional cap on number of tasks to evaluate")
  parser.add_argument("--output-json", type=str, default=None, help="Optional path to write report JSON")
  parser.add_argument("--output-markdown", type=str, default=None, help="Optional path to write report Markdown")
  parser.add_argument("--no-voice", action="store_true", help="Disable spoken Voice-BIRD perturbations")

  args = parser.parse_args(argv)

  # Construct immutable configuration contract from parsed command-line flags.
  config = BenchmarkRunConfig(
      enable_voice_perturbations=not args.no_voice,
      max_tasks=args.max_tasks,
  )

  # Instantiate orchestrator runner with parsed configuration.
  runner = BenchmarkRunner(config)

  try:
    # Execute full benchmark suite or targeted single component.
    if args.component == "all":
      reports = runner.run_all()
    else:
      reports = (runner.run_component(args.component),)

    # Format Markdown summary and output to standard output for operator inspection.
    md_report = runner.format_markdown(reports)
    print(md_report)

    # Optionally persist Markdown report to requested filesystem destination.
    if args.output_markdown:
      md_path = pathlib.Path(args.output_markdown)
      md_path.parent.mkdir(parents=True, exist_ok=True)
      md_path.write_text(md_report, encoding="utf-8")

    # Optionally persist structured JSON telemetry for automated downstream analysis.
    if args.output_json:
      runner.save_json(reports, pathlib.Path(args.output_json))

    return 0
  except Exception as err:
    # Catch top-level execution errors and exit cleanly with failure code.
    _LOGGER.error("Benchmark runner failed: %s", err)
    return 1


if __name__ == "__main__":
  sys.exit(main())
