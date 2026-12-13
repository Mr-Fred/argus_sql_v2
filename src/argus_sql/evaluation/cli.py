"""CLI runner for Argus-SQL diagnostic ablations and public BIRD-SQL splits.

Supports two reproducible modes:
1. `--mode diagnostic`: Materializes the clean-room Mini-BIRD & Voice-BIRD
   databases in a temporary directory, runs controlled operator baselines
   (`B0_RawDDL`..`B4_LLMJudge`) + `Argus-SQL` + 5 ablations, and writes LaTeX
   tables + JSON metrics.
2. `--mode bird`: Evaluates `B0_RawDDL`..`B4_LLMJudge` + `Argus-SQL` on an
   external public BIRD-SQL split (`dev.json` / `mini_dev_sqlite.json`).
"""

import argparse
from collections.abc import Sequence
import pathlib
import sys
import tempfile

from argus_sql.adapters.client_factory import build_intent_llm_client
from argus_sql.adapters.client_factory import build_live_llm_client
from argus_sql.adapters.deterministic_synthesizer import SchemaGuidedDiagnosticSynthesizer
from argus_sql.cloud_patterns.cloud_pattern_pipelines import build_cloud_pattern_systems
from argus_sql.evaluation.bird_loader import load_bird_split
from argus_sql.evaluation.bird_loader import perturb_task_for_voice
from argus_sql.evaluation.bird_loader import resolve_bird_root
from argus_sql.evaluation.bird_metrics import compute_mcnemar_p_value
from argus_sql.evaluation.feedback_triage import export_feedback_artifacts
from argus_sql.evaluation.latex_exporter import escape_latex_text
from argus_sql.evaluation.latex_exporter import render_clean_rigor_latex_table
from argus_sql.evaluation.latex_exporter import render_comparative_latex_table
from argus_sql.evaluation.latex_exporter import serialize_reports_to_json
from argus_sql.evaluation.live_checkpoint import LiveRunCheckpointer
from argus_sql.evaluation.live_checkpoint import resolve_checkpoint_path
from argus_sql.evaluation.live_checkpoint import select_stratified_bird_tasks
from argus_sql.evaluation.mini_bird_databases import materialize_mini_bird_databases
from argus_sql.evaluation.mini_bird_suite import build_ablation_systems
from argus_sql.evaluation.mini_bird_suite import build_comparative_systems
from argus_sql.evaluation.mini_bird_suite import build_main_systems
from argus_sql.evaluation.mini_bird_suite import build_mini_bird_clean_tasks
from argus_sql.evaluation.mini_bird_suite import build_synthesized_argus_system
from argus_sql.evaluation.mini_bird_suite import build_voice_bird_tasks
from argus_sql.evaluation.mini_bird_suite import run_benchmark_suite
from argus_sql.evaluation.types import BenchmarkSuiteReport
from argus_sql.pipelines.argus_pipeline import ArgusSQLPipeline
from argus_sql.pipelines.types import ArgusAblationConfig
from argus_sql.pipelines.types import NL2SQLPipeline
from argus_sql.sandbox.sqlite_sandbox import SQLiteReadOnlySandbox
from argus_sql.sandbox.types import SandboxPolicy


def _write_confined_output(
    out_root: pathlib.Path, filename: str, content: str
) -> pathlib.Path:
  """Writes `content` safely inside `out_root` after traversal validation."""
  # Resolve destination boundary before touching disk to block path traversal.
  resolved_root = out_root.resolve()
  resolved_root.mkdir(parents=True, exist_ok=True)
  target = (resolved_root / filename).resolve()
  if not target.is_relative_to(resolved_root):
    raise ValueError("Refusing to write outside configured output directory.")
  target.write_text(content, encoding="utf-8", newline="\n")
  return target


def _print_suite_summaries(
    clean_rep: BenchmarkSuiteReport, voice_rep: BenchmarkSuiteReport
) -> None:
  """Prints Clean/Voice leaderboard rows and paired McNemar p-values."""
  # Emit Clean text split accuracy, R-VES, and mean token metrics first.
  for s in clean_rep.summaries:
    sys.stdout.write(
        f"[Clean] {s.system_name:26s} | EX={s.ex_overall:5.1f}% | "
        f"R-VES={s.r_ves_overall:5.1f} | Tok={s.mean_tokens:5.0f}\n"
    )
  # Emit spoken Voice-BIRD ASR-perturbed split metrics for side-by-side comparison.
  for s in voice_rep.summaries:
    sys.stdout.write(
        f"[Voice] {s.system_name:26s} | EX={s.ex_overall:5.1f}% | "
        f"R-VES={s.r_ves_overall:5.1f} | Tok={s.mean_tokens:5.0f}\n"
    )
  # Compute exact two-sided McNemar p-values against B3 and B4 baselines.
  clean_recs = dict(clean_rep.records_by_system)
  voice_recs = dict(voice_rep.records_by_system)
  for target_sys in ("Synthesized Argus-SQL", "Argus-SQL"):
    if target_sys not in clean_recs or target_sys not in voice_recs:
      continue
    joint_target = clean_recs[target_sys] + voice_recs[target_sys]
    for base_id in ("B3_ValueMajorityVote", "B4_LLMJudge", "Legacy Argus-SQL"):
      if base_id in clean_recs and base_id in voice_recs and base_id != target_sys:
        joint_base = clean_recs[base_id] + voice_recs[base_id]
        p_joint = compute_mcnemar_p_value(joint_base, joint_target)
        p_voice = compute_mcnemar_p_value(
            voice_recs[base_id], voice_recs[target_sys]
        )
        sys.stdout.write(
            f"[Stats] McNemar ({target_sys} vs {base_id}): "
            f"Joint={p_joint:.2e} (N={len(joint_target)}), Voice={p_voice:.2e}\n"
        )


def _build_arg_parser() -> argparse.ArgumentParser:
  """Constructs CLI argument parser for diagnostic and live BIRD modes."""
  # Configure mode selection, BIRD split locations, and provider flags.
  parser = argparse.ArgumentParser(
      description="Argus-SQL Comparative Benchmark & Ablation Runner."
  )
  parser.add_argument("--mode", choices=("diagnostic", "bird"), default="diagnostic")
  # Public BIRD-SQL / Mini-Dev dataset path and split filename parameters.
  parser.add_argument("--bird-dir", type=pathlib.Path, default=None)
  parser.add_argument("--questions-filename", type=str, default="dev.json")
  parser.add_argument("--tables-filename", type=str, default="dev_tables.json")
  parser.add_argument("--databases-subdir", type=str, default="dev_databases")
  # Live LLM adapter routing (Vertex AI, OpenAI, or zero-spend local GPU).
  parser.add_argument(
      "--provider", choices=("auto", "openai", "vertex", "local"), default="auto"
  )
  # Local GPU runtime flags (vLLM, Ollama, llama.cpp over strict loopback).
  parser.add_argument(
      "--local-backend",
      choices=("vllm", "ollama", "llamacpp"),
      default="vllm",
      help="Local GPU serving runtime when `--provider local` (default: vllm).",
  )
  parser.add_argument(
      "--local-timeout-sec",
      type=float,
      default=0.0,
      help="Per-request HTTP read timeout (seconds) for `--provider local` (0=preset/env).",
  )
  parser.add_argument(
      "--local-max-concurrency",
      type=int,
      default=0,
      help="Override parallel batch concurrency for `--provider local` (0=preset).",
  )
  parser.add_argument(
      "--local-thinking-control",
      action="store_true",
      help="Forward `chat_template_kwargs.enable_thinking` to vLLM reasoning models.",
  )
  parser.add_argument(
      "--probe-local-server",
      action="store_true",
      help="Verify `/v1/models` reachability before running `--provider local`.",
  )
  parser.add_argument("--gcp-project", type=str, default=None)
  parser.add_argument("--gcp-location", type=str, default=None)
  parser.add_argument("--model", type=str, default="auto")
  parser.add_argument(
      "--intent-model",
      type=str,
      default="off",
      help="Optional Stage 1 flash-lite intent model ('off', 'auto', or slug).",
  )
  parser.add_argument(
      "--endpoint-url",
      type=str,
      default=None,
      help="Explicit OpenAI-compatible chat URL (defaults by selected provider).",
  )
  # Execution subsetting, checkpoint invalidation, and confined output paths.
  parser.add_argument("--only-argus", action="store_true")
  parser.add_argument(
      "--only-synthesized",
      action="store_true",
      help="Evaluate only Synthesized Argus-SQL on live BIRD endpoints.",
  )
  parser.add_argument(
      "--clean-only",
      action="store_true",
      help="Evaluate only the Clean split (skip Voice split to halve LLM cost).",
  )
  parser.add_argument("--stratified", action="store_true")
  parser.add_argument(
      "--checkpoint-dir", type=pathlib.Path, default=pathlib.Path("results/live_runs")
  )
  # Selective checkpoint eviction avoids re-billing unchanged baseline runs.
  parser.add_argument("--recompute-argus", action="store_true")
  parser.add_argument("--recompute-systems", type=str, default="")
  parser.add_argument("--fresh-checkpoint", action="store_true")
  # Confined output directories for LaTeX tables, JSON metrics, and bundles.
  parser.add_argument(
      "--latex-out-dir", type=pathlib.Path, default=pathlib.Path("paper/tables")
  )
  parser.add_argument("--json-out-dir", type=pathlib.Path, default=pathlib.Path("results"))
  parser.add_argument(
      "--feedback-out-dir", type=pathlib.Path, default=pathlib.Path("results/feedback")
  )
  parser.add_argument("--limit", type=int, default=0)
  parser.add_argument("--task-concurrency", type=int, default=8)
  # Comparative evaluation option: include synthesized enterprise architecture.
  parser.add_argument(
      "--include-synthesized",
      action="store_true",
      help="Include newly synthesized Argus-SQL alongside legacy baselines.",
  )
  # Phase B (RQ3) option: evaluate zero-leakage cloud-context emulation arms.
  parser.add_argument(
      "--include-cloud-patterns",
      action="store_true",
      help="Evaluate RQ3 zero-leakage cloud-context emulation arms + Synthesized Argus-SQL.",
  )
  return parser


def main(argv: Sequence[str] | None = None) -> int:
  """Executes diagnostic or BIRD-SQL evaluations and exports LaTeX & JSON.

  Args:
    argv: Optional CLI argument sequence.

  Returns:
    Exit code 0 upon completion.
  """
  # Parse CLI arguments from `argv` or `sys.argv[1:]`.
  args = _build_arg_parser().parse_args(argv)

  # Hermetic Clean-Room Diagnostic Mode (`Mini-BIRD` + `Voice-BIRD` splits).
  if args.mode == "diagnostic":
    # Materialize ephemeral SQLite fixtures inside an auto-cleaned temp dir.
    with tempfile.TemporaryDirectory() as tmp_db_dir:
      db_root = pathlib.Path(tmp_db_dir)
      schemas, sqlite_paths = materialize_mini_bird_databases(db_root)
      sandbox = SQLiteReadOnlySandbox(SandboxPolicy(allowed_db_root=db_root))
      synth = SchemaGuidedDiagnosticSynthesizer()

      # Build paired 24 clean text queries and 24 spoken ASR utterances.
      clean_tasks = build_mini_bird_clean_tasks()
      voice_tasks = build_voice_bird_tasks()

      # 1. Run controlled operator baselines (B0..B4) vs Argus-SQL.
      # Comparative invariant: evaluate synthesized enterprise system when requested.
      if args.include_synthesized:
        main_pipes = build_comparative_systems(
            synth, sandbox, schemas=schemas, sqlite_paths=sqlite_paths
        )
      else:
        main_pipes = build_main_systems(synth, sandbox)
      main_clean = run_benchmark_suite(
          "Mini-BIRD Clean", clean_tasks, main_pipes, schemas, sqlite_paths, sandbox
      )
      main_voice = run_benchmark_suite(
          "Voice-BIRD Spoken", voice_tasks, main_pipes, schemas, sqlite_paths, sandbox
      )

      # 2. Run Leave-One-Out Component Ablation Study.
      abl_pipes = build_ablation_systems(synth, sandbox)
      abl_clean = run_benchmark_suite(
          "Ablation Clean", clean_tasks, abl_pipes, schemas, sqlite_paths, sandbox
      )
      abl_voice = run_benchmark_suite(
          "Ablation Voice", voice_tasks, abl_pipes, schemas, sqlite_paths, sandbox
      )

      # Render booktabs LaTeX fragments included directly by `paper/main.tex`.
      main_tex = render_comparative_latex_table(
          main_clean,
          main_voice,
          caption=(
              "Controlled diagnostic evaluation on Mini-BIRD (24 clean relational "
              "queries) and Voice-BIRD (24 spoken ASR-perturbed utterances) across "
              "controlled backbone-matched operator baselines (B0--B4) and Argus-SQL."
          ),
          label="tab:diagnostic_main",
      )
      abl_tex = render_comparative_latex_table(
          abl_clean,
          abl_voice,
          caption=(
              "Leave-one-out component ablation study of Argus-SQL across Clean "
              "and Voice-BIRD diagnostic splits, isolating each module's impact "
              "on Execution Accuracy (EX), R-VES, and prompt token budget."
          ),
          label="tab:diagnostic_ablation",
      )
      # Persist publication-ready booktabs LaTeX tables and raw JSON traces.
      _write_confined_output(args.latex_out_dir, "diagnostic_main.tex", main_tex)
      _write_confined_output(
          args.latex_out_dir, "diagnostic_ablation.tex", abl_tex
      )
      _write_confined_output(
          args.json_out_dir,
          "diagnostic_benchmark.json",
          serialize_reports_to_json((main_clean, main_voice, abl_clean, abl_voice)),
      )
      # Print final summary table and exact paired McNemar statistical tests.
      _print_suite_summaries(main_clean, main_voice)
    return 0

  # Live public BIRD-SQL / BIRD Mini-Dev evaluation mode (`--mode bird`).
  if args.bird_dir is None:
    sys.stderr.write("[ERROR] `--bird-dir` is required when `--mode bird`.\n")
    return 1
  if args.limit < 0:
    sys.stderr.write("[ERROR] `--limit` must be >= 0.\n")
    return 1

  # Load official BIRD questions, schema graphs, and SQLite file paths.
  tasks, schemas, sqlite_paths = load_bird_split(
      args.bird_dir,
      questions_filename=args.questions_filename,
      tables_filename=args.tables_filename,
      databases_subdir=args.databases_subdir,
  )
  # Filter to materialized `.sqlite` files BEFORE slicing `--limit` so partial
  # downloads or stratified slices evaluate across available databases.
  tasks = tuple(t for t in tasks if t.db_id in sqlite_paths)
  if args.limit > 0:
    tasks = (
        select_stratified_bird_tasks(tasks, args.limit)
        if args.stratified
        else tasks[: args.limit]
    )
  # Generate paired spoken ASR-perturbed Voice-BIRD tasks for robustness eval.
  voice_tasks = tuple(perturb_task_for_voice(t) for t in tasks)

  # Confine sandbox execution strictly to `<resolved_bird_root>/<databases_subdir>`.
  resolved_bird = resolve_bird_root(
      args.bird_dir, tables_filename=args.tables_filename
  )
  db_root = (resolved_bird / args.databases_subdir).resolve()
  sandbox = SQLiteReadOnlySandbox(SandboxPolicy(allowed_db_root=db_root))
  # Initialize batch client (local loopback GPU, Vertex Gemini, or OpenAI).
  llm_client = build_live_llm_client(
      provider=args.provider,
      model_name=args.model,
      endpoint_url=args.endpoint_url,
      gcp_project=args.gcp_project,
      gcp_location=args.gcp_location,
      local_backend=args.local_backend,
      local_max_concurrency=(
          args.local_max_concurrency if args.local_max_concurrency > 0 else None
      ),
      local_timeout_sec=(
          args.local_timeout_sec if args.local_timeout_sec > 0.0 else None
      ),
      local_thinking_control=(True if args.local_thinking_control else None),
      probe_local_server=args.probe_local_server,
  )
  model_label = str(getattr(llm_client, "model_name", args.model))
  provider_label = str(getattr(llm_client, "provider_name", args.provider))

  # Initialize persistent per-task JSONL checkpointer in `results/live_runs/`.
  ckpt_path = resolve_checkpoint_path(
      args.checkpoint_dir,
      split_name=args.questions_filename,
      provider=provider_label,
      model_label=model_label,
      limit=args.limit,
      stratified=args.stratified,
  )
  checkpointer = LiveRunCheckpointer(ckpt_path)
  # Apply full reset or selective system cache eviction prior to execution.
  if args.fresh_checkpoint:
    checkpointer.clear_all()
  else:
    if args.recompute_argus:
      checkpointer.invalidate_system("Argus-SQL")
      if args.include_synthesized or args.only_synthesized:
        checkpointer.invalidate_system("Synthesized Argus-SQL")
        checkpointer.invalidate_system("Legacy Argus-SQL")
    for sys_id in (s.strip() for s in args.recompute_systems.split(",") if s.strip()):
      checkpointer.invalidate_system(sys_id)

  # Optionally construct lightweight Stage 1 intent extractor.
  intent_llm = (
      build_intent_llm_client(
          provider=args.provider,
          model_name=args.intent_model,
          endpoint_url=args.endpoint_url,
          gcp_project=args.gcp_project,
          gcp_location=args.gcp_location,
          fallback_to_none=True,
          local_backend=args.local_backend,
          local_max_concurrency=(
              args.local_max_concurrency if args.local_max_concurrency > 0 else None
          ),
          local_timeout_sec=(
              args.local_timeout_sec if args.local_timeout_sec > 0.0 else None
          ),
      )
      if args.intent_model.strip().lower() != "off"
      else None
  )

  # Pre-filter schemas/paths to active slice databases so catalog hydration
  # runs strictly once upfront on databases actually queried in this run.
  active_db_ids = {t.db_id for t in tasks}
  active_schemas = {
      db_id: schemas[db_id] for db_id in active_db_ids if db_id in schemas
  }
  active_paths = {
      db_id: sqlite_paths[db_id]
      for db_id in active_db_ids
      if db_id in sqlite_paths
  }

  # Route between cloud-pattern arms (RQ3), Synthesized Argus, or full ladder.
  if args.include_cloud_patterns:
    # Build zero-leakage LOQO verified query pool from the materialized split.
    pipes = build_cloud_pattern_systems(
        llm=llm_client,
        sandbox=sandbox,
        verified_pool=tasks,
        schemas=active_schemas,
        sqlite_paths=active_paths,
        intent_llm=intent_llm,
        judge_llm=llm_client,
    )
  elif args.only_synthesized:
    pipes = (
        build_synthesized_argus_system(
            llm_client,
            sandbox,
            schemas=active_schemas,
            sqlite_paths=active_paths,
            intent_llm=intent_llm,
            judge_llm=llm_client,
        ),
    )
  elif args.only_argus and args.include_synthesized:
    pipes = (
        ArgusSQLPipeline(
            llm_client,
            sandbox,
            ArgusAblationConfig(system_name="Legacy Argus-SQL"),
            intent_llm=intent_llm,
        ),
        build_synthesized_argus_system(
            llm_client,
            sandbox,
            schemas=active_schemas,
            sqlite_paths=active_paths,
            intent_llm=intent_llm,
            judge_llm=llm_client,
        ),
    )
  elif args.only_argus:
    pipes = (
        ArgusSQLPipeline(
            llm_client,
            sandbox,
            ArgusAblationConfig(system_name="Argus-SQL"),
            intent_llm=intent_llm,
        ),
    )
  elif args.include_synthesized:
    pipes = build_comparative_systems(
        llm_client,
        sandbox,
        schemas=active_schemas,
        sqlite_paths=active_paths,
        intent_llm=intent_llm,
        judge_llm=llm_client,
    )
  else:
    pipes = build_main_systems(llm_client, sandbox, intent_llm=intent_llm)
  # Execute Clean split and optionally spoken Voice split (skip with --clean-only).
  clean_rep = run_benchmark_suite(
      "BIRD-Dev Clean",
      tasks,
      pipes,
      schemas,
      sqlite_paths,
      sandbox,
      max_workers=args.task_concurrency,
      checkpointer=checkpointer,
  )
  if args.clean_only:
    voice_rep = BenchmarkSuiteReport("Voice-Omitted", (), ())
    export_suites: tuple[BenchmarkSuiteReport, ...] = (clean_rep,)
  else:
    voice_rep = run_benchmark_suite(
        "BIRD-Dev Voice",
        voice_tasks,
        pipes,
        schemas,
        sqlite_paths,
        sandbox,
        max_workers=args.task_concurrency,
        checkpointer=checkpointer,
    )
    export_suites = (clean_rep, voice_rep)
  # Render publication-ready booktabs LaTeX table (`bird_live.tex`) and JSON.
  safe_model_tex = escape_latex_text(model_label)
  bird_tex = render_comparative_latex_table(
      clean_rep,
      voice_rep,
      caption=f"Live BIRD-SQL evaluation using {safe_model_tex}.",
      label="tab:bird_live",
  )
  # Emit Clean-Dev rigor booktabs table alongside comparative table.
  triage_target = (
      "Synthesized Argus-SQL"
      if (
          args.only_synthesized
          or args.include_synthesized
          or args.include_cloud_patterns
      )
      else "Argus-SQL"
  )
  rigor_tex = render_clean_rigor_latex_table(
      clean_rep,
      caption=f"Clean BIRD-SQL rigor evaluation using {safe_model_tex}.",
      label="tab:bird_clean_rigor",
      target_system=triage_target,
  )
  # Confine output artifacts strictly within configured output directories.
  _write_confined_output(args.latex_out_dir, "bird_live.tex", bird_tex)
  _write_confined_output(args.latex_out_dir, "bird_clean_rigor.tex", rigor_tex)
  _write_confined_output(
      args.json_out_dir,
      "bird_live_benchmark.json",
      serialize_reports_to_json(export_suites),
  )
  # Emit sanitized, SHA-256-signed feedback bundle for split-env round-tripping.
  bundle_file, triage_file = export_feedback_artifacts(
      out_dir=args.feedback_out_dir,
      suites=export_suites,
      provider=provider_label,
      model_label=model_label,
      split_name=args.questions_filename,
      target_system=triage_target,
  )
  sys.stdout.write(
      f"[Feedback] Exported clean-room bundle: {bundle_file.name} & "
      f"{triage_file.name}\n"
  )
  # Print leaderboard summary rows and paired McNemar significance to stdout.
  _print_suite_summaries(clean_rep, voice_rep)
  return 0


if __name__ == "__main__":
  sys.exit(main())
