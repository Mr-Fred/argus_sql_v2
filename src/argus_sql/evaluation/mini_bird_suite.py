"""Batch benchmark suite runner for Mini-BIRD, Voice-BIRD, and BIRD-SQL splits.

Evaluates comparative NL2SQL pipelines over shared per-database 3-gram cell
value caches and produces aggregated `BenchmarkSuiteReport` objects.
"""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import pathlib

from argus_sql.adapters.types import BatchLLMPort
from argus_sql.contracts.types import DatabaseSchema
from argus_sql.contracts.types import ExecutionOutcome
from argus_sql.contracts.types import NLQueryTask
from argus_sql.evaluation.bird_metrics import evaluate_prediction
from argus_sql.evaluation.bird_metrics import summarize_system_records
from argus_sql.evaluation.exceptions import BenchmarkDatasetError
from argus_sql.evaluation.live_checkpoint import LiveRunCheckpointer
# Re-export task builders so callers importing from `mini_bird_suite` work seamlessly.
from argus_sql.evaluation.mini_bird_tasks import build_mini_bird_clean_tasks
from argus_sql.evaluation.mini_bird_tasks import build_voice_bird_tasks
from argus_sql.evaluation.types import BenchmarkSuiteReport
from argus_sql.evaluation.types import SystemEvalSummary
from argus_sql.evaluation.types import TaskEvalRecord
from argus_sql.linking.hybrid_grain_linker import HybridGrainLinker
from argus_sql.linking.value_retriever import CellValueRetriever
from argus_sql.metadata.catalog_manager import EnterpriseCatalogManager
from argus_sql.pipelines.argus_pipeline import ArgusSQLPipeline
from argus_sql.pipelines.baseline_pipelines import EnrichedMDDLPipeline
from argus_sql.pipelines.baseline_pipelines import EnrichedMDDLThinkPipeline
from argus_sql.pipelines.baseline_pipelines import ExecRefinerPipeline
from argus_sql.pipelines.baseline_pipelines import LLMJudgePipeline
from argus_sql.pipelines.baseline_pipelines import LexicalCoTPipeline
from argus_sql.pipelines.baseline_pipelines import RawDDLPipeline
from argus_sql.pipelines.baseline_pipelines import ValueMajorityVotePipeline
from argus_sql.pipelines.types import ArgusAblationConfig
from argus_sql.pipelines.types import NL2SQLPipeline
from argus_sql.refinement.multi_tier_refiner import MultiTierRefinementEngine
from argus_sql.sandbox.sqlite_sandbox import SQLiteReadOnlySandbox
from argus_sql.verification.hybrid_arbiter import HierarchicalHybridArbiter


def build_main_systems(
    llm: BatchLLMPort,
    sandbox: SQLiteReadOnlySandbox,
    intent_llm: BatchLLMPort | None = None,
) -> tuple[NL2SQLPipeline, ...]:
  """Constructs B0, B0+, B0+_Think, B1..B4, and full Argus-SQL pipelines.

  Args:
    llm: BatchLLMPort completion adapter shared across all systems.
    sandbox: Read-only SQLite execution sandbox.
    intent_llm: Optional fast `flash-lite` Stage 1 intent extraction adapter.

  Returns:
    Eight-element tuple of progressive controlled operator NL2SQL pipelines.
  """
  # Order B4 immediately after B3 so B4 reuses B3's SHA-256 cached K=3 prompts.
  return (
      RawDDLPipeline(llm, sandbox),
      EnrichedMDDLPipeline(llm, sandbox),
      EnrichedMDDLThinkPipeline(llm, sandbox),
      LexicalCoTPipeline(llm, sandbox),
      ExecRefinerPipeline(llm, sandbox),
      ValueMajorityVotePipeline(llm, sandbox),
      LLMJudgePipeline(llm, sandbox),
      ArgusSQLPipeline(
          llm,
          sandbox,
          ArgusAblationConfig(system_name="Argus-SQL"),
          intent_llm=intent_llm,
      ),
  )


def build_synthesized_argus_system(
    llm: BatchLLMPort,
    sandbox: SQLiteReadOnlySandbox,
    schemas: dict[str, DatabaseSchema] | None = None,
    sqlite_paths: dict[str, pathlib.Path] | None = None,
    system_name: str = "Synthesized Argus-SQL",
    intent_llm: BatchLLMPort | None = None,
    judge_llm: BatchLLMPort | None = None,
) -> ArgusSQLPipeline:
  """Constructs the synthesized Argus-SQL pipeline with all 4 enterprise domain ports.

  Wires:
  1. `EnterpriseCatalogManager`: Character 3-Gram cell indexing, domain ranges, descriptions.
  2. `HybridGrainLinker`: BRIDGE anchor literal grounding + GrainSQL 4-tier Steiner linking.
  3. `HierarchicalHybridArbiter`: Invariant consensus + grain compatibility + preview.
  4. `MultiTierRefinementEngine`: Algebraic repair + profile relaxation + grain repair.

  Args:
    llm: BatchLLMPort completion adapter.
    sandbox: Read-only SQLite execution sandbox.
    schemas: Optional mapping of db_id -> DatabaseSchema to pre-populate catalog.
    sqlite_paths: Optional mapping of db_id -> sqlite path to hydrate catalog.
    system_name: Display label for the pipeline.
    intent_llm: Optional fast intent extraction adapter.
    judge_llm: Optional BatchLLMPort for selective preview dispute resolution.

  Returns:
    ArgusSQLPipeline configured with synthesized enterprise components.
  """
  # Data catalog invariant: initialize catalog and pre-hydrate offline upfront.
  catalog = EnterpriseCatalogManager()
  if schemas and sqlite_paths:
    for db_id, schema in schemas.items():
      if db_id in sqlite_paths:
        # Skip redundant range scans when `load_bird_split` already hydrated ranges.
        catalog.hydrate_from_sqlite(
            db_id, sqlite_paths[db_id], schema, skip_if_hydrated=True
        )

  # Synthesized component instances following hexagonal domain boundaries.
  linker = HybridGrainLinker()
  # Enable selective LLM tie-breaking only when caller supplies a judge adapter.
  arbiter = HierarchicalHybridArbiter(llm=judge_llm)
  # Stage 4a runs deterministic zero-token tiers; Stage 4b owns bounded LLM repair.
  refiner = MultiTierRefinementEngine(llm=None, enable_llm_repair=False)

  # Wire all four synthesized enterprise ports into the unified Argus pipeline.
  return ArgusSQLPipeline(
      llm=llm,
      sandbox=sandbox,
      config=ArgusAblationConfig(system_name=system_name),
      intent_llm=intent_llm,
      schema_linker=linker,
      metadata_catalog=catalog,
      query_judge=arbiter,
      refinement_engine=refiner,
  )


def build_comparative_systems(
    llm: BatchLLMPort,
    sandbox: SQLiteReadOnlySandbox,
    schemas: dict[str, DatabaseSchema] | None = None,
    sqlite_paths: dict[str, pathlib.Path] | None = None,
    intent_llm: BatchLLMPort | None = None,
    judge_llm: BatchLLMPort | None = None,
) -> tuple[NL2SQLPipeline, ...]:
  """Constructs full comparative suite: B0..B4 (+ Think), Legacy & Synthesized Argus.

  Args:
    llm: BatchLLMPort completion adapter shared across all systems.
    sandbox: Read-only SQLite execution sandbox.
    schemas: Optional mapping of db_id -> DatabaseSchema.
    sqlite_paths: Optional mapping of db_id -> sqlite_path.
    intent_llm: Optional fast intent extraction adapter.
    judge_llm: Optional BatchLLMPort for selective preview arbitration.

  Returns:
    Nine-element tuple of comparative NL2SQL pipelines.
  """
  # Evaluation ordering invariant: order B0 through B4 to trace progressive complexity.
  # Baseline B0: raw unpruned DDL without metadata comments or examples.
  b0_pipe = RawDDLPipeline(llm, sandbox)
  # Baseline B0+: profiler-enriched DDL with domain ranges and descriptions (Think=0).
  b0_plus_pipe = EnrichedMDDLPipeline(llm, sandbox)
  # Baseline B0+ Think: identical M-Schema DDL with thinkingBudget=2048 control.
  b0_think_pipe = EnrichedMDDLThinkPipeline(llm, sandbox)
  # Baseline B1: lexical pruning + decomposed Chain-of-Thought generation.
  b1_pipe = LexicalCoTPipeline(llm, sandbox)
  # Baseline B2: syntax/empty execution refiner over FK-closed DDL.
  b2_pipe = ExecRefinerPipeline(llm, sandbox)
  # Baseline B3: 3-gram value grounding + unweighted K=3 majority vote.
  b3_pipe = ValueMajorityVotePipeline(llm, sandbox)
  # Baseline B4: K=3 value-grounded pool ranked by LLM preview judge.
  b4_pipe = LLMJudgePipeline(llm, sandbox)
  # Legacy Argus-SQL: baseline pipeline prior to synthesized domain ports.
  legacy_argus = ArgusSQLPipeline(
      llm,
      sandbox,
      ArgusAblationConfig(system_name="Legacy Argus-SQL"),
      intent_llm=intent_llm,
  )
  # Synthesized Argus-SQL: enterprise pipeline combining SOTA component winners.
  synth_argus = build_synthesized_argus_system(
      llm,
      sandbox,
      schemas=schemas,
      sqlite_paths=sqlite_paths,
      system_name="Synthesized Argus-SQL",
      intent_llm=intent_llm,
      judge_llm=judge_llm,
  )
  return (
      b0_pipe,
      b0_plus_pipe,
      b0_think_pipe,
      b1_pipe,
      b2_pipe,
      b3_pipe,
      b4_pipe,
      legacy_argus,
      synth_argus,
  )


def build_ablation_systems(
    llm: BatchLLMPort, sandbox: SQLiteReadOnlySandbox
) -> tuple[NL2SQLPipeline, ...]:
  """Constructs full Argus-SQL alongside 5 leave-one-out component ablations.

  Args:
    llm: BatchLLMPort completion adapter shared across ablations.
    sandbox: Read-only SQLite execution sandbox.

  Returns:
    Six-element tuple of full Argus-SQL and leave-one-out ablation pipelines.
  """
  # Disable exactly one subsystem per row to measure marginal contribution.
  return (
      ArgusSQLPipeline(llm, sandbox, ArgusAblationConfig(system_name="Argus-SQL")),
      # Ablate Stage 1: remove spoken ASR disfluency and number normalization.
      ArgusSQLPipeline(
          llm,
          sandbox,
          ArgusAblationConfig(
              system_name="w/o Voice Canonicalizer",
              enable_voice_canonicalizer=False,
          ),
      ),
      # Ablate Stage 2a: remove character 3-gram database cell value indexing.
      ArgusSQLPipeline(
          llm,
          sandbox,
          ArgusAblationConfig(
              system_name="w/o 3-Gram Value Grounding",
              enable_value_grounding=False,
          ),
      ),
      # Ablate Stage 2b: remove Steiner shortest-path FK bridge recovery.
      ArgusSQLPipeline(
          llm,
          sandbox,
          ArgusAblationConfig(
              system_name="w/o Steiner FK Closure",
              enable_fk_closure=False,
          ),
      ),
      # Ablate Stage 4: disable SQLite dialect invariants & algebraic repair.
      ArgusSQLPipeline(
          llm,
          sandbox,
          ArgusAblationConfig(
              system_name="w/o Semantic Verifier & Repair",
              enable_semantic_verifier=False,
              enable_algebraic_repair=False,
          ),
      ),
      # Ablate Stage 3 routing: force K=3 sampling even on simple queries.
      ArgusSQLPipeline(
          llm,
          sandbox,
          ArgusAblationConfig(
              system_name="w/o Adaptive Fast-Path (Fixed K=3)",
              enable_adaptive_routing=False,
          ),
      ),
  )


def run_benchmark_suite(
    suite_name: str,
    tasks: Sequence[NLQueryTask],
    pipelines: Sequence[NL2SQLPipeline],
    schemas: dict[str, DatabaseSchema],
    sqlite_paths: dict[str, pathlib.Path],
    sandbox: SQLiteReadOnlySandbox,
    max_workers: int = 1,
    checkpointer: LiveRunCheckpointer | None = None,
) -> BenchmarkSuiteReport:
  """Evaluates all `pipelines` across `tasks` with shared 3-gram value caches.

  Args:
    suite_name: Display title of the benchmark split ('Mini-BIRD Clean', etc.).
    tasks: Sequence of NLQueryTask items to evaluate.
    pipelines: Comparative NL2SQLPipeline instances under test.
    schemas: Mapping of `db_id -> DatabaseSchema`.
    sqlite_paths: Mapping of `db_id -> sqlite_file_path`.
    sandbox: Read-only SQLite execution sandbox.
    max_workers: Concurrent task worker count (`1` for hermetic micro-benchmarks;
      `>1` for parallel network batching on live BIRD splits).
    checkpointer: Optional persistent JSONL checkpointer in `results/live_runs/`.

  Returns:
    BenchmarkSuiteReport containing SystemEvalSummary rows and task traces.

  Raises:
    BenchmarkDatasetError: If `tasks` is non-empty but zero tasks match a
      materialized `.sqlite` database in `sqlite_paths`.
  """
  # Retain tasks whose target `.sqlite` file is materialized on disk so partial
  # BIRD splits (e.g., single-database subsets) evaluate cleanly without KeyError.
  active_tasks = tuple(
      t for t in tasks if t.db_id in schemas and t.db_id in sqlite_paths
  )
  if tasks and not active_tasks:
    raise BenchmarkDatasetError(
        f"Suite '{suite_name}' has {len(tasks)} tasks, but 0 match materialized "
        f"SQLite databases ({sorted(sqlite_paths)})."
    )

  # Pre-index distinct cell literals and batch-execute gold SQLs once per DB!
  active_db_ids = {t.db_id for t in active_tasks}
  retrievers: dict[str, CellValueRetriever] = {
      db_id: CellValueRetriever.from_schema_and_sqlite(
          schemas[db_id], sqlite_paths.get(db_id)
      )
      for db_id in active_db_ids
  }
  # Batch-execute reference `gold_sql` queries once per database via `execute_batch`
  # so evaluating 6-7 comparative/ablation pipelines never repeats identical scans.
  gold_by_qid: dict[str, ExecutionOutcome] = {}
  for db_id in active_db_ids:
    db_tasks = [t for t in active_tasks if t.db_id == db_id]
    db_outs = sandbox.execute_batch(
        sqlite_paths[db_id], [t.gold_sql for t in db_tasks]
    )
    # Map each `question_id` to its shared read-only ExecutionOutcome.
    for t_item, g_out in zip(db_tasks, db_outs, strict=True):
      gold_by_qid[t_item.question_id] = g_out

  # Collect per-system summary rows and full task-level records for export.
  summaries: list[SystemEvalSummary] = []
  records_by_sys: list[tuple[str, tuple[TaskEvalRecord, ...]]] = []
  eff_workers = max(1, min(max_workers, 32))

  # Evaluate each pipeline over the exact same frozen task set.
  for pipeline in pipelines:

    def _eval_one_task(
        task: NLQueryTask,
        active_pipe: NL2SQLPipeline = pipeline,
    ) -> TaskEvalRecord:
      """Runs prediction and sandbox EX/R-VES evaluation with disk checkpointing."""
      # Return pre-checkpointed task evaluation immediately if present on disk.
      if checkpointer is not None:
        cached_rec = checkpointer.get(
            suite_name, active_pipe.system_name, task.question_id
        )
        if cached_rec is not None:
          return cached_rec

      db_file = sqlite_paths[task.db_id]
      pred = active_pipe.predict(
          task=task,
          schema=schemas[task.db_id],
          db_path=db_file,
          value_retriever=retrievers[task.db_id],
      )
      rec = evaluate_prediction(
          task, pred, db_file, sandbox, gold_outcome=gold_by_qid[task.question_id]
      )
      # Flush newly completed evaluation to `results/live_runs/` immediately.
      if checkpointer is not None:
        checkpointer.record(suite_name, active_pipe.system_name, rec)
      return rec

    # Dispatch tasks concurrently on live network runs while preserving 1-to-1 order.
    if eff_workers > 1 and len(active_tasks) > 1:
      with ThreadPoolExecutor(max_workers=min(eff_workers, len(active_tasks))) as pool:
        task_records = list(pool.map(_eval_one_task, active_tasks))
    else:
      task_records = [_eval_one_task(t) for t in active_tasks]

    # Aggregate stratified difficulty EX%, R-VES, latency quantiles, and tokens.
    summaries.append(summarize_system_records(pipeline.system_name, task_records))
    records_by_sys.append((pipeline.system_name, tuple(task_records)))

  # Return immutable suite report ready for LaTeX and JSON serialization.
  return BenchmarkSuiteReport(
      suite_name=suite_name,
      summaries=tuple(summaries),
      records_by_system=tuple(records_by_sys),
  )


__all__ = [
    "build_ablation_systems",
    "build_comparative_systems",
    "build_main_systems",
    "build_mini_bird_clean_tasks",
    "build_synthesized_argus_system",
    "build_voice_bird_tasks",
    "run_benchmark_suite",
]
