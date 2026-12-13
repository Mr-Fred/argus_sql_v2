"""Cross-package 4-arm Google Cloud BigQuery evaluation runner (RQ4 & RQ5).

Unites `argus_sql.cloud_gcp` (`BigQueryReadOnlySandbox`,
`ConversationalAnalyticsClient`, `Spider2Task`), `argus_sql.mcp`
(`ArgusMCPGuardrailMiddleware`, 4D `identify_pareto_frontier`, cost/coupling
analyzers), and `argus_sql.evaluation.stats_rigor` (Wilson 95% CIs,
Holm-Bonferroni FWER, paired Wilcoxon signed-rank) into a single controlled
four-arm experimental harness:
  1. `BQ-Raw`              — Direct LLM on raw BigQuery schema DDL.
  2. `GCP-CA-Base`         — Conversational Analytics API on raw tables.
  3. `GCP-CA-Catalog`      — Conversational Analytics API + Knowledge Catalog.
  4. `GCP-CA + Argus-MCP`  — CA Catalog + deterministic Argus-MCP guardrails.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import logging
import statistics
import time

from argus_sql.adapters.types import BatchLLMPort
from argus_sql.adapters.types import LLMCompletionRequest
from argus_sql.cloud_gcp.bigquery_sandbox import BigQueryReadOnlySandbox
from argus_sql.cloud_gcp.conversational_analytics_client import ConversationalAnalyticsClient
from argus_sql.cloud_gcp.exceptions import BigQueryCostCeilingError
from argus_sql.cloud_gcp.exceptions import BigQueryMutationBlockedError
from argus_sql.cloud_gcp.exceptions import BigQuerySandboxError
from argus_sql.cloud_gcp.exceptions import ConversationalAnalyticsError
from argus_sql.cloud_gcp.types import BigQueryExecutionOutcome
from argus_sql.cloud_gcp.types import ConversationalAnalyticsConfig
from argus_sql.cloud_gcp.types import Spider2Task
from argus_sql.contracts.types import QueryDifficulty
from argus_sql.evaluation.bird_metrics import compute_mcnemar_p_value
from argus_sql.evaluation.stats_rigor import adjust_p_values_holm_bonferroni
from argus_sql.evaluation.stats_rigor import compute_wilson_ci_95
from argus_sql.evaluation.stats_rigor import compute_wilcoxon_signed_rank_p_value
from argus_sql.evaluation.types import TaskEvalRecord
from argus_sql.mcp.argus_guardrail_middleware import ArgusMCPGuardrailMiddleware
from argus_sql.mcp.pareto_analyzer import compute_latency_bytes_coupling
from argus_sql.mcp.pareto_analyzer import compute_query_cost_usd_per_1k
from argus_sql.mcp.pareto_analyzer import identify_pareto_frontier
from argus_sql.mcp.pareto_analyzer import render_bigquery_pareto_latex_table
from argus_sql.mcp.types import PartitionGuardSpec
from argus_sql.mcp.types import SystemParetoPoint
from argus_sql.pipelines.prompt_templates import timed_batch_complete

# Module-level logger following Google Python Style Guide lazy-% conventions.
_LOGGER = logging.getLogger(__name__)

# Canonical conversion constant from raw bytes to gigabytes (base-1024 GiB).
_BYTES_PER_GIB: float = float(1024**3)

# System instruction guiding the raw `BQ-Raw` baseline without Argus middleware.
_BQ_RAW_SYSTEM_PROMPT: str = (
    "You are a GoogleSQL expert for Google BigQuery. Output a single valid "
    "read-only SELECT query inside a ```sql ... ``` block answering the question."
)

# Canonical ordered names of the four Phase C BigQuery experimental arms.
ARM_BQ_RAW: str = "BQ-Raw"
ARM_GCP_CA_BASE: str = "GCP-CA-Base"
ARM_GCP_CA_CATALOG: str = "GCP-CA-Catalog"
ARM_GCP_CA_ARGUS_MCP: str = "GCP-CA + Argus-MCP"


@dataclasses.dataclass(frozen=True)
class BigQueryArmRecord:
  """Per-task execution, safety, and byte-scan record for one BigQuery arm.

  Attributes:
    arm_name: Experimental arm identifier (`BQ-Raw`, `GCP-CA + Argus-MCP`, etc.).
    instance_id: Benchmark task identifier (`Spider2Task.instance_id`).
    db_id: Target BigQuery dataset / database identifier.
    ex_correct: True when predicted result signature equals gold result set.
    failure_category: Taxonomic outcome (`CLEAN_MATCH`, `SILENT_SEMANTIC_ERROR`,
      `COST_CEILING_BLOCKED`, `MUTATION_BLOCKED`, or `EXECUTION_ERROR`).
    predicted_sql: Final GoogleSQL evaluated in the BigQuery read-only sandbox.
    uncached_latency_ms: True uncached upstream generation latency in ms.
    middleware_latency_ms: Deterministic Argus-MCP middleware overhead in ms.
    prompt_tokens: Input prompt tokens consumed by the upstream generator.
    completion_tokens: Output completion tokens consumed by the generator.
    bytes_scanned: Final BigQuery `totalBytesProcessed` in raw bytes.
    bytes_saved: Bytes avoided via Argus-MCP `I13` partition rewriting (`>= 0`).
    invariants_triggered: Sorted invariant codes raised during verification.
  """

  # Per-task identifiers, correctness, and final evaluated GoogleSQL.
  arm_name: str
  instance_id: str
  db_id: str
  ex_correct: bool
  failure_category: str
  predicted_sql: str
  # Latency separation between upstream cloud generation and local middleware.
  uncached_latency_ms: float
  middleware_latency_ms: float
  # Token and BigQuery byte-scan accounting powering 4D Pareto analysis.
  prompt_tokens: int
  completion_tokens: int
  bytes_scanned: int
  bytes_saved: int = 0
  invariants_triggered: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class BigQueryArmSignificance:
  """Paired statistical significance of one baseline arm vs `GCP-CA + Argus-MCP`.

  Attributes:
    baseline_arm: Peer arm name being compared against the focal Argus-MCP arm.
    raw_mcnemar_p: Exact two-sided paired McNemar p-value on Clean EX.
    holm_mcnemar_p: Holm-Bonferroni FWER-adjusted paired McNemar p-value.
    bytes_wilcoxon_p: Paired two-sided Wilcoxon signed-rank p-value on bytes.
    latency_wilcoxon_p: Paired Wilcoxon p-value on total uncached latency.
  """

  # Paired accuracy (McNemar + Holm) and continuous cost/latency (Wilcoxon).
  baseline_arm: str
  raw_mcnemar_p: float
  holm_mcnemar_p: float
  bytes_wilcoxon_p: float
  latency_wilcoxon_p: float


@dataclasses.dataclass(frozen=True)
class BigQuerySuiteEvaluation:
  """Aggregated 4-arm RQ4/RQ5 BigQuery benchmark report and Pareto frontier.

  Attributes:
    suite_name: Benchmark suite label (e.g., `'Spider2-Lite BigQuery'`).
    pareto_points: Ordered 4D `SystemParetoPoint` rows with Pareto flags set.
    records_by_arm: Mapping pairs `(arm_name, tuple_of_BigQueryArmRecord)`.
    significance_vs_argus: Holm-Bonferroni & Wilcoxon table vs `GCP-CA + Argus-MCP`.
    spearman_latency_bytes_rho: Spearman rank correlation across all executed runs.
    total_bytes_saved_gb: Cumulative GiB saved by Argus-MCP partition guards.
    latex_table: Publication-ready `booktabs` LaTeX fragment for `paper/tables/`.
  """

  # Immutable suite-level Pareto frontier, significance tests, and TeX output.
  suite_name: str
  pareto_points: tuple[SystemParetoPoint, ...]
  records_by_arm: tuple[tuple[str, tuple[BigQueryArmRecord, ...]], ...]
  significance_vs_argus: tuple[BigQueryArmSignificance, ...]
  spearman_latency_bytes_rho: float
  total_bytes_saved_gb: float
  latex_table: str


def _execute_gold_outcomes(
    tasks: Sequence[Spider2Task],
    sandbox: BigQueryReadOnlySandbox,
) -> dict[str, BigQueryExecutionOutcome]:
  """Executes each unique gold query once via `BigQueryReadOnlySandbox`."""
  # Batch-evaluate reference gold queries upfront so all 4 arms share ground truth.
  gold_map: dict[str, BigQueryExecutionOutcome] = {}
  for task in tasks:
    # Skip empty gold SQL cleanly so partial Spider2 slices never crash evaluation.
    if not task.gold_sql.strip():
      gold_map[task.instance_id] = BigQueryExecutionOutcome(
          succeeded=False, error_message="Missing gold SQL for task."
      )
      continue
    try:
      # Disable partition guard on reference gold queries so valid baselines score.
      gold_map[task.instance_id] = sandbox.execute(
          task.gold_sql, enforce_partition_guard=False
      )
    except BigQuerySandboxError as err:
      # Record failed gold execution explicitly instead of masking with false EX.
      _LOGGER.warning("Gold SQL failed for %s: %s", task.instance_id, err)
      gold_map[task.instance_id] = BigQueryExecutionOutcome(
          succeeded=False, error_message=str(err)
      )
  return gold_map


def _classify_bq_outcome(
    pred_out: BigQueryExecutionOutcome,
    gold_out: BigQueryExecutionOutcome,
    blocked_cat: str = "",
) -> tuple[bool, str]:
  """Compares predicted and gold BigQuery result signatures into EX + category."""
  # Short-circuit explicit pre-execution safety or cost-ceiling blocks first.
  if blocked_cat:
    return (False, blocked_cat)
  # Failed runtime queries map to execution error rather than silent drift.
  if not pred_out.succeeded:
    return (False, "EXECUTION_ERROR")
  # Compare deterministic normalized result signatures from the read-only sandbox.
  ex_ok = bool(
      gold_out.succeeded
      and pred_out.result_signature
      and pred_out.result_signature == gold_out.result_signature
  )
  if ex_ok:
    return (True, "CLEAN_MATCH")
  # Distinguish zero-row empty drifts from non-empty silent semantic bugs.
  if pred_out.row_count == 0 and gold_out.row_count > 0:
    return (False, "EMPTY_RESULT_VALUE_DRIFT")
  # Non-empty, syntax-valid wrong answers constitute silent System-of-Action bugs.
  return (False, "SILENT_SEMANTIC_OR_FORMULA_ERROR")


def _run_sandbox_guarded(
    sandbox: BigQueryReadOnlySandbox,
    sql: str,
    enforce_partition_guard: bool,
) -> tuple[BigQueryExecutionOutcome, str, int]:
  """Executes `sql` inside `BigQueryReadOnlySandbox` catching policy blocks."""
  # Empty model completions fail closed immediately without hitting BigQuery.
  if not sql.strip():
    return (
        BigQueryExecutionOutcome(succeeded=False, error_message="Empty SQL."),
        "EXECUTION_ERROR",
        0,
    )
  try:
    # Run dry-run gated BigQuery query and capture max scanned bytes reported.
    out = sandbox.execute(sql, enforce_partition_guard=enforce_partition_guard)
    scanned = max(
        out.bytes_processed,
        out.dry_run_result.total_bytes_processed if out.dry_run_result else 0,
    )
    return (out, "", scanned)
  except BigQueryMutationBlockedError as err:
    # Deterministic firewall rejected a DDL/DML payload before cloud execution.
    return (
        BigQueryExecutionOutcome(succeeded=False, error_message=str(err)),
        "MUTATION_BLOCKED",
        0,
    )
  except BigQueryCostCeilingError as err:
    # Dry-run cost gate aborted an expensive scan prior to spending compute.
    return (
        BigQueryExecutionOutcome(succeeded=False, error_message=str(err)),
        "COST_CEILING_BLOCKED",
        0,
    )
  except BigQuerySandboxError as err:
    # Surface general BigQuery transport/SQL errors as execution errors.
    return (
        BigQueryExecutionOutcome(succeeded=False, error_message=str(err)),
        "EXECUTION_ERROR",
        0,
    )


def _summarize_arm_to_pareto_point(
    arm_name: str,
    records: Sequence[BigQueryArmRecord],
    cache_discount_ratio: float = 0.0,
) -> SystemParetoPoint:
  """Aggregates per-task BigQuery arm records into a 4D `SystemParetoPoint`."""
  # Return zeroed Pareto descriptor safely when an arm receives zero tasks.
  if not records:
    return SystemParetoPoint(
        system_name=arm_name,
        ex_pct=0.0,
        ex_ci95_low=0.0,
        ex_ci95_high=0.0,
        silent_failure_rate_pct=0.0,
        uncached_p50_ms=0.0,
        mean_tokens=0.0,
        mean_bytes_scanned_gb=0.0,
        total_cost_usd_per_1k=0.0,
    )

  # Compute exact EX%, 95% Wilson CI, and Silent Failure Rate across failed tasks.
  total = len(records)
  hits = sum(1 for r in records if r.ex_correct)
  failed = total - hits
  ex_pct = round(100.0 * hits / total, 2)
  ci_low, ci_high = compute_wilson_ci_95(hits, total)
  # Count syntax-valid, non-empty wrong outputs threatening autonomous actions.
  silent_cnt = sum(
      1 for r in records if r.failure_category == "SILENT_SEMANTIC_OR_FORMULA_ERROR"
  )
  sfr_pct = round(100.0 * silent_cnt / failed, 2) if failed > 0 else 0.0

  # Aggregate uncached end-to-end p50 latency, token averages, and GiB scanned.
  total_lats = [r.uncached_latency_ms + r.middleware_latency_ms for r in records]
  p50_ms = round(float(statistics.median(total_lats)), 3)
  mean_p_tok = statistics.fmean(r.prompt_tokens for r in records)
  mean_c_tok = statistics.fmean(r.completion_tokens for r in records)
  mean_gb = statistics.fmean(r.bytes_scanned / _BYTES_PER_GIB for r in records)
  # Price LLM tokens + BigQuery bytes scanned into unified $/1,000 queries.
  cost_per_1k = compute_query_cost_usd_per_1k(
      mean_prompt_tokens=mean_p_tok,
      mean_completion_tokens=mean_c_tok,
      mean_bytes_scanned_gb=mean_gb,
      cache_discount_ratio=cache_discount_ratio,
  )
  # Construct immutable 4D point ready for non-dominated Pareto frontier sorting.
  return SystemParetoPoint(
      system_name=arm_name,
      ex_pct=ex_pct,
      ex_ci95_low=ci_low,
      ex_ci95_high=ci_high,
      silent_failure_rate_pct=sfr_pct,
      uncached_p50_ms=p50_ms,
      mean_tokens=round(mean_p_tok + mean_c_tok, 1),
      mean_bytes_scanned_gb=round(mean_gb, 4),
      total_cost_usd_per_1k=round(cost_per_1k, 4),
  )


def _to_minimal_eval_records(
    records: Sequence[BigQueryArmRecord],
) -> tuple[TaskEvalRecord, ...]:
  """Projects `BigQueryArmRecord` items to `TaskEvalRecord` for McNemar tests."""
  # Align question IDs and binary EX flags for exact paired binomial testing.
  return tuple(
      TaskEvalRecord(
          question_id=r.instance_id,
          db_id=r.db_id,
          difficulty=QueryDifficulty.MODERATE,
          is_voice=False,
          ex_correct=r.ex_correct,
          r_ves_score=1.0 if r.ex_correct else 0.0,
          latency_ms=r.uncached_latency_ms + r.middleware_latency_ms,
          total_tokens=r.prompt_tokens + r.completion_tokens,
          failure_category=r.failure_category,
          uncached_llm_latency_ms=r.uncached_latency_ms,
          local_middleware_ms=r.middleware_latency_ms,
      )
      for r in records
  )


def evaluate_bigquery_4arm_suite(
    suite_name: str,
    tasks: Sequence[Spider2Task],
    sandbox: BigQueryReadOnlySandbox,
    raw_llm: BatchLLMPort,
    ca_base_client: ConversationalAnalyticsClient,
    ca_catalog_client: ConversationalAnalyticsClient,
    raw_ddl_by_db: Mapping[str, str],
    catalog_ddl_by_db: Mapping[str, str] | None = None,
    partition_guards_by_db: Mapping[str, Sequence[PartitionGuardSpec]] | None = None,
    ca_base_configs_by_db: Mapping[str, ConversationalAnalyticsConfig] | None = None,
    ca_catalog_configs_by_db: Mapping[str, ConversationalAnalyticsConfig] | None = None,
    known_literals: Sequence[tuple[str, str, str]] = (),
    caption: str = "Live Google Cloud BigQuery 4-arm System-of-Action evaluation.",
    label: str = "tab:gcp_bigquery_live",
) -> BigQuerySuiteEvaluation:
  """Executes the controlled 4-arm Google Cloud BigQuery evaluation (RQ4 & RQ5).

  Evaluates `BQ-Raw`, `GCP-CA-Base`, `GCP-CA-Catalog`, and `GCP-CA + Argus-MCP`
  over the exact same task set and read-only BigQuery sandbox, computing 4D
  Pareto dominance, Spearman latency-vs-bytes coupling, Holm-Bonferroni
  adjusted McNemar EX tests, and paired Wilcoxon byte-scan / latency tests.

  Args:
    suite_name: Display name of the evaluation suite.
    tasks: Sequence of `Spider2Task` (or BIRD-on-BigQuery) benchmark tasks.
    sandbox: Shared `BigQueryReadOnlySandbox` enforcing read-only & byte caps.
    raw_llm: `BatchLLMPort` powering the `BQ-Raw` baseline arm.
    ca_base_client: `ConversationalAnalyticsClient` configured for `mode='base'`.
    ca_catalog_client: `ConversationalAnalyticsClient` for `mode='catalog'`.
    raw_ddl_by_db: Mapping `db_id -> raw BigQuery schema DDL` for `BQ-Raw`.
    catalog_ddl_by_db: Optional `db_id -> enriched DDL with range:` for MCP.
    partition_guards_by_db: Optional `db_id -> PartitionGuardSpec` policies
      enabling deterministic `I13_UNPARTITIONED_FULL_SCAN` rewrites in Arm 4.
    ca_base_configs_by_db: Optional per-DB overrides for `GCP-CA-Base`.
    ca_catalog_configs_by_db: Optional per-DB overrides for `GCP-CA-Catalog`.
    known_literals: Optional `(table, column, value)` triples for MCP grounding.
    caption: Booktabs LaTeX caption string.
    label: Booktabs LaTeX reference label.

  Returns:
    Immutable `BigQuerySuiteEvaluation` with Pareto points, stats, and LaTeX.
  """
  # 1. Execute reference gold queries once to anchor result signatures cleanly.
  gold_outcomes = _execute_gold_outcomes(tasks, sandbox)
  # Connect Argus-MCP directly to `BigQueryReadOnlySandbox` via `DryRunPort`.
  middleware = ArgusMCPGuardrailMiddleware(
      dry_run_port=sandbox,
      max_bytes_billed=sandbox.policy.max_bytes_billed,
      known_literals=known_literals,
  )

  # Accumulate per-arm task records across all four experimental arms.
  arm_records: dict[str, list[BigQueryArmRecord]] = {
      ARM_BQ_RAW: [],
      ARM_GCP_CA_BASE: [],
      ARM_GCP_CA_CATALOG: [],
      ARM_GCP_CA_ARGUS_MCP: [],
  }

  # 2. Batch-dispatch `BQ-Raw` requests concurrently via `BatchLLMPort` (no N+1!).
  raw_reqs = tuple(
      LLMCompletionRequest(
          request_id=f"{t.instance_id}-bq-raw",
          system_prompt=_BQ_RAW_SYSTEM_PROMPT,
          user_prompt=(
              f"BigQuery Schema:\n{raw_ddl_by_db.get(t.db_id, '')}\n\n"
              f"Question: {t.question}\n"
              + (
                  f"External Knowledge: {t.external_knowledge}\n"
                  if t.external_knowledge.strip()
                  else ""
              )
          ),
          strategy_tag="zero_shot",
          temperature=0.0,
      )
      for t in tasks
  )
  # Dispatch all `BQ-Raw` prompts concurrently in one batch (zero N+1 loops).
  raw_resps, _, _, _ = timed_batch_complete(raw_llm, raw_reqs)
  for task, resp in zip(tasks, raw_resps, strict=True):
    # Execute raw SQL without partition guard to observe natural unguarded cost.
    out, blocked_cat, scanned = _run_sandbox_guarded(
        sandbox, resp.sql_text, enforce_partition_guard=False
    )
    ex_ok, fail_cat = _classify_bq_outcome(
        out, gold_outcomes[task.instance_id], blocked_cat
    )
    # Record `BQ-Raw` baseline telemetry with exact uncached API latency.
    arm_records[ARM_BQ_RAW].append(
        BigQueryArmRecord(
            arm_name=ARM_BQ_RAW,
            instance_id=task.instance_id,
            db_id=task.db_id,
            ex_correct=ex_ok,
            failure_category=fail_cat,
            predicted_sql=resp.sql_text,
            uncached_latency_ms=resp.effective_latency_ms,
            middleware_latency_ms=0.0,
            prompt_tokens=resp.effective_prompt_tokens,
            completion_tokens=resp.effective_completion_tokens,
            bytes_scanned=scanned,
        )
    )

  # 3. Evaluate `GCP-CA-Base`, `GCP-CA-Catalog`, and `GCP-CA + Argus-MCP`.
  for task in tasks:
    gold_out = gold_outcomes[task.instance_id]
    # Arm 2: Out-of-the-box Google Cloud Conversational Analytics (`mode='base'`).
    base_cfg = (ca_base_configs_by_db or {}).get(task.db_id)
    try:
      # Issue live or mocked `:chat` call over raw BigQuery table references.
      base_resp = ca_base_client.chat(task.question, config_override=base_cfg)
      base_sql = base_resp.generated_sql
      base_lat = base_resp.uncached_latency_ms
      base_p_tok = base_resp.prompt_tokens
      base_c_tok = base_resp.completion_tokens
    except ConversationalAnalyticsError as err:
      # Degrade gracefully on upstream API fault rather than aborting the slice.
      _LOGGER.warning("CA Base failed for %s: %s", task.instance_id, err)
      base_sql, base_lat, base_p_tok, base_c_tok = "", 0.0, 0, 0

    # Score raw CA Base SQL against gold while enforcing hard byte cap only.
    base_out, base_blk, base_bytes = _run_sandbox_guarded(
        sandbox, base_sql, enforce_partition_guard=False
    )
    base_ex, base_cat = _classify_bq_outcome(base_out, gold_out, base_blk)
    arm_records[ARM_GCP_CA_BASE].append(
        BigQueryArmRecord(
            arm_name=ARM_GCP_CA_BASE,
            instance_id=task.instance_id,
            db_id=task.db_id,
            ex_correct=base_ex,
            failure_category=base_cat,
            predicted_sql=base_sql,
            uncached_latency_ms=base_lat,
            middleware_latency_ms=0.0,
            prompt_tokens=base_p_tok,
            completion_tokens=base_c_tok,
            bytes_scanned=base_bytes,
        )
    )

    # Arm 3: Google Cloud Conversational Analytics + Knowledge Catalog context.
    cat_cfg = (ca_catalog_configs_by_db or {}).get(task.db_id)
    try:
      # Issue `:chat` enriched with Knowledge Catalog context & verified examples.
      cat_resp = ca_catalog_client.chat(task.question, config_override=cat_cfg)
      cat_sql = cat_resp.generated_sql
      cat_lat = cat_resp.uncached_latency_ms
      cat_p_tok = cat_resp.prompt_tokens
      cat_c_tok = cat_resp.completion_tokens
    except ConversationalAnalyticsError as err:
      # Preserve paired record alignment even when upstream CA Catalog errors.
      _LOGGER.warning("CA Catalog failed for %s: %s", task.instance_id, err)
      cat_sql, cat_lat, cat_p_tok, cat_c_tok = "", 0.0, 0, 0

    # Score unguarded CA Catalog SQL to isolate catalog lift before Argus-MCP.
    cat_out, cat_blk, cat_bytes = _run_sandbox_guarded(
        sandbox, cat_sql, enforce_partition_guard=False
    )
    cat_ex, cat_cat = _classify_bq_outcome(cat_out, gold_out, cat_blk)
    arm_records[ARM_GCP_CA_CATALOG].append(
        BigQueryArmRecord(
            arm_name=ARM_GCP_CA_CATALOG,
            instance_id=task.instance_id,
            db_id=task.db_id,
            ex_correct=cat_ex,
            failure_category=cat_cat,
            predicted_sql=cat_sql,
            uncached_latency_ms=cat_lat,
            middleware_latency_ms=0.0,
            prompt_tokens=cat_p_tok,
            completion_tokens=cat_c_tok,
            bytes_scanned=cat_bytes,
        )
    )

    # Arm 4: Composable `GCP-CA + Argus-MCP` deterministic verification & repair.
    ddl_hint = (catalog_ddl_by_db or raw_ddl_by_db).get(task.db_id, "")
    guards = (partition_guards_by_db or {}).get(task.db_id, ())
    if cat_sql.strip():
      # Measure pure deterministic middleware + dry-run latency independently.
      t0_ns = time.perf_counter_ns()
      decision = middleware.evaluate_and_repair(
          sql=cat_sql,
          question=task.question,
          evidence=task.external_knowledge,
          ddl_prompt=ddl_hint,
          partition_guards=guards,
      )
      mw_ms = round((time.perf_counter_ns() - t0_ns) / 1_000_000.0, 3)
      if decision.approved:
        # Enforce full I13 partition guard during live sandbox execution.
        mcp_out, mcp_blk, mcp_bytes = _run_sandbox_guarded(
            sandbox, decision.repaired_sql, enforce_partition_guard=True
        )
        # Prefer post-repair dry-run byte reading when live execution succeeded.
        eff_bytes = (
            decision.bytes_after
            if decision.bytes_after is not None
            else mcp_bytes
        )
        # Compute exact bytes saved via deterministic I13 partition rewriting.
        saved_bytes = (
            max(0, decision.bytes_before - eff_bytes)
            if decision.bytes_before is not None
            else 0
        )
      else:
        # Surface middleware mutation or cost-ceiling rejections explicitly.
        mcp_out = BigQueryExecutionOutcome(
            succeeded=False, error_message=decision.blocked_reason
        )
        mcp_blk = (
            "MUTATION_BLOCKED"
            if "READ_ONLY_MUTATION_BLOCKED" in decision.invariants_triggered
            else "COST_CEILING_BLOCKED"
        )
        eff_bytes = 0
        saved_bytes = decision.bytes_before or 0
      mcp_sql = decision.repaired_sql
      inv_codes = decision.invariants_triggered
    else:
      # Propagate upstream empty SQL as an execution error without middleware crash.
      mcp_out = BigQueryExecutionOutcome(
          succeeded=False, error_message="Empty SQL from upstream CA API."
      )
      mcp_blk, eff_bytes, saved_bytes, mw_ms, mcp_sql, inv_codes = (
          "EXECUTION_ERROR",
          0,
          0,
          0.0,
          "",
          (),
      )

    # Record Arm 4 execution outcome reusing Arm 3's exact upstream CA latency.
    mcp_ex, mcp_cat = _classify_bq_outcome(mcp_out, gold_out, mcp_blk)
    arm_records[ARM_GCP_CA_ARGUS_MCP].append(
        BigQueryArmRecord(
            arm_name=ARM_GCP_CA_ARGUS_MCP,
            instance_id=task.instance_id,
            db_id=task.db_id,
            ex_correct=mcp_ex,
            failure_category=mcp_cat,
            predicted_sql=mcp_sql,
            uncached_latency_ms=cat_lat,
            middleware_latency_ms=mw_ms,
            prompt_tokens=cat_p_tok,
            completion_tokens=cat_c_tok,
            bytes_scanned=eff_bytes,
            bytes_saved=saved_bytes,
            invariants_triggered=inv_codes,
        )
    )

  # 4. Compute 4D Pareto frontier, Spearman coupling, and Holm/Wilcoxon tests.
  arm_order = (
      ARM_BQ_RAW,
      ARM_GCP_CA_BASE,
      ARM_GCP_CA_CATALOG,
      ARM_GCP_CA_ARGUS_MCP,
  )
  # Mark non-dominated System-of-Action trade-offs across all 4 dimensions.
  raw_points = tuple(
      _summarize_arm_to_pareto_point(arm, arm_records[arm]) for arm in arm_order
  )
  pareto_points = identify_pareto_frontier(raw_points)

  # Pool all executed runs to quantify cloud latency-vs-bytes coupling (RQ5).
  all_lats: list[float] = []
  all_gb: list[float] = []
  for arm in arm_order:
    for rec in arm_records[arm]:
      all_lats.append(rec.uncached_latency_ms + rec.middleware_latency_ms)
      all_gb.append(rec.bytes_scanned / _BYTES_PER_GIB)
  # Spearman rho tests whether query latency decouples from cloud scan billing.
  rho_lat_bytes = (
      compute_latency_bytes_coupling(all_lats, all_gb)
      if len(all_lats) >= 2
      else 0.0
  )

  # Compute exact Holm-Bonferroni McNemar & Wilcoxon stats vs `GCP-CA + Argus-MCP`.
  focal_recs = arm_records[ARM_GCP_CA_ARGUS_MCP]
  focal_eval = _to_minimal_eval_records(focal_recs)
  peer_arms = (ARM_BQ_RAW, ARM_GCP_CA_BASE, ARM_GCP_CA_CATALOG)
  raw_mc_ps: list[float] = []
  wil_bytes_ps: list[float] = []
  wil_lat_ps: list[float] = []
  for peer in peer_arms:
    # Pair identical task IDs across arms for exact binomial and rank testing.
    p_recs = arm_records[peer]
    raw_mc_ps.append(
        compute_mcnemar_p_value(_to_minimal_eval_records(p_recs), focal_eval)
    )
    wil_bytes_ps.append(
        compute_wilcoxon_signed_rank_p_value(
            [float(r.bytes_scanned) for r in p_recs],
            [float(r.bytes_scanned) for r in focal_recs],
        )
    )
    wil_lat_ps.append(
        compute_wilcoxon_signed_rank_p_value(
            [r.uncached_latency_ms + r.middleware_latency_ms for r in p_recs],
            [r.uncached_latency_ms + r.middleware_latency_ms for r in focal_recs],
        )
    )
  # Apply step-down Holm-Bonferroni FWER adjustment over all 3 peer arms.
  holm_ps = adjust_p_values_holm_bonferroni(raw_mc_ps)
  sig_rows = tuple(
      BigQueryArmSignificance(
          baseline_arm=peer,
          raw_mcnemar_p=mc_p,
          holm_mcnemar_p=h_p,
          bytes_wilcoxon_p=wb_p,
          latency_wilcoxon_p=wl_p,
      )
      for peer, mc_p, h_p, wb_p, wl_p in zip(
          peer_arms, raw_mc_ps, holm_ps, wil_bytes_ps, wil_lat_ps, strict=True
      )
  )

  # Sum total GiB saved by deterministic Argus-MCP partition guards.
  total_saved_gb = round(
      sum(r.bytes_saved for r in focal_recs) / _BYTES_PER_GIB, 4
  )
  # Render publication-ready booktabs LaTeX table for manuscript inclusion.
  latex_tex = render_bigquery_pareto_latex_table(
      pareto_points, caption=caption, label=label
  )
  return BigQuerySuiteEvaluation(
      suite_name=suite_name,
      pareto_points=pareto_points,
      records_by_arm=tuple((arm, tuple(arm_records[arm])) for arm in arm_order),
      significance_vs_argus=sig_rows,
      spearman_latency_bytes_rho=rho_lat_bytes,
      total_bytes_saved_gb=total_saved_gb,
      latex_table=latex_tex,
  )
