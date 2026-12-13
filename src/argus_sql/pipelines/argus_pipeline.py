"""Argus-SQL hybrid sweet-spot pipeline with full component ablation toggles.

Unifies four complementary mechanisms into a single low-latency architecture:
1. Voice & Intent Canonicalization (`canonicalize_intent`)
2. Character 3-Gram Value Grounding + Steiner FK-Closure (`link_schema_with_fk_closure`)
3. Complexity-Gated Batch Candidate Synthesis (Fast-Path K=1 vs Diverse K=3)
4. Semantic Invariant Verification, Zero-Token Algebraic Repair & Consensus
"""

import pathlib
import re
import time

# Invariant: import contracts and ports for adapters and pipelines.
from argus_sql.adapters.types import BatchLLMPort
from argus_sql.adapters.types import LLMCompletionRequest
from argus_sql.contracts.types import DatabaseSchema
from argus_sql.contracts.types import ExecutionOutcome
from argus_sql.contracts.types import IntentFrame
from argus_sql.contracts.types import NLQueryTask
from argus_sql.contracts.types import PipelinePrediction
from argus_sql.contracts.types import QueryDifficulty
from argus_sql.contracts.types import SQLCandidate
from argus_sql.linking.fk_schema_linker import link_schema_with_fk_closure
from argus_sql.linking.llm_intent_extractor import canonicalize_intent_with_metrics
from argus_sql.linking.types import IntentExtractorPort
from argus_sql.linking.types import SchemaLinkerConfig
from argus_sql.linking.types import SchemaLinkerPort
from argus_sql.linking.value_retriever import CellValueRetriever
from argus_sql.metadata.types import MetadataCatalogPort
from argus_sql.pipelines.exceptions import PipelineExecutionError
from argus_sql.pipelines.prompt_templates import SQLITE_SYSTEM_PROMPT
from argus_sql.pipelines.prompt_templates import build_strategy_request
from argus_sql.pipelines.prompt_templates import timed_batch_complete
from argus_sql.pipelines.types import ArgusAblationConfig
from argus_sql.refinement.types import RefinementEnginePort
from argus_sql.sandbox.sqlite_sandbox import SQLiteReadOnlySandbox
from argus_sql.sandbox.sqlite_sandbox import normalize_sql_for_dedup
from argus_sql.verification.consensus_arbiter import verify_and_rank_candidates
from argus_sql.verification.semantic_verifier import audit_candidate_invariants
from argus_sql.verification.sql_repairer import apply_algebraic_sql_repairs
from argus_sql.verification.sql_repairer import build_diagnostic_repair_prompt
from argus_sql.verification.types import QueryJudgePort
from argus_sql.verification.types import VerifierConfig


def _is_empty_or_all_null(outcome: ExecutionOutcome) -> bool:
  """Returns True when `outcome` returned 0 rows or a single all-NULL row.

  Args:
    outcome: Sandbox execution outcome under inspection.

  Returns:
    True if outcome is empty or contains only NULL cells, False otherwise.
  """
  # Outcome invariant: check for empty set or single-row null scalar result.
  return outcome.row_count == 0 or (
      outcome.row_count == 1
      and bool(outcome.rows)
      and all(cell is None for cell in outcome.rows[0])
  )


def _merge_algebraic_repair(
    candidates: list[SQLCandidate],
    outcomes: list[ExecutionOutcome],
    repaired_flags: list[bool],
    orig_idx: int,
    rep_cand: SQLCandidate,
    rep_out: ExecutionOutcome,
) -> None:
  """Merges a succeeded algebraic rewrite without double-counting support.

  Args:
    candidates: Mutable list of SQLCandidate items.
    outcomes: Mutable list of ExecutionOutcome items.
    repaired_flags: Mutable list of boolean flags marking repaired candidates.
    orig_idx: Index of parent candidate being rewritten.
    rep_cand: Repaired SQLCandidate contract.
    rep_out: ExecutionOutcome of repaired candidate.
  """
  # Ignore failed rewrites or whitespace-only no-ops matching parent SQL.
  if not rep_out.succeeded:
    return
  orig_cand = candidates[orig_idx]
  orig_out = outcomes[orig_idx]
  # Deduplication invariant: skip rewrites that normalize to identical SQL.
  if normalize_sql_for_dedup(rep_cand.sql) == normalize_sql_for_dedup(
      orig_cand.sql
  ):
    return

  orig_empty_or_null = _is_empty_or_all_null(orig_out)
  rep_empty_or_null = _is_empty_or_all_null(rep_out)
  # Discard algebraic rewrites (e.g., `AND col IS NOT NULL`) that wipe out a
  # valid non-empty parent result into 0 rows or an all-NULL scalar row.
  if orig_out.succeeded and not orig_empty_or_null and rep_empty_or_null:
    return

  same_output = (
      orig_out.succeeded
      and bool(rep_out.result_signature)
      and rep_out.result_signature == orig_out.result_signature
  )
  both_empty_or_null = (
      orig_out.succeeded and orig_empty_or_null and rep_empty_or_null
  )
  # Upgrade in-place when execution output matches parent (or both stay empty)
  # so dialect cleanup never inflates cluster vote count!
  if orig_out.succeeded and (same_output or both_empty_or_null):
    candidates[orig_idx] = rep_cand
    outcomes[orig_idx] = rep_out
    repaired_flags[orig_idx] = True
  else:
    # Append distinct hypothesis to candidate and outcome sequences.
    candidates.append(rep_cand)
    outcomes.append(rep_out)
    repaired_flags.append(True)


class ArgusSQLPipeline:
  """Proposed Argus-SQL hybrid pipeline balancing accuracy, cost, and latency."""

  def __init__(
      self,
      llm: BatchLLMPort,
      sandbox: SQLiteReadOnlySandbox,
      config: ArgusAblationConfig | None = None,
      intent_llm: BatchLLMPort | IntentExtractorPort | None = None,
      schema_linker: SchemaLinkerPort | None = None,
      metadata_catalog: MetadataCatalogPort | None = None,
      query_judge: QueryJudgePort | None = None,
      refinement_engine: RefinementEnginePort | None = None,
  ) -> None:
    """Initializes Argus-SQL with swappable adapters and ablation flags.

    Args:
      llm: BatchLLMPort completion adapter.
      sandbox: Read-only SQLite execution sandbox.
      config: Optional ArgusAblationConfig for leave-one-out ablation sweeps.
      intent_llm: Optional fast `flash-lite` Stage 1 intent extractor port.
      schema_linker: Optional pluggable SchemaLinkerPort adapter.
      metadata_catalog: Optional MetadataCatalogPort domain service.
      query_judge: Optional QueryJudgePort for multi-candidate arbitration.
      refinement_engine: Optional RefinementEnginePort self-correction service.
    """
    # LLM and sandbox adapters.
    self._llm = llm
    self._sandbox = sandbox
    self._config = config or ArgusAblationConfig()
    self._intent_llm = intent_llm
    # Synthesized domain ports for enterprise operational architecture.
    self._schema_linker = schema_linker
    self._metadata_catalog = metadata_catalog
    self._query_judge = query_judge
    self._refinement_engine = refinement_engine

  @property
  def system_name(self) -> str:
    """Returns configured system or ablation label."""
    # Label invariant: reflect active ablation configuration in system label.
    return self._config.system_name

  @property
  def schema_linker(self) -> SchemaLinkerPort | None:
    """Returns configured SchemaLinkerPort adapter or None."""
    # Inspection invariant: expose configured schema linker port.
    return self._schema_linker

  @property
  def metadata_catalog(self) -> MetadataCatalogPort | None:
    """Returns configured MetadataCatalogPort adapter or None."""
    # Inspection invariant: expose configured metadata catalog port.
    return self._metadata_catalog

  @property
  def query_judge(self) -> QueryJudgePort | None:
    """Returns configured QueryJudgePort adapter or None."""
    # Inspection invariant: expose configured query judge port.
    return self._query_judge

  @property
  def refinement_engine(self) -> RefinementEnginePort | None:
    """Returns configured RefinementEnginePort adapter or None."""
    # Inspection invariant: expose configured self-correction engine port.
    return self._refinement_engine

  def _build_intent_with_metrics(
      self, task: NLQueryTask
  ) -> tuple[IntentFrame, int, float, float, int]:
    """Canonicalizes intent with token, uncached latency, and cache metrics.

    Args:
      task: NLQueryTask containing question and evidence.

    Returns:
      Tuple `(intent, consumed_tokens, observed_ms, uncached_ms, cache_hits)`.
    """
    # Voice normalization invariant: canonicalize spoken utterances when enabled.
    if self._config.enable_voice_canonicalizer:
      return canonicalize_intent_with_metrics(
          task.question, task.evidence, extractor=self._intent_llm
      )
    # Default intent invariant: construct standard IntentFrame without LLM pass.
    return (
        IntentFrame(
            raw_question=task.question,
            canonical_question=task.question.strip(),
            disfluencies_removed=0,
            entities=(),
            requires_floating_division=("/" in task.evidence),
            requires_extrema_order=False,
            expected_projection_arity=1,
            complexity=QueryDifficulty.MODERATE,
            evidence=task.evidence,
        ),
        0,
        0.0,
        0.0,
        0,
    )

  def _build_intent_with_tokens(self, task: NLQueryTask) -> tuple[IntentFrame, int]:
    """Canonicalizes intent via optional flash-lite port or deterministic FSM.

    Args:
      task: NLQueryTask containing question and evidence.

    Returns:
      Tuple of (canonicalized_intent, consumed_tokens).
    """
    intent, tokens, _, _, _ = self._build_intent_with_metrics(task)
    return (intent, tokens)

  def _build_intent(self, task: NLQueryTask) -> IntentFrame:
    """Canonicalizes spoken/written intent when enabled, else wraps raw text.

    Args:
      task: Target NLQueryTask.

    Returns:
      Canonicalized IntentFrame contract.
    """
    # Intent extraction invariant: delegate to token-accounting method.
    intent, _ = self._build_intent_with_tokens(task)
    return intent

  def predict(
      self,
      task: NLQueryTask,
      schema: DatabaseSchema | None = None,
      db_path: pathlib.Path | None = None,
      value_retriever: CellValueRetriever | None = None,
  ) -> PipelinePrediction:
    """Executes the 4-stage Argus-SQL synthesis and verification pipeline.

    Args:
      task: Target NLQueryTask (clean text or Voice-BIRD utterance).
      schema: Optional relational DatabaseSchema (resolved via catalog if omitted).
      db_path: Optional read-only SQLite database path.
      value_retriever: Optional pre-built 3-gram CellValueRetriever.

    Returns:
      PipelinePrediction with winning SQL, telemetry, and ablation metadata.

    Raises:
      PipelineExecutionError: If schema is missing and cannot be resolved from catalog.
    """
    start_ns = time.perf_counter_ns()
    cfg = self._config

    # Schema resolution invariant: fetch from catalog if not provided directly.
    resolved_schema = schema
    if resolved_schema is None and self._metadata_catalog is not None:
      resolved_schema = self._metadata_catalog.get_database_schema(task.db_id)

    # Validation invariant: fail fast if schema cannot be resolved.
    if resolved_schema is None:
      raise PipelineExecutionError(
          f"Database schema for '{task.db_id}' must be provided directly or via MetadataCatalogPort."
      )

    # Stage 1: Voice & Intent Canonicalization (FSM + optional flash-lite pass).
    intent, intent_tokens, obs_llm_ms, uncached_llm_ms, cache_hits = (
        self._build_intent_with_metrics(task)
    )

    # Stage 2: 3-Gram Cell Value Grounding + Steiner FK-Closure Schema Linking.
    # Grounding invariant: retrieve cell literal matches across databases.
    matches = ()
    if cfg.enable_value_grounding:
      if self._metadata_catalog is not None:
        if (
            db_path is not None
            and hasattr(self._metadata_catalog, "is_cell_index_built")
            and not self._metadata_catalog.is_cell_index_built(task.db_id)
            and hasattr(self._metadata_catalog, "hydrate_from_sqlite")
        ):
          self._metadata_catalog.hydrate_from_sqlite(
              task.db_id, db_path, resolved_schema, skip_if_hydrated=True
          )
        # Prefer full IntentFrame retrieval to preserve multi-word entities & disambiguation.
        if hasattr(self._metadata_catalog, "find_cell_matches_for_intent"):
          matches = self._metadata_catalog.find_cell_matches_for_intent(
              task.db_id, intent
          )
        else:
          query_words = tuple(
              dict.fromkeys(
                  list(intent.entities)
                  + re.findall(
                      r"\w+",
                      f"{intent.canonical_question} {task.evidence} {task.question}",
                  )
              )
          )
          matches = self._metadata_catalog.find_cell_matches(
              task.db_id, query_words
          )
      elif db_path is not None:
        retriever = value_retriever or CellValueRetriever.from_schema_and_sqlite(
            resolved_schema, db_path
        )
        matches = retriever.retrieve(intent)

    # Linking invariant: prune distractors while recovering intermediate FK join bridge tables.
    if self._schema_linker is not None:
      # Pluggable schema linking via SchemaLinkerPort.
      linked = self._schema_linker.link_schema(
          schema=resolved_schema,
          question=intent.canonical_question,
          evidence=task.evidence,
          value_matches=matches,
      )
    else:
      # Baseline schema linking with foreign-key closure.
      linked = link_schema_with_fk_closure(
          schema=resolved_schema,
          intent=intent,
          evidence=task.evidence,
          value_matches=matches,
          config=SchemaLinkerConfig(
              enable_fk_closure=cfg.enable_fk_closure,
              enable_value_grounding=cfg.enable_value_grounding,
          ),
      )

    # Stage 3: Adaptive Complexity-Gated Batch Candidate Generation.
    # Routing invariant: simple queries take the K=1 voice-latency fast path.
    use_fast_path = (
        cfg.enable_adaptive_routing
        and intent.complexity == QueryDifficulty.SIMPLE
        and not task.evidence.strip()
    )
    if use_fast_path:
      strategies = (("formula_defensive", 0.0),)
    else:
      strategies = (
          ("decomposed_cot", 0.0),
          ("formula_defensive", 0.0),
          ("skeleton_minimal", 0.1),
      )

    # Assemble completion requests for all generation strategies.
    batch_reqs = tuple(
        build_strategy_request(
            request_id=f"{task.question_id}-argus-{idx}",
            ddl_prompt=linked.ddl_prompt,
            question=intent.canonical_question,
            evidence=task.evidence,
            strategy_tag=strat,
            temperature=temp,
        )
        for idx, (strat, temp) in enumerate(strategies)
    )
    # Dispatch selected strategies concurrently via BatchLLMPort with timing.
    resps, syn_obs_ms, syn_unc_ms, syn_hits = timed_batch_complete(
        self._llm, batch_reqs
    )
    obs_llm_ms += syn_obs_ms
    uncached_llm_ms += syn_unc_ms
    cache_hits += syn_hits
    total_tokens = intent_tokens + sum(r.logical_tokens for r in resps)

    # Wrap raw completion strings into immutable SQLCandidate contracts.
    candidates: list[SQLCandidate] = [
        SQLCandidate(
            sql=r.sql_text,
            strategy=req.strategy_tag,
            prompt_tokens=r.effective_prompt_tokens,
            completion_tokens=r.effective_completion_tokens,
        )
        for req, r in zip(batch_reqs, resps, strict=True)
    ]
    # Snapshot initial LLM candidates BEFORE Stage 4a/4b repairs mutate the pool
    # so evaluation computes exact Oracle@K and Oracle-Escape rates.
    raw_initial_sqls = tuple(c.sql for c in candidates)
    repaired_flags: list[bool] = [False] * len(candidates)
    llm_repair_invoked = False

    # Stage 4a: Batched Sandbox Execution + Zero-Token Algebraic Dialect Repair.
    # Execution invariant: execute candidates hermetically inside SQLiteReadOnlySandbox.
    if db_path is not None:
      outcomes = list(
          self._sandbox.execute_batch(db_path, [c.sql for c in candidates])
      )
    else:
      outcomes = [ExecutionOutcome(succeeded=True) for _ in candidates]

    # Deterministically rewrite SQLite division/NULL traps at 0 LLM token cost.
    if cfg.enable_semantic_verifier and cfg.enable_algebraic_repair:
      algebraic_repairs: list[tuple[int, SQLCandidate]] = []
      if self._refinement_engine is not None:
        # Use pluggable RefinementEnginePort for multi-tier self-correction.
        for idx, (cand, out) in enumerate(zip(candidates, outcomes, strict=True)):
          if hasattr(self._refinement_engine, "repair_with_telemetry"):
            rep_res = self._refinement_engine.repair_with_telemetry(
                candidate=cand,
                outcome=out,
                linked_context=linked,
                question=intent.canonical_question,
                intent=intent,
            )
            rep_c = rep_res.candidate
            total_tokens += rep_res.tokens_consumed
          else:
            rep_c = self._refinement_engine.repair_candidate(
                candidate=cand,
                outcome=out,
                linked_context=linked,
                question=intent.canonical_question,
            )
            delta_tok = max(0, rep_c.prompt_tokens - cand.prompt_tokens)
            total_tokens += delta_tok
          if rep_c.sql != cand.sql:
            algebraic_repairs.append((idx, rep_c))
      else:
        # Fall back to zero-token algebraic repairs.
        for idx, (cand, out) in enumerate(zip(candidates, outcomes, strict=True)):
          issues = audit_candidate_invariants(cand, out, intent, linked)
          if issues:
            rewritten = apply_algebraic_sql_repairs(cand, issues, linked)
            if rewritten is not None:
              algebraic_repairs.append((idx, rewritten))

      # Execute all algebraically repaired candidates together in one batch.
      if algebraic_repairs and db_path is not None:
        rep_outcomes = self._sandbox.execute_batch(
            db_path, [c.sql for _, c in algebraic_repairs]
        )
        for (orig_idx, rep_c), rep_o in zip(
            algebraic_repairs, rep_outcomes, strict=True
        ):
          _merge_algebraic_repair(
              candidates, outcomes, repaired_flags, orig_idx, rep_c, rep_o
          )

    # Stage 4b: Optional LLM Diagnostic Repair only when zero error-free SQL exists.
    # Repair gating invariant: trigger LLM repair only when zero clean SQL exists.
    has_clean_candidate = any(
        out.succeeded
        and not any(
            iss.severity == "ERROR"
            for iss in audit_candidate_invariants(
                cand, out, intent, linked, cfg.enable_semantic_verifier
            )
        )
        for cand, out in zip(candidates, outcomes, strict=True)
    )
    if not has_clean_candidate and cfg.max_llm_repair_rounds > 0 and db_path is not None:
      # Prefer repairing a candidate that parsed & executed in SQLite (e.g., 0
      # rows or division warning) over an empty or syntax-broken completion.
      seed_idx = max(
          range(len(candidates)),
          key=lambda idx: (
              outcomes[idx].succeeded,
              bool(candidates[idx].sql.strip()),
              -idx,
          ),
      )
      seed_cand = candidates[seed_idx]
      primary_issues = audit_candidate_invariants(
          seed_cand,
          outcomes[seed_idx],
          intent,
          linked,
          cfg.enable_semantic_verifier,
      )
      if primary_issues:
        other_failed = tuple(
            c.sql
            for idx, c in enumerate(candidates)
            if idx != seed_idx and c.sql.strip()
        )
        rep_prompt = build_diagnostic_repair_prompt(
            intent.canonical_question,
            task.evidence,
            linked.ddl_prompt,
            seed_cand,
            primary_issues,
            failed_sqls=other_failed,
        )
        rep_req = LLMCompletionRequest(
            request_id=f"{task.question_id}-argus-llm-rep",
            system_prompt=SQLITE_SYSTEM_PROMPT,
            user_prompt=rep_prompt,
            strategy_tag="repair",
        )
        # Execute single-element batch through the unified BatchLLMPort adapter.
        rep_resps, rep_obs_ms, rep_unc_ms, rep_hits = timed_batch_complete(
            self._llm, (rep_req,)
        )
        rep_resp = rep_resps[0]
        obs_llm_ms += rep_obs_ms
        uncached_llm_ms += rep_unc_ms
        cache_hits += rep_hits
        llm_repair_invoked = True
        total_tokens += rep_resp.logical_tokens
        rep_cand = SQLCandidate(
            sql=rep_resp.sql_text,
            strategy="argus_llm_repair",
            prompt_tokens=rep_resp.effective_prompt_tokens,
            completion_tokens=rep_resp.effective_completion_tokens,
        )
        rep_out = self._sandbox.execute(db_path, rep_cand.sql)
        candidates.append(rep_cand)
        outcomes.append(rep_out)
        repaired_flags.append(True)
        llm_idx = len(candidates) - 1

        # Harden LLM-repaired SQL with zero-token algebraic dialect rewrites
        # without duplicating votes if the rewrite output matches `rep_out`.
        if cfg.enable_semantic_verifier and cfg.enable_algebraic_repair:
          rep_issues = audit_candidate_invariants(
              rep_cand, rep_out, intent, linked
          )
          if rep_issues:
            post_alg = apply_algebraic_sql_repairs(rep_cand, rep_issues, linked)
            if post_alg is not None:
              post_out = self._sandbox.execute(db_path, post_alg.sql)
              _merge_algebraic_repair(
                  candidates,
                  outcomes,
                  repaired_flags,
                  llm_idx,
                  post_alg,
                  post_out,
              )

    # Stage 4c: Invariant-Weighted Execution Consensus Arbitration.
    # Penalizes integer-truncated or NULL-order-vulnerable clusters automatically.
    if self._query_judge is not None:
      if hasattr(self._query_judge, "select_best_with_metrics"):
        winner, all_verified, judge_tokens, j_obs_ms, j_unc_ms, j_hits = (
            self._query_judge.select_best_with_metrics(
                candidates=candidates,
                outcomes=outcomes,
                linked_context=linked,
                question=intent.canonical_question,
                intent=intent,
                repaired_flags=repaired_flags,
            )
        )
        obs_llm_ms += j_obs_ms
        uncached_llm_ms += j_unc_ms
        cache_hits += j_hits
        total_tokens += judge_tokens
      elif hasattr(self._query_judge, "select_best_with_telemetry"):
        winner, all_verified, judge_tokens = (
            self._query_judge.select_best_with_telemetry(
                candidates=candidates,
                outcomes=outcomes,
                linked_context=linked,
                question=intent.canonical_question,
                intent=intent,
                repaired_flags=repaired_flags,
            )
        )
        total_tokens += judge_tokens
      else:
        # Arbitration invariant: use pluggable QueryJudgePort for multi-candidate judging.
        winner = self._query_judge.select_best_candidate(
            candidates=candidates,
            outcomes=outcomes,
            linked_context=linked,
            question=intent.canonical_question,
        )
        _, all_verified, _ = verify_and_rank_candidates(
            candidates=candidates,
            outcomes=outcomes,
            intent=intent,
            linked_schema=linked,
            config=VerifierConfig(
                enable_semantic_invariants=cfg.enable_semantic_verifier,
                enable_algebraic_repair=cfg.enable_algebraic_repair,
            ),
            repaired_flags=repaired_flags,
        )
    else:
      # Consensus invariant: verify and rank candidates with default consensus arbiter.
      winner, all_verified, _ = verify_and_rank_candidates(
          candidates=candidates,
          outcomes=outcomes,
          intent=intent,
          linked_schema=linked,
          config=VerifierConfig(
              enable_semantic_invariants=cfg.enable_semantic_verifier,
              enable_algebraic_repair=cfg.enable_algebraic_repair,
          ),
          repaired_flags=repaired_flags,
      )

    # Record fine-grained stage telemetry for ablation analysis and paper plots.
    elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
    local_mw_ms = round(max(0.0, elapsed_ms - obs_llm_ms), 3)
    metadata = (
        ("fast_path", str(use_fast_path)),
        ("bridge_tables", ",".join(linked.bridge_tables_added)),
        ("grounded_values", str(len(linked.value_matches))),
        ("disfluencies_removed", str(intent.disfluencies_removed)),
        ("intent_tokens", str(intent_tokens)),
    )
    # Emit immutable prediction contract containing winning SQL and trace.
    return PipelinePrediction(
        question_id=task.question_id,
        db_id=task.db_id,
        system_name=self.system_name,
        final_sql=winner.candidate.sql,
        latency_ms=round(elapsed_ms, 3),
        total_tokens=total_tokens,
        verified_candidates=all_verified,
        metadata=metadata,
        uncached_llm_latency_ms=round(uncached_llm_ms, 3),
        local_middleware_ms=local_mw_ms,
        cache_hit_count=cache_hits,
        raw_candidate_sqls=raw_initial_sqls,
        llm_repair_invoked=llm_repair_invoked,
    )
