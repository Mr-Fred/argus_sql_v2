"""Controlled, backbone-matched RQ3 cloud-context emulation pipelines.

Implements three zero-leakage NL2SQL pipelines on shared `BatchLLMPort` and
`SQLiteReadOnlySandbox` ports—isolating enterprise cloud context patterns from
foundation-model selection and emitting full Step 0 latency/cache telemetry:
- `SnowflakePatternPipeline` (`P_Snowflake_SemanticYAML`)
- `DatabricksPatternPipeline` (`P_Databricks_GrainViews`)
- `GoogleCatalogPatternPipeline` (`P_Google_KnowledgeCatalog`)
Plus `build_cloud_pattern_systems(...)` pairing them with `Synthesized Argus-SQL`.
"""

from collections import deque
from collections.abc import Sequence
import logging
import pathlib
import time

from argus_sql.adapters.types import BatchLLMPort
from argus_sql.adapters.types import LLMCompletionRequest
from argus_sql.cloud_patterns.exceptions import CloudPatternError
from argus_sql.cloud_patterns.types import CloudPatternConfig
from argus_sql.cloud_patterns.types import VerifiedQueryExample
from argus_sql.cloud_patterns.verified_query_store import ZeroLeakageVerifiedQueryStore
from argus_sql.cloud_patterns.verified_query_store import assert_zero_leakage
from argus_sql.cloud_patterns.verified_query_store import build_verified_examples_from_tasks
from argus_sql.cloud_patterns.verified_query_store import render_semantic_yaml
from argus_sql.cloud_patterns.verified_query_store import synthesize_semantic_view
from argus_sql.contracts.schema_ddl_renderer import render_schema_ddl
from argus_sql.contracts.types import DatabaseSchema
from argus_sql.contracts.types import IntentFrame
from argus_sql.contracts.types import LinkedSchemaContext
from argus_sql.contracts.types import NLQueryTask
from argus_sql.contracts.types import PipelinePrediction
from argus_sql.contracts.types import QueryDifficulty
from argus_sql.contracts.types import SQLCandidate
from argus_sql.contracts.types import ValueMatch
from argus_sql.contracts.types import VerifiedCandidate
from argus_sql.linking.hybrid_grain_linker import HybridGrainLinker
from argus_sql.linking.hybrid_grain_linker import classify_grain_role
from argus_sql.linking.intent_canonicalizer import extract_raw_entities
from argus_sql.linking.schema_graph import build_compound_vocabulary
from argus_sql.linking.schema_graph import resolve_effective_foreign_keys
from argus_sql.linking.schema_graph import tokenize_identifier
from argus_sql.linking.types import GrainRole
from argus_sql.linking.types import SchemaLinkerConfig
from argus_sql.linking.value_retriever import CellValueRetriever
from argus_sql.metadata.catalog_manager import EnterpriseCatalogManager
from argus_sql.pipelines.argus_pipeline import ArgusSQLPipeline
from argus_sql.pipelines.ensemble_baselines import build_uncleaned_intent
from argus_sql.pipelines.prompt_templates import SQLITE_SYSTEM_PROMPT
from argus_sql.pipelines.prompt_templates import build_strategy_request
from argus_sql.pipelines.prompt_templates import timed_batch_complete
from argus_sql.pipelines.types import ArgusAblationConfig
from argus_sql.refinement.multi_tier_refiner import MultiTierRefinementEngine
from argus_sql.sandbox.sqlite_sandbox import SQLiteReadOnlySandbox
from argus_sql.verification.consensus_arbiter import verify_and_rank_candidates
from argus_sql.verification.hybrid_arbiter import HierarchicalHybridArbiter
from argus_sql.verification.types import VerifierConfig

# Module-level logger following Google Python Style Guide lazy-% conventions.
_LOGGER = logging.getLogger(__name__)

# Hard upper bound matching Databricks Genie scoped domain-space guidance.
_DATABRICKS_HARD_TABLE_CAP: int = 5

# Prompt character ceiling for `P_Snowflake_SemanticYAML` (~9k tokens) so wide
# schemas (e.g., 115-column `Match` in `european_football_2`) stay inside local
# GPU context windows without duplicating verbose physical DDL.
_SNOWFLAKE_MAX_PROMPT_CHARS: int = 36_000

# Multi-path synthesis strategies used by Google Cloud Knowledge Catalog arm.
_GOOGLE_MULTIPATH_STRATEGIES: tuple[tuple[str, float], ...] = (
    ("decomposed_cot", 0.0),
    ("formula_defensive", 0.0),
    ("skeleton_minimal", 0.1),
)

# Lexical cues flagging floating-point ratio intent for semantic auditing.
_RATIO_INTENT_CUES: tuple[str, ...] = (
    "rate", "ratio", "percentage", "percent", "proportion", "share",
)

# Lexical cues flagging superlative ordering intent for NULL-ASC auditing.
_EXTREMA_INTENT_CUES: tuple[str, ...] = (
    "lowest", "highest", "smallest", "largest", "minimum", "maximum", "top",
)


def _score_table_direct_relevance(
    schema: DatabaseSchema,
    question: str,
    evidence: str,
    value_matches: Sequence[ValueMatch],
) -> dict[str, float]:
  """Scores direct query relevance per table to guide bridge-preserving pruning."""
  # Build dynamic compound vocabulary so concatenated table names split cleanly.
  vocab = build_compound_vocabulary((question, evidence))
  combined_tokens = tokenize_identifier(question, vocab) | tokenize_identifier(evidence, vocab)

  # Index grounded cell-value hit scores by lowercase table identifier.
  val_boost: dict[str, float] = {}
  for match in value_matches:
    t_low = match.table_name.lower()
    val_boost[t_low] = max(val_boost.get(t_low, 0.0), match.similarity_score)

  scores: dict[str, float] = {}
  # Evaluate table name, non-key column overlap, and grounded literal boosts.
  for table in schema.tables:
    t_low = table.name.lower()
    # Discount orphan backup `*_legacy` tables unless explicitly requested.
    if "legacy" in t_low and t_low not in combined_tokens:
      scores[t_low] = 0.0
      continue
    t_tokens = tokenize_identifier(table.name, vocab)
    table_overlap = len(t_tokens & combined_tokens) / max(1, len(t_tokens)) if t_tokens else 0.0
    best_col = 0.0
    for col in table.columns:
      c_tokens = tokenize_identifier(f"{col.name} {col.description}", vocab)
      if not c_tokens:
        continue
      # Cap denominator at 4 so descriptive column metadata is never penalized.
      c_ov = len(c_tokens & combined_tokens) / max(1, min(len(c_tokens), 4))
      if c_ov > best_col:
        best_col = c_ov
    # Weight grounded cell hits highest because they pin exact filter tables.
    scores[t_low] = round((1.4 * table_overlap) + best_col + (1.8 * val_boost.get(t_low, 0.0)), 6)
  return scores


def _shortest_path_from_kept(
    kept_set: set[str],
    target_low: str,
    adjacency: dict[str, list[str]],
) -> list[str] | None:
  """Finds shortest undirected FK path from any node in `kept_set` to `target_low`."""
  # Zero hops needed when the target table is already admitted.
  if target_low in kept_set:
    return []
  # Multi-source BFS starts simultaneously from every already-admitted table.
  queue: deque[tuple[str, list[str]]] = deque((node, []) for node in sorted(kept_set))
  visited = set(kept_set)
  while queue:
    curr, path = queue.popleft()
    for neighbor in adjacency.get(curr, ()):
      if neighbor in visited:
        continue
      next_path = [*path, neighbor]
      # Return immediately on first hit because BFS guarantees minimum hop count.
      if neighbor == target_low:
        return next_path
      visited.add(neighbor)
      queue.append((neighbor, next_path))
  return None


def build_grain_scoped_context(
    schema: DatabaseSchema,
    question: str,
    evidence: str = "",
    value_matches: Sequence[ValueMatch] = (),
    linker: HybridGrainLinker | None = None,
    max_tables: int = _DATABRICKS_HARD_TABLE_CAP,
) -> tuple[LinkedSchemaContext, str]:
  """Builds a Databricks-style grain-typed schema context capped to `<= 5` tables.

  Runs `HybridGrainLinker` and, whenever more than `min(5, max_tables)` tables
  are selected on wide schemas, prunes tables atomically along shortest FK
  bridge paths so every admitted query endpoint retains its connecting join
  bridges within the hard `<= 5` table budget.

  Args:
    schema: Target DatabaseSchema contract.
    question: Natural-language question text.
    evidence: Optional external domain knowledge / formula specification.
    value_matches: Optional grounded database cell literals.
    linker: Optional HybridGrainLinker instance.
    max_tables: Requested table cap (strictly clamped to `[1, 5]`).

  Returns:
    Pair `(scoped_linked_context, grain_view_annotations_text)`.

  Raises:
    CloudPatternError: If `max_tables < 1` or `schema.tables` is empty.
  """
  # Reject invalid caps or empty schemas before invoking graph linking.
  if max_tables < 1:
    raise CloudPatternError(f"max_tables must be >= 1, got {max_tables}.")
  if not schema.tables:
    raise CloudPatternError(f"Cannot build grain-scoped context for empty schema '{schema.db_id}'.")

  # Enforce hard Databricks Genie ceiling (`<= 5` tables/views).
  effective_cap = min(_DATABRICKS_HARD_TABLE_CAP, max_tables)
  active_linker = linker or HybridGrainLinker()
  linked = active_linker.link_schema(
      schema=schema, question=question, evidence=evidence, value_matches=value_matches
  )
  effective_fks = resolve_effective_foreign_keys(schema, enable_implicit=True)

  # Build undirected FK adjacency over effective FKs for bridge-preserving BFS.
  # Treating FKs as undirected lets BFS traverse child->parent and parent->child hops.
  adjacency: dict[str, list[str]] = {}
  for fk in effective_fks:
    src, dst = fk.source_table.lower(), fk.target_table.lower()
    # Deduplicate parallel foreign-key edges between the same table pair.
    if dst not in adjacency.setdefault(src, []):
      adjacency[src].append(dst)
    if src not in adjacency.setdefault(dst, []):
      adjacency[dst].append(src)
  # Sort neighbor lists so tie-breaking stays 100% deterministic across runs.
  for neighbors in adjacency.values():
    neighbors.sort()

  # Map schema metadata for deterministic ordering and bridge-preserving capping.
  table_by_low = {t.name.lower(): t for t in schema.tables}
  table_order = {t.name.lower(): idx for idx, t in enumerate(schema.tables)}
  linked_low = [t.lower() for t in linked.selected_tables]
  # Score tables purely on direct query evidence to separate endpoints from bridges.
  direct_scores = _score_table_direct_relevance(schema, question, evidence, value_matches)

  # Prune only when linked subgraph exceeds the strict <= 5 table budget.
  if len(linked_low) <= effective_cap:
    kept_set = set(linked_low)
    retained_bridges_low = [b.lower() for b in linked.bridge_tables_added if b.lower() in kept_set]
  else:
    # Rank linked tables by direct query relevance so primary endpoints lead.
    # Pure bridge tables without direct lexical hits rank after primary endpoints.
    bridge_hint_low = {b.lower() for b in linked.bridge_tables_added}
    primary_ranked = sorted(
        linked_low,
        key=lambda t_low: (
            t_low not in bridge_hint_low or direct_scores.get(t_low, 0.0) > 0.0,
            direct_scores.get(t_low, 0.0),
            -table_order.get(t_low, 0),
        ),
        reverse=True,
    )
    # Seed admitted set with the single highest-relevance target table.
    kept_set = {primary_ranked[0]}
    retained_bridges_low = []

    # Pass 1: Admit highest-scoring FK-connected endpoints WITH full FK bridges.
    # Atomic path admission ensures no endpoint enters without its join chain.
    for cand in primary_ranked[1:]:
      if cand in kept_set or len(kept_set) >= effective_cap:
        continue
      path = _shortest_path_from_kept(kept_set, cand, adjacency)
      if path is None:
        continue
      new_nodes = [n for n in path if n not in kept_set and n in table_by_low]
      # Admit endpoint and every intermediate FK bridge atomically within budget.
      if len(kept_set) + len(new_nodes) <= effective_cap:
        for node in new_nodes:
          kept_set.add(node)
          # Record intermediate hops separately for bridge-recovery telemetry.
          if node != cand and node not in retained_bridges_low:
            retained_bridges_low.append(node)

    # Pass 2: Fill remaining slots (< cap) with adjacent or high-scoring tables.
    # Prioritize 1-hop FK neighbors over disconnected tables when budget remains.
    if len(kept_set) < effective_cap:
      remaining = sorted(
          [t for t in linked_low if t not in kept_set],
          key=lambda t_low: (
              any(nb in kept_set for nb in adjacency.get(t_low, ())),
              direct_scores.get(t_low, 0.0),
              -table_order.get(t_low, 0),
          ),
          reverse=True,
      )
      # Stop strictly once the <= 5 table ceiling is reached.
      for extra in remaining:
        if len(kept_set) >= effective_cap:
          break
        kept_set.add(extra)

  # Preserve canonical schema table ordering and filter FKs/values to kept views.
  ordered_tables = tuple(t.name for t in schema.tables if t.name.lower() in kept_set)
  retained_fks = tuple(
      fk
      for fk in effective_fks
      if fk.source_table.lower() in kept_set and fk.target_table.lower() in kept_set
  )
  filtered_matches = tuple(vm for vm in linked.value_matches if vm.table_name.lower() in kept_set)

  # Keep 100% of GRAIN_KEY and GRAIN_BRIDGE columns on every surviving view.
  linked_col_map = {tbl.lower(): set(cols) for tbl, cols in linked.selected_columns}
  fk_cols_needed: dict[str, set[str]] = {}
  for fk in retained_fks:
    fk_cols_needed.setdefault(fk.source_table.lower(), set()).add(fk.source_column.lower())
    fk_cols_needed.setdefault(fk.target_table.lower(), set()).add(fk.target_column.lower())

  # Assemble column projections per scoped view without ever pruning join keys.
  selected_cols_map: dict[str, tuple[str, ...]] = {}
  for t_name in ordered_tables:
    t_low = t_name.lower()
    t_obj = table_by_low[t_low]
    base_keep = (
        {c.lower() for c in linked_col_map[t_low]}
        if t_low in linked_col_map
        else {c.name.lower() for c in t_obj.columns}
    )
    mandatory = fk_cols_needed.get(t_low, set()) | {
        col.name.lower()
        for col in t_obj.columns
        if classify_grain_role(t_obj.name, col, retained_fks)
        in (GrainRole.GRAIN_KEY, GrainRole.GRAIN_BRIDGE)
    }
    keep_low = base_keep | mandatory
    selected_cols_map[t_name] = tuple(
        col.name for col in t_obj.columns if col.name.lower() in keep_low
    )

  # Render scoped DDL and explicit Grain-Typed View role/join specifications.
  scoped_ddl = render_schema_ddl(
      schema=schema,
      selected_columns=selected_cols_map,
      fk_edges=retained_fks,
      value_matches=filtered_matches,
      include_metadata_comments=True,
  )
  grain_lines: list[str] = [
      f"Scoped Grain-Typed Metric Views ({len(ordered_tables)}/{effective_cap} tables max):"
  ]
  # Emit explicit 4-tier GrainSQL column roles for every retained metric view.
  for t_name in ordered_tables:
    t_obj = table_by_low[t_name.lower()]
    kept_col_set = {c.lower() for c in selected_cols_map[t_name]}
    role_buckets: dict[GrainRole, list[str]] = {role: [] for role in GrainRole}
    for col in t_obj.columns:
      if col.name.lower() in kept_col_set:
        role_buckets[classify_grain_role(t_obj.name, col, retained_fks)].append(col.name)
    grain_lines.append(
        f"  - View {t_name}: "
        f"GRAIN_KEY=[{', '.join(role_buckets[GrainRole.GRAIN_KEY])}] | "
        f"GRAIN_BRIDGE=[{', '.join(role_buckets[GrainRole.GRAIN_BRIDGE])}] | "
        f"MEASURES=[{', '.join(role_buckets[GrainRole.MEASURE])}] | "
        f"DIMENSIONS=[{', '.join(role_buckets[GrainRole.DIMENSION])}]"
    )
  # Emit explicit FK join constraints guarding against measure fanout multiplication.
  if retained_fks:
    grain_lines.append("Explicit Grain Join Constraints (avoid fanout multiplication):")
    for fk in retained_fks:
      grain_lines.append(
          f"  - {fk.source_table}.{fk.source_column} -> {fk.target_table}.{fk.target_column} "
          "(join strictly on GRAIN_BRIDGE/GRAIN_KEY before aggregating MEASURES)"
      )

  # Resolve canonical bridge table names and return frozen LinkedSchemaContext.
  bridge_names = tuple(
      table_by_low[b].name for b in retained_bridges_low if b in table_by_low and b in kept_set
  )
  scoped_context = LinkedSchemaContext(
      db_id=schema.db_id,
      selected_tables=ordered_tables,
      selected_columns=tuple(selected_cols_map.items()),
      fk_closure_edges=retained_fks,
      bridge_tables_added=bridge_names,
      value_matches=filtered_matches,
      ddl_prompt=scoped_ddl,
  )
  return (scoped_context, "\n".join(grain_lines))


def _build_catalog_intent(task: NLQueryTask) -> IntentFrame:
  """Builds a surface IntentFrame with entity spans and invariant cues."""
  # Preserve raw question text (no Stage 1 voice canonicalization) for RQ3 isolation.
  q_low = task.question.lower()
  raw_entities = extract_raw_entities(task.question, task.evidence)
  # Flag ratio and extrema cues so invariant-clean consensus catches silent traps.
  needs_div = ("/" in task.evidence) or any(cue in q_low for cue in _RATIO_INTENT_CUES)
  needs_extrema = any(cue in q_low for cue in _EXTREMA_INTENT_CUES)
  return IntentFrame(
      raw_question=task.question,
      canonical_question=task.question.strip(),
      disfluencies_removed=0,
      entities=raw_entities,
      requires_floating_division=needs_div,
      requires_extrema_order=needs_extrema,
      expected_projection_arity=1,
      complexity=task.difficulty or QueryDifficulty.MODERATE,
      evidence=task.evidence,
  )


class SnowflakePatternPipeline:
  """RQ3 Cloud Pattern Arm 1: Snowflake Cortex Analyst Semantic YAML + LOQO VQR."""

  def __init__(
      self,
      llm: BatchLLMPort,
      sandbox: SQLiteReadOnlySandbox,
      verified_store: ZeroLeakageVerifiedQueryStore | None = None,
      config: CloudPatternConfig | None = None,
  ) -> None:
    """Initializes `P_Snowflake_SemanticYAML` with shared LLM, sandbox, and VQR.

    Args:
      llm: Shared `BatchLLMPort` completion adapter.
      sandbox: Shared `SQLiteReadOnlySandbox` execution port.
      verified_store: Optional `ZeroLeakageVerifiedQueryStore` holding verified
        NL-to-SQL demonstrations audited under LOQO/LODO rules.
      config: Optional `CloudPatternConfig` controlling VQR `top_k` & isolation.
    """
    # Inject shared Hexagonal ports so LLM backbone matches every RQ3 arm.
    self._llm = llm
    self._sandbox = sandbox
    self._verified_store = verified_store or ZeroLeakageVerifiedQueryStore()
    self._config = config or CloudPatternConfig()

  @property
  def system_name(self) -> str:
    """Returns canonical RQ3 leaderboard name for the Snowflake pattern arm."""
    # Fixed leaderboard identifier matching RQ3 experimental protocol tables.
    return "P_Snowflake_SemanticYAML"

  def predict(
      self,
      task: NLQueryTask,
      schema: DatabaseSchema,
      db_path: pathlib.Path,
      value_retriever: CellValueRetriever | None = None,
  ) -> PipelinePrediction:
    """Generates SQL from auto-synthesized Semantic YAML and zero-leakage VQR.

    Args:
      task: Target NLQueryTask under evaluation.
      schema: Relational DatabaseSchema definition.
      db_path: Path to read-only SQLite database file.
      value_retriever: Unused in Snowflake Semantic YAML emulation arm.

    Returns:
      PipelinePrediction with final SQL and full Step 0 latency/cache telemetry.

    Raises:
      DataLeakageViolationError: If any retrieved demonstration violates LOQO/LODO.
      CloudPatternError: If semantic view synthesis fails.
    """
    # Snowflake Cortex Analyst relies on semantic YAML + VQR rather than 3-gram index.
    del value_retriever
    start_ns = time.perf_counter_ns()
    cfg = self._config

    # 1. Auto-synthesize logical semantic model (dimensions, measures, synonyms).
    semantic_view = synthesize_semantic_view(schema)

    # 2. Retrieve strictly zero-leakage top-k verified SQL demonstrations.
    retrieved_examples = self._verified_store.retrieve(
        target_task=task,
        top_k=cfg.top_k_verified,
        isolation_mode=cfg.isolation_mode,
        min_similarity=cfg.min_similarity,
        schema=schema,
    )
    # Enforce hard zero-leakage invariant directly at the pipeline boundary too.
    assert_zero_leakage(task, retrieved_examples, isolation_mode=cfg.isolation_mode)

    # 3. Render Snowflake-style Semantic Model YAML with embedded verified queries.
    yaml_doc = render_semantic_yaml(
        semantic_view, schema=schema, verified_examples=retrieved_examples
    )

    # 4. Pair Semantic YAML with curated physical CREATE TABLE DDL when compact.
    # On ultra-wide schemas (e.g., 115-column tables), skip duplicate DDL or trim
    # verbose YAML lines so local 16K-context GPU servers never reject HTTP 400.
    curated_cols = {
        tbl.name: tuple(col.name for col in tbl.columns)
        for tbl in schema.tables
        if tbl.name in set(semantic_view.tables)
    }
    ddl_section = ""
    if cfg.include_physical_ddl_in_snowflake:
      curated_ddl = render_schema_ddl(
          schema=schema, selected_columns=curated_cols, include_metadata_comments=True
      )
      if len(yaml_doc) + len(curated_ddl) <= _SNOWFLAKE_MAX_PROMPT_CHARS:
        ddl_section = f"\n\nDatabase Schema:\n{curated_ddl}"
      else:
        # Fall back to compact comment-free DDL only if it fits inside the budget.
        compact_ddl = render_schema_ddl(
            schema=schema, selected_columns=curated_cols, include_metadata_comments=False
        )
        if len(yaml_doc) + len(compact_ddl) <= _SNOWFLAKE_MAX_PROMPT_CHARS:
          ddl_section = f"\n\nDatabase Schema:\n{compact_ddl}"
    # If YAML alone still exceeds budget on extreme schemas, drop redundant synonym lines.
    if len(yaml_doc) > _SNOWFLAKE_MAX_PROMPT_CHARS:
      yaml_doc = "\n".join(
          ln for ln in yaml_doc.splitlines() if not ln.lstrip().startswith("synonyms:")
      )[:_SNOWFLAKE_MAX_PROMPT_CHARS]

    # Assemble prompt placing target `Question:` uniquely at column 0.
    ev_block = f"\nExternal Evidence: {task.evidence}" if task.evidence.strip() else ""
    user_prompt = (
        "Semantic Model YAML (Logical Dimensions, Measures, Synonyms, "
        f"Relationships & Zero-Leakage Verified Queries):\n```yaml\n{yaml_doc}\n```"
        f"{ddl_section}\n\n"
        f"Question: {task.question}{ev_block}\n\n"
        "Instruction: Follow the Semantic Model YAML dimensions, measures, "
        "relationships, and verified_queries patterns above to output a single "
        "valid read-only SQLite SELECT statement answering the Question."
    )
    req = LLMCompletionRequest(
        request_id=f"{task.question_id}-p-snowflake",
        system_prompt=SQLITE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        strategy_tag="snowflake_semantic_yaml",
        temperature=0.0,
    )

    # 5. Dispatch single-pass K=1 completion via timed batch accounting.
    # Single-item batch avoids sequential loop calls and tracks cache hits cleanly.
    resps, obs_llm_ms, uncached_llm_ms, cache_hits = timed_batch_complete(self._llm, (req,))
    resp = resps[0]
    # Wrap SQL output with standalone effective token counts even on cache hits.
    cand = SQLCandidate(
        sql=resp.sql_text,
        strategy="snowflake_semantic_yaml",
        reasoning="",
        prompt_tokens=resp.effective_prompt_tokens,
        completion_tokens=resp.effective_completion_tokens,
    )
    # Execute generated SQL strictly inside the read-only SQLite sandbox.
    outcome = self._sandbox.execute(db_path, cand.sql)

    # 6. Isolate local deterministic middleware latency from remote LLM wait.
    # Subtract observed adapter wall time so cached runs still show real CPU cost.
    elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
    local_mw_ms = round(max(0.0, elapsed_ms - obs_llm_ms), 3)
    # Record zero-leakage VQR IDs and semantic model coverage for RQ3 auditing.
    metadata = (
        ("pattern_arm", "snowflake_semantic_yaml"),
        ("isolation_mode", cfg.isolation_mode),
        ("verified_examples_count", str(len(retrieved_examples))),
        ("verified_example_ids", ",".join(ex.question_id for ex in retrieved_examples)),
        ("semantic_tables", str(len(semantic_view.tables))),
        ("semantic_measures", str(len(semantic_view.measures))),
    )
    # Emit lazy-% debug telemetry without string interpolation overhead.
    _LOGGER.debug(
        "P_Snowflake_SemanticYAML predicted %s with %d verified examples (%s).",
        task.question_id,
        len(retrieved_examples),
        cfg.isolation_mode,
    )
    # Return immutable prediction contract carrying full Step 0 rigor telemetry.
    return PipelinePrediction(
        question_id=task.question_id,
        db_id=task.db_id,
        system_name=self.system_name,
        final_sql=cand.sql,
        latency_ms=round(elapsed_ms, 3),
        total_tokens=resp.logical_tokens,
        verified_candidates=(VerifiedCandidate(cand, outcome),),
        metadata=metadata,
        uncached_llm_latency_ms=round(uncached_llm_ms, 3),
        local_middleware_ms=local_mw_ms,
        cache_hit_count=cache_hits,
        raw_candidate_sqls=(cand.sql,),
        llm_repair_invoked=False,
    )


class DatabricksPatternPipeline:
  """RQ3 Cloud Pattern Arm 2: Databricks Grain-Typed Views strictly `<= 5` tables."""

  def __init__(
      self,
      llm: BatchLLMPort,
      sandbox: SQLiteReadOnlySandbox,
      linker: HybridGrainLinker | None = None,
      config: CloudPatternConfig | None = None,
  ) -> None:
    """Initializes `P_Databricks_GrainViews` with shared ports and grain linker.

    Args:
      llm: Shared `BatchLLMPort` completion adapter.
      sandbox: Shared `SQLiteReadOnlySandbox` execution port.
      linker: Optional `HybridGrainLinker` used for grain-aware table scoping.
      config: Optional `CloudPatternConfig` setting `max_scoped_tables` (`<= 5`).
    """
    # Inject shared ports and configure HybridGrainLinker with view column cap.
    self._llm = llm
    self._sandbox = sandbox
    self._config = config or CloudPatternConfig()
    self._linker = linker or HybridGrainLinker(
        SchemaLinkerConfig(
            max_columns_per_table=self._config.max_columns_per_view,
            enable_fk_closure=True,
            enable_value_grounding=True,
        )
    )

  @property
  def system_name(self) -> str:
    """Returns canonical RQ3 leaderboard name for the Databricks pattern arm."""
    # Fixed leaderboard identifier matching RQ3 experimental protocol tables.
    return "P_Databricks_GrainViews"

  def predict(
      self,
      task: NLQueryTask,
      schema: DatabaseSchema,
      db_path: pathlib.Path,
      value_retriever: CellValueRetriever | None = None,
  ) -> PipelinePrediction:
    """Scopes schema to `<= 5` grain-typed views preserving FK bridges and runs SQL.

    Args:
      task: Target NLQueryTask under evaluation.
      schema: Relational DatabaseSchema definition (narrow or wide).
      db_path: Path to read-only SQLite database file.
      value_retriever: Optional pre-built 3-gram CellValueRetriever for grounding.

    Returns:
      PipelinePrediction with final SQL and full Step 0 latency/cache telemetry.
    """
    start_ns = time.perf_counter_ns()
    cfg = self._config

    # 1. Ground surface entities when a cell value retriever is available.
    matches: Sequence[ValueMatch] = ()
    if value_retriever is not None:
      raw_intent = build_uncleaned_intent(task.question, task.evidence, extract_entities=True)
      matches = value_retriever.retrieve(raw_intent)

    # 2. Scope schema strictly to <= 5 tables/views while preserving FK bridges.
    scoped_ctx, grain_spec = build_grain_scoped_context(
        schema=schema,
        question=task.question,
        evidence=task.evidence,
        value_matches=matches,
        linker=self._linker,
        max_tables=cfg.max_scoped_tables,
    )

    # 3. Compose grain-typed metric view prompt enforcing join/role constraints.
    ev_block = f"\nExternal Evidence: {task.evidence}" if task.evidence.strip() else ""
    user_prompt = (
        f"{grain_spec}\n\n"
        f"Database Schema:\n{scoped_ctx.ddl_prompt}\n\n"
        f"Question: {task.question}{ev_block}\n\n"
        "Instruction: Respect the grain-typed view roles (GRAIN_KEY, "
        "GRAIN_BRIDGE, MEASURES, DIMENSIONS) and explicit join constraints "
        "above to write a single valid read-only SQLite SELECT statement."
    )
    req = LLMCompletionRequest(
        request_id=f"{task.question_id}-p-databricks",
        system_prompt=SQLITE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        strategy_tag="databricks_grain_views",
        temperature=0.0,
    )

    # 4. Dispatch single-pass K=1 completion and record uncached vs local time.
    # Greedy decoding (`temperature=0.0`) matches Snowflake arm for controlled RQ3.
    resps, obs_llm_ms, uncached_llm_ms, cache_hits = timed_batch_complete(self._llm, (req,))
    resp = resps[0]
    # Preserve effective standalone prompt/completion token counts on cache hits.
    cand = SQLCandidate(
        sql=resp.sql_text,
        strategy="databricks_grain_views",
        reasoning="",
        prompt_tokens=resp.effective_prompt_tokens,
        completion_tokens=resp.effective_completion_tokens,
    )
    # Execute candidate strictly inside read-only sandbox before timing stop.
    outcome = self._sandbox.execute(db_path, cand.sql)

    # Compute local deterministic middleware duration and emit Step 0 telemetry.
    elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
    local_mw_ms = round(max(0.0, elapsed_ms - obs_llm_ms), 3)
    # Surface scoped view counts and recovered bridge tables for <= 5 auditing.
    metadata = (
        ("pattern_arm", "databricks_grain_views"),
        ("scoped_table_count", str(len(scoped_ctx.selected_tables))),
        ("scoped_tables", ",".join(scoped_ctx.selected_tables)),
        ("bridge_tables", ",".join(scoped_ctx.bridge_tables_added)),
        ("max_scoped_tables", str(min(_DATABRICKS_HARD_TABLE_CAP, cfg.max_scoped_tables))),
    )
    # Log scoped table and bridge counts via lazy-% structured formatting.
    _LOGGER.debug(
        "P_Databricks_GrainViews scoped %s to %d tables (%d bridges).",
        task.question_id,
        len(scoped_ctx.selected_tables),
        len(scoped_ctx.bridge_tables_added),
    )
    # Return immutable prediction contract without invoking repair rounds.
    return PipelinePrediction(
        question_id=task.question_id,
        db_id=task.db_id,
        system_name=self.system_name,
        final_sql=cand.sql,
        latency_ms=round(elapsed_ms, 3),
        total_tokens=resp.logical_tokens,
        verified_candidates=(VerifiedCandidate(cand, outcome),),
        metadata=metadata,
        uncached_llm_latency_ms=round(uncached_llm_ms, 3),
        local_middleware_ms=local_mw_ms,
        cache_hit_count=cache_hits,
        raw_candidate_sqls=(cand.sql,),
        llm_repair_invoked=False,
    )


class GoogleCatalogPatternPipeline:
  """RQ3 Cloud Pattern Arm 3: Google Knowledge Catalog + Context Cache + K=3."""

  def __init__(
      self,
      llm: BatchLLMPort,
      sandbox: SQLiteReadOnlySandbox,
      catalog: EnterpriseCatalogManager | None = None,
      config: CloudPatternConfig | None = None,
  ) -> None:
    """Initializes `P_Google_KnowledgeCatalog` without Tier 1-3 or LLM repair.

    Args:
      llm: Shared `BatchLLMPort` completion adapter.
      sandbox: Shared `SQLiteReadOnlySandbox` execution port.
      catalog: Optional pre-hydrated `EnterpriseCatalogManager` hosting offline
        `MIN..MAX` bounds, CSV descriptions, and inverted 3-gram cell indices.
      config: Optional `CloudPatternConfig` tuning cache manifest & K=3 paths.
    """
    # Store shared ports and reusable EnterpriseCatalogManager domain service.
    self._llm = llm
    self._sandbox = sandbox
    self._catalog = catalog or EnterpriseCatalogManager()
    self._config = config or CloudPatternConfig()

  @property
  def system_name(self) -> str:
    """Returns canonical RQ3 leaderboard name for the Google Catalog arm."""
    # Fixed leaderboard identifier matching RQ3 experimental protocol tables.
    return "P_Google_KnowledgeCatalog"

  def predict(
      self,
      task: NLQueryTask,
      schema: DatabaseSchema,
      db_path: pathlib.Path,
      value_retriever: CellValueRetriever | None = None,
  ) -> PipelinePrediction:
    """Runs Knowledge Catalog + Vertex Cache manifest + K=3 invariant consensus.

    Intentionally omits Tier 1-3 algebraic/profile/grain repair and Stage 4b
    LLM repair so RQ3 isolates Knowledge Catalog + K=3 multi-path synthesis
    against full `Synthesized Argus-SQL`.

    Args:
      task: Target NLQueryTask under evaluation.
      schema: Relational DatabaseSchema definition.
      db_path: Path to read-only SQLite database file.
      value_retriever: Optional fallback 3-gram CellValueRetriever.

    Returns:
      PipelinePrediction with winning K=3 SQL and full Step 0 telemetry.
    """
    start_ns = time.perf_counter_ns()
    cfg = self._config

    # 1. Hydrate EnterpriseCatalogManager once per database (MIN..MAX + 3-grams).
    if not self._catalog.is_database_registered(task.db_id) or not self._catalog.is_cell_index_built(
        task.db_id
    ):
      self._catalog.hydrate_from_sqlite(task.db_id, db_path, schema, skip_if_hydrated=True)
    hydrated_schema = self._catalog.get_database_schema(task.db_id)

    # 2. Ground cell literals via inverted 3-gram catalog index.
    intent = _build_catalog_intent(task)
    matches = tuple(self._catalog.find_cell_matches_for_intent(task.db_id, intent))
    if not matches and value_retriever is not None:
      matches = tuple(value_retriever.retrieve(intent))

    # 3. Build Vertex AI Context Cache manifest summary over hydrated catalog.
    manifest = self._catalog.build_context_cache_manifest(
        db_id=task.db_id, model_name=cfg.cache_model_name, ttl_seconds=cfg.cache_ttl_seconds
    )
    catalog_ddl = render_schema_ddl(
        schema=hydrated_schema, value_matches=matches, include_metadata_comments=True
    )
    # Prepend SQL-comment manifest header so DDL parsers and LLMs stay clean.
    cache_header = (
        f"-- Vertex Context Cache Manifest: display_name={manifest.display_name} "
        f"| model={manifest.model_name} | ttl={manifest.ttl_seconds}s "
        f"| profiled_bounds={manifest.profile_count} "
        f"| csv_descriptions={manifest.description_count} | grounded_cells={len(matches)}"
    )
    prompt_ddl = f"{cache_header}\n{catalog_ddl}"

    # 4. Dispatch diverse K=3 multi-path synthesis in one concurrent batch call.
    k_paths = max(1, min(len(_GOOGLE_MULTIPATH_STRATEGIES), cfg.google_candidate_k))
    active_strategies = _GOOGLE_MULTIPATH_STRATEGIES[:k_paths]
    batch_reqs = tuple(
        build_strategy_request(
            request_id=f"{task.question_id}-p-google-{idx}",
            ddl_prompt=prompt_ddl,
            question=task.question,
            evidence=task.evidence,
            strategy_tag=strat,
            temperature=temp,
        )
        for idx, (strat, temp) in enumerate(active_strategies)
    )
    # Execute all K=3 paths concurrently with exact uncached & cache accounting.
    resps, obs_llm_ms, uncached_llm_ms, cache_hits = timed_batch_complete(self._llm, batch_reqs)
    total_tokens = sum(r.logical_tokens for r in resps)
    candidates = tuple(
        SQLCandidate(
            sql=resp.sql_text,
            strategy=req.strategy_tag,
            reasoning="",
            prompt_tokens=resp.effective_prompt_tokens,
            completion_tokens=resp.effective_completion_tokens,
        )
        for req, resp in zip(batch_reqs, resps, strict=True)
    )
    # Snapshot initial K=3 SQL strings prior to consensus ranking for Oracle@K.
    raw_initial_sqls = tuple(c.sql for c in candidates)

    # 5. Batch-execute K=3 SQLs and arbitrate via invariant-clean consensus ONLY.
    # Omit Tier 1-3 repair & LLM repair to isolate Catalog + K=3 vs full Argus.
    outcomes = self._sandbox.execute_batch(db_path, [c.sql for c in candidates])
    catalog_context = LinkedSchemaContext(
        db_id=hydrated_schema.db_id,
        selected_tables=tuple(t.name for t in hydrated_schema.tables),
        selected_columns=tuple((t.name, tuple(c.name for c in t.columns)) for t in hydrated_schema.tables),
        fk_closure_edges=hydrated_schema.foreign_keys,
        bridge_tables_added=(),
        value_matches=matches,
        ddl_prompt=catalog_ddl,
    )
    winner, all_verified, _ = verify_and_rank_candidates(
        candidates=candidates,
        outcomes=outcomes,
        intent=intent,
        linked_schema=catalog_context,
        config=VerifierConfig(enable_semantic_invariants=True, enable_algebraic_repair=False),
    )

    # 6. Compute pure local middleware latency and emit Step 0 rigor telemetry.
    # Subtract observed batch LLM wait to isolate catalog, sandbox, & voting CPU.
    elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
    local_mw_ms = round(max(0.0, elapsed_ms - obs_llm_ms), 3)
    # Record Vertex Context Cache manifest coverage and grounded literal counts.
    metadata = (
        ("pattern_arm", "google_knowledge_catalog"),
        ("cache_display_name", manifest.display_name),
        ("cache_ttl_seconds", str(manifest.ttl_seconds)),
        ("catalog_profiles", str(manifest.profile_count)),
        ("catalog_descriptions", str(manifest.description_count)),
        ("grounded_values", str(len(matches))),
    )
    # Emit lazy-% structured debug log capturing cache handle and profile stats.
    _LOGGER.debug(
        "P_Google_KnowledgeCatalog ran K=%d on %s (cache=%s, profiles=%d).",
        len(candidates),
        task.question_id,
        manifest.display_name,
        manifest.profile_count,
    )
    # Emit immutable prediction recording all K=3 pre-consensus raw SQL outputs.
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
        llm_repair_invoked=False,
    )


def _coerce_verified_store(
    verified_pool: ZeroLeakageVerifiedQueryStore | Sequence[VerifiedQueryExample | NLQueryTask],
    schemas: dict[str, DatabaseSchema] | None = None,
) -> ZeroLeakageVerifiedQueryStore:
  """Normalizes tasks, examples, or an existing store into a VQR instance."""
  # Reuse caller-supplied store directly to avoid rebuilding TF-IDF weights.
  if isinstance(verified_pool, ZeroLeakageVerifiedQueryStore):
    return verified_pool
  examples: list[VerifiedQueryExample] = []
  raw_tasks: list[NLQueryTask] = []
  # Partition mixed sequences cleanly into VerifiedQueryExample and NLQueryTask.
  for item in verified_pool:
    if isinstance(item, VerifiedQueryExample):
      examples.append(item)
    elif isinstance(item, NLQueryTask):
      raw_tasks.append(item)
    else:
      raise CloudPatternError(f"Unsupported verified_pool element type: {type(item).__name__}.")
  if raw_tasks:
    examples.extend(build_verified_examples_from_tasks(raw_tasks))
  return ZeroLeakageVerifiedQueryStore(examples, schemas=schemas)


def build_cloud_pattern_systems(
    llm: BatchLLMPort,
    sandbox: SQLiteReadOnlySandbox,
    verified_pool: ZeroLeakageVerifiedQueryStore | Sequence[VerifiedQueryExample | NLQueryTask] = (),
    schemas: dict[str, DatabaseSchema] | None = None,
    sqlite_paths: dict[str, pathlib.Path] | None = None,
    config: CloudPatternConfig | None = None,
    intent_llm: BatchLLMPort | None = None,
    judge_llm: BatchLLMPort | None = None,
) -> tuple[
    SnowflakePatternPipeline,
    DatabricksPatternPipeline,
    GoogleCatalogPatternPipeline,
    ArgusSQLPipeline,
]:
  """Constructs all three RQ3 cloud emulation arms paired with Synthesized Argus-SQL.

  Shares identical `BatchLLMPort` and `SQLiteReadOnlySandbox` ports plus a
  single upfront-hydrated `EnterpriseCatalogManager` across arms for controlled,
  backbone-matched RQ3 benchmarking.

  Args:
    llm: Shared `BatchLLMPort` completion adapter.
    sandbox: Shared `SQLiteReadOnlySandbox` execution port.
    verified_pool: Verified query repository (`ZeroLeakageVerifiedQueryStore`
      or sequence of `VerifiedQueryExample` / `NLQueryTask` items).
    schemas: Optional mapping `db_id -> DatabaseSchema` for upfront hydration
      and schema-aware token masking.
    sqlite_paths: Optional mapping `db_id -> sqlite_path` for upfront catalog
      domain profiling and 3-gram cell indexing.
    config: Optional `CloudPatternConfig` tuning VQR, table cap, and caching.
    intent_llm: Optional Stage 1 intent extraction adapter for Argus-SQL.
    judge_llm: Optional preview-arbitration LLM for `Synthesized Argus-SQL`.

  Returns:
    Four-tuple `(SnowflakePatternPipeline, DatabricksPatternPipeline,
    GoogleCatalogPatternPipeline, Synthesized Argus-SQL)`.
  """
  # Build zero-leakage verified-query store once for Snowflake pattern arm.
  cfg = config or CloudPatternConfig()
  vqr_store = _coerce_verified_store(verified_pool, schemas=schemas)

  # Pre-hydrate one shared EnterpriseCatalogManager upfront to avoid duplicate I/O.
  shared_catalog = EnterpriseCatalogManager()
  if schemas and sqlite_paths:
    for db_id, schema in schemas.items():
      if db_id in sqlite_paths:
        shared_catalog.hydrate_from_sqlite(
            db_id, sqlite_paths[db_id], schema, skip_if_hydrated=True
        )

  # Assemble the three controlled RQ3 cloud-context emulation arms.
  # Arm 1: Snowflake logical semantic YAML + zero-leakage verified queries.
  snowflake_pipe = SnowflakePatternPipeline(
      llm=llm, sandbox=sandbox, verified_store=vqr_store, config=cfg
  )
  # Arm 2: Databricks grain-typed metric views strictly capped to <= 5 tables.
  databricks_pipe = DatabricksPatternPipeline(
      llm=llm,
      sandbox=sandbox,
      linker=HybridGrainLinker(
          SchemaLinkerConfig(
              max_columns_per_table=cfg.max_columns_per_view,
              enable_fk_closure=True,
              enable_value_grounding=True,
          )
      ),
      config=cfg,
  )
  # Arm 3: Google Knowledge Catalog + Vertex Context Cache + K=3 consensus only.
  google_pipe = GoogleCatalogPatternPipeline(
      llm=llm, sandbox=sandbox, catalog=shared_catalog, config=cfg
  )

  # Wire full Synthesized Argus-SQL with all four enterprise hexagonal ports.
  # Shares `shared_catalog` so RQ3 isolates linking, repair, and hybrid judging.
  synthesized_argus = ArgusSQLPipeline(
      llm=llm,
      sandbox=sandbox,
      config=ArgusAblationConfig(system_name="Synthesized Argus-SQL"),
      intent_llm=intent_llm,
      schema_linker=HybridGrainLinker(),
      metadata_catalog=shared_catalog,
      query_judge=HierarchicalHybridArbiter(llm=judge_llm),
      refinement_engine=MultiTierRefinementEngine(llm=None, enable_llm_repair=False),
  )
  # Return canonical 4-tuple ordered for RQ3 comparative tables.
  return (snowflake_pipe, databricks_pipe, google_pipe, synthesized_argus)
