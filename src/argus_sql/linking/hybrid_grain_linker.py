"""Synthesized Grain-Aware Schema Linker combining BRIDGE, GrainSQL, and Steiner BFS.

Unifies BRIDGE anchor-literal grounding and morphological compound tokenization
with GrainSQL's 4-tier functional column role taxonomy (GRAIN_KEY, GRAIN_BRIDGE,
DIMENSION, MEASURE), surrogate-key discounting, Steiner + junction FK closure,
and zero-pruning on keys and join bridges.
"""

from collections.abc import Sequence
import logging
import re

from argus_sql.contracts.schema_ddl_renderer import render_schema_ddl
from argus_sql.contracts.types import ColumnSchema
from argus_sql.contracts.types import DatabaseSchema
from argus_sql.contracts.types import ForeignKeyEdge
from argus_sql.contracts.types import LinkedSchemaContext
from argus_sql.contracts.types import ValueMatch
from argus_sql.linking.exceptions import LinkingError
from argus_sql.linking.schema_graph import build_compound_vocabulary
from argus_sql.linking.schema_graph import expand_fk_subgraph
from argus_sql.linking.schema_graph import resolve_effective_foreign_keys
from argus_sql.linking.schema_graph import tokenize_identifier
from argus_sql.linking.types import ColumnScore
from argus_sql.linking.types import GrainRole
from argus_sql.linking.types import SchemaLinkerConfig

# Module-level logger following Google Python Style Guide lazy-% conventions.
_LOGGER = logging.getLogger(__name__)

# Numeric data types eligible for aggregate measure classification.
_NUMERIC_TYPES: frozenset[str] = frozenset({
    "INTEGER",
    "REAL",
    "FLOAT",
    "NUMERIC",
    "DOUBLE",
    "DECIMAL",
    "INT",
})

# Semantic keywords identifying additive or aggregatable numeric measures.
_MEASURE_KEYWORDS: tuple[str, ...] = (
    "amount",
    "score",
    "count",
    "patients",
    "meals",
    "enrollment",
    "rate",
    "events",
    "total",
    "price",
    "cost",
    "sum",
    "avg",
    "revenue",
    "salary",
    "quantity",
    "balance",
    "fee",
    "consumption",
    "points",
    "goals",
    "wins",
    "laps",
    "age",
    "weight",
    "height",
)

# Descriptive domain keywords prioritized when pruning ultra-wide (>50 col) tables.
_WIDE_PRIORITY_KEYWORDS: tuple[str, ...] = (
    "type",
    "status",
    "name",
    "city",
    "county",
    "state",
    "country",
    "date",
    "year",
    "grade",
    "score",
    "rate",
    "charter",
    "email",
    "phone",
    "street",
    "goal",
    "win",
    "points",
    "rank",
    "position",
)

# Generic attribute suffixes that must not seed unrelated tables on their own.
_GENERIC_COL_TOKENS: frozenset[str] = frozenset({
    "id",
    "ids",
    "code",
    "codes",
    "name",
    "names",
    "type",
    "status",
    "date",
    "dates",
    "time",
    "count",
    "number",
    "num",
    "description",
    "notes",
    "text",
    "value",
})


def _overlap_score(query_tokens: set[str], target_tokens: set[str]) -> float:
  """Computes recall-oriented token overlap in `[0.0, 1.0]`."""
  if not query_tokens or not target_tokens:
    return 0.0
  shared = len(query_tokens & target_tokens)
  # Cap denominator at 4 so rich codebook descriptions are not penalized.
  return min(1.0, shared / max(1, min(len(target_tokens), 4)))


def _wide_column_priority(
    col: ColumnSchema,
    role: GrainRole,
) -> float:
  """Provides structural priority tie-breaking on ultra-wide (>50 col) tables."""
  if role == GrainRole.MEASURE:
    return 0.03
  low = col.name.lower()
  if any(kw in low for kw in _WIDE_PRIORITY_KEYWORDS):
    return 0.02
  if "TEXT" in col.data_type.upper() or "CHAR" in col.data_type.upper():
    return 0.01
  return 0.0


def classify_grain_role(
    table_name: str,
    col: ColumnSchema,
    fks: Sequence[ForeignKeyEdge],
) -> GrainRole:
  """Classifies an attribute into the 4-tier GrainSQL column role taxonomy.

  Args:
    table_name: Physical table owning the column.
    col: ColumnSchema contract to classify.
    fks: Sequence of declared or inferred foreign keys across the schema.

  Returns:
    GrainRole enum value: GRAIN_KEY, GRAIN_BRIDGE, DIMENSION, or MEASURE.
  """
  # Grain invariant 1: primary keys define the row entity's fundamental grain.
  if col.is_primary_key:
    return GrainRole.GRAIN_KEY

  # Grain invariant 2: foreign-key columns (case-insensitive) establish bridges.
  t_low = table_name.lower()
  c_low = col.name.lower()
  for fk in fks:
    if (fk.source_table.lower() == t_low and fk.source_column.lower() == c_low) or (
        fk.target_table.lower() == t_low and fk.target_column.lower() == c_low
    ):
      return GrainRole.GRAIN_BRIDGE

  # Grain invariant 3: numeric columns matching metric keywords are measures.
  data_type_upper = col.data_type.upper()
  is_numeric = any(data_type_upper.startswith(num_t) for num_t in _NUMERIC_TYPES)
  if is_numeric and any(kw in c_low for kw in _MEASURE_KEYWORDS):
    return GrainRole.MEASURE

  # Grain invariant 4: remaining categorical, temporal, or text fields are dimensions.
  return GrainRole.DIMENSION


class HybridGrainLinker:
  """Synthesized schema linker marrying BRIDGE precision with GrainSQL recall."""

  def __init__(self, config: SchemaLinkerConfig | None = None) -> None:
    """Initializes the hybrid grain linker with pruning configuration.

    Args:
      config: Optional SchemaLinkerConfig tuning thresholds and limits.
    """
    # Configuration invariant: fall back to default tuning thresholds.
    self._config = config or SchemaLinkerConfig()

  def _is_explicit_table_hit(
      self,
      table_name: str,
      raw_tokens: set[str],
      nl_stemmed_tokens: set[str],
      vocab: frozenset[str],
  ) -> bool:
    """Returns True when `table_name` or all its root tokens match query text."""
    t_low = table_name.lower()
    if t_low in raw_tokens or t_low in nl_stemmed_tokens:
      return True
    name_parts = set(re.findall(r"[a-z0-9]+", t_low))
    if len(name_parts) >= 2 and name_parts.issubset(raw_tokens):
      return True
    # Match compound/morphological table names (e.g., 'gas stations' -> 'gasstations')
    # using natural-language stems so `frpm_legacy` never falsely matches `frpm`.
    t_stems = tokenize_identifier(table_name, vocab)
    if len(t_stems) >= 2 and t_stems.issubset(nl_stemmed_tokens):
      return True
    # Allow singular/plural match ('district' <-> 'districts') on standalone words.
    return f"{t_low}s" in raw_tokens or (
        t_low.endswith("s") and len(t_low) > 3 and t_low[:-1] in raw_tokens
    )

  def _score_columns_and_seeds(
      self,
      schema: DatabaseSchema,
      question: str,
      evidence: str,
      active_values: Sequence[ValueMatch],
      effective_fks: Sequence[ForeignKeyEdge],
  ) -> tuple[dict[str, list[ColumnScore]], list[str]]:
    """Scores every column via lexical/evidence/value signals and picks seed tables."""
    # Build dynamic compound sub-word vocabulary from question and evidence text.
    vocab = build_compound_vocabulary((question, evidence))
    q_tokens = tokenize_identifier(question, vocab)
    ev_tokens = tokenize_identifier(evidence, vocab)
    raw_words = set(re.findall(r"\w+", f"{question} {evidence}".lower()))
    # Strip explicit underscore identifiers (`frpm_legacy`) when extracting NL
    # words so `frpm_legacy` does not leak sub-token `'frpm'` onto `frpm`.
    nl_q_text = " ".join(w for w in re.findall(r"\w+", question) if "_" not in w)
    nl_ev_text = " ".join(w for w in re.findall(r"\w+", evidence) if "_" not in w)
    nl_q_tokens = tokenize_identifier(nl_q_text, vocab)
    nl_ev_tokens = tokenize_identifier(nl_ev_text, vocab)
    nl_combined = nl_q_tokens | nl_ev_tokens
    nl_words = {w for w in raw_words if "_" not in w}

    # Index highest grounded ValueMatch similarity per `(lower_table, lower_col)`.
    val_score_map: dict[tuple[str, str], float] = {}
    val_seeded_tables: set[str] = set()
    for vm in active_values:
      t_low = vm.table_name.lower()
      c_low = vm.column_name.lower()
      key = (t_low, c_low)
      val_score_map[key] = max(val_score_map.get(key, 0.0), vm.similarity_score)
      val_seeded_tables.add(t_low)

    scores_by_table: dict[str, list[ColumnScore]] = {}
    seed_tables: list[str] = []

    for table in schema.tables:
      t_low = table.name.lower()
      t_tokens = tokenize_identifier(table.name, vocab)
      explicit_hit = self._is_explicit_table_hit(
          table.name, raw_words, nl_combined, vocab
      )
      # Suppress distractor backup `*_legacy` tables unless explicitly requested.
      if "legacy" in t_low and not explicit_hit:
        scores_by_table[t_low] = []
        continue

      # Only count table-name token overlap from natural words or exact table hit
      # so `frpm_legacy` in query never falsely matches `frpm`.
      table_hit = (
          1.0
          if explicit_hit
          else _overlap_score(nl_words | nl_combined, t_tokens)
      )
      col_scores: list[ColumnScore] = []

      for col in table.columns:
        c_low = col.name.lower()
        c_tokens = tokenize_identifier(f"{col.name} {col.description}", vocab)
        # Match columns using natural-language stems unless the exact column or
        # table identifier appears explicitly (preventing `frpm_legacy` -> `frpm_id`).
        eff_q = q_tokens if (explicit_hit or c_low in raw_words) else nl_q_tokens
        eff_ev = ev_tokens if (explicit_hit or c_low in raw_words) else nl_ev_tokens
        q_shared = eff_q & c_tokens
        ev_shared = eff_ev & c_tokens
        raw_lex = _overlap_score(eff_q, c_tokens)
        raw_ev = _overlap_score(eff_ev, c_tokens)

        # Discount surrogate keys AND generic-only suffix hits (`school_name`
        # matching only `name` on an unmentioned table) below `min_column_score`.
        role = classify_grain_role(table.name, col, effective_fks)
        is_key_col = role in (GrainRole.GRAIN_KEY, GrainRole.GRAIN_BRIDGE) or c_low.endswith(
            ("_id", "id")
        )
        all_shared = q_shared | ev_shared
        only_generic_overlap = bool(all_shared) and all_shared.issubset(
            _GENERIC_COL_TOKENS
        )
        if table_hit == 0.0 and c_low not in raw_words:
          if (is_key_col and not col.description) or only_generic_overlap:
            raw_lex *= 0.10
            raw_ev *= 0.10

        # Boost target grain MEASURE columns slightly when non-generic matches hit.
        lex = max(raw_lex, 0.35 * table_hit)
        if role == GrainRole.MEASURE and raw_lex > 0.0 and not only_generic_overlap:
          lex = min(1.0, lex + 0.10)

        ev = raw_ev
        val = val_score_map.get((t_low, c_low), 0.0)
        col_scores.append(ColumnScore(table.name, col.name, lex, ev, val))

      scores_by_table[t_low] = col_scores
      best_col = max((c.total_score for c in col_scores), default=0.0)
      if (
          best_col >= self._config.min_column_score
          or table_hit >= 0.5
          or t_low in val_seeded_tables
      ):
        seed_tables.append(t_low)

    # Fallback invariant: if zero seeds passed threshold, retain top-scoring non-legacy table.
    if not seed_tables:
      candidates = [
          t
          for t in schema.tables
          if "legacy" not in t.name.lower() or scores_by_table.get(t.name.lower())
      ] or list(schema.tables)
      ranked_tables = sorted(
          candidates,
          key=lambda t: max(
              (c.total_score for c in scores_by_table.get(t.name.lower(), ())),
              default=0.0,
          ),
          reverse=True,
      )
      if ranked_tables:
        seed_tables.append(ranked_tables[0].name.lower())

    return scores_by_table, seed_tables

  def link_schema(
      self,
      schema: DatabaseSchema,
      question: str,
      evidence: str = "",
      value_matches: Sequence[ValueMatch] = (),
  ) -> LinkedSchemaContext:
    """Links schema tables and columns for an input question and evidence.

    Synthesizes a 4-stage pipeline:
    1. BRIDGE high-precision anchor literal grounding & compound tokenization.
    2. GrainSQL 4-tier functional taxonomy (`GRAIN_KEY`, `GRAIN_BRIDGE`, etc.)
       with surrogate-key seed discounting & orphan legacy pruning.
    3. All-pairs Steiner BFS + 1-hop compact lookup + M:N junction closure.
    4. Zero-pruning column selection for `GRAIN_KEY` and `GRAIN_BRIDGE` columns.

    Args:
      schema: Target DatabaseSchema contract.
      question: Natural language question or spoken utterance.
      evidence: Optional external domain evidence or calculation rules.
      value_matches: Optional grounded database cell literals.

    Returns:
      LinkedSchemaContext containing selected tables, columns, and DDL prompt.

    Raises:
      LinkingError: If schema contains no tables or linking fails.
    """
    # Validation invariant: reject empty database schemas.
    if not schema.tables:
      raise LinkingError(
          f"DatabaseSchema '{schema.db_id}' contains no table definitions."
      )

    cfg = self._config
    active_values = (
        tuple(value_matches[: cfg.top_k_values])
        if cfg.enable_value_grounding
        else ()
    )

    # Stage 1: Resolve explicit and inferred single-PK foreign key edges.
    effective_fks = resolve_effective_foreign_keys(
        schema, enable_implicit=cfg.enable_fk_closure
    )

    # Stage 2: Score columns across morphological/compound tokens & cell literals.
    scores_by_table, seed_tables = self._score_columns_and_seeds(
        schema=schema,
        question=question,
        evidence=evidence,
        active_values=active_values,
        effective_fks=effective_fks,
    )

    # Prune isolated orphan distractor tables (0 FKs) when an FK-connected seed
    # table already covers the same matched non-key column names.
    if cfg.enable_fk_closure and len(seed_tables) >= 2 and effective_fks:
      fk_participating = {
          e.source_table.lower() for e in effective_fks
      } | {e.target_table.lower() for e in effective_fks}
      connected_cols: set[str] = set()
      for t_low in seed_tables:
        if t_low in fk_participating:
          connected_cols.update(
              cs.column_name.lower()
              for cs in scores_by_table.get(t_low, ())
              if cs.total_score >= cfg.min_column_score
          )
      pruned_seeds = [
          t_low
          for t_low in seed_tables
          if t_low in fk_participating
          or not {
              cs.column_name.lower()
              for cs in scores_by_table.get(t_low, ())
              if cs.total_score >= cfg.min_column_score
          }.issubset(connected_cols)
      ]
      if pruned_seeds:
        seed_tables = pruned_seeds

    # Stage 3: Steiner BFS + 1-hop compact lookup + M:N junction bridge closure.
    if cfg.enable_fk_closure and effective_fks:
      selected_table_set, bridge_tables_lower, fk_columns_needed = expand_fk_subgraph(
          schema=schema,
          seed_tables=seed_tables,
          fk_edges=effective_fks,
      )
    else:
      selected_table_set = set(seed_tables)
      bridge_tables_lower = []
      fk_columns_needed = {t: set() for t in selected_table_set}

    # Retain all direct FK edges connecting any pair of selected tables.
    retained_edges: list[ForeignKeyEdge] = []
    for fk in effective_fks:
      src = fk.source_table.lower()
      dst = fk.target_table.lower()
      if src in selected_table_set and dst in selected_table_set:
        retained_edges.append(fk)
        fk_columns_needed.setdefault(src, set()).add(fk.source_column.lower())
        fk_columns_needed.setdefault(dst, set()).add(fk.target_column.lower())

    # Stage 4: Grain-aware column selection with ZERO-PRUNING on keys & bridges.
    selected_cols_map: dict[str, tuple[str, ...]] = {}
    ordered_selected_tables: list[str] = []
    table_name_by_low = {t.name.lower(): t.name for t in schema.tables}
    bridge_tables_added = [
        table_name_by_low.get(b, b) for b in bridge_tables_lower
    ]

    for table in schema.tables:
      t_low = table.name.lower()
      if t_low not in selected_table_set:
        continue
      ordered_selected_tables.append(table.name)

      # Narrow/medium table invariant: preserve 100% of columns up to ceiling (50).
      if len(table.columns) <= cfg.full_table_column_ceiling:
        selected_cols_map[table.name] = tuple(col.name for col in table.columns)
        continue

      # Ultra-wide tables (> 50 cols): ALWAYS keep 100% of GRAIN_KEY & GRAIN_BRIDGE,
      # plus positive hits, plus top-ranked MEASURE/DIMENSION columns up to ceiling.
      roles_by_low = {
          col.name.lower(): classify_grain_role(table.name, col, effective_fks)
          for col in table.columns
      }
      mandatory_keys = fk_columns_needed.get(t_low, set()) | {
          col.name.lower()
          for col in table.columns
          if roles_by_low[col.name.lower()]
          in (GrainRole.GRAIN_KEY, GrainRole.GRAIN_BRIDGE)
      }
      col_by_low = {col.name.lower(): col for col in table.columns}
      ranked_cols = sorted(
          scores_by_table.get(t_low, ()),
          key=lambda cs: (
              cs.total_score
              + _wide_column_priority(
                  col_by_low[cs.column_name.lower()],
                  roles_by_low[cs.column_name.lower()],
              )
          ),
          reverse=True,
      )
      positive_hits = {
          cs.column_name.lower() for cs in ranked_cols if cs.total_score > 0.0
      }
      budget_fill = {
          cs.column_name.lower() for cs in ranked_cols[: cfg.max_columns_per_table]
      }
      keep_set = mandatory_keys | positive_hits | budget_fill
      selected_cols_map[table.name] = tuple(
          col.name for col in table.columns if col.name.lower() in keep_set
      )

    # Stage 5: Render compact DDL prompt with domain bounds and codebook annotations.
    ddl_prompt = render_schema_ddl(
        schema=schema,
        selected_columns=selected_cols_map,
        fk_edges=tuple(retained_edges),
        value_matches=active_values,
    )

    _LOGGER.info(
        "Linked schema for '%s': %d/%d tables, %d bridge tables recovered.",
        schema.db_id,
        len(ordered_selected_tables),
        len(schema.tables),
        len(bridge_tables_added),
    )

    return LinkedSchemaContext(
        db_id=schema.db_id,
        selected_tables=tuple(ordered_selected_tables),
        selected_columns=tuple(selected_cols_map.items()),
        fk_closure_edges=tuple(retained_edges),
        bridge_tables_added=tuple(bridge_tables_added),
        value_matches=active_values,
        ddl_prompt=ddl_prompt,
    )
