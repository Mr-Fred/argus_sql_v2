"""Snowflake-style Semantic YAML renderer and strict zero-leakage VQR store.

Provides pure-stdlib automatic synthesis of Snowflake Cortex Analyst-style
logical Semantic Model YAML (dimensions, time dimensions, measures, synonyms,
and explicit relationships) paired with a Leave-One-Question-Out (`loqo`) and
Leave-One-Database-Out (`lodo`) verified-query retriever using masked-token
TF-IDF cosine + character 3-gram Jaccard similarity.
"""

from collections import Counter
from collections.abc import Sequence
import logging
import math
import re

from argus_sql.cloud_patterns.exceptions import CloudPatternError
from argus_sql.cloud_patterns.exceptions import DataLeakageViolationError
from argus_sql.cloud_patterns.types import SemanticMetricSpec
from argus_sql.cloud_patterns.types import SemanticViewSpec
from argus_sql.cloud_patterns.types import VerifiedQueryExample
from argus_sql.contracts.types import ColumnSchema
from argus_sql.contracts.types import DatabaseSchema
from argus_sql.contracts.types import NLQueryTask
from argus_sql.contracts.types import TableSchema
from argus_sql.linking.hybrid_grain_linker import classify_grain_role
from argus_sql.linking.schema_graph import resolve_effective_foreign_keys
from argus_sql.linking.schema_graph import tokenize_identifier
from argus_sql.linking.types import GrainRole

# Module-level logger using lazy-% formatting per Google Python Style Guide.
_LOGGER = logging.getLogger(__name__)

# Valid zero-leakage split isolation protocols supported by the store.
_VALID_ISOLATION_MODES: frozenset[str] = frozenset({"loqo", "lodo"})

# Temporal type prefixes and column tokens routing fields to `time_dimensions`.
_TEMPORAL_TYPES: tuple[str, ...] = ("DATE", "TIME", "TIMESTAMP", "DATETIME")
_TEMPORAL_TOKENS: frozenset[str] = frozenset({
    "date", "datetime", "day", "month", "quarter", "season",
    "time", "timestamp", "week", "year", "ym",
})

# Generic domain synonym map enriching auto-synthesized Semantic YAML metadata.
# Uses public relational terminology without any benchmark-specific overrides.
_DOMAIN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "amount": ("total amount", "value", "sum"),
    "city": ("municipality", "town"),
    "client": ("customer", "account holder"),
    "count": ("number of", "tally"),
    "county": ("region", "district area"),
    "enrollment": ("enrolled students", "student count"),
    "loan": ("borrowing", "credit facility"),
    "meal": ("lunch", "nutrition assistance"),
    "patient": ("subject", "participant"),
    "price": ("cost", "unit price"),
    "rate": ("ratio", "percentage", "proportion"),
    "revenue": ("sales", "income"),
    "school": ("campus", "institution"),
    "score": ("rating", "grade", "points"),
    "state": ("province", "region", "us state"),
    "trial": ("clinical study", "experiment"),
}

# Measure tokens that default to AVG rather than SUM in logical semantic views.
_NON_ADDITIVE_MEASURE_TOKENS: frozenset[str] = frozenset({
    "age", "avg", "height", "price", "rate", "ratio", "score", "weight",
})

# Quoted string literals and numeric constants masked during skeleton retrieval.
_QUOTED_LITERAL_RE = re.compile(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"")
_NUMERIC_LITERAL_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

# Common English function words excluded from TF-IDF vocabulary weight noise.
_RETRIEVAL_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "was",
    "were", "with",
})


def _yaml_quote(text: str) -> str:
  """Escapes an arbitrary string safely as a single-line YAML double-quoted scalar."""
  # Collapse newlines and escape backslashes/quotes without third-party PyYAML.
  cleaned = re.sub(r"\s+", " ", text.strip())
  # Double-escape backslashes before escaping embedded double quotes.
  escaped = cleaned.replace("\\", "\\\\").replace('"', '\\"')
  return f'"{escaped}"'


def normalize_question_for_leakage(question: str) -> str:
  """Canonicalizes a natural-language question for strict leakage detection.

  Lowercases text, strips punctuation and quotation delimiters, and collapses
  internal whitespace so cosmetic formatting changes cannot bypass LOQO guards.

  Args:
    question: Raw natural-language question or spoken transcript string.

  Returns:
    Canonical lowercase alphanumeric-and-space string for exact equality checks.
  """
  # Fold case and replace non-alphanumeric separators with single spaces.
  lowered = question.lower().strip()
  stripped = re.sub(r"[^a-z0-9]+", " ", lowered)
  # Collapse consecutive whitespace runs so token boundaries stay canonical.
  return re.sub(r"\s+", " ", stripped).strip()


def _validate_isolation_mode(isolation_mode: str) -> str:
  """Validates and normalizes the zero-leakage isolation mode string."""
  # Normalize whitespace and casing before verifying protocol allow-list.
  normalized = isolation_mode.strip().lower()
  # Fail fast on typos so weakened isolation protocols can never slip through.
  if normalized not in _VALID_ISOLATION_MODES:
    raise CloudPatternError(
        f"Unsupported isolation_mode {isolation_mode!r}; expected 'loqo' or 'lodo'."
    )
  return normalized


def is_leaky_example(
    target_task: NLQueryTask,
    candidate: VerifiedQueryExample,
    isolation_mode: str = "loqo",
) -> tuple[bool, str]:
  """Checks whether `candidate` violates zero-leakage isolation for `target_task`.

  Args:
    target_task: Evaluation task currently being predicted.
    candidate: Candidate verified SQL demonstration from the repository.
    isolation_mode: Zero-leakage protocol (`'loqo'` or `'lodo'`).

  Returns:
    Pair `(violates_isolation, diagnostic_reason)`.

  Raises:
    CloudPatternError: If `isolation_mode` is not `'loqo'` or `'lodo'`.
  """
  # Validate protocol first so caller errors surface regardless of candidate fields.
  mode = _validate_isolation_mode(isolation_mode)
  # Hard Invariant 1: never allow the target evaluation question_id into context.
  target_qid = target_task.question_id.strip().lower()
  cand_qid = candidate.question_id.strip().lower()
  if target_qid and cand_qid and target_qid == cand_qid:
    return (True, f"candidate question_id '{candidate.question_id}' matches target task")

  # Hard Invariant 2: never allow an identical normalized question under any ID.
  target_norm = normalize_question_for_leakage(target_task.question)
  cand_norm = normalize_question_for_leakage(candidate.question)
  if target_norm and cand_norm and target_norm == cand_norm:
    return (
        True,
        f"candidate question '{candidate.question_id}' matches normalized target question",
    )

  # Hard Invariant 3: in LODO mode, exclude every demonstration from target db_id.
  if mode == "lodo":
    target_db = target_task.db_id.strip().lower()
    cand_db = candidate.db_id.strip().lower()
    if target_db and cand_db and target_db == cand_db:
      return (
          True,
          f"candidate db_id '{candidate.db_id}' violates LODO isolation for '{target_task.db_id}'",
      )

  # Candidate satisfied all active zero-leakage isolation invariants.
  return (False, "")


def assert_zero_leakage(
    target_task: NLQueryTask,
    candidates: Sequence[VerifiedQueryExample],
    isolation_mode: str = "loqo",
) -> None:
  """Enforces the hard zero-leakage invariant over selected verified examples.

  Args:
    target_task: Target NLQueryTask under evaluation.
    candidates: Sequence of retrieved VerifiedQueryExample demonstrations.
    isolation_mode: Active zero-leakage protocol (`'loqo'` or `'lodo'`).

  Raises:
    DataLeakageViolationError: If any candidate shares `target_task.question_id`,
      matches normalized `target_task.question`, or violates LODO `db_id` rules.
    CloudPatternError: If `isolation_mode` is invalid.
  """
  # Validate protocol upfront even when `candidates` is an empty sequence.
  mode = _validate_isolation_mode(isolation_mode)
  # Audit every candidate deterministically before prompt construction proceeds.
  for cand in candidates:
    violated, reason = is_leaky_example(target_task, cand, isolation_mode=mode)
    if violated:
      # Log structured lazy-% error prior to aborting with domain exception.
      _LOGGER.error(
          "Zero-leakage violation blocked for task %s (mode=%s): %s",
          target_task.question_id,
          mode,
          reason,
      )
      raise DataLeakageViolationError(
          f"Zero-leakage invariant violated for task '{target_task.question_id}' "
          f"(mode={mode}): {reason}."
      )


def mask_question_for_retrieval(
    question: str,
    evidence: str = "",
    schema: DatabaseSchema | None = None,
) -> tuple[str, tuple[str, ...]]:
  """Masks literals and optional schema names to expose relational SQL skeletons.

  Masking database-specific strings, numbers, and table/column identifiers lets
  TF-IDF and 3-gram similarity retrieve structurally analogous demonstrations
  across both LOQO (same-DB different entities) and LODO (cross-DB) settings.

  Args:
    question: Natural-language question text.
    evidence: Optional external formula or domain evidence note.
    schema: Optional DatabaseSchema whose table/column identifiers are masked.

  Returns:
    Pair `(masked_text, masked_tokens)` for trigram and TF-IDF scoring.
  """
  # Combine question with concise evidence cue so ratio/formula skeletons align.
  combined = f"{question} {evidence}".strip()
  # Replace quoted literals and raw numeric constants with structural placeholders.
  masked = _QUOTED_LITERAL_RE.sub(" __str__ ", combined)
  masked = _NUMERIC_LITERAL_RE.sub(" __num__ ", masked)

  # Collect schema-specific identifier tokens when a target schema is available.
  schema_tokens: set[str] = set()
  if schema is not None:
    for table in schema.tables:
      schema_tokens.add(table.name.lower())
      for col in table.columns:
        schema_tokens.add(col.name.lower())

  # Tokenize words, substituting schema identifiers with portable placeholders.
  raw_words = re.findall(r"[a-zA-Z0-9_]+", masked.lower())
  tokens: list[str] = []
  for word in raw_words:
    if word in _RETRIEVAL_STOPWORDS:
      continue
    if word in {"__str__", "__num__"}:
      tokens.append(word)
    elif word in schema_tokens:
      # Mask exact schema identifiers so LODO matches analytical query structure.
      tokens.append("__ident__")
    else:
      # Apply lightweight plural singularization for cross-domain matching.
      if len(word) > 4 and word.endswith("ies"):
        tokens.append(word[:-3] + "y")
      elif len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us")):
        tokens.append(word[:-1])
      else:
        tokens.append(word)

  # Assemble normalized masked skeleton text for character trigram shingling.
  return (" ".join(tokens), tuple(tokens))


def _compute_char_trigrams(text: str) -> frozenset[str]:
  """Extracts boundary-padded character 3-grams from normalized masked text."""
  # Return empty set on blank strings to avoid emitting whitespace-only shingles.
  cleaned = text.strip().lower()
  if not cleaned:
    return frozenset()
  # Double-space padding gives prefix and suffix n-grams equal weight.
  padded = f"  {cleaned}  "
  return frozenset(padded[idx : idx + 3] for idx in range(len(padded) - 2))


def _trigram_jaccard(grams_a: frozenset[str], grams_b: frozenset[str]) -> float:
  """Computes Jaccard similarity in `[0.0, 1.0]` over two trigram sets."""
  # Short-circuit empty sets so similarity stays bounded without ZeroDivisionError.
  if not grams_a or not grams_b:
    return 0.0
  # Compute intersection-over-union coefficient across character 3-gram sets.
  union_len = len(grams_a | grams_b)
  return len(grams_a & grams_b) / union_len if union_len > 0 else 0.0


def _tfidf_cosine(
    tokens_a: Sequence[str],
    tokens_b: Sequence[str],
    idf_weights: dict[str, float],
    default_idf: float,
) -> float:
  """Computes pure-stdlib TF-IDF cosine similarity between two token streams."""
  # Guard empty token sequences before computing logarithmic term frequencies.
  if not tokens_a or not tokens_b:
    return 0.0
  counts_a = Counter(tokens_a)
  counts_b = Counter(tokens_b)
  # Sublinear TF (`1 + log(tf)`) damped by smooth IDF prevents repeated words dominating.
  vec_a = {
      tok: (1.0 + math.log(cnt)) * idf_weights.get(tok, default_idf)
      for tok, cnt in counts_a.items()
  }
  vec_b = {
      tok: (1.0 + math.log(cnt)) * idf_weights.get(tok, default_idf)
      for tok, cnt in counts_b.items()
  }
  # Compute sparse inner product strictly over shared vocabulary keys.
  dot = sum(val * vec_b[tok] for tok, val in vec_a.items() if tok in vec_b)
  if dot <= 0.0:
    return 0.0
  # Normalize by L2 norms and clamp floating-point overshoot to 1.0.
  norm_a = math.sqrt(sum(val * val for val in vec_a.values()))
  norm_b = math.sqrt(sum(val * val for val in vec_b.values()))
  return min(1.0, dot / (norm_a * norm_b)) if (norm_a > 0.0 and norm_b > 0.0) else 0.0


def _is_temporal_column(col: ColumnSchema) -> bool:
  """Returns True when a column represents a date or timestamp dimension."""
  # Check declared SQLite/SQL temporal affinity prefixes first.
  dtype_up = col.data_type.upper()
  if any(dtype_up.startswith(t_pfx) for t_pfx in _TEMPORAL_TYPES):
    return True
  # Inspect identifier sub-tokens for date/year/month temporal attributes.
  return bool(tokenize_identifier(col.name) & _TEMPORAL_TOKENS)


def _derive_synonyms(identifier: str, description: str = "") -> tuple[str, ...]:
  """Synthesizes clean human-readable synonyms from identifier and description."""
  # Split camelCase and snake_case into natural spaced phrasing.
  spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", identifier)
  phrase = re.sub(r"[_\-\s]+", " ", spaced).strip().lower()
  syns: list[str] = []
  # Include natural-language spaced form when distinct from physical name.
  if phrase and phrase != identifier.lower():
    syns.append(phrase)
  # Expand recognized analytical nouns via domain synonym dictionary.
  for tok in sorted(tokenize_identifier(identifier)):
    for alias in _DOMAIN_SYNONYMS.get(tok, ()):
      if alias not in syns and alias != identifier.lower():
        syns.append(alias)
  # Incorporate concise business descriptions as an extra semantic alias.
  clean_desc = description.strip()
  if clean_desc and len(clean_desc) <= 48 and clean_desc.lower() not in syns:
    syns.append(clean_desc)
  # Cap synonyms per attribute to keep Semantic YAML prompts token-efficient.
  return tuple(syns[:4])


def _default_agg_for_measure(col_name: str) -> str:
  """Selects SUM or AVG default aggregation for an auto-synthesized measure."""
  # Non-additive scores, rates, and prices default to AVG rather than SUM.
  if tokenize_identifier(col_name) & _NON_ADDITIVE_MEASURE_TOKENS:
    return "AVG"
  # Additive counts, totals, enrollments, and currency amounts default to SUM.
  return "SUM"


def _select_curated_tables(
    schema: DatabaseSchema,
    include_legacy: bool = False,
) -> tuple[TableSchema, ...]:
  """Selects curated logical tables, omitting orphan `*_legacy` backups by default."""
  # Honor explicit caller override when raw legacy backup tables are requested.
  if include_legacy:
    return schema.tables
  # Curated semantic models exclude backup `*_legacy` tables unless no others exist.
  curated = tuple(tbl for tbl in schema.tables if "legacy" not in tbl.name.lower())
  return curated or schema.tables


def synthesize_semantic_view(
    schema: DatabaseSchema,
    include_legacy: bool = False,
) -> SemanticViewSpec:
  """Auto-synthesizes a Snowflake-style SemanticViewSpec from a DatabaseSchema.

  Classifies physical columns into dimensions, time dimensions, and measures
  using GrainSQL's 4-tier role taxonomy plus temporal heuristics, derives
  synonyms, and resolves explicit/implicit foreign-key relationships.

  Args:
    schema: Source DatabaseSchema contract.
    include_legacy: When False, omits orphan `*_legacy` backup tables from the
      curated logical semantic model.

  Returns:
    Immutable SemanticViewSpec populated with logical model metadata and YAML.

  Raises:
    CloudPatternError: If `schema.tables` is empty.
  """
  # Fail fast on empty schemas rather than rendering a degenerate YAML model.
  if not schema.tables:
    raise CloudPatternError(
        f"Cannot synthesize semantic view for empty schema '{schema.db_id}'."
    )

  # Select curated tables and resolve explicit + single-PK implicit FK edges.
  curated_tables = _select_curated_tables(schema, include_legacy=include_legacy)
  curated_low = {t.name.lower() for t in curated_tables}
  effective_fks = resolve_effective_foreign_keys(schema, enable_implicit=True)

  dimensions: list[str] = []
  time_dimensions: list[str] = []
  measures: list[SemanticMetricSpec] = []
  synonym_entries: list[tuple[str, tuple[str, ...]]] = []

  # Walk every curated logical table to classify columns and derive synonyms.
  for table in curated_tables:
    t_syns = _derive_synonyms(table.name)
    if t_syns:
      synonym_entries.append((table.name, t_syns))
    for col in table.columns:
      qualified = f"{table.name}.{col.name}"
      role = classify_grain_role(table.name, col, effective_fks)
      col_syns = _derive_synonyms(col.name, col.description)
      if col_syns:
        synonym_entries.append((qualified, col_syns))

      # Partition each column into time_dimensions, measures, or dimensions.
      if _is_temporal_column(col):
        time_dimensions.append(qualified)
      elif role == GrainRole.MEASURE:
        agg = _default_agg_for_measure(col.name)
        metric_name = f"{agg.lower()}_{col.name.lower()}"
        measures.append(
            SemanticMetricSpec(
                name=metric_name,
                expression=f"{agg}({qualified})",
                table_name=table.name,
                description=col.description or f"{agg} aggregation of {qualified}",
                synonyms=col_syns,
            )
        )
      else:
        dimensions.append(qualified)

  # Retain deduplicated join relationships whose endpoints live in the curated view.
  relationships: list[str] = []
  seen_rels: set[tuple[str, str, str, str]] = set()
  for fk in effective_fks:
    src_low, dst_low = fk.source_table.lower(), fk.target_table.lower()
    if src_low not in curated_low or dst_low not in curated_low:
      continue
    rel_key = (src_low, fk.source_column.lower(), dst_low, fk.target_column.lower())
    if rel_key not in seen_rels:
      seen_rels.add(rel_key)
      relationships.append(
          f"{fk.source_table}.{fk.source_column} = {fk.target_table}.{fk.target_column}"
      )

  # Construct immutable draft spec and render canonical Snowflake YAML payload.
  draft_spec = SemanticViewSpec(
      db_id=schema.db_id,
      view_name=f"{schema.db_id}_semantic_model",
      tables=tuple(t.name for t in curated_tables),
      dimensions=tuple(dimensions),
      time_dimensions=tuple(time_dimensions),
      measures=tuple(measures),
      relationships=tuple(relationships),
      synonyms=tuple(synonym_entries),
      yaml_text="",
  )
  rendered_yaml = render_semantic_yaml(draft_spec, schema=schema, verified_examples=())
  # Return final frozen SemanticViewSpec containing its serialized YAML text.
  return SemanticViewSpec(
      db_id=draft_spec.db_id,
      view_name=draft_spec.view_name,
      tables=draft_spec.tables,
      dimensions=draft_spec.dimensions,
      time_dimensions=draft_spec.time_dimensions,
      measures=draft_spec.measures,
      relationships=draft_spec.relationships,
      synonyms=draft_spec.synonyms,
      yaml_text=rendered_yaml,
  )


def render_semantic_yaml(
    view: SemanticViewSpec,
    schema: DatabaseSchema | None = None,
    verified_examples: Sequence[VerifiedQueryExample] = (),
) -> str:
  """Renders a Snowflake Cortex Analyst-style Semantic Model YAML document.

  All keys inside `verified_queries:` are indented beneath YAML list items so
  nested `question:` keys never collide with line-start `Question:` prompts.

  Args:
    view: Synthesized or curated SemanticViewSpec contract.
    schema: Optional DatabaseSchema supplying column data types and examples.
    verified_examples: Zero-leakage VerifiedQueryExample items to embed in the
      `verified_queries:` section.

  Returns:
    Deterministic UTF-8 YAML string modeling tables, dimensions, measures,
    synonyms, relationships, and optional verified queries.
  """
  # Index synonyms and measures by lowercase table name for single-pass emission.
  syn_map = dict(view.synonyms)
  measures_by_tbl: dict[str, list[SemanticMetricSpec]] = {}
  for metric in view.measures:
    measures_by_tbl.setdefault(metric.table_name.lower(), []).append(metric)

  # Index optional physical column metadata for richer YAML field annotations.
  table_meta: dict[str, TableSchema] = (
      {t.name.lower(): t for t in schema.tables} if schema is not None else {}
  )
  desc_scalar = _yaml_quote(f"Auto-synthesized logical semantic model for {view.db_id}")
  lines: list[str] = [f"name: {view.view_name}", f"description: {desc_scalar}", "tables:"]

  # Serialize each curated logical table with PKs, dimensions, and measures.
  for tbl_name in view.tables:
    t_low = tbl_name.lower()
    t_obj = table_meta.get(t_low)
    col_map = {c.name.lower(): c for c in t_obj.columns} if t_obj else {}
    lines.extend((
        f"  - name: {tbl_name}",
        "    base_table:",
        f"      database: {view.db_id}",
        f"      table: {tbl_name}",
    ))

    # Emit table-level synonyms when available for natural-language matching.
    t_syns = syn_map.get(tbl_name, ())
    if t_syns:
      lines.append(f"    synonyms: [{', '.join(_yaml_quote(s) for s in t_syns)}]")

    # Emit explicit primary key list so entity grain keys stay visible in YAML.
    if t_obj is not None:
      pk_cols = [c.name for c in t_obj.columns if c.is_primary_key]
      if pk_cols:
        lines.extend(("    primary_key:", f"      columns: [{', '.join(pk_cols)}]"))

    # Emit categorical and identifier dimensions owned by this logical table.
    tbl_dims = [d.split(".", 1)[1] for d in view.dimensions if d.lower().startswith(f"{t_low}.")]
    if tbl_dims:
      lines.append("    dimensions:")
      for col_name in tbl_dims:
        c_obj = col_map.get(col_name.lower())
        dtype = c_obj.data_type if c_obj else "TEXT"
        lines.extend((
            f"      - name: {col_name}",
            f"        expr: {tbl_name}.{col_name}",
            f"        data_type: {dtype}",
        ))
        c_syns = syn_map.get(f"{tbl_name}.{col_name}", ())
        if c_syns:
          lines.append(f"        synonyms: [{', '.join(_yaml_quote(s) for s in c_syns)}]")
        if c_obj and c_obj.description.strip():
          lines.append(f"        description: {_yaml_quote(c_obj.description)}")
        if c_obj and c_obj.value_examples:
          ex_list = ", ".join(_yaml_quote(v) for v in c_obj.value_examples[:3])
          lines.append(f"        sample_values: [{ex_list}]")

    # Emit temporal dimensions when date/timestamp attributes exist on the table.
    tbl_times = [
        td.split(".", 1)[1] for td in view.time_dimensions if td.lower().startswith(f"{t_low}.")
    ]
    if tbl_times:
      lines.append("    time_dimensions:")
      for col_name in tbl_times:
        c_obj = col_map.get(col_name.lower())
        dtype = c_obj.data_type if c_obj else "DATE"
        lines.extend((
            f"      - name: {col_name}",
            f"        expr: {tbl_name}.{col_name}",
            f"        data_type: {dtype}",
        ))

    # Emit logical measures paired with default aggregations and synonyms.
    tbl_measures = measures_by_tbl.get(t_low, [])
    if tbl_measures:
      lines.append("    measures:")
      for metric in tbl_measures:
        lines.extend((
            f"      - name: {metric.name}",
            f"        expr: {_yaml_quote(metric.expression)}",
        ))
        if metric.description.strip():
          lines.append(f"        description: {_yaml_quote(metric.description)}")
        if metric.synonyms:
          lines.append(
              f"        synonyms: [{', '.join(_yaml_quote(s) for s in metric.synonyms)}]"
          )

  # Serialize explicit foreign-key relationships between curated logical tables.
  if view.relationships:
    lines.append("relationships:")
    for idx, rel in enumerate(view.relationships, start=1):
      lhs, _, rhs = rel.partition("=")
      left_tbl, _, left_col = lhs.strip().partition(".")
      right_tbl, _, right_col = rhs.strip().partition(".")
      lines.extend((
          f"  - name: rel_{idx}_{left_tbl}_to_{right_tbl}",
          f"    left_table: {left_tbl}",
          f"    right_table: {right_tbl}",
          "    join_type: left_outer",
          "    relationship_columns:",
          f"      - left_column: {left_col}",
          f"        right_column: {right_col}",
      ))

  # Serialize zero-leakage verified SQL demonstrations inside indented YAML.
  # Indenting `question:` avoids colliding with top-level `^Question:` parsers.
  if verified_examples:
    lines.append("verified_queries:")
    for ex in verified_examples:
      lines.extend((
          f"  - name: vq_{ex.question_id}",
          f"    db_id: {ex.db_id}",
          f"    question: {_yaml_quote(ex.question)}",
      ))
      if ex.evidence.strip():
        lines.append(f"    evidence: {_yaml_quote(ex.evidence)}")
      lines.append(f"    sql: {_yaml_quote(ex.sql)}")

  return "\n".join(lines)


def build_verified_examples_from_tasks(
    tasks: Sequence[NLQueryTask],
) -> tuple[VerifiedQueryExample, ...]:
  """Converts benchmark tasks carrying `gold_sql` into verified query records.

  Args:
    tasks: Sequence of NLQueryTask definitions.

  Returns:
    Tuple of VerifiedQueryExample objects retaining only tasks with non-empty SQL.
  """
  # Skip tasks lacking reference SQL so repository demonstrations stay executable.
  return tuple(
      VerifiedQueryExample(
          question_id=task.question_id,
          db_id=task.db_id,
          question=task.question,
          sql=task.gold_sql.strip(),
          evidence=task.evidence,
          difficulty=task.difficulty.value,
      )
      for task in tasks
      if task.gold_sql.strip()
  )


class ZeroLeakageVerifiedQueryStore:
  """Pure-stdlib LOQO/LODO verified-query retriever with hard leakage guards.

  Indexes verified NL-to-SQL demonstrations using masked-token TF-IDF weights
  and boundary-padded character 3-grams, strictly preventing any evaluation
  question or held-out database from leaking into few-shot prompt context.
  """

  def __init__(
      self,
      examples: Sequence[VerifiedQueryExample] = (),
      schemas: dict[str, DatabaseSchema] | None = None,
  ) -> None:
    """Initializes the verified-query repository and precomputes IDF statistics.

    Args:
      examples: Sequence of verified SQL demonstrations to index.
      schemas: Optional mapping `db_id -> DatabaseSchema` enabling schema-aware
        identifier masking during cross-table/cross-DB skeleton retrieval.
    """
    # Freeze repository sequence and copy schema lookup map for thread safety.
    self._examples: tuple[VerifiedQueryExample, ...] = tuple(examples)
    self._schemas: dict[str, DatabaseSchema] = dict(schemas) if schemas else {}

    # Precompute masked token streams, character trigrams, and document frequencies.
    self._masked_tokens: list[tuple[str, ...]] = []
    self._trigrams: list[frozenset[str]] = []
    doc_freq: Counter[str] = Counter()

    for ex in self._examples:
      ex_schema = self._schemas.get(ex.db_id)
      masked_text, tokens = mask_question_for_retrieval(
          ex.question, ex.evidence, schema=ex_schema
      )
      self._masked_tokens.append(tokens)
      self._trigrams.append(_compute_char_trigrams(masked_text))
      # Increment document frequency once per unique masked token per example.
      for uniq_tok in set(tokens):
        doc_freq[uniq_tok] += 1

    # Smooth IDF prevents division by zero and down-weights ubiquitous tokens.
    num_docs = len(self._examples)
    self._default_idf: float = math.log((1.0 + num_docs) / 1.0) + 1.0
    self._idf_weights: dict[str, float] = {
        tok: math.log((1.0 + num_docs) / (1.0 + df)) + 1.0
        for tok, df in doc_freq.items()
    }
    # Log index cardinality lazily for offline experiment provenance audits.
    _LOGGER.debug(
        "Initialized ZeroLeakageVerifiedQueryStore with %d examples (%d terms).",
        num_docs,
        len(self._idf_weights),
    )

  @classmethod
  def from_tasks(
      cls,
      tasks: Sequence[NLQueryTask],
      schemas: dict[str, DatabaseSchema] | None = None,
  ) -> "ZeroLeakageVerifiedQueryStore":
    """Constructs a store directly from a sequence of `NLQueryTask` items.

    Args:
      tasks: Benchmark tasks with populated `gold_sql` fields.
      schemas: Optional mapping `db_id -> DatabaseSchema` for identifier masking.

    Returns:
      Populated ZeroLeakageVerifiedQueryStore instance.
    """
    # Convert tasks with valid gold SQL into immutable VerifiedQueryExample rows.
    return cls(build_verified_examples_from_tasks(tasks), schemas=schemas)

  @property
  def size(self) -> int:
    """Returns total number of verified SQL demonstrations stored."""
    # Expose repository size cleanly for telemetry and test assertions.
    return len(self._examples)

  def validate_examples(
      self,
      target_task: NLQueryTask,
      candidates: Sequence[VerifiedQueryExample],
      isolation_mode: str = "loqo",
  ) -> None:
    """Audits `candidates` against `target_task` and raises on any leakage.

    Args:
      target_task: Evaluation task under prediction.
      candidates: Candidate verified SQL examples to inspect.
      isolation_mode: Active zero-leakage protocol (`'loqo'` or `'lodo'`).

    Raises:
      DataLeakageViolationError: If any candidate leaks `target_task`.
      CloudPatternError: If `isolation_mode` is invalid.
    """
    # Delegate directly to canonical hard-invariant enforcement helper.
    assert_zero_leakage(target_task, candidates, isolation_mode=isolation_mode)

  def retrieve_with_scores(
      self,
      target_task: NLQueryTask,
      top_k: int = 3,
      isolation_mode: str = "loqo",
      min_similarity: float = 0.05,
      schema: DatabaseSchema | None = None,
  ) -> tuple[tuple[VerifiedQueryExample, float], ...]:
    """Retrieves top-k zero-leakage verified demonstrations with similarity scores.

    Excludes any example matching `target_task.question_id`, normalized
    `target_task.question`, or (in `'lodo'` mode) `target_task.db_id`, ranks
    eligible examples via `0.65 * tfidf_cosine + 0.35 * trigram_jaccard` plus a
    same-database affinity bonus in `'loqo'` mode, and runs a final
    `assert_zero_leakage` post-condition check before returning.

    Args:
      target_task: Evaluation task requesting few-shot SQL demonstrations.
      top_k: Maximum number of verified examples to return (`>= 0`).
      isolation_mode: `'loqo'` (Leave-One-Question-Out) or `'lodo'`
        (Leave-One-Database-Out).
      min_similarity: Minimum base similarity threshold in `[0.0, 1.0]`.
      schema: Optional DatabaseSchema for masking target question identifiers.

    Returns:
      Tuple of `(VerifiedQueryExample, score)` pairs sorted by score descending.

    Raises:
      CloudPatternError: If `isolation_mode` is invalid or `top_k < 0`.
      DataLeakageViolationError: If post-condition leakage audit fails.
    """
    # Validate isolation protocol and retrieval budget before scanning index.
    mode = _validate_isolation_mode(isolation_mode)
    if top_k < 0:
      raise CloudPatternError(f"top_k must be >= 0, got {top_k}.")
    if top_k == 0 or not self._examples:
      return ()

    # Mask target question using supplied schema or indexed schema if registered.
    eff_schema = schema or self._schemas.get(target_task.db_id)
    target_masked, target_tokens = mask_question_for_retrieval(
        target_task.question, target_task.evidence, schema=eff_schema
    )
    target_trigrams = _compute_char_trigrams(target_masked)
    target_db_low = target_task.db_id.strip().lower()

    scored: list[tuple[float, str, VerifiedQueryExample]] = []
    # Score only strictly non-leaky candidates matching active isolation rules.
    for idx, cand in enumerate(self._examples):
      leaky, _ = is_leaky_example(target_task, cand, isolation_mode=mode)
      if leaky:
        continue

      # Blend masked-token TF-IDF cosine (0.65) with character 3-gram Jaccard (0.35).
      cos_sim = _tfidf_cosine(
          target_tokens, self._masked_tokens[idx], self._idf_weights, self._default_idf
      )
      tri_sim = _trigram_jaccard(target_trigrams, self._trigrams[idx])
      base_sim = (0.65 * cos_sim) + (0.35 * tri_sim)
      if base_sim < min_similarity:
        continue

      # Prefer same-database demonstrations in LOQO mode for schema alignment.
      same_db_bonus = (
          0.15 if (mode == "loqo" and cand.db_id.strip().lower() == target_db_low) else 0.0
      )
      final_score = round(min(1.0, base_sim + same_db_bonus), 6)
      scored.append((final_score, cand.question_id, cand))

    # Sort deterministically by score descending, breaking ties by question_id.
    scored.sort(key=lambda item: (-item[0], item[1]))
    top_pairs = tuple((cand, score) for score, _, cand in scored[:top_k])

    # Defense-in-depth post-condition invariant before exposing any example.
    assert_zero_leakage(target_task, [cand for cand, _ in top_pairs], isolation_mode=mode)
    return top_pairs

  def retrieve(
      self,
      target_task: NLQueryTask,
      top_k: int = 3,
      isolation_mode: str = "loqo",
      min_similarity: float = 0.05,
      schema: DatabaseSchema | None = None,
  ) -> tuple[VerifiedQueryExample, ...]:
    """Retrieves top-k zero-leakage verified demonstrations for `target_task`.

    Args:
      target_task: Evaluation task requesting few-shot SQL demonstrations.
      top_k: Maximum number of verified examples to return (`>= 0`).
      isolation_mode: `'loqo'` (Leave-One-Question-Out) or `'lodo'`
        (Leave-One-Database-Out).
      min_similarity: Minimum base similarity threshold in `[0.0, 1.0]`.
      schema: Optional DatabaseSchema for masking target question identifiers.

    Returns:
      Tuple of verified SQL demonstrations passing strict zero-leakage guards.

    Raises:
      CloudPatternError: If `isolation_mode` is invalid or `top_k < 0`.
      DataLeakageViolationError: If post-condition leakage audit fails.
    """
    # Delegate scoring and hard leakage checks to `retrieve_with_scores`.
    pairs = self.retrieve_with_scores(
        target_task=target_task,
        top_k=top_k,
        isolation_mode=isolation_mode,
        min_similarity=min_similarity,
        schema=schema,
    )
    return tuple(cand for cand, _ in pairs)
