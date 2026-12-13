"""Enterprise Data Catalog Manager implementing MetadataCatalogPort for Argus-SQL.

Unifies inverted Character 3-Gram cell indexing (via CellValueRetriever),
batched offline MIN..MAX domain ranges, CSV description grounding, and Vertex AI
context caching manifests in a cohesive enterprise domain service.
"""

from collections.abc import Sequence
import logging
import pathlib
import re

from argus_sql.contracts.schema_ddl_renderer import render_schema_ddl
from argus_sql.contracts.types import DatabaseSchema
from argus_sql.contracts.types import IntentFrame
from argus_sql.contracts.types import QueryDifficulty
from argus_sql.contracts.types import ValueMatch
from argus_sql.linking.exceptions import ValueIndexError
from argus_sql.linking.value_retriever import CellValueRetriever
from argus_sql.linking.value_retriever import _compute_trigrams
from argus_sql.metadata.domain_profiler import DomainProfiler
from argus_sql.metadata.exceptions import CatalogNotFoundError
from argus_sql.metadata.exceptions import CellIndexError
from argus_sql.metadata.exceptions import ProfileNotFoundError
from argus_sql.metadata.types import ColumnProfile
from argus_sql.metadata.types import ContextCacheManifest

# Module-level logger following Google Python Style Guide lazy-% conventions.
_LOGGER = logging.getLogger(__name__)


def _extract_trigrams(text: str) -> frozenset[str]:
  """Generates boundary-padded character 3-grams from a normalized string.

  Args:
    text: Input string literal.

  Returns:
    Frozenset of character 3-grams including boundary whitespace shingles.
  """
  # Reuse canonical CellValueRetriever trigram padding for consistent scoring.
  return _compute_trigrams(text.lower().strip())


def _jaccard_similarity(set_a: frozenset[str], set_b: frozenset[str]) -> float:
  """Computes Jaccard similarity between two character trigram sets.

  Args:
    set_a: First trigram frozenset.
    set_b: Second trigram frozenset.

  Returns:
    Normalized Jaccard coefficient in [0.0, 1.0].
  """
  # Boundary invariant: empty sets yield zero resemblance.
  if not set_a or not set_b:
    return 0.0
  # Compute ratio of overlapping character shingles to combined vocabulary.
  intersection_len = len(set_a & set_b)
  union_len = len(set_a | set_b)
  return intersection_len / union_len if union_len > 0 else 0.0


def _strip_legacy_tables(schema: DatabaseSchema) -> DatabaseSchema:
  """Excludes distractor `*_legacy` tables from cell indexing."""
  # Drop backup legacy tables so stale cell copies never shadow canonical columns.
  active_tables = tuple(
      t for t in schema.tables if "legacy" not in t.name.lower()
  )
  return DatabaseSchema(
      db_id=schema.db_id,
      tables=active_tables or schema.tables,
      foreign_keys=schema.foreign_keys,
  )


class EnterpriseCatalogManager:
  """Enterprise data catalog managing schemas, profiles, and inverted 3-gram indices."""

  def __init__(
      self,
      profiler: DomainProfiler | None = None,
      similarity_threshold: float = 0.45,
      max_cell_matches_per_token: int = 8,
  ) -> None:
    """Initializes the catalog manager with optional profiler and index settings.

    Args:
      profiler: Optional DomainProfiler instance for introspecting databases.
      similarity_threshold: Minimum similarity score to surface a matched cell.
      max_cell_matches_per_token: Upper bound on total grounded matches returned.
    """
    # Profiler invariant: default to standard DomainProfiler if none supplied.
    self._profiler = profiler or DomainProfiler()
    # Floor matches CellValueRetriever default (0.45) to block spurious prose hits.
    self._similarity_threshold = similarity_threshold
    # Cap returned literals to avoid blowing up schema DDL comment budgets.
    self._max_cell_matches = max_cell_matches_per_token

    # In-memory storage structures for pre-warmed enterprise catalogs.
    self._schemas: dict[str, DatabaseSchema] = {}
    self._profiles: dict[tuple[str, str, str], ColumnProfile] = {}
    self._retrievers: dict[str, CellValueRetriever] = {}

  def register_database(
      self,
      db_id: str,
      schema: DatabaseSchema,
      profiles: Sequence[ColumnProfile] = (),
      retriever: CellValueRetriever | None = None,
  ) -> None:
    """Registers an existing database schema, profiles, and optional retriever.

    Args:
      db_id: Unique database identifier string.
      schema: DatabaseSchema contract.
      profiles: Sequence of precomputed ColumnProfile contracts.
      retriever: Optional pre-built CellValueRetriever for instant lookup.
    """
    # Store schema keyed by canonical db_id for fast O(1) lookup at query time.
    self._schemas[db_id] = schema
    # Index column profiles case-insensitively across table and column names.
    for prof in profiles:
      key = (db_id, prof.table_name.lower(), prof.column_name.lower())
      self._profiles[key] = prof
    # Build a lightweight sample-based retriever if caller omitted SQLite path.
    if retriever is not None:
      self._retrievers[db_id] = retriever
    elif db_id not in self._retrievers:
      self._retrievers[db_id] = CellValueRetriever.from_schema_and_sqlite(
          _strip_legacy_tables(schema), sqlite_path=None
      )
    _LOGGER.info(
        "Registered database %s with %d tables and %d profiles.",
        db_id,
        len(schema.tables),
        len(profiles),
    )

  def is_database_registered(self, db_id: str) -> bool:
    """Returns True if the database schema is registered in the catalog.

    Args:
      db_id: Unique database identifier string.

    Returns:
      True if registered, False otherwise.
    """
    # Check in-memory catalog map without performing SQLite disk I/O.
    return db_id in self._schemas

  def is_cell_index_built(self, db_id: str) -> bool:
    """Returns True if the 3-gram cell index has been constructed for the database.

    Args:
      db_id: Unique database identifier string.

    Returns:
      True if a SQLite-backed or non-empty cell index exists, False otherwise.
    """
    # Verify non-empty posting entries so cold DBs trigger upfront hydration.
    retriever = self._retrievers.get(db_id)
    return retriever is not None and bool(retriever.entries)

  def hydrate_from_sqlite(
      self,
      db_id: str,
      db_path: pathlib.Path,
      base_schema: DatabaseSchema,
      description_dir: pathlib.Path | None = None,
      index_cells: bool = True,
      skip_if_hydrated: bool = False,
  ) -> None:
    """Profiles and indexes an SQLite database into the catalog once upfront.

    Args:
      db_id: Unique database identifier string.
      db_path: Path to read-only SQLite database file.
      base_schema: Base DatabaseSchema contract.
      description_dir: Optional path to directory holding description CSVs.
      index_cells: Whether to build inverted Character 3-Gram cell index.
      skip_if_hydrated: When True, avoids re-scanning SQLite range bounds if
        `base_schema` already carries hydrated range/example metadata.

    Raises:
      MetadataError: If database profiling or indexing fails.
    """
    # Profiling invariant: execute batched offline profiling once per database.
    hydrated_schema, profile_map = self._profiler.profile_database(
        db_path=db_path,
        schema=base_schema,
        description_dir=description_dir,
        skip_if_hydrated=skip_if_hydrated,
    )
    # Persist hydrated schema and column statistics before building cell index.
    self.register_database(db_id, hydrated_schema, list(profile_map.values()))

    # Indexing invariant: build O(1) inverted 3-gram cell index via SQLite RO.
    if index_cells:
      self.build_cell_index(db_id, db_path, hydrated_schema)

  def build_cell_index(
      self,
      db_id: str,
      db_path: pathlib.Path,
      schema: DatabaseSchema,
      max_cells_per_column: int = 500,
  ) -> None:
    """Builds an inverted Character 3-Gram index over distinct text cells.

    Args:
      db_id: Database identifier.
      db_path: Path to read-only SQLite database file.
      schema: DatabaseSchema contract.
      max_cells_per_column: Maximum distinct cells indexed per column.

    Raises:
      CellIndexError: If SQLite cell indexing queries fail.
    """
    # Exclude backup *_legacy tables so distractor literals never shadow active tables.
    filtered_schema = _strip_legacy_tables(schema)
    try:
      # Delegate inverted trigram posting creation to read-only CellValueRetriever.
      retriever = CellValueRetriever.from_schema_and_sqlite(
          schema=filtered_schema,
          sqlite_path=db_path,
          max_distinct_per_column=max_cells_per_column,
      )
    except ValueIndexError as err:
      _LOGGER.error("Cell indexing failed on database %s: %s", db_id, err)
      raise CellIndexError(f"Cell indexing failed for {db_id}: {err}") from err

    # Cache populated retriever for sub-millisecond query-time lookups.
    self._retrievers[db_id] = retriever
    _LOGGER.info(
        "Built inverted 3-gram cell index for %s with %d distinct entries.",
        db_id,
        len(retriever.entries),
    )

  def get_database_schema(self, db_id: str) -> DatabaseSchema:
    """Retrieves the hydrated DatabaseSchema contract for a given database ID.

    Args:
      db_id: Unique database identifier string.

    Returns:
      DatabaseSchema contract containing tables, columns, and foreign keys.

    Raises:
      CatalogNotFoundError: If the database is not registered in the catalog.
    """
    # Fail fast with explicit domain exception when db_id was never registered.
    if db_id not in self._schemas:
      raise CatalogNotFoundError(f"Database '{db_id}' not found in catalog.")
    return self._schemas[db_id]

  def get_column_profile(
      self, db_id: str, table: str, column: str
  ) -> ColumnProfile:
    """Retrieves statistical domain profile for a specific table column.

    Args:
      db_id: Unique database identifier string.
      table: Physical table name.
      column: Physical column name.

    Returns:
      ColumnProfile containing statistical domain bounds and descriptions.

    Raises:
      ProfileNotFoundError: If the profile is missing or column does not exist.
    """
    # Look up profile case-insensitively because SQLite identifiers fold case.
    key = (db_id, table.lower(), column.lower())
    if key not in self._profiles:
      raise ProfileNotFoundError(
          f"Column profile not found for {db_id}.{table}.{column}"
      )
    return self._profiles[key]

  def find_cell_matches_for_intent(
      self,
      db_id: str,
      intent: IntentFrame,
      top_k: int | None = None,
  ) -> Sequence[ValueMatch]:
    """Retrieves grounded database cells using full IntentFrame context.

    Preserves multi-word entities, suppresses schema-word prefix noise, and
    applies hierarchy shadow disambiguation in sub-millisecond O(1) posting lookups.

    Args:
      db_id: Target database identifier string.
      intent: Canonicalized IntentFrame containing question and entity spans.
      top_k: Optional cap on returned ValueMatch results.

    Returns:
      Tuple of deduplicated ValueMatch objects sorted by similarity descending.
    """
    # Return empty tuple gracefully when cell index is absent or empty.
    retriever = self._retrievers.get(db_id)
    if retriever is None or not retriever.entries:
      return ()
    effective_k = top_k if top_k is not None else self._max_cell_matches
    # Execute inverted trigram lookup with Mail*/City shadow disambiguation.
    return retriever.retrieve(
        intent,
        top_k=effective_k,
        min_similarity=self._similarity_threshold,
    )

  def find_cell_matches(
      self, db_id: str, query_tokens: Sequence[str]
  ) -> Sequence[ValueMatch]:
    """Retrieves database cell matches for query tokens via inverted 3-grams.

    Args:
      db_id: Target database identifier string.
      query_tokens: Extracted entity spans or query word tokens.

    Returns:
      Sequence of grounded ValueMatch items exceeding similarity threshold.
    """
    # Guard missing index or empty token sequences before building IntentFrame.
    retriever = self._retrievers.get(db_id)
    if retriever is None or not retriever.entries or not query_tokens:
      return ()

    # Drop single-character noise tokens unless handled via IntentFrame entities.
    clean_tokens = tuple(t.strip() for t in query_tokens if len(t.strip()) >= 2)
    if not clean_tokens:
      return ()

    # Delegate primary retrieval to inverted 3-gram index with disambiguation.
    synthetic_intent = IntentFrame(
        raw_question=" ".join(clean_tokens),
        canonical_question=" ".join(clean_tokens),
        disfluencies_removed=0,
        entities=clean_tokens,
        requires_floating_division=False,
        requires_extrema_order=False,
        expected_projection_arity=1,
        complexity=QueryDifficulty.MODERATE,
        evidence="",
    )
    matches: dict[tuple[str, str, str], ValueMatch] = {
        (m.table_name, m.column_name, m.matched_value): m
        for m in retriever.retrieve(
            synthetic_intent,
            top_k=self._max_cell_matches,
            min_similarity=self._similarity_threshold,
        )
    }

    # Supplement with whole-word containment hits for explicit single-word tokens
    # targeting multi-word entities (e.g., 'Angeles' -> 'Los Angeles').
    for tok in clean_tokens:
      low_tok = tok.lower()
      if len(low_tok) < 4 or " " in low_tok:
        continue
      for entry in retriever.entries:
        words = entry.normalized_value.split()
        if len(words) >= 2 and low_tok in words:
          cell_key = (entry.table_name, entry.column_name, entry.raw_value)
          if cell_key not in matches:
            matches[cell_key] = ValueMatch(
                table_name=entry.table_name,
                column_name=entry.column_name,
                matched_value=entry.raw_value,
                query_span=tok,
                similarity_score=round(len(low_tok) / len(entry.normalized_value), 4),
            )

    # Sort descending by similarity so strongest grounded cells lead DDL comments.
    ranked = sorted(
        matches.values(), key=lambda m: m.similarity_score, reverse=True
    )
    return tuple(ranked[: self._max_cell_matches])

  def build_context_cache_manifest(
      self,
      db_id: str,
      model_name: str = "gemini-2.5-pro",
      ttl_seconds: int = 3600,
  ) -> ContextCacheManifest:
    """Creates a ContextCacheManifest for Vertex AI context caching bridge.

    Args:
      db_id: Registered database identifier.
      model_name: Foundation Gemini model name for context caching.
      ttl_seconds: Cache TTL in seconds (bounded between 1800s and 3600s).

    Returns:
      ContextCacheManifest ready for cachedContents.create API payload.

    Raises:
      CatalogNotFoundError: If database is not registered.
    """
    # Resolve registered schema and render canonical DDL text with metadata.
    schema = self.get_database_schema(db_id)
    ddl_text = render_schema_ddl(schema)

    # Count grounded descriptions and statistical ranges for cache telemetry.
    desc_count = sum(
        1
        for table in schema.tables
        for col in table.columns
        if col.description.strip()
    )
    prof_count = sum(
        1
        for table in schema.tables
        for col in table.columns
        if col.value_range is not None
    )

    # Clamp TTL to Vertex AI cachedContents supported window (30-60 minutes).
    clamped_ttl = max(1800, min(3600, ttl_seconds))
    return ContextCacheManifest(
        db_id=db_id,
        model_name=model_name,
        display_name=f"argus-cache-{db_id}",
        ttl_seconds=clamped_ttl,
        ddl_text=ddl_text,
        description_count=desc_count,
        profile_count=prof_count,
    )
