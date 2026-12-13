"""Data contracts and port interfaces for the enterprise metadata catalog."""

from collections.abc import Sequence
import dataclasses
from typing import Protocol
from typing import runtime_checkable

# Invariant: import core domain contracts for schema and grounded value types.
from argus_sql.contracts.types import DatabaseSchema
from argus_sql.contracts.types import ValueMatch


# Invariant: immutable dataclass capturing statistical domain bounds per column.
@dataclasses.dataclass(frozen=True)
class ColumnProfile:
  """Statistical domain bounds and semantics for a database table column.

  Attributes:
    table_name: Physical table owning the column.
    column_name: Physical attribute name.
    data_type: Declared SQLite data type.
    min_value: String representation of lowest observed value or None.
    max_value: String representation of highest observed value or None.
    distinct_count: Cardinality of distinct non-null values.
    null_count: Count of observed null entries.
    description: Semantic business definition grounded from CSV/codebooks.
    sample_values: Representative non-null sample literals.
    is_bounded: True if min_value and max_value delimit a meaningful range.
  """

  # Identifying attributes for physical column location.
  table_name: str
  column_name: str
  data_type: str
  # Statistical range extrema for query filter bounds.
  min_value: str | None = None
  max_value: str | None = None
  # Cardinality and sparsity metrics.
  distinct_count: int = 0
  null_count: int = 0
  # Grounded semantic description and representative values.
  description: str = ""
  sample_values: tuple[str, ...] = ()
  is_bounded: bool = False


# Invariant: immutable manifest payload for Vertex AI context caching bridge.
@dataclasses.dataclass(frozen=True)
class ContextCacheManifest:
  """Payload metadata required to create a Vertex AI CachedContent resource.

  Attributes:
    db_id: Unique database identifier.
    model_name: Target Gemini foundation model identifier.
    display_name: Human-readable cached content label.
    ttl_seconds: Cache time-to-live in seconds (1800s to 3600s).
    ddl_text: Canonical rendered DDL representation of database schema.
    description_count: Number of column descriptions packed into cache.
    profile_count: Number of statistical domain bounds packed into cache.
  """

  # Cache resource identification.
  db_id: str
  model_name: str
  display_name: str
  # Cache validity lifecycle in seconds.
  ttl_seconds: int
  # Schema content and metadata coverage.
  ddl_text: str
  description_count: int
  profile_count: int


# Invariant: runtime checkable protocol defining metadata catalog port.
@runtime_checkable
class MetadataCatalogPort(Protocol):
  """Domain port interface for enterprise database metadata and cell catalog."""

  # Schema contract retrieval signature.
  def get_database_schema(self, db_id: str) -> DatabaseSchema:
    """Retrieves the hydrated DatabaseSchema contract for a given database ID.

    Args:
      db_id: Unique database identifier string.

    Returns:
      DatabaseSchema contract containing tables, columns, and foreign keys.

    Raises:
      CatalogNotFoundError: If the database is not registered in the catalog.
    """
    ...

  # Statistical profile retrieval signature.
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
    ...

  # 3-gram cell value match retrieval signature.
  def find_cell_matches(
      self, db_id: str, query_tokens: Sequence[str]
  ) -> Sequence[ValueMatch]:
    """Retrieves database cell matches for query tokens via character 3-grams.

    Args:
      db_id: Target database identifier string.
      query_tokens: Extracted entity spans or query word tokens.

    Returns:
      Sequence of grounded ValueMatch items exceeding similarity threshold.
    """
    ...
