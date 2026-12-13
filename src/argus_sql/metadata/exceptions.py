"""Domain exception hierarchy for metadata catalog and profiling subsystems."""


# Invariant: root domain exception for all metadata and catalog errors.
class MetadataError(Exception):
  """Base exception for all metadata retrieval and catalog errors."""


# Invariant: raised when database or table cannot be resolved in catalog.
class CatalogNotFoundError(MetadataError):
  """Raised when a requested database or table is not registered in the catalog."""


# Invariant: raised when statistical profile is missing for an attribute.
class ProfileNotFoundError(MetadataError):
  """Raised when statistical domain profile is missing for a table column."""


# Invariant: raised when inverted cell indexing or text matching fails.
class CellIndexError(MetadataError):
  """Raised when cell literal inverted indexing fails or receives malformed data."""


# Invariant: raised when database introspection or SQLite reading fails.
class ProfilingError(MetadataError):
  """Raised when statistical profiling of a database fails."""
