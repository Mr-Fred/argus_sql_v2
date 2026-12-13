"""Enterprise Metadata Catalog package for Argus-SQL.

Provides database schema hydration, offline MIN..MAX profiling, Character 3-Gram
cell literal inverted indexing, and Vertex AI context caching bridge.
"""

# Re-export core catalog management and domain profiling implementations.
from argus_sql.metadata.catalog_manager import EnterpriseCatalogManager
from argus_sql.metadata.domain_profiler import DomainProfiler

# Re-export explicit domain exception hierarchy for catalog errors.
from argus_sql.metadata.exceptions import CatalogNotFoundError
from argus_sql.metadata.exceptions import CellIndexError
from argus_sql.metadata.exceptions import MetadataError
from argus_sql.metadata.exceptions import ProfileNotFoundError
from argus_sql.metadata.exceptions import ProfilingError

# Re-export data contracts and protocol definitions for port consumers.
from argus_sql.metadata.types import ColumnProfile
from argus_sql.metadata.types import ContextCacheManifest
from argus_sql.metadata.types import MetadataCatalogPort

# Invariant: explicit public symbols exported by metadata package.
__all__ = [
    "CatalogNotFoundError",
    "CellIndexError",
    "ColumnProfile",
    "ContextCacheManifest",
    "DomainProfiler",
    "EnterpriseCatalogManager",
    "MetadataCatalogPort",
    "MetadataError",
    "ProfileNotFoundError",
    "ProfilingError",
]
