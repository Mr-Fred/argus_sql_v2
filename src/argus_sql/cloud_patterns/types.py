"""Immutable data contracts for RQ3 zero-leakage cloud-context emulation arms.

Defines frozen specifications for logical semantic metrics, Snowflake-style
semantic views, verified-query demonstrations, and shared cloud-pattern config.
"""

import dataclasses


# Logical metric specification rendered inside Semantic YAML and Metric Views.
@dataclasses.dataclass(frozen=True)
class SemanticMetricSpec:
  """Logical measure or derived KPI definition for a relational semantic layer.

  Attributes:
    name: Canonical lowercase metric identifier (e.g., 'total_free_meals').
    expression: SQL aggregation or ratio expression over physical columns.
    table_name: Primary physical table hosting the underlying measure column.
    description: Human-readable business definition of the metric.
    synonyms: Natural-language aliases assisting semantic intent grounding.
  """

  # Canonical metric name and SQL formula expression.
  name: str
  expression: str
  table_name: str
  # Descriptive business metadata and linguistic aliases.
  description: str = ""
  synonyms: tuple[str, ...] = ()


# Logical semantic model mirroring Snowflake Cortex Analyst YAML specifications.
@dataclasses.dataclass(frozen=True)
class SemanticViewSpec:
  """Auto-synthesized logical semantic model over one relational database.

  Attributes:
    db_id: Target database identifier matching `DatabaseSchema.db_id`.
    view_name: Logical semantic model identifier (e.g., 'schools_semantic').
    tables: Ordered tuple of curated logical table names in the model.
    dimensions: Qualified categorical/identifier dimensions (`table.column`).
    time_dimensions: Qualified temporal dimensions (`table.column`).
    measures: Auto-synthesized or curated `SemanticMetricSpec` definitions.
    relationships: Explicit join relationship predicates (`src.col = dst.col`).
    synonyms: Ordered pairs `(qualified_target, synonym_tuple)` for grounding.
    yaml_text: Rendered Snowflake-style Semantic Model YAML text.
  """

  # Target schema identity and logical view naming.
  db_id: str
  view_name: str
  tables: tuple[str, ...] = ()
  # Partitioned semantic column taxonomy and explicit join relationships.
  dimensions: tuple[str, ...] = ()
  time_dimensions: tuple[str, ...] = ()
  measures: tuple[SemanticMetricSpec, ...] = ()
  relationships: tuple[str, ...] = ()
  # Linguistic synonyms and serialized YAML payload.
  synonyms: tuple[tuple[str, tuple[str, ...]], ...] = ()
  yaml_text: str = ""


# Verified NL-to-SQL demonstration stored in a zero-leakage query repository.
@dataclasses.dataclass(frozen=True)
class VerifiedQueryExample:
  """Single verified natural-language-to-SQL demonstration for VQR retrieval.

  Attributes:
    question_id: Unique repository/task identifier enforced by LOQO guards.
    db_id: Source database identifier enforced by LODO isolation guards.
    question: Verified natural-language question text.
    sql: Verified read-only SQLite SELECT statement.
    evidence: Optional domain formula or external evidence annotation.
    difficulty: Optional complexity tier label ('simple', 'moderate', etc.).
  """

  # Provenance keys audited by strict LOQO/LODO leakage invariants.
  question_id: str
  db_id: str
  # Paired natural-language prompt and verified SQL query body.
  question: str
  sql: str
  # Optional auxiliary formula context and stratification tag.
  evidence: str = ""
  difficulty: str = ""


# Unified configuration tuning all three controlled RQ3 cloud emulation arms.
@dataclasses.dataclass(frozen=True)
class CloudPatternConfig:
  """Configuration controlling zero-leakage VQR, view caps, and catalog arms.

  Attributes:
    top_k_verified: Maximum verified SQL demonstrations injected into
      `P_Snowflake_SemanticYAML` (`>= 0`).
    isolation_mode: Strict zero-leakage protocol (`'loqo'` for
      Leave-One-Question-Out or `'lodo'` for Leave-One-Database-Out).
    min_similarity: Minimum hybrid masked-TF-IDF / 3-gram Jaccard score
      required to retain a verified SQL demonstration.
    max_scoped_tables: Hard upper bound on tables/views retained in
      `P_Databricks_GrainViews` (clamped strictly to `<= 5`).
    max_columns_per_view: Maximum non-key columns retained on ultra-wide tables
      inside `P_Databricks_GrainViews` while keeping 100% of keys/bridges.
    google_candidate_k: Multi-path synthesis candidate count for
      `P_Google_KnowledgeCatalog` (defaults to `3`).
    cache_model_name: Foundation model recorded in Vertex Context Cache
      manifests emitted by `P_Google_KnowledgeCatalog`.
    cache_ttl_seconds: Vertex Context Cache TTL in seconds (`1800`..`3600`).
    include_physical_ddl_in_snowflake: When True, appends curated physical
      `CREATE TABLE` DDL beneath the Semantic Model YAML for dialect precision.
  """

  # Zero-leakage verified-query repository controls for Snowflake pattern arm.
  top_k_verified: int = 3
  isolation_mode: str = "loqo"
  min_similarity: float = 0.05
  # Strict <= 5 table/view budget for Databricks GrainViews pattern arm.
  max_scoped_tables: int = 5
  max_columns_per_view: int = 36
  # Multi-path synthesis and Vertex Context Cache settings for Google Catalog arm.
  google_candidate_k: int = 3
  cache_model_name: str = "gemini-2.5-pro"
  cache_ttl_seconds: int = 3600
  # Keep curated CREATE TABLE DDL beside Semantic YAML for exact identifier types.
  include_physical_ddl_in_snowflake: bool = True
