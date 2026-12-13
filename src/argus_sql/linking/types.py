"""Configuration and scoring contracts for hybrid schema and value linking."""

from collections.abc import Sequence
import dataclasses
import enum
from typing import Protocol
from typing import runtime_checkable

# Invariant: import contracts for schema representation and grounded values.
from argus_sql.contracts.types import DatabaseSchema
from argus_sql.contracts.types import IntentFrame
from argus_sql.contracts.types import LinkedSchemaContext
from argus_sql.contracts.types import ValueMatch


# 4-tier functional column taxonomy established by GrainSQL empirical winner.
class GrainRole(str, enum.Enum):
  """4-tier functional column taxonomy established by GrainSQL."""

  # Primary keys establishing row entity identity.
  GRAIN_KEY = "grain_key"
  # Foreign keys and junction attributes connecting grain entities.
  GRAIN_BRIDGE = "grain_bridge"
  # Categorical, temporal, and descriptive attributes.
  DIMENSION = "dimension"
  # Additive and aggregatable numeric attributes.
  MEASURE = "measure"


# Domain port interface for pluggable schema linking implementations.
@runtime_checkable
class SchemaLinkerPort(Protocol):
  """Port interface for pluggable enterprise schema linkers."""

  def link_schema(
      self,
      schema: DatabaseSchema,
      question: str,
      evidence: str = "",
      value_matches: Sequence[ValueMatch] = (),
  ) -> LinkedSchemaContext:
    """Links schema tables and columns for an input question and evidence.

    Args:
      schema: Target DatabaseSchema contract.
      question: Natural language question or spoken utterance.
      evidence: Optional external domain evidence or calculation rules.
      value_matches: Optional grounded database cell literals.

    Returns:
      LinkedSchemaContext containing selected tables, columns, and DDL prompt.
    """
    ...


# Lightweight Stage 1 port for optional structured LLM intent extraction.
class IntentExtractorPort(Protocol):
  """Port interface for batched Stage 1 intent extraction with deterministic fallback."""

  def extract_intent_batch(
      self,
      items: Sequence[tuple[str, str]],
  ) -> tuple[IntentFrame, ...]:
    """Extracts structured IntentFrame contracts for `(question, evidence)` pairs.

    Args:
      items: Sequence of `(question, evidence)` input pairs.

    Returns:
      Tuple of IntentFrame contracts aligned 1-to-1 with `items`.
    """
    ...


# Stores indexed cell literal metadata and precomputed character 3-grams.
@dataclasses.dataclass(frozen=True)
class ValueIndexEntry:
  """Single distinct database string value indexed for fuzzy n-gram lookup.

  Attributes:
    table_name: Physical table owning the column.
    column_name: Physical TEXT column holding `raw_value`.
    raw_value: Exact string value stored in SQLite.
    normalized_value: Lowercased whitespace-collapsed string for comparison.
    trigrams: Frozenset of padded character 3-grams for Jaccard retrieval.
    column_cardinality: Distinct non-null cell count observed on this column.
  """

  # Physical attribute coordinates.
  table_name: str
  column_name: str
  # Exact cell contents and normalized representations.
  raw_value: str
  normalized_value: str
  trigrams: frozenset[str]
  column_cardinality: int = 0


# Breakdown of lexical, evidence, and cell-value relevance per column.
@dataclasses.dataclass(frozen=True)
class ColumnScore:
  """Interpretable multi-signal relevance score for one database column.

  Attributes:
    table_name: Physical table name.
    column_name: Physical column name.
    lexical_score: Overlap score between question tokens and column metadata.
    evidence_score: Overlap score with external domain evidence formulas.
    value_score: Maximum grounded cell-value similarity on this column.
  """

  # Attribute identifiers.
  table_name: str
  column_name: str
  # Individual relevance components.
  lexical_score: float
  evidence_score: float
  value_score: float

  @property
  def total_score(self) -> float:
    """Computes weighted sum prioritizing grounded values and evidence cues."""
    # Grounded cell hits and domain evidence carry higher precision than names.
    return (
        self.lexical_score
        + (1.35 * self.evidence_score)
        + (1.65 * self.value_score)
    )


# Tunable hyperparameters enabling clean ablation studies across systems.
@dataclasses.dataclass(frozen=True)
class SchemaLinkerConfig:
  """Configuration controlling pruning aggressiveness and ablation toggles.

  Attributes:
    max_columns_per_table: Upper bound on non-key columns kept on wide tables.
    full_table_column_ceiling: Keep all columns when a selected table has at
      most this many columns so measure/type columns are never dropped.
    min_column_score: Minimum relevance score to seed a table from column hits.
    enable_fk_closure: Whether to recover bridge tables via FK graph closure.
    enable_value_grounding: Whether to inject n-gram grounded cell literals.
    top_k_values: Maximum grounded `ValueMatch` items retained per query.
  """

  # Prune ultra-wide tables (>50 cols, e.g., 115-col sports/card tables) cleanly.
  max_columns_per_table: int = 36
  # Narrow and medium tables (<=50 cols) keep 100% of columns once selected.
  full_table_column_ceiling: int = 50
  # Threshold suppresses random 1-character substring collisions during seeding.
  min_column_score: float = 0.18
  # Relational closure and literal grounding flags.
  enable_fk_closure: bool = True
  enable_value_grounding: bool = True
  top_k_values: int = 8
