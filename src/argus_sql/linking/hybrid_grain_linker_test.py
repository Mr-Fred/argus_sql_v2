"""Unit tests for synthesized Grain-Aware Schema Linker (HybridGrainLinker)."""

import unittest

# Import contracts and linking components.
from argus_sql.contracts.types import ColumnSchema
from argus_sql.contracts.types import DatabaseSchema
from argus_sql.contracts.types import ForeignKeyEdge
from argus_sql.contracts.types import TableSchema
from argus_sql.contracts.types import ValueMatch
from argus_sql.linking.exceptions import LinkingError
from argus_sql.linking.hybrid_grain_linker import HybridGrainLinker
from argus_sql.linking.hybrid_grain_linker import classify_grain_role
from argus_sql.linking.types import GrainRole
from argus_sql.linking.types import SchemaLinkerPort


class HybridGrainLinkerTest(unittest.TestCase):
  """Comprehensive test suite for HybridGrainLinker and grain taxonomy."""

  def setUp(self) -> None:
    """Creates a multi-table relational schema with bridge and distractor tables."""
    super().setUp()
    # Schema invariant: establish 3-tier hierarchy plus distractor legacy table.
    self._schema = DatabaseSchema(
        db_id="california_schools",
        tables=(
            TableSchema(
                name="districts",
                columns=(
                    ColumnSchema("dist_id", "INTEGER", is_primary_key=True),
                    ColumnSchema("state", "TEXT"),
                    ColumnSchema("district_name", "TEXT"),
                ),
            ),
            TableSchema(
                name="schools",
                columns=(
                    ColumnSchema("cds_id", "INTEGER", is_primary_key=True),
                    ColumnSchema("dist_id", "INTEGER"),
                    ColumnSchema("school_name", "TEXT"),
                ),
            ),
            TableSchema(
                name="frpm",
                columns=(
                    ColumnSchema("frpm_id", "INTEGER", is_primary_key=True),
                    ColumnSchema("cds_id", "INTEGER"),
                    ColumnSchema("free_meals_count", "INTEGER"),
                    ColumnSchema("enrollment_count", "INTEGER"),
                ),
            ),
            TableSchema(
                name="frpm_legacy",
                columns=(
                    ColumnSchema("legacy_id", "INTEGER", is_primary_key=True),
                    ColumnSchema("old_notes", "TEXT"),
                ),
            ),
        ),
        foreign_keys=(
            # Join edge connecting child schools to parent districts.
            ForeignKeyEdge(
                source_table="schools",
                source_column="dist_id",
                target_table="districts",
                target_column="dist_id",
            ),
            # Join edge connecting child frpm to parent schools.
            ForeignKeyEdge(
                source_table="frpm",
                source_column="cds_id",
                target_table="schools",
                target_column="cds_id",
            ),
        ),
    )

  def test_protocol_conformance(self) -> None:
    """Verifies that HybridGrainLinker satisfies SchemaLinkerPort protocol."""
    linker = HybridGrainLinker()
    # Protocol invariant: runtime_checkable protocol conformance.
    self.assertTrue(isinstance(linker, SchemaLinkerPort))

  def test_classify_grain_role_taxonomy(self) -> None:
    """Verifies 4-tier functional column role taxonomy classification."""
    fks = self._schema.foreign_keys

    # Invariant 1: Primary keys are classified as GRAIN_KEY.
    pk_col = ColumnSchema("dist_id", "INTEGER", is_primary_key=True)
    self.assertEqual(
        classify_grain_role("districts", pk_col, fks),
        GrainRole.GRAIN_KEY,
    )

    # Invariant 2: Foreign keys are classified as GRAIN_BRIDGE.
    fk_col = ColumnSchema("dist_id", "INTEGER", is_primary_key=False)
    self.assertEqual(
        classify_grain_role("schools", fk_col, fks),
        GrainRole.GRAIN_BRIDGE,
    )

    # Invariant 3: Numeric attributes with metric keywords are MEASURE.
    measure_col = ColumnSchema("free_meals_count", "INTEGER", is_primary_key=False)
    self.assertEqual(
        classify_grain_role("frpm", measure_col, fks),
        GrainRole.MEASURE,
    )

    # Invariant 4: Textual or descriptive attributes are DIMENSION.
    dim_col = ColumnSchema("school_name", "TEXT", is_primary_key=False)
    self.assertEqual(
        classify_grain_role("schools", dim_col, fks),
        GrainRole.DIMENSION,
    )

  def test_zero_pruning_on_keys_and_bridges(self) -> None:
    """Verifies zero-pruning guarantee for GRAIN_KEY and GRAIN_BRIDGE columns."""
    linker = HybridGrainLinker()
    question = "What is the total free meals in California?"
    evidence = "frpm.free_meals_count, districts.state = 'California'"
    value_matches = (
        ValueMatch(
            table_name="districts",
            column_name="state",
            matched_value="California",
            query_span="California",
            similarity_score=1.0,
        ),
    )

    # Linking execution invariant.
    linked = linker.link_schema(
        schema=self._schema,
        question=question,
        evidence=evidence,
        value_matches=value_matches,
    )

    selected_map = dict(linked.selected_columns)

    # Invariant: districts must retain primary key dist_id.
    self.assertIn("dist_id", selected_map["districts"])

    # Invariant: intermediate bridge table schools must retain cds_id (PK) and dist_id (FK).
    self.assertIn("schools", selected_map)
    self.assertIn("cds_id", selected_map["schools"])
    self.assertIn("dist_id", selected_map["schools"])

    # Invariant: frpm must retain frpm_id (PK) and cds_id (FK).
    self.assertIn("frpm", selected_map)
    self.assertIn("frpm_id", selected_map["frpm"])
    self.assertIn("cds_id", selected_map["frpm"])

  def test_intermediate_bridge_recovery(self) -> None:
    """Verifies Steiner path recovery of intermediate bridge table schools."""
    linker = HybridGrainLinker()
    # Question mentions districts and frpm measures, but never mentions schools!
    question = "Calculate total free meals count for districts in California."
    evidence = "SUM(free_meals_count)"

    linked = linker.link_schema(
        schema=self._schema,
        question=question,
        evidence=evidence,
    )

    # Bridge retention invariant: schools must be recovered as intermediate join bridge.
    self.assertIn("schools", linked.selected_tables)
    self.assertIn("schools", linked.bridge_tables_added)

  def test_distractor_table_rejection(self) -> None:
    """Verifies unreferenced distractor tables are rejected to maintain precision."""
    linker = HybridGrainLinker()
    question = "List school names in districts of California."
    evidence = "districts.state = 'California'"

    linked = linker.link_schema(
        schema=self._schema,
        question=question,
        evidence=evidence,
    )

    # Distractor rejection invariant: frpm_legacy must NOT be included in selected tables.
    self.assertNotIn("frpm_legacy", linked.selected_tables)

  def test_single_table_query_does_not_expand_unjoined_siblings(self) -> None:
    """Verifies that single-table queries do not flood-fill expand unjoined sibling tables."""
    linker = HybridGrainLinker()
    # Question mentions only columns and attributes from districts.
    question = "List the district name and state for all districts."
    evidence = "districts.district_name, districts.state"

    linked = linker.link_schema(
        schema=self._schema,
        question=question,
        evidence=evidence,
    )

    # Precision invariant: single-table queries must not retain unjoined siblings.
    self.assertIn("districts", linked.selected_tables)
    self.assertNotIn("schools", linked.selected_tables)
    self.assertNotIn("frpm", linked.selected_tables)
    self.assertNotIn("frpm_legacy", linked.selected_tables)
    self.assertEqual(len(linked.bridge_tables_added), 0)

  def test_explicit_legacy_table_query_retained(self) -> None:
    """Verifies that legacy tables are retained when explicitly named in query."""
    linker = HybridGrainLinker()
    # Explicit query naming the legacy table.
    question = "Show all old notes from the frpm_legacy table."
    evidence = "frpm_legacy.old_notes"

    linked = linker.link_schema(
        schema=self._schema,
        question=question,
        evidence=evidence,
    )

    # Precision invariant: explicitly queried legacy tables must not be suppressed.
    self.assertIn("frpm_legacy", linked.selected_tables)
    self.assertIn("old_notes", linked.selected_columns[0][1])

  def test_empty_schema_raises_error(self) -> None:
    """Verifies that an empty schema raises LinkingError."""
    linker = HybridGrainLinker()
    empty_schema = DatabaseSchema(db_id="empty", tables=(), foreign_keys=())
    # Error handling invariant: empty schema triggers domain exception.
    with self.assertRaises(LinkingError):
      linker.link_schema(empty_schema, "test query")

  def test_compound_tokens_and_wide_table_zero_pruning_on_keys(self) -> None:
    """Verifies compound table matching and key retention on >50-col tables."""
    wide_cols = [ColumnSchema("station_id", "INTEGER", is_primary_key=True)]
    wide_cols.append(ColumnSchema("country_id", "INTEGER"))
    wide_cols.append(ColumnSchema("total_consumption", "REAL"))
    wide_cols.extend(ColumnSchema(f"metric_{i}", "INTEGER") for i in range(60))
    wide_schema = DatabaseSchema(
        db_id="energy",
        tables=(
            TableSchema(name="gasstations", columns=tuple(wide_cols)),
            TableSchema(
                name="countries",
                columns=(
                    ColumnSchema("country_id", "INTEGER", is_primary_key=True),
                    ColumnSchema("country_name", "TEXT"),
                ),
            ),
        ),
        foreign_keys=(
            ForeignKeyEdge("gasstations", "country_id", "countries", "country_id"),
        ),
    )
    linker = HybridGrainLinker()
    linked = linker.link_schema(
        wide_schema,
        "What is the total consumption of gas stations per country?",
    )
    self.assertIn("gasstations", linked.selected_tables)
    self.assertIn("countries", linked.selected_tables)
    cols_map = dict(linked.selected_columns)
    self.assertIn("station_id", cols_map["gasstations"])
    self.assertIn("country_id", cols_map["gasstations"])
    self.assertIn("total_consumption", cols_map["gasstations"])


if __name__ == "__main__":
  # Runner invariant: execute unit test suite directly.
  unittest.main()
