"""Unit tests for enterprise metadata catalog and domain profiler."""

import pathlib
import sqlite3
import tempfile
import unittest

# Import domain contracts and catalog components.
from argus_sql.contracts.types import ColumnSchema
from argus_sql.contracts.types import DatabaseSchema
from argus_sql.contracts.types import ForeignKeyEdge
from argus_sql.contracts.types import TableSchema
from argus_sql.metadata.catalog_manager import EnterpriseCatalogManager
from argus_sql.metadata.catalog_manager import _extract_trigrams
from argus_sql.metadata.catalog_manager import _jaccard_similarity
from argus_sql.metadata.domain_profiler import DomainProfiler
from argus_sql.metadata.exceptions import CatalogNotFoundError
from argus_sql.metadata.exceptions import CellIndexError
from argus_sql.metadata.exceptions import ProfileNotFoundError
from argus_sql.metadata.types import ColumnProfile
from argus_sql.metadata.types import MetadataCatalogPort


class CatalogManagerTest(unittest.TestCase):
  """Comprehensive test suite for DomainProfiler and EnterpriseCatalogManager."""

  def setUp(self) -> None:
    """Creates a temporary SQLite database and schema fixtures."""
    super().setUp()
    # Test invariant: isolate test artifacts in temporary directory.
    self._temp_dir = tempfile.TemporaryDirectory()
    self._root = pathlib.Path(self._temp_dir.name)
    self._db_path = self._root / "test_catalog.sqlite"

    # Schema invariant: establish retail test schema with customer and orders tables.
    conn = sqlite3.connect(self._db_path)
    try:
      # Create physical tables in SQLite.
      conn.execute(
          "CREATE TABLE customers (cust_id INTEGER PRIMARY KEY, state TEXT,"
          " city TEXT)"
      )
      conn.execute(
          "CREATE TABLE orders (order_id INTEGER PRIMARY KEY, cust_id INTEGER,"
          " order_amount REAL, order_date TEXT)"
      )
      # Seed customers table with representative city and state strings.
      conn.executemany(
          "INSERT INTO customers VALUES (?, ?, ?)",
          [
              (1, "California", "San Francisco"),
              (2, "California", "Los Angeles"),
              (3, "New York", "Albany"),
              (4, "Nevada", "Las Vegas"),
          ],
      )
      # Seed orders table with numeric amounts and temporal ISO dates.
      conn.executemany(
          "INSERT INTO orders VALUES (?, ?, ?, ?)",
          [
              (101, 1, 150.50, "2023-01-15"),
              (102, 1, 200.00, "2023-02-20"),
              (103, 3, 50.25, "2023-03-10"),
              (104, 4, 300.00, "2023-04-05"),
          ],
      )
      # Commit transaction to disk.
      conn.commit()
    finally:
      # Resource invariant: close SQLite setup connection.
      conn.close()

    # Declare matching immutable DatabaseSchema contract.
    self._schema = DatabaseSchema(
        db_id="retail_store",
        tables=(
            TableSchema(
                name="customers",
                columns=(
                    ColumnSchema("cust_id", "INTEGER", is_primary_key=True),
                    ColumnSchema("state", "TEXT"),
                    ColumnSchema("city", "TEXT"),
                ),
            ),
            TableSchema(
                name="orders",
                columns=(
                    ColumnSchema("order_id", "INTEGER", is_primary_key=True),
                    ColumnSchema("cust_id", "INTEGER"),
                    ColumnSchema("order_amount", "REAL"),
                    ColumnSchema("order_date", "TEXT"),
                ),
            ),
        ),
        foreign_keys=(
            ForeignKeyEdge(
                source_table="orders",
                source_column="cust_id",
                target_table="customers",
                target_column="cust_id",
            ),
        ),
    )

  def tearDown(self) -> None:
    """Cleans up temporary directory."""
    # Resource invariant: clean up temporary disk resources.
    self._temp_dir.cleanup()
    super().tearDown()

  def test_trigram_utilities(self) -> None:
    """Verifies trigram extraction and Jaccard similarity metrics."""
    # Test invariant: sub-word character shingling for conversational fuzzy matching.
    tri1 = _extract_trigrams("calif")
    tri2 = _extract_trigrams("california")
    sim = _jaccard_similarity(tri1, tri2)
    # Verification invariant: partial token overlap exceeds similarity threshold.
    self.assertGreater(sim, 0.25)

    # Invariant: empty inputs yield zero similarity.
    self.assertEqual(_jaccard_similarity(frozenset(), tri1), 0.0)
    self.assertEqual(_jaccard_similarity(tri1, frozenset()), 0.0)

    # Invariant: boundary padding on short strings preserves prefix and suffix shingles.
    short_tri = _extract_trigrams("a")
    self.assertEqual(short_tri, frozenset({"  a", " a ", "a  "}))

  def test_domain_profiler_bounds_and_samples(self) -> None:
    """Verifies that DomainProfiler computes MIN..MAX and gathers samples."""
    # Profiler invariant: compute physical extrema and samples.
    profiler = DomainProfiler(max_distinct_samples=3)
    hydrated_schema, profile_map = profiler.profile_database(
        db_path=self._db_path,
        schema=self._schema,
    )

    # Contract invariant: check database ID preservation.
    self.assertEqual(hydrated_schema.db_id, "retail_store")
    self.assertIn(("orders", "order_amount"), profile_map)
    amt_prof = profile_map[("orders", "order_amount")]

    # Value invariant: numeric column extrema accurately computed.
    self.assertEqual(amt_prof.min_value, "50.25")
    self.assertEqual(amt_prof.max_value, "300.0")
    self.assertTrue(amt_prof.is_bounded)
    self.assertGreater(len(amt_prof.sample_values), 0)

    # Temporal invariant: ISO date bounds correctly extracted.
    date_prof = profile_map[("orders", "order_date")]
    self.assertEqual(date_prof.min_value, "2023-01-15")
    self.assertEqual(date_prof.max_value, "2023-04-05")
    self.assertTrue(date_prof.is_bounded)

    # Schema invariant: column value_range updated on hydrated schema contract.
    orders_table = next(t for t in hydrated_schema.tables if t.name == "orders")
    amt_col = next(c for c in orders_table.columns if c.name == "order_amount")
    self.assertEqual(amt_col.value_range, ("50.25", "300.0"))

  def test_domain_profiler_csv_descriptions(self) -> None:
    """Verifies grounding semantic descriptions from CSV files."""
    # Setup invariant: create mock BIRD database_description CSV.
    desc_dir = self._root / "database_description"
    desc_dir.mkdir(parents=True, exist_ok=True)
    csv_file = desc_dir / "customers.csv"
    csv_file.write_text(
        "original_table_name,original_column_name,column_description,value_description\n"
        "customers,state,Two-letter or full customer state,CA / NY / NV\n"
        "customers,city,Customer primary residence city,\n",
        encoding="utf-8",
    )

    # Execution invariant: run profiler with description directory.
    profiler = DomainProfiler()
    hydrated_schema, profile_map = profiler.profile_database(
        db_path=self._db_path,
        schema=self._schema,
        description_dir=desc_dir,
    )

    # Grounding invariant: verify description and codebook merged.
    state_prof = profile_map[("customers", "state")]
    self.assertIn("Two-letter or full customer state", state_prof.description)
    self.assertIn("CA / NY / NV", state_prof.description)

  def test_enterprise_catalog_manager_protocol(self) -> None:
    """Verifies EnterpriseCatalogManager implements MetadataCatalogPort."""
    manager = EnterpriseCatalogManager()
    # Protocol invariant: runtime_checkable protocol confirmation.
    self.assertTrue(isinstance(manager, MetadataCatalogPort))

    # Hydration invariant: profile and index SQLite database end-to-end.
    manager.hydrate_from_sqlite(
        db_id="retail_store",
        db_path=self._db_path,
        base_schema=self._schema,
    )

    # Lookup invariant: retrieve registered schema.
    schema = manager.get_database_schema("retail_store")
    self.assertEqual(schema.db_id, "retail_store")

    # Profile invariant: retrieve profiled column statistics.
    amt_prof = manager.get_column_profile("retail_store", "orders", "order_amount")
    self.assertEqual(amt_prof.min_value, "50.25")

    # Retrieval invariant: spoken abbreviation "Calif" resolves to "California".
    matches = manager.find_cell_matches("retail_store", ["Calif", "Angeles"])
    matched_values = {m.matched_value for m in matches}
    self.assertIn("California", matched_values)
    self.assertIn("Los Angeles", matched_values)

    # Exact matching invariant: exact query literal grounding.
    exact_matches = manager.find_cell_matches("retail_store", ["New York"])
    self.assertTrue(any(m.matched_value == "New York" for m in exact_matches))

    # Introspection invariant: check registration and cell index status.
    self.assertTrue(manager.is_database_registered("retail_store"))
    self.assertTrue(manager.is_cell_index_built("retail_store"))
    self.assertFalse(manager.is_database_registered("non_existent"))
    self.assertFalse(manager.is_cell_index_built("non_existent"))

  def test_catalog_manager_errors(self) -> None:
    """Verifies domain exception handling for missing catalog entries."""
    manager = EnterpriseCatalogManager()
    # Error handling invariant: raise CatalogNotFoundError on unregistered db_id.
    with self.assertRaises(CatalogNotFoundError):
      manager.get_database_schema("unknown_db")

    # Error handling invariant: raise ProfileNotFoundError on unknown column.
    manager.register_database("empty_db", self._schema)
    with self.assertRaises(ProfileNotFoundError):
      manager.get_column_profile("empty_db", "customers", "nonexistent")

  def test_context_cache_manifest(self) -> None:
    """Verifies creation of ContextCacheManifest with TTL clamping."""
    manager = EnterpriseCatalogManager()
    manager.register_database("retail_store", self._schema)

    # TTL clamping invariant: test clamping to 1800s minimum bound.
    manifest = manager.build_context_cache_manifest(
        db_id="retail_store",
        ttl_seconds=300,
    )
    self.assertEqual(manifest.ttl_seconds, 1800)
    self.assertEqual(manifest.display_name, "argus-cache-retail_store")
    self.assertIn("CREATE TABLE customers", manifest.ddl_text)

    # TTL clamping invariant: test clamping to 3600s maximum bound.
    manifest_max = manager.build_context_cache_manifest(
        db_id="retail_store",
        ttl_seconds=7200,
    )
    self.assertEqual(manifest_max.ttl_seconds, 3600)

  def test_batched_profiler_preserves_valid_id_substring_cols_and_intent_match(
      self,
  ) -> None:
    """Verifies tokenized surrogate checks and IntentFrame cell retrieval."""
    from argus_sql.contracts.types import IntentFrame, QueryDifficulty

    # Add a column named `paid_amount` containing substring `id` (`pa-id`).
    conn = sqlite3.connect(self._db_path)
    try:
      conn.execute(
          "CREATE TABLE invoices (inv_id INTEGER PRIMARY KEY, paid_amount REAL)"
      )
      conn.executemany(
          "INSERT INTO invoices VALUES (?, ?)", [(1, 10.5), (2, 99.5)]
      )
      conn.commit()
    finally:
      conn.close()

    ext_schema = DatabaseSchema(
        db_id="retail_store",
        tables=(
            *self._schema.tables,
            TableSchema(
                name="invoices",
                columns=(
                    ColumnSchema("inv_id", "INTEGER", is_primary_key=True),
                    ColumnSchema("paid_amount", "REAL"),
                ),
            ),
        ),
        foreign_keys=self._schema.foreign_keys,
    )
    manager = EnterpriseCatalogManager()
    manager.hydrate_from_sqlite("retail_store", self._db_path, ext_schema)
    paid_prof = manager.get_column_profile("retail_store", "invoices", "paid_amount")
    self.assertEqual(paid_prof.min_value, "10.5")
    self.assertEqual(paid_prof.max_value, "99.5")

    # Multi-word IntentFrame retrieval resolves 'Los Angeles' without prose noise.
    intent = IntentFrame(
        raw_question="Show customers in Los Angeles",
        canonical_question="Show customers in Los Angeles",
        disfluencies_removed=0,
        entities=("Los Angeles",),
        requires_floating_division=False,
        requires_extrema_order=False,
        expected_projection_arity=1,
        complexity=QueryDifficulty.SIMPLE,
    )
    matches = manager.find_cell_matches_for_intent("retail_store", intent)
    self.assertTrue(any(m.matched_value == "Los Angeles" for m in matches))


if __name__ == "__main__":
  # Runner invariant: execute unit test suite directly.
  unittest.main()
