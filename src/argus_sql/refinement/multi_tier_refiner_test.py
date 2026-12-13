"""Unit tests for MultiTierRefinementEngine and refinement port."""

import unittest

# Import contracts and refinement components.
from argus_sql.contracts.types import ExecutionOutcome
from argus_sql.contracts.types import LinkedSchemaContext
from argus_sql.contracts.types import SQLCandidate
from argus_sql.contracts.types import ValueMatch
from argus_sql.refinement.multi_tier_refiner import MultiTierRefinementEngine
from argus_sql.refinement.multi_tier_refiner import apply_tier1_algebraic_repairs
from argus_sql.refinement.multi_tier_refiner import apply_tier2_profile_relaxations
from argus_sql.refinement.multi_tier_refiner import apply_tier3_grain_fanout_repairs
from argus_sql.refinement.multi_tier_refiner import apply_tier4_syntax_recovery
from argus_sql.refinement.types import RefinementEnginePort
from argus_sql.refinement.types import RepairTier


class MultiTierRefinerTest(unittest.TestCase):
  """Comprehensive test suite for MultiTierRefinementEngine."""

  def setUp(self) -> None:
    """Creates mock schema context and value matches fixtures."""
    super().setUp()
    # Grounded value matches representing database cell entries.
    self._value_matches = (
        ValueMatch(
            table_name="districts",
            column_name="state",
            matched_value="California",
            query_span="California",
            similarity_score=1.0,
        ),
        ValueMatch(
            table_name="districts",
            column_name="state",
            matched_value="New York",
            query_span="New York",
            similarity_score=1.0,
        ),
    )
    # Linked schema context fixture invariant.
    self._context = LinkedSchemaContext(
        db_id="schools",
        selected_tables=("districts", "schools", "frpm"),
        selected_columns=(
            ("districts", ("dist_id", "state")),
            ("schools", ("cds_id", "dist_id")),
            ("frpm", ("frpm_id", "cds_id", "free_meals", "enrollment")),
        ),
        fk_closure_edges=(),
        bridge_tables_added=(),
        value_matches=self._value_matches,
        ddl_prompt="CREATE TABLE districts (...);",
    )

  def test_protocol_conformance(self) -> None:
    """Verifies that MultiTierRefinementEngine satisfies RefinementEnginePort."""
    refiner = MultiTierRefinementEngine()
    # Protocol invariant: runtime_checkable protocol confirmation.
    self.assertTrue(isinstance(refiner, RefinementEnginePort))

  def test_tier1_algebraic_repairs(self) -> None:
    """Verifies Tier 1 integer division and NULL extrema repairs."""
    # Test 1: Integer division promotion.
    div_sql = "SELECT SUM(free_meals) / SUM(enrollment) FROM frpm"
    rep_div = apply_tier1_algebraic_repairs(div_sql)
    self.assertIn("CAST(SUM(free_meals) AS REAL)", rep_div)
    self.assertIn("NULLIF(SUM(enrollment), 0)", rep_div)

    # Test 2: Ascending NULL extrema guard injection with WHERE clause.
    order_sql = "SELECT school_name FROM schools WHERE dist_id = 10 ORDER BY rank ASC LIMIT 1"
    rep_order = apply_tier1_algebraic_repairs(order_sql)
    self.assertIn("rank IS NOT NULL", rep_order)
    self.assertIn("WHERE dist_id = 10 AND rank IS NOT NULL", rep_order)

    # Test 3: Ascending NULL extrema guard injection without existing WHERE.
    order_no_where = "SELECT school_name FROM schools ORDER BY rank ASC LIMIT 1"
    rep_no_where = apply_tier1_algebraic_repairs(order_no_where)
    self.assertIn("WHERE rank IS NOT NULL", rep_no_where)

    # Test 4: Temporal date comparison wrapping.
    date_sql = "SELECT * FROM orders WHERE order_date = '2023-01-15'"
    rep_date = apply_tier1_algebraic_repairs(date_sql)
    self.assertIn("DATE(order_date) = '2023-01-15'", rep_date)

  def test_tier2_profile_relaxations(self) -> None:
    """Verifies Tier 2 literal casing, prefix, and acronym relaxation."""
    # Test 1: Prefix abbreviation ('Calif' -> 'California').
    prefix_sql = "SELECT dist_id FROM districts WHERE state = 'Calif'"
    rep_prefix = apply_tier2_profile_relaxations(prefix_sql, self._context)
    self.assertIn("'California'", rep_prefix)

    # Test 2: Acronym relaxation ('NY' -> 'New York').
    acronym_sql = "SELECT dist_id FROM districts WHERE state = 'NY'"
    rep_acronym = apply_tier2_profile_relaxations(acronym_sql, self._context)
    self.assertIn("'New York'", rep_acronym)

  def test_tier3_grain_fanout_repairs(self) -> None:
    """Verifies Tier 3 DISTINCT injection on multi-table joins."""
    fanout_sql = "SELECT schools.school_name FROM schools JOIN districts ON schools.dist_id = districts.dist_id"
    rep_fanout = apply_tier3_grain_fanout_repairs(fanout_sql)
    self.assertTrue(rep_fanout.startswith("SELECT DISTINCT"))

  def test_tier4_syntax_recovery(self) -> None:
    """Verifies Tier 4 grammatical syntax error recovery."""
    # Test 1: Unclosed parenthesis.
    unclosed_sql = "SELECT COUNT(dist_id FROM districts"
    rep_unclosed = apply_tier4_syntax_recovery(unclosed_sql)
    self.assertEqual(rep_unclosed, "SELECT COUNT(dist_id FROM districts)")

    # Test 2: Trailing comma before FROM.
    trailing_comma_sql = "SELECT dist_id, state, FROM districts"
    rep_trailing = apply_tier4_syntax_recovery(trailing_comma_sql)
    self.assertNotIn(", FROM", rep_trailing)
    self.assertIn("state FROM", rep_trailing)

    # Test 3: Misspelled keywords.
    typo_sql = "SELECTT dist_id FROM districts WHEREE dist_id = 1"
    rep_typo = apply_tier4_syntax_recovery(typo_sql)
    self.assertIn("SELECT dist_id", rep_typo)
    self.assertIn("WHERE dist_id", rep_typo)

    # Test 4: Parenthesis inside string literals masked to avoid false correction.
    string_paren_sql = "SELECT name FROM users WHERE notes = 'hello (world'"
    rep_string_paren = apply_tier4_syntax_recovery(string_paren_sql)
    self.assertEqual(rep_string_paren, string_paren_sql)

    # Test 5: Real unclosed paren balanced when string literal also contains parens.
    mixed_sql = "SELECT COUNT(id FROM users WHERE notes = 'hello (world)'"
    rep_mixed = apply_tier4_syntax_recovery(mixed_sql)
    self.assertEqual(
        rep_mixed,
        "SELECT COUNT(id FROM users WHERE notes = 'hello (world)')",
    )

  def test_tier1_null_extrema_repair_with_group_by(self) -> None:
    """Verifies proper WHERE clause placement before GROUP BY in NULL extrema repair."""
    # Scenario A: Query with GROUP BY and no prior WHERE.
    # Proper SQL syntax requires WHERE to be placed BEFORE GROUP BY.
    sql_no_where = (
        "SELECT cat, MIN(rank) FROM t GROUP BY cat ORDER BY rank ASC LIMIT 1"
    )
    rep_no_where = apply_tier1_algebraic_repairs(sql_no_where)
    self.assertEqual(
        rep_no_where,
        "SELECT cat, MIN(rank) FROM t WHERE rank IS NOT NULL GROUP BY cat ORDER BY rank ASC LIMIT 1",
    )

    # Scenario B: Query with existing WHERE and GROUP BY.
    # Proper SQL syntax requires AND <col> IS NOT NULL before GROUP BY.
    sql_with_where = (
        "SELECT cat, MIN(rank) FROM t WHERE cat = 'A' GROUP BY cat ORDER BY rank"
        " ASC LIMIT 1"
    )
    rep_with_where = apply_tier1_algebraic_repairs(sql_with_where)
    self.assertEqual(
        rep_with_where,
        "SELECT cat, MIN(rank) FROM t WHERE cat = 'A' AND rank IS NOT NULL"
        " GROUP BY cat ORDER BY rank ASC LIMIT 1",
    )

  def test_tier1_implicit_asc_extrema_repair(self) -> None:
    """Verifies that implicit ascending ORDER BY col LIMIT 1 is repaired while DESC is not."""
    # Scenario A: Implicit ASC (ORDER BY col LIMIT 1) should be guarded with IS NOT NULL.
    implicit_asc = "SELECT school_name FROM schools ORDER BY rank LIMIT 1"
    rep_implicit = apply_tier1_algebraic_repairs(implicit_asc)
    self.assertEqual(
        rep_implicit,
        "SELECT school_name FROM schools WHERE rank IS NOT NULL ORDER BY rank"
        " LIMIT 1",
    )

    # Scenario B: Explicit DESC (ORDER BY col DESC LIMIT 1) must NOT be modified.
    explicit_desc = "SELECT school_name FROM schools ORDER BY rank DESC LIMIT 1"
    rep_desc = apply_tier1_algebraic_repairs(explicit_desc)
    self.assertEqual(rep_desc, explicit_desc)

  def test_multi_tier_refinement_integration(self) -> None:
    """Verifies end-to-end execution of MultiTierRefinementEngine."""
    refiner = MultiTierRefinementEngine()
    flawed_sql = "SELECT SUM(free_meals) / SUM(enrollment) FROM frpm WHERE state = 'Calif'"
    cand = SQLCandidate(sql=flawed_sql, strategy="test_strategy")
    outcome = ExecutionOutcome(succeeded=True, row_count=0)

    # Execution invariant: run refinement pass with telemetry.
    result = refiner.repair_with_telemetry(
        candidate=cand,
        outcome=outcome,
        linked_context=self._context,
        question="What is the meal ratio in California?",
    )

    # Invariant: both Tier 1 division and Tier 2 literal were repaired!
    self.assertTrue(result.was_modified)
    self.assertIn("CAST(SUM(free_meals) AS REAL)", result.candidate.sql)
    self.assertIn("'California'", result.candidate.sql)
    self.assertIn("repaired", result.candidate.strategy)

  def test_bird_quoted_slashes_window_order_and_nonempty_guards(self) -> None:
    """Verifies quoted identifiers, date literals, OVER ORDER BY, and COUNT(*) stay intact."""
    # Quoted slash identifier + string date literal must never be mangled.
    quoted_sql = (
        "SELECT `Charter School (Y/N)`, '2014/01/01' FROM schools "
        "WHERE open_date = '2014/01/01'"
    )
    self.assertEqual(apply_tier1_algebraic_repairs(quoted_sql), quoted_sql)

    # Window ORDER BY inside OVER (...) must not inject outer IS NOT NULL.
    win_sql = "SELECT school_name, RANK() OVER (ORDER BY score ASC) FROM schools LIMIT 5"
    self.assertEqual(apply_tier1_algebraic_repairs(win_sql), win_sql)

    # Aggregate COUNT(*) over JOIN must never have DISTINCT injected.
    agg_join_sql = (
        "SELECT COUNT(*) FROM schools JOIN districts "
        "ON schools.dist_id = districts.dist_id"
    )
    self.assertEqual(apply_tier3_grain_fanout_repairs(agg_join_sql), agg_join_sql)

    # Tier 2 literal relaxation must NOT rewrite non-empty working outcomes.
    refiner = MultiTierRefinementEngine()
    working_sql = "SELECT dist_id FROM districts WHERE state = 'Calif'"
    non_empty_out = ExecutionOutcome(
        succeeded=True, row_count=1, rows=((10,),), column_names=("dist_id",)
    )
    res = refiner.repair_with_telemetry(
        SQLCandidate(sql=working_sql, strategy="test"),
        non_empty_out,
        self._context,
        "List districts in Calif",
    )
    self.assertFalse(res.was_modified)
    self.assertEqual(res.candidate.sql, working_sql)


if __name__ == "__main__":
  # Runner invariant: execute unit test suite directly.
  unittest.main()
