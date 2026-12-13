"""Unit tests for HierarchicalHybridArbiter and query judging port."""

import unittest

# Import contracts and verification components.
from argus_sql.contracts.types import ExecutionOutcome
from argus_sql.contracts.types import LinkedSchemaContext
from argus_sql.contracts.types import SQLCandidate
from argus_sql.contracts.types import VerifiedCandidate
from argus_sql.verification.exceptions import VerificationError
from argus_sql.verification.hybrid_arbiter import HierarchicalHybridArbiter
from argus_sql.verification.hybrid_arbiter import _audit_grain_compatibility
from argus_sql.verification.types import QueryJudgePort
from argus_sql.verification.types import VerifierConfig


class HybridArbiterTest(unittest.TestCase):
  """Comprehensive test suite for HierarchicalHybridArbiter."""

  def setUp(self) -> None:
    """Creates mock schema context and execution fixtures."""
    super().setUp()
    # Schema context fixture invariant: represents grounded retail schema.
    self._context = LinkedSchemaContext(
        db_id="retail_store",
        selected_tables=("customers", "orders"),
        selected_columns=(
            ("customers", ("cust_id", "state", "city")),
            ("orders", ("order_id", "cust_id", "order_amount", "order_date")),
        ),
        fk_closure_edges=(),
        bridge_tables_added=(),
        value_matches=(),
        ddl_prompt="CREATE TABLE customers (...); CREATE TABLE orders (...);",
    )

  def test_protocol_conformance(self) -> None:
    """Verifies that HierarchicalHybridArbiter satisfies QueryJudgePort protocol."""
    arbiter = HierarchicalHybridArbiter()
    # Protocol invariant: runtime_checkable protocol conformance.
    self.assertTrue(isinstance(arbiter, QueryJudgePort))

  def test_unanimous_fast_path(self) -> None:
    """Verifies fast-path selection when all candidates produce identical results."""
    arbiter = HierarchicalHybridArbiter()
    sql = "SELECT cust_id, state FROM customers WHERE state = 'California'"
    outcome = ExecutionOutcome(
        succeeded=True,
        row_count=2,
        column_names=("cust_id", "state"),
        rows=((1, "California"), (2, "California")),
        result_signature="sig_clean_123",
    )

    candidates = (
        SQLCandidate(sql=sql, strategy="formula_defensive"),
        SQLCandidate(sql=sql, strategy="decomposed_cot"),
    )
    outcomes = (outcome, outcome)

    # Arbitration execution invariant.
    winner = arbiter.select_best_candidate(
        candidates=candidates,
        outcomes=outcomes,
        linked_context=self._context,
        question="Find customer IDs in California.",
    )

    # Invariant: winner must be selected with high consensus weight.
    self.assertEqual(winner.candidate.sql, sql)
    self.assertGreaterEqual(winner.consensus_weight, 0.80)
    self.assertTrue(winner.outcome.succeeded)

  def test_majority_voting_trap_evasion(self) -> None:
    """Verifies that arbiter evades correlated 3-of-5 majority flaw traps."""
    arbiter = HierarchicalHybridArbiter()

    # Clean candidate with proper floating point cast.
    clean_sql = "SELECT CAST(SUM(free_meals) AS REAL) / NULLIF(SUM(enrollment), 0) FROM frpm"
    clean_outcome = ExecutionOutcome(
        succeeded=True,
        row_count=1,
        column_names=("ratio",),
        rows=((0.40,),),
        result_signature="sig_clean_ratio_040",
    )

    # Flawed candidate committing integer division truncation (evaluates to integer 0).
    flawed_sql = "SELECT SUM(free_meals) / SUM(enrollment) FROM frpm"
    flawed_outcome = ExecutionOutcome(
        succeeded=True,
        row_count=1,
        column_names=("ratio",),
        rows=((0,),),
        result_signature="sig_flawed_zero_000",
    )

    # Candidate pool: 2 clean candidates vs 3 flawed candidates (60% flawed majority cluster!).
    candidates = (
        SQLCandidate(sql=clean_sql, strategy="strat_clean_1"),
        SQLCandidate(sql=clean_sql, strategy="strat_clean_2"),
        SQLCandidate(sql=flawed_sql, strategy="strat_flawed_1"),
        SQLCandidate(sql=flawed_sql, strategy="strat_flawed_2"),
        SQLCandidate(sql=flawed_sql, strategy="strat_flawed_3"),
    )
    outcomes = (
        clean_outcome,
        clean_outcome,
        flawed_outcome,
        flawed_outcome,
        flawed_outcome,
    )

    # Arbitration invariant: arbiter must NOT naively vote with the 60% majority.
    winner = arbiter.select_best_candidate(
        candidates=candidates,
        outcomes=outcomes,
        linked_context=self._context,
        question="What is the ratio of free meals to total enrollment?",
    )

    # Verification invariant: clean candidate must defeat the majority flaw cluster!
    self.assertEqual(winner.candidate.sql, clean_sql)
    self.assertEqual(winner.outcome.result_signature, "sig_clean_ratio_040")

  def test_grain_fanout_penalty(self) -> None:
    """Verifies that Cartesian join fanout is penalized in grain compatibility."""
    outcome = ExecutionOutcome(
        succeeded=True,
        row_count=5,
        column_names=("total",),
        rows=((500,),),
        result_signature="sig_fanout_500",
    )

    # Query with JOIN and SUM without GROUP BY or DISTINCT (fanout trap).
    fanout_sql = "SELECT SUM(orders.order_amount) FROM customers JOIN orders ON customers.cust_id = orders.cust_id"
    grain_score = _audit_grain_compatibility(fanout_sql, outcome, self._context)
    self.assertLess(grain_score, 0.70)

    # Clean query with DISTINCT or proper grouping.
    clean_sql = "SELECT customers.cust_id, SUM(orders.order_amount) FROM customers JOIN orders ON customers.cust_id = orders.cust_id GROUP BY customers.cust_id"
    clean_score = _audit_grain_compatibility(clean_sql, outcome, self._context)
    self.assertGreater(clean_score, 0.80)

  def test_grain_audit_penalizes_non_key_grouping_with_join_id(self) -> None:
    """Verifies that non-key grouping penalty fires even when 'id' appears in JOIN ON."""
    outcome = ExecutionOutcome(
        succeeded=True,
        row_count=3,
        column_names=("state", "total"),
        rows=(("CA", 300), ("NY", 200)),
        result_signature="sig_non_key_grouping",
    )

    # Query joins on customers.cust_id = orders.cust_id (contains 'id'),
    # but groups strictly by dimensional non-key 'customers.state'.
    non_key_group_sql = (
        "SELECT customers.state, SUM(orders.order_amount) FROM customers "
        "JOIN orders ON customers.cust_id = orders.cust_id "
        "GROUP BY customers.state"
    )
    score_non_key = _audit_grain_compatibility(
        non_key_group_sql, outcome, self._context
    )

    # Invariant: non-key grouping must receive the 0.15 penalty (1.0 - 0.15 = 0.85).
    self.assertAlmostEqual(score_non_key, 0.85, places=2)

    # In contrast, grouping by entity primary key 'customers.cust_id' retains full 1.0 score.
    key_group_sql = (
        "SELECT customers.cust_id, SUM(orders.order_amount) FROM customers "
        "JOIN orders ON customers.cust_id = orders.cust_id "
        "GROUP BY customers.cust_id"
    )
    score_key = _audit_grain_compatibility(key_group_sql, outcome, self._context)
    self.assertAlmostEqual(score_key, 1.0, places=2)

  def test_gated_diversity_bonus_prevents_majority_tyranny_trap(self) -> None:
    """Verifies that a flawed majority cluster cannot defeat a single clean candidate via diversity bonus."""
    arbiter = HierarchicalHybridArbiter()

    # Single clean candidate with 1 strategy.
    clean_sql = (
        "SELECT CAST(SUM(free_meals) AS REAL) / NULLIF(SUM(enrollment), 0) FROM"
        " frpm"
    )
    clean_outcome = ExecutionOutcome(
        succeeded=True,
        row_count=1,
        column_names=("ratio",),
        rows=((0.40,),),
        result_signature="sig_clean_ratio_040",
    )

    # Flawed candidate cluster committing integer division truncation (evaluates to integer 0)
    # with 3 distinct strategies.
    flawed_sql = "SELECT SUM(free_meals) / SUM(enrollment) FROM frpm"
    flawed_outcome = ExecutionOutcome(
        succeeded=True,
        row_count=1,
        column_names=("ratio",),
        rows=((0,),),
        result_signature="sig_flawed_zero_000",
    )

    # 1 clean candidate vs 3 flawed candidates.
    candidates = (
        SQLCandidate(sql=clean_sql, strategy="lone_clean_strategy"),
        SQLCandidate(sql=flawed_sql, strategy="flawed_strat_1"),
        SQLCandidate(sql=flawed_sql, strategy="flawed_strat_2"),
        SQLCandidate(sql=flawed_sql, strategy="flawed_strat_3"),
    )
    outcomes = (
        clean_outcome,
        flawed_outcome,
        flawed_outcome,
        flawed_outcome,
    )

    winner = arbiter.select_best_candidate(
        candidates=candidates,
        outcomes=outcomes,
        linked_context=self._context,
        question="What is the ratio of free meals to total enrollment?",
    )

    # Clean candidate must triumph over the 3-strategy flawed majority cluster!
    self.assertEqual(winner.candidate.sql, clean_sql)
    self.assertEqual(winner.outcome.result_signature, "sig_clean_ratio_040")

  def test_pool_size_mismatch_raises_error(self) -> None:
    """Verifies domain error when candidates and outcomes counts differ."""
    arbiter = HierarchicalHybridArbiter()
    cand = SQLCandidate(sql="SELECT 1", strategy="test")
    # Error handling invariant: size mismatch raises VerificationError.
    with self.assertRaises(VerificationError):
      arbiter.select_best_candidate(
          candidates=(cand,),
          outcomes=(),
          linked_context=self._context,
          question="test",
      )

  def test_count_join_allowed_and_llm_dispute_accounts_tokens(self) -> None:
    """Verifies COUNT(*) joins avoid fanout penalty and judge tokens are tracked."""
    from argus_sql.adapters.types import BatchLLMPort, LLMCompletionRequest, LLMCompletionResponse

    class _MockJudgeLLM(BatchLLMPort):
      """Mock judge returning Candidate 2."""

      def batch_complete(
          self, requests: list[LLMCompletionRequest] | tuple[LLMCompletionRequest, ...]
      ) -> tuple[LLMCompletionResponse, ...]:
        """Selects Candidate 2 deterministically.

        Args:
          requests: Sequence of preview arbitration completion requests.

        Returns:
          Tuple of mock LLM responses choosing Candidate 2.
        """
        return tuple(
            LLMCompletionResponse(
                request_id=r.request_id,
                sql_text="SELECT customers.cust_id FROM customers",
                raw_text="Candidate 2\n```sql\nSELECT customers.cust_id FROM customers\n```",
                prompt_tokens=120,
                completion_tokens=15,
            )
            for r in requests
        )

    count_sql = "SELECT COUNT(*) FROM customers JOIN orders ON customers.cust_id = orders.cust_id"
    out_cnt = ExecutionOutcome(
        succeeded=True, row_count=1, column_names=("cnt",), rows=((4,),), result_signature="c4"
    )
    self.assertAlmostEqual(
        _audit_grain_compatibility(count_sql, out_cnt, self._context), 1.0, places=2
    )

    arbiter = HierarchicalHybridArbiter(llm=_MockJudgeLLM())
    c1 = SQLCandidate(sql="SELECT customers.state FROM customers", strategy="s1")
    c2 = SQLCandidate(sql="SELECT customers.cust_id FROM customers", strategy="s2")
    o1 = ExecutionOutcome(
        succeeded=True, row_count=1, column_names=("state",), rows=(("CA",),), result_signature="sig1"
    )
    o2 = ExecutionOutcome(
        succeeded=True, row_count=1, column_names=("cust_id",), rows=((1,),), result_signature="sig2"
    )
    winner, all_ver, judge_tokens = arbiter.select_best_with_telemetry(
        candidates=(c1, c2),
        outcomes=(o1, o2),
        linked_context=self._context,
        question="Show customer record",
    )
    self.assertEqual(len(all_ver), 2)
    self.assertEqual(winner.candidate.sql, c2.sql)
    self.assertEqual(judge_tokens, 135)

  def test_theorem_1b_issue_free_singleton_beats_two_warning_candidates(
      self,
  ) -> None:
    """Verifies Theorem 1(b): 1 issue-free singleton beats 2 WARNING lineages."""
    from argus_sql.adapters.types import BatchLLMPort, LLMCompletionRequest, LLMCompletionResponse

    class _AdversarialJudgeLLM(BatchLLMPort):
      """Adversarial judge that must NEVER be invoked on Theorem 1(b) fast-path."""

      def batch_complete(
          self,
          requests: list[LLMCompletionRequest] | tuple[LLMCompletionRequest, ...],
      ) -> tuple[LLMCompletionResponse, ...]:
        """Raises immediately if invoked, proving zero-token deterministic win.

        Args:
          requests: Sequence of judge requests (must never be called).

        Returns:
          Never returns; raises AssertionError.
        """
        del requests
        raise AssertionError("LLM judge must not override a sole issue-free cluster.")

    # Single issue-free query (proper IS NOT NULL guard on ORDER BY ASC LIMIT).
    clean_sql = (
        "SELECT customers.state FROM customers "
        "WHERE customers.city IS NOT NULL ORDER BY customers.city ASC LIMIT 1"
    )
    clean_out = ExecutionOutcome(
        succeeded=True,
        row_count=1,
        column_names=("state",),
        rows=(("CA",),),
        result_signature="sig_clean_min_ca",
    )
    # Two distinct strategies emitting UNFILTERED_NULL_ASC_LIMIT (1 WARNING each).
    warn_sql = "SELECT customers.state FROM customers ORDER BY customers.city ASC LIMIT 1"
    warn_out = ExecutionOutcome(
        succeeded=True,
        row_count=1,
        column_names=("state",),
        rows=((None,),),
        result_signature="sig_warn_null_first",
    )

    arbiter = HierarchicalHybridArbiter(llm=_AdversarialJudgeLLM())
    winner, all_ver, judge_tokens = arbiter.select_best_with_telemetry(
        candidates=(
            SQLCandidate(sql=clean_sql, strategy="clean_singleton"),
            SQLCandidate(sql=warn_sql, strategy="warn_strat_a"),
            SQLCandidate(sql=warn_sql, strategy="warn_strat_b"),
        ),
        outcomes=(clean_out, warn_out, warn_out),
        linked_context=self._context,
        question="Which state has the lowest city name?",
    )

    # Theorem 1(b): sole issue-free candidate beats 2 WARNING candidates (1.0 > 0.96)
    # deterministically with zero LLM judge invocations.
    self.assertEqual(len(all_ver), 3)
    self.assertEqual(winner.candidate.sql, clean_sql)
    self.assertEqual(judge_tokens, 0)
    self.assertEqual(winner.issues, ())


if __name__ == "__main__":
  # Runner invariant: execute unit test suite directly.
  unittest.main()
