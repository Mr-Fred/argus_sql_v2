"""Component-level comparative benchmark harnesses for Argus-SQL.

Provides isolated, reproducible benchmarking across four core Text-to-SQL
agentic components: Schema Linking, Metadata Catalog & Retrieval, Query
Judging & Analysis, and Self-Correction & Execution Repair.
"""

# Re-export base harness and runner infrastructure for orchestrating evaluations.
from argus_sql.benchmarks.base_harness import BaseComponentHarness
from argus_sql.benchmarks.benchmark_runner import BenchmarkRunner

# Re-export structured domain exception types for robust caller error handling.
from argus_sql.benchmarks.exceptions import BenchmarkError
from argus_sql.benchmarks.exceptions import DatabaseMaterializationError
from argus_sql.benchmarks.exceptions import HarnessExecutionError
from argus_sql.benchmarks.exceptions import VariantEvaluationError

# Re-export the four component benchmark harnesses isolating SOTA paradigms.
from argus_sql.benchmarks.metadata_catalog_benchmark import MetadataCatalogBenchmark
from argus_sql.benchmarks.query_judging_benchmark import QueryJudgingBenchmark
from argus_sql.benchmarks.schema_linking_benchmark import SchemaLinkingBenchmark
from argus_sql.benchmarks.self_correction_benchmark import SelfCorrectionBenchmark

# Re-export data contracts capturing benchmark metrics, results, and reports.
from argus_sql.benchmarks.types import BenchmarkMetric
from argus_sql.benchmarks.types import ComponentBenchmarkReport
from argus_sql.benchmarks.types import VariantResult

# Maintain clean tuple export list adhering to hexagonal package boundaries.
__all__ = (
    "BaseComponentHarness",
    "BenchmarkError",
    "BenchmarkMetric",
    "BenchmarkRunner",
    "ComponentBenchmarkReport",
    "DatabaseMaterializationError",
    "HarnessExecutionError",
    "MetadataCatalogBenchmark",
    "QueryJudgingBenchmark",
    "SchemaLinkingBenchmark",
    "SelfCorrectionBenchmark",
    "VariantEvaluationError",
    "VariantResult",
)
