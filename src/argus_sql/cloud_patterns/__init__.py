"""Public facade for RQ3 zero-leakage cloud-context emulation arms.

Exports immutable semantic view and verified-query contracts, zero-leakage
LOQO/LODO retrieval primitives, controlled cloud-pattern pipelines, and the
comparative `build_cloud_pattern_systems` factory.
"""

# Re-export controlled cloud-context emulation pipelines and factory helper.
from argus_sql.cloud_patterns.cloud_pattern_pipelines import DatabricksPatternPipeline
from argus_sql.cloud_patterns.cloud_pattern_pipelines import GoogleCatalogPatternPipeline
from argus_sql.cloud_patterns.cloud_pattern_pipelines import SnowflakePatternPipeline
from argus_sql.cloud_patterns.cloud_pattern_pipelines import build_cloud_pattern_systems
from argus_sql.cloud_patterns.cloud_pattern_pipelines import build_grain_scoped_context

# Re-export cloud-pattern and zero-leakage domain exceptions.
from argus_sql.cloud_patterns.exceptions import CloudPatternError
from argus_sql.cloud_patterns.exceptions import DataLeakageViolationError

# Re-export frozen semantic-view, metric, VQR, and configuration contracts.
from argus_sql.cloud_patterns.types import CloudPatternConfig
from argus_sql.cloud_patterns.types import SemanticMetricSpec
from argus_sql.cloud_patterns.types import SemanticViewSpec
from argus_sql.cloud_patterns.types import VerifiedQueryExample

# Re-export Semantic YAML synthesis and strict LOQO/LODO retrieval store.
from argus_sql.cloud_patterns.verified_query_store import ZeroLeakageVerifiedQueryStore
from argus_sql.cloud_patterns.verified_query_store import assert_zero_leakage
from argus_sql.cloud_patterns.verified_query_store import build_verified_examples_from_tasks
from argus_sql.cloud_patterns.verified_query_store import is_leaky_example
from argus_sql.cloud_patterns.verified_query_store import mask_question_for_retrieval
from argus_sql.cloud_patterns.verified_query_store import normalize_question_for_leakage
from argus_sql.cloud_patterns.verified_query_store import render_semantic_yaml
from argus_sql.cloud_patterns.verified_query_store import synthesize_semantic_view

# Explicit public API export table for clean static tooling and imports.
# Keep exports sorted alphabetically so facade diffs stay reviewable.
__all__ = [
    "CloudPatternConfig",
    "CloudPatternError",
    "DataLeakageViolationError",
    "DatabricksPatternPipeline",
    "GoogleCatalogPatternPipeline",
    "SemanticMetricSpec",
    "SemanticViewSpec",
    "SnowflakePatternPipeline",
    "VerifiedQueryExample",
    "ZeroLeakageVerifiedQueryStore",
    "assert_zero_leakage",
    "build_cloud_pattern_systems",
    "build_grain_scoped_context",
    "build_verified_examples_from_tasks",
    "is_leaky_example",
    "mask_question_for_retrieval",
    "normalize_question_for_leakage",
    "render_semantic_yaml",
    "synthesize_semantic_view",
]
