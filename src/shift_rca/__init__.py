"""Distribution-shift evaluation and adaptation for RCA ranking."""

from shift_rca.data.windowing import CaseWindows, split_case_windows
from shift_rca.features.schema import (
    CURATED_RERANKER_FEATURE_COLUMNS,
    CURATED_V2_RERANKER_FEATURE_COLUMNS,
    DEFAULT_RERANKER_FEATURE_COLUMNS,
    build_reranker_feature_frame,
    feature_columns_excluding,
)
from shift_rca.features.metrics import build_metric_feature_frame
from shift_rca.models.listwise import (
    ListwiseRankerConfig,
    ListwiseRankerModel,
    fine_tune_listwise_reranker,
    train_listwise_reranker,
)
from shift_rca.adaptation.lightweight import (
    CaseContextConfig,
    CaseContextResidualModel,
    PassiveAggressiveConfig,
    PassiveAggressiveResidualModel,
    initialize_case_context_adapter,
    initialize_passive_aggressive_adapter,
    train_case_context_adapter,
    update_passive_aggressive_adapter,
)
from shift_rca.adaptation.residual import (
    ADAPTER_ARCHITECTURES,
    ResidualAdapterConfig,
    ResidualPairwiseAdapterModel,
    alpha_for_labeled_cases,
    initialize_residual_adapter,
    residual_adapter_parameter_count,
    run_oracle_residual_online_adaptation,
    train_residual_pairwise_adapter,
)
from shift_rca.models.pairwise import (
    PAIR_TYPES,
    PairwiseRankerConfig,
    PairwiseRankerModel,
    build_hard_pairs,
    cross_validate_pairwise_reranker,
    train_pairwise_reranker,
)
from shift_rca.integrations.pipeline import run_context_selector_pipeline
from shift_rca.llm.prompts import render_metric_context
from shift_rca.models.heuristic import SelectionResult, SelectorConfig, select_metric_items
from shift_rca.models.selector import (
    DEFAULT_SELECTOR_FEATURE_COLUMNS,
    DEFAULT_SELECTOR_FEATURE_WEIGHTS,
    LinearSelectorModel,
    WeightedSumSelectorModel,
    load_linear_selector_model,
    save_linear_selector_model,
)
from shift_rca.features.traces import TraceFeatureBundle, build_trace_feature_bundle
from shift_rca.evaluation.ranking import (
    ExactMetricTrainConfig,
    cross_validate_by_groups,
    cross_validate_exact_metric_reranker,
    cross_validate_with_train_fn,
    train_exact_metric_reranker,
)
from shift_rca.data.weak_labels import (
    assign_metric_family_weak_labels,
    assign_metric_weak_labels,
    assign_service_weak_labels,
)

__all__ = [
    "ADAPTER_ARCHITECTURES",
    "CURATED_RERANKER_FEATURE_COLUMNS",
    "CURATED_V2_RERANKER_FEATURE_COLUMNS",
    "CaseWindows",
    "CaseContextConfig",
    "CaseContextResidualModel",
    "DEFAULT_RERANKER_FEATURE_COLUMNS",
    "DEFAULT_SELECTOR_FEATURE_COLUMNS",
    "DEFAULT_SELECTOR_FEATURE_WEIGHTS",
    "ExactMetricTrainConfig",
    "LinearSelectorModel",
    "ListwiseRankerConfig",
    "ListwiseRankerModel",
    "PAIR_TYPES",
    "PairwiseRankerConfig",
    "PairwiseRankerModel",
    "PassiveAggressiveConfig",
    "PassiveAggressiveResidualModel",
    "ResidualAdapterConfig",
    "ResidualPairwiseAdapterModel",
    "SelectionResult",
    "SelectorConfig",
    "TraceFeatureBundle",
    "WeightedSumSelectorModel",
    "alpha_for_labeled_cases",
    "assign_metric_family_weak_labels",
    "assign_metric_weak_labels",
    "assign_service_weak_labels",
    "build_hard_pairs",
    "build_metric_feature_frame",
    "build_reranker_feature_frame",
    "build_trace_feature_bundle",
    "cross_validate_by_groups",
    "cross_validate_exact_metric_reranker",
    "cross_validate_pairwise_reranker",
    "cross_validate_with_train_fn",
    "feature_columns_excluding",
    "fine_tune_listwise_reranker",
    "initialize_case_context_adapter",
    "initialize_passive_aggressive_adapter",
    "initialize_residual_adapter",
    "load_linear_selector_model",
    "render_metric_context",
    "residual_adapter_parameter_count",
    "run_oracle_residual_online_adaptation",
    "run_context_selector_pipeline",
    "save_linear_selector_model",
    "select_metric_items",
    "split_case_windows",
    "train_exact_metric_reranker",
    "train_case_context_adapter",
    "train_listwise_reranker",
    "train_pairwise_reranker",
    "train_residual_pairwise_adapter",
    "update_passive_aggressive_adapter",
]
