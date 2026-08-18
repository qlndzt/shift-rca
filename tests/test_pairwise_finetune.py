"""Tests for full selector fine-tuning with replay."""

from __future__ import annotations

import pandas as pd

from shift_rca.models.pairwise import (
    PairwiseRankerConfig,
    fine_tune_pairwise_reranker,
    train_pairwise_reranker,
)


def _two_case_frame(root_hint_positive: float, root_hint_negative: float) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "case_key": "svcA_cpu/1",
                "root_service": "svcA",
                "fault_type": "cpu",
                "target_metric": "svcA_cpu",
                "metric": "svcA_cpu",
                "service": "svcA",
                "metric_family": "cpu",
                "exact_label_binary": 1,
                "root_hint": root_hint_positive,
            },
            {
                "case_key": "svcA_cpu/1",
                "root_service": "svcA",
                "fault_type": "cpu",
                "target_metric": "svcA_cpu",
                "metric": "svcB_cpu",
                "service": "svcB",
                "metric_family": "cpu",
                "exact_label_binary": 0,
                "root_hint": root_hint_negative,
            },
            {
                "case_key": "svcC_cpu/1",
                "root_service": "svcC",
                "fault_type": "cpu",
                "target_metric": "svcC_cpu",
                "metric": "svcC_cpu",
                "service": "svcC",
                "metric_family": "cpu",
                "exact_label_binary": 1,
                "root_hint": root_hint_positive,
            },
            {
                "case_key": "svcC_cpu/1",
                "root_service": "svcC",
                "fault_type": "cpu",
                "target_metric": "svcC_cpu",
                "metric": "svcD_cpu",
                "service": "svcD",
                "metric_family": "cpu",
                "exact_label_binary": 0,
                "root_hint": root_hint_negative,
            },
        ]
    )


def test_fine_tune_pairwise_reranker_updates_all_selector_parameters_with_replay():
    original = _two_case_frame(root_hint_positive=1.0, root_hint_negative=0.0)
    shifted = _two_case_frame(root_hint_positive=0.0, root_hint_negative=1.0)
    base_config = PairwiseRankerConfig(
        feature_columns=("root_hint",),
        hidden_dim=4,
        epochs=5,
        learning_rate=0.01,
        dropout=0.0,
        seed=1,
    )
    base_model = train_pairwise_reranker(original, config=base_config)["model"]

    tuned = fine_tune_pairwise_reranker(
        base_model,
        shifted,
        config=PairwiseRankerConfig(
            feature_columns=("root_hint",),
            hidden_dim=4,
            epochs=80,
            learning_rate=0.05,
            dropout=0.0,
            seed=2,
        ),
        original_replay_frame=original,
        replay_weight=0.1,
    )
    scored = shifted.copy()
    scored["score"] = tuned["model"].score_frame(scored)

    assert tuned["shift_pair_count"] == 2
    assert tuned["replay_pair_count"] == 2
    for _, case_rows in scored.groupby("case_key", sort=False):
        ranked = case_rows.sort_values("score", ascending=False)["metric"].tolist()
        assert ranked[0] == case_rows.iloc[0]["target_metric"]
