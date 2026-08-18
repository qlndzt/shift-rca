"""Tests for residual pairwise online adaptation."""

from __future__ import annotations

import pandas as pd
import pytest

from shift_rca.data.shifts import ScoreColumnModel
from shift_rca.adaptation.residual import (
    ResidualAdapterConfig,
    alpha_for_labeled_cases,
    initialize_residual_adapter,
    residual_adapter_parameter_count,
    train_residual_pairwise_adapter,
)


def _shifted_training_frame() -> pd.DataFrame:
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
                "base_score": 0.0,
                "root_hint": 1.0,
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
                "base_score": 2.0,
                "root_hint": 0.0,
            },
            {
                "case_key": "svcC_delay/1",
                "root_service": "svcC",
                "fault_type": "delay",
                "target_metric": "svcC_latency",
                "metric": "svcC_latency",
                "service": "svcC",
                "metric_family": "latency",
                "exact_label_binary": 1,
                "base_score": 0.0,
                "root_hint": 1.0,
            },
            {
                "case_key": "svcC_delay/1",
                "root_service": "svcC",
                "fault_type": "delay",
                "target_metric": "svcC_latency",
                "metric": "svcD_latency",
                "service": "svcD",
                "metric_family": "latency",
                "exact_label_binary": 0,
                "base_score": 2.0,
                "root_hint": 0.0,
            },
        ]
    )


def test_residual_adapter_starts_as_base_and_learns_correction():
    frame = _shifted_training_frame()
    base_model = ScoreColumnModel(score_column="base_score")
    config = ResidualAdapterConfig(
        feature_columns=("root_hint",),
        epochs_per_update=120,
        learning_rate=0.1,
        weight_decay=0.0,
        original_consistency_weight=0.0,
        alpha_max=1.0,
        alpha_tau_cases=1.0,
        seed=3,
    )

    zero_adapter = initialize_residual_adapter(
        base_model=base_model,
        normalization_frame=frame,
        config=config,
        alpha=0.0,
    )
    assert zero_adapter.score_frame(frame).tolist() == base_model.score_frame(frame).tolist()

    trained = train_residual_pairwise_adapter(
        base_model=base_model,
        shifted_labeled_frame=frame,
        config=config,
        initial_adapter=zero_adapter,
        alpha=1.0,
    )
    adapted = trained["model"]
    scored = frame.copy()
    scored["online_score"] = adapted.score_frame(scored)

    for _, case_rows in scored.groupby("case_key", sort=False):
        ranked = case_rows.sort_values("online_score", ascending=False)["metric"].tolist()
        assert ranked[0] == case_rows.iloc[0]["target_metric"]


def test_mlp_residual_adapter_starts_as_base_and_learns_correction():
    frame = _shifted_training_frame()
    base_model = ScoreColumnModel(score_column="base_score")
    config = ResidualAdapterConfig(
        feature_columns=("root_hint",),
        adapter_arch="mlp",
        hidden_dim=4,
        epochs_per_update=160,
        learning_rate=0.05,
        weight_decay=0.0,
        original_consistency_weight=0.0,
        alpha_max=1.0,
        alpha_tau_cases=1.0,
        seed=3,
    )

    zero_adapter = initialize_residual_adapter(
        base_model=base_model,
        normalization_frame=frame,
        config=config,
        alpha=0.0,
    )
    assert zero_adapter.score_frame(frame).tolist() == base_model.score_frame(frame).tolist()

    trained = train_residual_pairwise_adapter(
        base_model=base_model,
        shifted_labeled_frame=frame,
        config=config,
        initial_adapter=zero_adapter,
        alpha=1.0,
    )
    adapted = trained["model"]
    scored = frame.copy()
    scored["online_score"] = adapted.score_frame(scored)

    for _, case_rows in scored.groupby("case_key", sort=False):
        ranked = case_rows.sort_values("online_score", ascending=False)["metric"].tolist()
        assert ranked[0] == case_rows.iloc[0]["target_metric"]


@pytest.mark.parametrize("adapter_arch", ["bottleneck", "autoencoder"])
def test_encoder_residual_adapters_start_as_base_and_learn_correction(adapter_arch: str):
    frame = _shifted_training_frame()
    base_model = ScoreColumnModel(score_column="base_score")
    config = ResidualAdapterConfig(
        feature_columns=("root_hint",),
        adapter_arch=adapter_arch,
        hidden_dim=2,
        epochs_per_update=180,
        learning_rate=0.05,
        weight_decay=0.0,
        original_consistency_weight=0.0,
        reconstruction_weight=0.1 if adapter_arch == "autoencoder" else 0.0,
        alpha_max=1.0,
        alpha_tau_cases=1.0,
        seed=3,
    )

    zero_adapter = initialize_residual_adapter(
        base_model=base_model,
        normalization_frame=frame,
        config=config,
        alpha=0.0,
    )
    assert zero_adapter.score_frame(frame).tolist() == base_model.score_frame(frame).tolist()

    trained = train_residual_pairwise_adapter(
        base_model=base_model,
        shifted_labeled_frame=frame,
        config=config,
        initial_adapter=zero_adapter,
        alpha=1.0,
    )
    scored = frame.copy()
    scored["online_score"] = trained["model"].score_frame(scored)

    for _, case_rows in scored.groupby("case_key", sort=False):
        ranked = case_rows.sort_values("online_score", ascending=False)["metric"].tolist()
        assert ranked[0] == case_rows.iloc[0]["target_metric"]
    if adapter_arch == "autoencoder":
        assert trained["final_reconstruction_loss"] > 0.0


def test_small_residual_adapter_parameter_counts():
    feature_columns = tuple(f"feature_{index}" for index in range(16))

    assert residual_adapter_parameter_count(
        ResidualAdapterConfig(feature_columns=feature_columns, adapter_arch="mlp", hidden_dim=16)
    ) == 289
    assert residual_adapter_parameter_count(
        ResidualAdapterConfig(feature_columns=feature_columns, adapter_arch="bottleneck", hidden_dim=8)
    ) == 145
    assert residual_adapter_parameter_count(
        ResidualAdapterConfig(feature_columns=feature_columns, adapter_arch="autoencoder", hidden_dim=8)
    ) == 289


def test_alpha_schedule_increases_with_labeled_cases():
    config = ResidualAdapterConfig(alpha_max=0.8, alpha_tau_cases=5.0)

    assert alpha_for_labeled_cases(0, config) == 0.0
    assert 0.0 < alpha_for_labeled_cases(1, config) < alpha_for_labeled_cases(10, config) < 0.8
