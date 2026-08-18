"""Tests for additional online RCA adaptation methods."""

from __future__ import annotations

import pandas as pd

from shift_rca.data.shifts import ScoreColumnModel
from shift_rca.models.listwise import (
    ListwiseRankerConfig,
    fine_tune_listwise_reranker,
)
from shift_rca.adaptation.lightweight import (
    CaseContextConfig,
    PassiveAggressiveConfig,
    initialize_case_context_adapter,
    initialize_passive_aggressive_adapter,
    train_case_context_adapter,
    update_passive_aggressive_adapter,
)
from shift_rca.models.pairwise import PairwiseRankerConfig, train_pairwise_reranker


def _two_case_frame(
    root_hint_positive: float,
    root_hint_negative: float,
    *,
    include_base_score: bool = False,
) -> pd.DataFrame:
    rows = []
    for case_key, root_service, negative_service in (
        ("svcA_cpu/1", "svcA", "svcB"),
        ("svcC_cpu/1", "svcC", "svcD"),
    ):
        root_row = {
            "case_key": case_key,
            "root_service": root_service,
            "fault_type": "cpu",
            "target_metric": f"{root_service}_cpu",
            "metric": f"{root_service}_cpu",
            "service": root_service,
            "metric_family": "cpu",
            "exact_label_binary": 1,
            "root_hint": root_hint_positive,
        }
        negative_row = {
            "case_key": case_key,
            "root_service": root_service,
            "fault_type": "cpu",
            "target_metric": f"{root_service}_cpu",
            "metric": f"{negative_service}_cpu",
            "service": negative_service,
            "metric_family": "cpu",
            "exact_label_binary": 0,
            "root_hint": root_hint_negative,
        }
        if include_base_score:
            root_row["base_score"] = 0.0
            negative_row["base_score"] = 2.0
        rows.extend([root_row, negative_row])
    return pd.DataFrame(rows)


def _assert_roots_rank_first(frame: pd.DataFrame, model) -> None:
    scored = frame.assign(score=model.score_frame(frame))
    for _, case_rows in scored.groupby("case_key", sort=False):
        ranked = case_rows.sort_values("score", ascending=False)
        assert int(ranked.iloc[0]["exact_label_binary"]) == 1


def test_listwise_finetune_accepts_pairwise_base_and_distillation():
    original = _two_case_frame(1.0, 0.0)
    shifted = _two_case_frame(0.0, 1.0)
    base = train_pairwise_reranker(
        original,
        config=PairwiseRankerConfig(
            feature_columns=("root_hint",),
            hidden_dim=4,
            epochs=20,
            learning_rate=0.01,
            dropout=0.0,
            seed=1,
        ),
    )["model"]

    update = fine_tune_listwise_reranker(
        base,
        shifted,
        config=ListwiseRankerConfig(
            feature_columns=("root_hint",),
            hidden_dim=4,
            epochs=100,
            learning_rate=0.05,
            dropout=0.0,
            seed=2,
        ),
        original_replay_frame=original,
        replay_weight=0.1,
        teacher_model=base,
        distillation_weight=0.1,
    )

    assert update["shift_case_count"] == 2
    assert update["replay_case_count"] == 2
    assert update["final_distillation_loss"] >= 0.0
    _assert_roots_rank_first(shifted, update["model"])


def test_passive_aggressive_residual_learns_new_pairs():
    shifted = _two_case_frame(1.0, 0.0, include_base_score=True)
    base = ScoreColumnModel(score_column="base_score")
    base.feature_columns = ("root_hint",)
    base.feature_means = [0.5]
    base.feature_stds = [0.5]
    config = PassiveAggressiveConfig(
        feature_columns=("root_hint",),
        aggressiveness=1.0,
        epochs_per_batch=10,
        seed=3,
    )
    initial = initialize_passive_aggressive_adapter(base, config)
    update = update_passive_aggressive_adapter(initial, shifted, config=config)

    assert update["violating_updates"] > 0
    _assert_roots_rank_first(shifted, update["model"])


def test_case_context_adapter_starts_as_base_and_learns_listwise_labels():
    shifted = _two_case_frame(1.0, 0.0, include_base_score=True)
    base = ScoreColumnModel(score_column="base_score")
    base.feature_columns = ("root_hint",)
    base.feature_means = [0.5]
    base.feature_stds = [0.5]
    config = CaseContextConfig(
        feature_columns=("root_hint",),
        hidden_dim=4,
        epochs_per_update=160,
        learning_rate=0.05,
        weight_decay=0.0,
        original_consistency_weight=0.0,
        seed=3,
    )
    initial = initialize_case_context_adapter(base, config)
    assert initial.score_frame(shifted).tolist() == base.score_frame(shifted).tolist()

    update = train_case_context_adapter(
        base,
        shifted,
        config=config,
        initial_model=initial,
    )
    _assert_roots_rank_first(shifted, update["model"])
