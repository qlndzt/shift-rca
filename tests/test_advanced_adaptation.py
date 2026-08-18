"""Tests for hard-negative online adaptation and score fusion."""

import pandas as pd

from shift_rca.adaptation.advanced import (
    HardNegativeConfig,
    ScoreFusionModel,
    fine_tune_hard_negative_ranker,
    select_score_fusion,
)
from shift_rca.data.shifts import ScoreColumnModel
from shift_rca.models.pairwise import (
    PairwiseRankerConfig,
    train_pairwise_reranker,
)


def _frame(positive_hint: float, negative_hint: float) -> pd.DataFrame:
    rows = []
    for service in ("svcA", "svcC"):
        other = "svcB" if service == "svcA" else "svcD"
        case_key = f"{service}_cpu/1"
        rows.extend(
            [
                {
                    "case_key": case_key,
                    "root_service": service,
                    "fault_type": "cpu",
                    "target_metric": f"{service}_cpu",
                    "metric": f"{service}_cpu",
                    "service": service,
                    "metric_family": "cpu",
                    "exact_label_binary": 1,
                    "hint": positive_hint,
                },
                {
                    "case_key": case_key,
                    "root_service": service,
                    "fault_type": "cpu",
                    "target_metric": f"{service}_cpu",
                    "metric": f"{other}_cpu",
                    "service": other,
                    "metric_family": "cpu",
                    "exact_label_binary": 0,
                    "hint": negative_hint,
                },
            ]
        )
    return pd.DataFrame(rows)


def test_hard_negative_ranknet_learns_shifted_order():
    original = _frame(1.0, 0.0)
    shifted = _frame(0.0, 1.0)
    base = train_pairwise_reranker(
        original,
        PairwiseRankerConfig(
            feature_columns=("hint",),
            hidden_dim=4,
            epochs=10,
            learning_rate=0.02,
            dropout=0.0,
            seed=3,
        ),
    )["model"]
    result = fine_tune_hard_negative_ranker(
        base,
        shifted,
        config=HardNegativeConfig(
            feature_columns=("hint",),
            hard_negatives_per_case=1,
            hard_negatives_per_type=0,
            epochs=100,
            learning_rate=0.05,
            weight_decay=0.0,
            seed=4,
        ),
    )
    scored = shifted.assign(score=result["model"].score_frame(shifted))
    for _, case_rows in scored.groupby("case_key", sort=False):
        assert case_rows.sort_values("score", ascending=False).iloc[0]["exact_label_binary"] == 1


def test_score_fusion_normalizes_each_case():
    frame = pd.DataFrame(
        {
            "case_key": ["a", "a", "a"],
            "first": [3.0, 2.0, 1.0],
            "second": [1.0, 3.0, 2.0],
        }
    )
    fusion = ScoreFusionModel(
        models=(
            ScoreColumnModel("first"),
            ScoreColumnModel("second"),
        ),
        weights=(0.75, 0.25),
        mode="rank",
    )
    scores = fusion.score_frame(frame)
    assert int(scores.idxmax()) == 0


def test_adaptive_score_fusion_selects_model_supported_by_observed_labels():
    frame = pd.DataFrame(
        {
            "case_key": ["a", "a", "b", "b"],
            "metric": ["a_cpu", "x_cpu", "b_cpu", "y_cpu"],
            "exact_label_binary": [1, 0, 1, 0],
            "good": [3.0, 1.0, 4.0, 2.0],
            "bad": [1.0, 3.0, 2.0, 4.0],
        }
    )
    result = select_score_fusion(
        models=(ScoreColumnModel("good"), ScoreColumnModel("bad")),
        labeled_frame=frame,
        mode="rank",
        candidate_first_weights=(0.0, 0.25, 0.5, 0.75, 1.0),
    )
    assert result["selected_first_weight"] > 0.5
    scores = result["model"].score_frame(frame)
    for _, case_rows in frame.assign(score=scores).groupby("case_key"):
        assert case_rows.sort_values("score", ascending=False).iloc[0][
            "exact_label_binary"
        ] == 1


def test_adaptive_score_fusion_uses_default_before_labels_arrive():
    result = select_score_fusion(
        models=(ScoreColumnModel("first"), ScoreColumnModel("second")),
        labeled_frame=pd.DataFrame(),
        default_first_weight=0.7,
    )
    assert result["selected_first_weight"] == 0.7


def test_adaptive_score_fusion_can_select_on_prequential_scores():
    frame = pd.DataFrame(
        {
            "case_key": ["a", "a", "b", "b"],
            "metric": ["a_cpu", "x_cpu", "b_cpu", "y_cpu"],
            "exact_label_binary": [1, 0, 1, 0],
            "current_good": [3.0, 1.0, 4.0, 2.0],
            "current_bad": [1.0, 3.0, 2.0, 4.0],
            "past_bad": [1.0, 3.0, 2.0, 4.0],
            "past_good": [3.0, 1.0, 4.0, 2.0],
        }
    )
    result = select_score_fusion(
        models=(
            ScoreColumnModel("current_good"),
            ScoreColumnModel("current_bad"),
        ),
        selection_models=(
            ScoreColumnModel("past_bad"),
            ScoreColumnModel("past_good"),
        ),
        labeled_frame=frame,
        mode="rank",
        candidate_first_weights=(0.0, 0.5, 1.0),
    )
    assert result["selected_first_weight"] < 0.5
    scores = result["model"].score_frame(frame)
    for _, case_rows in frame.assign(score=scores).groupby("case_key"):
        assert case_rows.sort_values("score", ascending=False).iloc[0][
            "exact_label_binary"
        ] == 0
