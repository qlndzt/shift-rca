"""Tests for alternative RCA candidate encoders."""

import numpy as np
import pandas as pd
import pytest

from shift_rca.models.encoders import (
    ENCODER_ARCHITECTURES,
    EncoderRankerConfig,
    encoder_parameter_count,
    fine_tune_encoder_ranker,
    train_encoder_ranker,
)
from shift_rca.features.schema import (
    CURATED_RERANKER_FEATURE_COLUMNS,
)


def _frame(positive_value: float, negative_value: float) -> pd.DataFrame:
    rows = []
    for index in range(4):
        root = f"svc{index}"
        case_key = f"{root}_cpu/1"
        target = f"{root}_cpu"
        common = {
            column: 0.0 for column in CURATED_RERANKER_FEATURE_COLUMNS
        }
        rows.extend(
            [
                {
                    **common,
                    "case_key": case_key,
                    "root_service": root,
                    "fault_type": "cpu",
                    "target_metric": target,
                    "metric": target,
                    "service": root,
                    "metric_family": "cpu",
                    "exact_label_binary": 1,
                    "service_score_norm": positive_value,
                },
                {
                    **common,
                    "case_key": case_key,
                    "root_service": root,
                    "fault_type": "cpu",
                    "target_metric": target,
                    "metric": f"other{index}_cpu",
                    "service": f"other{index}",
                    "metric_family": "cpu",
                    "exact_label_binary": 0,
                    "service_score_norm": negative_value,
                },
            ]
        )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("architecture", ENCODER_ARCHITECTURES)
def test_encoder_ranker_trains_and_scores_each_architecture(architecture):
    frame = _frame(1.0, 0.0)
    config = EncoderRankerConfig(
        architecture=architecture,
        epochs=2,
        dropout=0.0,
        seed=3,
    )
    result = train_encoder_ranker(frame, config)
    scores = result["model"].score_frame(frame)
    assert len(scores) == len(frame)
    assert np.isfinite(scores).all()
    assert result["pair_count"] == 4
    assert encoder_parameter_count(config) > 0


def test_set_transformer_scores_are_permutation_equivariant():
    frame = _frame(1.0, 0.0)
    config = EncoderRankerConfig(
        architecture="set_transformer",
        epochs=1,
        dropout=0.0,
        seed=5,
    )
    model = train_encoder_ranker(frame, config)["model"]
    case = frame[frame["case_key"] == "svc0_cpu/1"].copy()
    original = case.assign(score=model.score_frame(case)).set_index("metric")[
        "score"
    ]
    permuted_case = case.iloc[::-1].copy()
    permuted = permuted_case.assign(
        score=model.score_frame(permuted_case)
    ).set_index("metric")["score"]
    assert original.sort_index().to_numpy() == pytest.approx(
        permuted.sort_index().to_numpy(),
        abs=1e-6,
    )


def test_encoder_ranker_fine_tune_updates_parameters_with_replay():
    original = _frame(1.0, 0.0)
    shifted = _frame(0.0, 1.0)
    base_config = EncoderRankerConfig(
        architecture="gated_residual",
        epochs=2,
        dropout=0.0,
        seed=7,
    )
    base = train_encoder_ranker(original, base_config)["model"]
    update = fine_tune_encoder_ranker(
        base,
        shifted,
        config=EncoderRankerConfig(
            architecture="gated_residual",
            epochs=2,
            dropout=0.0,
            seed=8,
        ),
        original_replay_frame=original,
        replay_weight=0.5,
    )
    assert update["shift_case_count"] == 4
    assert update["replay_case_count"] == 4
    assert any(
        not np.array_equal(base.state_dict[key], update["model"].state_dict[key])
        for key in base.state_dict
    )
