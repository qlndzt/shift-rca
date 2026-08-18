"""Tests for pairwise online update schedules."""

import pandas as pd

from shift_rca.features.schema import (
    CURATED_RERANKER_FEATURE_COLUMNS,
)
from shift_rca.experiments.replay_sweep import (
    PairwiseOnlineVariant,
    run_pairwise_online_sweep,
)


def _tiny_frame(hint_by_case: dict[str, tuple[float, float]]) -> pd.DataFrame:
    rows = []
    for case_key, (positive_hint, negative_hint) in hint_by_case.items():
        root_service = case_key.split("_", 1)[0]
        target_metric = f"{root_service}_cpu"
        common = {
            column: 0.0 for column in CURATED_RERANKER_FEATURE_COLUMNS
        }
        rows.extend(
            [
                {
                    **common,
                    "case_key": case_key,
                    "root_service": root_service,
                    "fault_type": "cpu",
                    "target_metric": target_metric,
                    "metric": target_metric,
                    "service": root_service,
                    "metric_family": "cpu",
                    "exact_label_binary": 1,
                    "metric_final_score_heuristic": positive_hint,
                    "service_score_norm": positive_hint,
                },
                {
                    **common,
                    "case_key": case_key,
                    "root_service": root_service,
                    "fault_type": "cpu",
                    "target_metric": target_metric,
                    "metric": f"other_{case_key}_cpu",
                    "service": "other",
                    "metric_family": "cpu",
                    "exact_label_binary": 0,
                    "metric_final_score_heuristic": negative_hint,
                    "service_score_norm": negative_hint,
                },
            ]
        )
    return pd.DataFrame(rows)


def test_pairwise_online_sweep_evaluates_each_learning_step():
    original = _tiny_frame(
        {
            "svc0_cpu/1": (1.0, 0.0),
            "svc1_cpu/1": (1.0, 0.0),
            "svc2_cpu/1": (1.0, 0.0),
        }
    )
    shifted = _tiny_frame(
        {
            "svc0_cpu/1": (0.0, 1.0),
            "svc1_cpu/1": (0.0, 1.0),
            "svc2_cpu/1": (0.0, 1.0),
        }
    )
    _, runs, aggregate, updates = run_pairwise_online_sweep(
        original_frame=original,
        shifted_frame=shifted,
        split_seeds=[0],
        variants=(
            PairwiseOnlineVariant(
                "latest",
                history_mode="latest",
                epochs=1,
                replay_cases=0,
            ),
        ),
        adapt_cases=2,
        heldout_cases=1,
        learn_steps=[0, 1, 2],
        base_epochs=1,
    )
    assert set(runs["learned_shift_cases"]) == {0, 1, 2}
    assert set(aggregate["method"]) == {"latest"}
    assert set(updates["learned_shift_cases"]) == {1, 2}
