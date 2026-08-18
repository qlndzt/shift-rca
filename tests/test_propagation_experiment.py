"""Smoke test for propagation feature-set experiments."""

import pandas as pd

from shift_rca.features.schema import (
    CURATED_RERANKER_FEATURE_COLUMNS,
)
from shift_rca.experiments.propagation_features import (
    run_propagation_feature_experiment,
)


def _frame(values: tuple[float, float]) -> pd.DataFrame:
    rows = []
    for index in range(3):
        root = f"svc{index}"
        target = f"{root}_latency"
        common = {
            column: 0.0 for column in CURATED_RERANKER_FEATURE_COLUMNS
        }
        for label, value, service in (
            (1, values[0], root),
            (0, values[1], f"other{index}"),
        ):
            rows.append(
                {
                    **common,
                    "case_key": f"{root}_delay/1",
                    "root_service": root,
                    "fault_type": "delay",
                    "target_metric": target,
                    "metric": target if label else f"{service}_latency",
                    "service": service,
                    "metric_family": "latency",
                    "exact_label_binary": label,
                    "metric_final_score_heuristic": value,
                    "service_score_norm": value,
                    "metric_onset_lag_norm": 1.0 - value,
                    "family_strong_service_prevalence_norm": 0.5,
                    "top_non_latency_metric_score_norm": value,
                }
            )
    return pd.DataFrame(rows)


def test_propagation_feature_experiment_tags_feature_sets():
    summary, runs, aggregate, cases, updates = (
        run_propagation_feature_experiment(
            original_frame=_frame((1.0, 0.0)),
            shifted_frame=_frame((0.0, 1.0)),
            split_seeds=[0],
            feature_set_names=("curated", "propagation_composite"),
            encoder_architectures=(),
            include_mlp=True,
            adapt_cases=2,
            heldout_cases=1,
            learn_steps=[0, 1, 2],
            base_epochs=1,
            update_epochs=1,
            replay_cases=2,
        )
    )
    assert set(summary["feature_sets"]) == {
        "curated",
        "propagation_composite",
    }
    assert set(runs["feature_set"]) == {
        "curated",
        "propagation_composite",
    }
    assert set(aggregate["feature_set"]) == set(runs["feature_set"])
    assert not cases.empty
    assert not updates.empty
