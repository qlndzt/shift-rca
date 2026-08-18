"""Smoke test for the encoder structure experiment protocol."""

import pandas as pd

from shift_rca.experiments.encoder_structures import (
    run_encoder_structure_experiment,
)
from shift_rca.features.schema import (
    CURATED_RERANKER_FEATURE_COLUMNS,
)


def _frame(value_order: tuple[float, float]) -> pd.DataFrame:
    rows = []
    for index in range(3):
        root = f"svc{index}"
        target = f"{root}_cpu"
        common = {
            column: 0.0 for column in CURATED_RERANKER_FEATURE_COLUMNS
        }
        for label, value, service in (
            (1, value_order[0], root),
            (0, value_order[1], f"other{index}"),
        ):
            rows.append(
                {
                    **common,
                    "case_key": f"{root}_cpu/1",
                    "root_service": root,
                    "fault_type": "cpu",
                    "target_metric": target,
                    "metric": target if label else f"{service}_cpu",
                    "service": service,
                    "metric_family": "cpu",
                    "exact_label_binary": label,
                    "metric_final_score_heuristic": value,
                    "service_score_norm": value,
                }
            )
    return pd.DataFrame(rows)


def test_encoder_structure_experiment_produces_learning_curve():
    summary, runs, aggregate, cases, updates = (
        run_encoder_structure_experiment(
            original_frame=_frame((1.0, 0.0)),
            shifted_frame=_frame((0.0, 1.0)),
            split_seeds=[0],
            encoder_architectures=("residual_bottleneck",),
            include_mlp=True,
            adapt_cases=2,
            heldout_cases=1,
            learn_steps=[0, 1, 2],
            base_epochs=1,
            update_epochs=1,
            replay_cases=2,
        )
    )
    assert summary["replay_cases"] == 2
    assert set(runs["learned_shift_cases"]) == {0, 1, 2}
    assert set(aggregate["method"]) == {
        "mlp_pairwise_replay60",
        "residual_bottleneck_replay60",
    }
    assert not cases.empty
    assert set(updates["learned_shift_cases"]) == {1, 2}
