"""Smoke test for GraphSAGE online comparison."""

import json
from pathlib import Path

import pandas as pd

from shift_rca.experiments.graph_structures import (
    run_graph_structure_experiment,
)
from shift_rca.features.schema import (
    CURATED_RERANKER_FEATURE_COLUMNS,
)


def _frame(values: tuple[float, float]) -> pd.DataFrame:
    rows = []
    for index in range(3):
        root = f"svc{index}"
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
                    "case_key": f"{root}_cpu/1",
                    "root_service": root,
                    "fault_type": "cpu",
                    "metric": f"{service}_cpu",
                    "target_metric": f"{root}_cpu",
                    "service": service,
                    "metric_family": "cpu",
                    "exact_label_binary": label,
                    "metric_final_score_heuristic": value,
                    "service_score_norm": value,
                }
            )
    return pd.DataFrame(rows)


def test_graph_structure_experiment_produces_control_curve(tmp_path: Path):
    for index in range(3):
        root = f"svc{index}"
        case_dir = tmp_path / f"{root}_cpu" / "1"
        case_dir.mkdir(parents=True)
        (case_dir / "trace_summary.json").write_text(
            json.dumps(
                {
                    "available": True,
                    "services_in_window": [root, f"other{index}"],
                    "top_edge_changes": [
                        {"src": f"other{index}", "dst": root}
                    ],
                }
            ),
            encoding="utf-8",
        )
    summary, runs, aggregate, cases, updates = (
        run_graph_structure_experiment(
            original_frame=_frame((1.0, 0.0)),
            shifted_frame=_frame((0.0, 1.0)),
            graph_root=tmp_path,
            split_seeds=[0],
            include_baselines=False,
            adapt_cases=2,
            heldout_cases=1,
            learn_steps=[0, 1, 2],
            base_epochs=1,
            update_epochs=1,
            replay_cases=2,
        )
    )
    assert summary["graph_stats"]["available_cases"] == 3
    assert set(runs["learned_shift_cases"]) == {0, 1, 2}
    assert set(aggregate["method"]) == {
        "directed_graphsage_observed_replay60",
        "directed_graphsage_shuffled_replay60",
        "directed_graphsage_no_edges_replay60",
        "directed_graphsage_gated_observed_replay60",
    }
    assert not cases.empty
    assert set(updates["learned_shift_cases"]) == {1, 2}
