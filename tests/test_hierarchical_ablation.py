"""Smoke tests for hierarchical component ablations."""

import json
from pathlib import Path

import pandas as pd

from shift_rca.experiments.hierarchical_ablation import (
    run_hierarchical_ablation_experiment,
)
from shift_rca.features.schema import (
    CURATED_RERANKER_FEATURE_COLUMNS,
)


def _frame(values: tuple[float, float]) -> pd.DataFrame:
    rows = []
    for index in range(4):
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


def test_ablation_runner_produces_paired_deltas():
    summary, runs, aggregate, cases, updates, deltas = (
        run_hierarchical_ablation_experiment(
            original_frame=_frame((1.0, 0.0)),
            shifted_frame=_frame((0.0, 1.0)),
            dataset="toy",
            split_seeds=[0],
            ablation_names=("full", "minus_global_context", "no_replay"),
            adapt_cases=2,
            heldout_cases=1,
            learn_steps=[0, 1, 2],
            base_epochs=1,
            update_epochs=1,
            replay_cases=2,
        )
    )
    assert summary["strict_trace_free"] is True
    assert set(runs["method"]) == {
        "full",
        "minus_global_context",
        "no_replay",
    }
    assert set(aggregate["dataset"]) == {"toy"}
    assert "metric_avg5_mean" in aggregate
    assert not cases.empty
    assert set(updates["learned_shift_cases"]) == {1, 2}
    assert set(deltas["evaluation_split"]) == {
        "shifted_holdout",
        "original_counterpart",
    }
    assert deltas[deltas["method"] == "full"][
        "delta_avg135_vs_full"
    ].eq(0.0).all()
    assert deltas[deltas["method"] == "full"][
        "delta_avg5_vs_full"
    ].eq(0.0).all()


def test_ablation_runner_compares_topology_branch(tmp_path: Path):
    for index in range(4):
        root = f"svc{index}"
        case_dir = tmp_path / f"{root}_cpu" / "1"
        case_dir.mkdir(parents=True)
        (case_dir / "trace_summary.json").write_text(
            json.dumps(
                {
                    "available": True,
                    "services_in_window": [root, f"other{index}"],
                    "top_edge_changes": [
                        {
                            "src": f"other{index}",
                            "dst": root,
                            "p95_duration_ratio": 2.0,
                            "call_rate_ratio": 0.8,
                            "severity_score": 1.5,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    summary, runs, _, _, _, _ = run_hierarchical_ablation_experiment(
        original_frame=_frame((1.0, 0.0)),
        shifted_frame=_frame((0.0, 1.0)),
        dataset="toy",
        split_seeds=[0],
        ablation_names=("full", "topology_branch"),
        original_graph_root=tmp_path,
        shifted_graph_root=tmp_path,
        adapt_cases=2,
        heldout_cases=1,
        learn_steps=[0, 1, 2],
        base_epochs=1,
        update_epochs=1,
        replay_cases=2,
    )

    assert summary["strict_trace_free"] is False
    assert summary["graph_stats"]["available_cases"] == 4
    assert set(runs["method"]) == {"full", "topology_branch"}
    assert summary["parameter_counts"]["topology_branch"] > summary[
        "parameter_counts"
    ]["full"]
