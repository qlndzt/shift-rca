"""Tests for label-free candidate propagation features."""

import pandas as pd

from shift_rca.features.propagation import (
    PROPAGATION_FEATURE_COLUMNS,
    append_propagation_features,
    append_trace_propagation_features,
)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "metric_family": ["latency", "socket", "cpu"],
            "metric_onset_lag_norm": [0.8, 0.5, 1.0],
            "family_strong_service_prevalence_norm": [0.6, 0.4, 1.0],
            "service_earlyness": [0.2, 0.4, 0.0],
            "top_non_latency_metric_score_norm": [0.1, 0.9, 0.0],
            "within_service_log_zscore_share": [0.9, 0.2, 0.0],
            "root_service": ["a", "b", "c"],
            "fault_type": ["delay", "socket", "cpu"],
            "exact_label_binary": [0, 1, 1],
        }
    )


def test_propagation_features_are_bounded_and_family_gated():
    output = append_propagation_features(_frame())
    for column in PROPAGATION_FEATURE_COLUMNS:
        assert output[column].between(0.0, 1.0).all()
    assert output.loc[0, "propagation_composite_score"] > 0.0
    assert output.loc[1, "propagation_composite_score"] > 0.0
    assert output.loc[2, "propagation_composite_score"] == 0.0


def test_propagation_features_do_not_depend_on_root_or_fault_labels():
    frame = _frame()
    first = append_propagation_features(frame)
    changed_labels = frame.assign(
        root_service=["x", "y", "z"],
        fault_type=["mem", "loss", "delay"],
        exact_label_binary=[1, 0, 0],
    )
    second = append_propagation_features(changed_labels)
    assert first[list(PROPAGATION_FEATURE_COLUMNS)].equals(
        second[list(PROPAGATION_FEATURE_COLUMNS)]
    )


def test_trace_propagation_features_encode_observed_roles(tmp_path):
    case_dir = tmp_path / "svc_delay" / "1"
    case_dir.mkdir(parents=True)
    (case_dir / "trace_summary.json").write_text(
        """
        {
          "available": true,
          "top_edge_changes": [
            {"src": "caller", "dst": "callee", "p95_duration_ratio": 3.0}
          ]
        }
        """,
        encoding="utf-8",
    )
    frame = pd.DataFrame(
        {
            "case_key": ["svc_delay/1", "svc_delay/1"],
            "service": ["caller", "callee"],
            "metric_family": ["latency", "latency"],
            "inject_time": [1, 1],
        }
    )
    output = append_trace_propagation_features(
        frame,
        dataset_root=tmp_path,
        dataset="re2-ob",
    )
    assert output["trace_propagation_available"].eq(1.0).all()
    assert output.loc[0, "trace_propagated_symptom_score"] == 1.0
    assert output.loc[1, "trace_structural_root_score"] == 1.0
