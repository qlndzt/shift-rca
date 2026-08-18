"""Focused tests for the metric selector pipeline retained by Shift-RCA."""

from __future__ import annotations

import pandas as pd

from shift_rca.data.weak_labels import assign_metric_weak_labels
from shift_rca.data.windowing import split_case_windows
from shift_rca.features.metrics import build_metric_feature_frame
from shift_rca.integrations.pipeline import run_context_selector_pipeline


def _synthetic_case() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time": list(range(12)),
            "svcA_cpu": [1] * 6 + [8] * 6,
            "svcA_mem": [2] * 6 + [6] * 6,
            "svcB_latency": [1] * 6 + [1.5, 2, 2, 2, 2, 2],
            "svcC_error": [0] * 7 + [1] * 5,
        }
    )


def test_windowing_preserves_metric_alignment() -> None:
    windows = split_case_windows(
        _synthetic_case(),
        inject_time=6,
        dataset="online-boutique",
    )

    assert windows.metric_names == [
        "svcA_cpu",
        "svcA_mem",
        "svcB_latency",
        "svcC_error",
    ]
    assert windows.service_names == ["svcA", "svcB", "svcC"]
    assert len(windows.normal_df) == len(windows.anomal_df) == 6


def test_metric_features_and_weak_labels_identify_root_service() -> None:
    windows = split_case_windows(
        _synthetic_case(),
        inject_time=6,
        dataset="online-boutique",
    )
    labeled = assign_metric_weak_labels(
        build_metric_feature_frame(windows),
        root_service="svcA",
    )

    assert (labeled.loc[labeled["service"] == "svcA", "weak_label_name"] == "positive").all()
    assert (
        labeled.loc[labeled["service"] != "svcA", "weak_label_name"]
        .isin(["semi_positive", "negative"])
        .all()
    )


def test_pipeline_prefers_early_persistent_root_service() -> None:
    result = run_context_selector_pipeline(
        _synthetic_case(),
        inject_time=6,
        dataset="online-boutique",
        sli="svcA_latency",
    )

    assert result["ranked_services"][0] == "svcA"
    assert result["ranks"][0].startswith("svcA_")
