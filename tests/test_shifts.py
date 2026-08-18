"""Tests for controlled distribution-shift materialization and paired CV."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from shift_rca.data.cases import discover_case_dirs
from shift_rca.data.shifts import (
    ScoreColumnModel,
    ShiftSpec,
    materialize_shifted_dataset,
    paired_shift_cross_validate,
)
from shift_rca.features.metrics import load_case_metric_feature_frame


def _write_synthetic_case(
    root: Path,
    *,
    group: str = "svcA_cpu",
    case_id: str = "1",
    with_trace_summary: bool = False,
    with_raw_traces: bool = False,
) -> Path:
    case_dir = root / group / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame(
        {
            "time": list(range(12)),
            "svcA_cpu": [1, 1, 1, 1, 1, 1, 6, 7, 7, 7, 7, 7],
            "svcA_mem": [2, 2, 2, 2, 2, 2, 2.5, 2.6, 2.6, 2.6, 2.6, 2.6],
            "svcB_latency": [3, 3, 3, 3, 3, 3, 4, 4.5, 4.5, 4.5, 4.5, 4.5],
            "svcC_cpu": [5, 5, 5, 5, 5, 5, 5.2, 5.2, 5.2, 5.2, 5.2, 5.2],
            "svcA_workload": [10, 10, 10, 10, 10, 10, 12, 12, 12, 12, 12, 12],
            "svcB_workload": [20, 20, 20, 20, 20, 20, 24, 24, 24, 24, 24, 24],
            "svcB_error": [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
        }
    )
    data.to_csv(case_dir / "data.csv", index=False)
    (case_dir / "inject_time.txt").write_text("6\n", encoding="utf-8")
    if with_trace_summary:
        summary = {
            "available": True,
            "top_service_flow_roles": [
                {"service": "svcA", "incoming_edge_count": 1, "outgoing_edge_count": 1},
                {"service": "svcB", "incoming_edge_count": 1, "outgoing_edge_count": 0},
                {"service": "svcC", "incoming_edge_count": 0, "outgoing_edge_count": 1},
            ],
            "top_edge_changes": [
                {"src": "svcA", "dst": "svcB", "edge": "svcA->svcB", "p95_duration_ratio": 1.5},
                {"src": "svcC", "dst": "svcA", "edge": "svcC->svcA", "p95_duration_ratio": 1.2},
                {"src": "svcB", "dst": "svcC", "edge": "svcB->svcC", "p95_duration_ratio": 0.9},
            ],
        }
        (case_dir / "trace_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    if with_raw_traces:
        traces = pd.DataFrame(
            {
                "traceID": ["n1", "n1", "a1", "a1"],
                "spanID": ["1", "2", "3", "4"],
                "parentSpanID": [None, "1", None, "3"],
                "serviceName": ["svcA", "svcB", "svcA", "svcB"],
                "startTime": [1_000_000, 1_100_000, 7_000_000, 7_100_000],
                "startTimeMillis": [1_000, 1_100, 7_000, 7_100],
                "duration": [20_000, 40_000, 25_000, 80_000],
            }
        )
        traces.to_csv(case_dir / "traces.csv", index=False)
    return case_dir


def test_baseline_drift_materializes_benchmark_compatible_case(tmp_path: Path):
    source_root = tmp_path / "source"
    output_root = tmp_path / "shifted"
    source_case = _write_synthetic_case(source_root)

    manifest = materialize_shifted_dataset(
        source_root=source_root,
        output_root=output_root,
        spec=ShiftSpec("baseline_drift", severity=0.5, seed=11),
    )

    shifted_case = output_root / "svcA_cpu" / "1"
    original = pd.read_csv(source_case / "data.csv")
    shifted = pd.read_csv(shifted_case / "data.csv")

    assert manifest["cases"] == 1
    assert discover_case_dirs(output_root) == [shifted_case]
    assert (shifted_case / "inject_time.txt").read_text(encoding="utf-8") == "6\n"
    assert not shifted[["svcA_cpu", "svcB_latency"]].equals(original[["svcA_cpu", "svcB_latency"]])

    feature_frame = load_case_metric_feature_frame(shifted_case, dataset="re2-ob")
    assert not feature_frame.empty
    assert set(feature_frame["service"]) >= {"svcA", "svcB", "svcC"}


def test_topology_edge_drop_updates_trace_summary(tmp_path: Path):
    source_root = tmp_path / "source"
    output_root = tmp_path / "shifted"
    _write_synthetic_case(source_root, with_trace_summary=True)

    materialize_shifted_dataset(
        source_root=source_root,
        output_root=output_root,
        spec=ShiftSpec("topology_edge_drop", severity=0.5, seed=3),
    )

    shifted_case = output_root / "svcA_cpu" / "1"
    shifted_summary = json.loads((shifted_case / "trace_summary.json").read_text(encoding="utf-8"))
    case_manifest = json.loads((shifted_case / "shift_manifest.json").read_text(encoding="utf-8"))

    assert len(shifted_summary["top_edge_changes"]) == 1
    assert shifted_summary["distribution_shift"]["shift_type"] == "topology_edge_drop"
    assert case_manifest["original_edge_count"] == 3
    assert case_manifest["dropped_edges"] == 2


def test_traffic_level_shift_scales_load_metrics_across_full_timeline(tmp_path: Path):
    source_root = tmp_path / "source"
    output_root = tmp_path / "shifted"
    source_case = _write_synthetic_case(source_root)

    materialize_shifted_dataset(
        source_root=source_root,
        output_root=output_root,
        spec=ShiftSpec("traffic_low_to_high", severity=1.0, seed=5),
    )

    shifted_case = output_root / "svcA_cpu" / "1"
    original = pd.read_csv(source_case / "data.csv")
    shifted = pd.read_csv(shifted_case / "data.csv")
    case_manifest = json.loads((shifted_case / "shift_manifest.json").read_text(encoding="utf-8"))

    assert case_manifest["traffic_level_factor"] == 3.0
    assert case_manifest["traffic_scaled_columns"]["svcA_workload"] == 3.0
    assert case_manifest["traffic_scaled_columns"]["svcA_cpu"] > 1.0
    assert "svcB_error" not in case_manifest["changed_metric_columns"]
    assert shifted["svcB_error"].equals(original["svcB_error"])

    workload_ratio = shifted["svcA_workload"] / original["svcA_workload"]
    assert workload_ratio.nunique() == 1
    assert abs(float(workload_ratio.iloc[0]) - 3.0) < 1e-12
    expected = float(original["svcB_workload"].iloc[0]) * 3.0
    assert abs(float(shifted["svcB_workload"].iloc[0]) - expected) < 1e-12


def test_load_dependent_propagation_changes_topology_neighbors(tmp_path: Path):
    source_root = tmp_path / "source"
    output_root = tmp_path / "shifted"
    source_case = _write_synthetic_case(source_root, with_trace_summary=True)

    materialize_shifted_dataset(
        source_root=source_root,
        output_root=output_root,
        spec=ShiftSpec("load_dependent_propagation", severity=1.0, seed=5),
    )

    shifted_case = output_root / "svcA_cpu" / "1"
    original = pd.read_csv(source_case / "data.csv")
    shifted = pd.read_csv(shifted_case / "data.csv")
    case_manifest = json.loads((shifted_case / "shift_manifest.json").read_text(encoding="utf-8"))

    assert case_manifest["propagation_services"][0] == "svcB"
    assert case_manifest["propagation_fault_type_aware"] is True
    assert "_latency" in case_manifest["propagation_suffix_strength"]
    assert "_error" not in case_manifest["propagation_suffix_strength"]
    assert "svcB_latency" in case_manifest["propagation_changed_columns"]
    assert "svcB_error" not in case_manifest["propagation_changed_columns"]
    assert "svcA_cpu" in case_manifest["root_attenuated_columns"]

    normal = original["time"] < 6
    anomaly = ~normal
    original_root_jump = original.loc[anomaly, "svcA_cpu"].mean() - original.loc[normal, "svcA_cpu"].mean()
    shifted_root_jump = shifted.loc[anomaly, "svcA_cpu"].mean() - shifted.loc[normal, "svcA_cpu"].mean()
    pure_traffic_root_jump = original_root_jump * case_manifest["traffic_scaled_columns"]["svcA_cpu"]
    assert shifted_root_jump < pure_traffic_root_jump

    original_neighbor_jump = original.loc[anomaly, "svcB_latency"].mean() - original.loc[normal, "svcB_latency"].mean()
    shifted_neighbor_jump = shifted.loc[anomaly, "svcB_latency"].mean() - shifted.loc[normal, "svcB_latency"].mean()
    assert shifted_neighbor_jump > original_neighbor_jump


def test_load_propagation_builds_missing_trace_summary_from_raw_traces(tmp_path: Path):
    source_root = tmp_path / "source"
    output_root = tmp_path / "shifted"
    _write_synthetic_case(source_root, with_raw_traces=True)

    manifest = materialize_shifted_dataset(
        source_root=source_root,
        output_root=output_root,
        spec=ShiftSpec("load_dependent_propagation", severity=1.0, seed=5),
    )

    shifted_case = output_root / "svcA_cpu" / "1"
    case_manifest = json.loads((shifted_case / "shift_manifest.json").read_text(encoding="utf-8"))
    trace_summary = json.loads((shifted_case / "trace_summary.json").read_text(encoding="utf-8"))

    assert trace_summary["available"] is True
    assert case_manifest["trace_summary_source"] == "built_on_the_fly"
    assert case_manifest["trace_summary_available"] is True
    assert case_manifest["propagation_selection_basis"] == "root_adjacent_trace_edge"
    assert case_manifest["propagation_services"] == ["svcB"]
    assert manifest["propagation_audit"]["root_adjacent_trace_edge_cases"] == 1


def test_paired_shift_cross_validate_reports_top1_degradation():
    original_frame = pd.DataFrame(
        [
            {
                "case_key": "svcA_cpu/1",
                "root_service": "svcA",
                "fault_type": "cpu",
                "target_metric": "svcA_cpu",
                "metric": "svcA_cpu",
                "service": "svcA",
                "metric_final_score_heuristic": 2.0,
            },
            {
                "case_key": "svcA_cpu/1",
                "root_service": "svcA",
                "fault_type": "cpu",
                "target_metric": "svcA_cpu",
                "metric": "svcX_cpu",
                "service": "svcX",
                "metric_final_score_heuristic": 1.0,
            },
            {
                "case_key": "svcB_cpu/1",
                "root_service": "svcB",
                "fault_type": "cpu",
                "target_metric": "svcB_cpu",
                "metric": "svcB_cpu",
                "service": "svcB",
                "metric_final_score_heuristic": 2.0,
            },
            {
                "case_key": "svcB_cpu/1",
                "root_service": "svcB",
                "fault_type": "cpu",
                "target_metric": "svcB_cpu",
                "metric": "svcY_cpu",
                "service": "svcY",
                "metric_final_score_heuristic": 1.0,
            },
        ]
    )
    shifted_frame = original_frame.copy()
    shifted_frame["metric_final_score_heuristic"] = [1.0, 2.0, 1.0, 2.0]

    summary, records = paired_shift_cross_validate(
        original_frame=original_frame,
        shifted_frame=shifted_frame,
        train_fn=lambda _: {"model": ScoreColumnModel()},
    )

    assert len(records) == 4
    assert summary["original"]["metric_top1"] == 1.0
    assert summary["shifted"]["metric_top1"] == 0.0
    assert summary["delta_shifted_minus_original"]["metric_top1"] == -1.0
    assert summary["paired_flips"]["correct_to_wrong_count"] == 2
    assert summary["paired_flips"]["wrong_to_correct_count"] == 0
