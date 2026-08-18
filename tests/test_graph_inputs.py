"""Tests for cached topology graph inputs."""

import json
from pathlib import Path

import pandas as pd

from shift_rca.features.graph_inputs import (
    TOPOLOGY_GRAPH_COLUMN,
    append_topology_graph_inputs,
)


def test_append_topology_graph_inputs_is_label_independent(tmp_path: Path):
    case_dir = tmp_path / "svc_cpu" / "1"
    case_dir.mkdir(parents=True)
    (case_dir / "trace_summary.json").write_text(
        json.dumps(
            {
                "available": True,
                "services_in_window": ["caller", "svc"],
                "top_edge_changes": [
                    {
                        "src": "caller",
                        "dst": "svc",
                        "p95_duration_ratio": 3.0,
                        "call_rate_ratio": 0.8,
                        "severity_score": 2.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    first = pd.DataFrame(
        {
            "case_key": ["svc_cpu/1", "svc_cpu/1"],
            "service": ["svc", "caller"],
            "root_service": ["svc", "svc"],
            "exact_label_binary": [1, 0],
        }
    )
    second = first.assign(
        root_service=["caller", "caller"],
        exact_label_binary=[0, 1],
    )
    first_out, stats = append_topology_graph_inputs(
        first,
        graph_root=tmp_path,
    )
    second_out, _ = append_topology_graph_inputs(
        second,
        graph_root=tmp_path,
    )
    assert first_out[TOPOLOGY_GRAPH_COLUMN].equals(
        second_out[TOPOLOGY_GRAPH_COLUMN]
    )
    payload = json.loads(first_out.iloc[0][TOPOLOGY_GRAPH_COLUMN])
    assert payload["edges"][0]["src"] == "caller"
    assert payload["edges"][0]["dst"] == "svc"
    assert stats["available_cases"] == 1


def test_append_topology_graph_inputs_handles_missing_cache(tmp_path: Path):
    frame = pd.DataFrame(
        {"case_key": ["svc_cpu/1"], "service": ["svc"]}
    )
    output, stats = append_topology_graph_inputs(
        frame,
        graph_root=tmp_path,
    )
    payload = json.loads(output.iloc[0][TOPOLOGY_GRAPH_COLUMN])
    assert payload["available"] is False
    assert payload["nodes"] == ["svc"]
    assert stats["available_cases"] == 0
