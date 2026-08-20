"""Tests for the directed topology-aware candidate ranker."""

import json

import numpy as np
import pandas as pd

from shift_rca.models.hierarchical import (
    GRAPH_MODES,
    GraphRankerConfig,
    _decode_graph,
    _service_topology_features,
    fine_tune_graph_ranker,
    graph_parameter_count,
    train_graph_ranker,
)
from shift_rca.features.schema import (
    CURATED_RERANKER_FEATURE_COLUMNS,
)
from shift_rca.features.graph_inputs import TOPOLOGY_GRAPH_COLUMN


def _frame(values: tuple[float, float]) -> pd.DataFrame:
    rows = []
    for index in range(4):
        root = f"svc{index}"
        other = f"other{index}"
        payload = json.dumps(
            {
                "available": True,
                "nodes": [root, other, "frontend"],
                "edges": [
                    {
                        "src": "frontend",
                        "dst": root,
                        "p95_duration_ratio": 3.0,
                        "call_rate_ratio": 1.0,
                        "severity_score": 2.0,
                    },
                    {
                        "src": root,
                        "dst": other,
                        "p95_duration_ratio": 1.2,
                        "call_rate_ratio": 0.9,
                        "severity_score": 0.2,
                    },
                ],
            }
        )
        common = {
            column: 0.0 for column in CURATED_RERANKER_FEATURE_COLUMNS
        }
        for label, value, service in (
            (1, values[0], root),
            (0, values[1], other),
        ):
            rows.append(
                {
                    **common,
                    "case_key": f"{root}_cpu/1",
                    "root_service": root,
                    "fault_type": "cpu",
                    "metric": f"{service}_cpu",
                    "service": service,
                    "metric_family": "cpu",
                    "exact_label_binary": label,
                    "service_score_norm": value,
                    TOPOLOGY_GRAPH_COLUMN: payload,
                }
            )
    return pd.DataFrame(rows)


def test_graph_ranker_trains_and_scores_both_graph_modes():
    frame = _frame((1.0, 0.0))
    for mode in GRAPH_MODES:
        config = GraphRankerConfig(
            graph_mode=mode,
            epochs=2,
            dropout=0.0,
            seed=5,
        )
        result = train_graph_ranker(frame, config)
        scores = result["model"].score_frame(frame)
        assert len(scores) == len(frame)
        assert np.isfinite(scores).all()
        assert result["pair_count"] == 4
        assert graph_parameter_count(config) > 0
        if mode == "gated_observed":
            assert "edge_gate_layer_0" in result
            assert "edge_gate_layer_1" in result


def test_graph_ranker_fine_tune_updates_with_replay():
    original = _frame((1.0, 0.0))
    shifted = _frame((0.0, 1.0))
    base = train_graph_ranker(
        original,
        GraphRankerConfig(epochs=1, dropout=0.0, seed=3),
    )["model"]
    updated = fine_tune_graph_ranker(
        base,
        shifted,
        config=GraphRankerConfig(epochs=1, dropout=0.0, seed=4),
        original_replay_frame=original,
        replay_weight=0.5,
    )
    assert updated["shift_case_count"] == 4
    assert updated["replay_case_count"] == 4
    assert any(
        not np.array_equal(
            base.state_dict[key],
            updated["model"].state_dict[key],
        )
        for key in base.state_dict
    )


def test_graph_controls_preserve_attributes_or_remove_edges():
    case = _frame((1.0, 0.0))
    case = case[case["case_key"] == "svc0_cpu/1"].reset_index(drop=True)
    observed_index, observed_features, observed_nodes = _decode_graph(
        case,
        graph_mode="observed",
        shuffle_seed=13,
    )
    shuffled_index, shuffled_features, shuffled_nodes = _decode_graph(
        case,
        graph_mode="shuffled",
        shuffle_seed=13,
    )
    no_edge_index, no_edge_features, no_edge_nodes = _decode_graph(
        case,
        graph_mode="no_edges",
        shuffle_seed=13,
    )
    gated_index, gated_features, gated_nodes = _decode_graph(
        case,
        graph_mode="gated_observed",
        shuffle_seed=13,
    )
    assert observed_nodes == shuffled_nodes == no_edge_nodes == gated_nodes
    assert observed_index.shape == shuffled_index.shape
    assert not np.array_equal(observed_index, shuffled_index)
    assert np.array_equal(observed_features, shuffled_features)
    assert np.array_equal(observed_index, gated_index)
    assert np.array_equal(observed_features, gated_features)
    assert no_edge_index.shape == (2, 0)
    assert no_edge_features.shape == (0, 3)


def test_graph_ranker_supports_component_ablation_and_listwise_loss():
    frame = _frame((1.0, 0.0))
    configs = (
        GraphRankerConfig(
            graph_mode="no_edges",
            service_pooling="mean",
            include_global_context=False,
            include_presence_feature=False,
            include_trace_nodes=False,
            epochs=1,
            dropout=0.0,
            seed=8,
        ),
        GraphRankerConfig(
            graph_mode="no_edges",
            graph_layers=0,
            include_service_context=False,
            include_global_context=False,
            include_trace_nodes=False,
            training_loss="listwise",
            epochs=1,
            dropout=0.0,
            seed=9,
        ),
    )
    counts = []
    for config in configs:
        result = train_graph_ranker(frame, config)
        scores = result["model"].score_frame(frame)
        assert np.isfinite(scores).all()
        counts.append(graph_parameter_count(config))
    assert counts[0] != counts[1]


def test_candidate_only_nodes_ignore_trace_only_services():
    case = _frame((1.0, 0.0))
    case = case[case["case_key"] == "svc0_cpu/1"].reset_index(drop=True)
    _, _, trace_nodes = _decode_graph(
        case,
        graph_mode="no_edges",
        shuffle_seed=13,
        include_trace_nodes=True,
    )
    _, _, candidate_nodes = _decode_graph(
        case,
        graph_mode="no_edges",
        shuffle_seed=13,
        include_trace_nodes=False,
    )
    assert "frontend" in trace_nodes
    assert "frontend" not in candidate_nodes


def test_topology_branch_builds_directional_label_free_features():
    case = _frame((1.0, 0.0))
    case = case[case["case_key"] == "svc0_cpu/1"].reset_index(drop=True)
    _, _, node_names = _decode_graph(
        case,
        graph_mode="no_edges",
        shuffle_seed=13,
        include_trace_nodes=False,
    )
    first = _service_topology_features(case, node_names)
    relabeled = case.assign(
        root_service="other0",
        exact_label_binary=[0, 1],
    )
    second = _service_topology_features(relabeled, node_names)

    root = node_names.index("svc0")
    other = node_names.index("other0")
    assert np.array_equal(first, second)
    assert first.shape == (2, 8)
    assert first[root, 0] > 0.0
    assert first[root, 1] > 0.0
    assert first[root, 6] > first[root, 7]
    assert first[other, 0] > 0.0


def test_topology_branch_trains_without_graph_message_passing():
    frame = _frame((1.0, 0.0))
    baseline_config = GraphRankerConfig(
        graph_mode="no_edges",
        include_trace_nodes=False,
        epochs=1,
        dropout=0.0,
        seed=12,
    )
    topology_config = GraphRankerConfig(
        graph_mode="no_edges",
        include_trace_nodes=False,
        include_topology_branch=True,
        topology_hidden_dim=8,
        epochs=1,
        dropout=0.0,
        seed=12,
    )
    result = train_graph_ranker(frame, topology_config)
    model = result["model"]
    scores = model.score_frame(frame)

    assert np.isfinite(scores).all()
    assert model.graph_mode == "no_edges"
    assert model.include_topology_branch is True
    assert model.topology_hidden_dim == 8
    assert graph_parameter_count(topology_config) > graph_parameter_count(
        baseline_config
    )
