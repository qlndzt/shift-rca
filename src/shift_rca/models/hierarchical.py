"""Directed graph encoder for topology-aware RCA candidate ranking."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from shift_rca.features.schema import CURATED_RERANKER_FEATURE_COLUMNS
from shift_rca.models.pairwise import (
    _build_feature_matrix,
    _standardize_with_stats,
    build_hard_pairs,
)
from shift_rca.features.graph_inputs import TOPOLOGY_GRAPH_COLUMN


GRAPH_MODES = ("observed", "shuffled", "no_edges", "gated_observed")
SERVICE_POOLING_MODES = ("mean_max", "mean", "max")
TRAINING_LOSSES = ("pairwise", "listwise")
TOPOLOGY_FEATURE_NAMES = (
    "incoming_degree_norm",
    "outgoing_degree_norm",
    "incoming_latency_excess",
    "outgoing_latency_excess",
    "incoming_call_rate_change",
    "outgoing_call_rate_change",
    "incoming_severity",
    "outgoing_severity",
)


@dataclass
class GraphRankerConfig:
    """Training and architecture options for the directed graph ranker."""

    graph_mode: str = "observed"
    feature_columns: tuple[str, ...] = CURATED_RERANKER_FEATURE_COLUMNS
    hidden_dim: int = 16
    graph_layers: int = 2
    service_pooling: str = "mean_max"
    include_presence_feature: bool = True
    include_candidate_context: bool = True
    include_service_context: bool = True
    include_global_context: bool = True
    include_trace_nodes: bool = True
    include_topology_branch: bool = False
    topology_hidden_dim: int = 8
    training_loss: str = "pairwise"
    epochs: int = 5
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    pairs_per_batch: int = 256
    margin: float = 1.0
    dropout: float = 0.1
    pair_weights: dict[str, float] = field(
        default_factory=lambda: {
            "same_service": 2.0,
            "propagated_latency": 1.5,
            "other": 1.0,
        }
    )
    graph_shuffle_seed: int = 313
    seed: int = 17
    device: str = "cpu"


class _DirectedGraphSAGELayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        edge_dim: int,
        dropout: float,
        *,
        gated_residual: bool,
    ):
        super().__init__()
        self.gated_residual = gated_residual
        self.self_projection = nn.Linear(hidden_dim, hidden_dim)
        self.incoming_projection = nn.Linear(hidden_dim, hidden_dim)
        self.outgoing_projection = nn.Linear(hidden_dim, hidden_dim)
        self.edge_gate = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        if gated_residual:
            self.edge_residual_gate = nn.Parameter(torch.zeros(()))
        else:
            self.register_parameter("edge_residual_gate", None)

    def forward(
        self,
        nodes: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> torch.Tensor:
        incoming = torch.zeros_like(nodes)
        outgoing = torch.zeros_like(nodes)
        incoming_count = torch.zeros(
            (nodes.shape[0], 1),
            dtype=nodes.dtype,
            device=nodes.device,
        )
        outgoing_count = torch.zeros_like(incoming_count)
        if edge_index.numel():
            src, dst = edge_index
            gates = 2.0 * self.edge_gate(edge_features)
            incoming.index_add_(0, dst, nodes.index_select(0, src) * gates)
            outgoing.index_add_(0, src, nodes.index_select(0, dst) * gates)
            ones = torch.ones_like(gates)
            incoming_count.index_add_(0, dst, ones)
            outgoing_count.index_add_(0, src, ones)
        incoming = incoming / incoming_count.clamp_min(1.0)
        outgoing = outgoing / outgoing_count.clamp_min(1.0)
        self_update = self.self_projection(nodes)
        edge_update = (
            self.incoming_projection(incoming)
            + self.outgoing_projection(outgoing)
        )
        if self.gated_residual:
            if edge_index.numel():
                updated = (
                    self_update
                    + torch.tanh(self.edge_residual_gate) * edge_update
                )
            else:
                updated = self_update
        else:
            updated = self_update + edge_update
        return self.norm(nodes + self.dropout(torch.relu(updated)))


class _DirectedGraphSAGENet(nn.Module):
    """Candidate scorer with service pooling and directed graph messages."""

    def __init__(
        self,
        n_features: int,
        hidden_dim: int,
        graph_layers: int,
        dropout: float,
        *,
        gated_residual: bool,
        service_pooling: str,
        include_presence_feature: bool,
        include_candidate_context: bool,
        include_service_context: bool,
        include_global_context: bool,
        include_topology_branch: bool,
        topology_hidden_dim: int,
    ):
        super().__init__()
        self.service_pooling = service_pooling
        self.include_presence_feature = include_presence_feature
        self.include_candidate_context = include_candidate_context
        self.include_service_context = include_service_context
        self.include_global_context = include_global_context
        self.include_topology_branch = include_topology_branch
        self.needs_service_nodes = (
            include_service_context or include_global_context
        )
        self.candidate_projection = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.ReLU(),
        )
        if include_topology_branch:
            self.topology_encoder = nn.Sequential(
                nn.Linear(len(TOPOLOGY_FEATURE_NAMES), topology_hidden_dim),
                nn.ReLU(),
            )
            self.candidate_fusion = nn.Sequential(
                nn.Linear(hidden_dim + topology_hidden_dim, hidden_dim),
                nn.ReLU(),
            )
        else:
            self.topology_encoder = None
            self.candidate_fusion = None
        if self.needs_service_nodes:
            pooled_blocks = 2 if service_pooling == "mean_max" else 1
            node_input_dim = hidden_dim * pooled_blocks
            if include_presence_feature:
                node_input_dim += 1
            if include_topology_branch:
                node_input_dim += topology_hidden_dim
            self.node_projection = nn.Sequential(
                nn.Linear(node_input_dim, hidden_dim),
                nn.ReLU(),
            )
            self.layers = nn.ModuleList(
                _DirectedGraphSAGELayer(
                    hidden_dim,
                    3,
                    dropout,
                    gated_residual=gated_residual,
                )
                for _ in range(graph_layers)
            )
        else:
            self.node_projection = None
            self.layers = nn.ModuleList()
        head_blocks = sum(
            (
                include_candidate_context,
                include_service_context,
                include_global_context,
            )
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * head_blocks, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        features: torch.Tensor,
        candidate_nodes: torch.Tensor,
        topology_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
        node_count: int,
    ) -> torch.Tensor:
        candidates = self.candidate_projection(features)
        topology_context = None
        if self.include_topology_branch:
            topology_context = self.topology_encoder(topology_features)
            candidate_topology = topology_context.index_select(
                0,
                candidate_nodes,
            )
            candidates = self.candidate_fusion(
                torch.cat((candidates, candidate_topology), dim=-1)
            )
        contexts = []
        if self.include_candidate_context:
            contexts.append(candidates)
        if not self.needs_service_nodes:
            return self.head(torch.cat(contexts, dim=-1)).squeeze(-1)

        node_mean = torch.zeros(
            (node_count, candidates.shape[1]),
            dtype=candidates.dtype,
            device=candidates.device,
        )
        node_mean.index_add_(0, candidate_nodes, candidates)
        counts = torch.zeros(
            (node_count, 1),
            dtype=candidates.dtype,
            device=candidates.device,
        )
        counts.index_add_(
            0,
            candidate_nodes,
            torch.ones(
                (len(candidate_nodes), 1),
                dtype=candidates.dtype,
                device=candidates.device,
            ),
        )
        node_mean = node_mean / counts.clamp_min(1.0)
        node_max_rows = []
        for node_index in range(node_count):
            mask = candidate_nodes == node_index
            node_max_rows.append(
                candidates[mask].max(dim=0).values
                if bool(mask.any())
                else torch.zeros_like(candidates[0])
            )
        node_max = torch.stack(node_max_rows)
        presence = counts.gt(0).to(candidates.dtype)
        pooled = []
        if self.service_pooling in ("mean_max", "mean"):
            pooled.append(node_mean)
        if self.service_pooling in ("mean_max", "max"):
            pooled.append(node_max)
        if self.include_presence_feature:
            pooled.append(presence)
        if topology_context is not None:
            pooled.append(topology_context)
        nodes = self.node_projection(torch.cat(pooled, dim=-1))
        for layer in self.layers:
            nodes = layer(nodes, edge_index, edge_features)
        if self.include_service_context:
            contexts.append(nodes.index_select(0, candidate_nodes))
        if self.include_global_context:
            contexts.append(
                nodes.mean(dim=0, keepdim=True).expand(len(candidates), -1)
            )
        return self.head(torch.cat(contexts, dim=-1)).squeeze(-1)


def _validate_config(config: GraphRankerConfig) -> None:
    if config.graph_mode not in GRAPH_MODES:
        raise ValueError(f"graph_mode must be one of {GRAPH_MODES}")
    if config.service_pooling not in SERVICE_POOLING_MODES:
        raise ValueError(
            f"service_pooling must be one of {SERVICE_POOLING_MODES}"
        )
    if config.training_loss not in TRAINING_LOSSES:
        raise ValueError(f"training_loss must be one of {TRAINING_LOSSES}")
    if config.topology_hidden_dim <= 0:
        raise ValueError("topology_hidden_dim must be positive")
    if not any(
        (
            config.include_candidate_context,
            config.include_service_context,
            config.include_global_context,
        )
    ):
        raise ValueError("at least one scoring context must be enabled")


def _build_net(config: GraphRankerConfig) -> nn.Module:
    _validate_config(config)
    return _DirectedGraphSAGENet(
        len(config.feature_columns),
        config.hidden_dim,
        config.graph_layers,
        config.dropout,
        gated_residual=config.graph_mode == "gated_observed",
        service_pooling=config.service_pooling,
        include_presence_feature=config.include_presence_feature,
        include_candidate_context=config.include_candidate_context,
        include_service_context=config.include_service_context,
        include_global_context=config.include_global_context,
        include_topology_branch=config.include_topology_branch,
        topology_hidden_dim=config.topology_hidden_dim,
    )


def graph_parameter_count(config: GraphRankerConfig) -> int:
    return int(
        sum(
            parameter.numel()
            for parameter in _build_net(config).parameters()
            if parameter.requires_grad
        )
    )


def _stable_rng(case_key: str, seed: int) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{case_key}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _edge_feature(row: dict[str, Any]) -> list[float]:
    def safe_log_ratio(value: Any) -> float:
        try:
            numeric = max(float(value), 1e-6)
        except (TypeError, ValueError):
            numeric = 1.0
        return float(np.clip(math.log(numeric) / 4.0, -1.0, 1.0))

    try:
        severity = max(float(row.get("severity_score", 0.0)), 0.0)
    except (TypeError, ValueError):
        severity = 0.0
    return [
        safe_log_ratio(row.get("p95_duration_ratio", 1.0)),
        safe_log_ratio(row.get("call_rate_ratio", 1.0)),
        float(np.clip(math.log1p(severity) / 4.0, 0.0, 1.0)),
    ]


def _graph_payload(case_rows: pd.DataFrame) -> dict[str, Any]:
    raw = (
        str(case_rows.iloc[0].get(TOPOLOGY_GRAPH_COLUMN, "") or "")
        if not case_rows.empty
        else ""
    )
    try:
        payload = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _service_topology_features(
    case_rows: pd.DataFrame,
    node_names: list[str],
) -> np.ndarray:
    """Build label-free directional topology features for each service node."""
    payload = _graph_payload(case_rows)
    edges = [
        row
        for row in payload.get("edges") or []
        if row.get("src") and row.get("dst") and row["src"] != row["dst"]
    ]
    all_nodes = set(node_names)
    all_nodes.update(
        str(service)
        for service in payload.get("nodes") or []
        if service
    )
    for row in edges:
        all_nodes.update((str(row["src"]), str(row["dst"])))
    degree_scale = float(max(len(all_nodes) - 1, 1))
    node_indices = {node: index for index, node in enumerate(node_names)}
    features = np.zeros(
        (len(node_names), len(TOPOLOGY_FEATURE_NAMES)),
        dtype=np.float32,
    )
    for row in edges:
        src = str(row["src"])
        dst = str(row["dst"])
        latency, call_rate, severity = _edge_feature(row)
        latency_excess = max(float(latency), 0.0)
        call_rate_change = abs(float(call_rate))
        if dst in node_indices:
            index = node_indices[dst]
            features[index, 0] += np.float32(1.0 / degree_scale)
            features[index, 2] = max(features[index, 2], latency_excess)
            features[index, 4] = max(features[index, 4], call_rate_change)
            features[index, 6] = max(features[index, 6], severity)
        if src in node_indices:
            index = node_indices[src]
            features[index, 1] += np.float32(1.0 / degree_scale)
            features[index, 3] = max(features[index, 3], latency_excess)
            features[index, 5] = max(features[index, 5], call_rate_change)
            features[index, 7] = max(features[index, 7], severity)
    return np.clip(features, 0.0, 1.0).astype(np.float32)


def _decode_graph(
    case_rows: pd.DataFrame,
    *,
    graph_mode: str,
    shuffle_seed: int,
    include_trace_nodes: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    payload = _graph_payload(case_rows)
    nodes = set(
        case_rows["service"].fillna("").astype(str).tolist()
    )
    nodes.discard("")
    if include_trace_nodes:
        nodes.update(
            str(service)
            for service in payload.get("nodes") or []
            if service
        )
    edges = [
        row
        for row in payload.get("edges") or []
        if row.get("src") and row.get("dst") and row["src"] != row["dst"]
    ]
    if graph_mode == "no_edges":
        edges = []
    if include_trace_nodes:
        for row in edges:
            nodes.update((str(row["src"]), str(row["dst"])))
    node_names = sorted(nodes)
    if not node_names:
        raise ValueError("case has no candidate services")

    endpoint_map = {node: node for node in node_names}
    if graph_mode == "shuffled" and len(node_names) > 1:
        shuffled = list(
            _stable_rng(
                str(case_rows.iloc[0].get("case_key", "case")),
                shuffle_seed,
            ).permutation(node_names)
        )
        if shuffled == node_names:
            shuffled = shuffled[1:] + shuffled[:1]
        endpoint_map = dict(zip(node_names, shuffled, strict=True))

    node_indices = {node: index for index, node in enumerate(node_names)}
    edge_pairs: list[list[int]] = []
    edge_features: list[list[float]] = []
    seen: set[tuple[int, int]] = set()
    for row in edges:
        if str(row["src"]) not in endpoint_map or str(row["dst"]) not in endpoint_map:
            continue
        src = endpoint_map[str(row["src"])]
        dst = endpoint_map[str(row["dst"])]
        pair = (node_indices[src], node_indices[dst])
        if pair[0] == pair[1] or pair in seen:
            continue
        seen.add(pair)
        edge_pairs.append([pair[0], pair[1]])
        edge_features.append(_edge_feature(row))
    edge_index = (
        np.asarray(edge_pairs, dtype=np.int64).T
        if edge_pairs
        else np.empty((2, 0), dtype=np.int64)
    )
    edge_array = (
        np.asarray(edge_features, dtype=np.float32)
        if edge_features
        else np.empty((0, 3), dtype=np.float32)
    )
    return edge_index, edge_array, node_names


@dataclass
class GraphRankerModel:
    """Serializable topology-aware candidate ranker."""

    graph_mode: str
    feature_columns: tuple[str, ...]
    hidden_dim: int
    graph_layers: int
    dropout: float
    graph_shuffle_seed: int
    service_pooling: str
    include_presence_feature: bool
    include_candidate_context: bool
    include_service_context: bool
    include_global_context: bool
    include_trace_nodes: bool
    include_topology_branch: bool
    topology_hidden_dim: int
    state_dict: dict[str, Any]
    feature_means: list[float]
    feature_stds: list[float]

    def _config(self) -> GraphRankerConfig:
        return GraphRankerConfig(
            graph_mode=self.graph_mode,
            feature_columns=self.feature_columns,
            hidden_dim=self.hidden_dim,
            graph_layers=self.graph_layers,
            dropout=self.dropout,
            graph_shuffle_seed=self.graph_shuffle_seed,
            service_pooling=self.service_pooling,
            include_presence_feature=self.include_presence_feature,
            include_candidate_context=self.include_candidate_context,
            include_service_context=self.include_service_context,
            include_global_context=self.include_global_context,
            include_trace_nodes=self.include_trace_nodes,
            include_topology_branch=self.include_topology_branch,
            topology_hidden_dim=self.topology_hidden_dim,
        )

    def _build_net(self) -> nn.Module:
        net = _build_net(self._config())
        net.load_state_dict(
            {key: torch.tensor(value) for key, value in self.state_dict.items()}
        )
        net.eval()
        return net

    def score_frame(self, frame: pd.DataFrame) -> pd.Series:
        if frame.empty:
            return pd.Series([], index=frame.index, dtype=float)
        output = pd.Series(index=frame.index, dtype=float)
        net = self._build_net()
        groups = (
            frame.groupby("case_key", sort=False)
            if "case_key" in frame.columns
            else [("case", frame)]
        )
        with torch.no_grad():
            for _, case_rows in groups:
                prepared = _prepare_case(
                    case_rows,
                    feature_columns=self.feature_columns,
                    feature_means=self.feature_means,
                    feature_stds=self.feature_stds,
                    graph_mode=self.graph_mode,
                    graph_shuffle_seed=self.graph_shuffle_seed,
                    include_trace_nodes=self.include_trace_nodes,
                )
                scores = net(*prepared["network_inputs"])
                output.loc[case_rows.index] = scores.cpu().numpy().astype(float)
        return output

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": "directed_graphsage_pairwise_ranker",
            "graph_mode": self.graph_mode,
            "feature_columns": list(self.feature_columns),
            "hidden_dim": self.hidden_dim,
            "graph_layers": self.graph_layers,
            "dropout": self.dropout,
            "graph_shuffle_seed": self.graph_shuffle_seed,
            "service_pooling": self.service_pooling,
            "include_presence_feature": self.include_presence_feature,
            "include_candidate_context": self.include_candidate_context,
            "include_service_context": self.include_service_context,
            "include_global_context": self.include_global_context,
            "include_trace_nodes": self.include_trace_nodes,
            "include_topology_branch": self.include_topology_branch,
            "topology_hidden_dim": self.topology_hidden_dim,
            "state_dict": {
                key: value.tolist() for key, value in self.state_dict.items()
            },
            "feature_means": list(self.feature_means),
            "feature_stds": list(self.feature_stds),
        }


def _validate_frame(frame: pd.DataFrame, name: str) -> None:
    required = {
        "case_key",
        "exact_label_binary",
        "service",
        "root_service",
        "metric_family",
        TOPOLOGY_GRAPH_COLUMN,
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{name} missing required columns: {sorted(missing)}")


def _prepare_case(
    case_rows: pd.DataFrame,
    *,
    feature_columns: tuple[str, ...],
    feature_means: list[float],
    feature_stds: list[float],
    graph_mode: str,
    graph_shuffle_seed: int,
    include_trace_nodes: bool,
) -> dict[str, Any]:
    indexed = case_rows.reset_index(drop=True)
    features = _standardize_with_stats(
        indexed,
        feature_columns,
        feature_means,
        feature_stds,
    )
    edge_index, edge_features, node_names = _decode_graph(
        indexed,
        graph_mode=graph_mode,
        shuffle_seed=graph_shuffle_seed,
        include_trace_nodes=include_trace_nodes,
    )
    node_indices = {node: index for index, node in enumerate(node_names)}
    candidate_nodes = np.asarray(
        [node_indices[str(service)] for service in indexed["service"]],
        dtype=np.int64,
    )
    topology_features = _service_topology_features(indexed, node_names)
    pairs = build_hard_pairs(indexed)
    return {
        "rows": len(indexed),
        "pairs": pairs,
        "network_inputs": (
            torch.from_numpy(features),
            torch.from_numpy(candidate_nodes),
            torch.from_numpy(topology_features),
            torch.from_numpy(edge_index),
            torch.from_numpy(edge_features),
            len(node_names),
        ),
    }


def _fit_graph_ranker(
    *,
    frames_with_source: list[tuple[pd.DataFrame, str, float]],
    config: GraphRankerConfig,
    feature_means: list[float],
    feature_stds: list[float],
    initial_model: GraphRankerModel | None,
) -> dict[str, Any]:
    prepared_cases: list[dict[str, Any]] = []
    train_rows = 0
    for frame, source, source_weight in frames_with_source:
        if frame is None or frame.empty or source_weight <= 0:
            continue
        for _, case_rows in frame.groupby("case_key", sort=False):
            prepared = _prepare_case(
                case_rows,
                feature_columns=config.feature_columns,
                feature_means=feature_means,
                feature_stds=feature_stds,
                graph_mode=config.graph_mode,
                graph_shuffle_seed=config.graph_shuffle_seed,
                include_trace_nodes=config.include_trace_nodes,
            )
            if not prepared["pairs"]:
                continue
            prepared["source"] = source
            prepared["source_weight"] = float(source_weight)
            prepared_cases.append(prepared)
            train_rows += prepared["rows"]
    if not prepared_cases:
        raise ValueError("no training pairs constructed")

    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    device = torch.device(config.device)
    net = (
        initial_model._build_net()
        if initial_model is not None
        else _build_net(config)
    ).to(device)
    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )

    last_loss = 0.0
    for _ in range(int(config.epochs)):
        net.train()
        permutation = rng.permutation(len(prepared_cases))
        epoch_loss = 0.0
        epoch_seen = 0
        start = 0
        while start < len(prepared_cases):
            batch: list[dict[str, Any]] = []
            pair_count = 0
            while (
                start < len(prepared_cases)
                and (not batch or pair_count < int(config.pairs_per_batch))
            ):
                case = prepared_cases[int(permutation[start])]
                batch.append(case)
                pair_count += len(case["pairs"])
                start += 1
            numerator = torch.zeros((), device=device)
            denominator = torch.zeros((), device=device)
            for case in batch:
                inputs = tuple(
                    value.to(device) if isinstance(value, torch.Tensor) else value
                    for value in case["network_inputs"]
                )
                scores = net(*inputs)
                positives = torch.tensor(
                    [pair[0] for pair in case["pairs"]],
                    dtype=torch.long,
                    device=device,
                )
                negatives = torch.tensor(
                    [pair[1] for pair in case["pairs"]],
                    dtype=torch.long,
                    device=device,
                )
                weights = torch.tensor(
                    [
                        config.pair_weights.get(pair[2], 1.0)
                        * case["source_weight"]
                        for pair in case["pairs"]
                    ],
                    dtype=torch.float32,
                    device=device,
                )
                if config.training_loss == "pairwise":
                    losses = torch.clamp(
                        float(config.margin)
                        - scores.index_select(0, positives)
                        + scores.index_select(0, negatives),
                        min=0.0,
                    )
                    numerator = numerator + (losses * weights).sum()
                    denominator = denominator + weights.sum()
                else:
                    target = positives[0]
                    case_weight = torch.tensor(
                        float(case["source_weight"]),
                        dtype=torch.float32,
                        device=device,
                    )
                    numerator = numerator + (
                        -torch.log_softmax(scores, dim=0)[target] * case_weight
                    )
                    denominator = denominator + case_weight
            loss = numerator / (denominator + 1e-8)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * pair_count
            epoch_seen += pair_count
        last_loss = epoch_loss / max(epoch_seen, 1)

    net.eval()
    model = GraphRankerModel(
        graph_mode=config.graph_mode,
        feature_columns=tuple(config.feature_columns),
        hidden_dim=int(config.hidden_dim),
        graph_layers=int(config.graph_layers),
        dropout=float(config.dropout),
        graph_shuffle_seed=int(config.graph_shuffle_seed),
        service_pooling=config.service_pooling,
        include_presence_feature=bool(config.include_presence_feature),
        include_candidate_context=bool(config.include_candidate_context),
        include_service_context=bool(config.include_service_context),
        include_global_context=bool(config.include_global_context),
        include_trace_nodes=bool(config.include_trace_nodes),
        include_topology_branch=bool(config.include_topology_branch),
        topology_hidden_dim=int(config.topology_hidden_dim),
        state_dict={
            key: value.detach().cpu().numpy()
            for key, value in net.state_dict().items()
        },
        feature_means=list(feature_means),
        feature_stds=list(feature_stds),
    )
    source_counts = {
        source: sum(case["source"] == source for case in prepared_cases)
        for source in ("original", "shifted", "replay")
    }
    result = {
        "model": model,
        "train_rows": int(train_rows),
        "train_cases": int(len(prepared_cases)),
        "pair_count": int(
            sum(len(case["pairs"]) for case in prepared_cases)
        ),
        "original_case_count": int(source_counts["original"]),
        "shift_case_count": int(source_counts["shifted"]),
        "replay_case_count": int(source_counts["replay"]),
        "final_epoch_mean_loss": float(last_loss),
    }
    for layer_index, layer in enumerate(net.layers):
        if layer.edge_residual_gate is not None:
            result[f"edge_gate_layer_{layer_index}"] = float(
                torch.tanh(layer.edge_residual_gate).detach().cpu().item()
            )
    return result


def train_graph_ranker(
    feature_frame: pd.DataFrame,
    config: GraphRankerConfig,
) -> dict[str, Any]:
    """Train the graph ranker on original labeled cases."""
    _validate_config(config)
    if feature_frame.empty:
        raise ValueError("feature_frame is empty")
    _validate_frame(feature_frame, "feature_frame")
    _, means, stds = _build_feature_matrix(
        feature_frame,
        config.feature_columns,
    )
    return _fit_graph_ranker(
        frames_with_source=[(feature_frame, "original", 1.0)],
        config=config,
        feature_means=means.tolist(),
        feature_stds=stds.tolist(),
        initial_model=None,
    )


def fine_tune_graph_ranker(
    current_model: GraphRankerModel,
    shifted_labeled_frame: pd.DataFrame,
    *,
    config: GraphRankerConfig,
    original_replay_frame: pd.DataFrame | None = None,
    replay_weight: float = 0.5,
) -> dict[str, Any]:
    """Continue graph-ranker training on shifted labels and original replay."""
    if shifted_labeled_frame.empty:
        return {
            "model": current_model,
            "train_rows": 0,
            "train_cases": 0,
            "pair_count": 0,
            "original_case_count": 0,
            "shift_case_count": 0,
            "replay_case_count": 0,
            "final_epoch_mean_loss": 0.0,
        }
    _validate_frame(shifted_labeled_frame, "shifted_labeled_frame")
    if original_replay_frame is not None and not original_replay_frame.empty:
        _validate_frame(original_replay_frame, "original_replay_frame")
    if config.graph_mode != current_model.graph_mode:
        raise ValueError("fine-tune graph_mode must match current_model")
    if tuple(config.feature_columns) != tuple(current_model.feature_columns):
        raise ValueError("fine-tune feature columns must match current_model")
    architecture_fields = (
        "graph_layers",
        "service_pooling",
        "include_presence_feature",
        "include_candidate_context",
        "include_service_context",
        "include_global_context",
        "include_trace_nodes",
        "include_topology_branch",
        "topology_hidden_dim",
    )
    for field_name in architecture_fields:
        if getattr(config, field_name) != getattr(current_model, field_name):
            raise ValueError(
                f"fine-tune {field_name} must match current_model"
            )
    frames = [(shifted_labeled_frame, "shifted", 1.0)]
    if original_replay_frame is not None:
        frames.append((original_replay_frame, "replay", replay_weight))
    return _fit_graph_ranker(
        frames_with_source=frames,
        config=config,
        feature_means=current_model.feature_means,
        feature_stds=current_model.feature_stds,
        initial_model=current_model,
    )
