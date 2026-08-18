"""Pairwise margin ranker for the RCA evidence selector.

Trains a small MLP with explicit hard-pair categories — same-service negatives,
propagated-latency negatives, other negatives — to address the failure modes
documented in `STATUS.md` (mem vs cpu confusion, propagated latency outranking root).

The model exposes `score_frame(df) -> pd.Series` so it slots into the existing
CV scaffolding via `cross_validate_with_train_fn`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from shift_rca.features.schema import DEFAULT_RERANKER_FEATURE_COLUMNS
from shift_rca.evaluation.ranking import cross_validate_with_train_fn


PAIR_TYPES = ("same_service", "propagated_latency", "other")


@dataclass
class PairwiseRankerConfig:
    """Training options for the pairwise margin ranker."""

    feature_columns: tuple[str, ...] = DEFAULT_RERANKER_FEATURE_COLUMNS
    hidden_dim: int = 32
    epochs: int = 40
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    margin: float = 1.0
    dropout: float = 0.1
    pair_weights: dict[str, float] = field(
        default_factory=lambda: {"same_service": 2.0, "propagated_latency": 1.5, "other": 1.0}
    )
    seed: int = 7
    device: str = "cpu"


class _RankerNet(nn.Module):
    """Two-layer MLP that scores one feature vector to one scalar."""

    def __init__(self, n_features: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x).squeeze(-1)


@dataclass
class PairwiseRankerModel:
    """Serializable wrapper that mirrors the LinearSelectorModel API."""

    feature_columns: tuple[str, ...]
    hidden_dim: int
    dropout: float
    state_dict: dict[str, Any]
    feature_means: list[float]
    feature_stds: list[float]

    def _build_net(self) -> _RankerNet:
        net = _RankerNet(
            n_features=len(self.feature_columns),
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        )
        tensor_state = {key: torch.tensor(value) for key, value in self.state_dict.items()}
        net.load_state_dict(tensor_state)
        net.eval()
        return net

    def score_frame(self, frame: pd.DataFrame) -> pd.Series:
        """Score every row by the MLP. Missing feature columns are filled with 0."""
        if frame.empty:
            return pd.Series([], dtype=float)
        matrix = np.zeros((len(frame), len(self.feature_columns)), dtype=np.float32)
        for column_index, column_name in enumerate(self.feature_columns):
            values = pd.to_numeric(frame.get(column_name, 0.0), errors="coerce").fillna(0.0).to_numpy()
            mean = self.feature_means[column_index]
            std = self.feature_stds[column_index] or 1.0
            matrix[:, column_index] = (values - mean) / std
        net = self._build_net()
        with torch.no_grad():
            scores = net(torch.from_numpy(matrix)).cpu().numpy()
        return pd.Series(scores, index=frame.index, dtype=float)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": "pairwise_margin_ranker",
            "feature_columns": list(self.feature_columns),
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "state_dict": {key: value.tolist() for key, value in self.state_dict.items()},
            "feature_means": list(self.feature_means),
            "feature_stds": list(self.feature_stds),
        }


def build_hard_pairs(case_frame: pd.DataFrame) -> list[tuple[int, int, str]]:
    """Return (pos_row_index, neg_row_index, pair_type) tuples for one case.

    Pair categories follow the failure-mode breakdown in `STATUS.md`:
      - `same_service`: positive is the root metric, negative is another metric on the
        root service. Targets the mem-vs-cpu intra-service confusion.
      - `propagated_latency`: positive is the root metric, negative is a latency-family
        metric on a different service. Targets propagated-latency outranking the root.
      - `other`: positive is the root metric, negative is everything else.
    """
    if "exact_label_binary" not in case_frame.columns:
        raise ValueError("case_frame must include exact_label_binary")
    pos_rows = case_frame.index[case_frame["exact_label_binary"].astype(int) == 1].tolist()
    if not pos_rows:
        return []
    pos_idx = pos_rows[0]
    root_service = str(case_frame.at[pos_idx, "root_service"])
    family_series = case_frame.get("metric_family", pd.Series("", index=case_frame.index)).astype(str)

    pairs: list[tuple[int, int, str]] = []
    for neg_idx in case_frame.index:
        if neg_idx == pos_idx:
            continue
        if int(case_frame.at[neg_idx, "exact_label_binary"]) == 1:
            continue
        neg_service = str(case_frame.at[neg_idx, "service"])
        neg_family = str(family_series.at[neg_idx])
        if neg_service == root_service:
            pair_type = "same_service"
        elif neg_family == "latency":
            pair_type = "propagated_latency"
        else:
            pair_type = "other"
        pairs.append((pos_idx, neg_idx, pair_type))
    return pairs


def _build_feature_matrix(
    feature_frame: pd.DataFrame,
    feature_columns: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Materialize a (rows, features) matrix and compute per-column mean/std for standardization."""
    matrix = np.zeros((len(feature_frame), len(feature_columns)), dtype=np.float32)
    for column_index, column_name in enumerate(feature_columns):
        values = pd.to_numeric(feature_frame.get(column_name, 0.0), errors="coerce").fillna(0.0).to_numpy()
        matrix[:, column_index] = values
    means = matrix.mean(axis=0)
    stds = matrix.std(axis=0)
    stds_safe = np.where(stds < 1e-8, 1.0, stds)
    standardized = (matrix - means) / stds_safe
    return standardized.astype(np.float32), means.astype(np.float32), stds_safe.astype(np.float32)


def _standardize_with_stats(
    feature_frame: pd.DataFrame,
    feature_columns: tuple[str, ...],
    means: list[float],
    stds: list[float],
) -> np.ndarray:
    matrix = np.zeros((len(feature_frame), len(feature_columns)), dtype=np.float32)
    for column_index, column_name in enumerate(feature_columns):
        values = pd.to_numeric(feature_frame.get(column_name, 0.0), errors="coerce").fillna(0.0).to_numpy()
        mean = float(means[column_index])
        std = float(stds[column_index]) or 1.0
        matrix[:, column_index] = (values - mean) / std
    return matrix.astype(np.float32)


def train_pairwise_reranker(
    feature_frame: pd.DataFrame,
    config: PairwiseRankerConfig | None = None,
) -> dict[str, Any]:
    """Train the pairwise margin ranker and return a serializable model wrapper."""
    config = config or PairwiseRankerConfig()
    if feature_frame.empty:
        raise ValueError("feature_frame is empty")
    required = {"case_key", "exact_label_binary", "service", "root_service", "metric_family"}
    missing = required - set(feature_frame.columns)
    if missing:
        raise ValueError(f"feature_frame missing required columns: {sorted(missing)}")

    rng = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed)

    standardized, means, stds = _build_feature_matrix(feature_frame, config.feature_columns)
    indexed_frame = feature_frame.reset_index(drop=True)

    pair_records: list[tuple[int, int, str]] = []
    for _, case_rows in indexed_frame.groupby("case_key", sort=False):
        pair_records.extend(build_hard_pairs(case_rows))

    if not pair_records:
        raise ValueError("no training pairs constructed (frame may lack positive labels)")

    pos_indices = np.array([pair[0] for pair in pair_records], dtype=np.int64)
    neg_indices = np.array([pair[1] for pair in pair_records], dtype=np.int64)
    weight_lookup = config.pair_weights
    pair_weights = np.array(
        [float(weight_lookup.get(pair[2], 1.0)) for pair in pair_records],
        dtype=np.float32,
    )

    device = torch.device(config.device)
    features_tensor = torch.from_numpy(standardized).to(device)
    pos_tensor = torch.from_numpy(pos_indices).to(device)
    neg_tensor = torch.from_numpy(neg_indices).to(device)
    weights_tensor = torch.from_numpy(pair_weights).to(device)

    net = _RankerNet(
        n_features=len(config.feature_columns),
        hidden_dim=config.hidden_dim,
        dropout=config.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    n_pairs = len(pair_records)
    pair_counts = {pair_type: 0 for pair_type in PAIR_TYPES}
    for pair in pair_records:
        pair_counts[pair[2]] += 1

    last_loss = float("nan")
    for _ in range(config.epochs):
        net.train()
        permutation = rng.permutation(n_pairs)
        epoch_loss = 0.0
        epoch_seen = 0
        for batch_start in range(0, n_pairs, config.batch_size):
            batch_index = permutation[batch_start : batch_start + config.batch_size]
            batch_index_t = torch.from_numpy(batch_index).to(device)
            pos_features = features_tensor.index_select(0, pos_tensor.index_select(0, batch_index_t))
            neg_features = features_tensor.index_select(0, neg_tensor.index_select(0, batch_index_t))
            batch_weights = weights_tensor.index_select(0, batch_index_t)

            pos_scores = net(pos_features)
            neg_scores = net(neg_features)
            margin_loss = torch.clamp(config.margin - pos_scores + neg_scores, min=0.0)
            loss = (margin_loss * batch_weights).sum() / (batch_weights.sum() + 1e-8)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item()) * len(batch_index)
            epoch_seen += len(batch_index)
        last_loss = epoch_loss / max(epoch_seen, 1)

    net.eval()
    state_dict = {key: value.detach().cpu().numpy() for key, value in net.state_dict().items()}
    model = PairwiseRankerModel(
        feature_columns=tuple(config.feature_columns),
        hidden_dim=config.hidden_dim,
        dropout=config.dropout,
        state_dict=state_dict,
        feature_means=means.tolist(),
        feature_stds=stds.tolist(),
    )
    return {
        "model": model,
        "feature_columns": tuple(config.feature_columns),
        "train_rows": int(len(feature_frame)),
        "pair_count": n_pairs,
        "pair_counts_by_type": pair_counts,
        "final_epoch_mean_loss": last_loss,
    }


def fine_tune_pairwise_reranker(
    base_model: PairwiseRankerModel,
    shifted_labeled_frame: pd.DataFrame,
    *,
    config: PairwiseRankerConfig | None = None,
    original_replay_frame: pd.DataFrame | None = None,
    replay_weight: float = 0.5,
) -> dict[str, Any]:
    """Continue training all selector parameters on shifted labels plus replay.

    Standardization remains fixed to the base model's original-distribution
    statistics. Shifted pairs receive weight 1.0; replay pairs receive
    `replay_weight` times the normal pair-type weight.
    """
    if shifted_labeled_frame.empty:
        return {
            "model": base_model,
            "train_rows": 0,
            "pair_count": 0,
            "shift_pair_count": 0,
            "replay_pair_count": 0,
            "pair_counts_by_type": {pair_type: 0 for pair_type in PAIR_TYPES},
            "final_epoch_mean_loss": 0.0,
        }

    config = config or PairwiseRankerConfig(
        feature_columns=tuple(base_model.feature_columns),
        hidden_dim=int(base_model.hidden_dim),
        dropout=float(base_model.dropout),
    )
    if tuple(config.feature_columns) != tuple(base_model.feature_columns):
        raise ValueError("fine-tune config feature_columns must match base_model feature_columns")
    if int(config.hidden_dim) != int(base_model.hidden_dim):
        raise ValueError("fine-tune config hidden_dim must match base_model hidden_dim")

    required = {"case_key", "exact_label_binary", "service", "root_service", "metric_family"}
    missing = required - set(shifted_labeled_frame.columns)
    if missing:
        raise ValueError(f"shifted_labeled_frame missing required columns: {sorted(missing)}")
    if original_replay_frame is not None and not original_replay_frame.empty:
        replay_missing = required - set(original_replay_frame.columns)
        if replay_missing:
            raise ValueError(f"original_replay_frame missing required columns: {sorted(replay_missing)}")

    rng = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed)

    frames: list[pd.DataFrame] = []
    pair_records: list[tuple[int, int, str, str]] = []
    row_offset = 0
    pair_counts_by_source = {"shifted": 0, "replay": 0}
    pair_counts_by_type = {pair_type: 0 for pair_type in PAIR_TYPES}

    def add_source(frame: pd.DataFrame, source: str) -> None:
        nonlocal row_offset
        if frame is None or frame.empty:
            return
        indexed = frame.reset_index(drop=True)
        frames.append(indexed)
        for _, case_rows in indexed.groupby("case_key", sort=False):
            for pos_idx, neg_idx, pair_type in build_hard_pairs(case_rows):
                pair_records.append((row_offset + pos_idx, row_offset + neg_idx, pair_type, source))
                pair_counts_by_source[source] += 1
                pair_counts_by_type[pair_type] += 1
        row_offset += len(indexed)

    add_source(shifted_labeled_frame, "shifted")
    if original_replay_frame is not None and not original_replay_frame.empty and replay_weight > 0:
        add_source(original_replay_frame, "replay")

    if not pair_records:
        return {
            "model": base_model,
            "train_rows": int(sum(len(frame) for frame in frames)),
            "pair_count": 0,
            "shift_pair_count": 0,
            "replay_pair_count": 0,
            "pair_counts_by_type": pair_counts_by_type,
            "final_epoch_mean_loss": 0.0,
        }

    indexed_frame = pd.concat(frames, ignore_index=True)
    standardized = _standardize_with_stats(
        indexed_frame,
        tuple(config.feature_columns),
        base_model.feature_means,
        base_model.feature_stds,
    )

    pos_indices = np.array([pair[0] for pair in pair_records], dtype=np.int64)
    neg_indices = np.array([pair[1] for pair in pair_records], dtype=np.int64)
    pair_weights = np.array(
        [
            float(config.pair_weights.get(pair_type, 1.0))
            * (float(replay_weight) if source == "replay" else 1.0)
            for _, _, pair_type, source in pair_records
        ],
        dtype=np.float32,
    )

    device = torch.device(config.device)
    features_tensor = torch.from_numpy(standardized).to(device)
    pos_tensor = torch.from_numpy(pos_indices).to(device)
    neg_tensor = torch.from_numpy(neg_indices).to(device)
    weights_tensor = torch.from_numpy(pair_weights).to(device)

    net = base_model._build_net().to(device)
    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )

    n_pairs = len(pair_records)
    last_loss = float("nan")
    for _ in range(int(config.epochs)):
        net.train()
        permutation = rng.permutation(n_pairs)
        epoch_loss = 0.0
        epoch_seen = 0
        for batch_start in range(0, n_pairs, int(config.batch_size)):
            batch_index = permutation[batch_start : batch_start + int(config.batch_size)]
            batch_index_t = torch.from_numpy(batch_index).to(device)
            pos_features = features_tensor.index_select(0, pos_tensor.index_select(0, batch_index_t))
            neg_features = features_tensor.index_select(0, neg_tensor.index_select(0, batch_index_t))
            batch_weights = weights_tensor.index_select(0, batch_index_t)

            pos_scores = net(pos_features)
            neg_scores = net(neg_features)
            margin_loss = torch.clamp(float(config.margin) - pos_scores + neg_scores, min=0.0)
            loss = (margin_loss * batch_weights).sum() / (batch_weights.sum() + 1e-8)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item()) * len(batch_index)
            epoch_seen += len(batch_index)
        last_loss = epoch_loss / max(epoch_seen, 1)

    net.eval()
    state_dict = {key: value.detach().cpu().numpy() for key, value in net.state_dict().items()}
    model = PairwiseRankerModel(
        feature_columns=tuple(base_model.feature_columns),
        hidden_dim=base_model.hidden_dim,
        dropout=base_model.dropout,
        state_dict=state_dict,
        feature_means=list(base_model.feature_means),
        feature_stds=list(base_model.feature_stds),
    )
    return {
        "model": model,
        "train_rows": int(len(indexed_frame)),
        "pair_count": int(n_pairs),
        "shift_pair_count": int(pair_counts_by_source["shifted"]),
        "replay_pair_count": int(pair_counts_by_source["replay"]),
        "pair_counts_by_type": pair_counts_by_type,
        "final_epoch_mean_loss": float(last_loss),
    }


def cross_validate_pairwise_reranker(
    feature_frame: pd.DataFrame,
    config: PairwiseRankerConfig | None = None,
    group_column: str = "case_key",
) -> dict:
    """Leave-one-group-out CV for the pairwise margin ranker."""
    config = config or PairwiseRankerConfig()
    return cross_validate_with_train_fn(
        feature_frame,
        train_fn=lambda train_frame: train_pairwise_reranker(train_frame, config=config),
        group_column=group_column,
    )
