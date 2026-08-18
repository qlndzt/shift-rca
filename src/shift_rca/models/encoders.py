"""Small alternative encoders for pairwise RCA candidate ranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from shift_rca.features.schema import CURATED_RERANKER_FEATURE_COLUMNS
from shift_rca.models.pairwise import (
    PAIR_TYPES,
    _build_feature_matrix,
    _standardize_with_stats,
    build_hard_pairs,
)


ENCODER_ARCHITECTURES = (
    "residual_bottleneck",
    "gated_residual",
    "set_transformer",
)


@dataclass
class EncoderRankerConfig:
    """Training options shared by the alternative encoder rankers."""

    architecture: str
    feature_columns: tuple[str, ...] = CURATED_RERANKER_FEATURE_COLUMNS
    hidden_dim: int = 16
    bottleneck_dim: int = 8
    attention_heads: int = 2
    inducing_points: int = 8
    epochs: int = 20
    learning_rate: float = 5e-4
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
    seed: int = 17
    device: str = "cpu"


class _ResidualBottleneckNet(nn.Module):
    def __init__(
        self,
        n_features: int,
        bottleneck_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(n_features, bottleneck_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim, n_features),
        )
        self.norm = nn.LayerNorm(n_features)
        self.head = nn.Linear(n_features, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        encoded = self.norm(features + self.block(features))
        return self.head(encoded).squeeze(-1)


class _GatedResidualNet(nn.Module):
    def __init__(self, n_features: int, dropout: float):
        super().__init__()
        self.projection = nn.Linear(n_features, n_features * 2)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(n_features)
        self.head = nn.Linear(n_features, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        values, gates = self.projection(features).chunk(2, dim=-1)
        residual = torch.tanh(values) * torch.sigmoid(gates)
        encoded = self.norm(features + self.dropout(residual))
        return self.head(encoded).squeeze(-1)


class _InducedSetTransformerNet(nn.Module):
    """Permutation-equivariant candidate encoder with linear-cost set attention."""

    def __init__(
        self,
        n_features: int,
        hidden_dim: int,
        attention_heads: int,
        inducing_points: int,
        dropout: float,
    ):
        super().__init__()
        if hidden_dim % attention_heads:
            raise ValueError("hidden_dim must be divisible by attention_heads")
        self.input_projection = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.ReLU(),
        )
        self.inducing_tokens = nn.Parameter(
            torch.randn(inducing_points, hidden_dim) * 0.02
        )
        self.inducing_attention = nn.MultiheadAttention(
            hidden_dim,
            attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.candidate_attention = nn.MultiheadAttention(
            hidden_dim,
            attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.inducing_norm = nn.LayerNorm(hidden_dim)
        self.candidate_norm = nn.LayerNorm(hidden_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        candidates = self.input_projection(features).unsqueeze(0)
        inducing = self.inducing_tokens.unsqueeze(0)
        induced_context, _ = self.inducing_attention(
            inducing,
            candidates,
            candidates,
            need_weights=False,
        )
        induced_context = self.inducing_norm(inducing + induced_context)
        candidate_context, _ = self.candidate_attention(
            candidates,
            induced_context,
            induced_context,
            need_weights=False,
        )
        encoded = self.candidate_norm(candidates + candidate_context)
        encoded = self.output_norm(encoded + self.feed_forward(encoded))
        return self.head(encoded).squeeze(0).squeeze(-1)


def _build_encoder_net(config: EncoderRankerConfig) -> nn.Module:
    n_features = len(config.feature_columns)
    if config.architecture == "residual_bottleneck":
        return _ResidualBottleneckNet(
            n_features,
            config.bottleneck_dim,
            config.dropout,
        )
    if config.architecture == "gated_residual":
        return _GatedResidualNet(n_features, config.dropout)
    if config.architecture == "set_transformer":
        return _InducedSetTransformerNet(
            n_features,
            config.hidden_dim,
            config.attention_heads,
            config.inducing_points,
            config.dropout,
        )
    raise ValueError(
        f"architecture must be one of {ENCODER_ARCHITECTURES}"
    )


@dataclass
class EncoderRankerModel:
    """Serializable ranker wrapper for alternative encoder structures."""

    architecture: str
    feature_columns: tuple[str, ...]
    hidden_dim: int
    bottleneck_dim: int
    attention_heads: int
    inducing_points: int
    dropout: float
    state_dict: dict[str, Any]
    feature_means: list[float]
    feature_stds: list[float]

    def _config(self) -> EncoderRankerConfig:
        return EncoderRankerConfig(
            architecture=self.architecture,
            feature_columns=self.feature_columns,
            hidden_dim=self.hidden_dim,
            bottleneck_dim=self.bottleneck_dim,
            attention_heads=self.attention_heads,
            inducing_points=self.inducing_points,
            dropout=self.dropout,
        )

    def _build_net(self) -> nn.Module:
        net = _build_encoder_net(self._config())
        net.load_state_dict(
            {key: torch.tensor(value) for key, value in self.state_dict.items()}
        )
        net.eval()
        return net

    def _feature_matrix(self, frame: pd.DataFrame) -> np.ndarray:
        return _standardize_with_stats(
            frame,
            self.feature_columns,
            self.feature_means,
            self.feature_stds,
        )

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
                features = torch.from_numpy(self._feature_matrix(case_rows))
                output.loc[case_rows.index] = (
                    net(features).detach().cpu().numpy().astype(float)
                )
        return output

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": "encoder_pairwise_ranker",
            "architecture": self.architecture,
            "feature_columns": list(self.feature_columns),
            "hidden_dim": self.hidden_dim,
            "bottleneck_dim": self.bottleneck_dim,
            "attention_heads": self.attention_heads,
            "inducing_points": self.inducing_points,
            "dropout": self.dropout,
            "state_dict": {
                key: value.tolist() for key, value in self.state_dict.items()
            },
            "feature_means": list(self.feature_means),
            "feature_stds": list(self.feature_stds),
        }


def encoder_parameter_count(config: EncoderRankerConfig) -> int:
    net = _build_encoder_net(config)
    return int(
        sum(
            parameter.numel()
            for parameter in net.parameters()
            if parameter.requires_grad
        )
    )


def _validate_frame(frame: pd.DataFrame, name: str) -> None:
    required = {
        "case_key",
        "exact_label_binary",
        "service",
        "root_service",
        "metric_family",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{name} missing required columns: {sorted(missing)}")


def _case_training_records(
    frame: pd.DataFrame,
    *,
    row_offset: int,
    source: str,
    source_weight: float,
    pair_weights: dict[str, float],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for _, case_rows in frame.reset_index(drop=True).groupby(
        "case_key",
        sort=False,
    ):
        indexed = case_rows.reset_index(drop=True)
        pairs = build_hard_pairs(indexed)
        if not pairs:
            continue
        row_indices = case_rows.index.to_numpy(dtype=np.int64) + row_offset
        records.append(
            {
                "row_indices": row_indices,
                "positive_indices": np.asarray(
                    [pair[0] for pair in pairs],
                    dtype=np.int64,
                ),
                "negative_indices": np.asarray(
                    [pair[1] for pair in pairs],
                    dtype=np.int64,
                ),
                "pair_weights": np.asarray(
                    [
                        float(pair_weights.get(pair[2], 1.0))
                        * float(source_weight)
                        for pair in pairs
                    ],
                    dtype=np.float32,
                ),
                "source": source,
            }
        )
    return records


def _fit_encoder_ranker(
    *,
    frames_with_source: list[tuple[pd.DataFrame, str, float]],
    config: EncoderRankerConfig,
    feature_means: list[float],
    feature_stds: list[float],
    initial_model: EncoderRankerModel | None,
) -> dict[str, Any]:
    frames: list[pd.DataFrame] = []
    cases: list[dict[str, Any]] = []
    row_offset = 0
    for frame, source, source_weight in frames_with_source:
        if frame is None or frame.empty or source_weight <= 0:
            continue
        indexed = frame.reset_index(drop=True)
        frames.append(indexed)
        cases.extend(
            _case_training_records(
                indexed,
                row_offset=row_offset,
                source=source,
                source_weight=source_weight,
                pair_weights=config.pair_weights,
            )
        )
        row_offset += len(indexed)
    if not cases:
        raise ValueError("no training pairs constructed")

    indexed_frame = pd.concat(frames, ignore_index=True)
    features = _standardize_with_stats(
        indexed_frame,
        config.feature_columns,
        feature_means,
        feature_stds,
    )
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    device = torch.device(config.device)
    feature_tensor = torch.from_numpy(features).to(device)
    net = (
        initial_model._build_net()
        if initial_model is not None
        else _build_encoder_net(config)
    ).to(device)
    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )

    last_loss = 0.0
    for _ in range(int(config.epochs)):
        net.train()
        permutation = rng.permutation(len(cases))
        epoch_loss = 0.0
        epoch_seen = 0
        start = 0
        while start < len(cases):
            batch_indices: list[int] = []
            batch_pair_count = 0
            while (
                start < len(cases)
                and (
                    not batch_indices
                    or batch_pair_count < int(config.pairs_per_batch)
                )
            ):
                case_index = int(permutation[start])
                batch_indices.append(case_index)
                batch_pair_count += len(
                    cases[case_index]["positive_indices"]
                )
                start += 1
            numerator = torch.zeros((), device=device)
            denominator = torch.zeros((), device=device)
            pair_count = 0
            for case_index in batch_indices:
                case = cases[case_index]
                rows = torch.from_numpy(case["row_indices"].copy()).to(device)
                scores = net(feature_tensor.index_select(0, rows))
                positives = torch.from_numpy(
                    case["positive_indices"].copy()
                ).to(device)
                negatives = torch.from_numpy(
                    case["negative_indices"].copy()
                ).to(device)
                weights = torch.from_numpy(
                    case["pair_weights"].copy()
                ).to(device)
                losses = torch.clamp(
                    float(config.margin)
                    - scores.index_select(0, positives)
                    + scores.index_select(0, negatives),
                    min=0.0,
                )
                numerator = numerator + (losses * weights).sum()
                denominator = denominator + weights.sum()
                pair_count += len(losses)
            loss = numerator / (denominator + 1e-8)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * pair_count
            epoch_seen += pair_count
        last_loss = epoch_loss / max(epoch_seen, 1)

    net.eval()
    state_dict = {
        key: value.detach().cpu().numpy()
        for key, value in net.state_dict().items()
    }
    model = EncoderRankerModel(
        architecture=config.architecture,
        feature_columns=tuple(config.feature_columns),
        hidden_dim=int(config.hidden_dim),
        bottleneck_dim=int(config.bottleneck_dim),
        attention_heads=int(config.attention_heads),
        inducing_points=int(config.inducing_points),
        dropout=float(config.dropout),
        state_dict=state_dict,
        feature_means=list(feature_means),
        feature_stds=list(feature_stds),
    )
    source_case_counts = {
        source: int(sum(case["source"] == source for case in cases))
        for source in ("original", "shifted", "replay")
    }
    return {
        "model": model,
        "train_rows": int(len(indexed_frame)),
        "train_cases": int(len(cases)),
        "pair_count": int(
            sum(len(case["positive_indices"]) for case in cases)
        ),
        "original_case_count": source_case_counts["original"],
        "shift_case_count": source_case_counts["shifted"],
        "replay_case_count": source_case_counts["replay"],
        "final_epoch_mean_loss": float(last_loss),
    }


def train_encoder_ranker(
    feature_frame: pd.DataFrame,
    config: EncoderRankerConfig,
) -> dict[str, Any]:
    """Train an alternative encoder on the original labeled distribution."""
    if config.architecture not in ENCODER_ARCHITECTURES:
        raise ValueError(
            f"architecture must be one of {ENCODER_ARCHITECTURES}"
        )
    if feature_frame.empty:
        raise ValueError("feature_frame is empty")
    _validate_frame(feature_frame, "feature_frame")
    _, means, stds = _build_feature_matrix(
        feature_frame,
        config.feature_columns,
    )
    return _fit_encoder_ranker(
        frames_with_source=[(feature_frame, "original", 1.0)],
        config=config,
        feature_means=means.tolist(),
        feature_stds=stds.tolist(),
        initial_model=None,
    )


def fine_tune_encoder_ranker(
    current_model: EncoderRankerModel,
    shifted_labeled_frame: pd.DataFrame,
    *,
    config: EncoderRankerConfig,
    original_replay_frame: pd.DataFrame | None = None,
    replay_weight: float = 0.5,
) -> dict[str, Any]:
    """Continue training an encoder ranker on shifted labels plus replay."""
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
    if config.architecture != current_model.architecture:
        raise ValueError("fine-tune architecture must match current_model")
    if tuple(config.feature_columns) != tuple(current_model.feature_columns):
        raise ValueError("fine-tune feature columns must match current_model")

    frames = [(shifted_labeled_frame, "shifted", 1.0)]
    if original_replay_frame is not None:
        frames.append((original_replay_frame, "replay", replay_weight))
    return _fit_encoder_ranker(
        frames_with_source=frames,
        config=config,
        feature_means=current_model.feature_means,
        feature_stds=current_model.feature_stds,
        initial_model=current_model,
    )
