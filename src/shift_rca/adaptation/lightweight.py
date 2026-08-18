"""Additional lightweight online adaptation methods for shifted RCA ranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from shift_rca.features.schema import CURATED_RERANKER_FEATURE_COLUMNS
from shift_rca.models.pairwise import build_hard_pairs


def _matrix_with_stats(
    frame: pd.DataFrame,
    feature_columns: tuple[str, ...],
    means: list[float],
    stds: list[float],
) -> np.ndarray:
    matrix = np.zeros((len(frame), len(feature_columns)), dtype=np.float32)
    for index, column in enumerate(feature_columns):
        values = pd.to_numeric(frame.get(column, 0.0), errors="coerce").fillna(0.0).to_numpy()
        matrix[:, index] = (values - float(means[index])) / (float(stds[index]) or 1.0)
    return matrix


@dataclass
class PassiveAggressiveConfig:
    """Options for one-pass passive-aggressive residual ranking updates."""

    feature_columns: tuple[str, ...] = CURATED_RERANKER_FEATURE_COLUMNS
    aggressiveness: float = 0.05
    replay_scale: float = 0.2
    margin: float = 1.0
    epochs_per_batch: int = 1
    pair_weights: dict[str, float] | None = None
    seed: int = 17

    def weights(self) -> dict[str, float]:
        return self.pair_weights or {
            "same_service": 2.0,
            "propagated_latency": 1.5,
            "other": 1.0,
        }


@dataclass
class PassiveAggressiveResidualModel:
    """Frozen base selector plus a linear residual updated pair by pair."""

    base_model: Any
    feature_columns: tuple[str, ...]
    weights: list[float]
    feature_means: list[float]
    feature_stds: list[float]

    def _feature_matrix(self, frame: pd.DataFrame) -> np.ndarray:
        return _matrix_with_stats(
            frame,
            self.feature_columns,
            self.feature_means,
            self.feature_stds,
        )

    def score_frame(self, frame: pd.DataFrame) -> pd.Series:
        base_scores = self.base_model.score_frame(frame)
        if frame.empty:
            return base_scores
        residual = self._feature_matrix(frame) @ np.asarray(self.weights, dtype=np.float32)
        return pd.to_numeric(base_scores, errors="coerce").fillna(0.0) + residual


def initialize_passive_aggressive_adapter(
    base_model: Any,
    config: PassiveAggressiveConfig | None = None,
) -> PassiveAggressiveResidualModel:
    config = config or PassiveAggressiveConfig(feature_columns=tuple(base_model.feature_columns))
    if tuple(config.feature_columns) != tuple(base_model.feature_columns):
        raise ValueError("passive-aggressive feature columns must match base_model")
    return PassiveAggressiveResidualModel(
        base_model=base_model,
        feature_columns=tuple(config.feature_columns),
        weights=[0.0] * len(config.feature_columns),
        feature_means=list(base_model.feature_means),
        feature_stds=list(base_model.feature_stds),
    )


def update_passive_aggressive_adapter(
    model: PassiveAggressiveResidualModel,
    shifted_new_frame: pd.DataFrame,
    *,
    config: PassiveAggressiveConfig | None = None,
    original_replay_frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Apply PA-I ranking updates to newly revealed shifted cases and replay."""
    config = config or PassiveAggressiveConfig(feature_columns=model.feature_columns)
    if tuple(config.feature_columns) != tuple(model.feature_columns):
        raise ValueError("passive-aggressive update feature columns must match model")
    if float(config.aggressiveness) <= 0:
        raise ValueError("aggressiveness must be positive")

    rng = np.random.default_rng(config.seed)
    weights = np.asarray(model.weights, dtype=np.float32).copy()
    records: list[tuple[np.ndarray, float, str, str]] = []

    def add_source(frame: pd.DataFrame | None, source: str) -> None:
        if frame is None or frame.empty:
            return
        for _, case_rows in frame.groupby("case_key", sort=False):
            indexed = case_rows.reset_index(drop=True)
            features = model._feature_matrix(indexed)
            base_scores = model.base_model.score_frame(indexed).to_numpy(dtype=np.float32)
            for positive, negative, pair_type in build_hard_pairs(indexed):
                difference = features[positive] - features[negative]
                base_margin = float(base_scores[positive] - base_scores[negative])
                records.append((difference, base_margin, pair_type, source))

    add_source(shifted_new_frame, "shifted")
    add_source(original_replay_frame, "replay")

    violations = 0
    cumulative_hinge = 0.0
    pair_weights = config.weights()
    for _ in range(int(config.epochs_per_batch)):
        for record_index in rng.permutation(len(records)):
            difference, base_margin, pair_type, source = records[int(record_index)]
            online_margin = base_margin + float(weights @ difference)
            hinge = max(0.0, float(config.margin) - online_margin)
            if hinge <= 0:
                continue
            violations += 1
            cumulative_hinge += hinge
            source_scale = float(config.replay_scale) if source == "replay" else 1.0
            cap = (
                float(config.aggressiveness)
                * float(pair_weights.get(pair_type, 1.0))
                * source_scale
            )
            step = min(cap, hinge / (float(difference @ difference) + 1e-12))
            weights += np.float32(step) * difference

    updated = PassiveAggressiveResidualModel(
        base_model=model.base_model,
        feature_columns=model.feature_columns,
        weights=weights.tolist(),
        feature_means=model.feature_means,
        feature_stds=model.feature_stds,
    )
    return {
        "model": updated,
        "pair_count": int(len(records)),
        "violating_updates": int(violations),
        "mean_hinge_on_updates": float(cumulative_hinge / max(violations, 1)),
    }


@dataclass
class CaseContextConfig:
    """Options for a DeepSets-style residual ranker."""

    feature_columns: tuple[str, ...] = CURATED_RERANKER_FEATURE_COLUMNS
    hidden_dim: int = 8
    epochs_per_update: int = 20
    learning_rate: float = 5e-3
    weight_decay: float = 1e-4
    original_consistency_weight: float = 0.05
    seed: int = 17
    device: str = "cpu"


class _CaseContextNet(nn.Module):
    """Permutation-equivariant candidate scorer with pooled case context."""

    def __init__(self, n_features: int, hidden_dim: int):
        super().__init__()
        self.candidate_encoder = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.ReLU(),
        )
        self.ranking_head = nn.Sequential(
            nn.Linear(hidden_dim * 3 + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.ranking_head[-1].weight)
        nn.init.zeros_(self.ranking_head[-1].bias)

    def forward(self, features: torch.Tensor, base_scores: torch.Tensor) -> torch.Tensor:
        encoded = self.candidate_encoder(features)
        mean_context = encoded.mean(dim=0, keepdim=True).expand_as(encoded)
        max_context = encoded.max(dim=0, keepdim=True).values.expand_as(encoded)
        head_input = torch.cat(
            [encoded, mean_context, max_context, base_scores.unsqueeze(-1)],
            dim=1,
        )
        return self.ranking_head(head_input).squeeze(-1)


@dataclass
class CaseContextResidualModel:
    """Frozen base selector plus a case-aware residual correction."""

    base_model: Any
    feature_columns: tuple[str, ...]
    hidden_dim: int
    state_dict: dict[str, Any]
    feature_means: list[float]
    feature_stds: list[float]

    def _build_net(self) -> _CaseContextNet:
        net = _CaseContextNet(len(self.feature_columns), self.hidden_dim)
        net.load_state_dict({key: torch.tensor(value) for key, value in self.state_dict.items()})
        net.eval()
        return net

    def _feature_matrix(self, frame: pd.DataFrame) -> np.ndarray:
        return _matrix_with_stats(
            frame,
            self.feature_columns,
            self.feature_means,
            self.feature_stds,
        )

    def score_frame(self, frame: pd.DataFrame) -> pd.Series:
        if frame.empty:
            return self.base_model.score_frame(frame)
        output = pd.Series(index=frame.index, dtype=float)
        net = self._build_net()
        groups = frame.groupby("case_key", sort=False) if "case_key" in frame else [("case", frame)]
        with torch.no_grad():
            for _, case_rows in groups:
                features = torch.from_numpy(self._feature_matrix(case_rows))
                base = self.base_model.score_frame(case_rows)
                base_tensor = torch.from_numpy(base.to_numpy(dtype=np.float32))
                residual = net(features, base_tensor).cpu().numpy()
                output.loc[case_rows.index] = base.to_numpy(dtype=float) + residual
        return output


def initialize_case_context_adapter(
    base_model: Any,
    config: CaseContextConfig | None = None,
) -> CaseContextResidualModel:
    config = config or CaseContextConfig(feature_columns=tuple(base_model.feature_columns))
    if tuple(config.feature_columns) != tuple(base_model.feature_columns):
        raise ValueError("case-context feature columns must match base_model")
    torch.manual_seed(config.seed)
    net = _CaseContextNet(len(config.feature_columns), config.hidden_dim)
    state_dict = {key: value.detach().cpu().numpy() for key, value in net.state_dict().items()}
    return CaseContextResidualModel(
        base_model=base_model,
        feature_columns=tuple(config.feature_columns),
        hidden_dim=int(config.hidden_dim),
        state_dict=state_dict,
        feature_means=list(base_model.feature_means),
        feature_stds=list(base_model.feature_stds),
    )


def case_context_parameter_count(config: CaseContextConfig) -> int:
    with torch.random.fork_rng():
        net = _CaseContextNet(len(config.feature_columns), config.hidden_dim)
    return int(sum(parameter.numel() for parameter in net.parameters() if parameter.requires_grad))


def train_case_context_adapter(
    base_model: Any,
    shifted_labeled_frame: pd.DataFrame,
    *,
    config: CaseContextConfig | None = None,
    initial_model: CaseContextResidualModel | None = None,
    original_replay_frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Update a DeepSets-style residual with shifted listwise labels."""
    config = config or CaseContextConfig(feature_columns=tuple(base_model.feature_columns))
    current = initial_model or initialize_case_context_adapter(base_model, config)
    if shifted_labeled_frame.empty:
        return {
            "model": current,
            "shift_case_count": 0,
            "final_epoch_mean_loss": 0.0,
            "final_ranking_loss": 0.0,
            "final_consistency_loss": 0.0,
        }

    device = torch.device(config.device)
    torch.manual_seed(config.seed)
    net = current._build_net().to(device)
    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )

    def prepare_cases(frame: pd.DataFrame | None, require_label: bool) -> list[dict[str, Any]]:
        prepared: list[dict[str, Any]] = []
        if frame is None or frame.empty:
            return prepared
        for _, case_rows in frame.groupby("case_key", sort=False):
            indexed = case_rows.reset_index(drop=True)
            labels = indexed["exact_label_binary"].astype(int).to_numpy()
            positives = np.where(labels == 1)[0]
            if require_label and positives.size == 0:
                continue
            prepared.append(
                {
                    "features": torch.from_numpy(current._feature_matrix(indexed)).to(device),
                    "base_scores": torch.from_numpy(
                        base_model.score_frame(indexed).to_numpy(dtype=np.float32)
                    ).to(device),
                    "positive": int(positives[0]) if positives.size else -1,
                }
            )
        return prepared

    shifted_cases = prepare_cases(shifted_labeled_frame, require_label=True)
    replay_cases = prepare_cases(original_replay_frame, require_label=False)
    last_loss = 0.0
    last_ranking = 0.0
    last_consistency = 0.0

    for _ in range(int(config.epochs_per_update)):
        net.train()
        ranking_loss = torch.zeros((), device=device)
        for case in shifted_cases:
            residual = net(case["features"], case["base_scores"])
            scores = case["base_scores"] + residual
            ranking_loss = ranking_loss + torch.logsumexp(scores, dim=0) - scores[case["positive"]]
        ranking_loss = ranking_loss / max(len(shifted_cases), 1)

        consistency_loss = torch.zeros((), device=device)
        replay_rows = 0
        for case in replay_cases:
            residual = net(case["features"], case["base_scores"])
            consistency_loss = consistency_loss + torch.sum(residual**2)
            replay_rows += int(len(residual))
        consistency_loss = consistency_loss / max(replay_rows, 1)

        loss = ranking_loss + float(config.original_consistency_weight) * consistency_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        last_loss = float(loss.item())
        last_ranking = float(ranking_loss.item())
        last_consistency = float(consistency_loss.item())

    net.eval()
    state_dict = {key: value.detach().cpu().numpy() for key, value in net.state_dict().items()}
    updated = CaseContextResidualModel(
        base_model=base_model,
        feature_columns=current.feature_columns,
        hidden_dim=current.hidden_dim,
        state_dict=state_dict,
        feature_means=current.feature_means,
        feature_stds=current.feature_stds,
    )
    return {
        "model": updated,
        "shift_case_count": int(len(shifted_cases)),
        "replay_case_count": int(len(replay_cases)),
        "final_epoch_mean_loss": last_loss,
        "final_ranking_loss": last_ranking,
        "final_consistency_loss": last_consistency,
    }
