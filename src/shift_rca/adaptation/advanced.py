"""Advanced online adaptation models for shifted RCA ranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from shift_rca.features.schema import CURATED_RERANKER_FEATURE_COLUMNS
from shift_rca.models.pairwise import (
    PAIR_TYPES,
    PairwiseRankerModel,
    _standardize_with_stats,
    build_hard_pairs,
)


FUSION_MODES = ("rank", "zscore", "rrf")
FUSION_SELECTION_OBJECTIVES = ("top135", "pairwise")
HARD_NEGATIVE_LOSSES = ("ranknet", "hinge")


def _normalize_score_group(scores: pd.Series, mode: str, rrf_k: float) -> pd.Series:
    values = pd.to_numeric(scores, errors="coerce").fillna(0.0).astype(float)
    if mode == "rank":
        if len(values) <= 1:
            return pd.Series(1.0, index=values.index, dtype=float)
        return values.rank(method="average", pct=True)
    if mode == "rrf":
        ranks = values.rank(method="average", ascending=False)
        return 1.0 / (float(rrf_k) + ranks)
    if mode == "zscore":
        std = float(values.std())
        if len(values) <= 1 or not np.isfinite(std) or std < 1e-8:
            return pd.Series(0.0, index=values.index, dtype=float)
        return (values - float(values.mean())) / std
    raise ValueError(f"unsupported fusion mode: {mode}")


@dataclass
class ScoreFusionModel:
    """Fuse model scores after case-local rank or scale normalization."""

    models: tuple[Any, ...]
    weights: tuple[float, ...]
    mode: str = "rank"
    rrf_k: float = 20.0

    def __post_init__(self) -> None:
        if not self.models:
            raise ValueError("models cannot be empty")
        if len(self.models) != len(self.weights):
            raise ValueError("models and weights must have equal lengths")
        if self.mode not in FUSION_MODES:
            raise ValueError(f"mode must be one of {FUSION_MODES}")
        if not np.isfinite(np.asarray(self.weights, dtype=float)).all():
            raise ValueError("fusion weights must be finite")
        if float(sum(self.weights)) <= 0:
            raise ValueError("fusion weights must have a positive sum")

    @property
    def feature_columns(self) -> tuple[str, ...]:
        return tuple(getattr(self.models[0], "feature_columns", ()))

    def _score_group(self, frame: pd.DataFrame) -> pd.Series:
        weight_sum = float(sum(self.weights))
        output = pd.Series(0.0, index=frame.index, dtype=float)
        for model, weight in zip(self.models, self.weights, strict=True):
            raw = model.score_frame(frame)
            normalized = _normalize_score_group(raw, self.mode, self.rrf_k)
            output = output + (float(weight) / weight_sum) * normalized
        return output

    def score_frame(self, frame: pd.DataFrame) -> pd.Series:
        if frame.empty:
            return pd.Series([], index=frame.index, dtype=float)
        if "case_key" not in frame.columns:
            return self._score_group(frame)
        output = pd.Series(index=frame.index, dtype=float)
        for _, case_rows in frame.groupby("case_key", sort=False):
            output.loc[case_rows.index] = self._score_group(case_rows)
        return output


def _fusion_quality(
    model: ScoreFusionModel,
    labeled_frame: pd.DataFrame,
) -> tuple[float, float]:
    """Return Top@1/3/5 mean and pairwise logistic loss."""
    scored = labeled_frame.assign(
        _fusion_score=model.score_frame(labeled_frame).to_numpy(dtype=float)
    )
    case_quality: list[float] = []
    pair_losses: list[float] = []
    for _, case_rows in scored.groupby("case_key", sort=False):
        ordered = case_rows.sort_values(
            ["_fusion_score", "metric"],
            ascending=[False, True],
        )
        labels = pd.to_numeric(
            ordered["exact_label_binary"],
            errors="coerce",
        ).fillna(0.0)
        case_quality.append(
            float(
                np.mean(
                    [
                        bool(labels.iloc[:k].gt(0.5).any())
                        for k in (1, 3, 5)
                    ]
                )
            )
        )
        positives = ordered.loc[labels.gt(0.5), "_fusion_score"].to_numpy(
            dtype=float
        )
        negatives = ordered.loc[labels.le(0.5), "_fusion_score"].to_numpy(
            dtype=float
        )
        if positives.size and negatives.size:
            differences = negatives[:, None] - positives[None, :]
            pair_losses.append(float(np.logaddexp(0.0, differences).mean()))
    return (
        float(np.mean(case_quality)) if case_quality else 0.0,
        float(np.mean(pair_losses)) if pair_losses else float("inf"),
    )


def select_score_fusion(
    *,
    models: tuple[Any, Any],
    labeled_frame: pd.DataFrame,
    selection_models: tuple[Any, Any] | None = None,
    mode: str = "zscore",
    objective: str = "top135",
    candidate_first_weights: tuple[float, ...] = tuple(
        float(value) for value in np.linspace(0.0, 1.0, 21)
    ),
    default_first_weight: float = 0.65,
) -> dict[str, Any]:
    """Select a two-model fusion using only labels observed so far."""
    if objective not in FUSION_SELECTION_OBJECTIVES:
        raise ValueError(
            f"objective must be one of {FUSION_SELECTION_OBJECTIVES}"
        )
    if len(models) != 2:
        raise ValueError("adaptive score fusion currently requires two models")
    if selection_models is not None and len(selection_models) != 2:
        raise ValueError("selection_models must contain two models")
    if not candidate_first_weights:
        raise ValueError("candidate_first_weights cannot be empty")
    for weight in candidate_first_weights:
        if not 0.0 <= float(weight) <= 1.0:
            raise ValueError("candidate fusion weights must be in [0, 1]")

    if labeled_frame.empty:
        selected_weight = float(default_first_weight)
        model = ScoreFusionModel(
            models=models,
            weights=(selected_weight, 1.0 - selected_weight),
            mode=mode,
        )
        return {
            "model": model,
            "selected_first_weight": selected_weight,
            "adapt_top135": 0.0,
            "adapt_pairwise_loss": 0.0,
        }

    candidates: list[tuple[tuple[float, ...], float, ScoreFusionModel, float, float]] = []
    for weight_value in candidate_first_weights:
        weight = float(weight_value)
        selection_model = ScoreFusionModel(
            models=selection_models or models,
            weights=(weight, 1.0 - weight),
            mode=mode,
        )
        top135, pairwise_loss = _fusion_quality(selection_model, labeled_frame)
        if objective == "top135":
            key = (
                top135,
                -pairwise_loss,
                -abs(weight - float(default_first_weight)),
            )
        else:
            key = (
                -pairwise_loss,
                top135,
                -abs(weight - float(default_first_weight)),
            )
        candidates.append(
            (key, weight, selection_model, top135, pairwise_loss)
        )

    _, weight, _, top135, pairwise_loss = max(
        candidates,
        key=lambda candidate: candidate[0],
    )
    model = ScoreFusionModel(
        models=models,
        weights=(weight, 1.0 - weight),
        mode=mode,
    )
    return {
        "model": model,
        "selected_first_weight": float(weight),
        "adapt_top135": float(top135),
        "adapt_pairwise_loss": float(pairwise_loss),
    }


@dataclass
class HardNegativeConfig:
    """Fine-tuning options with online hard-negative mining."""

    feature_columns: tuple[str, ...] = CURATED_RERANKER_FEATURE_COLUMNS
    hard_negatives_per_case: int = 24
    hard_negatives_per_type: int = 4
    epochs: int = 20
    learning_rate: float = 5e-4
    weight_decay: float = 1e-4
    batch_size: int = 256
    loss_type: str = "ranknet"
    margin: float = 1.0
    temperature: float = 1.0
    pair_weights: dict[str, float] = field(
        default_factory=lambda: {
            "same_service": 2.0,
            "propagated_latency": 1.5,
            "other": 1.0,
        }
    )
    seed: int = 17
    device: str = "cpu"


def _mine_case_pairs(
    case_frame: pd.DataFrame,
    mining_model: Any,
    config: HardNegativeConfig,
) -> list[tuple[int, int, str]]:
    all_pairs = build_hard_pairs(case_frame)
    if not all_pairs:
        return []
    scores = mining_model.score_frame(case_frame).to_numpy(dtype=float)
    ranked = sorted(all_pairs, key=lambda pair: (-scores[pair[1]], pair[1]))
    selected = ranked[: max(0, int(config.hard_negatives_per_case))]
    selected_keys = {(positive, negative) for positive, negative, _ in selected}
    per_type = max(0, int(config.hard_negatives_per_type))
    if per_type:
        for pair_type in PAIR_TYPES:
            type_pairs = [pair for pair in ranked if pair[2] == pair_type][:per_type]
            for pair in type_pairs:
                key = (pair[0], pair[1])
                if key not in selected_keys:
                    selected.append(pair)
                    selected_keys.add(key)
    return selected


def fine_tune_hard_negative_ranker(
    current_model: PairwiseRankerModel,
    shifted_labeled_frame: pd.DataFrame,
    *,
    config: HardNegativeConfig | None = None,
    original_replay_frame: pd.DataFrame | None = None,
    replay_weight: float = 0.5,
) -> dict[str, Any]:
    """Fine-tune a selector on mined high-scoring negatives and replay cases."""
    config = config or HardNegativeConfig(
        feature_columns=tuple(current_model.feature_columns)
    )
    if config.loss_type not in HARD_NEGATIVE_LOSSES:
        raise ValueError(f"loss_type must be one of {HARD_NEGATIVE_LOSSES}")
    if tuple(config.feature_columns) != tuple(current_model.feature_columns):
        raise ValueError("hard-negative feature columns must match current_model")
    if shifted_labeled_frame.empty:
        return {
            "model": current_model,
            "pair_count": 0,
            "shift_pair_count": 0,
            "replay_pair_count": 0,
            "final_epoch_mean_loss": 0.0,
        }

    frames: list[pd.DataFrame] = []
    pairs: list[tuple[int, int, str, str]] = []
    offset = 0
    source_counts = {"shifted": 0, "replay": 0}

    def add_source(frame: pd.DataFrame | None, source: str) -> None:
        nonlocal offset
        if frame is None or frame.empty:
            return
        indexed = frame.reset_index(drop=True)
        frames.append(indexed)
        for _, case_rows in indexed.groupby("case_key", sort=False):
            source_indices = case_rows.index.to_numpy(dtype=np.int64)
            local_rows = case_rows.reset_index(drop=True)
            for positive, negative, pair_type in _mine_case_pairs(
                local_rows,
                current_model,
                config,
            ):
                pairs.append(
                    (
                        offset + int(source_indices[positive]),
                        offset + int(source_indices[negative]),
                        pair_type,
                        source,
                    )
                )
                source_counts[source] += 1
        offset += len(indexed)

    add_source(shifted_labeled_frame, "shifted")
    if replay_weight > 0:
        add_source(original_replay_frame, "replay")
    if not pairs:
        return {
            "model": current_model,
            "pair_count": 0,
            "shift_pair_count": 0,
            "replay_pair_count": 0,
            "final_epoch_mean_loss": 0.0,
        }

    indexed_frame = pd.concat(frames, ignore_index=True)
    matrix = _standardize_with_stats(
        indexed_frame,
        tuple(current_model.feature_columns),
        current_model.feature_means,
        current_model.feature_stds,
    )
    positive_indices = np.asarray([pair[0] for pair in pairs], dtype=np.int64)
    negative_indices = np.asarray([pair[1] for pair in pairs], dtype=np.int64)
    pair_weights = np.asarray(
        [
            float(config.pair_weights.get(pair_type, 1.0))
            * (float(replay_weight) if source == "replay" else 1.0)
            for _, _, pair_type, source in pairs
        ],
        dtype=np.float32,
    )

    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    device = torch.device(config.device)
    features = torch.from_numpy(matrix).to(device)
    positives = torch.from_numpy(positive_indices).to(device)
    negatives = torch.from_numpy(negative_indices).to(device)
    weights = torch.from_numpy(pair_weights).to(device)
    net = current_model._build_net().to(device)
    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )

    last_loss = 0.0
    for _ in range(int(config.epochs)):
        net.train()
        permutation = rng.permutation(len(pairs))
        epoch_loss = 0.0
        epoch_seen = 0
        for start in range(0, len(pairs), int(config.batch_size)):
            batch = torch.from_numpy(
                permutation[start : start + int(config.batch_size)]
            ).to(device)
            pos_scores = net(features.index_select(0, positives.index_select(0, batch)))
            neg_scores = net(features.index_select(0, negatives.index_select(0, batch)))
            batch_weights = weights.index_select(0, batch)
            if config.loss_type == "ranknet":
                temperature = max(float(config.temperature), 1e-6)
                pair_loss = F.softplus((neg_scores - pos_scores) / temperature)
            else:
                pair_loss = torch.clamp(
                    float(config.margin) - pos_scores + neg_scores,
                    min=0.0,
                )
            loss = (pair_loss * batch_weights).sum() / (
                batch_weights.sum() + 1e-8
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(batch)
            epoch_seen += len(batch)
        last_loss = epoch_loss / max(epoch_seen, 1)

    net.eval()
    state_dict = {
        key: value.detach().cpu().numpy() for key, value in net.state_dict().items()
    }
    model = PairwiseRankerModel(
        feature_columns=tuple(current_model.feature_columns),
        hidden_dim=int(current_model.hidden_dim),
        dropout=float(current_model.dropout),
        state_dict=state_dict,
        feature_means=list(current_model.feature_means),
        feature_stds=list(current_model.feature_stds),
    )
    return {
        "model": model,
        "pair_count": int(len(pairs)),
        "shift_pair_count": int(source_counts["shifted"]),
        "replay_pair_count": int(source_counts["replay"]),
        "final_epoch_mean_loss": float(last_loss),
    }
