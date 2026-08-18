"""Listwise reranker for the RCA evidence selector.

Same 2-layer MLP architecture as `pairwise_model._RankerNet` so any difference in
results is attributable to the loss formulation, not capacity. Two losses are supported:

- ``softmax_ce`` — canonical listwise softmax cross-entropy with a single positive
  per case (ListNet top-1 / Plackett-Luce with partial top-1 label). Optimizes
  ``-s_pos + logsumexp(scores)`` per case.
- ``weighted`` — weighted partition function using the same hard-negative
  categorization the pairwise model uses (``same_service`` / ``propagated_latency``
  / ``other``). Optimizes ``-s_pos + log(sum_i w_i * exp(s_i))``. This is the
  listwise analog of pairwise hard-pair weighting — high-weight negatives
  contribute more to the partition function, so the gradient pushes them down
  harder.

The model exposes ``score_frame(df) -> pd.Series`` so it slots into the existing
CV scaffolding via ``cross_validate_with_train_fn``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from shift_rca.features.schema import DEFAULT_RERANKER_FEATURE_COLUMNS
from shift_rca.models.pairwise import _RankerNet, _build_feature_matrix, _standardize_with_stats
from shift_rca.evaluation.ranking import cross_validate_with_train_fn


NEGATIVE_TYPES = ("same_service", "propagated_latency", "other")
LOSS_TYPES = ("softmax_ce", "weighted")


@dataclass
class ListwiseRankerConfig:
    """Training options for the listwise reranker."""

    feature_columns: tuple[str, ...] = DEFAULT_RERANKER_FEATURE_COLUMNS
    hidden_dim: int = 32
    epochs: int = 40
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    cases_per_batch: int = 16
    dropout: float = 0.1
    loss_type: str = "softmax_ce"
    negative_weights: dict[str, float] = field(
        default_factory=lambda: {"same_service": 2.0, "propagated_latency": 1.5, "other": 1.0}
    )
    temperature: float = 1.0
    seed: int = 7
    device: str = "cpu"


@dataclass
class ListwiseRankerModel:
    """Serializable wrapper mirroring the PairwiseRankerModel API."""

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
            "model_type": "listwise_ranker",
            "feature_columns": list(self.feature_columns),
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "state_dict": {key: value.tolist() for key, value in self.state_dict.items()},
            "feature_means": list(self.feature_means),
            "feature_stds": list(self.feature_stds),
        }


def _categorize_negative(
    neg_service: str,
    neg_family: str,
    root_service: str,
) -> str:
    """Same categorization as ``pairwise_model.build_hard_pairs`` so configs stay comparable."""
    if neg_service == root_service:
        return "same_service"
    if neg_family == "latency":
        return "propagated_latency"
    return "other"


def _build_case_records(
    indexed_frame: pd.DataFrame,
    weight_lookup: dict[str, float],
) -> list[dict[str, Any]]:
    """For each case, collect row indices, the positive row, and per-row negative weights.

    Skips cases with no positive (no exact-label row) — these are unlearnable under
    a single-positive listwise loss. Positive rows always get weight 1.0.
    """
    if "exact_label_binary" not in indexed_frame.columns:
        raise ValueError("feature_frame must include exact_label_binary")
    family_series = indexed_frame.get(
        "metric_family", pd.Series("", index=indexed_frame.index)
    ).astype(str)

    cases: list[dict[str, Any]] = []
    for case_key, case_rows in indexed_frame.groupby("case_key", sort=False):
        labels = case_rows["exact_label_binary"].astype(int).to_numpy()
        positives = np.where(labels == 1)[0]
        if positives.size == 0:
            continue
        local_pos = int(positives[0])
        row_indices = case_rows.index.to_numpy(dtype=np.int64)
        pos_global = int(row_indices[local_pos])

        root_service = str(case_rows.iloc[local_pos]["root_service"])
        weights = np.ones(len(case_rows), dtype=np.float32)
        category_counts = {neg_type: 0 for neg_type in NEGATIVE_TYPES}
        for local_idx, (_, row) in enumerate(case_rows.iterrows()):
            if local_idx == local_pos:
                continue
            neg_service = str(row.get("service", ""))
            neg_family = str(family_series.at[row.name])
            category = _categorize_negative(neg_service, neg_family, root_service)
            weights[local_idx] = float(weight_lookup.get(category, 1.0))
            category_counts[category] += 1

        cases.append(
            {
                "case_key": str(case_key),
                "row_indices": row_indices,
                "pos_global": pos_global,
                "local_pos": local_pos,
                "weights": weights,
                "category_counts": category_counts,
            }
        )
    return cases


def train_listwise_reranker(
    feature_frame: pd.DataFrame,
    config: ListwiseRankerConfig | None = None,
) -> dict[str, Any]:
    """Train the listwise reranker and return a serializable model wrapper."""
    config = config or ListwiseRankerConfig()
    if config.loss_type not in LOSS_TYPES:
        raise ValueError(f"loss_type must be one of {LOSS_TYPES}, got {config.loss_type!r}")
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

    weight_lookup = config.negative_weights if config.loss_type == "weighted" else {}
    cases = _build_case_records(indexed_frame, weight_lookup)
    if not cases:
        raise ValueError("no training cases with positive labels found")

    device = torch.device(config.device)
    features_tensor = torch.from_numpy(standardized).to(device)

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

    aggregated_counts = {neg_type: 0 for neg_type in NEGATIVE_TYPES}
    for case in cases:
        for neg_type, count in case["category_counts"].items():
            aggregated_counts[neg_type] += count

    use_weighted = config.loss_type == "weighted"
    inv_temperature = 1.0 / max(config.temperature, 1e-6)
    last_loss = float("nan")
    n_cases = len(cases)

    for _ in range(config.epochs):
        net.train()
        permutation = rng.permutation(n_cases)
        epoch_loss = 0.0
        epoch_seen = 0
        for batch_start in range(0, n_cases, config.cases_per_batch):
            batch_case_idxs = permutation[batch_start : batch_start + config.cases_per_batch]
            optimizer.zero_grad()
            batch_loss = torch.zeros((), device=device)
            for case_idx in batch_case_idxs:
                case = cases[int(case_idx)]
                rows = torch.from_numpy(case["row_indices"].copy()).to(device)
                case_features = features_tensor.index_select(0, rows)
                case_scores = net(case_features) * inv_temperature

                pos_local = case["local_pos"]
                pos_score = case_scores[pos_local]
                if use_weighted:
                    log_weights = torch.from_numpy(
                        np.log(case["weights"]).astype(np.float32).copy()
                    ).to(device)
                    log_partition = torch.logsumexp(case_scores + log_weights, dim=0)
                else:
                    log_partition = torch.logsumexp(case_scores, dim=0)
                batch_loss = batch_loss + (log_partition - pos_score)
            batch_loss = batch_loss / max(len(batch_case_idxs), 1)
            batch_loss.backward()
            optimizer.step()

            epoch_loss += float(batch_loss.item()) * len(batch_case_idxs)
            epoch_seen += len(batch_case_idxs)
        last_loss = epoch_loss / max(epoch_seen, 1)

    net.eval()
    state_dict = {key: value.detach().cpu().numpy() for key, value in net.state_dict().items()}
    model = ListwiseRankerModel(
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
        "train_cases": n_cases,
        "loss_type": config.loss_type,
        "negative_counts_by_type": aggregated_counts,
        "final_epoch_mean_loss": last_loss,
    }


def fine_tune_listwise_reranker(
    base_model: Any,
    shifted_labeled_frame: pd.DataFrame,
    *,
    config: ListwiseRankerConfig | None = None,
    original_replay_frame: pd.DataFrame | None = None,
    replay_weight: float = 0.5,
    teacher_model: Any | None = None,
    distillation_weight: float = 0.0,
    distillation_temperature: float = 1.0,
) -> dict[str, Any]:
    """Continue a compatible selector with listwise labels and optional distillation.

    The pairwise and listwise selectors share the same network architecture, so
    a pairwise-trained base can be adapted with a listwise objective. Feature
    standardization remains fixed to the original base statistics.
    """
    if shifted_labeled_frame.empty:
        return {
            "model": base_model,
            "train_rows": 0,
            "train_cases": 0,
            "shift_case_count": 0,
            "replay_case_count": 0,
            "final_epoch_mean_loss": 0.0,
            "final_ranking_loss": 0.0,
            "final_distillation_loss": 0.0,
        }

    config = config or ListwiseRankerConfig(
        feature_columns=tuple(base_model.feature_columns),
        hidden_dim=int(base_model.hidden_dim),
        dropout=float(base_model.dropout),
    )
    if config.loss_type not in LOSS_TYPES:
        raise ValueError(f"loss_type must be one of {LOSS_TYPES}, got {config.loss_type!r}")
    if tuple(config.feature_columns) != tuple(base_model.feature_columns):
        raise ValueError("fine-tune config feature_columns must match base_model feature_columns")
    if int(config.hidden_dim) != int(base_model.hidden_dim):
        raise ValueError("fine-tune config hidden_dim must match base_model hidden_dim")
    if float(replay_weight) < 0:
        raise ValueError("replay_weight must be non-negative")
    if float(distillation_weight) < 0:
        raise ValueError("distillation_weight must be non-negative")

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
    weight_lookup = config.negative_weights if config.loss_type == "weighted" else {}

    frames: list[pd.DataFrame] = []
    cases: list[dict[str, Any]] = []
    row_offset = 0

    def add_source(frame: pd.DataFrame | None, source: str, supervised_weight: float) -> None:
        nonlocal row_offset
        if frame is None or frame.empty or supervised_weight <= 0:
            return
        indexed = frame.reset_index(drop=True)
        source_cases = _build_case_records(indexed, weight_lookup)
        for case in source_cases:
            adjusted = dict(case)
            adjusted["row_indices"] = case["row_indices"] + row_offset
            adjusted["pos_global"] = int(case["pos_global"]) + row_offset
            adjusted["source"] = source
            adjusted["supervised_weight"] = float(supervised_weight)
            cases.append(adjusted)
        frames.append(indexed)
        row_offset += len(indexed)

    add_source(shifted_labeled_frame, "shifted", 1.0)
    add_source(original_replay_frame, "replay", float(replay_weight))
    if not cases:
        return {
            "model": base_model,
            "train_rows": int(sum(len(frame) for frame in frames)),
            "train_cases": 0,
            "shift_case_count": 0,
            "replay_case_count": 0,
            "final_epoch_mean_loss": 0.0,
            "final_ranking_loss": 0.0,
            "final_distillation_loss": 0.0,
        }

    indexed_frame = pd.concat(frames, ignore_index=True)
    standardized = _standardize_with_stats(
        indexed_frame,
        tuple(config.feature_columns),
        base_model.feature_means,
        base_model.feature_stds,
    )

    device = torch.device(config.device)
    features_tensor = torch.from_numpy(standardized).to(device)
    teacher_scores_tensor = None
    if float(distillation_weight) > 0:
        teacher = teacher_model or base_model
        teacher_scores = teacher.score_frame(indexed_frame).to_numpy(dtype=np.float32)
        teacher_scores_tensor = torch.from_numpy(teacher_scores).to(device)

    net = base_model._build_net().to(device)
    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )

    use_weighted = config.loss_type == "weighted"
    inv_temperature = 1.0 / max(float(config.temperature), 1e-6)
    distill_temperature = max(float(distillation_temperature), 1e-6)
    last_loss = 0.0
    last_ranking_loss = 0.0
    last_distillation_loss = 0.0

    for _ in range(int(config.epochs)):
        net.train()
        permutation = rng.permutation(len(cases))
        epoch_loss = 0.0
        epoch_ranking = 0.0
        epoch_distillation = 0.0
        epoch_seen = 0
        for batch_start in range(0, len(cases), int(config.cases_per_batch)):
            batch_indices = permutation[batch_start : batch_start + int(config.cases_per_batch)]
            batch_loss = torch.zeros((), device=device)
            batch_ranking = torch.zeros((), device=device)
            batch_distillation = torch.zeros((), device=device)
            total_case_weight = 0.0

            for case_index in batch_indices:
                case = cases[int(case_index)]
                rows = torch.from_numpy(case["row_indices"].copy()).to(device)
                case_scores = net(features_tensor.index_select(0, rows)) * inv_temperature
                positive_score = case_scores[int(case["local_pos"])]
                if use_weighted:
                    log_weights = torch.from_numpy(
                        np.log(case["weights"]).astype(np.float32).copy()
                    ).to(device)
                    log_partition = torch.logsumexp(case_scores + log_weights, dim=0)
                else:
                    log_partition = torch.logsumexp(case_scores, dim=0)
                case_weight = float(case["supervised_weight"])
                ranking_loss = log_partition - positive_score
                batch_ranking = batch_ranking + case_weight * ranking_loss
                batch_loss = batch_loss + case_weight * ranking_loss
                total_case_weight += case_weight

                if (
                    teacher_scores_tensor is not None
                    and case["source"] == "replay"
                    and float(distillation_weight) > 0
                ):
                    student_log_probs = F.log_softmax(case_scores / distill_temperature, dim=0)
                    teacher_probs = F.softmax(
                        teacher_scores_tensor.index_select(0, rows) / distill_temperature,
                        dim=0,
                    )
                    distillation_loss = F.kl_div(
                        student_log_probs,
                        teacher_probs,
                        reduction="sum",
                    ) * (distill_temperature**2)
                    batch_distillation = batch_distillation + distillation_loss
                    batch_loss = batch_loss + float(distillation_weight) * distillation_loss

            denominator = max(total_case_weight, 1e-8)
            batch_loss = batch_loss / denominator
            batch_ranking = batch_ranking / denominator
            batch_distillation = batch_distillation / denominator

            optimizer.zero_grad()
            batch_loss.backward()
            optimizer.step()

            epoch_loss += float(batch_loss.item()) * len(batch_indices)
            epoch_ranking += float(batch_ranking.item()) * len(batch_indices)
            epoch_distillation += float(batch_distillation.item()) * len(batch_indices)
            epoch_seen += len(batch_indices)

        last_loss = epoch_loss / max(epoch_seen, 1)
        last_ranking_loss = epoch_ranking / max(epoch_seen, 1)
        last_distillation_loss = epoch_distillation / max(epoch_seen, 1)

    net.eval()
    state_dict = {key: value.detach().cpu().numpy() for key, value in net.state_dict().items()}
    model = ListwiseRankerModel(
        feature_columns=tuple(base_model.feature_columns),
        hidden_dim=int(base_model.hidden_dim),
        dropout=float(base_model.dropout),
        state_dict=state_dict,
        feature_means=list(base_model.feature_means),
        feature_stds=list(base_model.feature_stds),
    )
    return {
        "model": model,
        "train_rows": int(len(indexed_frame)),
        "train_cases": int(len(cases)),
        "shift_case_count": int(sum(case["source"] == "shifted" for case in cases)),
        "replay_case_count": int(sum(case["source"] == "replay" for case in cases)),
        "final_epoch_mean_loss": float(last_loss),
        "final_ranking_loss": float(last_ranking_loss),
        "final_distillation_loss": float(last_distillation_loss),
    }


def cross_validate_listwise_reranker(
    feature_frame: pd.DataFrame,
    config: ListwiseRankerConfig | None = None,
    group_column: str = "case_key",
) -> dict:
    """Leave-one-group-out CV for the listwise reranker."""
    config = config or ListwiseRankerConfig()
    return cross_validate_with_train_fn(
        feature_frame,
        train_fn=lambda train_frame: train_listwise_reranker(train_frame, config=config),
        group_column=group_column,
    )
