"""Residual pairwise adaptation for shifted RCA selector data.

The adapter keeps a base selector frozen and learns a small residual correction
from labeled shifted cases:

    score_online(x, c) = score_base(x, c) + alpha_t * delta_adapter(x, c)

This is intended for oracle-label online adaptation experiments. It does not
claim unsupervised drift adaptation; every update uses revealed true labels for
the shifted cases seen so far.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from shift_rca.features.schema import CURATED_RERANKER_FEATURE_COLUMNS
from shift_rca.models.pairwise import PairwiseRankerConfig, build_hard_pairs, train_pairwise_reranker
from shift_rca.evaluation.ranking import TOP_K_VALUES, _evaluate_ranked_case, _score_case_metrics


ADAPTER_ARCHITECTURES = ("linear", "mlp", "bottleneck", "autoencoder")


@dataclass
class ResidualAdapterConfig:
    """Options for the small residual adapter."""

    feature_columns: tuple[str, ...] = CURATED_RERANKER_FEATURE_COLUMNS
    adapter_arch: str = "linear"
    hidden_dim: int = 16
    epochs_per_update: int = 20
    learning_rate: float = 5e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    margin: float = 1.0
    dropout: float = 0.0
    training_alpha: float = 1.0
    alpha_max: float = 1.0
    alpha_tau_cases: float = 10.0
    original_consistency_weight: float = 0.05
    reconstruction_weight: float = 0.0
    seed: int = 7
    device: str = "cpu"


class _LinearResidualNet(nn.Module):
    """Linear residual head, initialized at zero correction."""

    def __init__(self, n_features: int, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(n_features, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.dropout(x)).squeeze(-1)


class _MLPResidualNet(nn.Module):
    """One-hidden-layer residual head with zero initial output correction."""

    def __init__(self, n_features: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.input = nn.Linear(n_features, hidden_dim)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.activation(self.input(x))
        return self.output(self.dropout(hidden)).squeeze(-1)


class _BottleneckResidualNet(nn.Module):
    """Small encoder plus ranking head for an explicit low-dimensional representation."""

    def __init__(self, n_features: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.ReLU(),
        )
        self.dropout = nn.Dropout(dropout)
        self.ranking_head = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.ranking_head.weight)
        nn.init.zeros_(self.ranking_head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(x)
        return self.ranking_head(self.dropout(encoded)).squeeze(-1)


class _AutoencoderResidualNet(nn.Module):
    """Shared bottleneck with a ranking head and an input-reconstruction decoder."""

    def __init__(self, n_features: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.ReLU(),
        )
        self.dropout = nn.Dropout(dropout)
        self.ranking_head = nn.Linear(hidden_dim, 1)
        self.decoder = nn.Linear(hidden_dim, n_features)
        nn.init.zeros_(self.ranking_head.weight)
        nn.init.zeros_(self.ranking_head.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encode(x)
        return self.ranking_head(self.dropout(encoded)).squeeze(-1)

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encode(x))


def _build_residual_net(
    *,
    n_features: int,
    adapter_arch: str,
    hidden_dim: int,
    dropout: float,
) -> nn.Module:
    if adapter_arch == "linear":
        return _LinearResidualNet(n_features, dropout=dropout)
    if adapter_arch == "mlp":
        return _MLPResidualNet(n_features, hidden_dim=hidden_dim, dropout=dropout)
    if adapter_arch == "bottleneck":
        return _BottleneckResidualNet(n_features, hidden_dim=hidden_dim, dropout=dropout)
    if adapter_arch == "autoencoder":
        return _AutoencoderResidualNet(n_features, hidden_dim=hidden_dim, dropout=dropout)
    raise ValueError(f"unsupported adapter_arch: {adapter_arch}")


def residual_adapter_parameter_count(config: ResidualAdapterConfig) -> int:
    """Return trainable adapter parameters without changing the caller's RNG state."""
    with torch.random.fork_rng():
        net = _build_residual_net(
            n_features=len(config.feature_columns),
            adapter_arch=config.adapter_arch,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
        )
    return int(sum(parameter.numel() for parameter in net.parameters() if parameter.requires_grad))


@dataclass
class ResidualPairwiseAdapterModel:
    """Frozen base selector plus a learned residual correction."""

    base_model: Any
    feature_columns: tuple[str, ...]
    adapter_arch: str
    hidden_dim: int
    state_dict: dict[str, Any]
    feature_means: list[float]
    feature_stds: list[float]
    alpha: float = 0.0
    dropout: float = 0.0

    def _build_net(self) -> nn.Module:
        net = _build_residual_net(
            n_features=len(self.feature_columns),
            adapter_arch=self.adapter_arch,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        )
        tensor_state = {key: torch.tensor(value) for key, value in self.state_dict.items()}
        net.load_state_dict(tensor_state)
        net.eval()
        return net

    def _feature_matrix(self, frame: pd.DataFrame) -> np.ndarray:
        matrix = np.zeros((len(frame), len(self.feature_columns)), dtype=np.float32)
        for column_index, column_name in enumerate(self.feature_columns):
            values = pd.to_numeric(frame.get(column_name, 0.0), errors="coerce").fillna(0.0).to_numpy()
            mean = float(self.feature_means[column_index])
            std = float(self.feature_stds[column_index]) or 1.0
            matrix[:, column_index] = (values - mean) / std
        return matrix

    def base_score_frame(self, frame: pd.DataFrame) -> pd.Series:
        scores = self.base_model.score_frame(frame)
        return pd.to_numeric(scores, errors="coerce").fillna(0.0).astype(float)

    def adapter_score_frame(self, frame: pd.DataFrame) -> pd.Series:
        if frame.empty:
            return pd.Series([], index=frame.index, dtype=float)
        net = self._build_net()
        matrix = self._feature_matrix(frame)
        with torch.no_grad():
            scores = net(torch.from_numpy(matrix)).cpu().numpy()
        return pd.Series(scores, index=frame.index, dtype=float)

    def score_frame(self, frame: pd.DataFrame) -> pd.Series:
        base = self.base_score_frame(frame)
        if frame.empty or self.alpha == 0:
            return base
        residual = self.adapter_score_frame(frame)
        return base + float(self.alpha) * residual


def alpha_for_labeled_cases(n_labeled_cases: int, config: ResidualAdapterConfig) -> float:
    """Saturating evidence schedule for residual strength."""
    if n_labeled_cases <= 0 or config.alpha_max <= 0:
        return 0.0
    tau = max(float(config.alpha_tau_cases), 1e-6)
    return float(config.alpha_max) * (1.0 - float(np.exp(-float(n_labeled_cases) / tau)))


def _standardization_stats(
    frame: pd.DataFrame,
    feature_columns: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.zeros((len(frame), len(feature_columns)), dtype=np.float32)
    for column_index, column_name in enumerate(feature_columns):
        values = pd.to_numeric(frame.get(column_name, 0.0), errors="coerce").fillna(0.0).to_numpy()
        matrix[:, column_index] = values
    means = matrix.mean(axis=0) if len(matrix) else np.zeros(len(feature_columns), dtype=np.float32)
    stds = matrix.std(axis=0) if len(matrix) else np.ones(len(feature_columns), dtype=np.float32)
    stds = np.where(stds < 1e-8, 1.0, stds)
    return means.astype(np.float32), stds.astype(np.float32)


def initialize_residual_adapter(
    *,
    base_model: Any,
    normalization_frame: pd.DataFrame,
    config: ResidualAdapterConfig | None = None,
    alpha: float = 0.0,
) -> ResidualPairwiseAdapterModel:
    """Create a zero-residual adapter, so online score initially equals base score."""
    config = config or ResidualAdapterConfig()
    torch.manual_seed(config.seed)
    means, stds = _standardization_stats(normalization_frame, tuple(config.feature_columns))
    net = _build_residual_net(
        n_features=len(config.feature_columns),
        adapter_arch=config.adapter_arch,
        hidden_dim=config.hidden_dim,
        dropout=config.dropout,
    )
    state_dict = {key: value.detach().cpu().numpy() for key, value in net.state_dict().items()}
    return ResidualPairwiseAdapterModel(
        base_model=base_model,
        feature_columns=tuple(config.feature_columns),
        adapter_arch=config.adapter_arch,
        hidden_dim=int(config.hidden_dim),
        state_dict=state_dict,
        feature_means=means.tolist(),
        feature_stds=stds.tolist(),
        alpha=float(alpha),
        dropout=float(config.dropout),
    )


def _build_pair_records(feature_frame: pd.DataFrame) -> list[tuple[int, int, str]]:
    pair_records: list[tuple[int, int, str]] = []
    for _, case_rows in feature_frame.groupby("case_key", sort=False):
        pair_records.extend(build_hard_pairs(case_rows))
    return pair_records


def train_residual_pairwise_adapter(
    *,
    base_model: Any,
    shifted_labeled_frame: pd.DataFrame,
    config: ResidualAdapterConfig | None = None,
    original_replay_frame: pd.DataFrame | None = None,
    initial_adapter: ResidualPairwiseAdapterModel | None = None,
    normalization_frame: pd.DataFrame | None = None,
    alpha: float | None = None,
) -> dict[str, Any]:
    """Fit or update the residual adapter using labeled shifted cases.

    The base model is never updated. Pairwise labels are built only from
    `shifted_labeled_frame`; `original_replay_frame` is used as a consistency
    regularizer that keeps residual scores close to zero on original-distribution
    rows.
    """
    config = config or ResidualAdapterConfig()
    if config.adapter_arch not in ADAPTER_ARCHITECTURES:
        raise ValueError(f"unsupported adapter_arch: {config.adapter_arch}")
    if float(config.reconstruction_weight) < 0:
        raise ValueError("reconstruction_weight must be non-negative")
    if float(config.reconstruction_weight) > 0 and config.adapter_arch != "autoencoder":
        raise ValueError("reconstruction_weight is only supported by the autoencoder adapter")
    torch.manual_seed(config.seed)
    if initial_adapter is None:
        norm = normalization_frame
        if norm is None:
            norm_parts = [shifted_labeled_frame]
            if original_replay_frame is not None:
                norm_parts.append(original_replay_frame)
            norm = pd.concat(norm_parts, ignore_index=True) if norm_parts else shifted_labeled_frame
        adapter = initialize_residual_adapter(base_model=base_model, normalization_frame=norm, config=config)
    else:
        adapter = initial_adapter

    output_alpha = adapter.alpha if alpha is None else float(alpha)
    if shifted_labeled_frame.empty:
        adapter.alpha = output_alpha
        return {
            "model": adapter,
            "pair_count": 0,
            "final_epoch_mean_loss": 0.0,
            "alpha": output_alpha,
        }

    required = {"case_key", "exact_label_binary", "service", "root_service", "metric_family"}
    missing = required - set(shifted_labeled_frame.columns)
    if missing:
        raise ValueError(f"shifted_labeled_frame missing required columns: {sorted(missing)}")

    rng = np.random.default_rng(config.seed)

    indexed = shifted_labeled_frame.reset_index(drop=True)
    pair_records = _build_pair_records(indexed)
    if not pair_records:
        adapter.alpha = output_alpha
        return {
            "model": adapter,
            "pair_count": 0,
            "final_epoch_mean_loss": 0.0,
            "alpha": output_alpha,
        }

    device = torch.device(config.device)
    net = adapter._build_net().to(device)
    net.train()

    features = torch.from_numpy(adapter._feature_matrix(indexed)).to(device)
    base_scores = torch.from_numpy(adapter.base_score_frame(indexed).to_numpy(dtype=np.float32)).to(device)
    pos_indices = torch.tensor([pair[0] for pair in pair_records], dtype=torch.long, device=device)
    neg_indices = torch.tensor([pair[1] for pair in pair_records], dtype=torch.long, device=device)

    replay_features = None
    if (
        original_replay_frame is not None
        and not original_replay_frame.empty
        and float(config.original_consistency_weight) > 0
    ):
        replay_features = torch.from_numpy(adapter._feature_matrix(original_replay_frame.reset_index(drop=True))).to(device)

    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )

    n_pairs = len(pair_records)
    last_loss = 0.0
    last_margin_loss = 0.0
    last_reconstruction_loss = 0.0
    training_alpha = float(config.training_alpha)
    for _ in range(int(config.epochs_per_update)):
        permutation = rng.permutation(n_pairs)
        epoch_loss = 0.0
        epoch_seen = 0
        for batch_start in range(0, n_pairs, int(config.batch_size)):
            batch = permutation[batch_start : batch_start + int(config.batch_size)]
            batch_t = torch.from_numpy(batch).to(device)
            pos_t = pos_indices.index_select(0, batch_t)
            neg_t = neg_indices.index_select(0, batch_t)

            residual_scores = net(features)
            online_scores = base_scores + training_alpha * residual_scores
            margin_loss = torch.clamp(
                float(config.margin) - online_scores.index_select(0, pos_t) + online_scores.index_select(0, neg_t),
                min=0.0,
            ).mean()
            loss = margin_loss
            reconstruction_loss = torch.zeros((), device=device)
            if config.adapter_arch == "autoencoder" and float(config.reconstruction_weight) > 0:
                reconstruction = net.reconstruct(features)
                reconstruction_loss = torch.mean((reconstruction - features) ** 2)
                loss = loss + float(config.reconstruction_weight) * reconstruction_loss
            if replay_features is not None:
                replay_residual = net(replay_features)
                loss = loss + float(config.original_consistency_weight) * torch.mean(replay_residual**2)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item()) * len(batch)
            epoch_seen += len(batch)
            last_margin_loss = float(margin_loss.item())
            last_reconstruction_loss = float(reconstruction_loss.item())
        last_loss = epoch_loss / max(epoch_seen, 1)

    net.eval()
    state_dict = {key: value.detach().cpu().numpy() for key, value in net.state_dict().items()}
    updated = ResidualPairwiseAdapterModel(
        base_model=base_model,
        feature_columns=adapter.feature_columns,
        adapter_arch=adapter.adapter_arch,
        hidden_dim=adapter.hidden_dim,
        state_dict=state_dict,
        feature_means=adapter.feature_means,
        feature_stds=adapter.feature_stds,
        alpha=output_alpha,
        dropout=adapter.dropout,
    )
    return {
        "model": updated,
        "pair_count": int(n_pairs),
        "final_epoch_mean_loss": float(last_loss),
        "final_margin_loss": float(last_margin_loss),
        "final_reconstruction_loss": float(last_reconstruction_loss),
        "alpha": output_alpha,
    }


def _case_records_for_model(
    frame: pd.DataFrame,
    model,
    *,
    evaluation_split: str,
    heldout_group: str,
) -> list[dict]:
    records = []
    for case_key, case_rows in frame.groupby("case_key", sort=False):
        case_rows = case_rows.reset_index(drop=True)
        ranked_metrics = _score_case_metrics(case_rows, model)
        target_metric = str(case_rows.iloc[0]["target_metric"])
        target_service = str(case_rows.iloc[0]["root_service"])
        fault_type = str(case_rows.iloc[0]["fault_type"])
        case_eval = _evaluate_ranked_case(ranked_metrics, target_metric, target_service)
        row = {
            "evaluation_split": evaluation_split,
            "heldout_group": heldout_group,
            "case_key": str(case_key),
            "root_service": target_service,
            "fault_type": fault_type,
            "target_metric": target_metric,
            "top1_metric": ranked_metrics[0] if ranked_metrics else "",
        }
        for k in TOP_K_VALUES:
            row[f"metric_hit_at_{k}"] = int(case_eval["metric"][k])
            row[f"service_hit_at_{k}"] = int(case_eval["service"][k])
        records.append(row)
    return records


def _summarize_case_records(records: list[dict]) -> dict:
    if not records:
        return {
            "cases": 0,
            "metric_top1": 0.0,
            "metric_top3": 0.0,
            "metric_top5": 0.0,
            "metric_avg5": 0.0,
            "service_top1": 0.0,
            "service_top3": 0.0,
            "service_top5": 0.0,
            "service_avg5": 0.0,
        }
    frame = pd.DataFrame(records)
    cases = len(frame)
    return {
        "cases": int(cases),
        "metric_top1": float(frame["metric_hit_at_1"].mean()),
        "metric_top3": float(frame["metric_hit_at_3"].mean()),
        "metric_top5": float(frame["metric_hit_at_5"].mean()),
        "metric_avg5": float(sum(frame[f"metric_hit_at_{k}"].sum() for k in TOP_K_VALUES) / (len(TOP_K_VALUES) * cases)),
        "service_top1": float(frame["service_hit_at_1"].mean()),
        "service_top3": float(frame["service_hit_at_3"].mean()),
        "service_top5": float(frame["service_hit_at_5"].mean()),
        "service_avg5": float(sum(frame[f"service_hit_at_{k}"].sum() for k in TOP_K_VALUES) / (len(TOP_K_VALUES) * cases)),
    }


def _frame_for_case_keys(frame: pd.DataFrame, case_keys: list[str]) -> pd.DataFrame:
    if not case_keys:
        return frame.iloc[0:0].copy()
    return frame[frame["case_key"].astype(str).isin(set(case_keys))].reset_index(drop=True)


def _sample_original_replay(
    original_frame: pd.DataFrame,
    *,
    case_count: int,
    seed: int,
) -> pd.DataFrame:
    if case_count <= 0:
        return original_frame.iloc[0:0].copy()
    case_keys = original_frame["case_key"].astype(str).drop_duplicates().tolist()
    rng = np.random.default_rng(seed)
    selected = rng.choice(case_keys, size=min(case_count, len(case_keys)), replace=False).tolist()
    return _frame_for_case_keys(original_frame, selected)


def run_oracle_residual_online_adaptation(
    *,
    original_frame: pd.DataFrame,
    shifted_frame: pd.DataFrame,
    base_config: PairwiseRankerConfig | None = None,
    adapter_config: ResidualAdapterConfig | None = None,
    batch_size: int = 5,
    stream_seed: int = 23,
    original_replay_cases: int = 20,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Run prequential oracle-label residual adaptation on shifted cases."""
    if original_frame.empty:
        raise ValueError("original_frame is empty")
    if shifted_frame.empty:
        raise ValueError("shifted_frame is empty")
    if "case_key" not in original_frame.columns or "case_key" not in shifted_frame.columns:
        raise ValueError("both frames must include case_key")

    adapter_config = adapter_config or ResidualAdapterConfig()
    base_config = base_config or PairwiseRankerConfig(
        feature_columns=tuple(adapter_config.feature_columns),
        epochs=5,
        seed=adapter_config.seed,
    )

    base_model = train_pairwise_reranker(original_frame.reset_index(drop=True), config=base_config)["model"]
    current_model = initialize_residual_adapter(
        base_model=base_model,
        normalization_frame=original_frame,
        config=adapter_config,
        alpha=0.0,
    )

    case_keys = shifted_frame["case_key"].astype(str).drop_duplicates().tolist()
    rng = np.random.default_rng(stream_seed)
    stream = list(rng.permutation(case_keys))

    curve_rows: list[dict[str, Any]] = []
    all_case_records: list[dict] = []
    observed: list[str] = []

    def evaluate(keys: list[str], split: str, group: str) -> tuple[dict, list[dict]]:
        records = _case_records_for_model(
            _frame_for_case_keys(shifted_frame, keys),
            current_model,
            evaluation_split=split,
            heldout_group=group,
        )
        return _summarize_case_records(records), records

    initial_summary, initial_records = evaluate(stream, "all_shifted_before_update", "seen_0")
    curve_rows.append(
        {
            "step": 0,
            "phase": "before_update_all_shifted",
            "seen_shift_cases": 0,
            "alpha": 0.0,
            "eval_cases": len(stream),
            **initial_summary,
        }
    )
    all_case_records.extend(initial_records)

    for start in range(0, len(stream), batch_size):
        step = start // batch_size + 1
        batch = stream[start : start + batch_size]
        future = stream[start:]

        batch_summary, batch_records = evaluate(batch, "batch_pre_update", f"batch_{step}")
        curve_rows.append(
            {
                "step": step,
                "phase": "batch_pre_update",
                "seen_shift_cases": len(observed),
                "alpha": float(current_model.alpha),
                "eval_cases": len(batch),
                "batch_cases": "|".join(batch),
                **batch_summary,
            }
        )
        all_case_records.extend(batch_records)

        future_summary, future_records = evaluate(future, "future_pre_update", f"seen_{len(observed)}")
        curve_rows.append(
            {
                "step": step,
                "phase": "future_pre_update",
                "seen_shift_cases": len(observed),
                "alpha": float(current_model.alpha),
                "eval_cases": len(future),
                **future_summary,
            }
        )
        all_case_records.extend(future_records)

        observed.extend(batch)
        new_alpha = alpha_for_labeled_cases(len(observed), adapter_config)
        replay_frame = _sample_original_replay(
            original_frame,
            case_count=original_replay_cases,
            seed=adapter_config.seed + step,
        )
        updated = train_residual_pairwise_adapter(
            base_model=base_model,
            shifted_labeled_frame=_frame_for_case_keys(shifted_frame, observed),
            config=adapter_config,
            original_replay_frame=replay_frame,
            initial_adapter=current_model,
            normalization_frame=original_frame,
            alpha=new_alpha,
        )
        current_model = updated["model"]

    final_summary, final_records = evaluate(stream, "all_shifted_after_all_labels", f"seen_{len(observed)}")
    curve_rows.append(
        {
            "step": len(stream) // batch_size + 1,
            "phase": "after_all_labels_all_shifted",
            "seen_shift_cases": len(observed),
            "alpha": float(current_model.alpha),
            "eval_cases": len(stream),
            **final_summary,
        }
    )
    all_case_records.extend(final_records)

    curve = pd.DataFrame(curve_rows)
    case_records = pd.DataFrame(all_case_records)
    preq = case_records[case_records["evaluation_split"] == "batch_pre_update"]
    preq_summary = _summarize_case_records(preq.to_dict(orient="records"))
    summary = {
        "protocol": "residual_pairwise_oracle_online_adaptation",
        "batch_size": int(batch_size),
        "stream_seed": int(stream_seed),
        "original_replay_cases": int(original_replay_cases),
        "stream_order": stream,
        "base_config": asdict(base_config),
        "adapter_config": asdict(adapter_config),
        "initial_all_shifted": initial_summary,
        "prequential_batch_before_update": preq_summary,
        "final_after_all_shift_labels_seen_eval": final_summary,
    }
    return summary, curve, case_records


def _format_summary(summary: dict) -> str:
    def row(name: str, block: dict) -> str:
        return (
            f"{name:<34} "
            f"top1={block['metric_top1']:.4f} "
            f"top3={block['metric_top3']:.4f} "
            f"top5={block['metric_top5']:.4f}"
        )

    return "\n".join(
        [
            row("initial_all_shifted", summary["initial_all_shifted"]),
            row("prequential", summary["prequential_batch_before_update"]),
            row("final_after_seen_labels", summary["final_after_all_shift_labels_seen_eval"]),
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-frame", type=Path, required=True)
    parser.add_argument("--shifted-frame", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--curve-output", type=Path, default=None)
    parser.add_argument("--case-records-output", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--stream-seed", type=int, default=23)
    parser.add_argument("--base-epochs", type=int, default=5)
    parser.add_argument("--adapter-arch", choices=ADAPTER_ARCHITECTURES, default="linear")
    parser.add_argument("--adapter-hidden-dim", type=int, default=16)
    parser.add_argument("--adapter-epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--alpha-max", type=float, default=1.0)
    parser.add_argument("--alpha-tau-cases", type=float, default=10.0)
    parser.add_argument("--original-replay-cases", type=int, default=20)
    parser.add_argument("--original-consistency-weight", type=float, default=0.05)
    parser.add_argument("--reconstruction-weight", type=float, default=0.0)
    args = parser.parse_args(argv)

    original_frame = pd.read_csv(args.original_frame)
    shifted_frame = pd.read_csv(args.shifted_frame)
    feature_columns = tuple(CURATED_RERANKER_FEATURE_COLUMNS)
    base_config = PairwiseRankerConfig(
        feature_columns=feature_columns,
        epochs=args.base_epochs,
        seed=args.seed,
    )
    adapter_config = ResidualAdapterConfig(
        feature_columns=feature_columns,
        adapter_arch=args.adapter_arch,
        hidden_dim=args.adapter_hidden_dim,
        epochs_per_update=args.adapter_epochs,
        seed=args.seed,
        alpha_max=args.alpha_max,
        alpha_tau_cases=args.alpha_tau_cases,
        original_consistency_weight=args.original_consistency_weight,
        reconstruction_weight=args.reconstruction_weight,
    )
    summary, curve, case_records = run_oracle_residual_online_adaptation(
        original_frame=original_frame,
        shifted_frame=shifted_frame,
        base_config=base_config,
        adapter_config=adapter_config,
        batch_size=args.batch_size,
        stream_seed=args.stream_seed,
        original_replay_cases=args.original_replay_cases,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    curve_path = args.curve_output or args.output.with_name(args.output.stem + "_curve.csv")
    records_path = args.case_records_output or args.output.with_name(args.output.stem + "_case_records.csv")
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    records_path.parent.mkdir(parents=True, exist_ok=True)
    curve.to_csv(curve_path, index=False)
    case_records.to_csv(records_path, index=False)
    summary["curve_csv"] = str(curve_path)
    summary["case_records_csv"] = str(records_path)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(_format_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
