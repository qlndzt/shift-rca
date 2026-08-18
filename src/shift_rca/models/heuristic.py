"""Selector scoring and diversity-constrained selection."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from shift_rca.data.records import build_service_item_frame
from shift_rca.features.schema import build_reranker_feature_frame
from shift_rca.models.selector import WeightedSumSelectorModel, build_selector_model


@dataclass
class SelectorConfig:
    """Configuration for metric-item scoring and top-k selection."""

    variant: str = "baseline"
    top_k_metrics: int = 15
    max_metrics_per_service: int = 3
    service_focus_weight: float = 0.85
    service_earlyness_weight: float = 0.25
    topology_bonus_weight: float = 0.10
    intra_service_weight: float = 0.0
    family_balance_weight: float = 0.0
    latency_penalty_weight: float = 0.0


@dataclass
class SelectionResult:
    """Scored candidate items and the selected compact context."""

    metric_items: pd.DataFrame
    service_items: pd.DataFrame
    selected_items: pd.DataFrame
    ranked_metrics: list[str]
    ranked_services: list[str]
    config: SelectorConfig


def resolve_selector_config(config: SelectorConfig | None = None) -> SelectorConfig:
    """Fill in variant-specific default weights."""
    config = config or SelectorConfig()
    variant = (config.variant or "baseline").strip().lower()
    config.variant = variant

    defaults = {
        "baseline": (0.0, 0.0, 0.0),
        "intra_service": (0.45, 0.0, 0.0),
        "family_balance": (0.0, 0.30, 0.18),
        "hybrid": (0.45, 0.30, 0.18),
        "log_specificity": (0.0, 0.0, 0.0),
        "log_specificity_family": (0.0, 0.30, 0.18),
    }
    intra_weight, family_weight, latency_weight = defaults.get(
        variant,
        defaults["baseline"],
    )
    if config.intra_service_weight == 0.0:
        config.intra_service_weight = intra_weight
    if config.family_balance_weight == 0.0:
        config.family_balance_weight = family_weight
    if config.latency_penalty_weight == 0.0:
        config.latency_penalty_weight = latency_weight
    return config


def _normalize_minmax(series: pd.Series) -> pd.Series:
    """Normalize a numeric series into the `[0, 1]` range."""
    series = pd.to_numeric(series, errors="coerce").fillna(0.0)
    if series.empty:
        return series
    low = float(series.min())
    high = float(series.max())
    if abs(high - low) < 1e-12:
        if high == 0.0:
            return pd.Series(0.0, index=series.index, dtype=float)
        return pd.Series(1.0, index=series.index, dtype=float)
    return (series - low) / (high - low)


def _compute_service_scores(service_items: pd.DataFrame, config: SelectorConfig) -> pd.DataFrame:
    """Compute service-level importance scores from aggregated metric items."""
    if service_items.empty:
        return service_items.copy()

    scored = service_items.copy()
    onset_values = pd.to_numeric(scored["earliest_onset_sec"], errors="coerce")
    finite_onsets = onset_values[np.isfinite(onset_values)]
    if finite_onsets.empty:
        service_earlyness = pd.Series(0.0, index=scored.index, dtype=float)
    else:
        onset_series = onset_values.fillna(finite_onsets.max())
        max_onset = float(max(finite_onsets.max(), 1.0))
        service_earlyness = 1.0 - (onset_series / max_onset).clip(lower=0.0, upper=1.0)

    topology_signal = pd.Series(0.0, index=scored.index, dtype=float)
    if "reachable_abnormal_service_count" in scored.columns:
        topology_signal = topology_signal + _normalize_minmax(scored["reachable_abnormal_service_count"])
    if "service_outdegree" in scored.columns:
        topology_signal = topology_signal + _normalize_minmax(scored["service_outdegree"])
    strong_family_bonus = pd.Series(0.0, index=scored.index, dtype=float)
    non_latency_support = pd.Series(0.0, index=scored.index, dtype=float)
    latency_dominance_penalty = pd.Series(0.0, index=scored.index, dtype=float)
    if "strong_family_count" in scored.columns:
        strong_family_bonus = _normalize_minmax(scored["strong_family_count"])
    if "top_non_latency_metric_score" in scored.columns:
        non_latency_support = _normalize_minmax(scored["top_non_latency_metric_score"])
    if "top_latency_metric_score" in scored.columns and "top_non_latency_metric_score" in scored.columns:
        latency_dominance_penalty = _normalize_minmax(
            scored["top_latency_metric_score"].fillna(0.0)
            - scored["top_non_latency_metric_score"].fillna(0.0)
        )

    scored["service_earlyness"] = service_earlyness
    scored["service_score_raw"] = (
        scored["top_metric_base_score"]
        + 0.65 * scored["mean_top_metric_base_score"]
        + 0.30 * scored["mean_persistence_ratio"]
        + 0.25 * scored["mean_earlyness"]
        + 0.08 * scored["strong_metric_count"].clip(upper=5)
        + 0.06 * scored["persistent_metric_count"].clip(upper=5)
        + 0.06 * scored["early_metric_count"].clip(upper=5)
        + (config.family_balance_weight * strong_family_bonus)
        + (0.20 * config.family_balance_weight * non_latency_support)
        - (0.10 * config.latency_penalty_weight * latency_dominance_penalty)
        + (config.topology_bonus_weight * topology_signal)
    )
    scored["service_score_norm"] = _normalize_minmax(scored["service_score_raw"])
    return scored.sort_values(
        by=["service_score_raw", "top_metric_base_score", "service"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def _add_within_service_features(scored_metrics: pd.DataFrame) -> pd.DataFrame:
    """Compute within-service metric-rank features used by improved variants."""
    scored = scored_metrics.copy()
    scored["within_service_rank_norm"] = 0.0
    scored["within_service_log_zscore_share"] = 0.0
    scored["within_service_log_rel_change_share"] = 0.0

    for service, group in scored.groupby("service", sort=False):
        group = group.copy()
        group["rank_order"] = group["metric_base_score"].rank(method="first", ascending=False)
        denom = max(len(group) - 1, 1)
        rank_norm = 1.0 - ((group["rank_order"] - 1.0) / float(denom))
        zmax = float(group["log_robust_zscore_score"].max()) if "log_robust_zscore_score" in group.columns else 0.0
        relmax = float(group["log_abs_rel_change_score"].max()) if "log_abs_rel_change_score" in group.columns else 0.0
        zshare = (
            group["log_robust_zscore_score"] / zmax
            if zmax > 0.0
            else pd.Series(0.0, index=group.index, dtype=float)
        )
        relshare = (
            group["log_abs_rel_change_score"] / relmax
            if relmax > 0.0
            else pd.Series(0.0, index=group.index, dtype=float)
        )
        scored.loc[group.index, "within_service_rank_norm"] = rank_norm
        scored.loc[group.index, "within_service_log_zscore_share"] = zshare
        scored.loc[group.index, "within_service_log_rel_change_share"] = relshare
    return scored


def _family_prevalence_map(scored_metrics: pd.DataFrame) -> pd.DataFrame:
    """Estimate how widespread each metric family is across services."""
    rows = []
    for family, group in scored_metrics.groupby("metric_family", sort=False):
        strong_services = set(
            group.loc[group["metric_base_score"] >= 3.0, "service"].astype(str).tolist()
        )
        candidate_services = set(group["service"].astype(str).tolist())
        rows.append(
            {
                "metric_family": family,
                "family_service_prevalence": len(candidate_services),
                "family_strong_service_prevalence": len(strong_services),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["metric_family", "family_service_prevalence", "family_strong_service_prevalence"])
    prevalence = pd.DataFrame(rows)
    prevalence["family_service_prevalence_norm"] = _normalize_minmax(prevalence["family_service_prevalence"])
    prevalence["family_strong_service_prevalence_norm"] = _normalize_minmax(
        prevalence["family_strong_service_prevalence"]
    )
    return prevalence


def select_metric_items(
    metric_items: pd.DataFrame,
    config: SelectorConfig | None = None,
    model: WeightedSumSelectorModel | None = None,
    reranker_model=None,
) -> SelectionResult:
    """Score metric items, aggregate service evidence, and pick a compact top-k context."""
    config = resolve_selector_config(config)
    model = model or build_selector_model(config.variant)

    if metric_items.empty:
        empty = pd.DataFrame()
        return SelectionResult(
            metric_items=empty,
            service_items=empty,
            selected_items=empty,
            ranked_metrics=[],
            ranked_services=[],
            config=config,
        )

    scored_metrics = metric_items.copy()
    scored_metrics["metric_base_score"] = model.score_frame(scored_metrics)
    scored_metrics = _add_within_service_features(scored_metrics)
    service_items = build_service_item_frame(scored_metrics)
    service_items = _compute_service_scores(service_items, config)
    family_prevalence = _family_prevalence_map(scored_metrics)

    scored_metrics = scored_metrics.merge(
        service_items[
            [
                "service",
                "service_score_raw",
                "service_score_norm",
                "service_earlyness",
                "strong_family_count",
                "non_latency_strong_family_count",
                "top_non_latency_metric_score",
                "top_latency_metric_score",
            ]
        ],
        on="service",
        how="left",
    )
    scored_metrics = scored_metrics.merge(
        family_prevalence,
        on="metric_family",
        how="left",
    )
    scored_metrics["strong_family_count_norm"] = _normalize_minmax(scored_metrics["strong_family_count"])
    scored_metrics["top_non_latency_metric_score_norm"] = _normalize_minmax(
        scored_metrics["top_non_latency_metric_score"]
    )
    latency_symptom_penalty = (
        (scored_metrics["metric_family"] == "latency").astype(float)
        * scored_metrics["family_strong_service_prevalence_norm"].fillna(0.0)
        * (1.0 - scored_metrics["top_non_latency_metric_score_norm"].fillna(0.0))
    )
    within_service_bonus = (
        0.40 * scored_metrics["within_service_rank_norm"].fillna(0.0)
        + 0.35 * scored_metrics["within_service_log_zscore_share"].fillna(0.0)
        + 0.25 * scored_metrics["within_service_log_rel_change_share"].fillna(0.0)
    )
    family_balance_bonus = (
        0.55 * scored_metrics["strong_family_count_norm"].fillna(0.0)
        + 0.45 * scored_metrics["top_non_latency_metric_score_norm"].fillna(0.0)
    )
    scored_metrics["metric_final_score_heuristic"] = (
        scored_metrics["metric_base_score"]
        + (config.service_focus_weight * scored_metrics["service_score_norm"].fillna(0.0))
        + (config.service_earlyness_weight * scored_metrics["service_earlyness"].fillna(0.0))
        + (config.intra_service_weight * within_service_bonus)
        + (config.family_balance_weight * family_balance_bonus)
        - (config.latency_penalty_weight * latency_symptom_penalty)
    )
    if reranker_model is not None:
        reranker_frame = build_reranker_feature_frame(scored_metrics)
        scored_metrics["metric_final_score"] = reranker_model.score_frame(reranker_frame)
    else:
        scored_metrics["metric_final_score"] = scored_metrics["metric_final_score_heuristic"]
    scored_metrics = scored_metrics.sort_values(
        by=["metric_final_score", "metric_base_score", "metric"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    service_counts: Counter[str] = Counter()
    selected_indices = []
    for row in scored_metrics.itertuples():
        if service_counts[row.service] >= config.max_metrics_per_service:
            continue
        selected_indices.append(row.Index)
        service_counts[row.service] += 1
        if len(selected_indices) >= config.top_k_metrics:
            break

    selected_items = scored_metrics.loc[selected_indices].copy()
    selected_items = selected_items.sort_values(
        by=["metric_final_score", "metric_base_score", "metric"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    selected_metric_names = selected_items["metric"].tolist()
    remaining_metric_names = [
        metric_name
        for metric_name in scored_metrics["metric"].tolist()
        if metric_name not in set(selected_metric_names)
    ]
    ranked_services = service_items["service"].tolist()
    ranked_metrics = selected_metric_names + remaining_metric_names

    return SelectionResult(
        metric_items=scored_metrics,
        service_items=service_items,
        selected_items=selected_items,
        ranked_metrics=ranked_metrics,
        ranked_services=ranked_services,
        config=config,
    )
