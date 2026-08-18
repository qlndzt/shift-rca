"""Candidate item and service-summary helpers for selector pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd


OPTIONAL_SERVICE_FEATURE_COLUMNS = (
    "service_indegree",
    "service_outdegree",
    "reachable_abnormal_service_count",
    "upstream_abnormal_service_count",
)


def _safe_float(value: object, default: float = 0.0) -> float:
    """Normalize numeric values while preserving stable defaults."""
    if value is None:
        return default
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(value):
        return default
    return float(value)


def build_service_item_frame(
    metric_items: pd.DataFrame,
    top_metrics_per_service: int = 3,
) -> pd.DataFrame:
    """Aggregate per-metric features into service-level summaries."""
    if metric_items.empty:
        return pd.DataFrame()

    rows = []
    for service, group in metric_items.groupby("service", sort=False):
        service_group = group.sort_values("metric_base_score", ascending=False).reset_index(drop=True)
        top_scores = service_group["metric_base_score"].head(top_metrics_per_service).to_list()
        onset_values = [
            float(value)
            for value in service_group["onset_sec"].dropna().tolist()
            if np.isfinite(float(value))
        ]
        strong_group = service_group[service_group["metric_base_score"] >= 3.0]
        strong_families = strong_group["metric_family"].astype(str).tolist() if "metric_family" in strong_group.columns else []
        non_latency_group = service_group[service_group["metric_family"] != "latency"] if "metric_family" in service_group.columns else service_group.iloc[0:0]
        top_non_latency_score = (
            _safe_float(non_latency_group["metric_base_score"].max())
            if not non_latency_group.empty
            else 0.0
        )
        top_latency_score = (
            _safe_float(service_group.loc[service_group["metric_family"] == "latency", "metric_base_score"].max())
            if "metric_family" in service_group.columns and (service_group["metric_family"] == "latency").any()
            else 0.0
        )
        row = {
            "service": service,
            "metric_count": int(len(service_group)),
            "top_metric": service_group.iloc[0]["metric"],
            "top_metrics": service_group["metric"].head(top_metrics_per_service).to_list(),
            "top_metric_base_score": _safe_float(service_group.iloc[0]["metric_base_score"]),
            "mean_top_metric_base_score": _safe_float(np.mean(top_scores) if top_scores else 0.0),
            "sum_top_metric_base_score": _safe_float(np.sum(top_scores) if top_scores else 0.0),
            "earliest_onset_sec": min(onset_values) if onset_values else None,
            "mean_earlyness": _safe_float(service_group["earlyness"].mean()),
            "mean_persistence_ratio": _safe_float(service_group["persistence_ratio"].mean()),
            "strong_metric_count": int((service_group["metric_base_score"] >= 3.0).sum()),
            "early_metric_count": int((service_group["earlyness"] >= 0.66).sum()),
            "persistent_metric_count": int((service_group["persistence_ratio"] >= 0.5).sum()),
            "max_robust_zscore_score": _safe_float(service_group["robust_zscore_score"].max()),
            "max_abs_rel_change_score": _safe_float(service_group["abs_rel_change_score"].max()),
            "strong_family_count": int(len(set(strong_families))),
            "non_latency_strong_family_count": int(len({family for family in strong_families if family != "latency"})),
            "top_non_latency_metric_score": top_non_latency_score,
            "top_latency_metric_score": top_latency_score,
        }
        for feature_name in OPTIONAL_SERVICE_FEATURE_COLUMNS:
            if feature_name in service_group.columns:
                feature_values = service_group[feature_name].dropna()
                row[feature_name] = (
                    _safe_float(feature_values.iloc[0])
                    if not feature_values.empty
                    else 0.0
                )
        rows.append(row)

    return pd.DataFrame(rows)
