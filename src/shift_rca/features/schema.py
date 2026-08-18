"""Feature engineering for learned selector rerankers."""

from __future__ import annotations

import numpy as np
import pandas as pd


DEFAULT_RERANKER_FEATURE_COLUMNS = (
    "metric_base_score",
    "metric_final_score_heuristic",
    "service_score_norm",
    "service_earlyness",
    "persistence_ratio",
    "earlyness",
    "abs_rel_change_score",
    "robust_zscore_score",
    "log_abs_rel_change_score",
    "log_robust_zscore_score",
    "variance_shift_score",
    "slope_shift_score",
    "within_service_rank_norm",
    "within_service_log_zscore_share",
    "within_service_log_rel_change_share",
    "strong_family_count_norm",
    "top_non_latency_metric_score_norm",
    "family_service_prevalence_norm",
    "family_strong_service_prevalence_norm",
    "is_latency_metric",
    "is_cpu_metric",
    "is_mem_metric",
    "is_diskio_metric",
    "is_socket_metric",
    "latency_widespread_feature",
    "latency_local_support_feature",
    "latency_early_service_feature",
    "mem_log_zscore_feature",
    "mem_within_service_feature",
    "cpu_slope_feature",
    "socket_persistence_feature",
    "disk_variance_feature",
)


def feature_columns_excluding(*names: str) -> tuple[str, ...]:
    """Return DEFAULT_RERANKER_FEATURE_COLUMNS minus the named columns, preserving order."""
    excluded = set(names)
    return tuple(column for column in DEFAULT_RERANKER_FEATURE_COLUMNS if column not in excluded)


CURATED_RERANKER_FEATURE_COLUMNS: tuple[str, ...] = (
    "service_score_norm",
    "service_earlyness",
    "within_service_rank_norm",
    "within_service_log_zscore_share",
    "persistence_ratio",
    "log_abs_rel_change_score",
    "is_cpu_metric",
    "is_mem_metric",
    "is_socket_metric",
    "is_diskio_metric",
    "mem_log_zscore_feature",
    "mem_within_service_feature",
    "cpu_slope_feature",
    "socket_persistence_feature",
    "disk_variance_feature",
    "latency_local_support_feature",
)
"""Curated 16-feature subset used by the learned metric rerankers.

The set excludes global latency indicators that produced a systematic latency
bias, and uses the log relative-change feature instead of retaining both raw
and log variants. Other computed columns remain available to heuristic methods.
"""


CURATED_V2_RERANKER_FEATURE_COLUMNS: tuple[str, ...] = CURATED_RERANKER_FEATURE_COLUMNS + (
    "metric_onset_lag_norm",
    "latency_onset_lag_norm",
    "cpu_within_service_feature",
)
"""Stage-2 curated feature set: CURATED + 3 additions targeting unsolved failure modes.

- `metric_onset_lag_norm` and `latency_onset_lag_norm`: continuous onset-lag signal,
  replaces the binary `metric_family == "latency"` propagation heuristic from Stage 1.
  Lag is normalized within each case to [0, 1]. The latency-specific variant is the
  interaction with `is_latency_metric` so the model can learn that *late-onset latency*
  is a propagation symptom while *early-onset latency* may be the root.
- `cpu_within_service_feature`: symmetric analog of `mem_within_service_feature`,
  added to address the `cpu` Top@1 regression observed in Stage 1 (0.7333 → 0.6667).
  The Stage-1 model up-weighted mem-targeted features; giving cpu a similar
  within-service signal should restore symmetry without removing the mem gains.
"""


def _metric_family_flags(metric_family: pd.Series) -> dict[str, pd.Series]:
    """Build simple one-hot flags for common RCAEval metric families."""
    family = metric_family.fillna("").astype(str)
    return {
        "is_latency_metric": (family == "latency").astype(float),
        "is_cpu_metric": (family == "cpu").astype(float),
        "is_mem_metric": (family == "mem").astype(float),
        "is_diskio_metric": (family == "diskio").astype(float),
        "is_socket_metric": (family == "socket").astype(float),
    }


def _numeric_column(frame: pd.DataFrame, name: str, default: float = 0.0) -> pd.Series:
    """Return a numeric Series for `name`, or a default-filled Series if the column is absent."""
    if name in frame.columns:
        return pd.to_numeric(frame[name], errors="coerce").fillna(default)
    return pd.Series(default, index=frame.index, dtype=float)


def build_reranker_feature_frame(metric_items: pd.DataFrame) -> pd.DataFrame:
    """Add scenario-aware learning features on top of selector metric artifacts."""
    if metric_items.empty:
        return metric_items.copy()

    frame = metric_items.copy()
    flags = _metric_family_flags(frame.get("metric_family", pd.Series("", index=frame.index)))
    for column, values in flags.items():
        frame[column] = values

    fallback_heuristic = _numeric_column(frame, "metric_final_score", 0.0)
    if "metric_final_score_heuristic" in frame.columns:
        frame["metric_final_score_heuristic"] = pd.to_numeric(
            frame["metric_final_score_heuristic"],
            errors="coerce",
        ).fillna(fallback_heuristic)
    else:
        frame["metric_final_score_heuristic"] = fallback_heuristic
    for column_name in (
        "metric_base_score",
        "service_score_norm",
        "service_earlyness",
        "top_non_latency_metric_score_norm",
        "family_strong_service_prevalence_norm",
        "variance_shift_score",
        "slope_shift_score",
        "persistence_ratio",
        "log_robust_zscore_score",
        "within_service_log_zscore_share",
    ):
        frame[column_name] = _numeric_column(frame, column_name, 0.0)

    frame["latency_widespread_feature"] = (
        frame["is_latency_metric"] * frame["family_strong_service_prevalence_norm"]
    )
    frame["latency_local_support_feature"] = (
        frame["is_latency_metric"] * frame["top_non_latency_metric_score_norm"]
    )
    frame["latency_early_service_feature"] = (
        frame["is_latency_metric"] * frame["service_earlyness"]
    )
    frame["mem_log_zscore_feature"] = (
        frame["is_mem_metric"] * frame["log_robust_zscore_score"]
    )
    frame["mem_within_service_feature"] = (
        frame["is_mem_metric"] * frame["within_service_log_zscore_share"]
    )
    frame["cpu_slope_feature"] = frame["is_cpu_metric"] * frame["slope_shift_score"]
    frame["cpu_within_service_feature"] = (
        frame["is_cpu_metric"] * frame["within_service_log_zscore_share"]
    )
    frame["socket_persistence_feature"] = frame["is_socket_metric"] * frame["persistence_ratio"]
    frame["disk_variance_feature"] = frame["is_diskio_metric"] * frame["variance_shift_score"]

    onset_series = pd.to_numeric(frame.get("onset_sec"), errors="coerce")
    finite_onset = onset_series.dropna()
    finite_onset = finite_onset[np.isfinite(finite_onset)]
    if finite_onset.empty:
        case_min = 0.0
        case_range = 1.0
    else:
        case_min = float(finite_onset.min())
        case_max = float(finite_onset.max())
        case_range = max(case_max - case_min, 1.0)
    lag_sec = (onset_series - case_min).clip(lower=0.0)
    lag_sec = lag_sec.where(np.isfinite(onset_series), 0.0).fillna(0.0)
    lag_norm = (lag_sec / case_range).clip(lower=0.0, upper=1.0)
    frame["metric_onset_lag_sec"] = lag_sec.astype(float)
    frame["metric_onset_lag_norm"] = lag_norm.astype(float)
    frame["latency_onset_lag_norm"] = frame["is_latency_metric"] * frame["metric_onset_lag_norm"]
    return frame
