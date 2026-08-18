"""Benchmark-compatible case window splitting for selector pipelines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from shift_rca.data.preprocessing import convert_mem_mb, drop_time, preprocess


@dataclass
class CaseWindows:
    """Aligned baseline and incident windows for one case."""

    dataset: str | None
    inject_time: float | int | None
    normal_df: pd.DataFrame
    anomal_df: pd.DataFrame
    normal_times: np.ndarray | None
    anomal_times: np.ndarray | None
    metric_names: list[str]
    service_names: list[str]
    normal_window_minutes: float | None
    anomaly_window_minutes: float | None


def _metric_service_name(metric_name: str) -> str | None:
    """Extract the service prefix from a metric name."""
    if not isinstance(metric_name, str) or "_" not in metric_name:
        return None
    return metric_name.split("_", 1)[0]


def _window_minutes_from_raw_times(
    normal_raw: pd.DataFrame,
    anomal_raw: pd.DataFrame,
    inject_time: float | int | None,
) -> tuple[float | None, float | None]:
    """Estimate normal and anomaly window lengths from raw timestamps."""
    metric_period_seconds = 60.0
    if "time" in anomal_raw.columns and len(anomal_raw) > 1:
        diffs = anomal_raw["time"].diff().dropna()
        if not diffs.empty:
            metric_period_seconds = float(diffs.median())
    elif "time" in normal_raw.columns and len(normal_raw) > 1:
        diffs = normal_raw["time"].diff().dropna()
        if not diffs.empty:
            metric_period_seconds = float(diffs.median())

    normal_minutes = None
    anomaly_minutes = None
    if inject_time is None:
        return normal_minutes, anomaly_minutes

    if "time" in normal_raw.columns and not normal_raw.empty:
        normal_minutes = max(
            (float(inject_time) - float(normal_raw["time"].min())) / 60.0,
            metric_period_seconds / 60.0,
        )
    if "time" in anomal_raw.columns and not anomal_raw.empty:
        anomaly_minutes = max(
            (float(anomal_raw["time"].max()) - float(inject_time)) / 60.0
            + (metric_period_seconds / 60.0),
            metric_period_seconds / 60.0,
        )
    return normal_minutes, anomaly_minutes


def split_case_windows(
    metric_df: pd.DataFrame,
    inject_time: float | int | None,
    dataset: str | None = None,
    anomalies: list[int] | tuple[int, ...] | None = None,
    dk_select_useful: bool = False,
) -> CaseWindows:
    """Split a benchmark case into aligned normal and anomaly windows."""
    if anomalies is None:
        normal_raw = metric_df[metric_df["time"] < inject_time].copy()
        anomal_raw = metric_df[metric_df["time"] >= inject_time].copy()
    else:
        normal_raw = metric_df.head(int(anomalies[0])).copy()
        anomal_raw = metric_df.tail(len(metric_df) - int(anomalies[0])).copy()

    normal_times = normal_raw["time"].to_numpy() if "time" in normal_raw.columns else None
    anomal_times = anomal_raw["time"].to_numpy() if "time" in anomal_raw.columns else None
    normal_window_minutes, anomaly_window_minutes = _window_minutes_from_raw_times(
        normal_raw,
        anomal_raw,
        inject_time=inject_time,
    )

    raw_normal_df = convert_mem_mb(drop_time(normal_raw.copy()))
    raw_anomal_df = convert_mem_mb(drop_time(anomal_raw.copy()))
    raw_metric_names = [
        column for column in raw_normal_df.columns if column in raw_anomal_df.columns and "_" in column
    ]

    normal_df = preprocess(data=normal_raw, dataset=dataset, dk_select_useful=dk_select_useful)
    anomal_df = preprocess(data=anomal_raw, dataset=dataset, dk_select_useful=dk_select_useful)

    metric_names = [column for column in normal_df.columns if column in anomal_df.columns and "_" in column]
    if not metric_names:
        # Some synthetic or tightly windowed cases become constant within each split,
        # so benchmark preprocessing can drop every column. Fall back to the raw
        # metric columns to keep the selector pipeline operational.
        normal_df = raw_normal_df.copy()
        anomal_df = raw_anomal_df.copy()
        metric_names = list(raw_metric_names)
    else:
        # Keep raw metric columns that were dropped because one side of the
        # window is constant. Those step-change metrics are still valid RCA
        # evidence and should remain available to the selector.
        for column in raw_metric_names:
            if column not in normal_df.columns:
                normal_df[column] = raw_normal_df[column]
            if column not in anomal_df.columns:
                anomal_df[column] = raw_anomal_df[column]
        metric_names = list(raw_metric_names)
    normal_df = normal_df[metric_names]
    anomal_df = anomal_df[metric_names]
    service_names = sorted(
        {
            service
            for service in (_metric_service_name(metric_name) for metric_name in metric_names)
            if service
        }
    )

    return CaseWindows(
        dataset=dataset,
        inject_time=inject_time,
        normal_df=normal_df,
        anomal_df=anomal_df,
        normal_times=normal_times,
        anomal_times=anomal_times,
        metric_names=metric_names,
        service_names=service_names,
        normal_window_minutes=normal_window_minutes,
        anomaly_window_minutes=anomaly_window_minutes,
    )
