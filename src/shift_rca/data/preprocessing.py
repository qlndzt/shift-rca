"""Shared time-series preprocessing without benchmark-specific imports."""

from __future__ import annotations

import pandas as pd


def drop_constant(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove columns whose values never change."""
    return frame.loc[:, (frame != frame.iloc[0]).any()]


def drop_near_constant(frame: pd.DataFrame, threshold: float = 0.1) -> pd.DataFrame:
    """Remove columns that rarely differ from their first value."""
    return frame.loc[:, (frame != frame.iloc[0]).mean() > threshold]


def drop_time(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove the conventional timestamp column when present."""
    if "time" in frame:
        return frame.drop(columns=["time"])
    if "Time" in frame:
        return frame.drop(columns=["Time"])
    return frame


def drop_extra(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove benchmark infrastructure metrics excluded by prior protocols."""
    result = frame.drop(columns=["time.1"], errors="ignore")
    excluded_prefixes = (
        "main_",
        "PassthroughCluster_",
        "redis_",
        "rabbitmq",
        "queue",
        "session",
        "istio-proxy",
    )
    excluded = [
        column
        for column in result.columns
        if "frontend-external" in column or column.startswith(excluded_prefixes)
    ]
    return result.drop(columns=excluded)


def convert_mem_mb(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert metric columns ending in ``_mem`` from bytes to megabytes."""
    result = frame.copy()
    memory_columns = [column for column in result.columns if column.endswith("_mem")]
    result[memory_columns] = result[memory_columns] / 1e6
    return result


def select_useful_cols(frame: pd.DataFrame) -> list[str]:
    """Apply the historical domain filter used by RCAEval experiments."""
    selected = []
    for column in frame.columns:
        if "time" in column:
            selected.append(column)
        elif column.endswith(("_cpu", "_mem")) and frame[column].std() > 1:
            selected.append(column)
        elif "lat50" in column and (frame[column] * 1000).std() > 10:
            selected.append(column)
    return selected


def preprocess(
    data: pd.DataFrame,
    dataset: str | None = None,
    dk_select_useful: bool = False,
) -> pd.DataFrame:
    """Preprocess metrics with the behavior used in the original benchmark."""
    if dataset == "causalrca-sock-shop":
        return drop_time(data)
    if dataset is None:
        return data

    result = convert_mem_mb(drop_constant(drop_time(data)))
    if dk_select_useful:
        result = drop_near_constant(drop_extra(result))
        result = result[select_useful_cols(result)]
    return result
