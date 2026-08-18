"""Metric feature extraction for selector candidates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from shift_rca.data.windowing import CaseWindows, split_case_windows
from shift_rca.llm.baseline.metric_profiles import EPSILON, compute_metric_profiles


def _metric_family(metric_name: str) -> str:
    """Return the metric identifier suffix after the service prefix."""
    if not isinstance(metric_name, str) or "_" not in metric_name:
        return ""
    return metric_name.split("_", 1)[1]


def _change_direction(value: float | None) -> str:
    """Convert a signed change into a coarse direction label."""
    value = float(value or 0.0)
    if value > 0:
        return "up"
    if value < 0:
        return "down"
    return "flat"


def _safe_float(value: object, default: float = 0.0) -> float:
    """Normalize null and non-finite numerics to a default."""
    if value is None:
        return default
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(value):
        return default
    return float(value)


def _robust_peak_abs_score(normal_values: np.ndarray, anomal_values: np.ndarray) -> float:
    """Measure the peak robust deviation in the anomaly window."""
    normal_values = np.asarray(normal_values, dtype=float)
    anomal_values = np.asarray(anomal_values, dtype=float)
    if len(normal_values) == 0 or len(anomal_values) == 0:
        return 0.0

    scaler = RobustScaler().fit(normal_values.reshape(-1, 1))
    transformed = scaler.transform(anomal_values.reshape(-1, 1))[:, 0]
    if len(transformed) == 0:
        return 0.0
    return float(np.max(np.abs(transformed)))


def _normalize_feature_scores(row: dict) -> dict:
    """Add clipped score features suitable for deterministic or learned ranking."""
    window_seconds = max(_safe_float(row.get("window_seconds"), 60.0), 60.0)
    onset_sec = row.get("onset_sec")
    if onset_sec is None:
        earlyness = 0.0
    else:
        earlyness = 1.0 - min(max(_safe_float(onset_sec), 0.0) / window_seconds, 1.0)

    abs_rel_change = abs(_safe_float(row.get("rel_change")))
    robust_zscore = abs(_safe_float(row.get("robust_zscore_peak_abs")))
    log_variance_ratio = abs(_safe_float(row.get("log_variance_ratio")))
    slope_shift_ratio = abs(_safe_float(row.get("slope_shift_ratio")))
    log_abs_rel_change = float(np.log1p(abs_rel_change))
    log_robust_zscore = float(np.log1p(robust_zscore))

    row["earlyness"] = earlyness
    row["abs_rel_change_score"] = min(abs_rel_change, 2.0) / 2.0
    row["robust_zscore_score"] = min(robust_zscore, 10.0) / 10.0
    row["log_abs_rel_change"] = log_abs_rel_change
    row["log_robust_zscore_peak_abs"] = log_robust_zscore
    row["log_abs_rel_change_score"] = min(log_abs_rel_change, 6.0) / 6.0
    row["log_robust_zscore_score"] = min(log_robust_zscore, 8.0) / 8.0
    row["variance_shift_score"] = min(log_variance_ratio, 2.5) / 2.5
    row["slope_shift_score"] = min(slope_shift_ratio, 1.5) / 1.5
    return row


def build_metric_feature_frame(
    case_windows: CaseWindows,
    manual_patterns: dict[str, str] | None = None,
    sigma_factor: float = 2.0,
    excursion_method: str = "std",
    onset_min_run: int = 1,
    rel_change_mode: str = "epsilon",
    rel_change_baseline_tolerance: float = 1.0,
) -> pd.DataFrame:
    """Build one feature row per metric candidate."""
    manual_patterns = manual_patterns or {}
    pattern_sources = {
        metric_name: "manual"
        for metric_name in manual_patterns
    }
    profiles = compute_metric_profiles(
        case_windows.normal_df,
        case_windows.anomal_df,
        normal_times=case_windows.normal_times,
        anomal_times=case_windows.anomal_times,
        patterns=manual_patterns,
        pattern_sources=pattern_sources,
        sigma_factor=sigma_factor,
        excursion_method=excursion_method,
        onset_min_run=onset_min_run,
        rel_change_mode=rel_change_mode,
        rel_change_baseline_tolerance=rel_change_baseline_tolerance,
    )
    if not profiles:
        return pd.DataFrame()

    rows = []
    for profile in profiles:
        metric_name = profile["metric"]
        normal_values = case_windows.normal_df[metric_name].to_numpy(dtype=float)
        anomal_values = case_windows.anomal_df[metric_name].to_numpy(dtype=float)
        window_seconds = max(
            _safe_float(profile.get("anomaly_point_count")) * _safe_float(profile.get("sample_period_sec"), 60.0),
            _safe_float(profile.get("sample_period_sec"), 60.0),
        )
        abnormal_duration_sec = _safe_float(profile.get("abnormal_duration_sec"))
        baseline_level = abs(_safe_float(profile.get("baseline_level")))
        slope_change = abs(_safe_float(profile.get("slope_change_per_min")))

        row = dict(profile)
        row["metric_family"] = _metric_family(metric_name)
        row["direction"] = _change_direction(profile.get("abs_change"))
        row["window_seconds"] = window_seconds
        row["duration_ratio"] = min(abnormal_duration_sec / window_seconds, 1.0)
        row["abs_rel_change"] = abs(_safe_float(profile.get("rel_change")))
        row["log_variance_ratio"] = abs(
            np.log(max(_safe_float(profile.get("variance_ratio"), 1.0), EPSILON))
        )
        row["slope_shift_ratio"] = slope_change / max(baseline_level, 1.0)
        row["robust_zscore_peak_abs"] = _robust_peak_abs_score(normal_values, anomal_values)
        row = _normalize_feature_scores(row)
        rows.append(row)

    feature_frame = pd.DataFrame(rows)
    return feature_frame.sort_values(
        by=["earlyness", "persistence_ratio", "abs_rel_change_score", "metric"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)


def _canonicalize_benchmark_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Apply the same metric-column normalization that `main.py` does before dispatch.

    Mirrors `main.py:208-241` so offline training frames see the same metric names
    the benchmark sees: drop `_latency-50`, rename `_latency-90` → `_latency`, and
    fill inf/NaN. Without this, delay/loss cases have no matching target metric in
    the offline frame because their target is `<service>_latency` while the raw CSV
    only carries `<service>_latency-50` and `<service>_latency-90`.
    """
    data = data.loc[:, ~data.columns.str.endswith("_latency-50")]
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.ffill()
    data = data.fillna(0)
    rename_map = {c: c.replace("_latency-90", "_latency") for c in data.columns if c.endswith("_latency-90")}
    if rename_map:
        data = data.rename(columns=rename_map)
    return data


def load_case_metric_feature_frame(
    case_dir: str | Path,
    dataset: str,
    dk_select_useful: bool = False,
    sigma_factor: float = 2.0,
    excursion_method: str = "std",
    onset_min_run: int = 1,
    rel_change_mode: str = "epsilon",
    rel_change_baseline_tolerance: float = 1.0,
) -> pd.DataFrame:
    """Load one case directory and return per-metric selector features."""
    case_path = Path(case_dir)
    data_path = case_path / "data.csv"
    if not data_path.exists():
        data_path = case_path / "simple_metrics.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"No metric CSV found under {case_path}")

    data = pd.read_csv(data_path)
    data = _canonicalize_benchmark_columns(data)
    inject_time = int((case_path / "inject_time.txt").read_text().strip())
    windows = split_case_windows(
        data,
        inject_time=inject_time,
        dataset=dataset,
        dk_select_useful=dk_select_useful,
    )
    feature_frame = build_metric_feature_frame(
        windows,
        sigma_factor=sigma_factor,
        excursion_method=excursion_method,
        onset_min_run=onset_min_run,
        rel_change_mode=rel_change_mode,
        rel_change_baseline_tolerance=rel_change_baseline_tolerance,
    )
    if feature_frame.empty:
        return feature_frame

    case_group = case_path.parent.name
    root_service = case_group.rsplit("_", 1)[0]
    feature_frame.insert(0, "case_id", case_path.name)
    feature_frame.insert(0, "case_group", case_group)
    feature_frame.insert(2, "root_service", root_service)
    feature_frame["inject_time"] = inject_time
    return feature_frame
