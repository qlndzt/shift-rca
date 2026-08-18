"""Metric anomaly-profile extraction for incident-window analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from shift_rca.data.preprocessing import preprocess

from .patterns import classify_pattern

DEFAULT_SIGMA_FACTOR = 2.0
EPSILON = 1e-12
DEFAULT_EXCURSION_METHOD = "std"
DEFAULT_ONSET_MIN_RUN = 1
DEFAULT_REL_CHANGE_MODE = "epsilon"
DEFAULT_REL_CHANGE_BASELINE_TOLERANCE = 1.0


def _metric_service_name(metric_name):
    """Extract the service prefix from a metric name."""
    if not isinstance(metric_name, str):
        return None
    return metric_name.split("_", 1)[0]


def _sample_period_seconds(normal_times=None, anomal_times=None):
    """Estimate the sampling period from raw timestamps."""
    for times in (anomal_times, normal_times):
        if times is None:
            continue
        arr = np.asarray(times, dtype=float)
        if len(arr) < 2:
            continue
        diffs = np.diff(arr)
        diffs = diffs[diffs > 0]
        if len(diffs):
            return float(np.median(diffs))
    return 60.0


def _linear_slope(values, times=None):
    """Compute a least-squares slope per minute when timestamps exist."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return 0.0

    if times is not None and len(times) == len(values):
        xs = np.asarray(times, dtype=float)
        xs = (xs - xs[0]) / 60.0
        if len(np.unique(xs)) < 2:
            xs = np.arange(len(values), dtype=float)
    else:
        xs = np.arange(len(values), dtype=float)

    slope, _ = np.polyfit(xs, values, 1)
    return float(slope)


def _robust_mad_scale(values):
    """Return the normal-equivalent median absolute deviation scale."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return 0.0
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    return 1.4826 * mad


def _excursion_mask(
    anomal_values,
    baseline_level,
    baseline_std,
    sigma_factor=DEFAULT_SIGMA_FACTOR,
    baseline_values=None,
    excursion_method=DEFAULT_EXCURSION_METHOD,
):
    """Mark anomaly-window points outside the baseline band."""
    anomal_values = np.asarray(anomal_values, dtype=float)
    method = (excursion_method or DEFAULT_EXCURSION_METHOD).lower()
    if method == "mad":
        baseline_values = np.asarray(baseline_values if baseline_values is not None else [], dtype=float)
        center = float(np.median(baseline_values)) if len(baseline_values) else float(baseline_level)
        scale = _robust_mad_scale(baseline_values)
    elif method == "std":
        center = float(baseline_level)
        scale = float(baseline_std)
    else:
        raise ValueError(f"unsupported excursion_method={excursion_method!r}")
    threshold = max(float(sigma_factor) * (scale + EPSILON), EPSILON)
    return np.abs(anomal_values - center) > threshold


def _first_run_start(excursions, min_run=DEFAULT_ONSET_MIN_RUN):
    """Return the first index where a True run reaches `min_run` samples."""
    if len(excursions) == 0:
        return None
    min_run = max(int(min_run or 1), 1)
    run_start = None
    run_length = 0
    for idx, is_excursion in enumerate(excursions):
        if is_excursion:
            if run_start is None:
                run_start = idx
            run_length += 1
            if run_length >= min_run:
                return int(run_start)
        else:
            run_start = None
            run_length = 0
    return None


def _onset_offset_seconds(
    excursions,
    sample_period_seconds,
    anomal_times=None,
    min_run=DEFAULT_ONSET_MIN_RUN,
):
    """Return seconds from incident start to first sufficiently persistent excursion."""
    first_idx = _first_run_start(excursions, min_run=min_run)
    if first_idx is None:
        return float("inf")

    if anomal_times is not None and len(anomal_times) > first_idx:
        times = np.asarray(anomal_times, dtype=float)
        return float(times[first_idx] - times[0])
    return float(first_idx * sample_period_seconds)


def _duration_stats(excursions, sample_period_seconds):
    """Return total abnormal duration and the longest contiguous abnormal span."""
    if len(excursions) == 0:
        return 0.0, 0.0

    total_seconds = float(np.sum(excursions) * sample_period_seconds)
    longest_run = 0
    current_run = 0
    for is_excursion in excursions:
        if is_excursion:
            current_run += 1
            longest_run = max(longest_run, current_run)
        else:
            current_run = 0
    return total_seconds, float(longest_run * sample_period_seconds)


def _safe_float(value):
    """Normalize NaN/inf to None for JSON/CSV friendliness."""
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(value) or np.isinf(value):
        return None
    return value


def _relative_change(
    abs_change,
    baseline_level,
    normal_values,
    rel_change_mode=DEFAULT_REL_CHANGE_MODE,
    rel_change_baseline_tolerance=DEFAULT_REL_CHANGE_BASELINE_TOLERANCE,
):
    """Compute relative change with an optional near-zero baseline guard."""
    mode = (rel_change_mode or DEFAULT_REL_CHANGE_MODE).lower()
    if mode == "epsilon":
        return abs_change / (abs(baseline_level) + EPSILON)
    if mode != "piecewise":
        raise ValueError(f"unsupported rel_change_mode={rel_change_mode!r}")

    baseline_abs = abs(float(baseline_level))
    tolerance = max(float(rel_change_baseline_tolerance), EPSILON)
    if baseline_abs >= tolerance:
        return abs_change / baseline_abs

    normal_values = np.asarray(normal_values, dtype=float)
    robust_scale = _robust_mad_scale(normal_values)
    std_scale = float(np.std(normal_values)) if len(normal_values) else 0.0
    denominator = max(robust_scale, std_scale, tolerance)
    return abs_change / denominator


def compute_metric_profile(
    metric_name,
    normal_values,
    anomal_values,
    normal_times=None,
    anomal_times=None,
    pattern=None,
    pattern_source=None,
    sigma_factor=DEFAULT_SIGMA_FACTOR,
    excursion_method=DEFAULT_EXCURSION_METHOD,
    onset_min_run=DEFAULT_ONSET_MIN_RUN,
    rel_change_mode=DEFAULT_REL_CHANGE_MODE,
    rel_change_baseline_tolerance=DEFAULT_REL_CHANGE_BASELINE_TOLERANCE,
):
    """Compute one metric anomaly profile from baseline and incident windows."""
    normal_values = np.asarray(normal_values, dtype=float)
    anomal_values = np.asarray(anomal_values, dtype=float)

    baseline_level = float(np.mean(normal_values)) if len(normal_values) else 0.0
    anomaly_level = float(np.mean(anomal_values)) if len(anomal_values) else 0.0
    abs_change = anomaly_level - baseline_level
    rel_change = _relative_change(
        abs_change,
        baseline_level=baseline_level,
        normal_values=normal_values,
        rel_change_mode=rel_change_mode,
        rel_change_baseline_tolerance=rel_change_baseline_tolerance,
    )

    baseline_std = float(np.std(normal_values)) if len(normal_values) else 0.0
    anomaly_std = float(np.std(anomal_values)) if len(anomal_values) else 0.0
    variance_change = float((anomaly_std ** 2) - (baseline_std ** 2))
    variance_ratio = float((anomaly_std ** 2) / ((baseline_std ** 2) + EPSILON))

    baseline_slope = _linear_slope(normal_values, normal_times)
    anomaly_slope = _linear_slope(anomal_values, anomal_times)
    slope_change = anomaly_slope - baseline_slope

    excursions = _excursion_mask(
        anomal_values,
        baseline_level=baseline_level,
        baseline_std=baseline_std,
        sigma_factor=sigma_factor,
        baseline_values=normal_values,
        excursion_method=excursion_method,
    )
    sample_period_seconds = _sample_period_seconds(normal_times, anomal_times)
    onset_sec = _onset_offset_seconds(
        excursions,
        sample_period_seconds,
        anomal_times=anomal_times,
        min_run=onset_min_run,
    )
    abnormal_duration_sec, longest_abnormal_span_sec = _duration_stats(excursions, sample_period_seconds)
    persistence_ratio = float(np.mean(excursions)) if len(excursions) else 0.0

    if pattern is None:
        pattern = classify_pattern(normal_values, anomal_values)
        pattern_source = pattern_source or "heuristic"
    else:
        pattern_source = pattern_source or "provided"

    return {
        "metric": metric_name,
        "service": _metric_service_name(metric_name),
        "pattern": pattern,
        "pattern_source": pattern_source,
        "baseline_level": _safe_float(baseline_level),
        "anomaly_level": _safe_float(anomaly_level),
        "abs_change": _safe_float(abs_change),
        "rel_change": _safe_float(rel_change),
        "baseline_std": _safe_float(baseline_std),
        "anomaly_std": _safe_float(anomaly_std),
        "variance_change": _safe_float(variance_change),
        "variance_ratio": _safe_float(variance_ratio),
        "baseline_slope_per_min": _safe_float(baseline_slope),
        "anomaly_slope_per_min": _safe_float(anomaly_slope),
        "slope_change_per_min": _safe_float(slope_change),
        "onset_sec": _safe_float(onset_sec),
        "abnormal_duration_sec": _safe_float(abnormal_duration_sec),
        "longest_abnormal_span_sec": _safe_float(longest_abnormal_span_sec),
        "persistence_ratio": _safe_float(persistence_ratio),
        "baseline_peak": _safe_float(np.max(normal_values) if len(normal_values) else None),
        "baseline_trough": _safe_float(np.min(normal_values) if len(normal_values) else None),
        "anomaly_peak": _safe_float(np.max(anomal_values) if len(anomal_values) else None),
        "anomaly_trough": _safe_float(np.min(anomal_values) if len(anomal_values) else None),
        "normal_point_count": int(len(normal_values)),
        "anomaly_point_count": int(len(anomal_values)),
        "sample_period_sec": _safe_float(sample_period_seconds),
    }


def compute_metric_profiles(
    normal_df,
    anomal_df,
    normal_times=None,
    anomal_times=None,
    patterns=None,
    pattern_sources=None,
    sigma_factor=DEFAULT_SIGMA_FACTOR,
    excursion_method=DEFAULT_EXCURSION_METHOD,
    onset_min_run=DEFAULT_ONSET_MIN_RUN,
    rel_change_mode=DEFAULT_REL_CHANGE_MODE,
    rel_change_baseline_tolerance=DEFAULT_REL_CHANGE_BASELINE_TOLERANCE,
):
    """Compute metric profiles for all aligned columns in two windows."""
    patterns = patterns or {}
    pattern_sources = pattern_sources or {}

    metric_names = [column for column in normal_df.columns if column in anomal_df.columns]
    profiles = []
    for metric_name in metric_names:
        profiles.append(
            compute_metric_profile(
                metric_name=metric_name,
                normal_values=normal_df[metric_name].to_numpy(dtype=float),
                anomal_values=anomal_df[metric_name].to_numpy(dtype=float),
                normal_times=normal_times,
                anomal_times=anomal_times,
                pattern=patterns.get(metric_name),
                pattern_source=pattern_sources.get(metric_name),
                sigma_factor=sigma_factor,
                excursion_method=excursion_method,
                onset_min_run=onset_min_run,
                rel_change_mode=rel_change_mode,
                rel_change_baseline_tolerance=rel_change_baseline_tolerance,
            )
        )
    return profiles


def load_case_metric_profiles(case_dir, dataset="aiops2021", service_filter=None):
    """Load one extracted incident case and compute metric profiles."""
    case_path = Path(case_dir)
    case_group = case_path.parent.name
    root_service, fault = case_group.split("_", 1)

    data = pd.read_csv(case_path / "data.csv")
    inject_time = int((case_path / "inject_time.txt").read_text().strip())
    anomaly_end_path = case_path / "anomaly_end_time.txt"
    anomaly_end_time = None
    if anomaly_end_path.exists():
        anomaly_end_time = int(anomaly_end_path.read_text().strip())

    normal_raw = data[data["time"] < inject_time].copy()
    anomal_raw = data[data["time"] >= inject_time].copy()
    if anomaly_end_time is not None:
        anomal_raw = anomal_raw[anomal_raw["time"] <= anomaly_end_time].copy()

    normal_times = normal_raw["time"].to_numpy() if "time" in normal_raw.columns else None
    anomal_times = anomal_raw["time"].to_numpy() if "time" in anomal_raw.columns else None

    normal_df = preprocess(normal_raw, dataset=dataset, dk_select_useful=False)
    anomal_df = preprocess(anomal_raw, dataset=dataset, dk_select_useful=False)

    metric_cols = [column for column in normal_df.columns if column in anomal_df.columns and "_" in column]
    if service_filter:
        wanted_services = {service_filter} if isinstance(service_filter, str) else set(service_filter)
        metric_cols = [
            column for column in metric_cols if _metric_service_name(column) in wanted_services
        ]
    metric_cols = sorted(metric_cols)

    profiles = compute_metric_profiles(
        normal_df[metric_cols],
        anomal_df[metric_cols],
        normal_times=normal_times,
        anomal_times=anomal_times,
    )

    profiles_df = pd.DataFrame(profiles)
    if profiles_df.empty:
        return profiles_df

    profiles_df.insert(0, "case_id", case_path.name)
    profiles_df.insert(0, "case_group", case_group)
    profiles_df.insert(2, "root_service", root_service)
    profiles_df.insert(3, "fault", fault)
    profiles_df["inject_time"] = inject_time
    profiles_df["anomaly_end_time"] = anomaly_end_time
    return profiles_df


def export_case_metric_profiles(case_dir, output_path, dataset="aiops2021", service_filter=None):
    """Write one case's metric profiles to CSV and return the dataframe."""
    profiles_df = load_case_metric_profiles(
        case_dir=case_dir,
        dataset=dataset,
        service_filter=service_filter,
    )
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    profiles_df.to_csv(output_file, index=False)
    return profiles_df


def score_metric_profile_row(row):
    """Compute a bounded anomaly-profile score for one metric row."""
    baseline_level = abs(float(row.get("baseline_level", 0.0) or 0.0))
    duration_sec = float(row.get("abnormal_duration_sec", 0.0) or 0.0)
    point_count = max(int(row.get("anomaly_point_count", 0) or 0), 1)
    sample_period_sec = float(row.get("sample_period_sec", 60.0) or 60.0)
    total_window_sec = max(point_count * sample_period_sec, sample_period_sec)

    duration_ratio = min(duration_sec / total_window_sec, 1.0)
    persistence_ratio = min(max(float(row.get("persistence_ratio", 0.0) or 0.0), 0.0), 1.0)

    onset_sec = row.get("onset_sec")
    if onset_sec is None or (isinstance(onset_sec, float) and (np.isnan(onset_sec) or np.isinf(onset_sec))):
        onset_bonus = 0.0
    else:
        onset_bonus = 1.0 - min(max(float(onset_sec), 0.0) / total_window_sec, 1.0)

    rel_change = min(abs(float(row.get("rel_change", 0.0) or 0.0)), 1.5) / 1.5
    variance_ratio = float(row.get("variance_ratio", 1.0) or 1.0)
    variance_shift = min(abs(np.log(max(variance_ratio, EPSILON))), 2.5) / 2.5
    slope_change = abs(float(row.get("slope_change_per_min", 0.0) or 0.0))
    slope_scale = max(baseline_level, 1.0)
    slope_shift = min(slope_change / slope_scale, 1.5) / 1.5

    return float(
        1.5 * duration_ratio
        + 1.5 * persistence_ratio
        + 1.0 * onset_bonus
        + 1.0 * rel_change
        + 0.5 * variance_shift
        + 0.5 * slope_shift
    )


def rank_services_from_metric_profiles(profiles_df, top_metrics_per_service=3):
    """Aggregate metric-profile scores into service rankings."""
    if profiles_df.empty:
        return []

    ranked_services = []
    scored_df = profiles_df.copy()
    scored_df["metric_profile_score"] = scored_df.apply(score_metric_profile_row, axis=1)

    for service, group in scored_df.groupby("service", sort=False):
        service_group = group.sort_values("metric_profile_score", ascending=False).reset_index(drop=True)
        top_scores = service_group["metric_profile_score"].head(top_metrics_per_service).to_list()
        strong_metric_count = int((service_group["metric_profile_score"] >= 2.5).sum())
        persistent_metric_count = int((service_group["persistence_ratio"] >= 0.5).sum())
        early_metric_count = int((service_group["onset_sec"].fillna(np.inf) <= 60.0).sum())
        service_score = (
            float(np.sum(top_scores))
            + 0.15 * min(strong_metric_count, 5)
            + 0.10 * min(persistent_metric_count, 5)
            + 0.10 * min(early_metric_count, 5)
        )
        ranked_services.append(
            {
                "service": service,
                "service_profile_score": service_score,
                "top_metric": service_group.iloc[0]["metric"],
                "top_metric_score": float(service_group.iloc[0]["metric_profile_score"]),
                "strong_metric_count": strong_metric_count,
                "persistent_metric_count": persistent_metric_count,
                "early_metric_count": early_metric_count,
                "top_metrics": service_group["metric"].head(top_metrics_per_service).to_list(),
            }
        )

    ranked_services.sort(
        key=lambda row: (-row["service_profile_score"], -row["top_metric_score"], row["service"])
    )
    return ranked_services


def rank_metrics_from_metric_profiles(profiles_df):
    """Return metric rows ranked by profile score."""
    if profiles_df.empty:
        return []

    scored_df = profiles_df.copy()
    scored_df["metric_profile_score"] = scored_df.apply(score_metric_profile_row, axis=1)
    scored_df = scored_df.sort_values(
        by=["metric_profile_score", "service", "metric"],
        ascending=[False, True, True],
    )
    return scored_df.to_dict(orient="records")
