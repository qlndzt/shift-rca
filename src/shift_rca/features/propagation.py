"""Label-free candidate propagation features for shifted RCA ranking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from shift_rca.features.propagation_summary import compute_propagation_summary
from shift_rca.features.traces import load_trace_summary


PROPAGATION_ACTIVE_FAMILIES = frozenset({"latency", "error", "socket"})
PROPAGATION_COMPONENT_COLUMNS = (
    "propagation_lag_score",
    "propagation_breadth_score",
    "propagation_late_service_score",
    "propagation_weak_local_score",
)
PROPAGATION_COMPOSITE_COLUMN = "propagation_composite_score"
PROPAGATION_FEATURE_COLUMNS = (
    *PROPAGATION_COMPONENT_COLUMNS,
    PROPAGATION_COMPOSITE_COLUMN,
)
TRACE_PROPAGATION_FEATURE_COLUMNS = (
    "trace_structural_root_score",
    "trace_propagated_symptom_score",
    "trace_propagation_available",
)


def _unit_numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(0.0, index=frame.index, dtype=float)
    return (
        pd.to_numeric(frame[column], errors="coerce")
        .fillna(0.0)
        .clip(lower=0.0, upper=1.0)
        .astype(float)
    )


def append_propagation_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Append observed-evidence scores for likely propagated symptoms.

    The computation deliberately excludes root labels and fault-type metadata.
    A high score means a latency/error/socket candidate is late, widespread,
    and weakly supported by local-service evidence.
    """
    result = frame.copy()
    family = result.get(
        "metric_family",
        pd.Series("", index=result.index),
    ).fillna("").astype(str).str.lower()
    active = family.isin(PROPAGATION_ACTIVE_FAMILIES).astype(float)
    lag = _unit_numeric(result, "metric_onset_lag_norm")
    breadth = _unit_numeric(
        result,
        "family_strong_service_prevalence_norm",
    )
    late_service = 1.0 - _unit_numeric(result, "service_earlyness")
    non_latency_support = _unit_numeric(
        result,
        "top_non_latency_metric_score_norm",
    )
    within_service_support = _unit_numeric(
        result,
        "within_service_log_zscore_share",
    )
    local_support = pd.Series(
        np.where(
            family.eq("latency"),
            non_latency_support,
            within_service_support,
        ),
        index=result.index,
        dtype=float,
    )
    weak_local = 1.0 - local_support

    result["propagation_lag_score"] = active * lag
    result["propagation_breadth_score"] = active * breadth
    result["propagation_late_service_score"] = active * late_service
    result["propagation_weak_local_score"] = active * weak_local
    result[PROPAGATION_COMPOSITE_COLUMN] = active * (
        0.40 * lag
        + 0.25 * breadth
        + 0.20 * late_service
        + 0.15 * weak_local
    )
    return result


def append_trace_propagation_features(
    frame: pd.DataFrame,
    *,
    dataset_root: Path,
    dataset: str,
    build_missing_summaries: bool = False,
) -> pd.DataFrame:
    """Append compact deterministic propagation roles from observed traces."""
    result = frame.copy()
    for column in TRACE_PROPAGATION_FEATURE_COLUMNS:
        result[column] = 0.0
    if result.empty:
        return result

    for case_key, case_rows in result.groupby("case_key", sort=False):
        services = sorted(
            case_rows["service"].fillna("").astype(str).unique().tolist()
        )
        inject_time = pd.to_numeric(
            case_rows.get("inject_time"),
            errors="coerce",
        ).dropna()
        case_dir = Path(dataset_root) / str(case_key)
        if (
            not build_missing_summaries
            and not (case_dir / "trace_summary.json").exists()
        ):
            summary = {
                "available": False,
                "reason": "trace_summary_cache_missing",
            }
        else:
            summary = load_trace_summary(
                case_dir,
                dataset=dataset,
                inject_time=(
                    float(inject_time.iloc[0])
                    if not inject_time.empty
                    else None
                ),
                metric_services=set(services),
            )
        available = float(bool(summary.get("available", False)))
        result.loc[
            case_rows.index,
            "trace_propagation_available",
        ] = available
        if not available:
            continue

        unique_candidates = case_rows[
            ["service", "metric_family"]
        ].drop_duplicates()
        for _, candidate in unique_candidates.iterrows():
            service = str(candidate["service"])
            family = str(candidate["metric_family"]).lower()
            role_family = (
                "latency"
                if family == "latency"
                else "loss"
                if family in {"error", "socket"}
                else family
            )
            propagation = compute_propagation_summary(
                service=service,
                metric_family=role_family,
                trace_summary=summary,
                all_services_in_pool=services,
            )
            structural_score = (
                1.0
                if propagation.role_hint == "shallow_source"
                else 0.8
                if propagation.role_hint == "deep_source"
                else 0.0
            )
            symptom_score = float(
                propagation.role_hint == "propagated_symptom"
            )
            mask = (
                case_rows["service"].astype(str).eq(service)
                & case_rows["metric_family"].astype(str).str.lower().eq(family)
            )
            indices = case_rows.index[mask]
            result.loc[
                indices,
                "trace_structural_root_score",
            ] = structural_score
            result.loc[
                indices,
                "trace_propagated_symptom_score",
            ] = symptom_score
    return result
