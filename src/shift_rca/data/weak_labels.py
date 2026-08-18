"""Weak supervision helpers for selector training datasets."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_onset(value: object) -> float:
    """Normalize onset values for label heuristics."""
    if value is None:
        return float("inf")
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float("inf")
    if not np.isfinite(value):
        return float("inf")
    return float(value)


def assign_metric_weak_labels(
    metric_items: pd.DataFrame,
    root_service: str,
    onset_tolerance_sec: float = 180.0,
) -> pd.DataFrame:
    """Assign coarse positive and negative labels using the root service name."""
    if metric_items.empty:
        return metric_items.copy()

    labeled = metric_items.copy()
    root_rows = labeled[labeled["service"] == root_service]
    root_onset = min(_safe_onset(value) for value in root_rows["onset_sec"].tolist()) if not root_rows.empty else float("inf")

    weak_label_name = []
    weak_label_score = []
    weak_label_binary = []
    sample_weight = []
    for row in labeled.itertuples(index=False):
        onset_sec = _safe_onset(getattr(row, "onset_sec", None))
        if row.service == root_service:
            weak_label_name.append("positive")
            weak_label_score.append(1.0)
            weak_label_binary.append(1)
            sample_weight.append(1.0)
        elif onset_sec >= root_onset and onset_sec <= root_onset + onset_tolerance_sec:
            weak_label_name.append("semi_positive")
            weak_label_score.append(0.5)
            weak_label_binary.append(1)
            sample_weight.append(0.5)
        else:
            weak_label_name.append("negative")
            weak_label_score.append(0.0)
            weak_label_binary.append(0)
            sample_weight.append(1.0)

    labeled["weak_label_name"] = weak_label_name
    labeled["weak_label_score"] = weak_label_score
    labeled["weak_label_binary"] = weak_label_binary
    labeled["weak_label_sample_weight"] = sample_weight
    return labeled


def assign_service_weak_labels(service_items: pd.DataFrame, root_service: str) -> pd.DataFrame:
    """Assign simple root-service labels at the service level."""
    if service_items.empty:
        return service_items.copy()

    labeled = service_items.copy()
    labeled["weak_label_binary"] = (labeled["service"] == root_service).astype(int)
    labeled["weak_label_name"] = labeled["weak_label_binary"].map({1: "positive", 0: "negative"})
    labeled["weak_label_score"] = labeled["weak_label_binary"].astype(float)
    return labeled


def assign_metric_family_weak_labels(
    metric_items: pd.DataFrame,
    root_service: str,
    target_metric_family: str,
    *,
    onset_tolerance_sec: float = 180.0,
) -> pd.DataFrame:
    """Assign graded weak labels using both root service and root metric family.

    Grades follow `model_selector.md` §6.2-6.5:
      3 = root service + root metric family (strong root evidence)
      2 = root service, different family (same-service negative; the hard pair)
      1 = other service, onset close to the root onset (propagation context)
      0 = otherwise
    """
    if metric_items.empty:
        return metric_items.copy()

    labeled = metric_items.copy()
    root_rows = labeled[labeled["service"] == root_service]
    if not root_rows.empty:
        root_onset = min(_safe_onset(value) for value in root_rows["onset_sec"].tolist())
    else:
        root_onset = float("inf")

    family_series = labeled.get("metric_family")
    if family_series is None:
        family_series = pd.Series("", index=labeled.index, dtype=str)
    family_series = family_series.fillna("").astype(str)

    grade_values: list[int] = []
    name_values: list[str] = []
    score_values: list[float] = []
    weight_values: list[float] = []
    for service_value, family_value, onset_value in zip(
        labeled["service"].tolist(),
        family_series.tolist(),
        labeled["onset_sec"].tolist(),
    ):
        onset_sec = _safe_onset(onset_value)
        if service_value == root_service and family_value == target_metric_family:
            grade_values.append(3)
            name_values.append("exact_root")
            score_values.append(1.0)
            weight_values.append(1.0)
        elif service_value == root_service:
            grade_values.append(2)
            name_values.append("same_service_other")
            score_values.append(0.5)
            weight_values.append(1.5)
        elif onset_sec >= root_onset and onset_sec <= root_onset + onset_tolerance_sec:
            grade_values.append(1)
            name_values.append("propagation_context")
            score_values.append(0.25)
            weight_values.append(0.5)
        else:
            grade_values.append(0)
            name_values.append("negative")
            score_values.append(0.0)
            weight_values.append(1.0)

    labeled["weak_label_grade"] = grade_values
    labeled["weak_label_name"] = name_values
    labeled["weak_label_score"] = score_values
    labeled["weak_label_sample_weight"] = weight_values
    labeled["weak_label_binary"] = [int(grade >= 2) for grade in grade_values]
    return labeled
