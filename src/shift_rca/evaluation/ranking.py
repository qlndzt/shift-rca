"""Selector fitting and evaluation utilities."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.linear_model import LogisticRegression

from shift_rca.features.schema import DEFAULT_RERANKER_FEATURE_COLUMNS
from shift_rca.models.selector import (
    DEFAULT_SELECTOR_FEATURE_COLUMNS,
    LinearSelectorModel,
    prepare_feature_frame,
)

TOP_K_VALUES = (1, 2, 3, 4, 5)


@dataclass
class WeakLabelTrainConfig:
    """Training options for the weak-label selector baseline."""

    feature_columns: tuple[str, ...] = DEFAULT_SELECTOR_FEATURE_COLUMNS
    max_iter: int = 400
    class_weight: str | dict[str, float] | None = "balanced"
    random_state: int = 7


@dataclass
class ExactMetricTrainConfig:
    """Training options for the exact-label reranker."""

    feature_columns: tuple[str, ...] = DEFAULT_RERANKER_FEATURE_COLUMNS
    max_iter: int = 600
    class_weight: str | dict[str, float] | None = "balanced"
    random_state: int = 7
    positive_weight: float = 4.0
    same_service_negative_weight: float = 2.0
    other_negative_weight: float = 1.0


def _fit_logistic_linear_model(
    feature_frame: pd.DataFrame,
    labels: pd.Series,
    sample_weight: pd.Series,
    feature_columns: tuple[str, ...],
    max_iter: int,
    class_weight,
    random_state: int,
) -> LinearSelectorModel:
    """Fit a linear logistic model and expose it through `LinearSelectorModel`."""
    prepared = prepare_feature_frame(feature_frame, feature_columns)
    model = LogisticRegression(
        max_iter=max_iter,
        class_weight=class_weight,
        random_state=random_state,
    )
    model.fit(prepared[list(feature_columns)], labels.astype(int), sample_weight=sample_weight)
    return LinearSelectorModel(
        feature_columns=feature_columns,
        coefficients={
            column: float(weight)
            for column, weight in zip(feature_columns, model.coef_[0].tolist())
        },
        intercept=float(model.intercept_[0]),
    )


def train_weak_label_selector(
    feature_frame: pd.DataFrame,
    config: WeakLabelTrainConfig | None = None,
) -> dict:
    """Fit a simple weakly supervised linear selector on exported features."""
    config = config or WeakLabelTrainConfig()
    if feature_frame.empty:
        raise ValueError("feature_frame is empty")
    if "weak_label_binary" not in feature_frame.columns:
        raise ValueError("feature_frame must include weak_label_binary")

    labels = feature_frame["weak_label_binary"].astype(int)
    sample_weight = feature_frame.get("weak_label_sample_weight")
    if sample_weight is None:
        sample_weight = pd.Series(1.0, index=feature_frame.index, dtype=float)
    else:
        sample_weight = pd.to_numeric(sample_weight, errors="coerce").fillna(1.0)

    learned = _fit_logistic_linear_model(
        feature_frame=feature_frame,
        labels=labels,
        sample_weight=sample_weight,
        feature_columns=config.feature_columns,
        max_iter=config.max_iter,
        class_weight=config.class_weight,
        random_state=config.random_state,
    )
    return {
        "model": learned,
        "feature_columns": config.feature_columns,
        "train_rows": int(len(feature_frame)),
        "positive_rows": int(labels.sum()),
        "negative_rows": int((1 - labels).sum()),
    }


def _exact_metric_sample_weight(
    feature_frame: pd.DataFrame,
    config: ExactMetricTrainConfig,
) -> pd.Series:
    """Build sample weights that emphasize exact positives and same-service negatives."""
    exact_label = feature_frame["exact_label_binary"].astype(int)
    same_service_negative = pd.to_numeric(
        feature_frame.get("same_service_negative", 0),
        errors="coerce",
    ).fillna(0.0)
    weight = pd.Series(config.other_negative_weight, index=feature_frame.index, dtype=float)
    weight = weight.where(exact_label == 0, config.positive_weight)
    weight = weight.where(same_service_negative == 0, config.same_service_negative_weight)
    weight = weight.where(exact_label == 0, config.positive_weight)
    return weight


def train_exact_metric_reranker(
    feature_frame: pd.DataFrame,
    config: ExactMetricTrainConfig | None = None,
) -> dict:
    """Fit a learned reranker using exact root-metric labels."""
    config = config or ExactMetricTrainConfig()
    if feature_frame.empty:
        raise ValueError("feature_frame is empty")
    if "exact_label_binary" not in feature_frame.columns:
        raise ValueError("feature_frame must include exact_label_binary")

    labels = feature_frame["exact_label_binary"].astype(int)
    sample_weight = _exact_metric_sample_weight(feature_frame, config)
    learned = _fit_logistic_linear_model(
        feature_frame=feature_frame,
        labels=labels,
        sample_weight=sample_weight,
        feature_columns=config.feature_columns,
        max_iter=config.max_iter,
        class_weight=config.class_weight,
        random_state=config.random_state,
    )
    return {
        "model": learned,
        "feature_columns": config.feature_columns,
        "train_rows": int(len(feature_frame)),
        "positive_rows": int(labels.sum()),
        "negative_rows": int((1 - labels).sum()),
        "sample_weight_summary": {
            "positive_weight": config.positive_weight,
            "same_service_negative_weight": config.same_service_negative_weight,
            "other_negative_weight": config.other_negative_weight,
        },
    }


def _score_case_metrics(
    case_frame: pd.DataFrame,
    model: LinearSelectorModel,
) -> list[str]:
    """Return metric names ranked by learned score for one case."""
    scored = case_frame.copy()
    scored["learned_score"] = model.score_frame(scored)
    scored = scored.sort_values(
        by=["learned_score", "metric_final_score_heuristic", "metric"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    return scored["metric"].tolist()


def _evaluate_ranked_case(
    ranked_metrics: list[str],
    target_metric: str,
    target_service: str,
) -> dict:
    """Compute exact metric and service hits for one ranked case."""
    ranked_services = [metric_name.split("_", 1)[0] for metric_name in ranked_metrics]
    return {
        "metric": {k: int(target_metric in ranked_metrics[:k]) for k in TOP_K_VALUES},
        "service": {k: int(target_service in ranked_services[:k]) for k in TOP_K_VALUES},
    }


def cross_validate_exact_metric_reranker(
    feature_frame: pd.DataFrame,
    config: ExactMetricTrainConfig | None = None,
    group_column: str = "case_key",
) -> dict:
    """Run leave-one-group-out CV for exact metric reranking using the logistic ranker."""
    config = config or ExactMetricTrainConfig()
    return cross_validate_with_train_fn(
        feature_frame,
        train_fn=lambda train_frame: train_exact_metric_reranker(train_frame, config=config),
        group_column=group_column,
    )


def cross_validate_with_train_fn(
    feature_frame: pd.DataFrame,
    train_fn,
    group_column: str = "case_key",
) -> dict:
    """Generic leave-one-group-out CV.

    `train_fn(train_frame) -> dict` must return a dict containing key `"model"` whose value
    has a `score_frame(df) -> pd.Series` method. The fold loop, ranking, and accuracy
    accounting are identical to the legacy `cross_validate_exact_metric_reranker`.
    """
    if feature_frame.empty:
        raise ValueError("feature_frame is empty")
    if group_column not in feature_frame.columns:
        raise ValueError(f"{group_column=} not found in feature_frame")

    groups = feature_frame[group_column].astype(str)
    unique_groups = groups.drop_duplicates().tolist()

    total_cases = 0
    hits = {k: 0 for k in TOP_K_VALUES}
    service_hits = {k: 0 for k in TOP_K_VALUES}
    per_fault: dict[str, dict[str, int]] = {}

    for group_value in unique_groups:
        train_frame = feature_frame[groups != group_value].reset_index(drop=True)
        test_frame = feature_frame[groups == group_value].reset_index(drop=True)
        if train_frame.empty or test_frame.empty:
            continue

        trained = train_fn(train_frame)
        model = trained["model"]
        for _, case_rows in test_frame.groupby("case_key", sort=False):
            ranked_metrics = _score_case_metrics(case_rows.reset_index(drop=True), model)
            target_metric = str(case_rows.iloc[0]["target_metric"])
            target_service = str(case_rows.iloc[0]["root_service"])
            fault_type = str(case_rows.iloc[0]["fault_type"])
            case_eval = _evaluate_ranked_case(ranked_metrics, target_metric, target_service)

            total_cases += 1
            for k in TOP_K_VALUES:
                hits[k] += case_eval["metric"][k]
                service_hits[k] += case_eval["service"][k]

            entry = per_fault.setdefault(fault_type, {"count": 0, "top1": 0, "top3": 0})
            entry["count"] += 1
            entry["top1"] += case_eval["metric"][1]
            entry["top3"] += case_eval["metric"][3]

    if total_cases == 0:
        raise ValueError("cross validation produced zero cases")

    return {
        "group_column": group_column,
        "cases": total_cases,
        "service_top1": service_hits[1] / total_cases,
        "service_top3": service_hits[3] / total_cases,
        "service_top5": service_hits[5] / total_cases,
        "service_avg5": sum(service_hits[k] for k in TOP_K_VALUES)
        / (len(TOP_K_VALUES) * total_cases),
        "metric_top1": hits[1] / total_cases,
        "metric_top3": hits[3] / total_cases,
        "metric_top5": hits[5] / total_cases,
        "metric_avg5": sum(hits[k] for k in TOP_K_VALUES)
        / (len(TOP_K_VALUES) * total_cases),
        "per_fault": {
            fault: {
                "top1": value["top1"] / value["count"],
                "top3": value["top3"] / value["count"],
                "count": value["count"],
            }
            for fault, value in sorted(per_fault.items())
        },
    }


def _families_held_out_per_fold(
    feature_frame: pd.DataFrame,
    group_column: str,
) -> dict[str, list[str]]:
    """For each fold, list root metric families that disappear from training when that fold is held out."""
    if "target_metric_family" not in feature_frame.columns or group_column not in feature_frame.columns:
        return {}
    case_pairs = feature_frame[[group_column, "target_metric_family"]].drop_duplicates()
    per_fold: dict[str, list[str]] = {}
    for fold_value in case_pairs[group_column].astype(str).drop_duplicates().tolist():
        in_fold = set(
            case_pairs.loc[case_pairs[group_column].astype(str) == fold_value, "target_metric_family"].astype(str)
        )
        out_of_fold = set(
            case_pairs.loc[case_pairs[group_column].astype(str) != fold_value, "target_metric_family"].astype(str)
        )
        disappeared = sorted(in_fold - out_of_fold)
        if disappeared:
            per_fold[fold_value] = disappeared
    return per_fold


def cross_validate_by_groups(
    feature_frame: pd.DataFrame,
    group_columns: tuple[str, ...] = ("case_key", "fault_type", "root_service"),
    config: ExactMetricTrainConfig | None = None,
) -> dict[str, dict]:
    """Run leave-one-group-out CV for each named group column.

    Returns a dict keyed by group column. Each value carries the underlying CV summary
    plus `held_out_root_metric_families_by_fold` so leakage-aware readers can see which
    folds have unseen root families in training (e.g., leaving out fault_type='disk'
    removes the entire 'diskio' family as a root cause from training).
    """
    config = config or ExactMetricTrainConfig()
    results: dict[str, dict] = {}
    for group_column in group_columns:
        cv_summary = cross_validate_exact_metric_reranker(
            feature_frame,
            config=config,
            group_column=group_column,
        )
        cv_summary["held_out_root_metric_families_by_fold"] = _families_held_out_per_fold(
            feature_frame,
            group_column,
        )
        results[group_column] = cv_summary
    return results
