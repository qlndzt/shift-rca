"""Offline dataset helpers for selector training and evaluation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from shift_rca.features.schema import build_reranker_feature_frame
from shift_rca.features.metrics import load_case_metric_feature_frame
from shift_rca.models.heuristic import SelectorConfig, select_metric_items
from shift_rca.data.weak_labels import assign_metric_weak_labels


FAULT_TO_METRIC_FAMILY = {
    "delay": "latency",
    "loss": "latency",
    "disk": "diskio",
}


def discover_case_dirs(dataset_root: str | Path) -> list[Path]:
    """Find case directories containing `data.csv` or `simple_metrics.csv`."""
    dataset_path = Path(dataset_root)
    case_dirs = {
        path.parent
        for pattern in ("**/data.csv", "**/simple_metrics.csv")
        for path in dataset_path.glob(pattern)
    }
    return sorted(case_dir for case_dir in case_dirs if case_dir.name != "multi-source-data")


def parse_case_label(case_dir: str | Path) -> dict[str, str]:
    """Infer root service and exact target metric from an RCAEval case path."""
    case_path = Path(case_dir)
    case_group = case_path.parent.name
    root_service, fault_type = case_group.rsplit("_", 1)
    target_family = FAULT_TO_METRIC_FAMILY.get(fault_type, fault_type)
    target_metric = f"{root_service}_{target_family}"
    return {
        "case_group": case_group,
        "case_id": case_path.name,
        "case_key": f"{case_group}/{case_path.name}",
        "root_service": root_service,
        "fault_type": fault_type,
        "target_metric_family": target_family,
        "target_metric": target_metric,
    }


def annotate_exact_metric_labels(
    metric_items: pd.DataFrame,
    case_dir: str | Path,
) -> pd.DataFrame:
    """Attach exact root-metric labels and useful training metadata."""
    if metric_items.empty:
        return metric_items.copy()

    info = parse_case_label(case_dir)
    labeled = metric_items.copy()
    labeled["case_group"] = info["case_group"]
    labeled["case_id"] = info["case_id"]
    labeled["case_key"] = info["case_key"]
    labeled["root_service"] = info["root_service"]
    labeled["fault_type"] = info["fault_type"]
    labeled["target_metric_family"] = info["target_metric_family"]
    labeled["target_metric"] = info["target_metric"]
    labeled["exact_label_binary"] = (labeled["metric"] == info["target_metric"]).astype(int)
    labeled["same_service_negative"] = (
        (labeled["service"] == info["root_service"])
        & (labeled["metric"] != info["target_metric"])
    ).astype(int)
    labeled["root_service_candidate"] = (labeled["service"] == info["root_service"]).astype(int)
    labeled["target_metric_family_candidate"] = (
        labeled["metric_family"] == info["target_metric_family"]
    ).astype(int)
    return labeled


def build_case_exact_metric_training_frame(
    case_dir: str | Path,
    dataset: str,
    selector_config: SelectorConfig | None = None,
    dk_select_useful: bool = False,
) -> pd.DataFrame:
    """Build one learned-reranker training table for a single case."""
    feature_frame = load_case_metric_feature_frame(
        case_dir=case_dir,
        dataset=dataset,
        dk_select_useful=dk_select_useful,
    )
    if feature_frame.empty:
        return feature_frame

    selection = select_metric_items(feature_frame, config=selector_config or SelectorConfig(variant="baseline"))
    labeled = annotate_exact_metric_labels(selection.metric_items, case_dir=case_dir)
    return build_reranker_feature_frame(labeled)


def export_metric_feature_dataset(
    dataset_root: str | Path,
    output_path: str | Path,
    dataset: str,
) -> pd.DataFrame:
    """Export the original weak-label per-metric selector feature table."""
    frames = []
    for case_dir in discover_case_dirs(dataset_root):
        feature_frame = load_case_metric_feature_frame(case_dir=case_dir, dataset=dataset)
        if feature_frame.empty:
            continue
        root_service = str(feature_frame.iloc[0]["root_service"])
        feature_frame = assign_metric_weak_labels(feature_frame, root_service=root_service)
        frames.append(feature_frame)

    dataset_frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    dataset_frame.to_csv(output_file, index=False)
    return dataset_frame


def export_exact_metric_training_dataset(
    dataset_root: str | Path,
    output_path: str | Path,
    dataset: str,
    selector_config: SelectorConfig | None = None,
    dk_select_useful: bool = False,
) -> pd.DataFrame:
    """Export per-metric exact-label reranker training rows for one dataset."""
    frames = []
    for case_dir in discover_case_dirs(dataset_root):
        case_frame = build_case_exact_metric_training_frame(
            case_dir=case_dir,
            dataset=dataset,
            selector_config=selector_config,
            dk_select_useful=dk_select_useful,
        )
        if not case_frame.empty:
            frames.append(case_frame)

    dataset_frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    dataset_frame.to_csv(output_file, index=False)
    return dataset_frame
