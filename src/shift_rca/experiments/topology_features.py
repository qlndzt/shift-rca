"""Topology-feature experiments for the context-selector reranker.

This driver keeps the metric-only selector scaffold unchanged, then appends
service-level topology/trace-flow features to the learned reranker's input. That
isolates whether topology helps the reranker, without changing the heuristic
candidate-generation path.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shift_rca.data.cases import annotate_exact_metric_labels, discover_case_dirs
from shift_rca.features.schema import CURATED_RERANKER_FEATURE_COLUMNS, build_reranker_feature_frame
from shift_rca.features.metrics import load_case_metric_feature_frame
from shift_rca.models.pairwise import PairwiseRankerConfig, train_pairwise_reranker
from shift_rca.models.heuristic import SelectorConfig, select_metric_items
from shift_rca.features.topology import build_service_topology_feature_frame
from shift_rca.features.traces import load_trace_summary
from shift_rca.evaluation.ranking import cross_validate_with_train_fn


HEADLINE_CV_GROUP = "root_service"


STATIC_TOPOLOGY_FEATURE_COLUMNS = (
    "service_indegree",
    "service_outdegree",
    "reachable_abnormal_service_count",
    "upstream_abnormal_service_count",
)

TRACE_FLOW_FEATURE_COLUMNS = (
    "trace_incoming_edge_count",
    "trace_outgoing_edge_count",
    "trace_incoming_edge_score",
    "trace_outgoing_edge_score",
    "trace_local_service_score",
    "trace_sink_score",
    "trace_bridge_score",
    "trace_is_source",
    "trace_is_bridge",
    "trace_is_sink",
    "trace_is_local",
    "trace_incoming_max_p95_ratio",
    "trace_outgoing_max_p95_ratio",
    "trace_incoming_min_call_rate_ratio",
    "trace_outgoing_min_call_rate_ratio",
)

SMALL_TOPOLOGY_FEATURE_COLUMNS = (
    "topology_direction_balance",
    "trace_incoming_dominance",
    "trace_outgoing_symptom_ratio",
)

DELAY_EDGE_FEATURE_COLUMNS = (
    "edge_local_delay_excess",
    "edge_incoming_inflated_count",
    "edge_outgoing_normality_score",
)

LATENCY_TOPOLOGY_INTERACTION_FEATURE_COLUMNS = (
    "latency_topology_direction_balance",
    "latency_trace_incoming_dominance",
    "latency_trace_outgoing_symptom_ratio",
    "latency_edge_local_delay_excess",
    "latency_edge_incoming_inflated_count",
    "latency_edge_outgoing_normality_score",
)

EDGE_INFLATION_THRESHOLD = 1.1

ALL_TOPOLOGY_FEATURE_COLUMNS = (
    STATIC_TOPOLOGY_FEATURE_COLUMNS
    + TRACE_FLOW_FEATURE_COLUMNS
    + SMALL_TOPOLOGY_FEATURE_COLUMNS
    + DELAY_EDGE_FEATURE_COLUMNS
)


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Convert optional numeric values into finite floats."""
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(converted):
        return default
    return converted


def _build_trace_flow_feature_frame(summary: dict, services: list[str]) -> pd.DataFrame:
    """Build service-level trace-flow role features from trace_summary.json."""
    rows_by_service: dict[str, dict[str, Any]] = {}
    for row in summary.get("top_service_flow_roles") or []:
        service = row.get("service")
        if not service:
            continue
        role_hint = str(row.get("role_hint") or "")
        rows_by_service[str(service)] = {
            "service": str(service),
            "trace_incoming_edge_count": _safe_float(row.get("incoming_edge_count")),
            "trace_outgoing_edge_count": _safe_float(row.get("outgoing_edge_count")),
            "trace_incoming_edge_score": _safe_float(row.get("incoming_edge_score")),
            "trace_outgoing_edge_score": _safe_float(row.get("outgoing_edge_score")),
            "trace_local_service_score": _safe_float(row.get("local_service_score")),
            "trace_sink_score": _safe_float(row.get("sink_score")),
            "trace_bridge_score": _safe_float(row.get("bridge_score")),
            "trace_is_source": float(role_hint == "source"),
            "trace_is_bridge": float(role_hint == "bridge"),
            "trace_is_sink": float(role_hint == "sink"),
            "trace_is_local": float(role_hint == "local"),
            "trace_incoming_max_p95_ratio": _safe_float(row.get("incoming_max_p95_ratio")),
            "trace_outgoing_max_p95_ratio": _safe_float(row.get("outgoing_max_p95_ratio")),
            "trace_incoming_min_call_rate_ratio": _safe_float(row.get("incoming_min_call_rate_ratio")),
            "trace_outgoing_min_call_rate_ratio": _safe_float(row.get("outgoing_min_call_rate_ratio")),
        }

    rows = []
    for service in services:
        default_row = {"service": service}
        for column in TRACE_FLOW_FEATURE_COLUMNS:
            default_row[column] = 0.0
        default_row.update(rows_by_service.get(service, {}))
        rows.append(default_row)
    return pd.DataFrame(rows)


def _build_delay_edge_feature_frame(summary: dict, services: list[str]) -> pd.DataFrame:
    """Build delay-targeted per-service edge features from top_edge_changes.

    For each service, summarize its incoming and outgoing edges' p95 duration ratios:

    - ``edge_local_delay_excess`` = log1p(max incoming p95) - log1p(max outgoing p95).
      Positive means the service absorbs slowness without propagating it (root candidate);
      negative means the service is just propagating downstream slowdown.
    - ``edge_incoming_inflated_count`` = number of incoming edges with p95 ratio above
      ``EDGE_INFLATION_THRESHOLD``. Targets deep-root cases where many callers each see
      a mild slowdown from the same downstream root.
    - ``edge_outgoing_normality_score`` = 1 / (1 + max(0, max outgoing p95 - 1)).
      Close to 1 means clean outgoing calls; small means propagator. Defaults to 1.0
      when the service has no outgoing edges represented in the trace.
    """
    incoming_p95_by_service: dict[str, list[float]] = defaultdict(list)
    outgoing_p95_by_service: dict[str, list[float]] = defaultdict(list)

    for edge in summary.get("top_edge_changes") or []:
        src = edge.get("src")
        dst = edge.get("dst")
        ratio = _safe_float(edge.get("p95_duration_ratio"), default=1.0)
        if src:
            outgoing_p95_by_service[str(src)].append(ratio)
        if dst:
            incoming_p95_by_service[str(dst)].append(ratio)

    rows = []
    for service in services:
        in_ratios = incoming_p95_by_service.get(service, [])
        out_ratios = outgoing_p95_by_service.get(service, [])
        max_in = max(in_ratios) if in_ratios else 0.0
        max_out = max(out_ratios) if out_ratios else 0.0

        local_excess = float(np.log1p(max(0.0, max_in)) - np.log1p(max(0.0, max_out)))
        inflated_count = float(sum(1 for r in in_ratios if r > EDGE_INFLATION_THRESHOLD))
        if out_ratios:
            outgoing_normality = 1.0 / (1.0 + max(0.0, max_out - 1.0))
        else:
            outgoing_normality = 1.0

        rows.append(
            {
                "service": service,
                "edge_local_delay_excess": local_excess,
                "edge_incoming_inflated_count": inflated_count,
                "edge_outgoing_normality_score": float(outgoing_normality),
            }
        )
    return pd.DataFrame(rows)


def _build_case_topology_feature_frame(
    case_dir: Path,
    *,
    dataset: str,
    services: list[str],
    inject_time: int | float | None,
) -> tuple[pd.DataFrame, dict]:
    """Build static topology and trace-flow features for one case."""
    summary = load_trace_summary(
        case_dir,
        dataset=dataset,
        inject_time=inject_time,
        metric_services=set(services),
    )
    edge_rows = pd.DataFrame(summary.get("top_edge_changes") or [])
    metric_service_frame = pd.DataFrame({"service": services})
    static_frame = build_service_topology_feature_frame(metric_service_frame, edge_rows=edge_rows)
    flow_frame = _build_trace_flow_feature_frame(summary, services)
    delay_edge_frame = _build_delay_edge_feature_frame(summary, services)
    feature_frame = (
        static_frame.merge(flow_frame, on="service", how="outer")
        .merge(delay_edge_frame, on="service", how="outer")
        .fillna(0.0)
    )
    return feature_frame, {
        "available": bool(summary.get("available", False)),
        "reason": summary.get("reason"),
        "source": summary.get("source"),
        "edge_count": int(len(edge_rows)),
        "flow_role_count": int(len(summary.get("top_service_flow_roles") or [])),
    }


def _append_small_topology_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add compact direction-aware topology features to a training frame."""
    result = frame.copy()
    incoming = pd.to_numeric(result.get("trace_incoming_edge_score", 0.0), errors="coerce").fillna(0.0)
    outgoing = pd.to_numeric(result.get("trace_outgoing_edge_score", 0.0), errors="coerce").fillna(0.0)
    local = pd.to_numeric(result.get("trace_local_service_score", 0.0), errors="coerce").fillna(0.0)
    upstream = pd.to_numeric(result.get("upstream_abnormal_service_count", 0.0), errors="coerce").fillna(0.0)
    downstream = pd.to_numeric(result.get("reachable_abnormal_service_count", 0.0), errors="coerce").fillna(0.0)

    result["topology_direction_balance"] = (upstream - downstream) / (upstream + downstream + 1.0)
    result["trace_incoming_dominance"] = incoming / (incoming + outgoing + 1e-6)
    result["trace_outgoing_symptom_ratio"] = outgoing / (incoming + outgoing + local + 1e-6)
    for column in SMALL_TOPOLOGY_FEATURE_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce").fillna(0.0)
    return result


def _append_latency_topology_interaction_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Gate service-level topology evidence to latency-family metric candidates.

    Raw topology columns are service-level, so adding them to every metric on the
    same service can perturb resource-root calibration. These interaction
    features target the main topology failure mode more narrowly: propagated
    latency symptoms outranking the real root, while true delay roots should have
    locally consistent incoming-edge evidence.
    """
    result = frame.copy()
    is_latency = pd.to_numeric(result.get("is_latency_metric", 0.0), errors="coerce").fillna(0.0)
    source_columns = {
        "latency_topology_direction_balance": "topology_direction_balance",
        "latency_trace_incoming_dominance": "trace_incoming_dominance",
        "latency_trace_outgoing_symptom_ratio": "trace_outgoing_symptom_ratio",
        "latency_edge_local_delay_excess": "edge_local_delay_excess",
        "latency_edge_incoming_inflated_count": "edge_incoming_inflated_count",
        "latency_edge_outgoing_normality_score": "edge_outgoing_normality_score",
    }
    for target_column, source_column in source_columns.items():
        values = pd.to_numeric(result.get(source_column, 0.0), errors="coerce").fillna(0.0)
        result[target_column] = (is_latency * values).astype(float)
    return result


def build_topology_training_dataset(
    *,
    dataset_root: Path,
    dataset: str,
    output_path: Path,
) -> tuple[pd.DataFrame, dict]:
    """Export reranker training rows with appended topology columns."""
    frames: list[pd.DataFrame] = []
    trace_case_stats: list[dict] = []
    for case_dir in discover_case_dirs(dataset_root):
        metric_frame = load_case_metric_feature_frame(case_dir=case_dir, dataset=dataset)
        if metric_frame.empty:
            continue

        selection = select_metric_items(metric_frame, config=SelectorConfig(variant="baseline"))
        labeled = annotate_exact_metric_labels(selection.metric_items, case_dir=case_dir)
        reranker_frame = build_reranker_feature_frame(labeled)
        services = sorted(set(reranker_frame["service"].astype(str).tolist()))
        inject_time = pd.to_numeric(reranker_frame.get("inject_time", pd.Series(dtype=float)), errors="coerce")
        case_inject_time = float(inject_time.dropna().iloc[0]) if not inject_time.dropna().empty else None
        topo_frame, topo_stats = _build_case_topology_feature_frame(
            Path(case_dir),
            dataset=dataset,
            services=services,
            inject_time=case_inject_time,
        )
        topo_stats["case_key"] = str(reranker_frame.iloc[0]["case_key"])
        trace_case_stats.append(topo_stats)

        merged = reranker_frame.merge(topo_frame, on="service", how="left")
        for column in STATIC_TOPOLOGY_FEATURE_COLUMNS + TRACE_FLOW_FEATURE_COLUMNS:
            merged[column] = pd.to_numeric(merged.get(column, 0.0), errors="coerce").fillna(0.0)
        for column in ("edge_local_delay_excess", "edge_incoming_inflated_count"):
            merged[column] = pd.to_numeric(merged.get(column, 0.0), errors="coerce").fillna(0.0)
        merged["edge_outgoing_normality_score"] = pd.to_numeric(
            merged.get("edge_outgoing_normality_score", 1.0), errors="coerce"
        ).fillna(1.0)
        merged = _append_small_topology_features(merged)
        merged = _append_latency_topology_interaction_features(merged)
        frames.append(merged)

    dataset_frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_frame.to_csv(output_path, index=False)
    available_cases = sum(1 for row in trace_case_stats if row.get("available"))
    return dataset_frame, {
        "cases": len(trace_case_stats),
        "available_cases": available_cases,
        "availability_rate": available_cases / len(trace_case_stats) if trace_case_stats else 0.0,
        "case_stats": trace_case_stats,
    }


def _evaluate_pairwise(
    feature_frame: pd.DataFrame,
    *,
    feature_columns: tuple[str, ...],
    epochs: int,
    seed: int,
) -> dict:
    """Run leave-one-root-service-out CV for one feature set."""
    config = PairwiseRankerConfig(
        feature_columns=feature_columns,
        epochs=epochs,
        seed=seed,
    )
    return cross_validate_with_train_fn(
        feature_frame,
        train_fn=lambda train_frame: train_pairwise_reranker(train_frame, config=config),
        group_column=HEADLINE_CV_GROUP,
    )


def run(
    *,
    dataset_root: Path,
    dataset: str,
    output_path: Path,
    epochs: int = 40,
    seed: int = 7,
    skip_export: bool = False,
) -> dict:
    """Run topology feature-set comparisons and write a JSON summary."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    training_csv_path = output_path.with_name(output_path.stem + "_training_frame.csv")

    if skip_export and training_csv_path.exists():
        feature_frame = pd.read_csv(training_csv_path)
        if not set(DELAY_EDGE_FEATURE_COLUMNS).issubset(feature_frame.columns):
            print(
                f"cached training frame at {training_csv_path} predates DELAY_EDGE_FEATURE_COLUMNS; re-exporting"
            )
            feature_frame, trace_stats = build_topology_training_dataset(
                dataset_root=dataset_root,
                dataset=dataset,
                output_path=training_csv_path,
            )
        else:
            trace_stats = {"cases": int(feature_frame["case_key"].nunique()), "available_cases": None}
    else:
        feature_frame, trace_stats = build_topology_training_dataset(
            dataset_root=dataset_root,
            dataset=dataset,
            output_path=training_csv_path,
        )
    if feature_frame.empty:
        raise ValueError(f"no training rows discovered under {dataset_root}")
    feature_frame = _append_small_topology_features(feature_frame)
    feature_frame = _append_latency_topology_interaction_features(feature_frame)

    config_specs = [
        ("pairwise_curated", CURATED_RERANKER_FEATURE_COLUMNS),
        ("pairwise_curated_plus_small_topology", CURATED_RERANKER_FEATURE_COLUMNS + SMALL_TOPOLOGY_FEATURE_COLUMNS),
        ("pairwise_curated_plus_static_topology", CURATED_RERANKER_FEATURE_COLUMNS + STATIC_TOPOLOGY_FEATURE_COLUMNS),
        ("pairwise_curated_plus_trace_flow", CURATED_RERANKER_FEATURE_COLUMNS + TRACE_FLOW_FEATURE_COLUMNS),
        ("pairwise_curated_plus_delay_edge", CURATED_RERANKER_FEATURE_COLUMNS + DELAY_EDGE_FEATURE_COLUMNS),
        (
            "pairwise_curated_plus_latency_topology",
            CURATED_RERANKER_FEATURE_COLUMNS + LATENCY_TOPOLOGY_INTERACTION_FEATURE_COLUMNS,
        ),
        ("pairwise_curated_plus_all_topology", CURATED_RERANKER_FEATURE_COLUMNS + ALL_TOPOLOGY_FEATURE_COLUMNS),
    ]
    results = {}
    baseline_top1 = None
    baseline_avg5 = None
    for config_name, feature_columns in config_specs:
        summary = _evaluate_pairwise(
            feature_frame,
            feature_columns=feature_columns,
            epochs=epochs,
            seed=seed,
        )
        if config_name == "pairwise_curated":
            baseline_top1 = summary["metric_top1"]
            baseline_avg5 = summary["metric_avg5"]
        results[config_name] = {
            "feature_count": len(feature_columns),
            "feature_columns": list(feature_columns),
            "root_service": summary,
        }
    if baseline_top1 is None or baseline_avg5 is None:
        raise RuntimeError("baseline result missing")
    for result in results.values():
        result["delta_vs_pairwise_curated_top1"] = result["root_service"]["metric_top1"] - baseline_top1
        result["delta_vs_pairwise_curated_avg5"] = result["root_service"]["metric_avg5"] - baseline_avg5

    payload = {
        "dataset": dataset,
        "dataset_root": str(dataset_root),
        "training_frame_path": str(training_csv_path),
        "training_rows": int(len(feature_frame)),
        "training_cases": int(feature_frame["case_key"].nunique()),
        "cv_group": HEADLINE_CV_GROUP,
        "epochs": epochs,
        "seed": seed,
        "topology_feature_columns": list(ALL_TOPOLOGY_FEATURE_COLUMNS),
        "small_topology_feature_columns": list(SMALL_TOPOLOGY_FEATURE_COLUMNS),
        "latency_topology_interaction_feature_columns": list(LATENCY_TOPOLOGY_INTERACTION_FEATURE_COLUMNS),
        "trace_stats": trace_stats,
        "results": results,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _format_table(payload: dict) -> str:
    """Build an aligned stdout summary."""
    results = payload["results"]
    baseline = results["pairwise_curated"]["root_service"]["metric_top1"]
    baseline_avg5 = results["pairwise_curated"]["root_service"]["metric_avg5"]
    header = (
        f"{'config':<40} {'features':>8} {'top1':>8} {'top3':>8} {'top5':>8} "
        f"{'avg5':>8} {'d_top1':>9} {'d_avg5':>9}"
    )
    lines = [header, "-" * len(header)]
    for config_name, result in results.items():
        summary = result["root_service"]
        lines.append(
            f"{config_name:<40} {result['feature_count']:>8} "
            f"{summary['metric_top1']:>8.4f} {summary['metric_top3']:>8.4f} "
            f"{summary['metric_top5']:>8.4f} {summary['metric_avg5']:>8.4f} "
            f"{summary['metric_top1'] - baseline:>+9.4f} "
            f"{summary['metric_avg5'] - baseline_avg5:>+9.4f}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--skip-export", action="store_true", help="reuse the training CSV next to --output")
    args = parser.parse_args(argv)

    payload = run(
        dataset_root=args.dataset_root,
        dataset=args.dataset,
        output_path=args.output,
        epochs=args.epochs,
        seed=args.seed,
        skip_export=args.skip_export,
    )
    print(_format_table(payload))
    print()
    print(f"summary written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
