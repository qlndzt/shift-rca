"""Statistical RCA based on incident-window shifts and propagation coverage."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import networkx as nx
import numpy as np
import pandas as pd


EPS = 1e-12


def extract_service_name(metric_name: str) -> str | None:
    if not isinstance(metric_name, str) or "_" not in metric_name:
        return None
    return metric_name.split("_", 1)[0]


def _safe_float(value, digits: int = 6):
    if value is None:
        return None
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        return None
    return round(value, digits)


def _clip01(value: float) -> float:
    return float(min(max(value, 0.0), 1.0))


def _normalize_cap(value: float, cap: float) -> float:
    return _clip01(float(value) / max(float(cap), EPS))


def _estimate_sample_period(times: np.ndarray) -> float:
    if times is None or len(times) < 2:
        return 60.0
    diffs = np.diff(np.asarray(times, dtype=float))
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        return 60.0
    return float(np.median(diffs))


def _ks_statistic(normal_values: np.ndarray, anomal_values: np.ndarray) -> float:
    if len(normal_values) == 0 or len(anomal_values) == 0:
        return 0.0
    normal_sorted = np.sort(np.asarray(normal_values, dtype=float))
    anomal_sorted = np.sort(np.asarray(anomal_values, dtype=float))
    support = np.sort(np.unique(np.concatenate([normal_sorted, anomal_sorted])))
    normal_cdf = np.searchsorted(normal_sorted, support, side="right") / len(normal_sorted)
    anomal_cdf = np.searchsorted(anomal_sorted, support, side="right") / len(anomal_sorted)
    return float(np.max(np.abs(normal_cdf - anomal_cdf)))


def _mad_scale(values: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    center = np.median(values)
    mad = np.median(np.abs(values - center))
    return float(mad * 1.4826)


def _detect_counter_like(values: np.ndarray) -> bool:
    values = np.asarray(values, dtype=float)
    if len(values) < 6:
        return False
    diffs = np.diff(values)
    if len(diffs) == 0:
        return False
    diff_scale = float(np.percentile(np.abs(diffs), 90)) if np.any(diffs) else 0.0
    tolerance = max(diff_scale * 0.10, EPS)
    monotonic_ratio = float(np.mean(diffs >= -tolerance))
    positive_ratio = float(np.mean(diffs > tolerance))
    spread = float(np.percentile(values, 95) - np.percentile(values, 5))
    return monotonic_ratio >= 0.90 and positive_ratio >= 0.55 and spread > tolerance


def _transform_metric(values: np.ndarray) -> tuple[np.ndarray, str]:
    values = np.asarray(values, dtype=float)
    if _detect_counter_like(values):
        return np.diff(values, prepend=values[0]), "diff"
    return values, "level"


def _find_stable_onset(
    excursions: np.ndarray,
    anomal_times: np.ndarray,
    min_consecutive: int,
) -> tuple[float | None, int | None, float]:
    excursions = np.asarray(excursions, dtype=bool)
    if len(excursions) == 0:
        return None, None, 0.0

    run_length = max(int(min_consecutive), 1)
    for start in range(0, len(excursions) - run_length + 1):
        if bool(np.all(excursions[start : start + run_length])):
            tail = excursions[start:]
            stability = float(np.mean(tail)) if len(tail) else 0.0
            onset = float(anomal_times[start] - anomal_times[0]) if len(anomal_times) > start else None
            return onset, start, stability
    return None, None, 0.0


def _graph_distance(graph: nx.DiGraph | None, source: str, target: str) -> int | None:
    if graph is None or source not in graph or target not in graph:
        return None
    if source == target:
        return 0
    try:
        return int(nx.shortest_path_length(graph, source=source, target=target))
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


def _trigger_proximity_score(graph: nx.DiGraph | None, service: str, trigger_service: str | None) -> float:
    if not trigger_service:
        return 0.0
    if service == trigger_service:
        return 1.0
    distance = _graph_distance(graph, service, trigger_service)
    if distance is None:
        return 0.0
    return 1.0 / float(distance + 1)


def load_service_graph(graph_source) -> nx.DiGraph | None:
    if graph_source is None:
        return None
    if isinstance(graph_source, nx.DiGraph):
        return graph_source

    if isinstance(graph_source, (str, Path)):
        graph_data = json.loads(Path(graph_source).read_text())
    else:
        graph_data = graph_source

    graph = nx.DiGraph()
    for node in graph_data.get("nodes", []):
        service = node.get("service")
        if service:
            graph.add_node(service)
    for edge in graph_data.get("edges", []):
        src = edge.get("src")
        dst = edge.get("dst")
        if src and dst:
            graph.add_edge(src, dst, **edge)
    return graph


def _metric_record(
    metric_name: str,
    values: np.ndarray,
    normal_mask: np.ndarray,
    anomaly_mask: np.ndarray,
    times: np.ndarray,
    min_consecutive: int,
    sigma_factor: float,
) -> dict:
    transformed, transform_mode = _transform_metric(values)
    normal_values = transformed[normal_mask]
    anomal_values = transformed[anomaly_mask]

    baseline_center = float(np.median(normal_values)) if len(normal_values) else 0.0
    baseline_scale = max(
        _mad_scale(normal_values),
        float(np.std(normal_values)) if len(normal_values) else 0.0,
        float(np.percentile(np.abs(normal_values), 75)) * 0.05 if len(normal_values) else 0.0,
        EPS,
    )
    anomaly_center = float(np.median(anomal_values)) if len(anomal_values) else 0.0

    excursions = np.abs(anomal_values - baseline_center) > max(float(sigma_factor) * baseline_scale, EPS)
    anomal_times = times[anomaly_mask]
    onset_sec, onset_idx, stability = _find_stable_onset(
        excursions=excursions,
        anomal_times=anomal_times,
        min_consecutive=min_consecutive,
    )
    persistence = float(np.mean(excursions)) if len(excursions) else 0.0
    sample_period_sec = _estimate_sample_period(times)
    anomaly_window_sec = (
        float(max(anomal_times[-1] - anomal_times[0], sample_period_sec))
        if len(anomal_times) >= 2
        else sample_period_sec
    )

    mean_shift = abs(float(np.mean(anomal_values)) - float(np.mean(normal_values))) / baseline_scale
    median_shift = abs(anomaly_center - baseline_center) / baseline_scale
    variance_ratio = (
        float(np.std(anomal_values) + EPS) / float(np.std(normal_values) + EPS)
        if len(normal_values) and len(anomal_values)
        else 1.0
    )
    variance_shift = abs(math.log(max(variance_ratio, EPS)))
    ks_stat = _ks_statistic(normal_values, anomal_values)

    onset_bonus = 0.0
    if onset_sec is not None:
        onset_bonus = 1.0 - min(max(float(onset_sec), 0.0) / max(anomaly_window_sec, sample_period_sec), 1.0)

    self_score = (
        0.30 * _normalize_cap(mean_shift, 8.0)
        + 0.25 * _normalize_cap(median_shift, 8.0)
        + 0.20 * ks_stat
        + 0.15 * _normalize_cap(variance_shift, 3.0)
        + 0.10 * persistence
    )
    response_score = onset_bonus * (0.40 + 0.60 * max(persistence, stability))

    return {
        "metric": metric_name,
        "service": extract_service_name(metric_name),
        "transform_mode": transform_mode,
        "mean_shift_z": _safe_float(mean_shift),
        "median_shift_z": _safe_float(median_shift),
        "variance_ratio": _safe_float(variance_ratio),
        "ks_stat": _safe_float(ks_stat),
        "persistence": _safe_float(persistence),
        "stability": _safe_float(stability),
        "onset_sec": _safe_float(onset_sec),
        "sample_period_sec": _safe_float(sample_period_sec),
        "self_score": _safe_float(self_score),
        "response_score": _safe_float(response_score),
        "baseline_center": _safe_float(baseline_center),
        "anomaly_center": _safe_float(anomaly_center),
        "onset_index": int(onset_idx) if onset_idx is not None else None,
    }


def _service_onset(metrics: list[dict]) -> float | None:
    primary = [
        float(metric["onset_sec"])
        for metric in metrics
        if metric.get("onset_sec") is not None and float(metric.get("self_score", 0.0) or 0.0) >= 0.20
    ]
    if primary:
        return min(primary)
    fallback = [
        float(metric["onset_sec"])
        for metric in metrics
        if metric.get("onset_sec") is not None
    ]
    if fallback:
        return min(fallback)
    return None


def _temporal_propagation_score(
    service: str,
    service_rows: dict[str, dict],
    anomaly_weights: dict[str, float],
    anomaly_window_sec: float,
    tolerance_sec: float,
) -> float:
    current = service_rows[service]
    onset = current.get("service_onset_sec")
    if onset is None:
        return 0.0

    total_weight = sum(anomaly_weights.values())
    if total_weight <= 0:
        return 0.0

    score = 0.0
    for target, weight in anomaly_weights.items():
        target_onset = service_rows[target].get("service_onset_sec")
        if target == service:
            score += weight
            continue
        if target_onset is None or target_onset + tolerance_sec < onset:
            continue
        delay = max(float(target_onset) - float(onset), 0.0)
        closeness = 1.0 - min(delay / max(anomaly_window_sec, tolerance_sec), 1.0)
        score += weight * (0.50 + 0.50 * closeness)
    return score / total_weight


def _graph_propagation_score(
    service: str,
    service_rows: dict[str, dict],
    anomaly_weights: dict[str, float],
    graph: nx.DiGraph | None,
    tolerance_sec: float,
    trigger_service: str | None,
) -> tuple[float, list[str], list[str]]:
    total_weight = sum(anomaly_weights.values())
    if total_weight <= 0:
        return 0.0, [], []

    score = 0.0
    covered_services = []
    paths = []
    current_onset = service_rows[service].get("service_onset_sec")

    for target, weight in anomaly_weights.items():
        distance = _graph_distance(graph, service, target)
        if distance is None:
            continue
        target_onset = service_rows[target].get("service_onset_sec")
        time_factor = 1.0
        if (
            current_onset is not None
            and target_onset is not None
            and target != service
            and float(target_onset) + tolerance_sec < float(current_onset)
        ):
            time_factor = 0.25
        score += weight * (1.0 / float(distance + 1)) * time_factor
        covered_services.append(target)
        if distance > 0 and len(paths) < 3 and graph is not None:
            try:
                path = nx.shortest_path(graph, source=service, target=target)
                paths.append(" -> ".join(path))
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                pass

    trigger_bonus = _trigger_proximity_score(graph, service, trigger_service)
    graph_score = score / total_weight
    if trigger_bonus:
        graph_score = 0.85 * graph_score + 0.15 * trigger_bonus
    return graph_score, covered_services, paths


def _method_rank(service_rows: Iterable[dict], score_field: str) -> list[str]:
    return [
        row["service"]
        for row in sorted(
            service_rows,
            key=lambda row: (-float(row.get(score_field, 0.0) or 0.0), row["service"]),
        )
    ]


def stat_rca(
    data: pd.DataFrame,
    inject_time: int | float,
    anomaly_end_time: int | float | None = None,
    trigger_service: str | None = None,
    service_graph: nx.DiGraph | str | Path | None = None,
    min_consecutive: int = 2,
    sigma_factor: float = 3.0,
    candidate_top_n: int | None = None,
) -> dict:
    if "time" not in data.columns:
        raise ValueError("stat_rca expects a 'time' column.")

    graph = load_service_graph(service_graph)

    metric_df = data.copy()
    metric_df = metric_df.sort_values("time").reset_index(drop=True)
    metric_df = metric_df.replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0)

    if anomaly_end_time is None:
        anomaly_mask = metric_df["time"] >= inject_time
    else:
        anomaly_mask = (metric_df["time"] >= inject_time) & (metric_df["time"] <= anomaly_end_time)
    normal_mask = metric_df["time"] < inject_time

    if int(normal_mask.sum()) == 0 or int(anomaly_mask.sum()) == 0:
        raise ValueError("Both normal and anomaly windows must contain at least one row.")

    metric_columns = [column for column in metric_df.columns if column != "time"]
    times = metric_df["time"].to_numpy(dtype=float)

    metric_records = []
    for column in metric_columns:
        series = pd.to_numeric(metric_df[column], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        metric_records.append(
            _metric_record(
                metric_name=column,
                values=series,
                normal_mask=normal_mask.to_numpy(dtype=bool),
                anomaly_mask=anomaly_mask.to_numpy(dtype=bool),
                times=times,
                min_consecutive=min_consecutive,
                sigma_factor=sigma_factor,
            )
        )

    services = {}
    for metric in metric_records:
        service = metric.get("service")
        if not service:
            continue
        services.setdefault(service, []).append(metric)

    service_rows = []
    for service, metrics in sorted(services.items()):
        metrics = sorted(
            metrics,
            key=lambda row: (
                -float(row.get("self_score", 0.0) or 0.0),
                -float(row.get("response_score", 0.0) or 0.0),
                row["metric"],
            ),
        )
        top_metrics = metrics[:3]
        self_score = float(np.mean([float(row.get("self_score", 0.0) or 0.0) for row in top_metrics])) if top_metrics else 0.0
        response_score = float(max(float(row.get("response_score", 0.0) or 0.0) for row in metrics)) if metrics else 0.0
        trigger_score = _trigger_proximity_score(graph, service, trigger_service)
        candidate_score = 0.70 * self_score + 0.25 * response_score + 0.05 * trigger_score
        service_rows.append(
            {
                "service": service,
                "metric_count": len(metrics),
                "service_onset_sec": _safe_float(_service_onset(metrics)),
                "self_score": _safe_float(self_score),
                "response_score": _safe_float(response_score),
                "trigger_score": _safe_float(trigger_score),
                "candidate_score": _safe_float(candidate_score),
                "strongest_metric": metrics[0]["metric"] if metrics else None,
                "top_metrics": [
                    {
                        "metric": row["metric"],
                        "self_score": row["self_score"],
                        "response_score": row["response_score"],
                        "onset_sec": row["onset_sec"],
                        "persistence": row["persistence"],
                        "transform_mode": row["transform_mode"],
                    }
                    for row in top_metrics
                ],
            }
        )

    if not service_rows:
        return {
            "ranks": [],
            "rankings": {},
            "service_details": [],
            "candidate_services": [],
        }

    service_rows = sorted(
        service_rows,
        key=lambda row: (-float(row["candidate_score"] or 0.0), row["service"]),
    )
    if candidate_top_n is None:
        candidate_top_n = max(5, min(len(service_rows), int(math.ceil(len(service_rows) * 0.60))))
    candidate_services = {row["service"] for row in service_rows[:candidate_top_n]}

    max_self = max(float(row["self_score"] or 0.0) for row in service_rows)
    anomaly_threshold = max(0.20, 0.35 * max_self)
    anomaly_rows = [
        row for row in service_rows if float(row["self_score"] or 0.0) >= anomaly_threshold
    ]
    if not anomaly_rows:
        anomaly_rows = service_rows[: min(5, len(service_rows))]
    anomaly_weights = {
        row["service"]: float(row["self_score"] or 0.0) + 0.20 * float(row["response_score"] or 0.0)
        for row in anomaly_rows
    }
    service_row_map = {row["service"]: row for row in service_rows}

    anomaly_times = times[anomaly_mask.to_numpy(dtype=bool)]
    sample_period_sec = _estimate_sample_period(times)
    anomaly_window_sec = (
        float(max(anomaly_times[-1] - anomaly_times[0], sample_period_sec))
        if len(anomaly_times) >= 2
        else sample_period_sec
    )
    tolerance_sec = sample_period_sec

    for row in service_rows:
        graph_score, covered_services, graph_paths = _graph_propagation_score(
            service=row["service"],
            service_rows=service_row_map,
            anomaly_weights=anomaly_weights,
            graph=graph,
            tolerance_sec=tolerance_sec,
            trigger_service=trigger_service,
        )
        temporal_score = _temporal_propagation_score(
            service=row["service"],
            service_rows=service_row_map,
            anomaly_weights=anomaly_weights,
            anomaly_window_sec=anomaly_window_sec,
            tolerance_sec=tolerance_sec,
        )
        propagation_score = 0.60 * graph_score + 0.40 * temporal_score
        final_score = (
            0.60 * float(row["self_score"] or 0.0)
            + 0.35 * propagation_score
            + 0.05 * float(row["response_score"] or 0.0)
        )
        self_prop_score = 0.65 * float(row["self_score"] or 0.0) + 0.35 * propagation_score
        self_resp_score = 0.75 * float(row["self_score"] or 0.0) + 0.25 * float(row["response_score"] or 0.0)

        row["candidate"] = row["service"] in candidate_services
        row["graph_score"] = _safe_float(graph_score)
        row["temporal_score"] = _safe_float(temporal_score)
        row["propagation_score"] = _safe_float(propagation_score)
        row["topology_only_score"] = _safe_float(graph_score)
        row["self_prop_score"] = _safe_float(self_prop_score)
        row["self_resp_score"] = _safe_float(self_resp_score)
        row["final_score"] = _safe_float(final_score)
        row["covered_anomalous_services"] = covered_services[:5]
        row["graph_paths"] = graph_paths

        strongest_metric = row["strongest_metric"]
        onset = row.get("service_onset_sec")
        if strongest_metric and onset is not None:
            evidence = (
                f"{strongest_metric} shifts earliest for {row['service']} "
                f"({onset:.0f}s after injection) and the service explains "
                f"{len(covered_services)} anomalous services."
            )
        elif strongest_metric:
            evidence = f"{strongest_metric} is the strongest anomaly indicator for {row['service']}."
        else:
            evidence = f"{row['service']} has no retained metric evidence."
        row["evidence"] = evidence

    rankings = {
        "full": _method_rank(service_rows, "final_score"),
        "anomaly_only": _method_rank(service_rows, "self_score"),
        "response_only": _method_rank(service_rows, "response_score"),
        "topology_only": _method_rank(service_rows, "topology_only_score"),
        "self_prop": _method_rank(service_rows, "self_prop_score"),
        "self_resp": _method_rank(service_rows, "self_resp_score"),
    }

    ranked_metrics = [
        row["metric"]
        for row in sorted(
            metric_records,
            key=lambda row: (
                -(0.75 * float(row.get("self_score", 0.0) or 0.0) + 0.25 * float(row.get("response_score", 0.0) or 0.0)),
                row["metric"],
            ),
        )
    ]

    service_rows = sorted(
        service_rows,
        key=lambda row: (-float(row.get("final_score", 0.0) or 0.0), row["service"]),
    )

    return {
        "ranks": rankings["full"],
        "rankings": rankings,
        "candidate_services": [row["service"] for row in service_rows if row["candidate"]],
        "service_details": service_rows,
        "ranked_metrics": ranked_metrics[:20],
        "metadata": {
            "inject_time": int(inject_time),
            "anomaly_end_time": int(anomaly_end_time) if anomaly_end_time is not None else None,
            "normal_rows": int(normal_mask.sum()),
            "anomaly_rows": int(anomaly_mask.sum()),
            "sample_period_sec": _safe_float(sample_period_sec),
            "anomaly_window_sec": _safe_float(anomaly_window_sec),
            "anomalous_services": list(anomaly_weights),
        },
    }
