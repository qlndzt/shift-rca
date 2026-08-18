"""Controlled distribution-shift dataset generation and paired verification.

This module builds benchmark-compatible derived case roots. The intended
protocol is paired: keep the original RCA label and case key, perturb the
observed deployment context, then evaluate original-vs-shifted performance under
the same training fold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from shift_rca.llm.baseline.trace_summary import get_rcaeval_trace_summary

from shift_rca.data.cases import discover_case_dirs, export_exact_metric_training_dataset
from shift_rca.features.schema import CURATED_RERANKER_FEATURE_COLUMNS
from shift_rca.models.pairwise import PairwiseRankerConfig, train_pairwise_reranker
from shift_rca.experiments.topology_features import (
    ALL_TOPOLOGY_FEATURE_COLUMNS,
    DELAY_EDGE_FEATURE_COLUMNS,
    LATENCY_TOPOLOGY_INTERACTION_FEATURE_COLUMNS,
    SMALL_TOPOLOGY_FEATURE_COLUMNS,
    STATIC_TOPOLOGY_FEATURE_COLUMNS,
    TRACE_FLOW_FEATURE_COLUMNS,
    build_topology_training_dataset,
)
from shift_rca.evaluation.ranking import TOP_K_VALUES, _evaluate_ranked_case, _score_case_metrics


METRIC_FILE_CANDIDATES = ("data.csv", "simple_metrics.csv")
TOPOLOGY_SHIFT_TYPES = {"topology_edge_drop", "topology_edge_add"}
TRAFFIC_SHIFT_TYPES = {"traffic_high_to_low", "traffic_low_to_high"}
PROPAGATION_SHIFT_TYPES = {"load_dependent_propagation"}
METRIC_SHIFT_TYPES = {"baseline_drift", "distractor_symptoms"} | TRAFFIC_SHIFT_TYPES | PROPAGATION_SHIFT_TYPES
SUPPORTED_SHIFT_TYPES = tuple(sorted(METRIC_SHIFT_TYPES | TOPOLOGY_SHIFT_TYPES))
PAIRED_CV_FEATURE_SETS = (
    "curated",
    "curated_plus_small_topology",
    "curated_plus_static_topology",
    "curated_plus_trace_flow",
    "curated_plus_delay_edge",
    "curated_plus_latency_topology",
    "curated_plus_all_topology",
)

TRAFFIC_SENSITIVE_SUFFIX_ELASTICITY = {
    "_workload": 1.0,
    "_socket": 0.9,
    "_cpu": 0.7,
    "_diskio": 0.6,
    "_latency-50": 0.35,
    "_latency-90": 0.4,
    "_mem": 0.25,
}

PROPAGATION_SUFFIX_STRENGTH = {
    "_latency-90": 1.5,
    "_latency-50": 1.2,
    "_latency": 1.1,
    "_socket": 0.9,
    "_error": 0.8,
}

PROPAGATION_TRACE_TOP_K_SERVICES = 128
PROPAGATION_TRACE_TOP_K_EDGES = 256

FAULT_TYPE_PROPAGATION_SUFFIX_STRENGTH = {
    "cpu": {
        "_latency-90": 1.35,
        "_latency-50": 1.05,
        "_latency": 1.0,
        "_socket": 0.45,
    },
    "mem": {
        "_latency-90": 1.2,
        "_latency-50": 0.95,
        "_latency": 0.9,
        "_error": 0.55,
    },
    "memory": {
        "_latency-90": 1.2,
        "_latency-50": 0.95,
        "_latency": 0.9,
        "_error": 0.55,
    },
    "disk": {
        "_latency-90": 1.3,
        "_latency-50": 1.0,
        "_latency": 0.95,
        "_error": 0.4,
    },
    "delay": {
        "_latency-90": 1.6,
        "_latency-50": 1.3,
        "_latency": 1.1,
    },
    "latency": {
        "_latency-90": 1.6,
        "_latency-50": 1.3,
        "_latency": 1.1,
    },
    "loss": {
        "_error": 1.5,
        "_socket": 0.8,
        "_latency-90": 0.55,
        "_latency-50": 0.35,
        "_latency": 0.3,
    },
    "socket": {
        "_socket": 1.5,
        "_error": 0.95,
        "_latency-90": 0.55,
        "_latency-50": 0.35,
        "_latency": 0.3,
    },
}

FAULT_TYPE_SUFFIXES = {
    "cpu": ("_cpu",),
    "mem": ("_mem",),
    "memory": ("_mem",),
    "disk": ("_diskio",),
    "delay": ("_latency-50", "_latency-90"),
    "latency": ("_latency-50", "_latency-90"),
    "loss": ("_error",),
    "socket": ("_socket",),
}


@dataclass(frozen=True)
class ShiftSpec:
    """Configuration for one controlled shift materialization."""

    shift_type: str
    severity: float = 0.25
    seed: int = 7
    copy_trace_summary: bool = True

    def normalized(self) -> "ShiftSpec":
        if self.shift_type not in SUPPORTED_SHIFT_TYPES:
            raise ValueError(
                f"unsupported shift_type={self.shift_type!r}; "
                f"expected one of {list(SUPPORTED_SHIFT_TYPES)}"
            )
        if not np.isfinite(float(self.severity)):
            raise ValueError("severity must be finite")
        return ShiftSpec(
            shift_type=self.shift_type,
            severity=max(0.0, float(self.severity)),
            seed=int(self.seed),
            copy_trace_summary=bool(self.copy_trace_summary),
        )


@dataclass
class ScoreColumnModel:
    """Minimal model adapter that ranks rows by an existing score column."""

    score_column: str = "metric_final_score_heuristic"

    def score_frame(self, frame: pd.DataFrame) -> pd.Series:
        return pd.to_numeric(frame.get(self.score_column, 0.0), errors="coerce").fillna(0.0)


def _stable_case_seed(seed: int, case_key: str, shift_type: str) -> int:
    digest = hashlib.sha256(f"{seed}:{shift_type}:{case_key}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % (2**32)


def _find_metric_file(case_dir: Path) -> Path:
    for filename in METRIC_FILE_CANDIDATES:
        path = case_dir / filename
        if path.exists():
            return path
    raise FileNotFoundError(f"No metric CSV found under {case_dir}")


def _metric_columns(frame: pd.DataFrame) -> list[str]:
    columns = []
    for column in frame.columns:
        if column == "time" or "_" not in str(column):
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.notna().any():
            columns.append(str(column))
    return columns


def _service_name(metric_name: str) -> str:
    return metric_name.split("_", 1)[0]


def _root_service_from_case_dir(case_dir: Path) -> str:
    return case_dir.parent.name.rsplit("_", 1)[0]


def _fault_type_from_case_dir(case_dir: Path) -> str:
    name = case_dir.parent.name
    if "_" not in name:
        return ""
    return name.rsplit("_", 1)[1]


def _normal_mask(frame: pd.DataFrame, inject_time: float | int) -> np.ndarray:
    if "time" in frame.columns:
        times = pd.to_numeric(frame["time"], errors="coerce")
        mask = (times < float(inject_time)).fillna(False).to_numpy(dtype=bool)
        if mask.any() and (~mask).any():
            return mask
    midpoint = max(1, len(frame) // 2)
    mask = np.zeros(len(frame), dtype=bool)
    mask[:midpoint] = True
    return mask


def _column_scale(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return 1.0
    std = float(np.std(finite))
    median = abs(float(np.median(finite)))
    return max(std, 0.1 * median, 1.0)


def _apply_baseline_drift(
    frame: pd.DataFrame,
    *,
    inject_time: float | int,
    severity: float,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict]:
    """Perturb normal-window baselines while preserving metric names and labels."""
    shifted = frame.copy()
    metric_columns = _metric_columns(shifted)
    normal = _normal_mask(shifted, inject_time)
    normal_count = int(normal.sum())
    changed_columns: list[str] = []

    if severity <= 0 or normal_count == 0:
        return shifted, {"changed_metric_columns": changed_columns}

    for column in metric_columns:
        values = pd.to_numeric(shifted[column], errors="coerce").astype(float).to_numpy(copy=True)
        original = values.copy()
        scale = _column_scale(values[normal])

        deployment_scale = float(np.exp(rng.normal(0.0, 0.08 * severity)))
        values = values * deployment_scale

        drift_slope = rng.normal(0.0, 0.20 * severity) * scale
        drift = np.linspace(-0.5, 0.5, normal_count) * drift_slope
        offset = rng.normal(0.0, 0.15 * severity) * scale
        noise = rng.normal(0.0, 0.03 * severity * scale, normal_count)
        values[normal] = values[normal] + offset + drift + noise

        if not np.allclose(original, values, equal_nan=True):
            changed_columns.append(column)
        shifted[column] = values

    return shifted, {"changed_metric_columns": changed_columns}


def _apply_distractor_symptoms(
    frame: pd.DataFrame,
    *,
    case_dir: Path,
    inject_time: float | int,
    severity: float,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict]:
    """Add anomaly-window distractor symptoms outside the labeled root service."""
    shifted = frame.copy()
    if severity <= 0:
        return shifted, {"changed_metric_columns": []}

    root_service = _root_service_from_case_dir(case_dir)
    metric_columns = [
        column
        for column in _metric_columns(shifted)
        if _service_name(column) != root_service
    ]
    if not metric_columns:
        return shifted, {"changed_metric_columns": []}

    normal = _normal_mask(shifted, inject_time)
    anomaly = ~normal
    if not anomaly.any():
        return shifted, {"changed_metric_columns": []}

    change_count = max(1, int(np.ceil(min(1.0, severity) * 0.25 * len(metric_columns))))
    selected = rng.choice(metric_columns, size=min(change_count, len(metric_columns)), replace=False)
    ramp = np.linspace(0.35, 1.0, int(anomaly.sum()))
    changed_columns: list[str] = []

    for column in selected:
        values = pd.to_numeric(shifted[column], errors="coerce").astype(float).to_numpy(copy=True)
        scale = _column_scale(values[normal])
        direction = float(rng.choice([-1.0, 1.0]))
        amplitude = direction * (0.6 + 1.4 * severity) * scale
        noise = rng.normal(0.0, 0.04 * severity * scale, int(anomaly.sum()))
        values[anomaly] = values[anomaly] + ramp * amplitude + noise
        shifted[column] = values
        changed_columns.append(str(column))

    return shifted, {"changed_metric_columns": sorted(changed_columns)}


def _traffic_elasticity(metric_name: str) -> float | None:
    for suffix, elasticity in TRAFFIC_SENSITIVE_SUFFIX_ELASTICITY.items():
        if metric_name.endswith(suffix):
            return float(elasticity)
    return None


def _traffic_level_factor(shift_type: str, severity: float) -> float:
    bounded = min(1.0, max(0.0, float(severity)))
    max_ratio = 3.0
    factor = float(np.exp(np.log(max_ratio) * bounded))
    if shift_type == "traffic_low_to_high":
        return factor
    if shift_type == "traffic_high_to_low":
        return 1.0 / factor
    raise ValueError(f"unsupported traffic shift_type={shift_type!r}")


def _apply_traffic_level_shift(
    frame: pd.DataFrame,
    *,
    shift_type: str,
    severity: float,
) -> tuple[pd.DataFrame, dict]:
    """Apply a benign load-level change across the full case timeline."""
    shifted = frame.copy()
    if severity <= 0:
        return shifted, {
            "changed_metric_columns": [],
            "traffic_level_factor": 1.0,
            "traffic_scaled_columns": {},
        }

    load_factor = _traffic_level_factor(shift_type, severity)
    changed_columns: list[str] = []
    scaled_columns: dict[str, float] = {}

    for column in _metric_columns(shifted):
        elasticity = _traffic_elasticity(column)
        if elasticity is None:
            continue

        values = pd.to_numeric(shifted[column], errors="coerce").astype(float).to_numpy(copy=True)
        original = values.copy()
        column_factor = float(load_factor**elasticity)
        values = values * column_factor

        finite_original = original[np.isfinite(original)]
        if len(finite_original) > 0 and float(np.nanmin(finite_original)) >= 0:
            values = np.maximum(values, 0.0)

        if not np.allclose(original, values, equal_nan=True):
            shifted[column] = values
            changed_columns.append(str(column))
            scaled_columns[str(column)] = round(column_factor, 6)

    return shifted, {
        "changed_metric_columns": sorted(changed_columns),
        "traffic_level_factor": round(load_factor, 6),
        "traffic_scaled_columns": dict(sorted(scaled_columns.items())),
    }


def _column_baseline(values: np.ndarray, normal: np.ndarray) -> float:
    normal_values = values[normal]
    finite = normal_values[np.isfinite(normal_values)]
    if len(finite) == 0:
        finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return 0.0
    return float(np.median(finite))


def _propagation_strength(metric_name: str, fault_type: str = "") -> float | None:
    strength_by_suffix = FAULT_TYPE_PROPAGATION_SUFFIX_STRENGTH.get(
        str(fault_type).lower(),
        PROPAGATION_SUFFIX_STRENGTH,
    )
    for suffix, strength in strength_by_suffix.items():
        if metric_name.endswith(suffix):
            return float(strength)
    return None


def _select_propagation_services(
    *,
    root_service: str,
    metric_services: set[str],
    trace_summary: dict | None,
    severity: float,
) -> list[str]:
    services, _ = _select_propagation_service_evidence(
        root_service=root_service,
        metric_services=metric_services,
        trace_summary=trace_summary,
        severity=severity,
    )
    return services


def _select_propagation_service_evidence(
    *,
    root_service: str,
    metric_services: set[str],
    trace_summary: dict | None,
    severity: float,
) -> tuple[list[str], str]:
    if not trace_summary:
        return [], "missing_trace_summary"

    edge_scores: dict[str, float] = {}
    for edge in trace_summary.get("top_edge_changes") or []:
        src = str(edge.get("src") or "")
        dst = str(edge.get("dst") or "")
        if not src or not dst:
            continue
        if root_service not in {src, dst}:
            continue
        neighbor = dst if src == root_service else src
        if neighbor == root_service or neighbor not in metric_services:
            continue
        score = float(edge.get("severity_score") or abs(float(edge.get("p95_duration_ratio") or 1.0) - 1.0))
        edge_scores[neighbor] = max(edge_scores.get(neighbor, 0.0), score)

    selection_basis = "root_adjacent_trace_edge"
    if not edge_scores:
        selection_basis = "trace_service_change_fallback"
        for service in trace_summary.get("top_service_changes") or []:
            name = str(service.get("service") or "")
            if name == root_service or name not in metric_services:
                continue
            score = float(service.get("severity_score") or abs(float(service.get("p95_duration_ratio") or 1.0) - 1.0))
            edge_scores[name] = max(edge_scores.get(name, 0.0), score)

    if not edge_scores:
        return [], "no_eligible_trace_neighbor"

    max_services = min(4, max(1, int(np.ceil(1.0 + 3.0 * min(1.0, severity)))))
    services = [
        service
        for service, _ in sorted(edge_scores.items(), key=lambda item: (-item[1], item[0]))[
            :max_services
        ]
    ]
    return services, selection_basis


def _apply_load_dependent_propagation_shift(
    frame: pd.DataFrame,
    *,
    case_dir: Path,
    inject_time: float | int,
    severity: float,
    trace_summary: dict | None,
) -> tuple[pd.DataFrame, dict]:
    """Shift the same root fault toward propagation-dominated symptoms under load."""
    shifted, traffic_changes = _apply_traffic_level_shift(
        frame,
        shift_type="traffic_low_to_high",
        severity=severity,
    )
    root_service = _root_service_from_case_dir(case_dir)
    fault_type = _fault_type_from_case_dir(case_dir)
    metric_services = _metric_services(shifted)
    propagation_services, propagation_selection_basis = _select_propagation_service_evidence(
        root_service=root_service,
        metric_services=metric_services,
        trace_summary=trace_summary,
        severity=severity,
    )

    normal = _normal_mask(shifted, inject_time)
    anomaly = ~normal
    if severity <= 0 or not anomaly.any():
        return shifted, {
            **traffic_changes,
            "root_service": root_service,
            "fault_type": fault_type,
            "propagation_fault_type_aware": True,
            "propagation_suffix_strength": FAULT_TYPE_PROPAGATION_SUFFIX_STRENGTH.get(
                str(fault_type).lower(),
                PROPAGATION_SUFFIX_STRENGTH,
            ),
            "propagation_services": propagation_services,
            "propagation_selection_basis": propagation_selection_basis,
            "propagation_changed_columns": [],
            "root_attenuated_columns": [],
        }

    ramp = np.linspace(0.35, 1.0, int(anomaly.sum()))
    bounded = min(1.0, max(0.0, float(severity)))
    propagation_changed: list[str] = []
    root_attenuated: list[str] = []

    for column in _metric_columns(shifted):
        service = _service_name(column)
        strength = _propagation_strength(column, fault_type)
        if service not in propagation_services or strength is None:
            continue
        values = pd.to_numeric(shifted[column], errors="coerce").astype(float).to_numpy(copy=True)
        original = values.copy()
        baseline = _column_baseline(values, normal)
        scale = _column_scale(values[normal])
        if column.endswith("_error") and np.nanmax(np.abs(values[anomaly])) < 1e-8:
            values[anomaly] = values[anomaly] + ramp * (0.2 + 0.8 * bounded)
        else:
            excursion = values[anomaly] - baseline
            values[anomaly] = baseline + excursion * (1.0 + strength * bounded)
            values[anomaly] = values[anomaly] + ramp * 0.15 * strength * bounded * scale
        finite_original = original[np.isfinite(original)]
        if len(finite_original) > 0 and float(np.nanmin(finite_original)) >= 0:
            values = np.maximum(values, 0.0)
        if not np.allclose(original, values, equal_nan=True):
            shifted[column] = values
            propagation_changed.append(str(column))

    target_suffixes = FAULT_TYPE_SUFFIXES.get(fault_type, ())
    attenuation = 1.0 - 0.45 * bounded
    for column in _metric_columns(shifted):
        if _service_name(column) != root_service:
            continue
        if target_suffixes and not column.endswith(target_suffixes):
            continue
        values = pd.to_numeric(shifted[column], errors="coerce").astype(float).to_numpy(copy=True)
        original = values.copy()
        baseline = _column_baseline(values, normal)
        values[anomaly] = baseline + (values[anomaly] - baseline) * attenuation
        finite_original = original[np.isfinite(original)]
        if len(finite_original) > 0 and float(np.nanmin(finite_original)) >= 0:
            values = np.maximum(values, 0.0)
        if not np.allclose(original, values, equal_nan=True):
            shifted[column] = values
            root_attenuated.append(str(column))

    changed_columns = sorted(set(traffic_changes.get("changed_metric_columns", [])) | set(propagation_changed) | set(root_attenuated))
    return shifted, {
        **traffic_changes,
        "changed_metric_columns": changed_columns,
        "root_service": root_service,
        "fault_type": fault_type,
        "propagation_fault_type_aware": True,
        "propagation_suffix_strength": FAULT_TYPE_PROPAGATION_SUFFIX_STRENGTH.get(
            str(fault_type).lower(),
            PROPAGATION_SUFFIX_STRENGTH,
        ),
        "propagation_services": propagation_services,
        "propagation_selection_basis": propagation_selection_basis,
        "propagation_changed_columns": sorted(propagation_changed),
        "root_attenuated_columns": sorted(root_attenuated),
    }


def _metric_services(frame: pd.DataFrame) -> set[str]:
    return {_service_name(column) for column in _metric_columns(frame)}


def _load_trace_summary(
    case_dir: Path,
    *,
    inject_time: float | int | None = None,
    metric_services: set[str] | None = None,
    build_if_missing: bool = False,
) -> tuple[dict | None, str]:
    path = case_dir / "trace_summary.json"
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None, "cached_case_file_invalid_json"
        if not isinstance(payload, dict):
            return None, "cached_case_file_not_object"
        return payload, "cached_case_file"

    if not build_if_missing:
        return None, "missing"
    if inject_time is None:
        return None, "missing_inject_time"

    summary, source = get_rcaeval_trace_summary(
        case_dir=case_dir,
        inject_time=inject_time,
        metric_services=metric_services,
        use_cache=False,
        write_cache=False,
        top_k_services=PROPAGATION_TRACE_TOP_K_SERVICES,
        top_k_edges=PROPAGATION_TRACE_TOP_K_EDGES,
    )
    if summary is None:
        return None, source or "trace_summary_build_failed"
    return summary, source or "built_on_the_fly"


def _trace_services(payload: dict, fallback: Iterable[str]) -> list[str]:
    services = set(str(service) for service in fallback if service)
    for row in payload.get("top_service_flow_roles") or []:
        service = row.get("service")
        if service:
            services.add(str(service))
    for edge in payload.get("top_edge_changes") or []:
        src = edge.get("src")
        dst = edge.get("dst")
        if src:
            services.add(str(src))
        if dst:
            services.add(str(dst))
    return sorted(services)


def _apply_topology_shift(
    payload: dict | None,
    *,
    metric_services: set[str],
    spec: ShiftSpec,
    rng: np.random.Generator,
) -> tuple[dict | None, dict]:
    """Perturb trace-summary edge evidence without touching metric labels."""
    if payload is None:
        return None, {"topology_summary_available": False}

    shifted = json.loads(json.dumps(payload))
    edges = list(shifted.get("top_edge_changes") or [])
    changed: dict = {
        "topology_summary_available": True,
        "original_edge_count": len(edges),
        "dropped_edges": 0,
        "added_edges": 0,
    }
    severity = min(1.0, spec.severity)

    if spec.shift_type == "topology_edge_drop" and edges and severity > 0:
        drop_count = max(1, int(np.ceil(severity * len(edges))))
        drop_count = min(drop_count, len(edges))
        drop_indices = set(rng.choice(len(edges), size=drop_count, replace=False).tolist())
        shifted["top_edge_changes"] = [
            edge for idx, edge in enumerate(edges) if idx not in drop_indices
        ]
        changed["dropped_edges"] = drop_count

    if spec.shift_type == "topology_edge_add" and severity > 0:
        services = _trace_services(shifted, metric_services)
        existing = {
            (str(edge.get("src")), str(edge.get("dst")))
            for edge in edges
            if edge.get("src") and edge.get("dst")
        }
        candidates = [
            (src, dst)
            for src in services
            for dst in services
            if src != dst and (src, dst) not in existing
        ]
        if candidates:
            add_count = max(1, int(np.ceil(severity * max(1, len(edges)))))
            add_count = min(add_count, len(candidates))
            selected_indices = rng.choice(len(candidates), size=add_count, replace=False)
            additions = []
            for idx in selected_indices.tolist():
                src, dst = candidates[idx]
                p95_ratio = float(1.0 + rng.uniform(0.15, 1.0 + severity))
                call_ratio = float(1.0 + rng.uniform(-0.15, 0.25))
                additions.append(
                    {
                        "src": src,
                        "dst": dst,
                        "edge": f"{src}->{dst}",
                        "normal_call_count": 0,
                        "anomaly_call_count": 0,
                        "normal_trace_count": 0,
                        "anomaly_trace_count": 0,
                        "normal_avg_duration_ms": 0.0,
                        "anomaly_avg_duration_ms": 0.0,
                        "normal_p95_duration_ms": 0.0,
                        "anomaly_p95_duration_ms": 0.0,
                        "normal_call_rate_per_min": 0.0,
                        "anomaly_call_rate_per_min": 0.0,
                        "call_rate_ratio": round(call_ratio, 3),
                        "trace_rate_ratio": round(call_ratio, 3),
                        "p95_duration_ratio": round(p95_ratio, 3),
                        "severity_score": round(abs(p95_ratio - 1.0), 3),
                        "shift_synthetic_edge": True,
                    }
                )
            shifted["top_edge_changes"] = additions + edges
            changed["added_edges"] = len(additions)

    shifted["distribution_shift"] = asdict(spec)
    changed["shifted_edge_count"] = len(shifted.get("top_edge_changes") or [])
    return shifted, changed


def materialize_shifted_case(
    case_dir: str | Path,
    output_case_dir: str | Path,
    spec: ShiftSpec,
) -> dict:
    """Write one shifted case directory and return a manifest record."""
    spec = spec.normalized()
    case_path = Path(case_dir)
    output_path = Path(output_case_dir)
    metric_path = _find_metric_file(case_path)
    inject_time_path = case_path / "inject_time.txt"
    inject_time_text = inject_time_path.read_text(encoding="utf-8").strip()
    inject_time = float(inject_time_text)

    case_key = f"{case_path.parent.name}/{case_path.name}"
    rng = np.random.default_rng(_stable_case_seed(spec.seed, case_key, spec.shift_type))
    metric_frame = pd.read_csv(metric_path)
    metric_services = _metric_services(metric_frame)
    trace_summary, trace_summary_source = _load_trace_summary(
        case_path,
        inject_time=inject_time,
        metric_services=metric_services,
        build_if_missing=spec.shift_type in PROPAGATION_SHIFT_TYPES,
    )
    shifted_metric_frame = metric_frame.copy()
    metric_changes: dict = {"changed_metric_columns": []}

    if spec.shift_type == "baseline_drift":
        shifted_metric_frame, metric_changes = _apply_baseline_drift(
            metric_frame,
            inject_time=inject_time,
            severity=spec.severity,
            rng=rng,
        )
    elif spec.shift_type == "distractor_symptoms":
        shifted_metric_frame, metric_changes = _apply_distractor_symptoms(
            metric_frame,
            case_dir=case_path,
            inject_time=inject_time,
            severity=spec.severity,
            rng=rng,
        )
    elif spec.shift_type in TRAFFIC_SHIFT_TYPES:
        shifted_metric_frame, metric_changes = _apply_traffic_level_shift(
            metric_frame,
            shift_type=spec.shift_type,
            severity=spec.severity,
        )
    elif spec.shift_type == "load_dependent_propagation":
        shifted_metric_frame, metric_changes = _apply_load_dependent_propagation_shift(
            metric_frame,
            case_dir=case_path,
            inject_time=inject_time,
            severity=spec.severity,
            trace_summary=trace_summary,
        )

    output_path.mkdir(parents=True, exist_ok=True)
    shifted_metric_frame.to_csv(output_path / metric_path.name, index=False)
    (output_path / "inject_time.txt").write_text(inject_time_text + "\n", encoding="utf-8")

    topology_changes: dict = {}
    if spec.shift_type in TOPOLOGY_SHIFT_TYPES:
        shifted_summary, topology_changes = _apply_topology_shift(
            trace_summary,
            metric_services=_metric_services(shifted_metric_frame),
            spec=spec,
            rng=rng,
        )
        if shifted_summary is not None:
            (output_path / "trace_summary.json").write_text(
                json.dumps(shifted_summary, indent=2),
                encoding="utf-8",
            )
    elif spec.copy_trace_summary and trace_summary is not None:
        (output_path / "trace_summary.json").write_text(
            json.dumps(trace_summary, indent=2),
            encoding="utf-8",
        )

    record = {
        "case_key": case_key,
        "source_case_dir": str(case_path),
        "output_case_dir": str(output_path),
        "metric_file": metric_path.name,
        "shift": asdict(spec),
        "trace_summary_source": trace_summary_source,
        "trace_summary_available": bool(trace_summary and trace_summary.get("available")),
        **metric_changes,
        **topology_changes,
    }
    (output_path / "shift_manifest.json").write_text(
        json.dumps(record, indent=2),
        encoding="utf-8",
    )
    return record


def materialize_shifted_dataset(
    *,
    source_root: str | Path,
    output_root: str | Path,
    spec: ShiftSpec,
    limit_cases: int | None = None,
    overwrite: bool = False,
) -> dict:
    """Materialize a derived case root in the same layout as the source root."""
    spec = spec.normalized()
    source_path = Path(source_root)
    output_path = Path(output_root)
    if output_path.exists():
        if not overwrite:
            raise FileExistsError(f"{output_path} already exists; pass overwrite=True")
        shutil.rmtree(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    case_dirs = discover_case_dirs(source_path)
    if limit_cases is not None:
        case_dirs = case_dirs[: max(0, int(limit_cases))]

    records = []
    for case_dir in case_dirs:
        relative = case_dir.relative_to(source_path)
        records.append(
            materialize_shifted_case(
                case_dir=case_dir,
                output_case_dir=output_path / relative,
                spec=spec,
            )
        )

    manifest = {
        "protocol": "controlled_distribution_shift_materialization",
        "source_root": str(source_path),
        "output_root": str(output_path),
        "shift": asdict(spec),
        "cases": len(records),
        "records": records,
    }
    if spec.shift_type in PROPAGATION_SHIFT_TYPES:
        manifest["propagation_audit"] = {
            "trace_summary_available_cases": int(
                sum(bool(record.get("trace_summary_available")) for record in records)
            ),
            "root_adjacent_trace_edge_cases": int(
                sum(
                    record.get("propagation_selection_basis") == "root_adjacent_trace_edge"
                    for record in records
                )
            ),
            "fallback_trace_service_cases": int(
                sum(
                    record.get("propagation_selection_basis")
                    == "trace_service_change_fallback"
                    for record in records
                )
            ),
            "no_propagation_service_cases": int(
                sum(not record.get("propagation_services") for record in records)
            ),
        }
    (output_path / "shift_dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return manifest


def _case_records_for_model(
    frame: pd.DataFrame,
    model,
    *,
    evaluation_split: str,
    heldout_group: str,
) -> list[dict]:
    records = []
    for case_key, case_rows in frame.groupby("case_key", sort=False):
        case_rows = case_rows.reset_index(drop=True)
        ranked_metrics = _score_case_metrics(case_rows, model)
        target_metric = str(case_rows.iloc[0]["target_metric"])
        target_service = str(case_rows.iloc[0]["root_service"])
        fault_type = str(case_rows.iloc[0]["fault_type"])
        case_eval = _evaluate_ranked_case(ranked_metrics, target_metric, target_service)
        row = {
            "evaluation_split": evaluation_split,
            "heldout_group": heldout_group,
            "case_key": str(case_key),
            "root_service": target_service,
            "fault_type": fault_type,
            "target_metric": target_metric,
            "top1_metric": ranked_metrics[0] if ranked_metrics else "",
        }
        for k in TOP_K_VALUES:
            row[f"metric_hit_at_{k}"] = int(case_eval["metric"][k])
            row[f"service_hit_at_{k}"] = int(case_eval["service"][k])
        records.append(row)
    return records


def _summarize_case_records(records: list[dict]) -> dict:
    if not records:
        return {
            "cases": 0,
            "metric_top1": 0.0,
            "metric_top3": 0.0,
            "metric_top5": 0.0,
            "metric_avg5": 0.0,
            "service_top1": 0.0,
            "service_top3": 0.0,
            "service_top5": 0.0,
            "service_avg5": 0.0,
            "per_fault": {},
        }
    frame = pd.DataFrame(records)
    cases = len(frame)
    per_fault = {}
    for fault, rows in frame.groupby("fault_type", sort=True):
        per_fault[str(fault)] = {
            "count": int(len(rows)),
            "top1": float(rows["metric_hit_at_1"].mean()),
            "top3": float(rows["metric_hit_at_3"].mean()),
        }
    return {
        "cases": int(cases),
        "metric_top1": float(frame["metric_hit_at_1"].mean()),
        "metric_top3": float(frame["metric_hit_at_3"].mean()),
        "metric_top5": float(frame["metric_hit_at_5"].mean()),
        "metric_avg5": float(sum(frame[f"metric_hit_at_{k}"].sum() for k in TOP_K_VALUES) / (len(TOP_K_VALUES) * cases)),
        "service_top1": float(frame["service_hit_at_1"].mean()),
        "service_top3": float(frame["service_hit_at_3"].mean()),
        "service_top5": float(frame["service_hit_at_5"].mean()),
        "service_avg5": float(sum(frame[f"service_hit_at_{k}"].sum() for k in TOP_K_VALUES) / (len(TOP_K_VALUES) * cases)),
        "per_fault": per_fault,
    }


def _paired_flip_summary(case_records: pd.DataFrame) -> dict:
    original = case_records[case_records["evaluation_split"] == "original"]
    shifted = case_records[case_records["evaluation_split"] == "shifted"]
    merged = original.merge(
        shifted,
        on="case_key",
        suffixes=("_original", "_shifted"),
    )
    if merged.empty:
        return {
            "paired_cases": 0,
            "correct_to_wrong_count": 0,
            "wrong_to_correct_count": 0,
            "top1_changed_count": 0,
            "correct_to_wrong_rate": 0.0,
            "wrong_to_correct_rate": 0.0,
            "top1_changed_rate": 0.0,
        }
    orig_hit = merged["metric_hit_at_1_original"].astype(int) == 1
    shifted_hit = merged["metric_hit_at_1_shifted"].astype(int) == 1
    top1_changed = merged["top1_metric_original"].astype(str) != merged["top1_metric_shifted"].astype(str)
    n = len(merged)
    return {
        "paired_cases": int(n),
        "correct_to_wrong_count": int((orig_hit & ~shifted_hit).sum()),
        "wrong_to_correct_count": int((~orig_hit & shifted_hit).sum()),
        "top1_changed_count": int(top1_changed.sum()),
        "correct_to_wrong_rate": float((orig_hit & ~shifted_hit).sum() / n),
        "wrong_to_correct_rate": float((~orig_hit & shifted_hit).sum() / n),
        "top1_changed_rate": float(top1_changed.sum() / n),
    }


def paired_shift_cross_validate(
    *,
    original_frame: pd.DataFrame,
    shifted_frame: pd.DataFrame,
    train_fn: Callable[[pd.DataFrame], dict],
    group_column: str = "root_service",
) -> tuple[dict, pd.DataFrame]:
    """Train on original folds and compare original-vs-shifted held-out cases."""
    if original_frame.empty:
        raise ValueError("original_frame is empty")
    if shifted_frame.empty:
        raise ValueError("shifted_frame is empty")
    if group_column not in original_frame.columns or group_column not in shifted_frame.columns:
        raise ValueError(f"{group_column=} must exist in both frames")

    original_groups = original_frame[group_column].astype(str)
    shifted_groups = shifted_frame[group_column].astype(str)
    records: list[dict] = []
    fold_records = []

    for group_value in original_groups.drop_duplicates().tolist():
        train_frame = original_frame[original_groups != group_value].reset_index(drop=True)
        original_test = original_frame[original_groups == group_value].reset_index(drop=True)
        shifted_test = shifted_frame[shifted_groups == group_value].reset_index(drop=True)
        if train_frame.empty or original_test.empty or shifted_test.empty:
            continue

        paired_case_keys = set(original_test["case_key"].astype(str)).intersection(
            set(shifted_test["case_key"].astype(str))
        )
        original_test = original_test[
            original_test["case_key"].astype(str).isin(paired_case_keys)
        ].reset_index(drop=True)
        shifted_test = shifted_test[
            shifted_test["case_key"].astype(str).isin(paired_case_keys)
        ].reset_index(drop=True)
        if original_test.empty or shifted_test.empty:
            continue

        model = train_fn(train_frame)["model"]
        before_count = len(records)
        records.extend(
            _case_records_for_model(
                original_test,
                model,
                evaluation_split="original",
                heldout_group=group_value,
            )
        )
        records.extend(
            _case_records_for_model(
                shifted_test,
                model,
                evaluation_split="shifted",
                heldout_group=group_value,
            )
        )
        fold_records.append(
            {
                "heldout_group": group_value,
                "train_rows": int(len(train_frame)),
                "original_test_cases": int(original_test["case_key"].nunique()),
                "shifted_test_cases": int(shifted_test["case_key"].nunique()),
                "record_count": int(len(records) - before_count),
            }
        )

    case_records = pd.DataFrame(records)
    if case_records.empty:
        raise ValueError("paired shift validation produced zero cases")

    original_summary = _summarize_case_records(
        case_records[case_records["evaluation_split"] == "original"].to_dict(orient="records")
    )
    shifted_summary = _summarize_case_records(
        case_records[case_records["evaluation_split"] == "shifted"].to_dict(orient="records")
    )
    deltas = {
        key: shifted_summary[key] - original_summary[key]
        for key in (
            "metric_top1",
            "metric_top3",
            "metric_top5",
            "metric_avg5",
            "service_top1",
            "service_top3",
            "service_top5",
            "service_avg5",
        )
    }
    summary = {
        "protocol": "paired_controlled_distribution_shift_cv",
        "group_column": group_column,
        "folds": fold_records,
        "original": original_summary,
        "shifted": shifted_summary,
        "delta_shifted_minus_original": deltas,
        "paired_flips": _paired_flip_summary(case_records),
    }
    return summary, case_records


def _load_or_build_frame(
    *,
    dataset_root: Path,
    dataset: str,
    output_path: Path,
    frame_kind: str,
    skip_export: bool,
) -> pd.DataFrame:
    if skip_export and output_path.exists():
        return pd.read_csv(output_path)
    if frame_kind == "exact":
        return export_exact_metric_training_dataset(
            dataset_root=dataset_root,
            output_path=output_path,
            dataset=dataset,
        )
    if frame_kind == "topology":
        frame, _ = build_topology_training_dataset(
            dataset_root=dataset_root,
            dataset=dataset,
            output_path=output_path,
        )
        return frame
    raise ValueError(f"unknown frame_kind={frame_kind!r}")


def _feature_columns_for(feature_set: str) -> tuple[str, ...]:
    if feature_set == "curated":
        return CURATED_RERANKER_FEATURE_COLUMNS
    if feature_set == "curated_plus_small_topology":
        return CURATED_RERANKER_FEATURE_COLUMNS + SMALL_TOPOLOGY_FEATURE_COLUMNS
    if feature_set == "curated_plus_static_topology":
        return CURATED_RERANKER_FEATURE_COLUMNS + STATIC_TOPOLOGY_FEATURE_COLUMNS
    if feature_set == "curated_plus_trace_flow":
        return CURATED_RERANKER_FEATURE_COLUMNS + TRACE_FLOW_FEATURE_COLUMNS
    if feature_set == "curated_plus_delay_edge":
        return CURATED_RERANKER_FEATURE_COLUMNS + DELAY_EDGE_FEATURE_COLUMNS
    if feature_set == "curated_plus_latency_topology":
        return CURATED_RERANKER_FEATURE_COLUMNS + LATENCY_TOPOLOGY_INTERACTION_FEATURE_COLUMNS
    if feature_set == "curated_plus_all_topology":
        return CURATED_RERANKER_FEATURE_COLUMNS + ALL_TOPOLOGY_FEATURE_COLUMNS
    raise ValueError(f"unknown feature_set={feature_set!r}")


def run_paired_shift_verification(
    *,
    original_root: str | Path,
    shifted_root: str | Path,
    dataset: str,
    output_path: str | Path,
    output_dir: str | Path | None = None,
    frame_kind: str = "exact",
    feature_set: str = "curated",
    group_column: str = "root_service",
    epochs: int = 40,
    seed: int = 7,
    skip_export: bool = False,
) -> dict:
    """Build feature frames and run paired original-vs-shifted validation."""
    output = Path(output_path)
    frame_dir = Path(output_dir) if output_dir is not None else output.parent
    frame_dir.mkdir(parents=True, exist_ok=True)
    original_frame_path = frame_dir / f"{dataset}_original_{frame_kind}_frame.csv"
    shifted_frame_path = frame_dir / f"{dataset}_shifted_{frame_kind}_frame.csv"

    original_frame = _load_or_build_frame(
        dataset_root=Path(original_root),
        dataset=dataset,
        output_path=original_frame_path,
        frame_kind=frame_kind,
        skip_export=skip_export,
    )
    shifted_frame = _load_or_build_frame(
        dataset_root=Path(shifted_root),
        dataset=dataset,
        output_path=shifted_frame_path,
        frame_kind=frame_kind,
        skip_export=skip_export,
    )
    feature_columns = _feature_columns_for(feature_set)
    config = PairwiseRankerConfig(feature_columns=feature_columns, epochs=epochs, seed=seed)
    summary, case_records = paired_shift_cross_validate(
        original_frame=original_frame,
        shifted_frame=shifted_frame,
        train_fn=lambda train_frame: train_pairwise_reranker(train_frame, config=config),
        group_column=group_column,
    )

    case_records_path = output.with_name(output.stem + "_case_records.csv")
    case_records.to_csv(case_records_path, index=False)
    summary.update(
        {
            "dataset": dataset,
            "original_root": str(original_root),
            "shifted_root": str(shifted_root),
            "frame_kind": frame_kind,
            "feature_set": feature_set,
            "feature_columns": list(feature_columns),
            "epochs": epochs,
            "seed": seed,
            "original_frame_path": str(original_frame_path),
            "shifted_frame_path": str(shifted_frame_path),
            "case_records_path": str(case_records_path),
        }
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _format_generation_summary(payload: dict) -> str:
    return "\n".join(
        [
            f"shift_type = {payload['shift']['shift_type']}",
            f"severity   = {payload['shift']['severity']}",
            f"cases      = {payload['cases']}",
            f"output     = {payload['output_root']}",
        ]
    )


def _format_verification_summary(payload: dict) -> str:
    return "\n".join(
        [
            f"protocol = {payload['protocol']}",
            f"original metric_top1 = {payload['original']['metric_top1']:.4f}",
            f"shifted  metric_top1 = {payload['shifted']['metric_top1']:.4f}",
            f"delta    metric_top1 = {payload['delta_shifted_minus_original']['metric_top1']:+.4f}",
            f"correct->wrong rate = {payload['paired_flips']['correct_to_wrong_rate']:.4f}",
            f"summary = {payload.get('summary_path', '')}",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="materialize a shifted case root")
    generate.add_argument("--source-root", type=Path, required=True)
    generate.add_argument("--output-root", type=Path, required=True)
    generate.add_argument("--shift-type", choices=SUPPORTED_SHIFT_TYPES, required=True)
    generate.add_argument("--severity", type=float, default=0.25)
    generate.add_argument("--seed", type=int, default=7)
    generate.add_argument("--limit-cases", type=int, default=None)
    generate.add_argument("--overwrite", action="store_true")
    generate.add_argument("--no-copy-trace-summary", action="store_true")

    verify = subparsers.add_parser("paired-cv", help="compare original-vs-shifted paired CV")
    verify.add_argument("--original-root", type=Path, required=True)
    verify.add_argument("--shifted-root", type=Path, required=True)
    verify.add_argument("--dataset", required=True)
    verify.add_argument("--output", type=Path, required=True)
    verify.add_argument("--output-dir", type=Path, default=None)
    verify.add_argument("--frame-kind", choices=("exact", "topology"), default="exact")
    verify.add_argument(
        "--feature-set",
        choices=PAIRED_CV_FEATURE_SETS,
        default="curated",
    )
    verify.add_argument("--group-column", default="root_service")
    verify.add_argument("--epochs", type=int, default=40)
    verify.add_argument("--seed", type=int, default=7)
    verify.add_argument("--skip-export", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "generate":
        payload = materialize_shifted_dataset(
            source_root=args.source_root,
            output_root=args.output_root,
            spec=ShiftSpec(
                shift_type=args.shift_type,
                severity=args.severity,
                seed=args.seed,
                copy_trace_summary=not args.no_copy_trace_summary,
            ),
            limit_cases=args.limit_cases,
            overwrite=args.overwrite,
        )
        print(_format_generation_summary(payload))
        return 0

    payload = run_paired_shift_verification(
        original_root=args.original_root,
        shifted_root=args.shifted_root,
        dataset=args.dataset,
        output_path=args.output,
        output_dir=args.output_dir,
        frame_kind=args.frame_kind,
        feature_set=args.feature_set,
        group_column=args.group_column,
        epochs=args.epochs,
        seed=args.seed,
        skip_export=args.skip_export,
    )
    payload["summary_path"] = str(args.output)
    print(_format_verification_summary(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
