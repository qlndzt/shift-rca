"""Incident-level trace summaries for AIOps2021 and RCAEval multi-source cases."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

DEFAULT_TRACE_SOURCE_ROOT = os.environ.get(
    "AIOPS2021_TRACE_ROOT",
    "data/external/aiops2021",
)
DEFAULT_GRAPH_PATH = os.environ.get(
    "SHIFT_RCA_TRACE_GRAPH_PATH",
    "data/aiops2021-incidents/service_relationship_graph.json",
)
DEFAULT_TRACE_SUMMARY_NAME = "trace_summary.json"
DEFAULT_TRACE_CHUNKSIZE = 250_000
DEFAULT_TOP_TRACE_SERVICES = 8
DEFAULT_TOP_TRACE_EDGES = 8
DEFAULT_TOP_TRACE_DESTINATIONS = 6
DEFAULT_TOP_TRACE_FLOW_SERVICES = 8
TRACE_COLUMNS = ["timestamp", "cmdb_id", "parent_id", "span_id", "trace_id", "duration"]


def _safe_rate(count: float, duration_minutes: float) -> float | None:
    """Convert counts to per-minute rates."""
    if duration_minutes <= 0:
        return None
    return float(count) / float(duration_minutes)


def _normalize_trace_timestamps(trace_chunk: pd.DataFrame) -> pd.DataFrame:
    """Normalize mixed second/ms trace timestamps into milliseconds."""
    chunk = trace_chunk.copy()
    chunk["timestamp"] = pd.to_numeric(chunk["timestamp"], errors="coerce")
    second_mask = chunk["timestamp"].notna() & (chunk["timestamp"] < 100_000_000_000)
    if second_mask.any():
        chunk.loc[second_mask, "timestamp"] = chunk.loc[second_mask, "timestamp"] * 1000
    chunk["duration"] = pd.to_numeric(chunk["duration"], errors="coerce")
    return chunk


def _pick_first_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Return the first available column from a list of candidates."""
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    return None


def _normalize_inject_time_unit(inject_time: int | float, reference_time: float | int | None) -> float:
    """Scale inject_time to the same order of magnitude as trace timestamps."""
    if inject_time in (None, 0) or reference_time in (None, 0) or pd.isna(reference_time):
        return float(inject_time or 0)

    inject_value = abs(float(inject_time))
    ref_value = abs(float(reference_time))
    if inject_value == 0 or ref_value == 0:
        return float(inject_time)

    ratio = ref_value / inject_value
    if ratio >= 1e5:
        return float(inject_time) * 1_000_000.0
    if ratio >= 1e2:
        return float(inject_time) * 1_000.0
    if ratio <= 1e-5:
        return float(inject_time) / 1_000_000.0
    if ratio <= 1e-2:
        return float(inject_time) / 1_000.0
    return float(inject_time)


def _normalize_service_name(raw_service: object, metric_services: set[str] | None = None) -> str | None:
    """Align raw trace service names with metric service names when possible."""
    if raw_service is None or pd.isna(raw_service):
        return None

    service = str(raw_service).strip()
    if not service:
        return None
    if not metric_services:
        return service
    if service in metric_services:
        return service

    if service.endswith("service"):
        stripped = service[: -len("service")]
        if stripped in metric_services:
            return stripped

    without_db = service.replace("-db", "")
    if without_db in metric_services:
        return without_db
    if f"{service}-db" in metric_services:
        return f"{service}-db"

    return service


def _normalize_identifier(raw_value: object) -> str | None:
    """Normalize trace/span identifiers while preserving nulls."""
    if raw_value is None or pd.isna(raw_value):
        return None
    text = str(raw_value).strip()
    if not text:
        return None
    if text.endswith(".0"):
        integer_part = text[:-2]
        if integer_part and integer_part.replace("-", "", 1).isdigit():
            return integer_part
    return text


def _normalize_rcaeval_trace_dataframe(
    trace_df: pd.DataFrame,
    metric_services: set[str] | None = None,
) -> pd.DataFrame:
    """Normalize RCAEval raw traces into the generic trace-summary schema."""
    service_col = _pick_first_column(trace_df, ["serviceName", "cmdb_id", "service"])
    trace_id_col = _pick_first_column(trace_df, ["traceID", "traceId", "trace_id"])
    span_id_col = _pick_first_column(trace_df, ["spanID", "spanId", "span_id"])
    parent_id_col = _pick_first_column(trace_df, ["parentSpanID", "parentSpanId", "parent_id"])
    start_col = _pick_first_column(trace_df, ["startTime", "timestamp", "start_time"])
    start_ms_col = _pick_first_column(trace_df, ["startTimeMillis"])
    duration_col = _pick_first_column(trace_df, ["duration"])

    required = [service_col, trace_id_col, span_id_col, start_col, duration_col]
    if any(column is None for column in required):
        missing = [
            name
            for name, column in [
                ("service", service_col),
                ("trace_id", trace_id_col),
                ("span_id", span_id_col),
                ("start_time", start_col),
                ("duration", duration_col),
            ]
            if column is None
        ]
        raise ValueError(f"Unsupported RCAEval trace schema, missing columns: {', '.join(missing)}")

    normalized = pd.DataFrame(
        {
            "cmdb_id": trace_df[service_col].map(
                lambda value: _normalize_service_name(value, metric_services)
            ),
            "trace_id": trace_df[trace_id_col].map(_normalize_identifier),
            "span_id": trace_df[span_id_col].map(_normalize_identifier),
            "parent_id": (
                trace_df[parent_id_col].map(_normalize_identifier)
                if parent_id_col is not None
                else pd.Series([None] * len(trace_df))
            ),
            "timestamp": pd.to_numeric(trace_df[start_col], errors="coerce"),
            "duration": pd.to_numeric(trace_df[duration_col], errors="coerce"),
        }
    )

    normalized = normalized.dropna(subset=["cmdb_id", "trace_id", "span_id", "timestamp", "duration"])
    if normalized.empty:
        return normalized

    raw_duration = normalized["duration"].copy()
    normalized["timestamp"] = normalized["timestamp"] + raw_duration

    duration_scale_to_ms = 1.0
    if start_ms_col is not None:
        start_ms = pd.to_numeric(trace_df[start_ms_col], errors="coerce")
        ratio = (normalized["timestamp"] - raw_duration).median() / start_ms.median()
        if pd.notna(ratio) and float(ratio) > 100:
            duration_scale_to_ms = 1000.0

    duration_median = raw_duration.median()
    if duration_scale_to_ms == 1000.0 or (pd.notna(duration_median) and float(duration_median) > 1000.0):
        normalized["duration"] = raw_duration / 1000.0
    else:
        normalized["duration"] = raw_duration
    normalized["trace_id"] = normalized["trace_id"].astype(str)
    normalized["span_id"] = normalized["span_id"].astype(str)
    normalized["parent_id"] = normalized["parent_id"].astype("string")
    normalized["cmdb_id"] = normalized["cmdb_id"].astype(str)
    return normalized.reset_index(drop=True)


def _load_metadata(case_dir: str | Path | None = None, metadata: dict | None = None) -> dict:
    """Load metadata from a case directory or pass through a provided mapping."""
    if metadata is not None:
        return dict(metadata)
    if case_dir is None:
        raise ValueError("Either case_dir or metadata must be provided")
    metadata_path = Path(case_dir) / "metadata.json"
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def _load_trace_graph(graph_path: str | Path = DEFAULT_GRAPH_PATH) -> dict:
    """Load the global service relationship graph."""
    path = Path(graph_path)
    if not path.exists():
        raise FileNotFoundError(f"Trace relationship graph not found at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_ratio(anomal_value: float, normal_value: float) -> float | None:
    """Compute a stable ratio for RCA summaries."""
    if normal_value in (None, 0):
        if anomal_value in (None, 0):
            return 1.0
        return None
    return float(anomal_value) / float(normal_value)


def _ratio_deviation(value: float | None) -> float:
    """Measure how strongly a ratio deviates from 1.0."""
    if value in (None, 0):
        return 0.0
    value = float(value)
    if value >= 1.0:
        return value - 1.0
    return (1.0 / value) - 1.0


def _phase_from_timestamp(timestamp_ms: int, inject_ms: int, anomaly_end_ms: int) -> str | None:
    """Map a timestamp to normal/anomaly/post."""
    if timestamp_ms < inject_ms:
        return "normal"
    if inject_ms <= timestamp_ms <= anomaly_end_ms:
        return "anomaly"
    return "post"


def _build_service_phase_stats(
    trace_df: pd.DataFrame,
    inject_ms: int,
    anomaly_end_ms: int,
    normal_window_minutes: float,
    anomaly_window_minutes: float,
) -> pd.DataFrame:
    """Aggregate per-service trace statistics split by phase."""
    rows = []
    for service, group in trace_df.groupby("cmdb_id", sort=True):
        normal = group[group["timestamp"] < inject_ms]
        anomaly = group[(group["timestamp"] >= inject_ms) & (group["timestamp"] <= anomaly_end_ms)]
        if anomaly.empty:
            continue
        rows.append(
            {
                "service": service,
                "normal_span_count": int(len(normal)),
                "anomaly_span_count": int(len(anomaly)),
                "normal_trace_count": int(normal["trace_id"].nunique()),
                "anomaly_trace_count": int(anomaly["trace_id"].nunique()),
                "normal_avg_duration_ms": None if normal.empty else float(normal["duration"].mean()),
                "anomaly_avg_duration_ms": float(anomaly["duration"].mean()),
                "normal_p95_duration_ms": None if normal.empty else float(normal["duration"].quantile(0.95)),
                "anomaly_p95_duration_ms": float(anomaly["duration"].quantile(0.95)),
                "first_anomaly_ms": int(anomaly["timestamp"].min()),
            }
        )

    if not rows:
        return pd.DataFrame()

    summary = pd.DataFrame(rows)
    summary["normal_span_rate_per_min"] = summary.apply(
        lambda row: _safe_rate(row["normal_span_count"], normal_window_minutes),
        axis=1,
    )
    summary["anomaly_span_rate_per_min"] = summary.apply(
        lambda row: _safe_rate(row["anomaly_span_count"], anomaly_window_minutes),
        axis=1,
    )
    summary["normal_trace_rate_per_min"] = summary.apply(
        lambda row: _safe_rate(row["normal_trace_count"], normal_window_minutes),
        axis=1,
    )
    summary["anomaly_trace_rate_per_min"] = summary.apply(
        lambda row: _safe_rate(row["anomaly_trace_count"], anomaly_window_minutes),
        axis=1,
    )
    summary["span_rate_ratio"] = summary.apply(
        lambda row: _safe_ratio(row["anomaly_span_rate_per_min"], row["normal_span_rate_per_min"]),
        axis=1,
    )
    summary["trace_rate_ratio"] = summary.apply(
        lambda row: _safe_ratio(row["anomaly_trace_rate_per_min"], row["normal_trace_rate_per_min"]),
        axis=1,
    )
    summary["p95_duration_ratio"] = summary.apply(
        lambda row: _safe_ratio(row["anomaly_p95_duration_ms"], row["normal_p95_duration_ms"]),
        axis=1,
    )
    summary["severity_score"] = summary.apply(
        lambda row: max(
            _ratio_deviation(row["span_rate_ratio"]),
            _ratio_deviation(row["trace_rate_ratio"]),
            _ratio_deviation(row["p95_duration_ratio"]),
        ),
        axis=1,
    )
    return summary.sort_values(
        ["severity_score", "p95_duration_ratio", "anomaly_p95_duration_ms"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def _build_edge_phase_stats(
    trace_df: pd.DataFrame,
    inject_ms: int,
    anomaly_end_ms: int,
    normal_window_minutes: float,
    anomaly_window_minutes: float,
) -> pd.DataFrame:
    """Aggregate directed edge statistics from parent-child service relationships."""
    edge_rows = []
    for trace_id, group in trace_df.groupby("trace_id", sort=False):
        span_to_service = dict(zip(group["span_id"], group["cmdb_id"]))
        for row in group.itertuples(index=False):
            parent_service = span_to_service.get(row.parent_id)
            if not parent_service or parent_service == row.cmdb_id:
                continue
            phase = _phase_from_timestamp(int(row.timestamp), inject_ms, anomaly_end_ms)
            if phase is None:
                continue
            edge_rows.append(
                {
                    "src": parent_service,
                    "dst": row.cmdb_id,
                    "trace_id": trace_id,
                    "phase": phase,
                    "duration": None if pd.isna(row.duration) else float(row.duration),
                    "timestamp": int(row.timestamp),
                }
            )

    if not edge_rows:
        return pd.DataFrame()

    edge_df = pd.DataFrame(edge_rows)
    rows = []
    for (src, dst), group in edge_df.groupby(["src", "dst"], sort=True):
        normal = group[group["phase"] == "normal"]
        anomaly = group[group["phase"] == "anomaly"]
        if anomaly.empty:
            continue
        rows.append(
            {
                "src": src,
                "dst": dst,
                "normal_call_count": int(len(normal)),
                "anomaly_call_count": int(len(anomaly)),
                "normal_trace_count": int(normal["trace_id"].nunique()),
                "anomaly_trace_count": int(anomaly["trace_id"].nunique()),
                "normal_avg_duration_ms": None if normal.empty else float(normal["duration"].mean()),
                "anomaly_avg_duration_ms": float(anomaly["duration"].mean()),
                "normal_p95_duration_ms": None if normal.empty else float(normal["duration"].quantile(0.95)),
                "anomaly_p95_duration_ms": float(anomaly["duration"].quantile(0.95)),
                "first_anomaly_ms": int(anomaly["timestamp"].min()),
            }
        )

    if not rows:
        return pd.DataFrame()

    summary = pd.DataFrame(rows)
    summary["normal_call_rate_per_min"] = summary.apply(
        lambda row: _safe_rate(row["normal_call_count"], normal_window_minutes),
        axis=1,
    )
    summary["anomaly_call_rate_per_min"] = summary.apply(
        lambda row: _safe_rate(row["anomaly_call_count"], anomaly_window_minutes),
        axis=1,
    )
    summary["normal_trace_rate_per_min"] = summary.apply(
        lambda row: _safe_rate(row["normal_trace_count"], normal_window_minutes),
        axis=1,
    )
    summary["anomaly_trace_rate_per_min"] = summary.apply(
        lambda row: _safe_rate(row["anomaly_trace_count"], anomaly_window_minutes),
        axis=1,
    )
    summary["call_rate_ratio"] = summary.apply(
        lambda row: _safe_ratio(row["anomaly_call_rate_per_min"], row["normal_call_rate_per_min"]),
        axis=1,
    )
    summary["trace_rate_ratio"] = summary.apply(
        lambda row: _safe_ratio(row["anomaly_trace_rate_per_min"], row["normal_trace_rate_per_min"]),
        axis=1,
    )
    summary["p95_duration_ratio"] = summary.apply(
        lambda row: _safe_ratio(row["anomaly_p95_duration_ms"], row["normal_p95_duration_ms"]),
        axis=1,
    )
    summary["severity_score"] = summary.apply(
        lambda row: max(
            _ratio_deviation(row["call_rate_ratio"]),
            _ratio_deviation(row["trace_rate_ratio"]),
            _ratio_deviation(row["p95_duration_ratio"]),
        ),
        axis=1,
    )
    return summary.sort_values(
        ["severity_score", "p95_duration_ratio", "anomaly_p95_duration_ms"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def _round_optional(value: float | None) -> float | None:
    """Round float values while preserving nulls."""
    if value is None or pd.isna(value):
        return None
    return round(float(value), 3)


def _top_service_records(service_stats: pd.DataFrame, top_k: int) -> list[dict]:
    """Convert service summary rows to JSON-safe records."""
    records = []
    for row in service_stats.head(top_k).itertuples(index=False):
        records.append(
            {
                "service": row.service,
                "normal_span_count": int(row.normal_span_count),
                "anomaly_span_count": int(row.anomaly_span_count),
                "normal_trace_count": int(row.normal_trace_count),
                "anomaly_trace_count": int(row.anomaly_trace_count),
                "normal_avg_duration_ms": _round_optional(row.normal_avg_duration_ms),
                "anomaly_avg_duration_ms": _round_optional(row.anomaly_avg_duration_ms),
                "normal_p95_duration_ms": _round_optional(row.normal_p95_duration_ms),
                "anomaly_p95_duration_ms": _round_optional(row.anomaly_p95_duration_ms),
                "normal_span_rate_per_min": _round_optional(row.normal_span_rate_per_min),
                "anomaly_span_rate_per_min": _round_optional(row.anomaly_span_rate_per_min),
                "normal_trace_rate_per_min": _round_optional(row.normal_trace_rate_per_min),
                "anomaly_trace_rate_per_min": _round_optional(row.anomaly_trace_rate_per_min),
                "span_rate_ratio": _round_optional(row.span_rate_ratio),
                "trace_rate_ratio": _round_optional(row.trace_rate_ratio),
                "p95_duration_ratio": _round_optional(row.p95_duration_ratio),
                "severity_score": _round_optional(row.severity_score),
                "first_anomaly_ms": int(row.first_anomaly_ms),
            }
        )
    return records


def _top_edge_records(edge_stats: pd.DataFrame, top_k: int) -> list[dict]:
    """Convert edge summary rows to JSON-safe records."""
    records = []
    for row in edge_stats.head(top_k).itertuples(index=False):
        records.append(
            {
                "src": row.src,
                "dst": row.dst,
                "edge": f"{row.src}->{row.dst}",
                "normal_call_count": int(row.normal_call_count),
                "anomaly_call_count": int(row.anomaly_call_count),
                "normal_trace_count": int(row.normal_trace_count),
                "anomaly_trace_count": int(row.anomaly_trace_count),
                "normal_avg_duration_ms": _round_optional(row.normal_avg_duration_ms),
                "anomaly_avg_duration_ms": _round_optional(row.anomaly_avg_duration_ms),
                "normal_p95_duration_ms": _round_optional(row.normal_p95_duration_ms),
                "anomaly_p95_duration_ms": _round_optional(row.anomaly_p95_duration_ms),
                "normal_call_rate_per_min": _round_optional(row.normal_call_rate_per_min),
                "anomaly_call_rate_per_min": _round_optional(row.anomaly_call_rate_per_min),
                "normal_trace_rate_per_min": _round_optional(row.normal_trace_rate_per_min),
                "anomaly_trace_rate_per_min": _round_optional(row.anomaly_trace_rate_per_min),
                "call_rate_ratio": _round_optional(row.call_rate_ratio),
                "trace_rate_ratio": _round_optional(row.trace_rate_ratio),
                "p95_duration_ratio": _round_optional(row.p95_duration_ratio),
                "severity_score": _round_optional(row.severity_score),
                "first_anomaly_ms": int(row.first_anomaly_ms),
            }
        )
    return records


def _top_destination_hotspots(edge_stats: pd.DataFrame, top_k: int) -> list[dict]:
    """Aggregate incoming anomalous edges by destination service."""
    if edge_stats.empty:
        return []

    records = []
    for dst, group in edge_stats.groupby("dst", sort=True):
        p95_ratios = [float(value) for value in group["p95_duration_ratio"].dropna().tolist()]
        call_ratios = [float(value) for value in group["call_rate_ratio"].dropna().tolist()]
        severity_scores = [float(value) for value in group["severity_score"].dropna().tolist()]
        parent_services = sorted(set(group["src"].astype(str)))
        records.append(
            {
                "service": dst,
                "parent_services": parent_services,
                "incoming_edge_count": int(len(group)),
                "max_incoming_p95_ratio": _round_optional(max(p95_ratios)) if p95_ratios else None,
                "mean_incoming_p95_ratio": _round_optional(sum(p95_ratios) / len(p95_ratios))
                if p95_ratios
                else None,
                "max_incoming_call_rate_ratio": _round_optional(max(call_ratios)) if call_ratios else None,
                "min_incoming_call_rate_ratio": _round_optional(min(call_ratios)) if call_ratios else None,
                "hotspot_score": _round_optional(max(severity_scores)) if severity_scores else None,
                "first_anomaly_ms": int(group["first_anomaly_ms"].min()),
            }
        )

    def _sort_key(record):
        return (
            -(record["hotspot_score"] or 0.0),
            -record["incoming_edge_count"],
            -(record["max_incoming_p95_ratio"] or 0.0),
        )

    return sorted(records, key=_sort_key)[:top_k]


def _top_service_flow_records(
    service_stats: pd.DataFrame,
    edge_stats: pd.DataFrame,
    top_k: int,
) -> list[dict]:
    """Summarize whether a service looks like a sink, source, or bridge in the trace graph."""
    service_lookup = {}
    if not service_stats.empty:
        service_lookup = service_stats.set_index("service").to_dict("index")

    all_services = set(service_lookup)
    if not edge_stats.empty:
        all_services.update(edge_stats["src"].dropna().astype(str).tolist())
        all_services.update(edge_stats["dst"].dropna().astype(str).tolist())

    records = []
    for service in sorted(all_services):
        incoming = edge_stats[edge_stats["dst"] == service] if not edge_stats.empty else pd.DataFrame()
        outgoing = edge_stats[edge_stats["src"] == service] if not edge_stats.empty else pd.DataFrame()
        local = service_lookup.get(service, {})

        incoming_edge_score = (
            float(incoming["severity_score"].max())
            if not incoming.empty and incoming["severity_score"].notna().any()
            else 0.0
        )
        outgoing_edge_score = (
            float(outgoing["severity_score"].max())
            if not outgoing.empty and outgoing["severity_score"].notna().any()
            else 0.0
        )
        local_service_score = float(local.get("severity_score") or 0.0)
        sink_score = incoming_edge_score + local_service_score
        bridge_score = incoming_edge_score + outgoing_edge_score + local_service_score

        incoming_min_call_ratio = (
            float(incoming["call_rate_ratio"].min())
            if not incoming.empty and incoming["call_rate_ratio"].notna().any()
            else None
        )
        incoming_max_p95_ratio = (
            float(incoming["p95_duration_ratio"].max())
            if not incoming.empty and incoming["p95_duration_ratio"].notna().any()
            else None
        )
        outgoing_min_call_ratio = (
            float(outgoing["call_rate_ratio"].min())
            if not outgoing.empty and outgoing["call_rate_ratio"].notna().any()
            else None
        )
        outgoing_max_p95_ratio = (
            float(outgoing["p95_duration_ratio"].max())
            if not outgoing.empty and outgoing["p95_duration_ratio"].notna().any()
            else None
        )

        has_incoming = incoming_edge_score > 0
        has_outgoing = outgoing_edge_score > 0
        if has_incoming and has_outgoing:
            role_hint = "bridge"
        elif has_incoming:
            role_hint = "sink"
        elif has_outgoing:
            role_hint = "source"
        else:
            role_hint = "local"

        records.append(
            {
                "service": service,
                "role_hint": role_hint,
                "parent_services": sorted(set(incoming["src"].astype(str))) if not incoming.empty else [],
                "child_services": sorted(set(outgoing["dst"].astype(str))) if not outgoing.empty else [],
                "incoming_edge_count": int(len(incoming)),
                "outgoing_edge_count": int(len(outgoing)),
                "incoming_edge_score": _round_optional(incoming_edge_score),
                "outgoing_edge_score": _round_optional(outgoing_edge_score),
                "local_service_score": _round_optional(local_service_score),
                "sink_score": _round_optional(sink_score),
                "bridge_score": _round_optional(bridge_score),
                "incoming_min_call_rate_ratio": _round_optional(incoming_min_call_ratio),
                "incoming_max_p95_ratio": _round_optional(incoming_max_p95_ratio),
                "outgoing_min_call_rate_ratio": _round_optional(outgoing_min_call_ratio),
                "outgoing_max_p95_ratio": _round_optional(outgoing_max_p95_ratio),
                "first_incoming_anomaly_ms": (
                    int(incoming["first_anomaly_ms"].min())
                    if not incoming.empty and incoming["first_anomaly_ms"].notna().any()
                    else None
                ),
                "first_outgoing_anomaly_ms": (
                    int(outgoing["first_anomaly_ms"].min())
                    if not outgoing.empty and outgoing["first_anomaly_ms"].notna().any()
                    else None
                ),
            }
        )

    records.sort(
        key=lambda record: (
            -(record["bridge_score"] or 0.0),
            -(record["sink_score"] or 0.0),
            record["service"],
        )
    )
    return records[:top_k]


def _load_cached_trace_summary(case_dir: str | Path | None) -> dict | None:
    """Load a cached per-case trace summary if present."""
    if case_dir is None:
        return None
    summary_path = Path(case_dir) / DEFAULT_TRACE_SUMMARY_NAME
    if not summary_path.exists():
        return None
    return json.loads(summary_path.read_text(encoding="utf-8"))


def build_aiops2021_incident_trace_summary(
    case_dir: str | Path | None = None,
    metadata: dict | None = None,
    source_root: str | Path = DEFAULT_TRACE_SOURCE_ROOT,
    graph_path: str | Path = DEFAULT_GRAPH_PATH,
    output_path: str | Path | None = None,
    chunksize: int = DEFAULT_TRACE_CHUNKSIZE,
    top_k_services: int = DEFAULT_TOP_TRACE_SERVICES,
    top_k_edges: int = DEFAULT_TOP_TRACE_EDGES,
    top_k_destinations: int = DEFAULT_TOP_TRACE_DESTINATIONS,
    top_k_flow_services: int = DEFAULT_TOP_TRACE_FLOW_SERVICES,
) -> dict:
    """Build one incident-level trace summary for prompt consumption."""
    case_metadata = _load_metadata(case_dir=case_dir, metadata=metadata)
    graph = _load_trace_graph(graph_path)
    service_filter = {node["service"] for node in graph.get("nodes", [])}

    day = str(case_metadata["day"])
    inject_ms = int(case_metadata["inject_time"]) * 1000
    anomaly_end_ms = int(case_metadata["anomaly_end_time"]) * 1000
    window_start_ms = int(case_metadata["window_start_time"]) * 1000
    window_end_ms = int(case_metadata["window_end_time"]) * 1000

    trace_path = Path(source_root) / day / "trace" / f"trace_{day}.csv"
    if not trace_path.exists():
        raise FileNotFoundError(f"Trace file not found for day {day}: {trace_path}")

    trace_ids: set[str] = set()
    filtered_span_rows = 0
    for chunk in pd.read_csv(
        trace_path,
        usecols=TRACE_COLUMNS,
        chunksize=chunksize,
        dtype={
            "timestamp": "float64",
            "cmdb_id": "string",
            "parent_id": "string",
            "span_id": "string",
            "trace_id": "string",
            "duration": "float64",
        },
    ):
        chunk = _normalize_trace_timestamps(chunk)
        chunk = chunk.dropna(subset=["trace_id", "span_id", "cmdb_id", "timestamp"])
        chunk = chunk[
            (chunk["timestamp"] >= window_start_ms)
            & (chunk["timestamp"] <= window_end_ms)
            & (chunk["cmdb_id"].isin(service_filter))
        ]
        if chunk.empty:
            continue
        trace_ids.update(str(value) for value in chunk["trace_id"].unique())
        filtered_span_rows += int(len(chunk))

    if not trace_ids:
        summary = {
            "available": False,
            "reason": "No trace spans found for this incident window among services covered by the trace graph.",
            "day": day,
            "trace_path": str(trace_path),
            "window_start_ms": window_start_ms,
            "inject_time_ms": inject_ms,
            "anomaly_end_time_ms": anomaly_end_ms,
            "window_end_ms": window_end_ms,
            "covered_trace_services": sorted(service_filter),
        }
        if output_path:
            Path(output_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    kept_chunks = []
    for chunk in pd.read_csv(
        trace_path,
        usecols=TRACE_COLUMNS,
        chunksize=chunksize,
        dtype={
            "timestamp": "float64",
            "cmdb_id": "string",
            "parent_id": "string",
            "span_id": "string",
            "trace_id": "string",
            "duration": "float64",
        },
    ):
        chunk = _normalize_trace_timestamps(chunk)
        chunk = chunk.dropna(subset=["trace_id", "span_id", "cmdb_id", "timestamp"])
        chunk = chunk[chunk["trace_id"].isin(trace_ids) & chunk["cmdb_id"].isin(service_filter)]
        if not chunk.empty:
            kept_chunks.append(chunk)

    if not kept_chunks:
        summary = {
            "available": False,
            "reason": "Trace ids were found in the incident window, but no retained service spans remained after filtering.",
            "day": day,
            "trace_path": str(trace_path),
            "window_start_ms": window_start_ms,
            "inject_time_ms": inject_ms,
            "anomaly_end_time_ms": anomaly_end_ms,
            "window_end_ms": window_end_ms,
            "covered_trace_services": sorted(service_filter),
        }
        if output_path:
            Path(output_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    trace_df = pd.concat(kept_chunks, ignore_index=True)
    trace_df["trace_id"] = trace_df["trace_id"].astype(str)
    trace_df["span_id"] = trace_df["span_id"].astype(str)
    trace_df["parent_id"] = trace_df["parent_id"].astype("string")
    trace_df["cmdb_id"] = trace_df["cmdb_id"].astype(str)

    metric_period_sec = int(case_metadata.get("metric_period_sec", 60))
    normal_window_minutes = max((inject_ms - window_start_ms) / 60000.0, metric_period_sec / 60.0)
    anomaly_window_minutes = max(
        ((anomaly_end_ms - inject_ms) / 60000.0) + (metric_period_sec / 60.0),
        metric_period_sec / 60.0,
    )

    service_stats = _build_service_phase_stats(
        trace_df,
        inject_ms=inject_ms,
        anomaly_end_ms=anomaly_end_ms,
        normal_window_minutes=normal_window_minutes,
        anomaly_window_minutes=anomaly_window_minutes,
    )
    edge_stats = _build_edge_phase_stats(
        trace_df,
        inject_ms=inject_ms,
        anomaly_end_ms=anomaly_end_ms,
        normal_window_minutes=normal_window_minutes,
        anomaly_window_minutes=anomaly_window_minutes,
    )

    services_in_window = sorted(set(trace_df["cmdb_id"].dropna().astype(str)))
    top_services = _top_service_records(service_stats, top_k=top_k_services)
    top_edges = _top_edge_records(edge_stats, top_k=top_k_edges)
    top_destinations = _top_destination_hotspots(edge_stats, top_k=top_k_destinations)
    top_flow_services = _top_service_flow_records(
        service_stats=service_stats,
        edge_stats=edge_stats,
        top_k=top_k_flow_services,
    )

    summary = {
        "available": True,
        "day": day,
        "trace_path": str(trace_path),
        "covered_trace_services": sorted(service_filter),
        "services_in_window": services_in_window,
        "window_start_ms": window_start_ms,
        "inject_time_ms": inject_ms,
        "anomaly_end_time_ms": anomaly_end_ms,
        "window_end_ms": window_end_ms,
        "normal_window_minutes": round(normal_window_minutes, 3),
        "anomaly_window_minutes": round(anomaly_window_minutes, 3),
        "selected_trace_count": int(len(trace_ids)),
        "selected_span_count": int(len(trace_df)),
        "window_filtered_span_count": int(filtered_span_rows),
        "top_service_changes": top_services,
        "top_edge_changes": top_edges,
        "top_destination_hotspots": top_destinations,
        "top_service_flow_roles": top_flow_services,
    }
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def get_aiops2021_trace_summary(
    case_dir: str | Path | None = None,
    metadata: dict | None = None,
    source_root: str | Path = DEFAULT_TRACE_SOURCE_ROOT,
    graph_path: str | Path = DEFAULT_GRAPH_PATH,
    use_cache: bool = True,
    write_cache: bool = True,
    chunksize: int = DEFAULT_TRACE_CHUNKSIZE,
    top_k_services: int = DEFAULT_TOP_TRACE_SERVICES,
    top_k_edges: int = DEFAULT_TOP_TRACE_EDGES,
    top_k_destinations: int = DEFAULT_TOP_TRACE_DESTINATIONS,
    top_k_flow_services: int = DEFAULT_TOP_TRACE_FLOW_SERVICES,
) -> tuple[dict | None, str | None]:
    """Load or build an incident-level trace summary."""
    if use_cache:
        cached = _load_cached_trace_summary(case_dir)
        if cached is not None:
            return cached, "cached_case_file"

    output_path = None
    if write_cache and case_dir is not None:
        output_path = Path(case_dir) / DEFAULT_TRACE_SUMMARY_NAME

    summary = build_aiops2021_incident_trace_summary(
        case_dir=case_dir,
        metadata=metadata,
        source_root=source_root,
        graph_path=graph_path,
        output_path=output_path,
        chunksize=chunksize,
        top_k_services=top_k_services,
        top_k_edges=top_k_edges,
        top_k_destinations=top_k_destinations,
        top_k_flow_services=top_k_flow_services,
    )
    return summary, "built_on_the_fly"


def build_rcaeval_case_trace_summary(
    case_dir: str | Path,
    inject_time: int,
    metric_services: set[str] | None = None,
    normal_window_minutes: float | None = None,
    anomaly_window_minutes: float | None = None,
    output_path: str | Path | None = None,
    top_k_services: int = DEFAULT_TOP_TRACE_SERVICES,
    top_k_edges: int = DEFAULT_TOP_TRACE_EDGES,
    top_k_destinations: int = DEFAULT_TOP_TRACE_DESTINATIONS,
    top_k_flow_services: int = DEFAULT_TOP_TRACE_FLOW_SERVICES,
) -> dict:
    """Build one RCAEval case-level trace summary from raw `traces.csv`."""
    case_path = Path(case_dir)
    trace_path = case_path / "traces.csv"
    if not trace_path.exists():
        summary = {
            "available": False,
            "reason": "No traces.csv file found for this RCAEval case.",
            "trace_path": str(trace_path),
        }
        if output_path:
            Path(output_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    trace_df = pd.read_csv(trace_path)
    trace_df = _normalize_rcaeval_trace_dataframe(trace_df, metric_services=metric_services)
    if trace_df.empty:
        summary = {
            "available": False,
            "reason": "Trace file was present but no usable spans remained after normalization.",
            "trace_path": str(trace_path),
        }
        if output_path:
            Path(output_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    reference_time = float(trace_df["timestamp"].median())
    inject_trace_time = _normalize_inject_time_unit(inject_time, reference_time)
    unit_scale = inject_trace_time / float(inject_time) if inject_time else 1.0

    if not normal_window_minutes or normal_window_minutes <= 0:
        normal_window_minutes = 20.0
    if not anomaly_window_minutes or anomaly_window_minutes <= 0:
        anomaly_window_minutes = 20.0

    window_start = inject_trace_time - (normal_window_minutes * 60.0 * unit_scale)
    anomaly_end = inject_trace_time + (anomaly_window_minutes * 60.0 * unit_scale)
    selected = trace_df[
        (trace_df["timestamp"] >= window_start)
        & (trace_df["timestamp"] <= anomaly_end)
    ].copy()

    if selected.empty:
        summary = {
            "available": False,
            "reason": "No trace spans fell inside the metric-aligned incident window.",
            "trace_path": str(trace_path),
            "inject_time_aligned": inject_trace_time,
        }
        if output_path:
            Path(output_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    service_stats = _build_service_phase_stats(
        selected,
        inject_ms=int(inject_trace_time),
        anomaly_end_ms=int(anomaly_end),
        normal_window_minutes=float(normal_window_minutes),
        anomaly_window_minutes=float(anomaly_window_minutes),
    )
    edge_stats = _build_edge_phase_stats(
        selected,
        inject_ms=int(inject_trace_time),
        anomaly_end_ms=int(anomaly_end),
        normal_window_minutes=float(normal_window_minutes),
        anomaly_window_minutes=float(anomaly_window_minutes),
    )

    summary = {
        "available": True,
        "trace_path": str(trace_path),
        "services_in_window": sorted(set(selected["cmdb_id"].dropna().astype(str))),
        "window_start_ms": int(window_start),
        "inject_time_ms": int(inject_trace_time),
        "anomaly_end_time_ms": int(anomaly_end),
        "window_end_ms": int(anomaly_end),
        "normal_window_minutes": round(float(normal_window_minutes), 3),
        "anomaly_window_minutes": round(float(anomaly_window_minutes), 3),
        "selected_trace_count": int(selected["trace_id"].nunique()),
        "selected_span_count": int(len(selected)),
        "top_service_changes": _top_service_records(service_stats, top_k=top_k_services),
        "top_edge_changes": _top_edge_records(edge_stats, top_k=top_k_edges),
        "top_destination_hotspots": _top_destination_hotspots(
            edge_stats,
            top_k=top_k_destinations,
        ),
        "top_service_flow_roles": _top_service_flow_records(
            service_stats=service_stats,
            edge_stats=edge_stats,
            top_k=top_k_flow_services,
        ),
    }
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def get_rcaeval_trace_summary(
    case_dir: str | Path,
    inject_time: int,
    metric_services: set[str] | None = None,
    normal_window_minutes: float | None = None,
    anomaly_window_minutes: float | None = None,
    use_cache: bool = True,
    write_cache: bool = True,
    top_k_services: int = DEFAULT_TOP_TRACE_SERVICES,
    top_k_edges: int = DEFAULT_TOP_TRACE_EDGES,
    top_k_destinations: int = DEFAULT_TOP_TRACE_DESTINATIONS,
    top_k_flow_services: int = DEFAULT_TOP_TRACE_FLOW_SERVICES,
) -> tuple[dict | None, str | None]:
    """Load or build a cached RCAEval trace summary for one case."""
    if use_cache:
        cached = _load_cached_trace_summary(case_dir)
        if cached is not None:
            return cached, "cached_case_file"

    output_path = None
    if write_cache and case_dir is not None:
        output_path = Path(case_dir) / DEFAULT_TRACE_SUMMARY_NAME

    summary = build_rcaeval_case_trace_summary(
        case_dir=case_dir,
        inject_time=inject_time,
        metric_services=metric_services,
        normal_window_minutes=normal_window_minutes,
        anomaly_window_minutes=anomaly_window_minutes,
        output_path=output_path,
        top_k_services=top_k_services,
        top_k_edges=top_k_edges,
        top_k_destinations=top_k_destinations,
        top_k_flow_services=top_k_flow_services,
    )
    return summary, "built_on_the_fly"
