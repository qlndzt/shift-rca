"""Trace feature adapters for later multi-source selector experiments."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import pandas as pd

from shift_rca.llm.baseline.trace_summary import get_aiops2021_trace_summary, get_rcaeval_trace_summary


@dataclass
class TraceFeatureBundle:
    """Trace-derived service and edge features for selector use."""

    available: bool
    source: str | None
    summary: dict
    service_rows: pd.DataFrame
    edge_rows: pd.DataFrame
    flow_rows: pd.DataFrame


def load_trace_summary(
    case_dir: str | Path,
    *,
    dataset: str,
    inject_time: int | float | None,
    metric_services: set[str],
) -> dict:
    """Load a cached trace summary or derive one from a supported case."""
    case_path = Path(case_dir)
    summary_path = case_path / "trace_summary.json"
    if summary_path.exists():
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {
                "available": False,
                "reason": "trace_summary_invalid_json",
                "source": "cached_case_file",
            }
        if not isinstance(payload, dict):
            return {
                "available": False,
                "reason": "trace_summary_not_object",
                "source": "cached_case_file",
            }
        payload.setdefault("source", "cached_case_file")
        return payload

    supported = {"re2-ob", "re2-ss", "re2-tt", "re3-ob", "re3-ss", "re3-tt"}
    if (dataset or "").lower() in supported and inject_time:
        summary, source = get_rcaeval_trace_summary(
            case_dir=case_path,
            inject_time=inject_time,
            metric_services=metric_services,
            use_cache=False,
            write_cache=False,
        )
        summary = summary or {"available": False, "reason": "trace_summary_build_failed"}
        summary["source"] = source or "built_on_the_fly"
        return summary

    return {"available": False, "reason": "trace_summary_missing", "source": "missing"}


def _rows_to_frame(rows: list[dict] | None) -> pd.DataFrame:
    """Convert JSON rows into a dataframe."""
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def build_trace_feature_bundle_from_summary(
    summary: dict | None,
    source: str | None = None,
) -> TraceFeatureBundle:
    """Adapt an existing trace summary into dataframe form."""
    summary = summary or {"available": False}
    return TraceFeatureBundle(
        available=bool(summary.get("available", False)),
        source=source,
        summary=summary,
        service_rows=_rows_to_frame(summary.get("top_service_changes")),
        edge_rows=_rows_to_frame(summary.get("top_edge_changes")),
        flow_rows=_rows_to_frame(summary.get("top_service_flow_roles")),
    )


def build_trace_feature_bundle(
    dataset: str,
    case_dir: str | None,
    inject_time: int | float | None,
    metric_services: set[str] | None = None,
    normal_window_minutes: float | None = None,
    anomaly_window_minutes: float | None = None,
    trace_summary: dict | None = None,
    use_cache: bool = True,
    write_cache: bool = True,
    **kwargs,
) -> TraceFeatureBundle:
    """Load trace summaries when requested and adapt them for selector use."""
    if trace_summary is not None:
        return build_trace_feature_bundle_from_summary(trace_summary, source="provided")

    dataset_name = (dataset or "").lower()
    if dataset_name == "aiops2021":
        summary, source = get_aiops2021_trace_summary(
            case_dir=case_dir,
            metadata=kwargs.get("metadata"),
            source_root=kwargs.get("trace_source_root"),
            graph_path=kwargs.get("trace_graph_path"),
            use_cache=use_cache,
            write_cache=write_cache,
        )
        return build_trace_feature_bundle_from_summary(summary, source=source)

    if dataset_name in {"re2-ob", "re2-ss", "re2-tt", "re3-ob", "re3-ss", "re3-tt"} and case_dir:
        summary, source = get_rcaeval_trace_summary(
            case_dir=case_dir,
            inject_time=inject_time,
            metric_services=metric_services,
            normal_window_minutes=normal_window_minutes,
            anomaly_window_minutes=anomaly_window_minutes,
            use_cache=use_cache,
            write_cache=write_cache,
        )
        return build_trace_feature_bundle_from_summary(summary, source=source)

    return build_trace_feature_bundle_from_summary(
        {"available": False, "reason": "trace_not_enabled_for_dataset"},
        source=None,
    )
