"""Observed trace-graph inputs for topology-aware RCA rankers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


TOPOLOGY_GRAPH_COLUMN = "topology_graph_json"


def _finite_float(value: Any, default: float) -> float:
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return default
    return converted if math.isfinite(converted) else default


def _graph_payload(
    case_rows: pd.DataFrame,
    *,
    graph_root: Path,
    case_key: str,
) -> dict[str, Any]:
    candidate_services = set(
        case_rows["service"].fillna("").astype(str).tolist()
    )
    candidate_services.discard("")
    summary_path = graph_root / case_key / "trace_summary.json"
    if not summary_path.exists():
        return {
            "available": False,
            "reason": "trace_summary_cache_missing",
            "nodes": sorted(candidate_services),
            "edges": [],
        }
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {
            "available": False,
            "reason": "trace_summary_invalid",
            "nodes": sorted(candidate_services),
            "edges": [],
        }
    if not isinstance(summary, dict) or not summary.get("available", False):
        return {
            "available": False,
            "reason": (
                summary.get("reason", "trace_summary_unavailable")
                if isinstance(summary, dict)
                else "trace_summary_not_object"
            ),
            "nodes": sorted(candidate_services),
            "edges": [],
        }

    nodes = set(candidate_services)
    nodes.update(
        str(service)
        for service in summary.get("services_in_window") or []
        if service
    )
    edges: list[dict[str, Any]] = []
    for row in summary.get("top_edge_changes") or []:
        src = str(row.get("src") or "")
        dst = str(row.get("dst") or "")
        if not src or not dst or src == dst:
            continue
        nodes.update((src, dst))
        edges.append(
            {
                "src": src,
                "dst": dst,
                "p95_duration_ratio": _finite_float(
                    row.get("p95_duration_ratio"),
                    1.0,
                ),
                "call_rate_ratio": _finite_float(
                    row.get("call_rate_ratio"),
                    1.0,
                ),
                "severity_score": _finite_float(
                    row.get("severity_score"),
                    0.0,
                ),
            }
        )
    return {
        "available": True,
        "reason": "",
        "nodes": sorted(nodes),
        "edges": edges,
    }


def append_topology_graph_inputs(
    frame: pd.DataFrame,
    *,
    graph_root: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Attach one compact cached trace graph to every candidate in a case.

    Only observed trace-summary fields and candidate service names are read.
    Root labels and fault metadata are deliberately excluded.
    """
    required = {"case_key", "service"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"frame missing topology graph columns: {sorted(missing)}"
        )
    result = frame.copy()
    result[TOPOLOGY_GRAPH_COLUMN] = ""
    case_stats: list[dict[str, Any]] = []
    for case_key, case_rows in result.groupby("case_key", sort=False):
        payload = _graph_payload(
            case_rows,
            graph_root=Path(graph_root),
            case_key=str(case_key),
        )
        encoded = json.dumps(
            payload,
            separators=(",", ":"),
            sort_keys=True,
        )
        result.loc[case_rows.index, TOPOLOGY_GRAPH_COLUMN] = encoded
        case_stats.append(
            {
                "case_key": str(case_key),
                "available": bool(payload["available"]),
                "node_count": int(len(payload["nodes"])),
                "edge_count": int(len(payload["edges"])),
                "reason": str(payload.get("reason", "")),
            }
        )
    available = sum(row["available"] for row in case_stats)
    return result, {
        "graph_root": str(graph_root),
        "cases": len(case_stats),
        "available_cases": int(available),
        "availability_rate": (
            float(available / len(case_stats)) if case_stats else 0.0
        ),
        "mean_nodes": (
            float(sum(row["node_count"] for row in case_stats) / len(case_stats))
            if case_stats
            else 0.0
        ),
        "mean_edges": (
            float(sum(row["edge_count"] for row in case_stats) / len(case_stats))
            if case_stats
            else 0.0
        ),
        "case_stats": case_stats,
    }
