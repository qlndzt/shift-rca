"""Deterministic tools for the plain-Python agentic RCA loop."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .metric_profiles import compute_metric_profiles


MAX_TOOL_SERVICES = 8
MAX_TOOL_METRICS = 8
MAX_SERIES_POINTS = 12


def _metric_service_name(metric_name):
    """Extract the service prefix from a metric name."""
    if not isinstance(metric_name, str):
        return None
    return metric_name.split("_", 1)[0]


def _safe_float(value):
    """Convert a numeric value to a JSON-friendly float."""
    if value is None:
        return None
    if isinstance(value, (float, np.floating)) and (math.isinf(value) or math.isnan(value)):
        return None
    return float(value)


def _sample_tail(values, max_points=MAX_SERIES_POINTS):
    """Keep the tail of a series while preserving order."""
    values = list(values)
    if len(values) <= max_points:
        return values
    return values[-max_points:]


def build_service_summary_index(evidence):
    """Aggregate metric evidence into service-level summaries."""
    grouped = defaultdict(list)
    for row in evidence:
        service = _metric_service_name(row["metric"])
        if service:
            grouped[service].append(row)

    summaries = []
    for service, rows in grouped.items():
        rows = sorted(rows, key=lambda item: item["zscore"], reverse=True)
        onset_values = [row.get("onset") for row in rows if row.get("onset") not in (None, float("inf"))]
        pattern_counts = defaultdict(int)
        for row in rows:
            pattern = row.get("pattern")
            if pattern:
                pattern_counts[str(pattern)] += 1
        summaries.append(
            {
                "service": service,
                "metric_count": len(rows),
                "best_metric": rows[0]["metric"],
                "earliest_onset": _safe_float(min(onset_values)) if onset_values else None,
                "top_metrics": sorted(row["metric"] for row in rows[:5]),
                "observed_patterns": dict(sorted(pattern_counts.items(), key=lambda item: (-item[1], item[0]))[:4]),
            }
        )

    summaries.sort(
        key=lambda item: (
            -len(grouped[item["service"]]),
            item["service"],
        )
    )
    return summaries


class AgentToolbox:
    """Bounded deterministic tools exposed to the agent loop."""

    def __init__(self, normal_df, anomal_df, evidence, trace_summary=None, normal_times=None, anomal_times=None):
        self.normal_df = normal_df
        self.anomal_df = anomal_df
        self.normal_times = normal_times
        self.anomal_times = anomal_times
        self.trace_summary = trace_summary or {"available": False}
        self.evidence = evidence
        self.evidence_by_metric = {row["metric"]: row for row in evidence}
        self.service_summaries = build_service_summary_index(evidence)
        self.available_services = [row["service"] for row in self.service_summaries]
        self.available_metrics = [row["metric"] for row in evidence]

    def build_seed_context(self, top_metrics=20, top_services=10):
        """Build the initial seed context shown before any tool use."""
        top_metric_names = sorted(
            row["metric"] for row in self.evidence[:top_metrics]
        )
        candidate_services = sorted(
            {row["service"] for row in self.service_summaries[:top_services]}
        )
        return {
            "candidate_metrics": top_metric_names,
            "candidate_services": candidate_services,
            "service_summaries": sorted(
                self.inspect_service_summary(limit=top_services),
                key=lambda item: item["service"],
            ),
            "trace_available": bool(self.trace_summary.get("available", False)),
        }

    def search_metrics(self, service=None, keyword=None, limit=MAX_TOOL_METRICS):
        """Return top evidence rows, optionally filtered by service or keyword."""
        limit = max(1, min(int(limit or MAX_TOOL_METRICS), MAX_TOOL_METRICS))
        keyword = str(keyword).lower().strip() if keyword else None
        rows = []
        for row in self.evidence:
            metric = row["metric"]
            if service and _metric_service_name(metric) != service:
                continue
            if keyword and keyword not in metric.lower():
                continue
            rows.append(
                {
                    "metric": metric,
                    "service": _metric_service_name(metric),
                    "pattern": row.get("pattern"),
                    "onset": _safe_float(row.get("onset")),
                }
            )
            if len(rows) >= limit:
                break
        return sorted(rows, key=lambda item: (item["service"] or "", item["metric"]))

    def inspect_service_summary(self, services=None, limit=MAX_TOOL_SERVICES):
        """Return service-level aggregated evidence."""
        limit = max(1, min(int(limit or MAX_TOOL_SERVICES), MAX_TOOL_SERVICES))
        if services:
            selected = []
            wanted = {str(service) for service in services}
            for row in self.service_summaries:
                if row["service"] in wanted:
                    selected.append(row)
            return sorted(selected, key=lambda item: item["service"])[:limit]
        return sorted(self.service_summaries, key=lambda item: item["service"])[:limit]

    def inspect_metric_features(self, metrics):
        """Compute deterministic per-metric features from raw windows."""
        selected_metrics = []
        patterns = {}
        pattern_sources = {}
        for metric in metrics[:MAX_TOOL_METRICS]:
            if metric not in self.evidence_by_metric:
                continue
            if metric not in self.normal_df.columns or metric not in self.anomal_df.columns:
                continue
            selected_metrics.append(metric)
            patterns[metric] = self.evidence_by_metric[metric].get("pattern")
            pattern_sources[metric] = self.evidence_by_metric[metric].get("pattern_source")

        if not selected_metrics:
            return []

        profiles = compute_metric_profiles(
            self.normal_df[selected_metrics],
            self.anomal_df[selected_metrics],
            normal_times=self.normal_times,
            anomal_times=self.anomal_times,
            patterns=patterns,
            pattern_sources=pattern_sources,
        )
        return profiles

    def inspect_metric_series(self, metrics, max_points=MAX_SERIES_POINTS):
        """Return a compact raw-series snapshot for selected metrics."""
        max_points = max(4, min(int(max_points or MAX_SERIES_POINTS), MAX_SERIES_POINTS))
        selected = []
        for metric in metrics[:MAX_TOOL_METRICS]:
            if metric not in self.normal_df.columns or metric not in self.anomal_df.columns:
                continue

            normal_values = self.normal_df[metric].to_list()
            anomal_values = self.anomal_df[metric].to_list()
            selected.append(
                {
                    "metric": metric,
                    "service": _metric_service_name(metric),
                    "normal_tail": _sample_tail(normal_values, max_points=max_points),
                    "anomaly_window": _sample_tail(anomal_values, max_points=max_points),
                }
            )
        return selected

    def inspect_trace_context(self, services=None, limit=MAX_TOOL_SERVICES):
        """Return trace evidence filtered to the requested services."""
        if not self.trace_summary.get("available", False):
            return {
                "available": False,
                "reason": self.trace_summary.get("reason", "Trace evidence unavailable."),
            }

        services = {str(service) for service in services or []}
        limit = max(1, min(int(limit or MAX_TOOL_SERVICES), MAX_TOOL_SERVICES))

        def _filter_rows(rows, key="service"):
            if not services:
                return rows[:limit]
            filtered = []
            for row in rows:
                value = row.get(key)
                if key == "edge":
                    src, _, dst = value.partition("->")
                    if src in services or dst in services:
                        filtered.append(row)
                elif value in services:
                    filtered.append(row)
            return filtered[:limit]

        return {
            "available": True,
            "services_in_window": self.trace_summary.get("services_in_window", [])[:20],
            "top_service_changes": _filter_rows(self.trace_summary.get("top_service_changes", []), key="service"),
            "top_edge_changes": _filter_rows(self.trace_summary.get("top_edge_changes", []), key="edge"),
            "top_destination_hotspots": _filter_rows(
                self.trace_summary.get("top_destination_hotspots", []),
                key="service",
            ),
            "top_service_flow_roles": _filter_rows(
                self.trace_summary.get("top_service_flow_roles", []),
                key="service",
            ),
        }

    def execute(self, action_name, args):
        """Execute a single bounded tool action."""
        args = args or {}
        if action_name == "inspect_service_summary":
            return self.inspect_service_summary(
                services=args.get("services"),
                limit=args.get("limit", MAX_TOOL_SERVICES),
            )
        if action_name == "search_metrics":
            return self.search_metrics(
                service=args.get("service"),
                keyword=args.get("keyword"),
                limit=args.get("limit", MAX_TOOL_METRICS),
            )
        if action_name == "inspect_metric_features":
            return self.inspect_metric_features(args.get("metrics") or [])
        if action_name == "inspect_metric_series":
            return self.inspect_metric_series(
                args.get("metrics") or [],
                max_points=args.get("max_points", MAX_SERIES_POINTS),
            )
        if action_name == "inspect_trace_context":
            return self.inspect_trace_context(
                services=args.get("services"),
                limit=args.get("limit", MAX_TOOL_SERVICES),
            )
        raise ValueError(f"Unsupported agent action: {action_name}")
