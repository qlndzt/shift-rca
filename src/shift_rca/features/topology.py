"""Topology feature extraction from service-edge evidence."""

from __future__ import annotations

from collections import defaultdict, deque

import pandas as pd


def _reachable_counts(adjacency: dict[str, set[str]], start_service: str, allowed: set[str]) -> int:
    """Count abnormal services reachable from one start service."""
    visited = set()
    queue = deque([start_service])
    while queue:
        node = queue.popleft()
        for neighbor in adjacency.get(node, set()):
            if neighbor in visited:
                continue
            visited.add(neighbor)
            queue.append(neighbor)
    return len(visited.intersection(allowed))


def build_service_topology_feature_frame(
    metric_items: pd.DataFrame,
    edge_rows: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute service-level topology features from available edge rows."""
    services = sorted(set(metric_items["service"].tolist())) if not metric_items.empty else []
    if not services:
        return pd.DataFrame(
            columns=[
                "service",
                "service_indegree",
                "service_outdegree",
                "reachable_abnormal_service_count",
                "upstream_abnormal_service_count",
            ]
        )

    if edge_rows is None or edge_rows.empty:
        return pd.DataFrame(
            {
                "service": services,
                "service_indegree": [0] * len(services),
                "service_outdegree": [0] * len(services),
                "reachable_abnormal_service_count": [0] * len(services),
                "upstream_abnormal_service_count": [0] * len(services),
            }
        )

    adjacency: dict[str, set[str]] = defaultdict(set)
    reverse_adjacency: dict[str, set[str]] = defaultdict(set)
    for row in edge_rows.itertuples(index=False):
        src = getattr(row, "src", None)
        dst = getattr(row, "dst", None)
        if not src or not dst:
            edge = getattr(row, "edge", None)
            if edge and "->" in str(edge):
                src, dst = str(edge).split("->", 1)
        if not src or not dst:
            continue
        adjacency[str(src)].add(str(dst))
        reverse_adjacency[str(dst)].add(str(src))

    abnormal_services = set(services)
    rows = []
    for service in services:
        rows.append(
            {
                "service": service,
                "service_indegree": len(reverse_adjacency.get(service, set())),
                "service_outdegree": len(adjacency.get(service, set())),
                "reachable_abnormal_service_count": _reachable_counts(adjacency, service, abnormal_services),
                "upstream_abnormal_service_count": _reachable_counts(reverse_adjacency, service, abnormal_services),
            }
        )
    return pd.DataFrame(rows)
