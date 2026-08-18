"""Propagation-aware structured summaries for the LLM verifier and selector-floor.

The §16 v2.3 verifier achieved 3 rescues / 1 damage on RE2-OB. An audit of the
47 ``verify_loop`` cases revealed a tight ceiling: exactly one floor-blocked
correct LLM override (``currencyservice_loss/1`` — the hidden rescue) and
exactly one allowed damage (``productcatalogservice_delay/2``). Both cases hinge
on the same structural signal — **does the selector_top1 look more like a
propagated symptom than the LLM's proposed override?**

This module makes that signal explicit by deriving a 13-field
``propagation_summary`` per service from the trace-edge data already used in
``evidence_packet._extract_service_edge_table``, and a deterministic
``role_hint`` that classifies a service as one of:

- ``shallow_source``: large incoming inflation + clean outgoing edges
- ``deep_source``: leaf-or-near-leaf + multiple mildly inflated callers
- ``propagated_symptom``: high-latency candidate whose anomaly profile is
  better explained as downstream impact from another service
- ``ambiguous``: trace data insufficient or signals conflict
- ``not_applicable``: candidate isn't a latency/loss metric, so propagation
  role doesn't apply

This is a deterministic classifier — no LLM call. v2.4 uses it both as a
prior fed to the LLM (planned) and as a standalone signal for a
propagation-aware selector-floor that can rescue ``currencyservice_loss/1``
and block ``productcatalogservice_delay/2`` without changing the LLM prompt.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


PropagationRole = Literal[
    "shallow_source",
    "deep_source",
    "propagated_symptom",
    "ambiguous",
    "not_applicable",
]

LATENCY_FAMILIES: frozenset[str] = frozenset({"latency", "loss"})
INCOMING_INFLATION_THRESHOLD = 1.1
OUTGOING_INFLATION_THRESHOLD = 1.1
SHALLOW_SOURCE_INCOMING_RATIO = 2.0
SHALLOW_SOURCE_OUTGOING_CLEAN_RATIO = 0.6
DEEP_SOURCE_MAX_OUTGOING_RATIO = 1.3
DEEP_SOURCE_MIN_INCOMING_EDGES = 2
DEEP_SOURCE_INCOMING_INFLATION_LO = 1.2
DEEP_SOURCE_INCOMING_INFLATION_HI = 3.0


@dataclass
class PropagationSummary:
    """13-field structured summary of a service's role in the trace-edge graph."""

    candidate_service: str
    incoming_edge_count: int
    outgoing_edge_count: int
    max_incoming_p95_ratio: float
    mean_incoming_p95_ratio: float
    max_outgoing_p95_ratio: float
    mean_outgoing_p95_ratio: float
    outgoing_clean_ratio: float
    incoming_anomaly_count: int
    outgoing_anomaly_count: int
    is_leaf_or_near_leaf: bool
    candidate_can_explain_services: list[str]
    candidate_is_explained_by_services: list[str]
    role_hint: PropagationRole

    def to_dict(self) -> dict:
        return {
            "candidate_service": self.candidate_service,
            "incoming_edge_count": self.incoming_edge_count,
            "outgoing_edge_count": self.outgoing_edge_count,
            "max_incoming_p95_ratio": round(self.max_incoming_p95_ratio, 3),
            "mean_incoming_p95_ratio": round(self.mean_incoming_p95_ratio, 3),
            "max_outgoing_p95_ratio": round(self.max_outgoing_p95_ratio, 3),
            "mean_outgoing_p95_ratio": round(self.mean_outgoing_p95_ratio, 3),
            "outgoing_clean_ratio": round(self.outgoing_clean_ratio, 3),
            "incoming_anomaly_count": self.incoming_anomaly_count,
            "outgoing_anomaly_count": self.outgoing_anomaly_count,
            "is_leaf_or_near_leaf": self.is_leaf_or_near_leaf,
            "candidate_can_explain_services": list(self.candidate_can_explain_services),
            "candidate_is_explained_by_services": list(self.candidate_is_explained_by_services),
            "role_hint": self.role_hint,
        }


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _collect_service_edges(
    trace_summary: dict | None,
    service: str,
) -> tuple[list[dict], list[dict]]:
    """Return (incoming_edges, outgoing_edges) for ``service`` from top_edge_changes.

    Each edge is the raw dict from ``trace_summary["top_edge_changes"]``. Empty
    lists when there's no trace data or the service doesn't appear in any edge.
    """
    if not trace_summary or not isinstance(trace_summary, dict):
        return [], []
    edges = trace_summary.get("top_edge_changes")
    if not isinstance(edges, list):
        return [], []
    incoming: list[dict] = []
    outgoing: list[dict] = []
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        src = str(edge.get("src", ""))
        dst = str(edge.get("dst", ""))
        if dst == service:
            incoming.append(edge)
        if src == service:
            outgoing.append(edge)
    return incoming, outgoing


def _classify_role(
    *,
    metric_family: str,
    incoming: list[dict],
    outgoing: list[dict],
    max_incoming_ratio: float,
    mean_incoming_ratio: float,
    max_outgoing_ratio: float,
    mean_outgoing_ratio: float,
    outgoing_clean_ratio: float,
    incoming_anomaly_count: int,
    is_leaf_or_near_leaf: bool,
) -> PropagationRole:
    """Apply the §5.3 deterministic role rules from llm_improvement.md.

    The decision tree is intentionally conservative — only emit a strong
    ``shallow_source`` / ``deep_source`` / ``propagated_symptom`` label when the
    evidence is decisive. When signals conflict or are weak, return
    ``ambiguous`` and let downstream layers fall back to v2.3 behavior.
    """
    if metric_family.lower() not in LATENCY_FAMILIES:
        return "not_applicable"
    if not incoming and not outgoing:
        return "ambiguous"

    incoming_strong = max_incoming_ratio >= SHALLOW_SOURCE_INCOMING_RATIO
    outgoing_mostly_clean = (
        outgoing_clean_ratio >= SHALLOW_SOURCE_OUTGOING_CLEAN_RATIO
        and max_outgoing_ratio < SHALLOW_SOURCE_INCOMING_RATIO
    )
    if incoming_strong and outgoing_mostly_clean:
        return "shallow_source"

    deep_leaf = is_leaf_or_near_leaf
    deep_caller_breadth = incoming_anomaly_count >= DEEP_SOURCE_MIN_INCOMING_EDGES
    deep_caller_intensity = (
        DEEP_SOURCE_INCOMING_INFLATION_LO
        <= mean_incoming_ratio
        <= DEEP_SOURCE_INCOMING_INFLATION_HI
    )
    if deep_leaf and deep_caller_breadth and deep_caller_intensity:
        return "deep_source"

    # propagated_symptom: candidate service is downstream and its only anomaly
    # signal comes from receiving traffic that is already slow. Heuristic:
    # incoming edges show modest-or-lower inflation, outgoing edges show
    # substantial inflation relative to incoming, OR the candidate has no
    # incoming inflation worth speaking of.
    candidate_looks_downstream = max_incoming_ratio < INCOMING_INFLATION_THRESHOLD
    outgoing_dominates = (
        max_outgoing_ratio >= INCOMING_INFLATION_THRESHOLD
        and max_outgoing_ratio > max_incoming_ratio * 1.5
    )
    if candidate_looks_downstream or outgoing_dominates:
        return "propagated_symptom"

    return "ambiguous"


def compute_propagation_summary(
    *,
    service: str,
    metric_family: str,
    trace_summary: dict | None,
    all_services_in_pool: list[str] | None = None,
) -> PropagationSummary:
    """Derive the 13-field propagation summary for one service.

    ``all_services_in_pool`` is used to compute ``candidate_can_explain_services``
    and ``candidate_is_explained_by_services`` — namely, which other pool
    members are downstream of (explained by) this service vs upstream of it.
    When the pool is unknown the lists are empty; the role_hint is unaffected.
    """
    incoming, outgoing = _collect_service_edges(trace_summary, service)

    incoming_ratios = [_safe_float(e.get("p95_duration_ratio"), 1.0) for e in incoming]
    outgoing_ratios = [_safe_float(e.get("p95_duration_ratio"), 1.0) for e in outgoing]

    max_in = max(incoming_ratios) if incoming_ratios else 1.0
    mean_in = sum(incoming_ratios) / len(incoming_ratios) if incoming_ratios else 1.0
    max_out = max(outgoing_ratios) if outgoing_ratios else 1.0
    mean_out = sum(outgoing_ratios) / len(outgoing_ratios) if outgoing_ratios else 1.0

    incoming_anomaly_count = sum(
        1 for r in incoming_ratios if r >= INCOMING_INFLATION_THRESHOLD
    )
    outgoing_anomaly_count = sum(
        1 for r in outgoing_ratios if r >= OUTGOING_INFLATION_THRESHOLD
    )
    clean_outgoing = sum(
        1 for r in outgoing_ratios if r < OUTGOING_INFLATION_THRESHOLD
    )
    outgoing_clean_ratio = clean_outgoing / len(outgoing_ratios) if outgoing_ratios else 1.0
    is_leaf_or_near_leaf = len(outgoing) == 0 or all(
        r < OUTGOING_INFLATION_THRESHOLD for r in outgoing_ratios
    )

    # "Can explain": other pool services that appear as callees of this service.
    # "Is explained by": other pool services that appear as callers of this service.
    can_explain: list[str] = []
    is_explained_by: list[str] = []
    if all_services_in_pool:
        pool_set = {s for s in all_services_in_pool if s and s != service}
        for edge in outgoing:
            dst = str(edge.get("dst", ""))
            if dst in pool_set and dst not in can_explain:
                can_explain.append(dst)
        for edge in incoming:
            src = str(edge.get("src", ""))
            if src in pool_set and src not in is_explained_by:
                is_explained_by.append(src)

    role_hint = _classify_role(
        metric_family=metric_family,
        incoming=incoming,
        outgoing=outgoing,
        max_incoming_ratio=max_in,
        mean_incoming_ratio=mean_in,
        max_outgoing_ratio=max_out,
        mean_outgoing_ratio=mean_out,
        outgoing_clean_ratio=outgoing_clean_ratio,
        incoming_anomaly_count=incoming_anomaly_count,
        is_leaf_or_near_leaf=is_leaf_or_near_leaf,
    )

    return PropagationSummary(
        candidate_service=service,
        incoming_edge_count=len(incoming),
        outgoing_edge_count=len(outgoing),
        max_incoming_p95_ratio=max_in,
        mean_incoming_p95_ratio=mean_in,
        max_outgoing_p95_ratio=max_out,
        mean_outgoing_p95_ratio=mean_out,
        outgoing_clean_ratio=outgoing_clean_ratio,
        incoming_anomaly_count=incoming_anomaly_count,
        outgoing_anomaly_count=outgoing_anomaly_count,
        is_leaf_or_near_leaf=is_leaf_or_near_leaf,
        candidate_can_explain_services=can_explain,
        candidate_is_explained_by_services=is_explained_by,
        role_hint=role_hint,
    )


def role_supports_root(role: PropagationRole) -> bool:
    """Return True when the role indicates the candidate is likely a real root."""
    return role in ("shallow_source", "deep_source")


def role_is_symptom(role: PropagationRole) -> bool:
    """Return True when the role indicates the candidate is a propagated symptom."""
    return role == "propagated_symptom"
