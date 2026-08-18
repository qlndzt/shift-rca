"""Manual anomaly-pattern label loading for incident cases."""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path


def _normalize_pattern_label(value):
    """Normalize a manual pattern label while preserving its human meaning."""
    if value is None:
        return None

    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return None

    text = " ".join(text.split()).upper()
    aliases = {
        "FIN": "OTHER",
    }
    return aliases.get(text, text)


def _normalize_services(services):
    """Normalize a manual-pattern allowlist."""
    if services is None:
        return None

    if isinstance(services, str):
        raw = services.split(",")
    else:
        raw = services

    normalized = []
    for service in raw:
        text = str(service).strip()
        if text:
            normalized.append(text)
    return sorted(set(normalized)) or None


@lru_cache(maxsize=8)
def _load_label_rows(label_sheet_path):
    """Load and index the manual pattern sheet by case."""
    label_rows = {}
    with Path(label_sheet_path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            case_group = str(row.get("case_group", "")).strip()
            case_id = str(row.get("case_id", "")).strip()
            metric = str(row.get("metric", "")).strip()
            if not case_group or not case_id or not metric:
                continue

            label_rows.setdefault((case_group, case_id), []).append(
                {
                    "service": str(row.get("service", "")).strip(),
                    "metric": metric,
                    "raw_pattern": row.get("manual_pattern"),
                    "pattern": _normalize_pattern_label(row.get("manual_pattern")),
                }
            )

    return label_rows


def load_case_manual_patterns(case_dir, metadata=None, label_sheet_path=None, allowed_services=None):
    """Load manual pattern labels for a single incident case.

    Returns a metadata-rich structure so the caller can both overlay the labels
    and persist the source/coverage into step artifacts.
    """
    metadata = metadata or {}
    allowed_services = _normalize_services(allowed_services)

    if not label_sheet_path:
        return {
            "available": False,
            "reason": "no_label_sheet_path",
            "metric_patterns": {},
            "allowed_services": allowed_services,
        }

    label_path = Path(label_sheet_path)
    if not label_path.exists():
        return {
            "available": False,
            "reason": "label_sheet_missing",
            "label_sheet_path": str(label_path),
            "metric_patterns": {},
            "allowed_services": allowed_services,
        }

    case_path = Path(case_dir) if case_dir else None
    case_group = str(metadata.get("case_group") or (case_path.parent.name if case_path else "")).strip()
    case_id = str(metadata.get("case_id") or (case_path.name if case_path else "")).strip()
    service = str(metadata.get("service") or "").strip()
    if not service and case_group:
        service = case_group.rsplit("_", 1)[0]

    if allowed_services and service not in allowed_services:
        return {
            "available": False,
            "reason": "service_not_in_allowlist",
            "label_sheet_path": str(label_path),
            "case_group": case_group,
            "case_id": case_id,
            "service": service,
            "metric_patterns": {},
            "allowed_services": allowed_services,
        }

    indexed_rows = _load_label_rows(str(label_path.resolve()))
    rows = indexed_rows.get((case_group, case_id), [])

    metric_patterns = {}
    raw_metric_patterns = {}
    ignored_rows = 0
    for row in rows:
        if row["pattern"] is None:
            ignored_rows += 1
            continue
        metric_patterns[row["metric"]] = row["pattern"]
        raw_metric_patterns[row["metric"]] = row["raw_pattern"]

    return {
        "available": bool(metric_patterns),
        "reason": None if metric_patterns else "no_case_labels_found",
        "label_sheet_path": str(label_path),
        "case_group": case_group,
        "case_id": case_id,
        "service": service,
        "metric_patterns": metric_patterns,
        "raw_metric_patterns": raw_metric_patterns,
        "total_case_rows": len(rows),
        "ignored_rows": ignored_rows,
        "labeled_metric_count": len(metric_patterns),
        "allowed_services": allowed_services,
    }
