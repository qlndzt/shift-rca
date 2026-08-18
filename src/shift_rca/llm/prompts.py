"""Compact evidence rendering for downstream LLM reasoning."""

from __future__ import annotations

import pandas as pd


def _format_change(row: pd.Series) -> str:
    """Render a compact signed relative change summary."""
    rel_change = float(row.get("rel_change") or 0.0)
    sign = "+" if rel_change >= 0 else "-"
    return f"{sign}{abs(rel_change) * 100:.1f}%"


def _format_onset(row: pd.Series) -> str:
    """Render onset timing for operator-readable evidence."""
    onset_sec = row.get("onset_sec")
    if onset_sec is None:
        return "unknown"
    return f"{float(onset_sec):.1f}s"


def _interpretation(row: pd.Series) -> str:
    """Generate a small natural-language hint from selector features."""
    traits = []
    if float(row.get("earlyness") or 0.0) >= 0.66:
        traits.append("early")
    if float(row.get("persistence_ratio") or 0.0) >= 0.5:
        traits.append("persistent")
    if float(row.get("robust_zscore_score") or 0.0) >= 0.4:
        traits.append("strongly abnormal")
    if not traits:
        traits.append("moderately abnormal")
    return ", ".join(traits) + " local evidence"


def render_metric_context(
    selected_items: pd.DataFrame,
    dataset: str | None = None,
    sli: str | None = None,
) -> str:
    """Render a selected metric context as compact evidence statements."""
    if selected_items.empty:
        return "No selector evidence was available."

    dataset_str = dataset or "unknown"
    sli_str = sli or "unknown"
    lines = [
        "RCA-Oriented Selected Context",
        f"Dataset: {dataset_str}",
        f"SLI: {sli_str}",
        "",
    ]
    for rank, row in enumerate(selected_items.itertuples(index=False), start=1):
        series = pd.Series(row._asdict())
        lines.extend(
            [
                f"Evidence {rank}:",
                f"Service: {series['service']}",
                f"Metric: {series['metric']}",
                f"Pattern: {series.get('pattern') or 'unknown'}",
                f"Direction: {series.get('direction') or 'unknown'}",
                f"Onset: {_format_onset(series)}",
                f"Relative change: {_format_change(series)}",
                f"Persistence: {float(series.get('persistence_ratio') or 0.0):.2f}",
                f"Selector score: {float(series.get('metric_final_score') or 0.0):.3f}",
                f"Interpretation: {_interpretation(series)}",
                "",
            ]
        )
    return "\n".join(lines).strip()
