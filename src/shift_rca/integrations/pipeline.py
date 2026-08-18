"""End-to-end selector pipeline for benchmark and offline use."""

from __future__ import annotations

import json
import os
from pathlib import Path

from shift_rca.data.windowing import split_case_windows
from shift_rca.features.schema import build_reranker_feature_frame
from shift_rca.features.metrics import build_metric_feature_frame
from shift_rca.llm.prompts import render_metric_context
from shift_rca.models.selector import load_linear_selector_model
from shift_rca.models.heuristic import SelectorConfig, select_metric_items
from shift_rca.features.topology import build_service_topology_feature_frame
from shift_rca.features.traces import build_trace_feature_bundle, build_trace_feature_bundle_from_summary
from shift_rca.llm.baseline.manual_patterns import load_case_manual_patterns


def _write_artifact(step_output_path: str | None, payload: dict) -> None:
    """Persist selector artifacts when a benchmark path is provided."""
    if not step_output_path:
        return
    output_path = Path(step_output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _infer_case_dir(case_dir: str | None, kwargs: dict) -> str | None:
    """Resolve case_dir from explicit input or benchmark runner args."""
    if case_dir:
        return str(case_dir)
    run_args = kwargs.get("args")
    data_path = getattr(run_args, "data_path", None) if run_args is not None else None
    if data_path:
        return str(Path(data_path).resolve().parent)
    return None


def _parse_service_allowlist(value: object) -> list[str] | None:
    """Normalize a comma-separated or list-like service allowlist."""
    if value is None:
        return None
    raw_values = value.split(",") if isinstance(value, str) else value
    normalized = []
    for item in raw_values:
        text = str(item).strip()
        if text:
            normalized.append(text)
    return sorted(set(normalized)) or None


def run_context_selector_pipeline(
    data,
    inject_time=None,
    dataset=None,
    num_loop=None,
    sli=None,
    anomalies=None,
    **kwargs,
):
    """Run the selector MVP and return benchmark-compatible metric rankings."""
    del num_loop  # benchmark compatibility

    metadata = None
    case_dir = kwargs.get("case_dir")
    trace_summary = None
    if isinstance(data, dict):
        metric_df = data["metric"]
        metadata = data.get("metadata")
        case_dir = data.get("case_dir", case_dir)
        trace_summary = data.get("trace_summary")
    else:
        metric_df = data

    case_dir = _infer_case_dir(case_dir, kwargs)
    manual_pattern_label_path = kwargs.get("manual_pattern_label_path")
    manual_pattern_services = _parse_service_allowlist(kwargs.get("manual_pattern_services"))
    step_output_path = kwargs.get("step_output_path")
    selector_config = SelectorConfig(
        variant=kwargs.get("selector_variant")
        or os.environ.get("CONTEXT_SELECTOR_VARIANT", "baseline"),
        top_k_metrics=int(kwargs.get("selector_top_k", 15)),
        max_metrics_per_service=int(kwargs.get("selector_max_per_service", 3)),
        service_focus_weight=float(kwargs.get("selector_service_focus_weight", 0.85)),
        service_earlyness_weight=float(kwargs.get("selector_service_earlyness_weight", 0.25)),
        topology_bonus_weight=float(kwargs.get("selector_topology_bonus_weight", 0.10)),
    )
    selector_model_path = (
        kwargs.get("selector_model_path")
        or os.environ.get("CONTEXT_SELECTOR_MODEL_PATH")
    )
    reranker_model = (
        load_linear_selector_model(selector_model_path)
        if selector_model_path
        else None
    )

    windows = split_case_windows(
        metric_df,
        inject_time=inject_time,
        dataset=dataset,
        anomalies=anomalies,
        dk_select_useful=kwargs.get("dk_select_useful", False),
    )

    manual_pattern_info = None
    manual_patterns = None
    if manual_pattern_label_path and case_dir:
        manual_pattern_info = load_case_manual_patterns(
            case_dir=case_dir,
            metadata=metadata,
            label_sheet_path=manual_pattern_label_path,
            allowed_services=manual_pattern_services,
        )
        manual_patterns = manual_pattern_info.get("metric_patterns") or {}

    metric_items = build_metric_feature_frame(windows, manual_patterns=manual_patterns)
    trace_bundle = build_trace_feature_bundle_from_summary(
        {"available": False, "reason": "trace_disabled_for_metric_mvp"},
        source=None,
    )

    if kwargs.get("enable_trace_context") and case_dir:
        trace_bundle = build_trace_feature_bundle(
            dataset=dataset,
            case_dir=case_dir,
            inject_time=inject_time,
            metric_services=set(windows.service_names),
            normal_window_minutes=windows.normal_window_minutes,
            anomaly_window_minutes=windows.anomaly_window_minutes,
            trace_summary=trace_summary,
            metadata=metadata,
            trace_source_root=kwargs.get("trace_source_root"),
            trace_graph_path=kwargs.get("trace_graph_path"),
            use_cache=kwargs.get("use_trace_cache", True),
            write_cache=kwargs.get("write_trace_cache", True),
        )
        if trace_bundle.available:
            topology_frame = build_service_topology_feature_frame(metric_items, trace_bundle.edge_rows)
            metric_items = metric_items.merge(topology_frame, on="service", how="left")

    selection = select_metric_items(metric_items, config=selector_config, reranker_model=reranker_model)
    evidence_prompt = render_metric_context(selection.selected_items, dataset=dataset, sli=sli)

    _write_artifact(
        step_output_path,
        {
            "pipeline_mode": "metric_only_context_selector",
            "dataset": dataset,
            "inject_time": inject_time,
            "sli": sli,
            "selector_config": {
                "variant": selector_config.variant,
                "top_k_metrics": selector_config.top_k_metrics,
                "max_metrics_per_service": selector_config.max_metrics_per_service,
                "service_focus_weight": selector_config.service_focus_weight,
                "service_earlyness_weight": selector_config.service_earlyness_weight,
                "topology_bonus_weight": selector_config.topology_bonus_weight,
                "intra_service_weight": selector_config.intra_service_weight,
                "family_balance_weight": selector_config.family_balance_weight,
                "latency_penalty_weight": selector_config.latency_penalty_weight,
            },
            "selector_model_path": selector_model_path,
            "selector_model_loaded": bool(reranker_model is not None),
            "manual_pattern_label_path": manual_pattern_label_path,
            "manual_pattern_services": manual_pattern_services,
            "manual_pattern_info": manual_pattern_info,
            "trace_feature_source": trace_bundle.source,
            "trace_available": trace_bundle.available,
            "trace_summary": trace_bundle.summary,
            "metric_count": int(len(windows.metric_names)),
            "service_count": int(len(windows.service_names)),
            "reranker_feature_columns": (
                build_reranker_feature_frame(selection.metric_items).columns.tolist()
                if reranker_model is not None
                else None
            ),
            "selected_context": selection.selected_items.to_dict(orient="records"),
            "metric_items": selection.metric_items.to_dict(orient="records"),
            "service_items": selection.service_items.to_dict(orient="records"),
            "ranked_metrics_top_15": selection.ranked_metrics[:15],
            "ranked_services_top_10": selection.ranked_services[:10],
            "evidence_prompt": evidence_prompt,
        },
    )

    return {
        "node_names": windows.metric_names,
        "ranks": selection.ranked_metrics,
        "ranked_services": selection.ranked_services,
        "selected_context": selection.selected_items.to_dict(orient="records"),
        "metric_items": selection.metric_items.to_dict(orient="records"),
        "service_items": selection.service_items.to_dict(orient="records"),
        "trace_summary": trace_bundle.summary if trace_bundle.available else None,
        "evidence_prompt": evidence_prompt,
    }
