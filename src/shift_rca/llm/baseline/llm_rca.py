"""LLM-based hypothesis-driven root cause analysis — main entry point."""

import json
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from shift_rca.data.preprocessing import preprocess

from .agent_prompt import build_agent_loop_prompt
from .agent_tools import AgentToolbox
from .evidence import compute_metric_evidence
from .llm_client import call_llm_with_metadata, parse_llm_json_response, parse_llm_response
from .manual_patterns import load_case_manual_patterns
from .prompt import build_metric_hypothesis_prompt, build_trace_fusion_prompt
from .trace_summary import (
    DEFAULT_GRAPH_PATH,
    DEFAULT_TRACE_SOURCE_ROOT,
    get_aiops2021_trace_summary,
    get_rcaeval_trace_summary,
)

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
PROMPT_TOP_K = 15
MAX_CANDIDATE_SERVICES = 5
MAX_AGENT_STEPS = 6

def _env_flag(name, default=True):
    """Parse a boolean-ish environment flag."""
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default

    return raw_value.strip().lower() not in {"0", "false", "no", "off"}


def _write_step_artifact(step_output_path, payload):
    """Persist intermediate RCA artifacts for later inspection."""
    if not step_output_path:
        return

    output_path = Path(step_output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _parse_service_allowlist(value):
    """Normalize a comma-separated or list-like service allowlist."""
    if value is None:
        return None
    if isinstance(value, str):
        raw_values = value.split(",")
    else:
        raw_values = value

    normalized = []
    for item in raw_values:
        text = str(item).strip()
        if text:
            normalized.append(text)
    return sorted(set(normalized)) or None


def _metric_service_name(metric_name):
    """Extract the service prefix from a metric name."""
    if not isinstance(metric_name, str):
        return None
    return metric_name.split("_", 1)[0]


def _select_prompt_evidence(evidence, top_k=PROMPT_TOP_K):
    """Keep the prompt shortlist identical to the strongest earlier trace-flow run."""
    return list(evidence[:top_k])


def _infer_case_dir(case_dir, kwargs):
    """Resolve case_dir from explicit input or benchmark runner args."""
    if case_dir:
        return str(case_dir)
    run_args = kwargs.get("args")
    data_path = getattr(run_args, "data_path", None) if run_args is not None else None
    if data_path:
        return str(Path(data_path).resolve().parent)
    return None


def _window_minutes_from_raw_times(normal_raw, anomal_raw, inject_time):
    """Estimate the metric window lengths in minutes from raw case timestamps."""
    metric_period_seconds = 60.0
    if "time" in anomal_raw.columns and len(anomal_raw) > 1:
        diffs = anomal_raw["time"].diff().dropna()
        if not diffs.empty:
            metric_period_seconds = float(diffs.median())
    elif "time" in normal_raw.columns and len(normal_raw) > 1:
        diffs = normal_raw["time"].diff().dropna()
        if not diffs.empty:
            metric_period_seconds = float(diffs.median())

    normal_minutes = None
    anomaly_minutes = None
    if "time" in normal_raw.columns and not normal_raw.empty:
        normal_minutes = max((float(inject_time) - float(normal_raw["time"].min())) / 60.0, metric_period_seconds / 60.0)
    if "time" in anomal_raw.columns and not anomal_raw.empty:
        anomaly_minutes = max((float(anomal_raw["time"].max()) - float(inject_time)) / 60.0 + (metric_period_seconds / 60.0), metric_period_seconds / 60.0)
    return normal_minutes, anomaly_minutes


def _unique_preserve_order(values):
    """Deduplicate a sequence while preserving order."""
    seen = set()
    ordered = []
    for value in values:
        if value in seen or value in (None, ""):
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _extract_candidate_services(metric_result, prompt_evidence, max_services=MAX_CANDIDATE_SERVICES):
    """Extract a short candidate-service list from stage-1 output."""
    available_services = {
        _metric_service_name(entry["metric"]) for entry in prompt_evidence if _metric_service_name(entry["metric"])
    }
    candidates = []

    if metric_result:
        raw_services = metric_result.get("candidate_services")
        if isinstance(raw_services, list):
            candidates.extend(service for service in raw_services if isinstance(service, str))

        raw_hypotheses = metric_result.get("service_hypotheses")
        if isinstance(raw_hypotheses, list):
            for row in raw_hypotheses:
                if isinstance(row, dict):
                    service = row.get("service")
                    if isinstance(service, str):
                        candidates.append(service)

        ranked_metrics = metric_result.get("ranked_metrics")
        if isinstance(ranked_metrics, list):
            candidates.extend(_metric_service_name(metric) for metric in ranked_metrics)

    if not candidates:
        candidates = [_metric_service_name(entry["metric"]) for entry in prompt_evidence]

    filtered = [service for service in _unique_preserve_order(candidates) if service in available_services]
    return filtered[:max_services]


def _select_candidate_evidence(prompt_evidence, candidate_services, top_k=PROMPT_TOP_K):
    """Constrain the stage-2 metric pool to metrics from the candidate services, then backfill."""
    prioritized = [
        entry for entry in prompt_evidence if _metric_service_name(entry["metric"]) in set(candidate_services)
    ]
    if len(prioritized) >= top_k:
        return prioritized[:top_k]

    remaining = [entry for entry in prompt_evidence if entry not in prioritized]
    return (prioritized + remaining)[:top_k]


def _merge_rankings(primary_ranks, secondary_ranks, fallback_ranks):
    """Merge ranked lists while preserving order and removing duplicates."""
    merged = []
    for sequence in (primary_ranks or [], secondary_ranks or [], fallback_ranks or []):
        for metric in sequence:
            if metric not in merged:
                merged.append(metric)
    return merged


def _normalize_ranked_metrics(raw_metrics, all_metrics):
    """Keep only valid metric names while preserving order."""
    valid_metrics = set(all_metrics)
    ranked = []
    if isinstance(raw_metrics, list):
        for metric in raw_metrics:
            if metric in valid_metrics and metric not in ranked:
                ranked.append(metric)
    return ranked


def _normalize_ranked_services(raw_services, service_list, ranked_metrics=None):
    """Keep only valid service names while preserving order."""
    valid_services = set(service_list or [])
    ranked = []
    if isinstance(raw_services, list):
        for service in raw_services:
            if service in valid_services and service not in ranked:
                ranked.append(service)
    for metric in ranked_metrics or []:
        service = _metric_service_name(metric)
        if service in valid_services and service not in ranked:
            ranked.append(service)
    return ranked


def _run_agentic_loop(
    normal_df,
    anomal_df,
    evidence,
    dataset,
    service_list,
    sli,
    model,
    api_key,
    base_url,
    normal_times=None,
    anomal_times=None,
    enable_trace_context=False,
    trace_summary=None,
    max_steps=MAX_AGENT_STEPS,
):
    """Run a bounded plain-Python agent loop over deterministic RCA tools."""
    toolbox = AgentToolbox(
        normal_df,
        anomal_df,
        evidence,
        trace_summary=trace_summary,
        normal_times=normal_times,
        anomal_times=anomal_times,
    )
    history = []
    agent_steps = []
    seed_context = toolbox.build_seed_context()
    final_parsed = None
    final_response_text = None
    final_error = None

    for step in range(1, max_steps + 1):
        prompt = build_agent_loop_prompt(
            dataset=dataset,
            service_list=service_list,
            sli=sli,
            seed_context=seed_context,
            history=history,
            enable_trace_context=enable_trace_context and bool(trace_summary and trace_summary.get("available", False)),
            max_steps=max_steps,
        )
        result = call_llm_with_metadata(prompt, model, api_key, base_url)
        response_text = result["content"]
        llm_error = result["error"]
        parsed = parse_llm_json_response(response_text)
        action_name = parsed.get("action") if isinstance(parsed, dict) else None
        action_args = parsed.get("args") if isinstance(parsed, dict) else None

        step_record = {
            "step": step,
            "prompt": prompt,
            "llm_response_raw": response_text,
            "parsed_response": parsed,
            "llm_error": llm_error,
        }

        if not isinstance(parsed, dict) or not isinstance(action_name, str):
            step_record["observation"] = {"error": "invalid_action_response"}
            agent_steps.append(step_record)
            final_error = llm_error or "invalid_action_response"
            break

        if action_name == "finish":
            ranked_metrics = _normalize_ranked_metrics(
                (action_args or {}).get("ranked_metrics"),
                toolbox.available_metrics,
            )
            ranked_services = _normalize_ranked_services(
                (action_args or {}).get("ranked_services"),
                toolbox.available_services,
                ranked_metrics=ranked_metrics,
            )
            if ranked_metrics:
                final_parsed = parsed
                final_response_text = response_text
                final_error = llm_error
                step_record["observation"] = {
                    "status": "finish_accepted",
                    "ranked_metric_count": len(ranked_metrics),
                    "ranked_service_count": len(ranked_services),
                }
                agent_steps.append(step_record)
                return {
                    "success": True,
                    "pipeline_mode": "agentic_tool_loop",
                    "seed_context": seed_context,
                    "steps": agent_steps,
                    "final_parsed_response": final_parsed,
                    "final_response_raw": final_response_text,
                    "llm_error": final_error,
                    "ranked_metrics": ranked_metrics,
                    "ranked_services": ranked_services,
                }

            step_record["observation"] = {"error": "finish_missing_valid_metrics"}
            agent_steps.append(step_record)
            final_error = llm_error or "finish_missing_valid_metrics"
            break

        try:
            observation = toolbox.execute(action_name, action_args)
        except Exception as exc:
            observation = {"error": str(exc)}
            step_record["observation"] = observation
            agent_steps.append(step_record)
            final_error = llm_error or str(exc)
            break

        step_record["observation"] = observation
        agent_steps.append(step_record)
        history.append(
            {
                "step": step,
                "action": {"action": action_name, "args": action_args or {}},
                "observation": observation,
            }
        )

    return {
        "success": False,
        "pipeline_mode": "agentic_tool_loop_failed",
        "seed_context": seed_context,
        "steps": agent_steps,
        "final_parsed_response": final_parsed,
        "final_response_raw": final_response_text,
        "llm_error": final_error,
        "ranked_metrics": [],
        "ranked_services": [],
    }


def llm_rca(data, inject_time=None, dataset=None, num_loop=None, sli=None, anomalies=None, **kwargs):
    """LLM-based hypothesis-driven root cause analysis.

    Uses BARO-style z-scores + pattern classification as structured evidence,
    then optionally sends to an LLM for hypothesis-driven reasoning.
    Falls back to z-score ranking if LLM is unavailable.

    Ablation kwargs:
        use_patterns (bool): If False, disables pattern classification and onset
            detection. By default, the prompt also hides z-scores in this mode.
            Default: True.
            Set via kwarg or env var LLM_RCA_USE_PATTERNS=0.
    """
    # Handle multi-source dict input
    trace_summary = None
    metadata = None
    case_dir = kwargs.get("case_dir")
    if isinstance(data, dict):
        metric_df = data["metric"]
        trace_summary = data.get("trace_summary")
        metadata = data.get("metadata")
        case_dir = data.get("case_dir", case_dir)
    else:
        metric_df = data
    case_dir = _infer_case_dir(case_dir, kwargs)

    anomal_times = None
    normal_times = None
    normal_window_minutes = None
    anomaly_window_minutes = None

    # Split normal/anomal periods
    if anomalies is None:
        normal_df = metric_df[metric_df["time"] < inject_time]
        anomal_df = metric_df[metric_df["time"] >= inject_time]
    else:
        normal_df = metric_df.head(anomalies[0])
        anomal_df = metric_df.tail(len(metric_df) - anomalies[0])

    if "time" in anomal_df.columns:
        anomal_times = anomal_df["time"].to_numpy()
    if "time" in normal_df.columns:
        normal_times = normal_df["time"].to_numpy()

    normal_window_minutes, anomaly_window_minutes = _window_minutes_from_raw_times(
        normal_df,
        anomal_df,
        inject_time,
    )

    # Preprocess
    normal_df = preprocess(
        data=normal_df, dataset=dataset, dk_select_useful=kwargs.get("dk_select_useful", False)
    )
    anomal_df = preprocess(
        data=anomal_df, dataset=dataset, dk_select_useful=kwargs.get("dk_select_useful", False)
    )

    # Intersect columns
    intersects = [x for x in normal_df.columns if x in anomal_df.columns]
    metric_cols = [x for x in intersects if "_" in x]
    normal_df = normal_df[metric_cols]
    anomal_df = anomal_df[metric_cols]

    all_metrics = metric_cols

    # Ablation: pattern features can be disabled
    use_patterns = kwargs.get("use_patterns")
    if use_patterns is None:
        use_patterns = _env_flag("LLM_RCA_USE_PATTERNS", default=True)
    include_zscore_in_prompt = kwargs.get("include_zscore_in_prompt")
    if include_zscore_in_prompt is None:
        include_zscore_in_prompt = _env_flag(
            "LLM_RCA_INCLUDE_ZSCORE_IN_PROMPT",
            default=use_patterns,
        )

    enable_trace_context = kwargs.get("enable_trace_context")
    if enable_trace_context is None:
        enable_trace_context = _env_flag("LLM_RCA_ENABLE_TRACE_CONTEXT", default=False)
    agentic_mode = kwargs.get("agentic_mode")
    if agentic_mode is None:
        agentic_mode = _env_flag("LLM_RCA_AGENTIC_MODE", default=False)
    agentic_max_steps = int(kwargs.get("agentic_max_steps") or os.environ.get("LLM_RCA_AGENTIC_MAX_STEPS", MAX_AGENT_STEPS))

    manual_pattern_label_path = (
        kwargs.get("manual_pattern_label_path")
        or os.environ.get("LLM_RCA_MANUAL_PATTERN_SHEET")
    )
    manual_pattern_services = _parse_service_allowlist(
        kwargs.get("manual_pattern_services")
        or os.environ.get("LLM_RCA_MANUAL_PATTERN_SERVICES")
    )
    manual_pattern_info = None
    manual_patterns = None
    pattern_label_context = {
        "mode": "heuristic",
        "manual_metric_count": 0,
        "manual_services": manual_pattern_services or [],
    }
    if use_patterns and manual_pattern_label_path and case_dir:
        manual_pattern_info = load_case_manual_patterns(
            case_dir=case_dir,
            metadata=metadata,
            label_sheet_path=manual_pattern_label_path,
            allowed_services=manual_pattern_services,
        )
        manual_patterns = manual_pattern_info.get("metric_patterns") or {}
        if manual_patterns:
            pattern_label_context = {
                "mode": "hybrid_manual",
                "manual_metric_count": len(manual_patterns),
                "manual_services": manual_pattern_services or [manual_pattern_info.get("service")],
            }

    # Compute evidence
    evidence = compute_metric_evidence(
        normal_df,
        anomal_df,
        inject_time,
        use_patterns=use_patterns,
        anomal_times=anomal_times,
        manual_patterns=manual_patterns,
    )

    # Z-score fallback ranking
    zscore_ranks = [e["metric"] for e in evidence]

    # Try LLM-enhanced ranking
    api_key = kwargs.get("api_key") or os.environ.get("OPENAI_API_KEY") or OPENAI_API_KEY
    model = kwargs.get("model") or os.environ.get("OPENAI_MODEL", "gpt-4o")
    base_url = kwargs.get("base_url") or os.environ.get("OPENAI_BASE_URL")
    step_output_path = kwargs.get("step_output_path") or os.environ.get("LLM_RCA_STEP_OUTPUT_PATH")
    trace_summary_source = None

    metric_services = sorted(set(_metric_service_name(m) for m in all_metrics if "_" in m and _metric_service_name(m)))

    if enable_trace_context and dataset == "aiops2021" and trace_summary is None:
        trace_summary, trace_summary_source = get_aiops2021_trace_summary(
            case_dir=case_dir,
            metadata=metadata,
            source_root=kwargs.get("trace_source_root")
            or os.environ.get("LLM_RCA_TRACE_SOURCE_ROOT")
            or DEFAULT_TRACE_SOURCE_ROOT,
            graph_path=kwargs.get("trace_graph_path")
            or os.environ.get("LLM_RCA_TRACE_GRAPH_PATH")
            or DEFAULT_GRAPH_PATH,
            use_cache=kwargs.get("use_trace_cache", True),
            write_cache=kwargs.get("write_trace_cache", True),
        )
    elif enable_trace_context and dataset in {"re2-ob", "re2-ss", "re2-tt", "re3-ob", "re3-ss", "re3-tt"} and trace_summary is None and case_dir:
        trace_summary, trace_summary_source = get_rcaeval_trace_summary(
            case_dir=case_dir,
            inject_time=inject_time,
            metric_services=set(metric_services),
            normal_window_minutes=normal_window_minutes,
            anomaly_window_minutes=anomaly_window_minutes,
            use_cache=kwargs.get("use_trace_cache", True),
            write_cache=kwargs.get("write_trace_cache", True),
        )
    elif trace_summary is not None:
        trace_summary_source = "provided"

    final_ranks = zscore_ranks  # default fallback
    prompt = None
    response_text = None
    llm_error = None
    llm_ranks = None
    parsed_llm_response = None
    pipeline_mode = "zscore_fallback"
    metric_prompt = None
    metric_response_text = None
    metric_llm_error = None
    metric_llm_ranks = None
    metric_parsed_llm_response = None
    metric_candidate_services = []
    candidate_evidence = None
    fusion_prompt = None
    fusion_response_text = None
    fusion_llm_error = None
    fusion_llm_ranks = None
    fusion_parsed_llm_response = None
    agent_seed_context = None
    agent_steps = []
    agent_final_response_text = None
    agent_final_parsed_response = None
    agent_ranked_services = []
    agent_llm_error = None

    prompt_evidence = _select_prompt_evidence(evidence, top_k=PROMPT_TOP_K)

    if api_key:
        service_list = metric_services

        if agentic_mode:
            agent_result = _run_agentic_loop(
                normal_df=normal_df,
                anomal_df=anomal_df,
                evidence=evidence,
                dataset=dataset,
                service_list=service_list,
                sli=sli,
                model=model,
                api_key=api_key,
                base_url=base_url,
                normal_times=normal_times,
                anomal_times=anomal_times,
                enable_trace_context=enable_trace_context,
                trace_summary=trace_summary,
                max_steps=agentic_max_steps,
            )
            agent_seed_context = agent_result["seed_context"]
            agent_steps = agent_result["steps"]
            agent_final_response_text = agent_result["final_response_raw"]
            agent_final_parsed_response = agent_result["final_parsed_response"]
            agent_ranked_services = agent_result["ranked_services"]
            agent_llm_error = agent_result["llm_error"]

            if agent_result["success"]:
                final_ranks = _merge_rankings(agent_result["ranked_metrics"], [], zscore_ranks)
                pipeline_mode = agent_result["pipeline_mode"]
                prompt = agent_steps[-1]["prompt"] if agent_steps else None
                response_text = agent_final_response_text
                llm_error = agent_llm_error
                llm_ranks = agent_result["ranked_metrics"]
                parsed_llm_response = agent_final_parsed_response
            else:
                pipeline_mode = agent_result["pipeline_mode"]

        if not agentic_mode or not llm_ranks:
            metric_prompt = build_metric_hypothesis_prompt(
                prompt_evidence,
                dataset,
                service_list,
                sli,
                use_patterns=use_patterns,
                include_zscore=include_zscore_in_prompt,
                pattern_label_context=pattern_label_context,
            )
            metric_result = call_llm_with_metadata(metric_prompt, model, api_key, base_url)
            metric_response_text = metric_result["content"]
            metric_llm_error = metric_result["error"]
            metric_parsed_llm_response = parse_llm_json_response(metric_response_text)
            metric_llm_ranks = parse_llm_response(metric_response_text, set(all_metrics))

            if metric_llm_ranks:
                final_ranks = _merge_rankings(metric_llm_ranks, [], zscore_ranks)
                pipeline_mode = "metric_expert_only"

            metric_candidate_services = _extract_candidate_services(
                metric_parsed_llm_response,
                prompt_evidence,
                max_services=MAX_CANDIDATE_SERVICES,
            )
            candidate_evidence = _select_candidate_evidence(
                prompt_evidence,
                metric_candidate_services,
                top_k=PROMPT_TOP_K,
            )

            trace_ready = (
                enable_trace_context
                and trace_summary is not None
                and trace_summary.get("available", False)
                and bool(metric_parsed_llm_response)
                and bool(metric_candidate_services)
            )

            if trace_ready:
                fusion_prompt = build_trace_fusion_prompt(
                    metric_parsed_llm_response,
                    candidate_evidence,
                    dataset,
                    service_list,
                    sli,
                    trace_summary,
                    use_patterns=use_patterns,
                    include_zscore=include_zscore_in_prompt,
                    pattern_label_context=pattern_label_context,
                )
                fusion_result = call_llm_with_metadata(fusion_prompt, model, api_key, base_url)
                fusion_response_text = fusion_result["content"]
                fusion_llm_error = fusion_result["error"]
                fusion_parsed_llm_response = parse_llm_json_response(fusion_response_text)
                fusion_llm_ranks = parse_llm_response(
                    fusion_response_text,
                    {entry["metric"] for entry in candidate_evidence},
                )

                if fusion_llm_ranks:
                    final_ranks = _merge_rankings(fusion_llm_ranks, metric_llm_ranks, zscore_ranks)
                    pipeline_mode = "metric_then_trace_fusion"
                    prompt = fusion_prompt
                    response_text = fusion_response_text
                    llm_error = fusion_llm_error
                    llm_ranks = fusion_llm_ranks
                    parsed_llm_response = fusion_parsed_llm_response
                else:
                    prompt = metric_prompt
                    response_text = metric_response_text
                    llm_error = metric_llm_error
                    llm_ranks = metric_llm_ranks
                    parsed_llm_response = metric_parsed_llm_response
            else:
                prompt = metric_prompt
                response_text = metric_response_text
                llm_error = metric_llm_error
                llm_ranks = metric_llm_ranks
                parsed_llm_response = metric_parsed_llm_response

    _write_step_artifact(
        step_output_path,
        {
            "pipeline_mode": pipeline_mode,
            "dataset": dataset,
            "inject_time": inject_time,
            "sli": sli,
            "use_patterns": use_patterns,
            "include_zscore_in_prompt": include_zscore_in_prompt,
            "enable_trace_context": enable_trace_context,
            "agentic_mode": agentic_mode,
            "agentic_max_steps": agentic_max_steps,
            "manual_pattern_label_path": manual_pattern_label_path,
            "manual_pattern_services": manual_pattern_services,
            "manual_pattern_info": manual_pattern_info,
            "pattern_label_context": pattern_label_context,
            "trace_summary_source": trace_summary_source,
            "normal_rows": int(len(normal_df)),
            "anomal_rows": int(len(anomal_df)),
            "metric_count": int(len(all_metrics)),
            "api_key_configured": bool(api_key),
            "model": model,
            "base_url": base_url,
            "raw_top_evidence": evidence[:PROMPT_TOP_K],
            "top_evidence": prompt_evidence,
            "prompt_evidence": prompt_evidence,
            "metric_candidate_services": metric_candidate_services,
            "metric_candidate_evidence": candidate_evidence,
            "agent_seed_context": agent_seed_context,
            "agent_steps": agent_steps,
            "agent_final_response_raw": agent_final_response_text,
            "agent_final_parsed_response": agent_final_parsed_response,
            "agent_ranked_services": agent_ranked_services,
            "agent_llm_error": agent_llm_error,
            "trace_summary": trace_summary if enable_trace_context else None,
            "zscore_ranks_top_15": zscore_ranks[:PROMPT_TOP_K],
            "metric_prompt": metric_prompt,
            "metric_llm_response_raw": metric_response_text,
            "metric_parsed_llm_response": metric_parsed_llm_response,
            "metric_llm_error": metric_llm_error,
            "metric_llm_ranks": metric_llm_ranks,
            "fusion_prompt": fusion_prompt,
            "fusion_llm_response_raw": fusion_response_text,
            "fusion_parsed_llm_response": fusion_parsed_llm_response,
            "fusion_llm_error": fusion_llm_error,
            "fusion_llm_ranks": fusion_llm_ranks,
            "prompt": prompt,
            "llm_response_raw": response_text,
            "parsed_llm_response": parsed_llm_response,
            "llm_error": llm_error,
            "llm_ranks": llm_ranks,
            "final_ranks_top_15": final_ranks[:15],
        },
    )

    return {
        "node_names": all_metrics,
        "ranks": final_ranks,
        "trace_summary": trace_summary if enable_trace_context else None,
        "parsed_llm_response": parsed_llm_response,
    }
