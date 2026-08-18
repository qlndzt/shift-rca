"""Prompt construction for LLM-based hypothesis-driven RCA."""

TOP_K_EVIDENCE = 15
MAX_CANDIDATE_SERVICES = 5


def _build_evidence_table_full(top_evidence):
    """Evidence table with pattern and onset columns."""
    table = "| Rank | Metric | Z-Score | Pattern | Onset (s) |\n"
    table += "|------|--------|---------|---------|----------|\n"
    for i, e in enumerate(top_evidence, 1):
        onset_str = f"{e['onset']:.1f}" if e.get("onset") not in (None, float("inf")) else "N/A"
        table += f"| {i} | {e['metric']} | {e['zscore']:.2f} | {e['pattern']} | {onset_str} |\n"
    return table


def _build_evidence_table_zscore_only(top_evidence):
    """Evidence table with z-scores only (no pattern/onset)."""
    table = "| Rank | Metric | Z-Score |\n"
    table += "|------|--------|---------|\n"
    for i, e in enumerate(top_evidence, 1):
        table += f"| {i} | {e['metric']} | {e['zscore']:.2f} |\n"
    return table


def _build_candidate_table_metric_only(top_evidence):
    """Candidate list with metric names only and no rank/score leakage."""
    metrics = sorted(e["metric"] for e in top_evidence)
    table = "| Metric |\n"
    table += "|--------|\n"
    for metric in metrics:
        table += f"| {metric} |\n"
    return table


def _build_metric_table(top_evidence, use_patterns=True, include_zscore=True, unordered_title=False):
    """Render metric evidence using the active ablation mode."""
    if use_patterns:
        heading = (
            f"## Evidence (top {len(top_evidence)} metrics by anomaly z-score)"
            if not unordered_title
            else f"## Candidate Metrics ({len(top_evidence)} shortlisted metrics)"
        )
        table = _build_evidence_table_full(top_evidence)
    elif include_zscore:
        heading = (
            f"## Evidence (top {len(top_evidence)} metrics by anomaly z-score)"
            if not unordered_title
            else f"## Candidate Metrics ({len(top_evidence)} shortlisted metrics)"
        )
        table = _build_evidence_table_zscore_only(top_evidence)
    else:
        heading = f"## Candidate Metrics (unordered shortlist of {len(top_evidence)} anomaly candidates)"
        table = _build_candidate_table_metric_only(top_evidence)
    return heading, table


def _collect_observed_patterns(evidence):
    """Collect the distinct pattern labels that actually appear in the prompt evidence."""
    observed = []
    seen = set()
    for row in evidence or []:
        pattern = row.get("pattern")
        if pattern in (None, ""):
            continue
        label = str(pattern).strip()
        if not label or label in seen:
            continue
        seen.add(label)
        observed.append(label)
    return observed


def _build_pattern_section(use_patterns, pattern_label_context=None, observed_patterns=None):
    """Build a neutral pattern-note block aligned with the actual labels in the prompt."""
    if not use_patterns:
        return ""
    pattern_label_context = pattern_label_context or {}
    observed_patterns = observed_patterns or []
    manual_metric_count = int(pattern_label_context.get("manual_metric_count", 0) or 0)
    manual_services = pattern_label_context.get("manual_services") or []
    observed_line = ""
    if observed_patterns:
        observed_line = f"- Pattern labels shown in this prompt: {', '.join(observed_patterns)}.\n"

    if manual_metric_count > 0:
        services_str = ", ".join(manual_services) if manual_services else "the manually labeled services"
        return f"""
## Pattern Notes
- The Pattern column may mix human-labeled shape descriptions and heuristic summaries.
- Human-labeled patterns are available for services: {services_str}.
- Treat these labels as weak local shape hints for individual metrics, not as fault-type definitions.
- `NORMAL` on one metric does not mean the whole service is normal.
- Do not let pattern labels override stronger evidence from anomaly magnitude, onset timing, or trace propagation.
{observed_line.rstrip()}
"""
    return f"""
## Pattern Notes
- Pattern labels are coarse descriptive summaries of metric shape in this incident.
- They are weak hints, not ground-truth fault definitions.
- Do not let pattern labels override stronger evidence from anomaly magnitude, onset timing, or trace propagation.
{observed_line.rstrip()}
"""


def _build_metric_stage_instructions(use_patterns, include_zscore):
    """Instructions for the stage-1 metric expert."""
    if use_patterns:
        return """1. Identify the most plausible root-cause services using metric names, anomaly magnitude, onset timing, and pattern labels only as supporting hints.
2. Produce up to 5 candidate services. Keep the list short and focused.
3. For each candidate service, cite the strongest supporting metrics from the evidence table.
4. Rank ALL metrics from the evidence table from most likely root cause to least likely."""
    if include_zscore:
        return """1. Identify the most plausible root-cause services using metric names and anomaly strength.
2. Produce up to 5 candidate services. Keep the list short and focused.
3. For each candidate service, cite the strongest supporting metrics from the evidence table.
4. Rank ALL metrics from the evidence table from most likely root cause to least likely."""
    return """1. Identify the most plausible root-cause services using only metric semantics and system context.
2. Produce up to 5 candidate services. Keep the list short and focused.
3. For each candidate service, cite the strongest supporting metrics from the shortlist.
4. Treat the candidate metrics below as unordered.
5. Rank ALL metrics from the shortlist from most likely root cause to least likely."""


def _build_metric_hypothesis_output_schema():
    """JSON schema shown to the metric expert."""
    return """```json
{
  "reasoning": "Brief explanation of the leading metric-only hypothesis",
  "candidate_services": ["service_a", "service_b"],
  "service_hypotheses": [
    {
      "service": "service_a",
      "supporting_metrics": ["metric_1", "metric_2"],
      "hypothesis": "Why this service looks primary",
      "confidence": "high"
    }
  ],
  "metric_evidence_used": ["metric_name_a", "metric_name_b"],
  "ranked_metrics": ["metric_name_1", "metric_name_2", "..."]
}
```"""


def _build_metric_hypothesis_summary(metric_expert_result):
    """Render the stage-1 metric expert output for the fusion judge."""
    if not metric_expert_result:
        return "No metric expert result was available.\n"

    candidate_services = metric_expert_result.get("candidate_services") or []
    service_hypotheses = metric_expert_result.get("service_hypotheses") or []
    ranked_metrics = metric_expert_result.get("ranked_metrics") or []
    reasoning = metric_expert_result.get("reasoning") or "N/A"

    lines = ["## Stage-1 Metric Hypotheses", f"- Metric expert reasoning: {reasoning}"]
    if candidate_services:
        lines.append(f"- Candidate services: {', '.join(candidate_services)}")
    else:
        lines.append("- Candidate services: none returned")

    if service_hypotheses:
        table = "| Service | Confidence | Supporting Metrics | Hypothesis |\n"
        table += "|---------|------------|--------------------|------------|\n"
        for row in service_hypotheses[:MAX_CANDIDATE_SERVICES]:
            service = row.get("service", "unknown")
            confidence = row.get("confidence", "unknown")
            supporting = ", ".join(row.get("supporting_metrics", [])) or "N/A"
            hypothesis = row.get("hypothesis", "N/A")
            table += f"| {service} | {confidence} | {supporting} | {hypothesis} |\n"
        lines.append("")
        lines.append(table.rstrip())

    if ranked_metrics:
        preview = ", ".join(ranked_metrics[:8])
        lines.append("")
        lines.append(f"- Metric expert top metrics: {preview}")

    return "\n".join(lines) + "\n"


def build_metric_hypothesis_prompt(
    evidence,
    dataset,
    service_list,
    sli,
    use_patterns=True,
    include_zscore=True,
    pattern_label_context=None,
):
    """Build the stage-1 metric-only expert prompt."""
    top_evidence = evidence[:TOP_K_EVIDENCE]
    observed_patterns = _collect_observed_patterns(top_evidence)
    evidence_heading, evidence_table = _build_metric_table(
        top_evidence,
        use_patterns=use_patterns,
        include_zscore=include_zscore,
    )
    services_str = ", ".join(sorted(set(service_list))) if service_list else "unknown"
    sli_str = sli if sli else "unknown"
    dataset_str = dataset if dataset else "unknown"
    pattern_section = _build_pattern_section(
        use_patterns,
        pattern_label_context=pattern_label_context,
        observed_patterns=observed_patterns,
    )
    instructions = _build_metric_stage_instructions(use_patterns, include_zscore)

    return f"""You are a Site Reliability Engineer performing root cause analysis on a microservice system.

## Stage
Metric-only hypothesis generation. Use ONLY the metric evidence in this prompt. Do not assume trace or topology evidence.

## System Context
- Dataset: {dataset_str}
- Services: {services_str}
- SLI (Service Level Indicator): {sli_str}
{pattern_section}
## Metric Naming Convention
Metrics follow the pattern: {{service}}_{{metric_type}}
- The substring before the first underscore is the service name.
- The remaining substring is the metric identifier for that service.

{evidence_heading}
{evidence_table}

## Task
{instructions}

Return your analysis as JSON:
{_build_metric_hypothesis_output_schema()}

IMPORTANT:
- candidate_services must use exact service names from the system context when possible.
- service_hypotheses must only mention metrics from the evidence table.
- ranked_metrics must contain EXACT metric names from the evidence table.
- Keep candidate_services focused; do not list more than {MAX_CANDIDATE_SERVICES}.
- Return ONLY the JSON object, no other text."""


def build_trace_fusion_prompt(
    metric_expert_result,
    candidate_evidence,
    dataset,
    service_list,
    sli,
    trace_summary,
    use_patterns=True,
    include_zscore=True,
    pattern_label_context=None,
):
    """Build the stage-2 trace-aware fusion prompt."""
    observed_patterns = _collect_observed_patterns(candidate_evidence)
    evidence_heading, evidence_table = _build_metric_table(
        candidate_evidence,
        use_patterns=use_patterns,
        include_zscore=include_zscore,
        unordered_title=not include_zscore and not use_patterns,
    )
    services_str = ", ".join(sorted(set(service_list))) if service_list else "unknown"
    sli_str = sli if sli else "unknown"
    dataset_str = dataset if dataset else "unknown"
    metric_hypothesis_section = _build_metric_hypothesis_summary(metric_expert_result)
    trace_section, _ = _build_trace_section(trace_summary)
    pattern_section = _build_pattern_section(
        use_patterns,
        pattern_label_context=pattern_label_context,
        observed_patterns=observed_patterns,
    )

    return f"""You are a Site Reliability Engineer performing second-stage root cause analysis on a microservice system.

## Stage
Trace-aware hypothesis verification. Start from the stage-1 metric hypotheses, then use trace evidence to verify, reject, or revise those hypotheses.

## System Context
- Dataset: {dataset_str}
- Services: {services_str}
- SLI (Service Level Indicator): {sli_str}

{pattern_section}

{metric_hypothesis_section}

{evidence_heading}
{evidence_table}

{trace_section}

## Task
1. Start from the metric expert's candidate services and supporting metrics.
2. Use the trace evidence to verify, reject, or revise those hypotheses.
3. Prefer keeping the metric hypothesis if trace evidence is incomplete, weak, or does not directly contradict it.
4. Only revise toward a different service when the trace evidence cites a stronger causal path than the metric hypothesis.
5. Treat sink-only services cautiously. Do not promote a sink above a stronger bridge or local candidate without matching local metrics.
6. Rank ALL metrics from the candidate metric table from most likely root cause to least likely.

Return your analysis as JSON:
```json
{{
  "decision": "keep_metric",
  "reasoning": "Brief explanation of how trace verified or revised the stage-1 hypothesis",
  "confirmed_services": ["service_a"],
  "rejected_services": ["service_b"],
  "revised_services": ["service_c"],
  "metric_evidence_used": ["metric_name_a", "metric_name_b"],
  "trace_evidence_used": {{
    "services": ["service_a", "service_b"],
    "edges": ["service_a->service_b"]
  }},
  "ranked_metrics": ["metric_name_1", "metric_name_2", "..."]
}}
```

IMPORTANT:
- Use the trace section only as verification/revision evidence for the stage-1 hypotheses.
- If trace evidence is inconclusive, keep the metric hypothesis rather than forcing a revision.
- confirmed_services, rejected_services, and revised_services should contain service names, not metric names.
- metric_evidence_used must only mention metrics from the candidate metric table.
- trace_evidence_used must cite exact service names and edge strings from the trace section.
- ranked_metrics must contain EXACT metric names from the candidate metric table.
- Return ONLY the JSON object, no other text."""


def _build_trace_service_table(trace_summary):
    """Render top trace service changes."""
    services = trace_summary.get("top_service_changes", [])
    if not services:
        return "No per-service trace changes were available.\n"

    table = (
        "| Service | Normal Span/min | Anomaly Span/min | Normal p95 (ms) | Anomaly p95 (ms) | "
        "Span Rate Ratio | p95 Ratio |\n"
    )
    table += "|---------|------------------|-------------------|-----------------|------------------|-----------------|-----------|\n"
    for row in services:
        table += (
            f"| {row['service']} | {row['normal_span_rate_per_min'] if row['normal_span_rate_per_min'] is not None else 'N/A'} | "
            f"{row['anomaly_span_rate_per_min'] if row['anomaly_span_rate_per_min'] is not None else 'N/A'} | "
            f"{row['normal_p95_duration_ms'] if row['normal_p95_duration_ms'] is not None else 'N/A'} | "
            f"{row['anomaly_p95_duration_ms'] if row['anomaly_p95_duration_ms'] is not None else 'N/A'} | "
            f"{row['span_rate_ratio'] if row['span_rate_ratio'] is not None else 'N/A'} | "
            f"{row['p95_duration_ratio'] if row['p95_duration_ratio'] is not None else 'N/A'} |\n"
        )
    return table


def _build_trace_edge_table(trace_summary):
    """Render top trace edge changes."""
    edges = trace_summary.get("top_edge_changes", [])
    if not edges:
        return "No per-edge trace changes were available.\n"

    table = (
        "| Edge | Normal Call/min | Anomaly Call/min | Normal p95 (ms) | Anomaly p95 (ms) | "
        "Call Rate Ratio | p95 Ratio |\n"
    )
    table += "|------|------------------|-------------------|-----------------|------------------|-----------------|-----------|\n"
    for row in edges:
        table += (
            f"| {row['edge']} | {row['normal_call_rate_per_min'] if row['normal_call_rate_per_min'] is not None else 'N/A'} | "
            f"{row['anomaly_call_rate_per_min'] if row['anomaly_call_rate_per_min'] is not None else 'N/A'} | "
            f"{row['normal_p95_duration_ms'] if row['normal_p95_duration_ms'] is not None else 'N/A'} | "
            f"{row['anomaly_p95_duration_ms'] if row['anomaly_p95_duration_ms'] is not None else 'N/A'} | "
            f"{row['call_rate_ratio'] if row['call_rate_ratio'] is not None else 'N/A'} | "
            f"{row['p95_duration_ratio'] if row['p95_duration_ratio'] is not None else 'N/A'} |\n"
        )
    return table


def _build_trace_destination_table(trace_summary):
    """Render incoming-edge hotspot summary."""
    destinations = trace_summary.get("top_destination_hotspots", [])
    if not destinations:
        return "No destination hotspot summary was available.\n"

    table = (
        "| Destination | Parents | Incoming Edges | Max Incoming p95 Ratio | "
        "Min Incoming Call Rate Ratio |\n"
    )
    table += "|-------------|---------|----------------|-------------------------|------------------------------|\n"
    for row in destinations:
        parents = ", ".join(row.get("parent_services", [])) or "N/A"
        table += (
            f"| {row['service']} | {parents} | {row['incoming_edge_count']} | "
            f"{row['max_incoming_p95_ratio'] if row['max_incoming_p95_ratio'] is not None else 'N/A'} | "
            f"{row['min_incoming_call_rate_ratio'] if row['min_incoming_call_rate_ratio'] is not None else 'N/A'} |\n"
        )
    return table


def _build_trace_flow_table(trace_summary):
    """Render service-centric incoming/outgoing flow roles."""
    services = trace_summary.get("top_service_flow_roles", [])
    if not services:
        return "No service flow summary was available.\n"

    table = (
        "| Service | Role | Parents | Children | Incoming Score | Outgoing Score | "
        "Local Score | Bridge Score | Sink Score |\n"
    )
    table += "|---------|------|---------|----------|----------------|----------------|-------------|--------------|------------|\n"
    for row in services:
        parents = ", ".join(row.get("parent_services", [])) or "N/A"
        children = ", ".join(row.get("child_services", [])) or "N/A"
        table += (
            f"| {row['service']} | {row['role_hint']} | {parents} | {children} | "
            f"{row['incoming_edge_score'] if row['incoming_edge_score'] is not None else 'N/A'} | "
            f"{row['outgoing_edge_score'] if row['outgoing_edge_score'] is not None else 'N/A'} | "
            f"{row['local_service_score'] if row['local_service_score'] is not None else 'N/A'} | "
            f"{row['bridge_score'] if row['bridge_score'] is not None else 'N/A'} | "
            f"{row['sink_score'] if row['sink_score'] is not None else 'N/A'} |\n"
        )
    return table


def _build_trace_section(trace_summary):
    """Build the optional trace evidence section."""
    if not trace_summary:
        return "", ""

    if not trace_summary.get("available", False):
        reason = trace_summary.get("reason", "Trace evidence was unavailable.")
        return f"## Trace Evidence\n{reason}\n", ""

    services_in_window = ", ".join(trace_summary.get("services_in_window", [])) or "unknown"
    trace_header = (
        "## Trace Evidence\n"
        f"- Trace day: {trace_summary.get('day', 'unknown')}\n"
        f"- Services observed in the trace window: {services_in_window}\n"
        f"- Normal trace window length (minutes): {trace_summary.get('normal_window_minutes', 'unknown')}\n"
        f"- Anomaly trace window length (minutes): {trace_summary.get('anomaly_window_minutes', 'unknown')}\n"
        f"- Selected trace count: {trace_summary.get('selected_trace_count', 'unknown')}\n"
        f"- Selected span count: {trace_summary.get('selected_span_count', 'unknown')}\n\n"
        "### Top Service Changes\n"
        f"{_build_trace_service_table(trace_summary)}\n"
        "### Top Edge Changes\n"
        f"{_build_trace_edge_table(trace_summary)}\n"
        "### Incoming Edge Hotspots\n"
        f"{_build_trace_destination_table(trace_summary)}\n"
        "### Service Flow Roles\n"
        f"{_build_trace_flow_table(trace_summary)}\n"
    )
    instructions = (
        "4. **Use trace propagation evidence when available**: Parent->child edges indicate probable "
        "service-call direction. Prefer services whose own trace spans and outgoing edges become anomalous "
        "before downstream services. Treat missing trace coverage as inconclusive, not as evidence of normality.\n"
        "   - The trace rate ratios are normalized by window length, so compare them as per-minute changes rather than raw counts.\n"
        "   - Ratios above 1 mean the anomaly window is higher than baseline; ratios below 1 mean it dropped during the anomaly window.\n"
        "   - If several independent parents show degraded incoming edges into the same destination service, that destination is a strong bottleneck/root-cause candidate.\n"
        "   - A `bridge` service has both degraded incoming and degraded outgoing edges and is a strong root-cause candidate for mid-tier incidents.\n"
        "   - A `sink` service mainly has degraded incoming edges; it can be a backend root, but do not promote it over a better `bridge` candidate without supporting local metric evidence.\n"
        "   - For front-end or mid-tier incidents, prefer a service whose incoming parent edges degrade and whose outgoing child edges also degrade over a pure downstream bottleneck.\n"
        "5. **Cite the trace evidence you used**: Reference exact service names and `src->dst` edges from the trace section.\n"
    )
    return trace_header, instructions


def build_prompt(
    evidence,
    dataset,
    service_list,
    sli,
    use_patterns=True,
    include_zscore=True,
    trace_summary=None,
):
    """Build a structured prompt for the LLM to perform hypothesis-driven RCA.

    Args:
        use_patterns: If False, omits pattern definitions, pattern/onset columns,
                      and pattern-based reasoning instructions (ablation mode).
        include_zscore: If False, omits z-score from the prompt as well.
    """
    top_evidence = evidence[:TOP_K_EVIDENCE]
    if use_patterns:
        evidence_table = _build_evidence_table_full(top_evidence)
        evidence_heading = f"## Evidence (top {len(top_evidence)} metrics by anomaly z-score)"
    elif include_zscore:
        evidence_table = _build_evidence_table_zscore_only(top_evidence)
        evidence_heading = f"## Evidence (top {len(top_evidence)} metrics by anomaly z-score)"
    else:
        evidence_table = _build_candidate_table_metric_only(top_evidence)
        evidence_heading = (
            f"## Candidate Metrics (unordered shortlist of {len(top_evidence)} anomaly candidates)"
        )

    all_services = sorted(set(service_list)) if service_list else []
    services_str = ", ".join(all_services) if all_services else "unknown"

    sli_str = sli if sli else "unknown"
    dataset_str = dataset if dataset else "unknown"

    # Build pattern definitions section only when patterns are enabled
    if use_patterns:
        pattern_section = _build_pattern_section(
            use_patterns=True,
            pattern_label_context=None,
            observed_patterns=_collect_observed_patterns(top_evidence),
        )
        discrimination_instructions = """1. **Generate hypotheses**: Use metric names, anomaly magnitude, onset timing, and pattern labels only as supporting hints.
2. **Discriminate root cause vs propagated symptoms**: A root-cause service usually has stronger local evidence than downstream services, but a `NORMAL` pattern on one metric does not rule out that service.
3. **Rank all metrics**: Order ALL metrics from most likely root cause to least likely."""
    elif include_zscore:
        pattern_section = ""
        discrimination_instructions = """1. **Identify anomalous services**: Services with high z-scores are more likely to be involved in the fault.
2. **Discriminate root cause vs propagated symptoms**: The root cause metric typically has the highest z-score and belongs to the service where the fault originated. Downstream services may show elevated z-scores due to propagation.
3. **Rank all metrics**: Order ALL metrics from most likely root cause to least likely."""
    else:
        pattern_section = ""
        discrimination_instructions = """1. **Use metric semantics**: Infer which services and metric types most plausibly correspond to the injected fault based on metric names and system context.
2. **Discriminate root cause vs propagated symptoms**: The true root-cause service should have candidate metrics whose names are most consistent with the fault type, while other services may only show secondary effects.
3. **Treat the shortlist as unordered**: The candidate metric list below is not sorted by likelihood and should not be assumed to encode any score ordering.
4. **Rank all metrics**: Order ALL metrics from most likely root cause to least likely."""

    trace_section, trace_instructions = _build_trace_section(trace_summary)
    trace_available = bool(trace_summary)
    if trace_instructions:
        discrimination_instructions = f"{discrimination_instructions}\n{trace_instructions.rstrip()}"

    if trace_available:
        trace_output_section = """"trace_evidence_used": {
    "services": ["service_a", "service_b"],
    "edges": ["service_a->service_b"]
  },"""
        trace_output_instruction = (
            "- If you use trace evidence, cite exact service names and edge strings from the trace section.\n"
        )
    else:
        trace_output_section = """"trace_evidence_used": {
    "services": [],
    "edges": []
  },"""
        trace_output_instruction = (
            "- No trace evidence section was provided, so keep trace_evidence_used empty.\n"
        )

    prompt = f"""You are a Site Reliability Engineer performing root cause analysis on a microservice system.

## System Context
- Dataset: {dataset_str}
- Services: {services_str}
- SLI (Service Level Indicator): {sli_str}
{pattern_section}
## Metric Naming Convention
Metrics follow the pattern: {{service}}_{{metric_type}}
- _cpu: CPU utilization
- _mem: Memory usage
- _load: Request or system load
- _latency: Request latency (p90)
- _error: Error count or error rate
- Other service-specific suffixes can appear and should be treated as telemetry for that service.

{evidence_heading}
{evidence_table}

{trace_section}

## Task
Perform hypothesis-driven root cause analysis:

{discrimination_instructions}

Return your analysis as JSON:
```json
{{
  "reasoning": "Brief explanation of your hypothesis and discrimination logic",
  "metric_evidence_used": ["metric_name_a", "metric_name_b"],
  {trace_output_section}
  "ranked_metrics": ["metric_name_1", "metric_name_2", "..."]
}}
```

IMPORTANT:
- The ranked_metrics list must contain EXACT metric names from the evidence table.
- Include ALL metrics from the evidence table, ranked from most to least likely root cause.
{trace_output_instruction.rstrip()}
- Return ONLY the JSON object, no other text."""

    return prompt
