"""Prompt builders for the plain-Python agentic RCA loop."""

from __future__ import annotations

import json


def _json_block(payload):
    """Pretty-print a JSON payload for prompt inclusion."""
    return json.dumps(payload, indent=2, ensure_ascii=True)


def _build_tool_spec(enable_trace_context):
    """Describe the bounded tool interface available to the agent."""
    tools = [
        {
            "name": "inspect_service_summary",
            "purpose": "Inspect service-level summaries aggregated from all metric evidence.",
            "args": {"services": ["optional_service_name"], "limit": "optional_int<=8"},
        },
        {
            "name": "search_metrics",
            "purpose": "Search top evidence metrics, optionally filtered by service or metric keyword.",
            "args": {"service": "optional_service_name", "keyword": "optional_string", "limit": "optional_int<=8"},
        },
        {
            "name": "inspect_metric_features",
            "purpose": "Compute anomaly profiles from raw metric windows: baseline/anomaly level, change, onset, duration, variance, slope, and pattern.",
            "args": {"metrics": ["metric_name_a", "metric_name_b"]},
        },
        {
            "name": "inspect_metric_series",
            "purpose": "Inspect compact raw-series snapshots for up to 8 metrics.",
            "args": {"metrics": ["metric_name_a"], "max_points": "optional_int<=12"},
        },
    ]
    if enable_trace_context:
        tools.append(
            {
                "name": "inspect_trace_context",
                "purpose": "Inspect trace evidence filtered to the requested services.",
                "args": {"services": ["optional_service_name"], "limit": "optional_int<=8"},
            }
        )
    return tools


def build_agent_loop_prompt(
    dataset,
    service_list,
    sli,
    seed_context,
    history,
    enable_trace_context=False,
    max_steps=6,
):
    """Build one controller prompt for the next agent action."""
    services_str = ", ".join(sorted(set(service_list))) if service_list else "unknown"
    sli_str = sli if sli else "unknown"
    dataset_str = dataset if dataset else "unknown"
    tool_spec = _build_tool_spec(enable_trace_context)
    history_block = "No previous actions.\n"
    if history:
        rendered_steps = []
        for row in history:
            rendered_steps.append(
                "Step {step}\nAction:\n{action}\nObservation:\n{observation}".format(
                    step=row["step"],
                    action=_json_block(row["action"]),
                    observation=_json_block(row["observation"]),
                )
            )
        history_block = "\n\n".join(rendered_steps)

    return f"""You are an RCA agent controller. Your job is to investigate the incident by choosing one deterministic tool action at a time, then finish with a ranked answer.

## Incident Context
- Dataset: {dataset_str}
- Services: {services_str}
- SLI: {sli_str}
- Trace context enabled: {bool(enable_trace_context)}
- Maximum remaining tool steps: {max_steps - len(history)}

## Initial Seed Context
{_json_block(seed_context)}

## Available Tool Actions
{_json_block(tool_spec)}

## Previous Investigation History
{history_block}

## Rules
1. Choose exactly one action per turn.
2. Use tools to inspect evidence before finishing.
3. Prefer targeted requests over broad dumps.
4. If trace context is unavailable or weak, do not force trace-based conclusions.
5. Finish only when you have enough evidence to rank services and metrics.
6. `ranked_metrics` in the final answer must use exact metric names from the incident.
7. `ranked_services` should list the service hypotheses in order.
8. The initial candidate lists and service summaries are unordered hints, not severity rankings.
9. Do not assume the first service or metric shown is the strongest without additional tool inspection.

Return ONLY one JSON object in one of these forms.

Tool action:
```json
{{
  "thought": "brief reason for the next investigation step",
  "action": "inspect_service_summary",
  "args": {{"services": ["svcA"]}}
}}
```

Finish action:
```json
{{
  "thought": "brief reason why the investigation is sufficient",
  "action": "finish",
  "args": {{
    "reasoning": "final concise RCA explanation",
    "ranked_services": ["service_a", "service_b"],
    "ranked_metrics": ["metric_a", "metric_b", "metric_c"],
    "evidence_used": {{
      "metrics": ["metric_a", "metric_b"],
      "services": ["service_a", "service_b"],
      "edges": ["service_a->service_b"]
    }}
  }}
}}
```"""
