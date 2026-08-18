"""LLM API client and response parsing."""

import json
import os
import re


def parse_llm_json_response(response_text):
    """Parse the raw JSON object returned by the LLM."""
    if not response_text:
        return None

    try:
        text = response_text.strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            return None
        return parsed
    except (json.JSONDecodeError, TypeError):
        return None


def call_llm_with_metadata(prompt, model, api_key, base_url):
    """Call the LLM and return both content and error metadata."""
    try:
        import openai
    except ImportError:
        return {"content": None, "error": "openai package is not installed"}

    try:
        timeout_seconds = float(os.environ.get("LLM_RCA_OPENAI_TIMEOUT_SECONDS", "90"))
        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        client_kwargs["timeout"] = timeout_seconds

        client = openai.OpenAI(**client_kwargs)
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            timeout=timeout_seconds,
        )
        return {"content": response.choices[0].message.content, "error": None}
    except Exception as exc:
        return {"content": None, "error": str(exc)}


def call_llm(prompt, model, api_key, base_url):
    """Call the LLM via OpenAI-compatible API. Returns response text or None."""
    return call_llm_with_metadata(prompt, model, api_key, base_url)["content"]


def parse_llm_response(response_text, all_metrics):
    """Parse LLM JSON response and validate metric names."""
    parsed = parse_llm_json_response(response_text)
    if not parsed:
        return None

    ranked = parsed.get("ranked_metrics", [])
    if not isinstance(ranked, list) or len(ranked) == 0:
        return None

    valid_ranks = [m for m in ranked if m in all_metrics]
    if len(valid_ranks) == 0:
        return None

    return valid_ranks
