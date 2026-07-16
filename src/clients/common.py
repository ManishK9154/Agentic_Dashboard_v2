"""
Shared types for LLM clients.

The whole point of having both an OllamaClient and an OpenAIClient return
the same LLMResponse shape is that later phases (SQL agent, orchestrator)
can call `client.complete_json(...)` without caring which backend they're
talking to. Swapping a task from one model to another becomes a one-line
change, matching the "cheap model switching" architecture discussed earlier.
"""

import json
import re
from dataclasses import dataclass, field


@dataclass
class LLMResponse:
    raw_text: str
    parsed: dict | None       # populated by complete_json, None for complete_text
    model: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    extra: dict = field(default_factory=dict)


_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def strip_json_fences(text: str) -> str:
    """Some models wrap JSON in ```json ... ``` even when told not to.
    Strip fences before parsing so both clients behave the same way.
    """
    return _JSON_FENCE_RE.sub("", text).strip()


def safe_json_parse(text: str) -> dict:
    """Parse model output as JSON, tolerating code fences and leading/trailing
    prose. Raises json.JSONDecodeError (caught by callers as LLMJSONParseError)
    if nothing usable is found.
    """
    cleaned = strip_json_fences(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # last resort: grab the first {...} or [...] block in the text
        match = re.search(r"(\{.*\}|\[.*\])", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(1))
        raise
