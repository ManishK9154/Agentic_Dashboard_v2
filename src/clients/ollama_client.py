"""
Thin wrapper around the local Ollama server.

Used for exactly one job in this project: per-visual semantic model
filtering. Kept to the same complete_json/complete_text interface as
OpenAIClient so the two are interchangeable -- see common.py.

Same retry philosophy as the OpenAI client: retries here are only for
transient connection issues (e.g. Ollama still loading the model into
VRAM), never for bad content. Content repair is the orchestrator's job.
"""

import time

import httpx
from ollama import Client as _OllamaSDKClient
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from config.settings import settings
from src.clients.common import LLMResponse, safe_json_parse
from src.clients.exceptions import LLMCallError, LLMJSONParseError


_RETRYABLE = (httpx.ConnectError, httpx.TimeoutException, httpx.ReadTimeout)


class OllamaClient:
    def __init__(self, host: str | None = None):
        self._client = _OllamaSDKClient(host=host or settings.ollama_host)

    @retry(
        retry=retry_if_exception_type(_RETRYABLE),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=6),
        reraise=True,
    )
    def _chat(self, model: str, system_prompt: str, user_prompt: str,
              temperature: float, json_mode: bool):
        kwargs = {}
        if json_mode:
            kwargs["format"] = "json"
        return self._client.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options={"temperature": temperature},
            **kwargs,
        )

    def complete_json(self, system_prompt: str, user_prompt: str,
                       model: str | None = None, temperature: float = 0.1) -> LLMResponse:
        model = model or settings.ollama_model
        start = time.perf_counter()
        try:
            response = self._chat(model, system_prompt, user_prompt, temperature, json_mode=True)
        except _RETRYABLE as e:
            raise LLMCallError(
                f"Ollama call failed after retries -- is `ollama serve` running "
                f"and has `{model}` been pulled? ({e})"
            ) from e
        latency_ms = (time.perf_counter() - start) * 1000

        raw_text = response["message"]["content"] or ""
        try:
            parsed = safe_json_parse(raw_text)
        except Exception as e:
            raise LLMJSONParseError(raw_text, e) from e

        return LLMResponse(
            raw_text=raw_text,
            parsed=parsed,
            model=model,
            latency_ms=latency_ms,
            prompt_tokens=response.get("prompt_eval_count"),
            completion_tokens=response.get("eval_count"),
        )

    def complete_text(self, system_prompt: str, user_prompt: str,
                       model: str | None = None, temperature: float = 0.2) -> LLMResponse:
        model = model or settings.ollama_model
        start = time.perf_counter()
        try:
            response = self._chat(model, system_prompt, user_prompt, temperature, json_mode=False)
        except _RETRYABLE as e:
            raise LLMCallError(
                f"Ollama call failed after retries -- is `ollama serve` running "
                f"and has `{model}` been pulled? ({e})"
            ) from e
        latency_ms = (time.perf_counter() - start) * 1000

        raw_text = response["message"]["content"] or ""
        return LLMResponse(
            raw_text=raw_text,
            parsed=None,
            model=model,
            latency_ms=latency_ms,
            prompt_tokens=response.get("prompt_eval_count"),
            completion_tokens=response.get("eval_count"),
        )

    def list_local_models(self) -> list[str]:
        """Used by scripts/verify_setup.py to confirm Ollama is reachable and
        to show which models are actually pulled locally.
        """
        try:
            result = self._client.list()
        except Exception as e:
            raise LLMCallError(f"Could not reach Ollama at {settings.ollama_host}: {e}") from e
        return sorted(m["model"] for m in result.get("models", []))
