"""
Thin wrapper around the OpenAI SDK.

Used by: the orchestrator (planning + finalize calls) and the SQL
generation agent. Kept deliberately dumb -- it does NOT retry on bad
content (that's the orchestrator's job, since only the orchestrator knows
whether a retry, a repair prompt, or a fallback is the right response to a
given failure). It DOES retry on transient network/rate-limit errors,
since those are not content problems and always worth a couple of retries.
"""

import time

from openai import OpenAI, APIConnectionError, APITimeoutError, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from config.settings import settings
from src.clients.common import LLMResponse, safe_json_parse
from src.clients.exceptions import LLMCallError, LLMJSONParseError


_RETRYABLE = (APIConnectionError, APITimeoutError, RateLimitError)


class OpenAIClient:
    def __init__(self, api_key: str | None = None):
        key = api_key or settings.openai_api_key
        if not key:
            raise LLMCallError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in."
            )
        self._client = OpenAI(api_key=key)

    @retry(
        retry=retry_if_exception_type(_RETRYABLE),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def _chat(self, model: str, system_prompt: str, user_prompt: str,
              temperature: float, json_mode: bool):
        kwargs = {}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        return self._client.chat.completions.create(
            model=model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            **kwargs,
        )

    def complete_json(self, system_prompt: str, user_prompt: str,
                       model: str | None = None, temperature: float = 0.1) -> LLMResponse:
        """Call the model expecting a JSON object back. Raises LLMJSONParseError
        if the response can't be parsed -- callers (orchestrator) decide what
        to do about that (repair retry, fallback, etc).
        """
        model = model or settings.openai_model_orchestrator
        start = time.perf_counter()
        try:
            completion = self._chat(model, system_prompt, user_prompt, temperature, json_mode=True)
        except _RETRYABLE as e:
            raise LLMCallError(f"OpenAI call failed after retries: {e}") from e
        latency_ms = (time.perf_counter() - start) * 1000

        raw_text = completion.choices[0].message.content or ""
        try:
            parsed = safe_json_parse(raw_text)
        except Exception as e:
            raise LLMJSONParseError(raw_text, e) from e

        usage = completion.usage
        return LLMResponse(
            raw_text=raw_text,
            parsed=parsed,
            model=model,
            latency_ms=latency_ms,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
        )

    def complete_text(self, system_prompt: str, user_prompt: str,
                       model: str | None = None, temperature: float = 0.3) -> LLMResponse:
        """Plain-text completion, e.g. for a templated fallback narrative
        that doesn't need structured output.
        """
        model = model or settings.openai_model_orchestrator
        start = time.perf_counter()
        try:
            completion = self._chat(model, system_prompt, user_prompt, temperature, json_mode=False)
        except _RETRYABLE as e:
            raise LLMCallError(f"OpenAI call failed after retries: {e}") from e
        latency_ms = (time.perf_counter() - start) * 1000

        raw_text = completion.choices[0].message.content or ""
        usage = completion.usage
        return LLMResponse(
            raw_text=raw_text,
            parsed=None,
            model=model,
            latency_ms=latency_ms,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
        )

    def list_models(self) -> list[str]:
        """Used by scripts/verify_setup.py to confirm the API key works and
        to show which exact model names are available to this account --
        useful since exact model id strings can vary/change.
        """
        try:
            models = self._client.models.list()
        except Exception as e:
            raise LLMCallError(f"Could not list OpenAI models: {e}") from e
        return sorted(m.id for m in models.data)
