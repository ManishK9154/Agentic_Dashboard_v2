class LLMCallError(Exception):
    """Raised when a model call fails after retries (network/timeout/API error).
    This is distinct from a content-validation failure -- that's handled by
    the orchestrator's retry/repair logic, not here. This exception means
    the call itself never got a usable response.
    """


class LLMJSONParseError(LLMCallError):
    """Raised when the model's response could not be parsed as JSON at all.
    The orchestrator (later phase) will catch this and decide whether to
    retry with a repair prompt.
    """

    def __init__(self, raw_text: str, original_error: Exception):
        self.raw_text = raw_text
        self.original_error = original_error
        super().__init__(f"Could not parse model response as JSON: {original_error}")
