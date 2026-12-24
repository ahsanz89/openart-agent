class AgentError(Exception):
    """An expected failure with a stable code and a message that is safe to show to users."""

    code = "agent_error"
    retryable = False

    def __init__(self, message: str, code: str | None = None):
        super().__init__(message)
        self.message = message
        if code:
            self.code = code


class InvalidRequest(AgentError):
    code = "invalid_request"


class ModerationRejected(AgentError):
    code = "moderation_rejected"


class ModelUnavailable(AgentError):
    code = "model_unavailable"


class GenerationFailed(AgentError):
    code = "generation_failed"
    retryable = True


class Cancelled(AgentError):
    code = "cancelled"
