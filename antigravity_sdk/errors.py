"""Typed exception hierarchy for the Antigravity SDK and OpenAI Bridge."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence


class AntigravityError(Exception):
    """Base exception for all Antigravity SDK and bridge errors."""

    http_status: int = 500
    error_type: str = "api_error"
    error_code: str = "antigravity_error"

    def __init__(
        self,
        message: str,
        *,
        hint: Optional[str] = None,
        conversation_id: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.conversation_id = conversation_id

    def to_openai_error(self) -> Dict[str, Any]:
        """Serialize this error in OpenAI-compatible JSON error format."""
        return {
            "error": {
                "message": self.message,
                "type": self.error_type,
                "code": self.error_code,
            }
        }


class BinaryNotFoundError(AntigravityError, FileNotFoundError):
    """Raised when the `agy` CLI executable cannot be located or executed."""

    http_status = 503
    error_type = "service_unavailable"
    error_code = "binary_not_found"

    def __init__(
        self,
        message: str = "Could not find 'agy' executable in PATH or standard directories.",
        *,
        searched_paths: Optional[Sequence[str]] = None,
        hint: Optional[str] = "Install the Antigravity CLI (`agy`) or pass `agy_path=` explicitly.",
    ) -> None:
        super().__init__(message, hint=hint)
        self.searched_paths = list(searched_paths or ())


class InvalidConfigurationError(AntigravityError, ValueError):
    """Raised when client or request configuration (e.g. cwd, add_dirs, timeout) is invalid."""

    http_status = 400
    error_type = "invalid_request_error"
    error_code = "invalid_configuration"


class UnsupportedParameterError(InvalidConfigurationError):
    """Raised when an unsupported OpenAI request parameter is supplied."""

    http_status = 400
    error_type = "invalid_request_error"
    error_code = "unsupported_parameter"


class ProcessStartError(AntigravityError):
    """Raised when spawning the `agy` subprocess fails."""

    http_status = 502
    error_type = "server_error"
    error_code = "process_start_failed"


class ProcessTimeoutError(AntigravityError, TimeoutError):
    """Raised when `agy` exceeds the configured timeout while streaming or running."""

    http_status = 504
    error_type = "timeout_error"
    error_code = "process_timeout"

    def __init__(
        self,
        message: str,
        *,
        timeout_seconds: float,
        conversation_id: Optional[str] = None,
        hint: Optional[str] = "Increase `AGY_TIMEOUT` or pass a higher timeout.",
    ) -> None:
        super().__init__(message, hint=hint, conversation_id=conversation_id)
        self.timeout_seconds = timeout_seconds


class ProcessExitError(AntigravityError, RuntimeError):
    """Raised when `agy` exits with a non-zero status code."""

    http_status = 502
    error_type = "server_error"
    error_code = "process_exit_error"

    def __init__(
        self,
        message: str,
        *,
        returncode: int,
        stderr: str = "",
        conversation_id: Optional[str] = None,
        hint: Optional[str] = None,
    ) -> None:
        super().__init__(message, hint=hint, conversation_id=conversation_id)
        self.returncode = returncode
        self.stderr = stderr


class AuthenticationError(ProcessExitError):
    """Raised when `agy` fails due to missing or expired authentication."""

    http_status = 401
    error_type = "authentication_error"
    error_code = "authentication_failed"


class RateLimitError(ProcessExitError):
    """Raised when `agy` fails due to upstream rate limits or quota exhaustion."""

    http_status = 429
    error_type = "rate_limit_error"
    error_code = "rate_limit_exceeded"


class ModelNotFoundError(ProcessExitError):
    """Raised when `agy` rejects the requested model name."""

    http_status = 404
    error_type = "invalid_request_error"
    error_code = "model_not_found"


class StreamProtocolError(AntigravityError):
    """Raised when `agy` emits malformed or oversized stream output."""

    http_status = 502
    error_type = "server_error"
    error_code = "stream_protocol_error"


class AgentExecutionError(AntigravityError):
    """Raised when `agy` completes with a non-SUCCESS result status."""

    http_status = 502
    error_type = "server_error"
    error_code = "agent_execution_error"

    def __init__(
        self,
        message: str,
        *,
        status: str,
        conversation_id: Optional[str] = None,
        response: str = "",
        hint: Optional[str] = None,
    ) -> None:
        super().__init__(message, hint=hint, conversation_id=conversation_id)
        self.status = status
        self.response = response


class EmptyResponseError(AntigravityError):
    """Raised when a turn finishes without producing any response text."""

    http_status = 502
    error_type = "server_error"
    error_code = "empty_response"


def classify_process_exit(
    returncode: int,
    stderr: str,
    *,
    conversation_id: Optional[str] = None,
    command: str = "agy",
) -> ProcessExitError:
    """Inspect `stderr` and return the most specific `ProcessExitError` subclass."""
    cleaned = stderr.strip()
    lower = cleaned.lower()
    msg = f"{command} exited with code {returncode}: {cleaned or 'unknown error'}"

    if any(tok in lower for tok in ("unauthorized", "auth failed", "authentication", "not logged in", "login", "invalid api key", "401")):
        return AuthenticationError(
            msg,
            returncode=returncode,
            stderr=cleaned,
            conversation_id=conversation_id,
            hint="Run `agy` interactively or re-authenticate your Antigravity session.",
        )

    if any(tok in lower for tok in ("rate limit", "too many requests", "quota", "429", "resource exhausted")):
        return RateLimitError(
            msg,
            returncode=returncode,
            stderr=cleaned,
            conversation_id=conversation_id,
            hint="Wait before retrying or switch to another model.",
        )

    if any(tok in lower for tok in ("model not found", "unknown model", "invalid model", "unsupported model")):
        return ModelNotFoundError(
            msg,
            returncode=returncode,
            stderr=cleaned,
            conversation_id=conversation_id,
            hint="Run `agy-sdk models` to list available model names.",
        )

    return ProcessExitError(
        msg,
        returncode=returncode,
        stderr=cleaned,
        conversation_id=conversation_id,
    )
