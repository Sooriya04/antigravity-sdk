"""Typed exception hierarchy separating safe public messages from internal diagnostics.

Use case:
Provides structured errors for agy subprocesses and OpenAI-compatible bridge responses.

Classes:
- AntigravityError: Base exception with `public_message`, `detail`, and `to_openai_error()`.
- ProcessExitError / AuthenticationError / RateLimitError / ModelNotFoundError: Classified CLI exits.
- classify_process_exit(): Maps raw subprocess stderr into typed exceptions.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Sequence


class AntigravityError(Exception):
    """Base exception for all Antigravity SDK and bridge errors."""

    http_status: int = 500
    error_type: str = "api_error"
    error_code: str = "antigravity_error"
    default_public_message: Optional[str] = None

    def __init__(
        self,
        message: str,
        *,
        public_message: Optional[str] = None,
        detail: Optional[str] = None,
        hint: Optional[str] = None,
        conversation_id: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail if detail is not None else message
        if public_message is not None:
            self.public_message = public_message
        elif self.default_public_message is not None:
            self.public_message = self.default_public_message
        else:
            self.public_message = message
        self.hint = hint
        self.conversation_id = conversation_id

    def to_openai_error(self) -> Dict[str, Any]:
        """Serialize this error in OpenAI-compatible JSON error format."""
        return {
            "error": {
                "message": self.public_message,
                "type": self.error_type,
                "code": self.error_code,
            }
        }


class BinaryNotFoundError(AntigravityError, FileNotFoundError):
    """Raised when the `agy` CLI executable cannot be located or executed."""

    http_status = 503
    error_type = "service_unavailable"
    error_code = "binary_not_found"
    default_public_message = "Antigravity CLI service is unavailable on this server."

    def __init__(
        self,
        message: str = "Could not find 'agy' executable in PATH or standard directories.",
        *,
        searched_paths: Optional[Sequence[str]] = None,
        public_message: Optional[str] = None,
        detail: Optional[str] = None,
        hint: Optional[str] = "Install the Antigravity CLI (`agy`) or pass `agy_path=` explicitly.",
    ) -> None:
        super().__init__(message, public_message=public_message, detail=detail, hint=hint)
        self.searched_paths = list(searched_paths or ())


class InvalidConfigurationError(AntigravityError, ValueError):
    """Raised when client or request configuration (e.g. cwd, add_dirs, timeout) is invalid."""

    http_status = 400
    error_type = "invalid_request_error"
    error_code = "invalid_configuration"
    default_public_message = "Invalid server or request configuration."


class UnsupportedParameterError(InvalidConfigurationError):
    """Raised when an unsupported OpenAI request parameter is supplied."""

    http_status = 400
    error_type = "invalid_request_error"
    error_code = "unsupported_parameter"
    default_public_message = None

    def __init__(self, message: str, **kwargs: Any) -> None:
        super().__init__(message, public_message=message, **kwargs)


class ProcessStartError(AntigravityError):
    """Raised when spawning the `agy` subprocess fails."""

    http_status = 502
    error_type = "server_error"
    error_code = "process_start_failed"
    default_public_message = "Failed to start the underlying agent process."


class ProcessTimeoutError(AntigravityError, TimeoutError):
    """Raised when `agy` exceeds the configured timeout while streaming or running."""

    http_status = 504
    error_type = "timeout_error"
    error_code = "process_timeout"
    default_public_message = "The request timed out while waiting for the agent."

    def __init__(
        self,
        message: str,
        *,
        timeout_seconds: float,
        conversation_id: Optional[str] = None,
        public_message: Optional[str] = None,
        detail: Optional[str] = None,
        hint: Optional[str] = "Increase `AGY_TIMEOUT` or pass a higher timeout.",
    ) -> None:
        super().__init__(
            message,
            public_message=public_message,
            detail=detail,
            hint=hint,
            conversation_id=conversation_id,
        )
        self.timeout_seconds = timeout_seconds


class ProcessExitError(AntigravityError, RuntimeError):
    """Raised when `agy` exits with a non-zero status code."""

    http_status = 502
    error_type = "server_error"
    error_code = "process_exit_error"
    default_public_message = "The underlying agent process exited unexpectedly."

    def __init__(
        self,
        message: str,
        *,
        returncode: int,
        stderr: str = "",
        conversation_id: Optional[str] = None,
        public_message: Optional[str] = None,
        detail: Optional[str] = None,
        hint: Optional[str] = None,
    ) -> None:
        super().__init__(
            message,
            public_message=public_message,
            detail=detail if detail is not None else (stderr or message),
            hint=hint,
            conversation_id=conversation_id,
        )
        self.returncode = returncode
        self.stderr = stderr


class AuthenticationError(ProcessExitError):
    """Raised when `agy` fails due to missing or expired authentication."""

    http_status = 401
    error_type = "authentication_error"
    error_code = "authentication_failed"
    default_public_message = "Antigravity CLI is not signed in. Run 'agy' to sign in."


class AuthorizationError(ProcessExitError):
    """Raised when `agy` fails due to explicit permission or access denial."""

    http_status = 403
    error_type = "permission_error"
    error_code = "authorization_failed"
    default_public_message = "Upstream authorization failed. Permission denied."


class RateLimitError(ProcessExitError):
    """Raised when `agy` fails due to upstream rate limits or quota exhaustion."""

    http_status = 429
    error_type = "rate_limit_error"
    error_code = "rate_limit_exceeded"
    default_public_message = "Upstream rate limit or quota exceeded (429). Please retry later."


class ModelNotFoundError(ProcessExitError):
    """Raised when `agy` rejects the requested model name."""

    http_status = 404
    error_type = "invalid_request_error"
    error_code = "model_not_found"
    default_public_message = "The requested model is unavailable or not found."


class UpstreamServiceError(ProcessExitError):
    """Raised when `agy` fails due to upstream network or gateway errors."""

    http_status = 502
    error_type = "server_error"
    error_code = "upstream_error"
    default_public_message = "Upstream service unavailable or network failure."


class StreamProtocolError(AntigravityError):
    """Raised when `agy` emits malformed or oversized stream output."""

    http_status = 502
    error_type = "server_error"
    error_code = "stream_protocol_error"
    default_public_message = "Received malformed output from the underlying agent stream."


class AgentExecutionError(AntigravityError):
    """Raised when `agy` completes with a non-SUCCESS result status."""

    http_status = 502
    error_type = "server_error"
    error_code = "agent_execution_error"
    default_public_message = "The agent failed to complete the request."

    def __init__(
        self,
        message: str,
        *,
        status: str,
        conversation_id: Optional[str] = None,
        response: str = "",
        public_message: Optional[str] = None,
        detail: Optional[str] = None,
        hint: Optional[str] = None,
    ) -> None:
        super().__init__(
            message,
            public_message=public_message,
            detail=detail,
            hint=hint,
            conversation_id=conversation_id,
        )
        self.status = status
        self.response = response


class EmptyResponseError(AntigravityError):
    """Raised when a turn finishes without producing any response text."""

    http_status = 502
    error_type = "server_error"
    error_code = "empty_response"
    default_public_message = "The agent returned an empty response."


_AUTH_ERROR_TOKENS = (
    "unauthorized",
    "auth failed",
    "authentication",
    "not logged in",
    "not signed in",
    "please sign in",
    "please login",
    "please log in",
    "sign in",
    "invalid api key",
    "unauthenticated",
)
_HTTP_401_RE = re.compile(r"\b401\b")


def is_auth_error_text(text: str) -> bool:
    """Return True when CLI output or error text indicates an unauthenticated session."""
    lower = text.lower()
    return any(tok in lower for tok in _AUTH_ERROR_TOKENS) or bool(_HTTP_401_RE.search(lower))


def classify_result_error(
    status: str,
    *,
    response: str = "",
    raw: Optional[Dict[str, Any]] = None,
    conversation_id: Optional[str] = None,
) -> AntigravityError:
    """Map a non-SUCCESS agy ResultEvent to AuthenticationError or AgentExecutionError."""
    candidates = [response]
    if isinstance(raw, dict):
        res = raw.get("result")
        if isinstance(res, dict):
            for key in ("error", "message", "response"):
                val = res.get(key)
                if isinstance(val, str) and val:
                    candidates.append(val)
        for key in ("error", "message"):
            val = raw.get(key)
            if isinstance(val, str) and val:
                candidates.append(val)
    combined = "\n".join(c.strip() for c in candidates if c and c.strip())
    if combined and is_auth_error_text(combined):
        return AuthenticationError(
            f"agy turn failed due to missing authentication: {combined}",
            returncode=1,
            stderr=combined,
            conversation_id=conversation_id,
            hint="Run 'agy' to sign in.",
        )
    return AgentExecutionError(
        f"agy turn failed with status '{status}'",
        status=status,
        conversation_id=conversation_id,
        response=response,
        detail=combined or None,
    )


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

    if is_auth_error_text(lower):
        return AuthenticationError(
            msg,
            returncode=returncode,
            stderr=cleaned,
            conversation_id=conversation_id,
            hint="Run 'agy' to sign in.",
        )

    if any(tok in lower for tok in ("permission denied", "access denied", "forbidden", "403")):
        return AuthorizationError(
            msg,
            returncode=returncode,
            stderr=cleaned,
            conversation_id=conversation_id,
            hint="Verify your account permissions for the requested resource or model.",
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

    if any(
        tok in lower
        for tok in (
            "connection reset",
            "connection refused",
            "econnrefused",
            "econnreset",
            "name or service not known",
            "temporary failure in name resolution",
            "dns resolution",
            "getaddrinfo failed",
            "service unavailable",
            "bad gateway",
            "gateway timeout",
            "upstream error",
            "upstream connect error",
            "http 502",
            "http 503",
            "http 504",
        )
    ):
        return UpstreamServiceError(
            msg,
            returncode=returncode,
            stderr=cleaned,
            conversation_id=conversation_id,
            hint="Check network connectivity and upstream service status, then retry.",
        )

    return ProcessExitError(
        msg,
        returncode=returncode,
        stderr=cleaned,
        conversation_id=conversation_id,
    )
