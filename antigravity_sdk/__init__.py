"""Antigravity Python SDK & OpenAI Bridge

Unified Python SDK and drop-in OpenAI-compatible server for the Antigravity (agy) agent engine.
"""

from .client import Antigravity, AsyncAntigravity
from .conversation import Conversation, AsyncConversation
from .errors import (
    AgentExecutionError,
    AntigravityError,
    AuthenticationError,
    AuthorizationError,
    BinaryNotFoundError,
    EmptyResponseError,
    InvalidConfigurationError,
    ModelNotFoundError,
    ProcessExitError,
    ProcessStartError,
    ProcessTimeoutError,
    RateLimitError,
    StreamProtocolError,
    UpstreamServiceError,
)
from .types import (
    ChatResponse,
    Event,
    InitEvent,
    ResultEvent,
    TextDeltaEvent,
    ToolCall,
    ToolCallEvent,
    ToolResultEvent,
    Usage,
)

__version__ = "0.1.0"

__all__ = [
    "Antigravity",
    "AsyncAntigravity",
    "Conversation",
    "AsyncConversation",
    "AntigravityError",
    "BinaryNotFoundError",
    "InvalidConfigurationError",
    "ProcessStartError",
    "ProcessTimeoutError",
    "ProcessExitError",
    "AuthenticationError",
    "AuthorizationError",
    "RateLimitError",
    "ModelNotFoundError",
    "UpstreamServiceError",
    "StreamProtocolError",
    "AgentExecutionError",
    "EmptyResponseError",
    "ChatResponse",
    "Usage",
    "ToolCall",
    "Event",
    "InitEvent",
    "TextDeltaEvent",
    "ToolCallEvent",
    "ToolResultEvent",
    "ResultEvent",
]
