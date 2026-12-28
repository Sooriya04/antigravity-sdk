"""OpenAI-compatible Server-Sent Events (SSE) formatters.

Use case:
Serializes chat completion delta chunks, mid-stream errors, and terminal `[DONE]` frames.

Functions:
- format_sse_chunk(): Formats a single `chat.completion.chunk` SSE frame.
- format_sse_usage_chunk(): Formats the final `usage` SSE frame with empty `choices`.
- format_sse_error(): Formats an OpenAI-compatible SSE error frame.
- format_sse_done(): Emits the terminal `data: [DONE]` frame.
"""

from __future__ import annotations

import json
import time
from typing import Any, Optional


def format_sse_chunk(
    chunk_id: str,
    model: str,
    content: Optional[str] = None,
    role: Optional[str] = None,
    finish_reason: Optional[str] = None,
    created: Optional[int] = None,
    tool_calls: Optional[list[dict[str, Any]]] = None,
) -> str:
    """Format a single OpenAI chat completion chunk as an SSE event line."""
    delta: dict[str, Any] = {}
    if role is not None:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls

    payload = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()) if created is None else created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(payload)}\n\n"


def format_sse_usage_chunk(
    chunk_id: str,
    model: str,
    created: int,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
) -> str:
    """Format a final OpenAI chat completion usage chunk with empty choices."""
    payload = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        },
    }
    return f"data: {json.dumps(payload)}\n\n"


def format_sse_error(
    message: str,
    error_type: str = "server_error",
    code: str = "stream_error",
) -> str:
    """Format an OpenAI-compatible SSE error payload."""
    payload = {
        "error": {
            "message": message,
            "type": error_type,
            "code": code,
        }
    }
    return f"data: {json.dumps(payload)}\n\n"


def format_sse_done() -> str:
    """Terminal OpenAI SSE event line."""
    return "data: [DONE]\n\n"
