"""Pydantic schemas for OpenAI-compatible bridge requests and responses.

Use case:
Validates incoming `/v1/chat/completions` requests and serializes `/v1/models` and completion responses.

Classes:
- ChatCompletionRequest / StreamOptions: Request payload schemas.
- ChatCompletionResponse / ResponseMessage: Assistant completion response schemas.
- ModelCard / ModelListResponse / UsageInfo: Model listing and token usage schemas.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field, model_serializer


class ChatMessage(BaseModel):
    role: str
    content: Optional[Union[str, List[Dict[str, Any]]]] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None


class ResponseMessage(BaseModel):
    role: str = "assistant"
    content: Optional[str] = None
    refusal: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None

    @model_serializer(mode="wrap")
    def _omit_null_tool_calls(self, handler):
        data = handler(self)
        if data.get("tool_calls") is None:
            data.pop("tool_calls", None)
        return data


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    model: str = "gemini-4-hydrogen-high"
    messages: List[ChatMessage]
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    user: Optional[str] = None
    session_id: Optional[str] = None
    prompt_cache_key: Optional[str] = None
    effort: Optional[str] = None
    cwd: Optional[str] = None
    home: Optional[str] = None
    # Unsupported OpenAI parameters accepted only to return explicit 400 errors
    temperature: Optional[Any] = None
    max_tokens: Optional[Any] = None
    max_completion_tokens: Optional[Any] = None
    top_p: Optional[Any] = None
    stop: Optional[Any] = None
    n: Optional[Any] = None
    seed: Optional[Any] = None
    presence_penalty: Optional[Any] = None
    frequency_penalty: Optional[Any] = None
    response_format: Optional[Any] = None
    tools: Optional[Any] = None
    tool_choice: Optional[Any] = None
    parallel_tool_calls: Optional[Any] = None


class ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "antigravity"


class ModelListResponse(BaseModel):
    object: str = "list"
    data: List[ModelCard]


class ChatCompletionResponseChoice(BaseModel):
    index: int = 0
    message: ResponseMessage
    finish_reason: str = "stop"


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatCompletionResponseChoice]
    usage: UsageInfo
