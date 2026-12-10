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
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str
    content: Union[str, List[Dict[str, Any]]]


class ResponseMessage(BaseModel):
    role: str = "assistant"
    content: Optional[str] = None
    refusal: Optional[str] = None


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    model: str = "gemini-3.8-flash-high"
    messages: List[ChatMessage]
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    user: Optional[str] = None
    session_id: Optional[str] = None
    prompt_cache_key: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    effort: Optional[str] = None
    cwd: Optional[str] = None
    home: Optional[str] = None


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
