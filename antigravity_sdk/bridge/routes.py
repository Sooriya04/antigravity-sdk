from __future__ import annotations

import logging
import time
import uuid
from typing import AsyncGenerator, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..client import AsyncAntigravity
from ..types import ResultEvent, TextDeltaEvent
from .models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    ModelCard,
    ModelListResponse,
    UsageInfo,
)
from .sse import format_sse_chunk, format_sse_done

logger = logging.getLogger("antigravity.bridge.routes")
router = APIRouter()

# Global client instance
_client: Optional[AsyncAntigravity] = None

# Active session map: client user/session_id -> agy conversation_id
_session_map: Dict[str, str] = {}


def get_client() -> AsyncAntigravity:
    global _client
    if _client is None:
        _client = AsyncAntigravity()
    return _client


def clean_model_name(model_name: str) -> str:
    """Strip provider prefixes such as 'antigravity/' or 'ag/'."""
    cleaned = model_name
    for prefix in ("antigravity/", "ag/", "google/"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):]
    if cleaned in ("auto", "default", "standard"):
        return "gemini-3.8-flash-high"
    return cleaned


def extract_prompt_and_conversation(
    req: ChatCompletionRequest,
    headers: Dict[str, str],
) -> tuple[str, Optional[str]]:
    """Determine the prompt string and conversation ID from OpenAI request messages and headers."""
    # Check headers or user field for conversation id
    conv_id = (
        headers.get("x-conversation-id")
        or req.user
    )

    if conv_id and conv_id in _session_map:
        target_conv_id = _session_map[conv_id]
    elif conv_id:
        target_conv_id = conv_id
        _session_map[conv_id] = conv_id
    else:
        target_conv_id = None

    # Extract prompt
    if not req.messages:
        raise HTTPException(status_code=400, detail="Messages array cannot be empty")

    if target_conv_id:
        # We already have an agy conversation session, so only the last user message is needed
        last_msg = req.messages[-1]
        prompt = last_msg.content if isinstance(last_msg.content, str) else str(last_msg.content)
    else:
        # If single message, use it directly
        if len(req.messages) == 1:
            content = req.messages[0].content
            prompt = content if isinstance(content, str) else str(content)
        else:
            # Build conversation transcript for initial turn
            parts = []
            for msg in req.messages:
                role = msg.role.capitalize()
                content = msg.content if isinstance(msg.content, str) else str(msg.content)
                parts.append(f"{role}: {content}")
            prompt = "\n".join(parts)

    return prompt, target_conv_id


@router.get("/v1/models", response_model=ModelListResponse)
async def list_models():
    """List supported models for OpenAI compatibility."""
    client = get_client()
    try:
        raw_models = await client.list_models()
    except Exception as exc:
        logger.warning("Failed to fetch models from agy, using defaults: %s", exc)
        raw_models = [
            "gemini-3.8-flash-high",
            "gemini-3.8-flash-medium",
            "gemini-3.8-flash-low",
            "claude-sonnet-4-6",
            "claude-opus-4-6-thinking",
            "gpt-oss-120b-medium",
        ]

    cards: List[ModelCard] = []
    # Add bare names and prefixed names
    for m in raw_models:
        cards.append(ModelCard(id=m))
        cards.append(ModelCard(id=f"antigravity/{m}"))
        cards.append(ModelCard(id=f"ag/{m}"))

    cards.append(ModelCard(id="antigravity/auto"))
    cards.append(ModelCard(id="ag/auto"))

    return ModelListResponse(data=cards)


@router.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest, request: Request):
    """OpenAI-compatible chat completion endpoint supporting both SSE streaming and blocking JSON."""
    client = get_client()
    model = clean_model_name(req.model)
    prompt, conv_id = extract_prompt_and_conversation(req, dict(request.headers))

    chat_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

    if req.stream:
        async def event_generator() -> AsyncGenerator[str, None]:
            active_conv_id = conv_id
            try:
                async for event in client.stream_events(
                    prompt=prompt,
                    conversation_id=active_conv_id,
                    model=model,
                    cwd=req.cwd,
                    effort=req.effort,
                ):
                    if event.conversation_id and not active_conv_id:
                        active_conv_id = event.conversation_id
                        if req.user:
                            _session_map[req.user] = active_conv_id

                    if isinstance(event, TextDeltaEvent):
                        yield format_sse_chunk(
                            chunk_id=chat_id,
                            model=req.model,
                            content=event.text,
                        )
                    elif isinstance(event, ResultEvent):
                        yield format_sse_chunk(
                            chunk_id=chat_id,
                            model=req.model,
                            finish_reason="stop",
                        )
                        yield format_sse_done()
            except Exception as e:
                logger.error("Error during streaming: %s", e, exc_info=True)
                yield format_sse_chunk(
                    chunk_id=chat_id,
                    model=req.model,
                    content=f"\n[Error: {str(e)}]",
                    finish_reason="error",
                )
                yield format_sse_done()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # Non-streaming response
    resp = await client.chat(
        prompt=prompt,
        conversation_id=conv_id,
        model=model,
        cwd=req.cwd,
        effort=req.effort,
    )

    if resp.conversation_id and req.user:
        _session_map[req.user] = resp.conversation_id

    return ChatCompletionResponse(
        id=chat_id,
        model=req.model,
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=ChatMessage(role="assistant", content=resp.text),
                finish_reason="stop",
            )
        ],
        usage=UsageInfo(
            prompt_tokens=resp.usage.input_tokens,
            completion_tokens=resp.usage.output_tokens,
            total_tokens=resp.usage.total_tokens,
        ),
    )


@router.get("/v1/conversations")
async def list_conversations():
    """List active mapped conversations."""
    return {"sessions": _session_map}
