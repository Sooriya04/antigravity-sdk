from __future__ import annotations

import glob
import json
import logging
import os
import sqlite3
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

SESSION_FILE = os.path.expanduser("~/.hermes/bridge_sessions.json")


def load_session_map() -> Dict[str, str]:
    if os.path.exists(SESSION_FILE):
        try:
            with open(SESSION_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_session_map(m: Dict[str, str]):
    try:
        os.makedirs(os.path.dirname(SESSION_FILE), exist_ok=True)
        with open(SESSION_FILE, "w") as f:
            json.dump(m, f, indent=2)
    except Exception as e:
        logger.warning("Failed to save session map: %s", e)


_session_map: Dict[str, str] = load_session_map()


def get_client() -> AsyncAntigravity:
    global _client
    if _client is None:
        _client = AsyncAntigravity()
    return _client


def clean_model_name(model_name: str) -> str:
    """Strip provider prefixes such as 'antigravity-bridge/', 'antigravity/', or 'ag/'."""
    cleaned = model_name
    if "/" in cleaned:
        cleaned = cleaned.split("/")[-1]
    if cleaned in ("auto", "default", "standard"):
        return "gemini-3.8-flash-low"
    return cleaned


def is_ephemeral_request(req: ChatCompletionRequest) -> bool:
    """Detect one-off auxiliary requests like summarization or checkpoints that should not be saved."""
    for m in req.messages:
        content = str(m.content)
        if any(w in content for w in [
            "summarization agent",
            "context checkpoint",
            "compress the following conversation",
            "summarize the dialogue",
        ]):
            return True
    return False


def purge_conversation_artifacts(cid: str):
    """Purge temporary bridge conversation from agy's database and storage to keep CLI list clean."""
    if not cid:
        return
    try:
        db_path = os.path.expanduser("~/.gemini/antigravity-cli/conversation_summaries.db")
        if os.path.exists(db_path):
            with sqlite3.connect(db_path) as conn:
                cur = conn.cursor()
                cur.execute("DELETE FROM conversation_summaries WHERE conversation_id = ?", (cid,))
                try:
                    cur.execute("DELETE FROM conversations_fts WHERE conversation_id = ?", (cid,))
                except Exception:
                    pass
                conn.commit()
    except Exception as e:
        logger.debug("Failed to remove cid %s from db: %s", cid, e)

    try:
        pattern = os.path.expanduser(f"~/.gemini/antigravity-cli/conversations/{cid}.db*")
        for f in glob.glob(pattern):
            try:
                os.remove(f)
            except Exception:
                pass
    except Exception as e:
        logger.debug("Failed to remove cid %s files: %s", cid, e)

    try:
        meta_path = os.path.expanduser("~/.gemini/antigravity-cli/cache/conversation_metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                d = json.load(f)
            convs = d.get("conversations", {})
            if cid in convs:
                del convs[cid]
                with open(meta_path, "w") as f:
                    json.dump(d, f, indent=2)
    except Exception:
        pass


def extract_prompt_and_conversation(
    req: ChatCompletionRequest,
    headers: Dict[str, str],
) -> tuple[str, Optional[str], str, bool]:
    """Determine the prompt string, target conversation ID, session key, and ephemeral flag."""
    if not req.messages:
        raise HTTPException(status_code=400, detail="Messages array cannot be empty")

    ephemeral = is_ephemeral_request(req)

    # Check for session affinity header or user
    session_key = (
        headers.get("x-conversation-id")
        or headers.get("x-session-id")
        or headers.get("session-id")
        or req.user
        or "default_bridge_session"
    )

    if ephemeral:
        target_conv_id = None
    else:
        target_conv_id = _session_map.get(session_key)

    if target_conv_id:
        # If resuming an ongoing agy conversation, only the latest turn is needed
        last_msg = req.messages[-1]
        prompt = last_msg.content if isinstance(last_msg.content, str) else str(last_msg.content)
    else:
        # Initial turn or ephemeral: build the context cleanly
        if len(req.messages) == 1:
            content = req.messages[0].content
            prompt = content if isinstance(content, str) else str(content)
        else:
            parts = []
            for msg in req.messages:
                role = msg.role.capitalize()
                content = msg.content if isinstance(msg.content, str) else str(msg.content)
                parts.append(f"{role}: {content}")
            prompt = "\n".join(parts)

    return prompt, target_conv_id, session_key, ephemeral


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
    for m in raw_models:
        cards.append(ModelCard(id=m))
        cards.append(ModelCard(id=f"antigravity/{m}"))
        cards.append(ModelCard(id=f"ag/{m}"))
        cards.append(ModelCard(id=f"antigravity-bridge/{m}"))

    cards.append(ModelCard(id="antigravity/auto"))
    cards.append(ModelCard(id="ag/auto"))
    cards.append(ModelCard(id="antigravity-bridge/auto"))

    return ModelListResponse(data=cards)


@router.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest, request: Request):
    """OpenAI-compatible chat completion endpoint supporting persistent session reuse and artifact pruning."""
    client = get_client()
    model = clean_model_name(req.model)
    prompt, target_conv_id, session_key, ephemeral = extract_prompt_and_conversation(
        req, dict(request.headers)
    )

    chat_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

    if req.stream:
        async def event_generator() -> AsyncGenerator[str, None]:
            active_conv_id = target_conv_id
            created_conv_id: Optional[str] = None
            try:
                async for event in client.stream_events(
                    prompt=prompt,
                    conversation_id=active_conv_id,
                    model=model,
                    cwd=req.cwd,
                    effort=req.effort,
                ):
                    if event.conversation_id:
                        created_conv_id = event.conversation_id
                        if not active_conv_id:
                            active_conv_id = event.conversation_id
                            if not ephemeral:
                                _session_map[session_key] = active_conv_id
                                save_session_map(_session_map)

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

                # Clean up if this was a one-off ephemeral task
                if ephemeral and created_conv_id:
                    purge_conversation_artifacts(created_conv_id)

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
        conversation_id=target_conv_id,
        model=model,
        cwd=req.cwd,
        effort=req.effort,
    )

    if resp.conversation_id:
        if not ephemeral:
            _session_map[session_key] = resp.conversation_id
            save_session_map(_session_map)
        else:
            purge_conversation_artifacts(resp.conversation_id)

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


@router.post("/v1/conversations/reset")
async def reset_conversations():
    """Clear all mapped sessions so new requests start a fresh persistent thread."""
    global _session_map
    old_cids = list(_session_map.values())
    _session_map = {}
    save_session_map(_session_map)
    for cid in old_cids:
        purge_conversation_artifacts(cid)
    return {"status": "reset", "cleared": len(old_cids)}
