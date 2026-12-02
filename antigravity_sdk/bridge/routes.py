from __future__ import annotations

import glob
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import tempfile
import time
import uuid
import asyncio
from typing import AsyncGenerator, Dict, List, Optional, Any, Union
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..client import AsyncAntigravity
from ..types import ResultEvent, TextDeltaEvent, ToolCallEvent, ToolResultEvent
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

SESSION_FILE = os.path.expanduser(
    os.environ.get("AGY_BRIDGE_SESSION_FILE", "~/.hermes/bridge_sessions.json")
)
_session_lock = asyncio.Lock()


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
        dir_name = os.path.dirname(SESSION_FILE)
        with tempfile.NamedTemporaryFile("w", dir=dir_name, delete=False) as tf:
            json.dump(m, tf, indent=2)
            temp_name = tf.name
        os.replace(temp_name, SESSION_FILE)
    except Exception as e:
        logger.warning("Failed to save session map: %s", e)


async def save_session_map_async(m: Dict[str, str]):
    async with _session_lock:
        await asyncio.to_thread(save_session_map, m)


_session_map: Dict[str, str] = load_session_map()
_system_hashes: Dict[str, str] = {}
_session_locks: Dict[str, asyncio.Lock] = {}


def _get_session_lock(session_key: str) -> asyncio.Lock:
    lock = _session_locks.get(session_key)
    if lock is None:
        lock = asyncio.Lock()
        _session_locks[session_key] = lock
    return lock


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
        return "gemini-3.8-flash-high"
    return cleaned


def extract_content_text(content: Any) -> str:
    """Extract plain text string from str or OpenAI content blocks list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text" and "text" in item:
                    parts.append(str(item["text"]))
                elif "content" in item:
                    parts.append(str(item["content"]))
                else:
                    parts.append(str(item))
            else:
                parts.append(str(item))
        return " ".join(parts)
    return str(content) if content is not None else ""


def is_ephemeral_request(req: ChatCompletionRequest) -> bool:
    """Detect one-off auxiliary requests like summarization or checkpoints that should not be saved."""
    for m in req.messages:
        content = extract_content_text(m.content)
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
    try:
        brain_dir = os.path.expanduser(f"~/.gemini/antigravity-cli/brain/{cid}")
        if os.path.isdir(brain_dir):
            shutil.rmtree(brain_dir, ignore_errors=True)
    except Exception:
        pass


def extract_prompt_and_conversation(
    req: ChatCompletionRequest,
    headers: Dict[str, str],
) -> tuple[str, Optional[str], str, bool, str]:
    """Determine the prompt string, target conversation ID, session key, ephemeral flag, and pending system hash."""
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

    system_prompts = [
        extract_content_text(m.content)
        for m in req.messages
        if m.role.lower() == "system"
    ]
    sys_text = "\n\n".join(system_prompts) if system_prompts else ""
    sys_hash = hashlib.sha256(sys_text.encode("utf-8")).hexdigest() if sys_text else ""

    pending_sys_hash = ""
    if target_conv_id:
        # If resuming an ongoing agy conversation:
        last_msg = req.messages[-1]
        last_text = extract_content_text(last_msg.content)

        # Only resend system context when new or changed; committed after turn succeeds
        if len(req.messages) > 1 and sys_text and _system_hashes.get(session_key) != sys_hash:
            pending_sys_hash = sys_hash
            prompt = f"System Context & Instructions:\n{sys_text}\n\nUser: {last_text}"
        else:
            prompt = last_text
    else:
        if not ephemeral and sys_hash:
            pending_sys_hash = sys_hash
        # Initial turn or ephemeral: build the context cleanly
        if len(req.messages) == 1:
            prompt = extract_content_text(req.messages[0].content)
        else:
            parts = []
            for msg in req.messages:
                role = msg.role.capitalize()
                content = extract_content_text(msg.content)
                parts.append(f"{role}: {content}")
            prompt = "\n".join(parts)

    return prompt, target_conv_id, session_key, ephemeral, pending_sys_hash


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
    prompt, target_conv_id, session_key, ephemeral, pending_sys_hash = extract_prompt_and_conversation(
        req, dict(request.headers)
    )

    chat_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    session_lock = _get_session_lock(session_key)

    if req.stream:
        async def event_generator() -> AsyncGenerator[str, None]:
            created_conv_id: Optional[str] = None
            text_emitted = False
            # Yield initial role chunk immediately so clients don't time out on TTFT
            yield format_sse_chunk(
                chunk_id=chat_id,
                model=req.model,
                role="assistant",
            )
            try:
                async with session_lock:
                    active_conv_id = target_conv_id or (None if ephemeral else _session_map.get(session_key))
                    if active_conv_id and not target_conv_id:
                        prompt_to_send, _, _, _, commit_hash = extract_prompt_and_conversation(req, dict(request.headers))
                    else:
                        prompt_to_send, commit_hash = prompt, pending_sys_hash

                    async for event in client.stream_events(
                        prompt=prompt_to_send,
                        conversation_id=active_conv_id,
                        model=model,
                        cwd=req.cwd,
                        effort=req.effort,
                    ):
                        if await request.is_disconnected():
                            logger.info("Client disconnected from stream for session %s, aborting", session_key)
                            break

                        if event.conversation_id:
                            created_conv_id = event.conversation_id
                            if not active_conv_id:
                                active_conv_id = event.conversation_id
                                if not ephemeral:
                                    _session_map[session_key] = active_conv_id
                                    await save_session_map_async(_session_map)

                        if isinstance(event, TextDeltaEvent):
                            if event.text:
                                text_emitted = True
                                yield format_sse_chunk(
                                    chunk_id=chat_id,
                                    model=req.model,
                                    content=event.text,
                                )
                        elif isinstance(event, ToolCallEvent):
                            # Keep-alive comment line so downstream clients do not time out
                            yield f": agy running tool {event.tool_name}\n\n"
                        elif isinstance(event, ToolResultEvent):
                            # Keep-alive comment line when tool finishes
                            yield f": agy finished tool {event.tool_name}\n\n"
                        elif isinstance(event, ResultEvent):
                            if not ephemeral and commit_hash:
                                _system_hashes[session_key] = commit_hash
                            if not text_emitted and event.response:
                                text_emitted = True
                                yield format_sse_chunk(
                                    chunk_id=chat_id,
                                    model=req.model,
                                    content=event.response,
                                )
                            yield format_sse_chunk(
                                chunk_id=chat_id,
                                model=req.model,
                                finish_reason="stop",
                            )
                            yield format_sse_done()
                            break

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
    try:
        async with session_lock:
            active_conv_id = target_conv_id or (None if ephemeral else _session_map.get(session_key))
            if active_conv_id and not target_conv_id:
                prompt_to_send, _, _, _, commit_hash = extract_prompt_and_conversation(req, dict(request.headers))
            else:
                prompt_to_send, commit_hash = prompt, pending_sys_hash

            resp = await client.chat(
                prompt=prompt_to_send,
                conversation_id=active_conv_id,
                model=model,
                cwd=req.cwd,
                effort=req.effort,
            )

            if resp.conversation_id and not ephemeral:
                _session_map[session_key] = resp.conversation_id
                await save_session_map_async(_session_map)
            if not ephemeral and commit_hash:
                _system_hashes[session_key] = commit_hash
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))

    if resp.conversation_id and ephemeral:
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
    await save_session_map_async(_session_map)
    for cid in old_cids:
        await asyncio.to_thread(purge_conversation_artifacts, cid)
    return {"status": "reset", "cleared": len(old_cids)}
