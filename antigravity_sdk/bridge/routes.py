"""OpenAI-compatible FastAPI routes for the Antigravity Bridge.

Endpoints:
- `GET /v1/models`: List available Antigravity models.
- `POST /v1/chat/completions`: Handle streaming (SSE) and non-streaming chat completions.
- `GET /v1/conversations`: Inspect active session mappings.
- `POST /v1/conversations/reset`: Clear session mappings and purge temporary artifacts.
"""

from __future__ import annotations

import base64
import binascii
import glob
import hashlib
import json
import logging
import os
import re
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
from ..errors import AntigravityError, EmptyResponseError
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

from .sessions import (
    _get_session_lock,
    _session_configs,
    _session_lock,
    _session_map,
    _system_hashes,
    purge_conversation_artifacts,
    save_session_map,
    save_session_map_async,
    touch_session,
)


def get_client() -> AsyncAntigravity:
    global _client
    if _client is None:
        skip_perms = os.environ.get("AGY_BRIDGE_SKIP_PERMISSIONS", "false").lower() in ("1", "true", "yes")
        _client = AsyncAntigravity(dangerously_skip_permissions=skip_perms)
    return _client


def clean_model_name(model_name: str) -> str:
    """Strip provider prefixes such as 'antigravity-bridge/', 'antigravity/', or 'ag/'."""
    cleaned = model_name
    if "/" in cleaned:
        cleaned = cleaned.split("/")[-1]
    if cleaned in ("auto", "default", "standard"):
        return "gemini-4-hydrogen-high"
    return cleaned


_DATA_IMAGE_RE = re.compile(
    r"^data:image/(png|jpeg|jpg|webp|gif);base64,(.+)$",
    re.IGNORECASE | re.DOTALL,
)
_MAX_IMAGE_BYTES = 20 * 1024 * 1024


def extract_content_text(content: Any) -> str:
    """Extract plain text string from str or OpenAI content blocks list (pure, no disk I/O)."""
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
                elif item.get("type") == "image_url":
                    parts.append("[Image]")
                elif "content" in item:
                    parts.append(str(item["content"]))
                else:
                    parts.append(str(item))
            else:
                parts.append(str(item))
        return " ".join(parts)
    return str(content) if content is not None else ""


def extract_content_with_images(content: Any, image_dir_holder: List[str]) -> str:
    """Extract text and decode base64 image_url blocks into a per-request temp directory."""
    if not isinstance(content, list):
        return extract_content_text(content)

    parts = []
    for item in content:
        if isinstance(item, dict) and item.get("type") == "image_url":
            url = (item.get("image_url") or {}).get("url", "")
            m = _DATA_IMAGE_RE.match(url.strip())
            if m:
                ext = "jpg" if m.group(1).lower() == "jpeg" else m.group(1).lower()
                b64_data = m.group(2).strip()
                if len(b64_data) * 3 // 4 > _MAX_IMAGE_BYTES:
                    raise HTTPException(status_code=413, detail="Image exceeds 20 MB limit")
                try:
                    raw = base64.b64decode(b64_data, validate=True)
                except (binascii.Error, ValueError):
                    raise HTTPException(status_code=400, detail="Invalid base64 image data")
                if not image_dir_holder:
                    image_dir_holder.append(tempfile.mkdtemp(prefix="agy_img_"))
                img_path = os.path.join(image_dir_holder[0], f"img_{len(parts)}.{ext}")
                with open(img_path, "wb") as f:
                    f.write(raw)
                parts.append(f"[Attached image: {img_path}]")
            elif url.startswith(("http://", "https://")):
                parts.append(f"[Image URL: {url}]")
            else:
                parts.append("[Image]")
        else:
            parts.append(extract_content_text([item]) if isinstance(item, dict) else str(item))
    return " ".join(parts)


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


def extract_prompt_and_conversation(
    req: ChatCompletionRequest,
    headers: Dict[str, str],
    image_dir_holder: Optional[List[str]] = None,
) -> tuple[str, Optional[str], str, bool, str]:
    """Determine the prompt string, target conversation ID, session key, ephemeral flag, and pending system hash."""
    if not req.messages:
        raise HTTPException(status_code=400, detail="Messages array cannot be empty")

    ephemeral = is_ephemeral_request(req)

    system_prompts = [
        extract_content_text(m.content)
        for m in req.messages
        if m.role.lower() == "system"
    ]
    sys_text = "\n\n".join(system_prompts) if system_prompts else ""
    sys_hash = hashlib.sha256(sys_text.encode("utf-8")).hexdigest() if sys_text else ""

    first_user_text = next(
        (extract_content_text(m.content) for m in req.messages if m.role.lower() == "user"),
        "",
    )
    first_user_hash = hashlib.sha256(first_user_text.encode("utf-8")).hexdigest() if first_user_text else ""

    # Check for session affinity header, request fields, or deterministic fallback
    session_key = (
        headers.get("x-conversation-id")
        or headers.get("x-session-id")
        or headers.get("session-id")
        or req.session_id
        or req.prompt_cache_key
        or req.user
        or f"auto_{hashlib.sha256(f'{sys_hash}:{first_user_hash}'.encode('utf-8')).hexdigest()[:16]}"
    )

    context_hash = f"{sys_hash}|{clean_model_name(req.model)}|{req.cwd or ''}"

    if ephemeral:
        target_conv_id = None
    else:
        target_conv_id = _session_map.get(session_key)
        prev_hash = _system_hashes.get(session_key)
        if target_conv_id and prev_hash and prev_hash != context_hash:
            # Context (system prompt, model, or cwd) changed: rotate to a fresh agy conversation
            _session_map.pop(session_key, None)
            _system_hashes.pop(session_key, None)
            target_conv_id = None

    pending_sys_hash = ""
    if target_conv_id:
        # If resuming an ongoing agy conversation:
        last_msg = req.messages[-1]
        last_text = (
            extract_content_with_images(last_msg.content, image_dir_holder)
            if image_dir_holder is not None
            else extract_content_text(last_msg.content)
        )

        # Never re-send system context on an existing agy conversation;
        # agy already holds the full session context.
        prompt = last_text
    else:
        if not ephemeral and (sys_hash or context_hash):
            pending_sys_hash = context_hash if sys_hash else ""
        # Initial turn or ephemeral: build the context cleanly
        if len(req.messages) == 1:
            prompt = (
                extract_content_with_images(req.messages[0].content, image_dir_holder)
                if image_dir_holder is not None
                else extract_content_text(req.messages[0].content)
            )
        else:
            parts = []
            for msg in req.messages:
                role = msg.role.capitalize()
                content = (
                    extract_content_with_images(msg.content, image_dir_holder)
                    if image_dir_holder is not None
                    else extract_content_text(msg.content)
                )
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
    image_dir_holder: List[str] = []
    prompt, target_conv_id, session_key, ephemeral, pending_sys_hash = extract_prompt_and_conversation(
        req, dict(request.headers), image_dir_holder=image_dir_holder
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

                    cfg = _session_configs.get(session_key, {})
                    effective_cwd = req.cwd if req.cwd is not None else cfg.get("cwd")
                    effective_effort = req.effort if req.effort is not None else cfg.get("effort")

                    stream_gen = client.stream_events(
                        prompt=prompt_to_send,
                        conversation_id=active_conv_id,
                        model=model,
                        cwd=effective_cwd,
                        effort=effective_effort,
                        add_dirs=image_dir_holder or None,
                    )
                    try:
                        async for event in stream_gen:
                            if await request.is_disconnected():
                                logger.info("Client disconnected from stream for session %s, aborting", session_key)
                                break

                            if event.conversation_id:
                                created_conv_id = event.conversation_id
                                if not active_conv_id:
                                    active_conv_id = event.conversation_id
                                    if not ephemeral:
                                        evicted = touch_session(
                                            session_key,
                                            active_conv_id,
                                            cwd=req.cwd,
                                            effort=req.effort,
                                            home=req.home,
                                        )
                                        await save_session_map_async(_session_map)
                                        for old_cid in evicted:
                                            await asyncio.to_thread(purge_conversation_artifacts, old_cid)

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
                                if not ephemeral:
                                    evicted = touch_session(
                                        session_key,
                                        cwd=req.cwd,
                                        effort=req.effort,
                                        home=req.home,
                                    )
                                    for old_cid in evicted:
                                        await asyncio.to_thread(purge_conversation_artifacts, old_cid)
                                    if commit_hash:
                                        _system_hashes[session_key] = commit_hash
                                if not text_emitted and event.response:
                                    text_emitted = True
                                    yield format_sse_chunk(
                                        chunk_id=chat_id,
                                        model=req.model,
                                        content=event.response,
                                    )
                                if not text_emitted:
                                    logger.warning("Empty response from agy for session %s (model=%s)", session_key, model)
                                    yield format_sse_chunk(
                                        chunk_id=chat_id,
                                        model=req.model,
                                        content="\n[Error: Empty response from agy]",
                                        finish_reason="error",
                                    )
                                    yield format_sse_done()
                                    break
                                yield format_sse_chunk(
                                    chunk_id=chat_id,
                                    model=req.model,
                                    finish_reason="stop",
                                )
                                yield format_sse_done()
                                break
                    finally:
                        await stream_gen.aclose()

                # Clean up if this was a one-off ephemeral task
                if ephemeral and created_conv_id:
                    await asyncio.to_thread(purge_conversation_artifacts, created_conv_id)

            except AntigravityError as e:
                logger.error("Antigravity error during streaming (%s): %s", e.error_code, e)
                yield format_sse_chunk(
                    chunk_id=chat_id,
                    model=req.model,
                    content=f"\n[Error ({e.error_code}): {e.message}]",
                    finish_reason="error",
                )
                yield format_sse_done()
            except Exception as e:
                logger.error("Unexpected error during streaming: %s", e, exc_info=True)
                yield format_sse_chunk(
                    chunk_id=chat_id,
                    model=req.model,
                    content=f"\n[Error: {str(e)}]",
                    finish_reason="error",
                )
                yield format_sse_done()
            finally:
                if image_dir_holder:
                    shutil.rmtree(image_dir_holder[0], ignore_errors=True)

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

            cfg = _session_configs.get(session_key, {})
            effective_cwd = req.cwd if req.cwd is not None else cfg.get("cwd")
            effective_effort = req.effort if req.effort is not None else cfg.get("effort")

            resp = await client.chat(
                prompt=prompt_to_send,
                conversation_id=active_conv_id,
                model=model,
                cwd=effective_cwd,
                effort=effective_effort,
                add_dirs=image_dir_holder or None,
            )

            if resp.conversation_id and not ephemeral:
                evicted = touch_session(
                    session_key,
                    resp.conversation_id,
                    cwd=req.cwd,
                    effort=req.effort,
                    home=req.home,
                )
                await save_session_map_async(_session_map)
                for old_cid in evicted:
                    await asyncio.to_thread(purge_conversation_artifacts, old_cid)
            if not ephemeral and commit_hash:
                _system_hashes[session_key] = commit_hash
    finally:
        if image_dir_holder:
            shutil.rmtree(image_dir_holder[0], ignore_errors=True)

    if resp.conversation_id and ephemeral:
        await asyncio.to_thread(purge_conversation_artifacts, resp.conversation_id)

    if not resp.text:
        logger.warning("Empty non-streaming response from agy for session %s (model=%s)", session_key, model)
        raise EmptyResponseError(
            "Empty response from agy",
            conversation_id=resp.conversation_id or None,
        )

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
    async with _session_lock:
        old_cids = list(_session_map.values())
        _session_map.clear()
        _system_hashes.clear()
        await asyncio.to_thread(save_session_map, _session_map)
    for cid in old_cids:
        await asyncio.to_thread(purge_conversation_artifacts, cid)
    return {"status": "reset", "cleared": len(old_cids)}


@router.delete("/v1/conversations/{session_key}")
async def delete_conversation(session_key: str):
    """Reset a single session mapping and purge its conversation artifacts."""
    async with _get_session_lock(session_key):
        async with _session_lock:
            cid = _session_map.pop(session_key, None)
            _system_hashes.pop(session_key, None)
            if cid is None:
                raise HTTPException(status_code=404, detail=f"Session '{session_key}' not found")
            await asyncio.to_thread(save_session_map, _session_map)
    await asyncio.to_thread(purge_conversation_artifacts, cid)
    return {"status": "deleted", "session_key": session_key, "conversation_id": cid}


_jobs: Dict[str, Dict[str, Any]] = {}


@router.post("/v1/jobs")
async def create_async_job(body: Dict[str, Any]):
    """Spin up an agy task in the background and return job_id immediately."""
    prompt = (body.get("prompt") or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt is required")

    job_id = f"job-{uuid.uuid4().hex[:10]}"
    model = clean_model_name(body.get("model") or "gemini-3.8-flash-low")
    cwd = body.get("cwd")
    effort = body.get("effort")
    conversation_id = body.get("conversation_id")
    callback_url = body.get("callback_url")
    notify_discord = body.get("notify_discord", True)

    _jobs[job_id] = {"job_id": job_id, "status": "running", "model": model, "cwd": cwd}

    async def _run_job():
        client = get_client()
        try:
            resp = await client.chat(
                prompt=prompt,
                conversation_id=conversation_id,
                model=model,
                cwd=cwd,
                effort=effort,
            )
            _jobs[job_id].update({
                "status": "completed",
                "conversation_id": resp.conversation_id,
                "response": resp.text,
                "usage": {
                    "prompt_tokens": resp.usage.input_tokens,
                    "completion_tokens": resp.usage.output_tokens,
                    "total_tokens": resp.usage.total_tokens,
                },
            })
            summary = f"agy job {job_id} completed ({cwd or 'default cwd'}):\n{(resp.text or '')[:1500]}"
        except Exception as exc:
            logger.error("Async job %s failed: %s", job_id, exc, exc_info=True)
            _jobs[job_id].update({"status": "failed", "error": str(exc)})
            summary = f"agy job {job_id} failed: {exc}"

        if callback_url:
            try:
                import urllib.request
                req = urllib.request.Request(
                    callback_url,
                    data=json.dumps(_jobs[job_id]).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                await asyncio.to_thread(urllib.request.urlopen, req, timeout=10)
            except Exception as cb_exc:
                logger.warning("Job %s callback failed: %s", job_id, cb_exc)

        if notify_discord and shutil.which("lois-notify"):
            try:
                proc = await asyncio.create_subprocess_exec("lois-notify", summary)
                await proc.wait()
            except Exception as n_exc:
                logger.warning("Job %s discord notify failed: %s", job_id, n_exc)

    asyncio.create_task(_run_job())
    return {"job_id": job_id, "status": "running"}


@router.get("/v1/jobs/{job_id}")
async def get_async_job(job_id: str):
    """Check the status or result of an async agy job."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return job
