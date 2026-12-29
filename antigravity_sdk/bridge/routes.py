"""OpenAI-compatible FastAPI routes for the Antigravity Bridge.

Use case:
Exposes `/v1/models`, `/v1/chat/completions`, `/v1/conversations`, and `/v1/jobs`.

Functions:
- chat_completions(): Coordinates per-session locking, streaming/non-streaming turns, and cleanup.
- list_models() / reset_conversations() / delete_conversation(): Model and session endpoints.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
import weakref
from contextlib import suppress
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request, Response

from ..client import AsyncAntigravity
from ..errors import AntigravityError, AuthenticationError, EmptyResponseError, classify_result_error
from ..types import DEFAULT_MODELS, ResultEvent, TextDeltaEvent, ToolCallEvent, ToolResultEvent
from .jobs import create_job, get_job
from .models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ModelCard,
    ModelListResponse,
    ResponseMessage,
    UsageInfo,
)
from .prompting import (
    _KNOWN_MODEL_PREFIXES,
    _compute_message_hashes,
    clean_model_name,
    cleanup_image_dir,
    extract_content_text,
    extract_content_with_images,
    extract_prompt_and_conversation,
    is_ephemeral_request,
    parse_tool_calls,
    resolve_session_key,
    validate_path_override,
    validate_request_images,
    validate_request_parameters,
)
from .sessions import (
    _cid_homes,
    _cid_turns,
    _cid_usage,
    _get_session_lock,
    _session_configs,
    _session_history_hashes,
    _session_last_used,
    _session_lock,
    _session_map,
    _system_hashes,
    bump_reset_epoch,
    cleanup_session_lock,
    cleanup_session_workdir,
    compute_usage_delta,
    get_concurrency_semaphore,
    get_or_create_session_workdir,
    get_reset_epoch,
    purge_conversation_artifacts,
    save_session_map,
    save_session_map_async,
    touch_session,
)
from .sse import format_sse_chunk, format_sse_done, format_sse_error, format_sse_usage_chunk

logger = logging.getLogger("antigravity.bridge.routes")
router = APIRouter()

DISCONNECT_POLL_INTERVAL = float(os.environ.get("AGY_BRIDGE_DISCONNECT_POLL", "0.25"))
SSE_KEEPALIVE_INTERVAL = 15.0
_client: Optional[AsyncAntigravity] = None


_BASE_IS_DISCONNECTED = Request.is_disconnected


async def _wait_for_disconnect(request: Request) -> None:
    """Wait via ASGI receive() when available, falling back to polling if is_disconnected is mocked."""
    if type(request).is_disconnected is _BASE_IS_DISCONNECTED:
        while True:
            msg = await request.receive()
            if msg.get("type") == "http.disconnect":
                return
    while True:
        await asyncio.sleep(DISCONNECT_POLL_INTERVAL)
        if await request.is_disconnected():
            return


def get_client() -> AsyncAntigravity:
    global _client
    if _client is None:
        skip_perms = os.environ.get("AGY_BRIDGE_SKIP_PERMISSIONS", "false").lower() in ("1", "true", "yes")
        bridge_home = os.environ.get("AGY_BRIDGE_HOME") or os.environ.get("AGY_HOME") or None
        _client = AsyncAntigravity(dangerously_skip_permissions=skip_perms, home=bridge_home)
    return _client


async def _purge_cid(cid: str, home: Optional[str] = None) -> None:
    if home is not None:
        await asyncio.to_thread(purge_conversation_artifacts, cid, home)
    else:
        await asyncio.to_thread(purge_conversation_artifacts, cid)


async def _commit_session_turn(
    session_key: str,
    cid: Optional[str],
    *,
    req: ChatCompletionRequest,
    commit_hash: str,
    reset_epoch: int,
    ephemeral: bool,
    history_hashes: Optional[List[str]] = None,
    effective_home: Optional[str] = None,
) -> bool:
    """Persist session updates if no global reset occurred; return False if invalidated by reset."""
    if ephemeral:
        return True
    async with _session_lock:
        if get_reset_epoch() != reset_epoch:
            stale_cid = cid
        else:
            stale_cid = None
            evicted = touch_session(
                session_key,
                cid,
                cwd=req.cwd,
                effort=req.effort,
                home=req.home,
            )
            if commit_hash:
                _system_hashes[session_key] = commit_hash
            if history_hashes is not None:
                _session_history_hashes[session_key] = history_hashes
            evicted_items = [(old_cid, _cid_homes.pop(old_cid, None)) for old_cid in evicted]
            snapshot = dict(_session_map) if (cid is not None or evicted) else None
            if snapshot is not None:
                await asyncio.to_thread(save_session_map, snapshot)
    if stale_cid is not None:
        if stale_cid:
            await _purge_cid(stale_cid, effective_home)
        return False
    for old_cid, old_home in evicted_items:
        await _purge_cid(old_cid, old_home)
    return True


async def _prepare_session_turn(
    req: ChatCompletionRequest,
    headers: Dict[str, str],
    session_key: str,
    image_dir_holder: List[str],
    resolved_model: Optional[str] = None,
) -> tuple[int, str, Optional[str], bool, str, Optional[List[str]], str, Optional[str], Optional[str], bool]:
    """Read and update session lookup state atomically under _session_lock."""
    rotated_cid_holder: List[str] = []
    rotated_home: Optional[str] = None
    rotated_snapshot: Optional[Dict[str, str]] = None
    async with _session_lock:
        reset_epoch = get_reset_epoch()
        cfg = _session_configs.get(session_key, {})
        effective_cwd = req.cwd if req.cwd is not None else cfg.get("cwd")
        effective_effort = req.effort if req.effort is not None else cfg.get("effort")
        effective_home = req.home if req.home is not None else cfg.get("home")
        prompt_to_send, active_conv_id, _, ephemeral, commit_hash = extract_prompt_and_conversation(
            req,
            headers,
            image_dir_holder=image_dir_holder,
            session_key=session_key,
            effective_cwd=effective_cwd,
            effective_effort=effective_effort,
            effective_home=effective_home,
            rotated_cid_holder=rotated_cid_holder,
            resolved_model=resolved_model,
        )
        if rotated_cid_holder:
            cid_home = _cid_homes.pop(rotated_cid_holder[0], None)
            rotated_home = cfg.get("home") or cid_home
            rotated_snapshot = dict(_session_map)
        turn_history_hashes = None if ephemeral else _compute_message_hashes(req)
        allocated_temp_cwd = False
        if effective_cwd is None:
            effective_cwd = get_or_create_session_workdir(session_key)
            allocated_temp_cwd = True
    if rotated_snapshot is not None:
        await asyncio.to_thread(save_session_map, rotated_snapshot)
    for old_cid in rotated_cid_holder:
        await _purge_cid(old_cid, rotated_home)
    return (
        reset_epoch,
        prompt_to_send,
        active_conv_id,
        ephemeral,
        commit_hash,
        turn_history_hashes,
        effective_cwd,
        effective_effort,
        effective_home,
        allocated_temp_cwd,
    )


_DEFAULT_MODELS = list(DEFAULT_MODELS)

_models_cache_ts: float = 0.0
_models_cache_list: List[str] = []
_models_cache_locks: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = weakref.WeakKeyDictionary()


def _get_models_cache_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _models_cache_locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _models_cache_locks[loop] = lock
    return lock


def _get_models_ttl() -> float:
    try:
        return max(0.0, float(os.environ.get("AGY_BRIDGE_MODELS_TTL", "300")))
    except ValueError:
        return 300.0


async def _fetch_available_models(client: AsyncAntigravity) -> List[str]:
    global _models_cache_ts, _models_cache_list
    ttl = _get_models_ttl()
    now = time.monotonic()
    if ttl > 0 and _models_cache_list and (now - _models_cache_ts) < ttl:
        return list(_models_cache_list)

    async with _get_models_cache_lock():
        now = time.monotonic()
        if ttl > 0 and _models_cache_list and (now - _models_cache_ts) < ttl:
            return list(_models_cache_list)

        try:
            raw_models = await client.list_models()
            deduped = list(dict.fromkeys(m for m in raw_models if m))
            if deduped:
                _models_cache_list = deduped
                _models_cache_ts = time.monotonic()
                return list(deduped)
        except AuthenticationError:
            _models_cache_list = []
            _models_cache_ts = 0.0
            raise
        except Exception as exc:
            logger.warning("Failed to fetch models from agy, using defaults: %s", exc)
    return list(_DEFAULT_MODELS)


@router.get("/v1/models", response_model=ModelListResponse)
async def list_models():
    """List supported models for OpenAI compatibility."""
    models = await _fetch_available_models(get_client())
    return ModelListResponse(data=[ModelCard(id=m) for m in models])


@router.get("/v1/models/{model_id:path}", response_model=ModelCard)
async def get_model(model_id: str):
    """Retrieve a single supported model card or return an OpenAI-compatible 404."""
    models = await _fetch_available_models(get_client())
    resolved = clean_model_name(model_id, available_models=models)
    if resolved not in models:
        raise HTTPException(status_code=404, detail=f"The model '{model_id}' does not exist")
    return ModelCard(id=resolved)


@router.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest, request: Request):
    """OpenAI-compatible chat completion endpoint supporting persistent session reuse and artifact pruning."""
    from fastapi.responses import StreamingResponse

    validate_request_parameters(req)
    validate_path_override(
        req.cwd,
        allow_env="AGY_BRIDGE_ALLOW_CWD_OVERRIDE",
        allowlist_env="AGY_BRIDGE_ALLOWED_CWDS",
        label="cwd",
    )
    validate_path_override(
        req.home,
        allow_env="AGY_BRIDGE_ALLOW_HOME_OVERRIDE",
        allowlist_env="AGY_BRIDGE_ALLOWED_HOMES",
        label="home",
    )
    client = get_client()
    stripped_model = req.model.strip()
    is_auto_model = stripped_model == "auto" or any(
        stripped_model == f"{p}auto" for p in _KNOWN_MODEL_PREFIXES
    )
    available_models = await _fetch_available_models(client) if is_auto_model else None
    model = clean_model_name(req.model, available_models=available_models)
    headers = dict(request.headers)
    session_key = resolve_session_key(req, headers)
    if req.stream:
        validate_request_images(req)
    chat_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    image_dir_holder: List[str] = []
    has_tools = bool(req.tools)
    allow_tool_calls = has_tools and req.tool_choice != "none"
    chat_call_kwargs: Dict[str, Any] = (
        {"dangerously_skip_permissions": False, "mode": "plan"} if has_tools else {}
    )

    if req.stream:
        created_ts = int(time.time())
        include_usage = bool(req.stream_options and req.stream_options.include_usage)

        async def event_generator() -> AsyncGenerator[str, None]:
            created_conv_id: Optional[str] = None
            text_emitted = False
            buffered_text: List[str] = []
            terminal_sent = False
            lock_acquired = False
            allocated_temp_cwd = False
            ephemeral = False
            effective_home: Optional[str] = None
            session_lock: Optional[asyncio.Lock] = None
            try:
                session_lock = _get_session_lock(session_key)
                await session_lock.acquire()
                lock_acquired = True
                (
                    reset_epoch,
                    prompt_to_send,
                    active_conv_id,
                    ephemeral,
                    commit_hash,
                    turn_history_hashes,
                    effective_cwd,
                    effective_effort,
                    effective_home,
                    allocated_temp_cwd,
                ) = await _prepare_session_turn(req, headers, session_key, image_dir_holder, resolved_model=model)
                logger.info(
                    "SSE turn start: session=%s conv=%s ephemeral=%s model=%s",
                    session_key,
                    active_conv_id,
                    ephemeral,
                    model,
                )

                yield format_sse_chunk(chunk_id=chat_id, model=req.model, role="assistant", created=created_ts)
                async with get_concurrency_semaphore():
                    stream_gen = client.stream_events(
                        prompt=prompt_to_send,
                        conversation_id=active_conv_id,
                        model=model,
                        cwd=effective_cwd,
                        effort=effective_effort,
                        add_dirs=image_dir_holder or None,
                        home=effective_home,
                        **chat_call_kwargs,
                    )
                    disconnect_task = asyncio.create_task(_wait_for_disconnect(request))
                    next_event_task: Optional[asyncio.Task[Any]] = None
                    last_result: Optional[ResultEvent] = None
                    disconnected = False
                    try:
                        while True:
                            if next_event_task is None:
                                next_event_task = asyncio.create_task(stream_gen.__anext__())
                            done, _ = await asyncio.wait(
                                {next_event_task, disconnect_task},
                                timeout=SSE_KEEPALIVE_INTERVAL,
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            if not done:
                                yield ": keepalive\n\n"
                                continue
                            if disconnect_task in done and next_event_task not in done:
                                next_event_task.cancel()
                                with suppress(asyncio.CancelledError, StopAsyncIteration):
                                    await next_event_task
                                next_event_task = None
                                disconnected = True
                                logger.info("Client disconnected from stream for session %s, aborting", session_key)
                                break
                            try:
                                event = next_event_task.result()
                            except StopAsyncIteration:
                                next_event_task = None
                                break
                            next_event_task = None

                            if event.conversation_id:
                                created_conv_id = event.conversation_id

                            if isinstance(event, TextDeltaEvent):
                                if event.text:
                                    if allow_tool_calls:
                                        buffered_text.append(event.text)
                                    else:
                                        text_emitted = True
                                        yield format_sse_chunk(
                                            chunk_id=chat_id,
                                            model=req.model,
                                            content=event.text,
                                            created=created_ts,
                                        )
                            elif isinstance(event, ToolCallEvent):
                                yield f": agy running tool {event.tool_name}\n\n"
                            elif isinstance(event, ToolResultEvent):
                                yield f": agy finished tool {event.tool_name}\n\n"
                            elif isinstance(event, ResultEvent):
                                if event.status and event.status.upper() != "SUCCESS":
                                    raise classify_result_error(
                                        event.status,
                                        response=event.response,
                                        raw=event.raw,
                                        conversation_id=created_conv_id,
                                    )
                                last_result = event
                                break

                        if not disconnected:
                            parsed_calls: Optional[List[Dict[str, Any]]] = None
                            res_text = last_result.response if last_result else ""
                            if allow_tool_calls:
                                full_buf = "".join(buffered_text) or res_text or ""
                                parsed_calls = parse_tool_calls(full_buf)
                                if parsed_calls:
                                    text_emitted = True
                                    stream_calls = [
                                        {"index": i, **tc}
                                        for i, tc in enumerate(parsed_calls)
                                    ]
                                    yield format_sse_chunk(
                                        chunk_id=chat_id,
                                        model=req.model,
                                        tool_calls=stream_calls,
                                        created=created_ts,
                                    )
                                elif full_buf:
                                    text_emitted = True
                                    yield format_sse_chunk(
                                        chunk_id=chat_id,
                                        model=req.model,
                                        content=full_buf,
                                        created=created_ts,
                                    )
                            elif not text_emitted and res_text:
                                text_emitted = True
                                yield format_sse_chunk(
                                    chunk_id=chat_id,
                                    model=req.model,
                                    content=res_text,
                                    created=created_ts,
                                )
                            if not text_emitted:
                                raise EmptyResponseError(
                                    "Empty response from agy",
                                    conversation_id=created_conv_id,
                                )
                            commit_cid = created_conv_id if not active_conv_id else None
                            committed = await _commit_session_turn(
                                session_key,
                                commit_cid,
                                req=req,
                                commit_hash=commit_hash,
                                reset_epoch=reset_epoch,
                                ephemeral=ephemeral,
                                history_hashes=turn_history_hashes,
                                effective_home=effective_home,
                            )
                            if last_result is not None:
                                u_in, u_out, u_total = compute_usage_delta(
                                    None if (ephemeral or not committed) else (created_conv_id or active_conv_id),
                                    last_result.usage.input_tokens,
                                    last_result.usage.output_tokens,
                                    last_result.usage.total_tokens,
                                )
                            else:
                                u_in = u_out = u_total = 0
                            yield format_sse_chunk(
                                chunk_id=chat_id,
                                model=req.model,
                                finish_reason="tool_calls" if parsed_calls else "stop",
                                created=created_ts,
                            )
                            if include_usage:
                                yield format_sse_usage_chunk(
                                    chunk_id=chat_id,
                                    model=req.model,
                                    created=created_ts,
                                    prompt_tokens=u_in,
                                    completion_tokens=u_out,
                                    total_tokens=u_total,
                                )
                            yield format_sse_done()
                            terminal_sent = True
                    finally:
                        if next_event_task is not None:
                            if not next_event_task.done():
                                next_event_task.cancel()
                            with suppress(asyncio.CancelledError, StopAsyncIteration, Exception):
                                await next_event_task
                        disconnect_task.cancel()
                        with suppress(asyncio.CancelledError):
                            await disconnect_task
                        await stream_gen.aclose()
            except AntigravityError as e:
                logger.error(
                    "Antigravity error during streaming (%s, status=%d): %s",
                    e.error_code,
                    e.http_status,
                    e.detail,
                )
                if not terminal_sent:
                    terminal_sent = True
                    yield format_sse_error(
                        e.public_message,
                        error_type=e.error_type,
                        code=e.error_code,
                    )
                    yield format_sse_done()
            except Exception as e:
                logger.error("Unexpected error during streaming: %s", e, exc_info=True)
                if not terminal_sent:
                    terminal_sent = True
                    yield format_sse_error(
                        "An unexpected internal error occurred.",
                        error_type="server_error",
                        code="internal_error",
                    )
                    yield format_sse_done()
            finally:
                if allocated_temp_cwd and (ephemeral or session_key not in _session_map):
                    cleanup_session_workdir(session_key)
                if lock_acquired and session_lock is not None:
                    session_lock.release()
                cleanup_session_lock(session_key)
                cleanup_image_dir(image_dir_holder)
                if ephemeral and created_conv_id:
                    with suppress(Exception):
                        await asyncio.to_thread(purge_conversation_artifacts, created_conv_id, effective_home)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    session_lock = _get_session_lock(session_key)
    await session_lock.acquire()
    allocated_temp_cwd = False
    ephemeral = False
    effective_home: Optional[str] = None
    ephemeral_cid_to_purge: Optional[str] = None
    try:
        (
            reset_epoch,
            prompt_to_send,
            active_conv_id,
            ephemeral,
            commit_hash,
            turn_history_hashes,
            effective_cwd,
            effective_effort,
            effective_home,
            allocated_temp_cwd,
        ) = await _prepare_session_turn(req, headers, session_key, image_dir_holder, resolved_model=model)

        async def _run_chat():
            async with get_concurrency_semaphore():
                return await client.chat(
                    prompt=prompt_to_send,
                    conversation_id=active_conv_id,
                    model=model,
                    cwd=effective_cwd,
                    effort=effective_effort,
                    add_dirs=image_dir_holder or None,
                    home=effective_home,
                    **chat_call_kwargs,
                )

        chat_task = asyncio.create_task(_run_chat())
        disconnect_task = asyncio.create_task(_wait_for_disconnect(request))
        try:
            done, _ = await asyncio.wait(
                {chat_task, disconnect_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if disconnect_task in done and not chat_task.done():
                chat_task.cancel()
                with suppress(asyncio.CancelledError):
                    await chat_task
                logger.info("Client disconnected from non-streaming request for session %s", session_key)
                return Response(status_code=499)
            resp = await chat_task
        except AntigravityError as exc:
            if ephemeral and exc.conversation_id:
                ephemeral_cid_to_purge = exc.conversation_id
            raise
        finally:
            disconnect_task.cancel()
            with suppress(asyncio.CancelledError):
                await disconnect_task

        if not resp.text:
            if resp.conversation_id and ephemeral:
                ephemeral_cid_to_purge = resp.conversation_id
            logger.warning("Empty non-streaming response from agy for session %s (model=%s)", session_key, model)
            raise EmptyResponseError("Empty response from agy", conversation_id=resp.conversation_id or None)

        if resp.conversation_id and ephemeral:
            ephemeral_cid_to_purge = resp.conversation_id

        committed = True
        if resp.conversation_id and not ephemeral:
            committed = await _commit_session_turn(
                session_key,
                resp.conversation_id,
                req=req,
                commit_hash=commit_hash,
                reset_epoch=reset_epoch,
                ephemeral=ephemeral,
                history_hashes=turn_history_hashes,
                effective_home=effective_home,
            )
        u_in, u_out, u_total = compute_usage_delta(
            None if (ephemeral or not committed) else (resp.conversation_id or active_conv_id),
            resp.usage.input_tokens,
            resp.usage.output_tokens,
            resp.usage.total_tokens,
        )
    finally:
        cleanup_image_dir(image_dir_holder)
        if allocated_temp_cwd and (ephemeral or session_key not in _session_map):
            cleanup_session_workdir(session_key)
        session_lock.release()
        cleanup_session_lock(session_key)
        if ephemeral_cid_to_purge:
            with suppress(Exception):
                await asyncio.to_thread(purge_conversation_artifacts, ephemeral_cid_to_purge, effective_home)

    parsed_calls = parse_tool_calls(resp.text) if allow_tool_calls else None
    if parsed_calls:
        resp_msg = ResponseMessage(role="assistant", content=None, tool_calls=parsed_calls)
        finish_reason = "tool_calls"
    else:
        resp_msg = ResponseMessage(role="assistant", content=resp.text)
        finish_reason = "stop"

    return ChatCompletionResponse(
        id=chat_id,
        model=req.model,
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=resp_msg,
                finish_reason=finish_reason,
            )
        ],
        usage=UsageInfo(
            prompt_tokens=u_in,
            completion_tokens=u_out,
            total_tokens=u_total,
        ),
    )


@router.get("/v1/conversations")
async def list_conversations():
    """List active mapped conversations."""
    return {"sessions": dict(_session_map)}


@router.post("/v1/conversations/reset")
async def reset_conversations():
    """Clear all mapped sessions so new requests start a fresh persistent thread."""
    async with _session_lock:
        bump_reset_epoch()
        old_items = [
            (cid, _session_configs.get(k, {}).get("home") or _cid_homes.pop(cid, None))
            for k, cid in _session_map.items()
        ]
        old_keys = list(_session_map.keys())
        _session_map.clear()
        _system_hashes.clear()
        _session_history_hashes.clear()
        _session_last_used.clear()
        _session_configs.clear()
        _cid_homes.clear()
        _cid_usage.clear()
        _cid_turns.clear()
        for k in old_keys:
            cleanup_session_workdir(k)
        await asyncio.to_thread(save_session_map, dict(_session_map))
    for cid, home in old_items:
        await _purge_cid(cid, home)
    return {"status": "reset", "cleared": len(old_items)}


@router.delete("/v1/conversations/{session_key}")
async def delete_conversation(session_key: str):
    """Reset a single session mapping and purge its conversation artifacts."""
    try:
        async with _get_session_lock(session_key):
            async with _session_lock:
                cid = _session_map.pop(session_key, None)
                _system_hashes.pop(session_key, None)
                _session_history_hashes.pop(session_key, None)
                _session_last_used.pop(session_key, None)
                cfg = _session_configs.pop(session_key, None) or {}
                cid_home = _cid_homes.pop(cid, None) if cid else None
                home = cfg.get("home") or cid_home
                if cid is not None:
                    _cid_usage.pop(cid, None)
                    _cid_turns.pop(cid, None)
                if cid is None:
                    raise HTTPException(status_code=404, detail=f"Session '{session_key}' not found")
                await asyncio.to_thread(save_session_map, dict(_session_map))
    finally:
        cleanup_session_workdir(session_key)
        cleanup_session_lock(session_key)
    await _purge_cid(cid, home)
    return {"status": "deleted", "session_key": session_key, "conversation_id": cid}


@router.post("/v1/jobs")
async def create_async_job(body: Dict[str, Any]):
    """Spin up an agy task in the background and return job_id immediately."""
    return create_job(body, get_client)


@router.get("/v1/jobs/{job_id}")
async def get_async_job(job_id: str):
    """Check the status or result of an async agy job."""
    return get_job(job_id)
