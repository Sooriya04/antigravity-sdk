"""Background job execution, task tracking, and TTL/LRU pruning.

Use case:
Manages `/v1/jobs` async agy tasks with bounded history and graceful shutdown.

Functions:
- create_job(): Spawns and tracks a background job task.
- get_job(): Retrieves job status or raises 404.
- prune_completed_jobs() / shutdown_jobs(): Bounds stored jobs and drains active tasks.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import os
import socket
import time
import uuid
from typing import Any, Callable, Dict, Optional, Set
from urllib.parse import urlparse

from fastapi import HTTPException

from ..client import AsyncAntigravity
from ..errors import AntigravityError
from .prompting import clean_model_name, validate_path_override
from .sessions import get_concurrency_semaphore

logger = logging.getLogger("antigravity.bridge.jobs")

JOB_TTL_SECONDS = float(os.environ.get("AGY_BRIDGE_JOB_TTL", "3600"))
JOB_MAX_ENTRIES = int(os.environ.get("AGY_BRIDGE_MAX_JOBS", "200"))
SHUTDOWN_GRACE_SECONDS = float(os.environ.get("AGY_BRIDGE_SHUTDOWN_GRACE", "5.0"))

_jobs: Dict[str, Dict[str, Any]] = {}
_job_finished_at: Dict[str, float] = {}
_active_job_tasks: Set[asyncio.Task[Any]] = set()
_accepting_jobs: bool = True


def set_accepting_jobs(accepting: bool) -> None:
    """Control whether new background jobs are accepted."""
    global _accepting_jobs
    _accepting_jobs = accepting


def prune_completed_jobs(now: Optional[float] = None) -> int:
    """Prune expired or excess completed jobs, leaving running jobs untouched."""
    current = now if now is not None else time.time()
    removed = 0

    if JOB_TTL_SECONDS > 0:
        expired = [
            jid
            for jid, finished_at in list(_job_finished_at.items())
            if _jobs.get(jid, {}).get("status") != "running" and (current - finished_at) > JOB_TTL_SECONDS
        ]
        for jid in expired:
            _jobs.pop(jid, None)
            _job_finished_at.pop(jid, None)
            removed += 1

    if JOB_MAX_ENTRIES > 0:
        completed = [
            jid for jid in _job_finished_at if _jobs.get(jid, {}).get("status") != "running"
        ]
        if len(completed) > JOB_MAX_ENTRIES:
            ordered = sorted(completed, key=lambda jid: _job_finished_at.get(jid, 0.0))
            excess = len(completed) - JOB_MAX_ENTRIES
            for jid in ordered[:excess]:
                _jobs.pop(jid, None)
                _job_finished_at.pop(jid, None)
                removed += 1

    return removed


def _resolve_and_validate_callback(url: str) -> str:
    """Validate callback URL and return the first safe resolved IP (SSRF guard)."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise HTTPException(status_code=400, detail="callback_url must be a valid http(s) URL")
    try:
        parsed.port
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="callback_url must contain a valid port") from exc
    host = parsed.hostname
    if host.lower() in ("localhost", "localhost.localdomain"):
        raise HTTPException(status_code=400, detail="callback_url target is not allowed")
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"callback_url host resolution failed: {exc}") from exc
    first_safe_ip: Optional[str] = None
    for _, _, _, _, sockaddr in infos:
        ip = ipaddress.ip_address(sockaddr[0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise HTTPException(status_code=400, detail="callback_url target IP is not allowed")
        if first_safe_ip is None:
            first_safe_ip = str(ip)
    if first_safe_ip is None:
        raise HTTPException(status_code=400, detail="callback_url host resolved to no usable IP")
    return first_safe_ip


def _validate_callback_url(url: str) -> str:
    """Reject non-HTTP(S) schemes and loopback/private/link-local targets (SSRF guard)."""
    _resolve_and_validate_callback(url)
    return url


def _post_callback_pinned(url: str, payload: bytes) -> None:
    """POST job result to the re-validated pinned IP without following redirects."""
    import http.client
    import ssl

    pinned_ip = _resolve_and_validate_callback(url)
    parsed = urlparse(url)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    if parsed.scheme == "https":
        class _PinnedHTTPS(http.client.HTTPSConnection):
            def connect(self):
                raw_sock = socket.create_connection((pinned_ip, self.port), self.timeout, self.source_address)
                ctx = ssl.create_default_context()
                self.sock = ctx.wrap_socket(raw_sock, server_hostname=parsed.hostname)

        conn: http.client.HTTPConnection = _PinnedHTTPS(parsed.hostname or pinned_ip, port=port, timeout=10)
    else:
        conn = http.client.HTTPConnection(pinned_ip, port=port, timeout=10)

    try:
        conn.request(
            "POST",
            path,
            body=payload,
            headers={
                "Host": parsed.netloc,
                "Content-Type": "application/json",
            },
        )
        resp = conn.getresponse()
        resp.read()
        if 300 <= resp.status < 400:
            raise ValueError(f"Redirects are not allowed for job callbacks (HTTP {resp.status})")
        if resp.status >= 400:
            raise ValueError(f"Job callback returned HTTP {resp.status}")
    finally:
        conn.close()


def create_job(
    body: Dict[str, Any],
    client_factory: Callable[[], AsyncAntigravity],
) -> Dict[str, Any]:
    """Validate and spawn a tracked background agy job."""
    if not _accepting_jobs:
        raise HTTPException(status_code=503, detail="Bridge is shutting down and not accepting new jobs")

    raw_prompt = body.get("prompt")
    if not isinstance(raw_prompt, str) or not raw_prompt.strip():
        raise HTTPException(status_code=400, detail="prompt is required")
    prompt = raw_prompt.strip()

    callback_url = body.get("callback_url")
    if callback_url is not None:
        if not isinstance(callback_url, str):
            raise HTTPException(status_code=400, detail="callback_url must be a valid http(s) URL")
        callback_url = _validate_callback_url(callback_url)

    job_id = f"job-{uuid.uuid4().hex[:10]}"
    raw_model = body.get("model")
    if raw_model is not None and not isinstance(raw_model, str):
        raise HTTPException(status_code=400, detail="model must be a string")
    model = clean_model_name(raw_model or "gemini-4-hydrogen-low")
    raw_cwd = body.get("cwd")
    if raw_cwd is not None and not isinstance(raw_cwd, str):
        raise HTTPException(status_code=400, detail="cwd must be a string")
    cwd = validate_path_override(
        raw_cwd,
        allow_env="AGY_BRIDGE_ALLOW_CWD_OVERRIDE",
        allowlist_env="AGY_BRIDGE_ALLOWED_CWDS",
        label="cwd",
    )
    raw_home = body.get("home")
    if raw_home is not None and not isinstance(raw_home, str):
        raise HTTPException(status_code=400, detail="home must be a string")
    home = validate_path_override(
        raw_home,
        allow_env="AGY_BRIDGE_ALLOW_HOME_OVERRIDE",
        allowlist_env="AGY_BRIDGE_ALLOWED_HOMES",
        label="home",
    )
    effort = body.get("effort")
    if effort is not None and not isinstance(effort, str):
        raise HTTPException(status_code=400, detail="effort must be a string")
    conversation_id = body.get("conversation_id")
    if conversation_id is not None and not isinstance(conversation_id, str):
        raise HTTPException(status_code=400, detail="conversation_id must be a string")
    continue_recent = bool(body.get("continue_recent", True)) if not conversation_id else False
    temp_cwd = None
    if cwd is None:
        import tempfile

        temp_cwd = tempfile.mkdtemp(prefix="agy_job_")
        cwd = temp_cwd

    _jobs[job_id] = {"job_id": job_id, "status": "running", "model": model, "cwd": cwd}

    async def _run_job() -> None:
        client = client_factory()
        callback_payload: Optional[bytes] = None
        try:
            async with get_concurrency_semaphore():
                resp = await client.chat(
                    prompt=prompt,
                    conversation_id=conversation_id,
                    model=model,
                    cwd=cwd,
                    effort=effort,
                    home=home,
                    dangerously_skip_permissions=True,
                    mode="accept-edits",
                    continue_recent=continue_recent,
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
        except asyncio.CancelledError:
            _jobs[job_id].update({"status": "cancelled", "error": "Job cancelled"})
            raise
        except Exception as exc:
            logger.error("Async job %s failed: %s", job_id, exc, exc_info=True)
            public_err = (
                exc.public_message
                if isinstance(exc, AntigravityError)
                else "An unexpected internal error occurred."
            )
            _jobs[job_id].update({"status": "failed", "error": public_err})
        finally:
            if callback_url:
                callback_payload = json.dumps(_jobs[job_id]).encode("utf-8")
            if temp_cwd:
                import shutil

                shutil.rmtree(temp_cwd, ignore_errors=True)
            _job_finished_at[job_id] = time.time()
            prune_completed_jobs()

        if callback_url and callback_payload is not None:
            try:
                await asyncio.to_thread(
                    _post_callback_pinned,
                    callback_url,
                    callback_payload,
                )
            except Exception as cb_exc:
                logger.warning("Job %s callback failed: %s", job_id, cb_exc)

    task = asyncio.create_task(_run_job())
    _active_job_tasks.add(task)
    task.add_done_callback(_active_job_tasks.discard)
    return {"job_id": job_id, "status": "running"}


def get_job(job_id: str) -> Dict[str, Any]:
    """Return status/result for `job_id` or raise 404."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return job


async def shutdown_jobs(grace_seconds: Optional[float] = None) -> None:
    """Stop accepting new jobs, wait for grace period, and cancel remaining tasks."""
    set_accepting_jobs(False)
    if not _active_job_tasks:
        return

    timeout = SHUTDOWN_GRACE_SECONDS if grace_seconds is None else grace_seconds
    pending = set(_active_job_tasks)
    if timeout > 0:
        _, pending = await asyncio.wait(pending, timeout=timeout)

    if pending:
        for task in pending:
            task.cancel()
        try:
            await asyncio.wait_for(
                asyncio.gather(*pending, return_exceptions=True),
                timeout=2.0,
            )
        except asyncio.TimeoutError:
            logger.warning("Timed out waiting for %d cancelled job tasks", len(pending))
