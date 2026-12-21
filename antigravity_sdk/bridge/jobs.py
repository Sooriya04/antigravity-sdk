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


def _validate_callback_url(url: str) -> str:
    """Reject non-HTTP(S) schemes and loopback/private/link-local targets (SSRF guard)."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise HTTPException(status_code=400, detail="callback_url must be a valid http(s) URL")
    host = parsed.hostname
    if host.lower() in ("localhost", "localhost.localdomain"):
        raise HTTPException(status_code=400, detail="callback_url target is not allowed")
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"callback_url host resolution failed: {exc}") from exc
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
    return url


def create_job(
    body: Dict[str, Any],
    client_factory: Callable[[], AsyncAntigravity],
) -> Dict[str, Any]:
    """Validate and spawn a tracked background agy job."""
    if not _accepting_jobs:
        raise HTTPException(status_code=503, detail="Bridge is shutting down and not accepting new jobs")

    prompt = (body.get("prompt") or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt is required")

    callback_url = body.get("callback_url")
    if callback_url is not None:
        callback_url = _validate_callback_url(str(callback_url))

    job_id = f"job-{uuid.uuid4().hex[:10]}"
    model = clean_model_name(body.get("model") or "gemini-4-hydrogen-low")
    cwd = validate_path_override(
        body.get("cwd"),
        allow_env="AGY_BRIDGE_ALLOW_CWD_OVERRIDE",
        allowlist_env="AGY_BRIDGE_ALLOWED_CWDS",
        label="cwd",
    )
    validate_path_override(
        body.get("home"),
        allow_env="AGY_BRIDGE_ALLOW_HOME_OVERRIDE",
        allowlist_env="AGY_BRIDGE_ALLOWED_HOMES",
        label="home",
    )
    effort = body.get("effort")
    conversation_id = body.get("conversation_id")

    _jobs[job_id] = {"job_id": job_id, "status": "running", "model": model, "cwd": cwd}

    async def _run_job() -> None:
        client = client_factory()
        try:
            async with get_concurrency_semaphore():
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
        except asyncio.CancelledError:
            _jobs[job_id].update({"status": "cancelled", "error": "Job cancelled"})
            raise
        except Exception as exc:
            logger.error("Async job %s failed: %s", job_id, exc, exc_info=True)
            public_err = exc.public_message if isinstance(exc, AntigravityError) else str(exc)
            _jobs[job_id].update({"status": "failed", "error": public_err})
        finally:
            _job_finished_at[job_id] = time.time()
            prune_completed_jobs()

        if callback_url:
            try:
                import urllib.request

                class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
                    def redirect_request(self, req, fp, code, msg, headers, newurl):
                        raise urllib.error.HTTPError(newurl, code, "Redirects are not allowed for job callbacks", headers, fp)

                opener = urllib.request.build_opener(_NoRedirectHandler())
                req = urllib.request.Request(
                    callback_url,
                    data=json.dumps(_jobs[job_id]).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                await asyncio.to_thread(opener.open, req, timeout=10)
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
