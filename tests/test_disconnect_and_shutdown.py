from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import time
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from antigravity_sdk.bridge import jobs, routes, sessions
from antigravity_sdk.bridge.app import app, lifespan
from antigravity_sdk.client import AsyncAntigravity
from antigravity_sdk.process import (
    _active_processes,
    get_active_processes,
    run_agy_stream,
)
from antigravity_sdk.types import ChatResponse, ToolCallEvent


def _write_fake_agy(tmp_path: Path, body: str) -> str:
    script = tmp_path / "fake_agy.py"
    script.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return str(script)


def _wait_pid_gone(pid: int, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return True
        time.sleep(0.02)
    try:
        os.kill(pid, 0)
        return False
    except ProcessLookupError:
        return True


@pytest.fixture(autouse=True)
def _reset_phase3_state(tmp_path, monkeypatch):
    jobs._jobs.clear()
    jobs._job_finished_at.clear()
    jobs._active_job_tasks.clear()
    jobs.set_accepting_jobs(True)
    _active_processes.clear()
    sessions._session_map.clear()
    sessions._system_hashes.clear()
    sessions._session_last_used.clear()
    sessions._session_configs.clear()
    sessions._session_locks.clear()
    monkeypatch.setattr(sessions, "SESSION_FILE", str(tmp_path / "bridge_sessions.json"))
    monkeypatch.setattr(routes, "DISCONNECT_POLL_INTERVAL", 0.01)
    yield
    jobs._jobs.clear()
    jobs._job_finished_at.clear()
    jobs._active_job_tasks.clear()
    jobs.set_accepting_jobs(True)
    _active_processes.clear()
    sessions._session_map.clear()
    sessions._system_hashes.clear()
    sessions._session_last_used.clear()
    sessions._session_configs.clear()
    sessions._session_locks.clear()


def test_sse_disconnect_while_agy_is_silent(tmp_path):
    pid_file = tmp_path / "silent.pid"
    fake_agy = _write_fake_agy(
        tmp_path,
        f"""
import os, sys, time
_ = sys.stdin.readline()
with open({str(pid_file)!r}, "w") as f:
    f.write(str(os.getpid()))
time.sleep(60)
""",
    )
    disconnect_flag = False

    async def fake_is_disconnected(self):
        return disconnect_flag

    async def _run():
        nonlocal disconnect_flag
        real_client = AsyncAntigravity(agy_path=fake_agy)
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=real_client), patch.object(
            Request, "is_disconnected", fake_is_disconnected
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                req_task = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        headers={"x-session-id": "sse-silent"},
                        json={"model": "gemini-3.8-flash-high", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                    )
                )
                while not pid_file.exists():
                    await asyncio.sleep(0.01)
                disconnect_flag = True
                resp = await req_task
                assert resp.status_code == 200
                assert "assistant" in resp.text

    asyncio.run(_run())
    pid = int(pid_file.read_text(encoding="utf-8"))
    assert _wait_pid_gone(pid)
    assert get_active_processes() == []


def test_non_streaming_client_disconnect(tmp_path):
    pid_file = tmp_path / "nonstream.pid"
    fake_agy = _write_fake_agy(
        tmp_path,
        f"""
import os, sys, time
_ = sys.stdin.readline()
with open({str(pid_file)!r}, "w") as f:
    f.write(str(os.getpid()))
time.sleep(60)
""",
    )
    disconnect_flag = False

    async def fake_is_disconnected(self):
        return disconnect_flag

    async def _run():
        nonlocal disconnect_flag
        real_client = AsyncAntigravity(agy_path=fake_agy)
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=real_client), patch.object(
            Request, "is_disconnected", fake_is_disconnected
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                req_task = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        headers={"x-session-id": "nonstream-disc"},
                        json={"model": "gemini-3.8-flash-high", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                    )
                )
                while not pid_file.exists():
                    await asyncio.sleep(0.01)
                disconnect_flag = True
                res = await req_task
                assert res.status_code == 499

    asyncio.run(_run())
    pid = int(pid_file.read_text(encoding="utf-8"))
    assert _wait_pid_gone(pid)
    assert get_active_processes() == []


def test_disconnect_during_long_running_tool():
    tool_started = asyncio.Event()
    cleanup_called = asyncio.Event()
    disconnect_flag = False

    async def fake_is_disconnected(self):
        return disconnect_flag

    class FakeClient:
        async def stream_events(self, **kwargs):
            try:
                yield ToolCallEvent(event_type="tool_call", conversation_id="c-tool", tool_name="run_command")
                tool_started.set()
                await asyncio.sleep(60)
            finally:
                cleanup_called.set()

    async def _run():
        nonlocal disconnect_flag
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=FakeClient()), patch.object(
            Request, "is_disconnected", fake_is_disconnected
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                req_task = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        headers={"x-session-id": "tool-disc"},
                        json={"model": "gemini-3.8-flash-high", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                    )
                )
                await tool_started.wait()
                disconnect_flag = True
                resp = await req_task
                assert resp.status_code == 200

    asyncio.run(_run())
    assert cleanup_called.is_set()


def test_active_job_registration_and_completion():
    allow_finish = asyncio.Event()
    job_started = asyncio.Event()

    class FakeClient:
        async def chat(self, **kwargs):
            job_started.set()
            await allow_finish.wait()
            return ChatResponse(text="job done", conversation_id="cid-job")

    async def _run():
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=FakeClient()):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                res = await client.post("/v1/jobs", json={"prompt": "run task", "notify_discord": False})
                assert res.status_code == 200
                job_id = res.json()["job_id"]
                await job_started.wait()
                assert len(jobs._active_job_tasks) == 1
                allow_finish.set()
                await asyncio.gather(*list(jobs._active_job_tasks))
                assert len(jobs._active_job_tasks) == 0
                status_res = await client.get(f"/v1/jobs/{job_id}")
                assert status_res.status_code == 200
                assert status_res.json()["status"] == "completed"
                assert status_res.json()["response"] == "job done"

    asyncio.run(_run())


def test_failed_and_cancelled_job_states():
    class FailingClient:
        async def chat(self, **kwargs):
            raise RuntimeError("boom")

    async def _run_failed():
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=FailingClient()):
            created = jobs.create_job({"prompt": "fail", "notify_discord": False}, lambda: FailingClient())
            await asyncio.gather(*list(jobs._active_job_tasks))
            assert jobs.get_job(created["job_id"])["status"] == "failed"
            assert jobs.get_job(created["job_id"])["error"] == "An unexpected internal error occurred."

    asyncio.run(_run_failed())

    job_started = asyncio.Event()

    class SlowClient:
        async def chat(self, **kwargs):
            job_started.set()
            await asyncio.sleep(60)
            return ChatResponse(text="never", conversation_id="c")

    async def _run_cancelled():
        created = jobs.create_job({"prompt": "cancel me", "notify_discord": False}, lambda: SlowClient())
        await job_started.wait()
        await jobs.shutdown_jobs(grace_seconds=0.01)
        assert jobs.get_job(created["job_id"])["status"] == "cancelled"

    asyncio.run(_run_cancelled())


def test_completed_job_ttl_and_lru_pruning(monkeypatch):
    monkeypatch.setattr(jobs, "JOB_TTL_SECONDS", 10.0)
    monkeypatch.setattr(jobs, "JOB_MAX_ENTRIES", 2)

    jobs._jobs["running-1"] = {"job_id": "running-1", "status": "running"}
    jobs._jobs["expired-1"] = {"job_id": "expired-1", "status": "completed"}
    jobs._job_finished_at["expired-1"] = 100.0
    jobs._jobs["done-old"] = {"job_id": "done-old", "status": "completed"}
    jobs._job_finished_at["done-old"] = 200.0
    jobs._jobs["done-new-1"] = {"job_id": "done-new-1", "status": "completed"}
    jobs._job_finished_at["done-new-1"] = 205.0
    jobs._jobs["done-new-2"] = {"job_id": "done-new-2", "status": "completed"}
    jobs._job_finished_at["done-new-2"] = 206.0

    removed = jobs.prune_completed_jobs(now=210.0)
    assert removed == 2
    assert "running-1" in jobs._jobs
    assert "expired-1" not in jobs._jobs
    assert "done-old" not in jobs._jobs
    assert "done-new-1" in jobs._jobs
    assert "done-new-2" in jobs._jobs


def test_active_process_registry_add_and_remove(tmp_path):
    fake_agy = _write_fake_agy(
        tmp_path,
        """
import json, sys
_ = sys.stdin.readline()
print(json.dumps({"event": "init", "conversation_id": "c1", "init": {}}), flush=True)
print(json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "ok"}}), flush=True)
""",
    )

    async def _run():
        assert get_active_processes() == []
        seen_during_run = []
        async for _ in run_agy_stream("hi", agy_path=fake_agy):
            seen_during_run.append(len(get_active_processes()))
        assert any(count == 1 for count in seen_during_run)
        assert get_active_processes() == []

    asyncio.run(_run())


def test_graceful_shutdown_waits_for_active_job(monkeypatch):
    monkeypatch.setattr(jobs, "SHUTDOWN_GRACE_SECONDS", 1.0)
    job_started = asyncio.Event()

    class QuickClient:
        async def chat(self, **kwargs):
            job_started.set()
            await asyncio.sleep(0.05)
            return ChatResponse(text="finished in grace", conversation_id="cid-grace")

    async def _run():
        async with lifespan(app):
            created = jobs.create_job({"prompt": "grace", "notify_discord": False}, lambda: QuickClient())
            await job_started.wait()
        assert jobs.get_job(created["job_id"])["status"] == "completed"
        assert len(jobs._active_job_tasks) == 0

    asyncio.run(_run())


def test_forced_cleanup_after_shutdown_grace_timeout(monkeypatch):
    monkeypatch.setattr(jobs, "SHUTDOWN_GRACE_SECONDS", 0.02)
    job_started = asyncio.Event()

    class HangingClient:
        async def chat(self, **kwargs):
            job_started.set()
            await asyncio.sleep(60)
            return ChatResponse(text="never", conversation_id="c")

    async def _run():
        async with lifespan(app):
            created = jobs.create_job({"prompt": "hang", "notify_discord": False}, lambda: HangingClient())
            await job_started.wait()
        assert jobs.get_job(created["job_id"])["status"] == "cancelled"
        assert len(jobs._active_job_tasks) == 0
        # New jobs rejected while shutting down
        with pytest.raises(Exception) as exc_info:
            jobs.create_job({"prompt": "too late"}, lambda: HangingClient())
        assert getattr(exc_info.value, "status_code", None) == 503

    asyncio.run(_run())


def test_no_orphaned_subprocesses_after_app_shutdown(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "SHUTDOWN_GRACE_SECONDS", 0.02)
    pid_file = tmp_path / "shutdown_pids.json"
    fake_agy = _write_fake_agy(
        tmp_path,
        f"""
import json, os, subprocess, sys, time
_ = sys.stdin.readline()
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
with open({str(pid_file)!r}, "w") as f:
    json.dump({{"parent": os.getpid(), "child": child.pid}}, f)
time.sleep(60)
""",
    )

    async def _run():
        real_client = AsyncAntigravity(agy_path=fake_agy)
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=real_client):
            async with lifespan(app):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                    res = await client.post("/v1/jobs", json={"prompt": "spawn", "notify_discord": False})
                    assert res.status_code == 200
                    while not pid_file.exists():
                        await asyncio.sleep(0.01)

    asyncio.run(_run())
    pids = json.loads(pid_file.read_text(encoding="utf-8"))
    assert _wait_pid_gone(pids["parent"])
    assert _wait_pid_gone(pids["child"])
    assert get_active_processes() == []


def test_sse_task_cancellation_while_agy_is_silent(tmp_path, caplog):
    pid_file = tmp_path / "cancelled.pid"
    fake_agy = _write_fake_agy(
        tmp_path,
        f"""
import os, sys, time
_ = sys.stdin.readline()
with open({str(pid_file)!r}, "w") as f:
    f.write(str(os.getpid()))
time.sleep(60)
""",
    )

    async def fake_is_disconnected(self):
        return False

    async def _run():
        real_client = AsyncAntigravity(agy_path=fake_agy)
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=real_client), patch.object(
            Request, "is_disconnected", fake_is_disconnected
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                async def _consume():
                    async with client.stream(
                        "POST",
                        "/v1/chat/completions",
                        headers={"x-session-id": "sse-cancel"},
                        json={"model": "gemini-3.8-flash-high", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                    ) as resp:
                        async for _line in resp.aiter_lines():
                            pass

                stream_task = asyncio.create_task(_consume())
                while not pid_file.exists():
                    await asyncio.sleep(0.01)
                await asyncio.sleep(0.02)
                stream_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await stream_task

    asyncio.run(_run())
    assert "already running" not in caplog.text
    pid = int(pid_file.read_text(encoding="utf-8"))
    assert _wait_pid_gone(pid)
    assert get_active_processes() == []


def test_streaming_uniterated_response_does_not_leak_session_lock():
    from starlette.requests import Request as StarletteRequest
    from antigravity_sdk.bridge.models import ChatCompletionRequest, ChatMessage
    from antigravity_sdk.bridge.routes import chat_completions
    from antigravity_sdk.bridge.sessions import _session_locks

    async def _run():
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [(b"x-session-id", b"uniterated-stream-sess")],
        }
        req_obj = StarletteRequest(scope)
        body = ChatCompletionRequest(
            model="gemini-4-hydrogen-high",
            stream=True,
            messages=[ChatMessage(role="user", content="hello")],
        )
        resp = await chat_completions(body, req_obj)
        assert resp.status_code == 200
        lock = _session_locks.get("uniterated-stream-sess")
        assert lock is None or not lock.locked()

    asyncio.run(_run())


def test_ephemeral_stream_error_still_purges_artifacts():
    from antigravity_sdk.errors import ProcessTimeoutError
    from antigravity_sdk.types import InitEvent

    purged_cids = []

    class ErrorMidStreamClient:
        async def stream_events(self, **kwargs):
            yield InitEvent(event_type="init", conversation_id="ephem-err-cid")
            raise ProcessTimeoutError("timed out", timeout_seconds=1.0, conversation_id="ephem-err-cid")

    async def _run():
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=ErrorMidStreamClient()), patch(
            "antigravity_sdk.bridge.routes.purge_conversation_artifacts",
            side_effect=lambda cid, home=None: purged_cids.append(cid),
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                async with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    json={"model": "gemini-4-hydrogen-high", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                ) as resp:
                    assert resp.status_code == 200
                    async for _line in resp.aiter_lines():
                        pass

    asyncio.run(_run())
    assert purged_cids == ["ephem-err-cid"]
