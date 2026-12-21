from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from antigravity_sdk.bridge import sessions
from antigravity_sdk.bridge.app import app
from antigravity_sdk.errors import EmptyResponseError, ProcessExitError
from antigravity_sdk.process import _STDERR_MAX_BYTES, run_agy_stream
from antigravity_sdk.types import ChatResponse, ResultEvent, TextDeltaEvent, Usage


def _write_fake_agy(tmp_path: Path, body: str) -> str:
    script = tmp_path / "fake_agy.py"
    script.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return str(script)


@pytest.fixture(autouse=True)
def _clean_state(tmp_path, monkeypatch):
    sessions._session_map.clear()
    sessions._system_hashes.clear()
    sessions._session_last_used.clear()
    sessions._session_configs.clear()
    sessions._session_locks.clear()
    monkeypatch.setattr(sessions, "SESSION_FILE", str(tmp_path / "bridge_sessions.json"))
    yield
    sessions._session_map.clear()
    sessions._system_hashes.clear()
    sessions._session_last_used.clear()
    sessions._session_configs.clear()
    sessions._session_locks.clear()


def test_large_stderr_is_bounded_and_preserves_tail_for_error_reporting(tmp_path):
    fake_agy = _write_fake_agy(
        tmp_path,
        """
import sys
_ = sys.stdin.readline()
sys.stderr.write("NOISE_" * 30000 + "ROOT_CAUSE_TAIL")
sys.stderr.flush()
sys.exit(1)
""",
    )

    async def _run():
        async for _ in run_agy_stream("hi", agy_path=fake_agy):
            pass

    with pytest.raises(ProcessExitError) as exc_info:
        asyncio.run(_run())

    assert len(exc_info.value.stderr.encode("utf-8")) <= _STDERR_MAX_BYTES
    assert "ROOT_CAUSE_TAIL" in exc_info.value.stderr


@pytest.mark.parametrize("bad_status", ["FAILED", "ERROR", "CANCELLED"])
def test_sse_failed_error_cancelled_result_does_not_commit_hash(bad_status):
    async def fake_stream_events(**kwargs):
        yield TextDeltaEvent(event_type="text_delta", conversation_id="cid-bad", text="partial ")
        yield ResultEvent(event_type="result", conversation_id="cid-bad", status=bad_status)

    mock_client = MagicMock()
    mock_client.stream_events = fake_stream_events

    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
        tc = TestClient(app)
        res = tc.post(
            "/v1/chat/completions",
            headers={"x-session-id": f"sse-{bad_status}"},
            json={
                "model": "gemini-3.8-flash-high",
                "stream": True,
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "hi"},
                ],
            },
        )
    assert res.status_code == 200
    assert '"finish_reason": "error"' not in res.text
    assert '"error":' in res.text
    assert "agent_execution_error" in res.text
    assert '"finish_reason": "stop"' not in res.text
    assert f"sse-{bad_status}" not in sessions._system_hashes


def test_sse_success_behavior_preserved_and_commits_hash():
    async def fake_stream_events(**kwargs):
        yield TextDeltaEvent(event_type="text_delta", conversation_id="cid-ok", text="hello")
        yield ResultEvent(
            event_type="result",
            conversation_id="cid-ok",
            status="SUCCESS",
            usage=Usage(total_tokens=5),
        )

    mock_client = MagicMock()
    mock_client.stream_events = fake_stream_events

    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client), patch(
        "antigravity_sdk.bridge.routes.save_session_map_async", AsyncMock()
    ):
        tc = TestClient(app)
        res = tc.post(
            "/v1/chat/completions",
            headers={"x-session-id": "sse-ok"},
            json={
                "model": "gemini-3.8-flash-high",
                "stream": True,
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "hi"},
                ],
            },
        )
    assert res.status_code == 200
    assert '"finish_reason": "stop"' in res.text
    assert "data: [DONE]" in res.text
    assert "sse-ok" in sessions._system_hashes


def test_safe_session_lock_pruning_and_delete_cleanup():
    async def _run():
        busy_lock = sessions._get_session_lock("busy")
        await busy_lock.acquire()
        assert sessions.cleanup_session_lock("busy") is False
        assert "busy" in sessions._session_locks

        # Waiter on lock also prevents removal
        waiter = asyncio.create_task(busy_lock.acquire())
        await asyncio.sleep(0)
        assert sessions.cleanup_session_lock("busy") is False
        busy_lock.release()
        await waiter
        busy_lock.release()
        assert sessions.cleanup_session_lock("busy") is True
        assert "busy" not in sessions._session_locks

    asyncio.run(_run())

    # Delete endpoint also cleans up idle session lock
    sessions._session_map["del-sess"] = "cid-del"
    sessions._get_session_lock("del-sess")
    with patch("antigravity_sdk.bridge.routes.save_session_map"), patch(
        "antigravity_sdk.bridge.routes.purge_conversation_artifacts"
    ):
        tc = TestClient(app)
        res = tc.delete("/v1/conversations/del-sess")
    assert res.status_code == 200
    assert "del-sess" not in sessions._session_locks


def test_concurrent_metadata_purges_are_atomic_and_leave_no_temp_files(tmp_path, monkeypatch):
    cache_dir = tmp_path / ".gemini" / "antigravity-cli" / "cache"
    cache_dir.mkdir(parents=True)
    meta_file = cache_dir / "conversation_metadata.json"
    cids = [f"cid-{i}" for i in range(15)]
    meta_file.write_text(json.dumps({"conversations": {c: {"title": c} for c in cids}}), encoding="utf-8")

    orig_expanduser = os.path.expanduser
    monkeypatch.setattr(
        os.path,
        "expanduser",
        lambda p: str(tmp_path / p[2:]) if p.startswith("~/") else orig_expanduser(p),
    )

    async def _run():
        await asyncio.gather(*(asyncio.to_thread(sessions.purge_conversation_artifacts, c) for c in cids))

    asyncio.run(_run())
    assert json.loads(meta_file.read_text(encoding="utf-8"))["conversations"] == {}
    assert [p.name for p in cache_dir.iterdir()] == ["conversation_metadata.json"]


def test_empty_response_does_not_pollute_session_state(monkeypatch):
    monkeypatch.setenv("AGY_BRIDGE_ALLOW_CWD_OVERRIDE", "1")
    monkeypatch.setenv("AGY_BRIDGE_ALLOWED_CWDS", "/tmp")
    mock_client = MagicMock()
    mock_client.chat = AsyncMock(return_value=ChatResponse(text="", conversation_id="cid-empty"))

    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
        tc = TestClient(app)
        res = tc.post(
            "/v1/chat/completions",
            headers={"x-session-id": "empty-state"},
            json={
                "model": "gemini-3.8-flash-high",
                "cwd": "/tmp",
                "effort": "low",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
    assert res.status_code == 502
    assert res.json()["error"]["code"] == EmptyResponseError.error_code
    assert "empty-state" not in sessions._session_map
    assert "empty-state" not in sessions._session_last_used
    assert "empty-state" not in sessions._session_configs
