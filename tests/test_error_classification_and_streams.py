from __future__ import annotations

import asyncio
import json
import stat
import sys
from pathlib import Path
from unittest.mock import patch

import httpx
import openai
import pytest

from antigravity_sdk import (
    AuthenticationError,
    AuthorizationError,
    ModelNotFoundError,
    ProcessExitError,
    RateLimitError,
    StreamProtocolError,
    UpstreamServiceError,
)
from antigravity_sdk.bridge import sessions
from antigravity_sdk.bridge.app import app
from antigravity_sdk.client import AsyncAntigravity
from antigravity_sdk.errors import classify_process_exit
from antigravity_sdk.process import run_agy_stream


def _write_fake_agy(tmp_path: Path, body: str, name: str = "fake_agy.py") -> str:
    script = tmp_path / name
    script.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return str(script)


@pytest.fixture(autouse=True)
def _clean_bridge_state(tmp_path, monkeypatch):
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


@pytest.mark.parametrize(
    "stderr,expected_cls,expected_status,expected_type,expected_code",
    [
        # 1. Authentication (401)
        ("HTTP 401 unauthorized", AuthenticationError, 401, "authentication_error", "authentication_failed"),
        ("authentication required: not logged in", AuthenticationError, 401, "authentication_error", "authentication_failed"),
        # Authentication takes precedence over generic permission denied if both appear
        ("unauthorized: permission denied for session", AuthenticationError, 401, "authentication_error", "authentication_failed"),
        # 2. Authorization (403)
        ("HTTP 403 Forbidden", AuthorizationError, 403, "permission_error", "authorization_failed"),
        ("permission denied for workspace", AuthorizationError, 403, "permission_error", "authorization_failed"),
        ("access denied by policy", AuthorizationError, 403, "permission_error", "authorization_failed"),
        # 3. Rate limit (429)
        ("HTTP 429 too many requests", RateLimitError, 429, "rate_limit_error", "rate_limit_exceeded"),
        # 4. Model not found (404)
        ("unknown model: foo-1", ModelNotFoundError, 404, "invalid_request_error", "model_not_found"),
        # 5. Upstream service / network (502)
        ("ECONNREFUSED: connection refused to upstream", UpstreamServiceError, 502, "server_error", "upstream_error"),
        ("connection reset by peer", UpstreamServiceError, 502, "server_error", "upstream_error"),
        ("Temporary failure in name resolution", UpstreamServiceError, 502, "server_error", "upstream_error"),
        ("HTTP 503 Service Unavailable", UpstreamServiceError, 502, "server_error", "upstream_error"),
        ("Bad Gateway from upstream", UpstreamServiceError, 502, "server_error", "upstream_error"),
        # 6. Generic fallback (502)
        ("unexpected panic in worker", ProcessExitError, 502, "server_error", "process_exit_error"),
    ],
)
def test_classification_rules_and_precedence(
    stderr, expected_cls, expected_status, expected_type, expected_code
):
    err = classify_process_exit(1, stderr, conversation_id="c-cls")
    assert type(err) is expected_cls
    assert err.http_status == expected_status
    assert err.error_type == expected_type
    assert err.error_code == expected_code
    assert err.stderr == stderr
    # Raw stderr must not leak in public OpenAI payload
    assert stderr not in err.to_openai_error()["error"]["message"]


def test_malformed_stdout_followed_by_zero_exit_raises_stream_protocol_error(tmp_path):
    fake_agy = _write_fake_agy(
        tmp_path,
        """
import sys
_ = sys.stdin.readline()
print("<html>502 Bad Gateway SECRET_INTERNAL</html>", flush=True)
print("not valid json", flush=True)
sys.exit(0)
""",
    )

    async def _run():
        async for _ in run_agy_stream("hi", agy_path=fake_agy):
            pass

    with pytest.raises(StreamProtocolError) as exc_info:
        asyncio.run(_run())
    assert "SECRET_INTERNAL" not in exc_info.value.public_message
    assert exc_info.value.http_status == 502


def test_malformed_stdout_mixed_with_valid_events_succeeds(tmp_path):
    fake_agy = _write_fake_agy(
        tmp_path,
        """
import json, sys
_ = sys.stdin.readline()
print("INFO: warming up", flush=True)
print(json.dumps({"event": "init", "conversation_id": "c-mix", "init": {}}), flush=True)
print(json.dumps({
    "event": "step_update",
    "step_update": {"step_type": "agent_response", "text_delta": "ok", "step_index": 0},
}), flush=True)
print(json.dumps({
    "event": "result",
    "result": {"status": "SUCCESS", "response": "ok"},
}), flush=True)
""",
    )

    async def _run():
        client = AsyncAntigravity(agy_path=fake_agy)
        resp = await client.chat("hi")
        assert resp.text == "ok"
        assert resp.conversation_id == "c-mix"

    asyncio.run(_run())


def test_empty_stdout_with_zero_exit_preserves_empty_response_behavior(tmp_path):
    fake_agy = _write_fake_agy(
        tmp_path,
        """
import sys
_ = sys.stdin.readline()
sys.exit(0)
""",
    )

    async def _run():
        client = AsyncAntigravity(agy_path=fake_agy)
        resp = await client.chat("hi")
        assert resp.text == ""

    asyncio.run(_run())


def test_openai_client_receives_403_permission_denied_and_502_upstream_without_leaking_stderr(tmp_path):
    forbidden_agy = _write_fake_agy(
        tmp_path,
        "import sys; sys.stdin.readline(); sys.stderr.write('403 forbidden: /secret/path\\n'); sys.exit(1)",
        name="forbidden_agy.py",
    )
    upstream_agy = _write_fake_agy(
        tmp_path,
        "import sys; sys.stdin.readline(); sys.stderr.write('connection refused: 10.0.0.5:8080\\n'); sys.exit(1)",
        name="upstream_agy.py",
    )
    malformed_agy = _write_fake_agy(
        tmp_path,
        "import sys; sys.stdin.readline(); print('GARBAGE_SECRET_HTML'); sys.exit(0)",
        name="malformed_agy.py",
    )

    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1/v1") as hc:
            oa = openai.AsyncOpenAI(base_url="http://127.0.0.1/v1", api_key="test", http_client=hc, max_retries=0)

            with patch("antigravity_sdk.bridge.routes.get_client", return_value=AsyncAntigravity(agy_path=forbidden_agy)):
                with pytest.raises(openai.PermissionDeniedError) as exc_403:
                    await oa.chat.completions.create(
                        model="gemini-3.8-flash-high",
                        messages=[{"role": "user", "content": "hi"}],
                    )
                assert exc_403.value.status_code == 403
                assert exc_403.value.body["code"] == "authorization_failed"
                assert "/secret/path" not in exc_403.value.body["message"]

            with patch("antigravity_sdk.bridge.routes.get_client", return_value=AsyncAntigravity(agy_path=upstream_agy)):
                with pytest.raises(openai.APIStatusError) as exc_502:
                    await oa.chat.completions.create(
                        model="gemini-3.8-flash-high",
                        messages=[{"role": "user", "content": "hi"}],
                    )
                assert exc_502.value.status_code == 502
                assert exc_502.value.body["code"] == "upstream_error"
                assert "10.0.0.5" not in exc_502.value.body["message"]

            with patch("antigravity_sdk.bridge.routes.get_client", return_value=AsyncAntigravity(agy_path=malformed_agy)):
                with pytest.raises(openai.APIStatusError) as exc_mal:
                    await oa.chat.completions.create(
                        model="gemini-3.8-flash-high",
                        messages=[{"role": "user", "content": "hi"}],
                    )
                assert exc_mal.value.status_code == 502
                assert exc_mal.value.body["code"] == "stream_protocol_error"
                assert "GARBAGE_SECRET_HTML" not in exc_mal.value.body["message"]

    asyncio.run(_run())
