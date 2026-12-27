from __future__ import annotations

import asyncio
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from antigravity_sdk import (
    AgentExecutionError,
    Antigravity,
    AntigravityError,
    AsyncAntigravity,
    AuthenticationError,
    BinaryNotFoundError,
    EmptyResponseError,
    InvalidConfigurationError,
    ModelNotFoundError,
    ProcessExitError,
    ProcessStartError,
    ProcessTimeoutError,
    RateLimitError,
    ResultEvent,
    StreamProtocolError,
    TextDeltaEvent,
)
from antigravity_sdk.bridge.app import app
from antigravity_sdk.errors import classify_process_exit
from antigravity_sdk.process import find_agy_binary, run_agy_stream


def _make_mock_proc(
    *,
    returncode: int | None = 0,
    stdout_lines: list[bytes] | None = None,
    stderr_bytes: bytes = b"",
):
    proc = MagicMock()
    proc.returncode = returncode
    proc.stdin = MagicMock()
    proc.stdin.drain = AsyncMock()
    proc.stdout = MagicMock()
    if stdout_lines is not None:
        proc.stdout.readline = AsyncMock(side_effect=stdout_lines)
    else:
        proc.stdout.readline = AsyncMock(return_value=b"")
    proc.stderr = MagicMock()
    proc.stderr.read = AsyncMock(return_value=stderr_bytes)
    proc.wait = AsyncMock(return_value=returncode if returncode is not None else -15)
    proc.terminate = MagicMock()
    proc.kill = MagicMock()
    return proc


def test_find_agy_binary_raises_binary_not_found(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _: None)
    monkeypatch.setattr("os.path.isfile", lambda _: False)
    with pytest.raises(BinaryNotFoundError) as exc_info:
        find_agy_binary()
    assert isinstance(exc_info.value, FileNotFoundError)
    assert isinstance(exc_info.value, AntigravityError)
    assert exc_info.value.hint
    assert len(exc_info.value.searched_paths) > 0


def test_invalid_cwd_and_timeout_env(monkeypatch, tmp_path):
    missing = str(tmp_path / "does_not_exist")
    with pytest.raises(InvalidConfigurationError):
        asyncio.run(run_agy_stream("hi", cwd=missing, agy_path="/usr/bin/agy").__anext__())

    monkeypatch.setenv("AGY_TIMEOUT", "not-a-number")
    with pytest.raises(InvalidConfigurationError):
        asyncio.run(run_agy_stream("hi", agy_path="/usr/bin/agy").__anext__())
    with pytest.raises(InvalidConfigurationError):
        asyncio.run(AsyncAntigravity(agy_path="/usr/bin/agy").list_models())

    monkeypatch.setenv("AGY_TIMEOUT", "0")
    with pytest.raises(InvalidConfigurationError):
        asyncio.run(run_agy_stream("hi", agy_path="/usr/bin/agy").__anext__())
    with pytest.raises(InvalidConfigurationError):
        asyncio.run(AsyncAntigravity(agy_path="/usr/bin/agy").list_models())


def test_process_start_errors():
    async def _run_missing():
        with patch("asyncio.create_subprocess_exec", side_effect=FileNotFoundError("no such file")):
            async for _ in run_agy_stream("hi", agy_path="/bad/agy"):
                pass

    with pytest.raises(BinaryNotFoundError):
        asyncio.run(_run_missing())

    async def _run_oserror():
        with patch("asyncio.create_subprocess_exec", side_effect=PermissionError("denied")):
            async for _ in run_agy_stream("hi", agy_path="/bad/agy"):
                pass

    with pytest.raises(ProcessStartError):
        asyncio.run(_run_oserror())


def test_process_timeout_is_not_masked_by_nonzero_exit(monkeypatch):
    monkeypatch.setenv("AGY_TIMEOUT", "0.01")
    proc = _make_mock_proc(returncode=None, stderr_bytes=b"terminated")

    async def slow_readline():
        await asyncio.sleep(0.2)
        return b""

    def fake_terminate():
        proc.returncode = 1  # simulate non-zero exit on terminate

    proc.stdout.readline = slow_readline
    proc.terminate = fake_terminate

    async def _run():
        with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)):
            async for _ in run_agy_stream("hi", agy_path="/usr/bin/agy"):
                pass

    with pytest.raises(ProcessTimeoutError) as exc_info:
        asyncio.run(_run())
    assert isinstance(exc_info.value, TimeoutError)
    assert exc_info.value.timeout_seconds == 0.01


def test_stream_protocol_error_on_limit_overrun():
    proc = _make_mock_proc(returncode=0)
    proc.stdout.readline = AsyncMock(side_effect=ValueError("Separator is not found, and chunk exceed the limit"))

    async def _run():
        with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)):
            async for _ in run_agy_stream("hi", agy_path="/usr/bin/agy"):
                pass

    with pytest.raises(StreamProtocolError):
        asyncio.run(_run())


@pytest.mark.parametrize(
    "stderr,expected_cls,expected_status",
    [
        ("Error: unauthorized - please login", AuthenticationError, 401),
        ("HTTP 429: rate limit exceeded", RateLimitError, 429),
        ("unknown model: foo-bar", ModelNotFoundError, 404),
        ("something went wrong", ProcessExitError, 502),
    ],
)
def test_classify_process_exit(stderr, expected_cls, expected_status):
    err = classify_process_exit(1, stderr, conversation_id="conv-1")
    assert isinstance(err, expected_cls)
    assert err.http_status == expected_status
    assert err.conversation_id == "conv-1"
    payload = err.to_openai_error()
    assert payload["error"]["code"] == err.error_code
    assert payload["error"]["type"] == err.error_type


def test_chat_passes_add_dirs_and_raises_on_failed_result():
    captured_kwargs = {}

    async def fake_stream_events(**kwargs):
        captured_kwargs.update(kwargs)
        yield TextDeltaEvent(event_type="text_delta", text="partial", conversation_id="c1")
        yield ResultEvent(event_type="result", status="FAILED", conversation_id="c1")

    client = AsyncAntigravity(agy_path="/usr/bin/agy")
    client.stream_events = fake_stream_events  # type: ignore[method-assign]

    with pytest.raises(AgentExecutionError) as exc_info:
        asyncio.run(client.chat("hello", add_dirs=["/tmp"]))

    assert captured_kwargs["add_dirs"] == ["/tmp"]
    assert exc_info.value.status == "FAILED"
    assert exc_info.value.conversation_id == "c1"


def test_conversation_does_not_corrupt_history_on_error():
    client = Antigravity(agy_path="/usr/bin/agy")
    client._async_client.chat = AsyncMock(side_effect=ProcessTimeoutError("timed out", timeout_seconds=5))
    conv = client.conversation()

    with pytest.raises(ProcessTimeoutError):
        conv.say("hello")

    assert conv.history == []


def test_cli_prints_clean_error_without_traceback(capsys, monkeypatch):
    from antigravity_sdk import cli

    monkeypatch.setattr(sys, "argv", ["agy-sdk", "models"])
    with patch("antigravity_sdk.cli.Antigravity", side_effect=BinaryNotFoundError()):
        with pytest.raises(SystemExit) as exc_info:
            cli.main()

    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "Error:" in captured.err
    assert "Hint:" in captured.err
    assert "Traceback" not in captured.err


def test_bridge_returns_openai_formatted_errors():
    mock_client = MagicMock()
    mock_client.chat = AsyncMock(
        side_effect=RateLimitError("429 quota exceeded", returncode=1, stderr="429 quota exceeded")
    )

    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
        tc = TestClient(app)
        res = tc.post(
            "/v1/chat/completions",
            json={"model": "gemini-3.8-flash-high", "messages": [{"role": "user", "content": "hi"}]},
        )
    assert res.status_code == 429
    body = res.json()
    assert body["error"]["type"] == "rate_limit_error"
    assert body["error"]["code"] == "rate_limit_exceeded"
    assert "429" in body["error"]["message"]


def test_bridge_empty_response_returns_502_openai_error():
    from antigravity_sdk.bridge import sessions
    from antigravity_sdk.types import ChatResponse

    sessions._session_map.pop("empty-sess", None)
    mock_client = MagicMock()
    mock_client.chat = AsyncMock(return_value=ChatResponse(text="", conversation_id="c1"))

    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
        tc = TestClient(app)
        res = tc.post(
            "/v1/chat/completions",
            headers={"x-session-id": "empty-sess"},
            json={"model": "gemini-3.8-flash-high", "messages": [{"role": "user", "content": "hi"}]},
        )
    assert res.status_code == 502
    assert res.json()["error"]["code"] == EmptyResponseError.error_code
    assert "empty-sess" not in sessions._session_map


def test_bounded_stderr_reader_caps_memory():
    from antigravity_sdk.process import _read_stderr_bounded

    async def _run():
        reader = asyncio.StreamReader()
        reader.feed_data(b"A" * 50000 + b"B" * 30000)
        reader.feed_eof()
        return await _read_stderr_bounded(reader, max_bytes=1024)

    out = asyncio.run(_run())
    assert len(out) == 1024
    assert out == b"B" * 1024


def test_bridge_sse_surfaces_failed_result_status():
    async def fake_stream_events(**kwargs):
        yield TextDeltaEvent(event_type="text_delta", conversation_id="c-fail", text="partial ")
        yield ResultEvent(event_type="result", conversation_id="c-fail", status="FAILED")

    mock_client = MagicMock()
    mock_client.stream_events = fake_stream_events

    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
        tc = TestClient(app)
        res = tc.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-3.8-flash-high",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
    assert res.status_code == 200
    assert '"finish_reason": "error"' not in res.text
    assert '"error":' in res.text
    assert "agent_execution_error" in res.text
    assert '"finish_reason": "stop"' not in res.text


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "http://127.0.0.1:8080/hook",
        "http://169.254.169.254/latest/meta-data/",
        "http://localhost:9000/cb",
    ],
)
def test_jobs_rejects_ssrf_callback_url(bad_url):
    tc = TestClient(app)
    res = tc.post("/v1/jobs", json={"prompt": "hi", "callback_url": bad_url})
    assert res.status_code == 400


def test_bearer_auth_returns_openai_401(monkeypatch):
    monkeypatch.delenv("AGY_BRIDGE_NO_AUTH", raising=False)
    monkeypatch.setenv("AGY_BRIDGE_API_KEY", "secret-token")
    tc = TestClient(app)
    res = tc.get("/v1/conversations", headers={"Authorization": "Bearer wrong"})
    assert res.status_code == 401
    assert res.json()["error"]["type"] == "authentication_error"
    assert res.json()["error"]["code"] == "invalid_api_key"
