from __future__ import annotations

import asyncio
import json
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
import pytest

from antigravity_sdk.bridge import sessions
from antigravity_sdk.bridge.app import app
from antigravity_sdk.errors import (
    AuthenticationError,
    BinaryNotFoundError,
    InvalidConfigurationError,
    ModelNotFoundError,
    ProcessExitError,
    RateLimitError,
    classify_process_exit,
)
from antigravity_sdk.types import ChatResponse, ResultEvent, TextDeltaEvent, Usage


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


def test_raw_stderr_and_paths_never_appear_in_http_error_responses(caplog):
    secret_stderr = "Traceback (most recent call last):\n  File /home/sooriya/secret/token_123.py: unauthorized"
    err = classify_process_exit(1, secret_stderr, conversation_id="conv-x")
    assert isinstance(err, AuthenticationError)
    assert err.stderr == secret_stderr
    assert err.detail == secret_stderr
    assert "token_123" not in err.public_message

    mock_client = MagicMock()
    mock_client.chat = AsyncMock(side_effect=err)

    async def _run():
        with caplog.at_level(logging.ERROR, logger="antigravity.bridge.app"):
            with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1/v1") as hc:
                    oa = openai.AsyncOpenAI(base_url="http://127.0.0.1/v1", api_key="test", http_client=hc)
                    with pytest.raises(openai.AuthenticationError) as exc_info:
                        await oa.chat.completions.create(
                            model="gemini-3.8-flash-high",
                            messages=[{"role": "user", "content": "hi"}],
                        )
                    assert exc_info.value.status_code == 401
                    body_text = json.dumps(exc_info.value.body)
                    assert "token_123" not in body_text
                    assert "/home/sooriya" not in body_text
                    assert "Traceback" not in body_text

    asyncio.run(_run())
    assert "token_123" in caplog.text


def test_raw_stderr_and_paths_never_appear_in_sse_error_responses(caplog):
    secret_stderr = "FATAL at /var/private/agy_creds.json: rate limit 429"
    err = classify_process_exit(1, secret_stderr)
    assert isinstance(err, RateLimitError)

    async def failing_stream(**kwargs):
        yield TextDeltaEvent(event_type="text_delta", conversation_id="c-1", text="hi")
        raise err

    mock_client = MagicMock()
    mock_client.stream_events = failing_stream

    async def _run():
        with caplog.at_level(logging.ERROR, logger="antigravity.bridge.routes"):
            with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as hc:
                    res = await hc.post(
                        "/v1/chat/completions",
                        json={
                            "model": "gemini-3.8-flash-high",
                            "stream": True,
                            "messages": [{"role": "user", "content": "hi"}],
                        },
                    )
        assert res.status_code == 200
        assert "agy_creds.json" not in res.text
        assert "/var/private" not in res.text
        assert "rate_limit_exceeded" in res.text

    asyncio.run(_run())
    assert "agy_creds.json" in caplog.text


def test_local_filesystem_paths_not_exposed_for_binary_or_config_errors():
    bin_err = BinaryNotFoundError("Could not execute agy binary at '/home/sooriya/.local/bin/agy'.")
    cfg_err = InvalidConfigurationError("Working directory does not exist: /srv/secret/repo")

    for err, expected_status in ((bin_err, 503), (cfg_err, 400)):
        mock_client = MagicMock()
        mock_client.chat = AsyncMock(side_effect=err)

        async def _run():
            with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as hc:
                    res = await hc.post(
                        "/v1/chat/completions",
                        json={"model": "gemini-3.8-flash-high", "messages": [{"role": "user", "content": "hi"}]},
                    )
            assert res.status_code == expected_status
            assert "/home/sooriya" not in res.text
            assert "/srv/secret" not in res.text
            assert res.json()["error"]["code"] == err.error_code

        asyncio.run(_run())


def test_unexpected_exception_in_sse_does_not_leak_str_e(caplog):
    async def crashing_stream(**kwargs):
        yield TextDeltaEvent(event_type="text_delta", conversation_id="c-1", text="hi")
        raise RuntimeError("sqlite3 error at /tmp/internal_secret.db: secret_token")

    mock_client = MagicMock()
    mock_client.stream_events = crashing_stream

    async def _run():
        with caplog.at_level(logging.ERROR, logger="antigravity.bridge.routes"):
            with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as hc:
                    res = await hc.post(
                        "/v1/chat/completions",
                        json={
                            "model": "gemini-3.8-flash-high",
                            "stream": True,
                            "messages": [{"role": "user", "content": "hi"}],
                        },
                    )
        assert res.status_code == 200
        assert "internal_secret.db" not in res.text
        assert "secret_token" not in res.text
        assert "internal_error" in res.text

    asyncio.run(_run())
    assert "internal_secret.db" in caplog.text


def test_catchall_500_handler_returns_safe_openai_json(caplog):
    mock_client = MagicMock()
    mock_client.chat = AsyncMock(side_effect=RuntimeError("db_password=hunter2 at /etc/shadow"))

    async def _run():
        with caplog.at_level(logging.ERROR, logger="antigravity.bridge.app"):
            with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
                transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1/v1") as hc:
                    oa = openai.AsyncOpenAI(base_url="http://127.0.0.1/v1", api_key="test", http_client=hc)
                    with pytest.raises(openai.InternalServerError) as exc_info:
                        await oa.chat.completions.create(
                            model="gemini-3.8-flash-high",
                            messages=[{"role": "user", "content": "hi"}],
                        )
                    assert exc_info.value.status_code == 500
                    assert exc_info.value.body == {
                        "message": "An unexpected internal error occurred.",
                        "type": "server_error",
                        "code": "internal_error",
                    }
                    assert "hunter2" not in json.dumps(exc_info.value.body)

    asyncio.run(_run())
    assert "hunter2" in caplog.text


@pytest.mark.parametrize(
    "stderr,expected_cls,expected_status",
    [
        ("unauthorized: please login", AuthenticationError, 401),
        ("429 quota exceeded", RateLimitError, 429),
        ("unknown model: x", ModelNotFoundError, 404),
        ("segfault at 0x0", ProcessExitError, 502),
    ],
)
def test_existing_classifications_preserved_and_detail_retained(stderr, expected_cls, expected_status):
    err = classify_process_exit(1, stderr, conversation_id="c-diag")
    assert isinstance(err, expected_cls)
    assert err.http_status == expected_status
    assert err.stderr == stderr
    assert err.detail == stderr
    assert err.conversation_id == "c-diag"
    assert stderr not in err.to_openai_error()["error"]["message"]


def test_streaming_and_non_streaming_success_unaffected():
    mock_client = MagicMock()
    mock_client.chat = AsyncMock(
        return_value=ChatResponse(text="ok", conversation_id="c-ok", usage=Usage(total_tokens=3))
    )

    async def ok_stream(**kwargs):
        yield TextDeltaEvent(event_type="text_delta", conversation_id="c-ok", text="ok")
        yield ResultEvent(event_type="result", conversation_id="c-ok", status="SUCCESS", usage=Usage(total_tokens=3))

    mock_client.stream_events = ok_stream

    async def _run():
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client), patch(
            "antigravity_sdk.bridge.routes.save_session_map_async", AsyncMock()
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1/v1") as hc:
                oa = openai.AsyncOpenAI(base_url="http://127.0.0.1/v1", api_key="test", http_client=hc)
                r = await oa.chat.completions.create(
                    model="gemini-3.8-flash-high",
                    messages=[{"role": "user", "content": "hi"}],
                )
                assert r.choices[0].message.content == "ok"

                stream = await oa.chat.completions.create(
                    model="gemini-3.8-flash-high",
                    messages=[{"role": "user", "content": "hi"}],
                    stream=True,
                )
                chunks = [c async for c in stream if c.choices]
                assert "".join(c.choices[0].delta.content or "" for c in chunks) == "ok"

    asyncio.run(_run())


def test_nonzero_agy_exit_logs_error_once_at_api_boundary(tmp_path, caplog):
    import stat
    import sys
    from antigravity_sdk.client import AsyncAntigravity

    script = tmp_path / "fail_agy.py"
    script.write_text(
        f"#!{sys.executable}\nimport sys; sys.stdin.readline(); sys.stderr.write('401 unauthorized\\n'); sys.exit(1)\n",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)

    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as hc:
            with patch("antigravity_sdk.bridge.routes.get_client", return_value=AsyncAntigravity(agy_path=str(script))):
                # Non-streaming
                caplog.clear()
                with caplog.at_level(logging.DEBUG, logger="antigravity"):
                    res = await hc.post(
                        "/v1/chat/completions",
                        json={"model": "gemini-3.8-flash-high", "messages": [{"role": "user", "content": "hi"}]},
                    )
                assert res.status_code == 401
                err_records = [r for r in caplog.records if r.levelno == logging.ERROR]
                dbg_records = [r for r in caplog.records if r.levelno == logging.DEBUG and "agy exited with" in r.message]
                assert len(err_records) == 1
                assert err_records[0].name == "antigravity.bridge.app"
                assert len(dbg_records) == 1

                # Streaming
                caplog.clear()
                with caplog.at_level(logging.DEBUG, logger="antigravity"):
                    res_s = await hc.post(
                        "/v1/chat/completions",
                        json={
                            "model": "gemini-3.8-flash-high",
                            "stream": True,
                            "messages": [{"role": "user", "content": "hi"}],
                        },
                    )
                assert res_s.status_code == 200
                err_records_s = [r for r in caplog.records if r.levelno == logging.ERROR]
                dbg_records_s = [r for r in caplog.records if r.levelno == logging.DEBUG and "agy exited with" in r.message]
                assert len(err_records_s) == 1
                assert err_records_s[0].name == "antigravity.bridge.routes"
                assert len(dbg_records_s) == 1

    asyncio.run(_run())
