from __future__ import annotations

import asyncio
import base64
import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
import pytest

from antigravity_sdk.bridge import sessions
from antigravity_sdk.bridge.app import app
from antigravity_sdk.errors import (
    AuthenticationError,
    BinaryNotFoundError,
    ProcessTimeoutError,
    RateLimitError,
)
from antigravity_sdk.types import ResultEvent, TextDeltaEvent, Usage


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


def _make_openai_client(http_client: httpx.AsyncClient, api_key: str = "test") -> openai.AsyncOpenAI:
    return openai.AsyncOpenAI(base_url="http://127.0.0.1/v1", api_key=api_key, http_client=http_client)


def test_openai_client_empty_messages_and_malformed_body():
    async def _run():
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=MagicMock()):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1/v1") as hc:
                oa = _make_openai_client(hc)
                with pytest.raises(openai.BadRequestError) as exc_info:
                    await oa.chat.completions.create(model="gemini-3.8-flash-high", messages=[])
                assert exc_info.value.status_code == 400
                assert exc_info.value.body["type"] == "invalid_request_error"
                assert exc_info.value.body["code"] == "invalid_request"

                # Malformed request body -> 400 (not 422) in OpenAI error format
                raw_res = await hc.post("/chat/completions", json={"model": "gemini-3.8-flash-high"})
                assert raw_res.status_code == 400
                err = raw_res.json()["error"]
                assert err["type"] == "invalid_request_error"
                assert err["code"] == "invalid_request"
                assert "messages" in err["message"]

    asyncio.run(_run())


def test_openai_client_invalid_and_oversized_images():
    oversized_b64 = base64.b64encode(b"x" * (21 * 1024 * 1024)).decode("ascii")

    async def _run():
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=MagicMock()):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1/v1") as hc:
                oa = _make_openai_client(hc)
                with pytest.raises(openai.BadRequestError) as exc_bad:
                    await oa.chat.completions.create(
                        model="gemini-3.8-flash-high",
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,!!!invalid!!!"}},
                                ],
                            }
                        ],
                    )
                assert exc_bad.value.status_code == 400
                assert exc_bad.value.body["type"] == "invalid_request_error"

                with pytest.raises(openai.APIStatusError) as exc_big:
                    await oa.chat.completions.create(
                        model="gemini-3.8-flash-high",
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{oversized_b64}"}},
                                ],
                            }
                        ],
                    )
                assert exc_big.value.status_code == 413
                assert exc_big.value.body["code"] == "payload_too_large"

    asyncio.run(_run())


def test_openai_client_missing_session_and_auth_errors(monkeypatch):
    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as hc:
            res_404 = await hc.delete("/v1/conversations/does-not-exist")
            assert res_404.status_code == 404
            assert res_404.json()["error"]["type"] == "not_found_error"
            assert res_404.json()["error"]["code"] == "not_found"

        monkeypatch.delenv("AGY_BRIDGE_NO_AUTH", raising=False)
        monkeypatch.setenv("AGY_BRIDGE_API_KEY", "expected-secret")
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1/v1") as hc:
            oa = _make_openai_client(hc, api_key="wrong-secret")
            with pytest.raises(openai.AuthenticationError) as exc_auth:
                await oa.chat.completions.create(
                    model="gemini-3.8-flash-high",
                    messages=[{"role": "user", "content": "hi"}],
                )
            assert exc_auth.value.status_code == 401
            assert exc_auth.value.body["type"] == "authentication_error"
            assert exc_auth.value.body["code"] == "invalid_api_key"

    asyncio.run(_run())


@pytest.mark.parametrize(
    "exc,expected_cls,expected_status",
    [
        (AuthenticationError("not logged in", returncode=1), openai.AuthenticationError, 401),
        (RateLimitError("429 quota", returncode=1), openai.RateLimitError, 429),
        (BinaryNotFoundError(), openai.APIStatusError, 503),
        (ProcessTimeoutError("timed out", timeout_seconds=5), openai.APIStatusError, 504),
    ],
)
def test_openai_client_parses_sdk_error_statuses(exc, expected_cls, expected_status):
    mock_client = MagicMock()
    mock_client.chat = AsyncMock(side_effect=exc)

    async def _run():
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1/v1") as hc:
                oa = _make_openai_client(hc)
                with pytest.raises(expected_cls) as exc_info:
                    await oa.chat.completions.create(
                        model="gemini-3.8-flash-high",
                        messages=[{"role": "user", "content": "hi"}],
                    )
                assert exc_info.value.status_code == expected_status
                assert exc_info.value.body["code"] == exc.error_code

    asyncio.run(_run())


def test_sse_midstream_execution_failure_and_empty_response():
    async def fail_stream(**kwargs):
        yield TextDeltaEvent(event_type="text_delta", conversation_id="cid-fail", text="partial ")
        yield ResultEvent(event_type="result", conversation_id="cid-fail", status="FAILED")

    async def empty_stream(**kwargs):
        yield ResultEvent(event_type="result", conversation_id="cid-empty", status="SUCCESS", response="")

    async def _run():
        transport = httpx.ASGITransport(app=app)
        for idx, gen_fn in enumerate((fail_stream, empty_stream)):
            mock_client = MagicMock()
            mock_client.stream_events = gen_fn
            sess_key = f"sse-err-{idx}"
            with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as hc:
                    res = await hc.post(
                        "/v1/chat/completions",
                        headers={"x-session-id": sess_key},
                        json={
                            "model": "gemini-3.8-flash-high",
                            "stream": True,
                            "messages": [
                                {"role": "system", "content": "Sys"},
                                {"role": "user", "content": "hi"},
                            ],
                        },
                    )
            assert res.status_code == 200
            assert '"finish_reason": "error"' not in res.text
            assert '"finish_reason": "stop"' not in res.text
            assert res.text.count("data: [DONE]") == 1
            data_lines = [
                line[len("data: "):]
                for line in res.text.splitlines()
                if line.startswith("data: ") and line != "data: [DONE]"
            ]
            err_payload = json.loads(data_lines[-1])
            assert "error" in err_payload
            assert err_payload["error"]["code"] in ("agent_execution_error", "empty_response")
            assert sess_key not in sessions._session_map
            assert sess_key not in sessions._system_hashes

    asyncio.run(_run())


def test_openai_client_streaming_success_regression():
    async def ok_stream(**kwargs):
        yield TextDeltaEvent(event_type="text_delta", conversation_id="cid-ok", text="Hello ")
        yield TextDeltaEvent(event_type="text_delta", conversation_id="cid-ok", text="world!")
        yield ResultEvent(
            event_type="result",
            conversation_id="cid-ok",
            status="SUCCESS",
            usage=Usage(input_tokens=2, output_tokens=2, total_tokens=4),
        )

    mock_client = MagicMock()
    mock_client.stream_events = ok_stream

    async def _run():
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client), patch(
            "antigravity_sdk.bridge.routes.save_session_map_async", AsyncMock()
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1/v1") as hc:
                oa = _make_openai_client(hc)
                stream = await oa.chat.completions.create(
                    model="gemini-3.8-flash-high",
                    messages=[{"role": "user", "content": "hi"}],
                    stream=True,
                )
                collected = []
                finish_reasons = []
                async for chunk in stream:
                    if chunk.choices:
                        if chunk.choices[0].delta.content:
                            collected.append(chunk.choices[0].delta.content)
                        if chunk.choices[0].finish_reason:
                            finish_reasons.append(chunk.choices[0].finish_reason)
                assert "".join(collected) == "Hello world!"
                assert finish_reasons == ["stop"]

    asyncio.run(_run())


def test_signed_out_agy_returns_401_on_models_and_chat(tmp_path):
    script = tmp_path / "fake_agy_logged_out.py"
    script.write_text(
        """#!/usr/bin/env python3
import json, sys
if len(sys.argv) > 1 and sys.argv[1] == "models":
    sys.stderr.write("Error: Please sign in to Antigravity first.\\n")
    sys.exit(1)
_ = sys.stdin.readline()
sys.stdout.write(json.dumps({
    "event": "result",
    "conversation_id": "cid-auth",
    "result": {
        "status": "ERROR",
        "response": "Error: Please sign in to Antigravity first.",
    },
}) + "\\n")
sys.stdout.flush()
""",
        encoding="utf-8",
    )
    script.chmod(0o755)

    async def _run():
        from antigravity_sdk.client import AsyncAntigravity

        real_client = AsyncAntigravity(agy_path=str(script))
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=real_client):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as hc:
                models_res = await hc.get("/v1/models")
                assert models_res.status_code == 401
                models_err = models_res.json()["error"]
                assert models_err["type"] == "authentication_error"
                assert models_err["code"] == "authentication_failed"
                assert "Run 'agy' to sign in" in models_err["message"]

                model_res = await hc.get("/v1/models/gemini-3.8-flash-high")
                assert model_res.status_code == 401

                chat_res = await hc.post(
                    "/v1/chat/completions",
                    json={"model": "gemini-3.8-flash-high", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert chat_res.status_code == 401
                chat_err = chat_res.json()["error"]
                assert chat_err["type"] == "authentication_error"
                assert "Run 'agy' to sign in" in chat_err["message"]

                stream_res = await hc.post(
                    "/v1/chat/completions",
                    json={
                        "model": "gemini-3.8-flash-high",
                        "stream": True,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                assert stream_res.status_code == 200
                data_lines = [
                    line[len("data: "):]
                    for line in stream_res.text.splitlines()
                    if line.startswith("data: ") and line != "data: [DONE]"
                ]
                err_payload = json.loads(data_lines[-1])
                assert err_payload["error"]["type"] == "authentication_error"
                assert err_payload["error"]["code"] == "authentication_failed"
                assert "Run 'agy' to sign in" in err_payload["error"]["message"]

    asyncio.run(_run())


def test_startup_warns_when_agy_is_signed_out(caplog):
    import importlib

    bridge_app = importlib.import_module("antigravity_sdk.bridge.app")

    mock_client = MagicMock()
    mock_client.list_models = AsyncMock(
        side_effect=AuthenticationError("Error: Please sign in", returncode=1, stderr="Error: Please sign in")
    )

    async def _run():
        with caplog.at_level("WARNING", logger="antigravity.bridge.app"):
            with patch.object(bridge_app, "get_client", return_value=mock_client):
                await bridge_app._check_agy_auth_on_startup()

    asyncio.run(_run())
    assert "not signed in" in caplog.text
    assert "run 'agy' to sign in" in caplog.text.lower()
