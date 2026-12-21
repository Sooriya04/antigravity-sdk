from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
import pytest

from antigravity_sdk.bridge import sessions
from antigravity_sdk.bridge.app import app
from antigravity_sdk.bridge.models import ChatCompletionResponseChoice, ChatMessage, ResponseMessage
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


def _parse_sse_payloads(raw_text: str) -> list[dict]:
    return [
        json.loads(line[len("data: "):])
        for line in raw_text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


def test_stream_options_include_usage_true_emits_final_usage_chunk(monkeypatch):
    tick = iter([1700000000, 1700000005, 1700000010, 1700000015])
    monkeypatch.setattr("antigravity_sdk.bridge.routes.time.time", lambda: next(tick))

    async def fake_stream(**kwargs):
        yield TextDeltaEvent(event_type="text_delta", conversation_id="cid-u1", text="Hello ")
        yield TextDeltaEvent(event_type="text_delta", conversation_id="cid-u1", text="world")
        yield ResultEvent(
            event_type="result",
            conversation_id="cid-u1",
            status="SUCCESS",
            usage=Usage(input_tokens=12, output_tokens=8, total_tokens=20),
        )

    mock_client = MagicMock()
    mock_client.stream_events = fake_stream

    async def _run():
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client), patch(
            "antigravity_sdk.bridge.routes.save_session_map_async", AsyncMock()
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as hc:
                res = await hc.post(
                    "/v1/chat/completions",
                    json={
                        "model": "antigravity/gemini-3.8-flash-high",
                        "stream": True,
                        "stream_options": {"include_usage": True},
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
        assert res.status_code == 200
        payloads = _parse_sse_payloads(res.text)
        # role, delta1, delta2, stop, usage
        assert len(payloads) == 5

        ids = {p["id"] for p in payloads}
        createds = {p["created"] for p in payloads}
        models = {p["model"] for p in payloads}
        assert len(ids) == 1
        assert createds == {1700000000}
        assert models == {"antigravity/gemini-3.8-flash-high"}

        usage_chunk = payloads[-1]
        assert usage_chunk["choices"] == []
        assert usage_chunk["usage"] == {
            "prompt_tokens": 12,
            "completion_tokens": 8,
            "total_tokens": 20,
        }
        assert res.text.strip().endswith("data: [DONE]")

    asyncio.run(_run())


def test_openai_client_receives_stream_usage_when_include_usage_true():
    async def fake_stream(**kwargs):
        yield TextDeltaEvent(event_type="text_delta", conversation_id="cid-oa", text="ok")
        yield ResultEvent(
            event_type="result",
            conversation_id="cid-oa",
            status="SUCCESS",
            usage=Usage(input_tokens=7, output_tokens=3, total_tokens=10),
        )

    mock_client = MagicMock()
    mock_client.stream_events = fake_stream

    async def _run():
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client), patch(
            "antigravity_sdk.bridge.routes.save_session_map_async", AsyncMock()
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1/v1") as hc:
                oa = openai.AsyncOpenAI(base_url="http://127.0.0.1/v1", api_key="test", http_client=hc)
                stream = await oa.chat.completions.create(
                    model="gemini-3.8-flash-high",
                    messages=[{"role": "user", "content": "hi"}],
                    stream=True,
                    stream_options={"include_usage": True},
                )
                chunks = [chunk async for chunk in stream]
        assert chunks[-1].choices == []
        assert chunks[-1].usage is not None
        assert chunks[-1].usage.prompt_tokens == 7
        assert chunks[-1].usage.completion_tokens == 3
        assert chunks[-1].usage.total_tokens == 10
        assert len({c.id for c in chunks}) == 1
        assert len({c.created for c in chunks}) == 1

    asyncio.run(_run())


@pytest.mark.parametrize("stream_options", [None, {"include_usage": False}])
def test_no_usage_chunk_when_include_usage_absent_or_false(stream_options):
    async def fake_stream(**kwargs):
        yield TextDeltaEvent(event_type="text_delta", conversation_id="cid-no-u", text="hi")
        yield ResultEvent(
            event_type="result",
            conversation_id="cid-no-u",
            status="SUCCESS",
            usage=Usage(input_tokens=5, output_tokens=2, total_tokens=7),
        )

    mock_client = MagicMock()
    mock_client.stream_events = fake_stream

    async def _run():
        body = {
            "model": "gemini-3.8-flash-high",
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        }
        if stream_options is not None:
            body["stream_options"] = stream_options
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client), patch(
            "antigravity_sdk.bridge.routes.save_session_map_async", AsyncMock()
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as hc:
                res = await hc.post("/v1/chat/completions", json=body)
        payloads = _parse_sse_payloads(res.text)
        assert all("usage" not in p for p in payloads)
        assert payloads[-1]["choices"][0]["finish_reason"] == "stop"

    asyncio.run(_run())


def test_response_uses_dedicated_response_message_schema():
    assert ChatCompletionResponseChoice.model_fields["message"].annotation is ResponseMessage
    assert ResponseMessage is not ChatMessage

    mock_client = MagicMock()
    mock_client.chat = AsyncMock(
        return_value=ChatResponse(
            text="hello",
            conversation_id="cid-resp",
            usage=Usage(input_tokens=3, output_tokens=2, total_tokens=5),
        )
    )

    async def _run():
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client), patch(
            "antigravity_sdk.bridge.routes.save_session_map_async", AsyncMock()
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as hc:
                res = await hc.post(
                    "/v1/chat/completions",
                    json={"model": "gemini-3.8-flash-high", "messages": [{"role": "user", "content": "hi"}]},
                )
        assert res.status_code == 200
        data = res.json()
        assert data["choices"][0]["message"] == {
            "role": "assistant",
            "content": "hello",
            "refusal": None,
        }
        assert data["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}

    asyncio.run(_run())
