from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
import pytest

from antigravity_sdk.bridge import sessions
from antigravity_sdk.bridge.app import app
from antigravity_sdk.bridge.prompting import clean_model_name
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


@pytest.mark.parametrize(
    "param,value",
    [
        ("temperature", 0.5),
        ("max_tokens", 128),
        ("max_completion_tokens", 128),
        ("top_p", 0.9),
        ("stop", ["\n"]),
        ("n", 2),
        ("seed", 42),
        ("presence_penalty", 0.1),
        ("frequency_penalty", 0.1),
        ("response_format", {"type": "json_object"}),
        ("tools", [{"type": "function", "function": {"name": "f"}}]),
        ("tool_choice", "auto"),
        ("parallel_tool_calls", False),
    ],
)
def test_unsupported_parameters_return_openai_400(param, value, monkeypatch):
    monkeypatch.setenv("AGY_BRIDGE_STRICT_PARAMS", "1")
    async def _run():
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=MagicMock()):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as hc:
                res = await hc.post(
                    "/v1/chat/completions",
                    json={
                        "model": "gemini-3.8-flash-high",
                        "messages": [{"role": "user", "content": "hi"}],
                        param: value,
                    },
                )
        assert res.status_code == 400
        err = res.json()["error"]
        assert err["type"] == "invalid_request_error"
        assert err["code"] == "unsupported_parameter"
        assert param in err["message"]

    asyncio.run(_run())


def test_openai_tool_and_sampling_params_tolerated_by_default():
    async def fake_chat(**kwargs):
        return ChatResponse(text="ok", conversation_id="cid-tol", usage=Usage(total_tokens=2))

    mock_client = MagicMock()
    mock_client.chat = fake_chat

    async def _run():
        import os
        with patch.dict(
            os.environ,
            {
                "AGY_BRIDGE_ALLOW_CWD_OVERRIDE": "1",
                "AGY_BRIDGE_ALLOWED_CWDS": "/tmp",
                "AGY_BRIDGE_ALLOW_HOME_OVERRIDE": "1",
                "AGY_BRIDGE_ALLOWED_HOMES": "/tmp",
            },
        ), patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client), patch(
            "antigravity_sdk.bridge.routes.save_session_map_async", AsyncMock()
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as hc:
                res = await hc.post(
                    "/v1/chat/completions",
                    json={
                        "model": "gemini-4-hydrogen-low",
                        "messages": [{"role": "user", "content": "hello"}],
                        "temperature": 0.7,
                        "max_tokens": 512,
                        "tools": [{"type": "function", "function": {"name": "f"}}],
                        "tool_choice": "auto",
                    },
                )
        assert res.status_code == 200

    asyncio.run(_run())


def test_supported_parameters_are_forwarded_and_handled(tmp_path):
    captured = {}

    async def fake_chat(**kwargs):
        captured.update(kwargs)
        return ChatResponse(text="ok", conversation_id="cid-sup", usage=Usage(total_tokens=4))

    mock_client = MagicMock()
    mock_client.chat = fake_chat

    async def _run():
        import os
        with patch.dict(
            os.environ,
            {
                "AGY_BRIDGE_ALLOW_CWD_OVERRIDE": "1",
                "AGY_BRIDGE_ALLOWED_CWDS": str(tmp_path),
                "AGY_BRIDGE_ALLOW_HOME_OVERRIDE": "1",
                "AGY_BRIDGE_ALLOWED_HOMES": "/tmp",
            },
        ), patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client), patch(
            "antigravity_sdk.bridge.routes.save_session_map_async", AsyncMock()
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as hc:
                res = await hc.post(
                    "/v1/chat/completions",
                    json={
                        "model": "antigravity/gemini-3.8-flash-high",
                        "messages": [{"role": "user", "content": "hello"}],
                        "stream": False,
                        "stream_options": {"include_usage": False},
                        "user": "u-1",
                        "session_id": "s-1",
                        "prompt_cache_key": "p-1",
                        "effort": "high",
                        "cwd": str(tmp_path),
                        "home": "/tmp/home",
                        "n": 1,
                    },
                )
        assert res.status_code == 200
        assert captured["model"] == "gemini-3.8-flash-high"
        assert captured["effort"] == "high"
        assert captured["cwd"] == str(tmp_path)
        assert sessions._session_map["s-1"] == "cid-sup"
        assert sessions._session_configs["s-1"]["home"] == "/tmp/home"

    asyncio.run(_run())


def test_models_endpoint_deduplicates_and_excludes_auto_expansion():
    mock_client = MagicMock()
    mock_client.list_models = AsyncMock(
        return_value=["gemini-3.8-flash-high", "gemini-3.8-flash-high", "claude-sonnet-4-6"]
    )

    async def _run():
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as hc:
                res = await hc.get("/v1/models")
                assert res.status_code == 200
                body = res.json()
                assert body["object"] == "list"
                ids = [m["id"] for m in body["data"]]
                assert ids == ["gemini-3.8-flash-high", "claude-sonnet-4-6"]
                assert all(m["object"] == "model" and m["owned_by"] == "antigravity" for m in body["data"])

                # Retrieve existing model (plain and prefixed)
                r_ok = await hc.get("/v1/models/gemini-3.8-flash-high")
                assert r_ok.status_code == 200
                assert r_ok.json()["id"] == "gemini-3.8-flash-high"

                r_prefixed = await hc.get("/v1/models/antigravity/claude-sonnet-4-6")
                assert r_prefixed.status_code == 200
                assert r_prefixed.json()["id"] == "claude-sonnet-4-6"

                # Unknown model -> OpenAI 404
                r_404 = await hc.get("/v1/models/nonexistent-model")
                assert r_404.status_code == 404
                assert r_404.json()["error"]["type"] == "not_found_error"
                assert r_404.json()["error"]["code"] == "not_found"

    asyncio.run(_run())


def test_clean_model_name_aliases_and_prefixes():
    assert clean_model_name("antigravity/gemini-3.8-flash-high") == "gemini-3.8-flash-high"
    assert clean_model_name("ag/claude-sonnet-4-6") == "claude-sonnet-4-6"
    assert clean_model_name("antigravity-bridge/gpt-oss-120b-medium") == "gpt-oss-120b-medium"
    assert clean_model_name("auto") == "gemini-4-hydrogen-high"
    # Unknown prefix or non-alias name is not silently rewritten
    assert clean_model_name("openai/gpt-4") == "openai/gpt-4"
    assert clean_model_name("standard") == "standard"


def test_identical_initial_prompts_without_session_id_are_isolated():
    seen_conv_ids = []
    counter = 0

    async def fake_chat(prompt, conversation_id=None, **kwargs):
        nonlocal counter
        counter += 1
        seen_conv_ids.append(conversation_id)
        return ChatResponse(text=f"reply-{counter}", conversation_id=f"cid-{counter}")

    mock_client = MagicMock()
    mock_client.chat = fake_chat

    async def _run():
        import os
        with patch.dict(
            os.environ,
            {
                "AGY_BRIDGE_ALLOW_CWD_OVERRIDE": "1",
                "AGY_BRIDGE_ALLOWED_CWDS": "/tmp",
                "AGY_BRIDGE_ALLOW_HOME_OVERRIDE": "1",
                "AGY_BRIDGE_ALLOWED_HOMES": "/tmp",
            },
        ), patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client), patch(
            "antigravity_sdk.bridge.routes.save_session_map_async", AsyncMock()
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as hc:
                for _ in range(2):
                    res = await hc.post(
                        "/v1/chat/completions",
                        json={"model": "gemini-3.8-flash-high", "messages": [{"role": "user", "content": "Hello!"}]},
                    )
                    assert res.status_code == 200

                # Explicit x-session-id still maintains continuity
                r1 = await hc.post(
                    "/v1/chat/completions",
                    headers={"x-session-id": "explicit-1"},
                    json={"model": "gemini-3.8-flash-high", "messages": [{"role": "user", "content": "Turn 1"}]},
                )
                r2 = await hc.post(
                    "/v1/chat/completions",
                    headers={"x-session-id": "explicit-1"},
                    json={"model": "gemini-3.8-flash-high", "messages": [{"role": "user", "content": "Turn 2"}]},
                )
                assert r1.status_code == 200 and r2.status_code == 200

    asyncio.run(_run())
    assert seen_conv_ids == [None, None, None, "cid-3"]


def test_openai_async_client_end_to_end_models_chat_and_errors(monkeypatch):
    monkeypatch.setenv("AGY_BRIDGE_STRICT_PARAMS", "1")
    mock_client = MagicMock()
    mock_client.list_models = AsyncMock(return_value=["gemini-3.8-flash-high"])
    mock_client.chat = AsyncMock(
        return_value=ChatResponse(
            text="hi back",
            conversation_id="cid-oa",
            usage=Usage(input_tokens=2, output_tokens=2, total_tokens=4),
        )
    )

    async def fake_stream(**kwargs):
        yield TextDeltaEvent(event_type="text_delta", conversation_id="cid-oa-s", text="streamed")
        yield ResultEvent(
            event_type="result",
            conversation_id="cid-oa-s",
            status="SUCCESS",
            usage=Usage(input_tokens=1, output_tokens=1, total_tokens=2),
        )

    mock_client.stream_events = fake_stream

    async def _run():
        import os
        with patch.dict(
            os.environ,
            {
                "AGY_BRIDGE_ALLOW_CWD_OVERRIDE": "1",
                "AGY_BRIDGE_ALLOWED_CWDS": "/tmp",
                "AGY_BRIDGE_ALLOW_HOME_OVERRIDE": "1",
                "AGY_BRIDGE_ALLOWED_HOMES": "/tmp",
            },
        ), patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client), patch(
            "antigravity_sdk.bridge.routes.save_session_map_async", AsyncMock()
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1/v1") as hc:
                oa = openai.AsyncOpenAI(base_url="http://127.0.0.1/v1", api_key="test", http_client=hc)

                models = await oa.models.list()
                assert [m.id for m in models.data] == ["gemini-3.8-flash-high"]

                m = await oa.models.retrieve("gemini-3.8-flash-high")
                assert m.id == "gemini-3.8-flash-high"

                with pytest.raises(openai.NotFoundError):
                    await oa.models.retrieve("missing-model")

                with pytest.raises(openai.BadRequestError) as exc_unsup:
                    await oa.chat.completions.create(
                        model="gemini-3.8-flash-high",
                        messages=[{"role": "user", "content": "hi"}],
                        temperature=0.7,
                    )
                assert exc_unsup.value.body["code"] == "unsupported_parameter"

                resp = await oa.chat.completions.create(
                    model="gemini-3.8-flash-high",
                    messages=[{"role": "user", "content": "hi"}],
                )
                assert resp.choices[0].message.content == "hi back"

                stream = await oa.chat.completions.create(
                    model="gemini-3.8-flash-high",
                    messages=[{"role": "user", "content": "hi"}],
                    stream=True,
                )
                parts = [c.choices[0].delta.content or "" async for c in stream if c.choices]
                assert "".join(parts) == "streamed"

    asyncio.run(_run())
