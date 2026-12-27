from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from antigravity_sdk.bridge.app import _GENERATED_API_KEY, app


def test_auth_on_by_default_generates_key(monkeypatch):
    monkeypatch.delenv("AGY_BRIDGE_NO_AUTH", raising=False)
    monkeypatch.delenv("AGY_BRIDGE_API_KEY", raising=False)

    client = TestClient(app)
    r_unauth = client.get("/v1/models")
    assert r_unauth.status_code == 401
    assert r_unauth.json()["error"]["code"] == "invalid_api_key"

    # Health remains public
    assert client.get("/health").status_code == 200

    # Generated key works
    mock_client = MagicMock()
    mock_client.list_models = AsyncMock(return_value=["gemini-helium-high"])
    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
        r_ok = client.get(
            "/v1/models",
            headers={"Authorization": f"Bearer {_GENERATED_API_KEY}"},
        )
    assert r_ok.status_code == 200


def test_cors_disabled_by_default_and_origin_rejected(monkeypatch):
    monkeypatch.delenv("AGY_BRIDGE_CORS_ORIGINS", raising=False)
    client = TestClient(app)
    r = client.get("/health", headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "origin_not_allowed"
    assert "access-control-allow-origin" not in {k.lower() for k in r.headers}


def test_invalid_host_rejected(monkeypatch):
    client = TestClient(app)
    r = client.get("/health", headers={"Host": "evil.example:18790"})
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "invalid_host"


def test_post_requires_application_json():
    client = TestClient(app)
    r = client.post(
        "/v1/chat/completions",
        content=b'{"model":"auto","messages":[{"role":"user","content":"hi"}]}',
        headers={"Content-Type": "text/plain"},
    )
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "unsupported_media_type"


def test_server_no_auth_flag_sets_env(monkeypatch):
    monkeypatch.delenv("AGY_BRIDGE_NO_AUTH", raising=False)
    from antigravity_sdk.bridge import server

    with patch("uvicorn.run") as mock_run:
        server.main(host="127.0.0.1", port=18790, no_auth=True)
    assert os.environ.get("AGY_BRIDGE_NO_AUTH") == "1"
    mock_run.assert_called_once()


def test_http_cwd_and_home_rejected_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("AGY_BRIDGE_ALLOW_CWD_OVERRIDE", raising=False)
    monkeypatch.delenv("AGY_BRIDGE_ALLOW_HOME_OVERRIDE", raising=False)
    client = TestClient(app)

    r_cwd = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "cwd": str(tmp_path), "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r_cwd.status_code == 403

    r_home = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "home": str(tmp_path), "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r_home.status_code == 403

    r_job = client.post("/v1/jobs", json={"prompt": "hi", "cwd": str(tmp_path)})
    assert r_job.status_code == 403


def test_http_cwd_outside_allowlist_rejected(monkeypatch, tmp_path):
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    monkeypatch.setenv("AGY_BRIDGE_ALLOW_CWD_OVERRIDE", "1")
    monkeypatch.setenv("AGY_BRIDGE_ALLOWED_CWDS", str(allowed))

    client = TestClient(app)
    r = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "cwd": str(outside), "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 403


def test_sdk_defaults_skip_permissions_false(tmp_path):
    from antigravity_sdk import Antigravity, AsyncAntigravity

    sync_client = Antigravity(agy_path="/usr/bin/true")
    async_client = AsyncAntigravity(agy_path="/usr/bin/true")
    assert sync_client._async_client.dangerously_skip_permissions is False
    assert async_client.dangerously_skip_permissions is False


def test_user_and_prompt_cache_key_do_not_collide_sessions():
    from antigravity_sdk.bridge.models import ChatCompletionRequest, ChatMessage
    from antigravity_sdk.bridge.prompting import resolve_session_key

    r1 = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="A")],
        user="shared-user",
        prompt_cache_key="shared-cache",
    )
    r2 = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="B")],
        user="shared-user",
        prompt_cache_key="shared-cache",
    )
    k1 = resolve_session_key(r1, {})
    k2 = resolve_session_key(r2, {})
    assert k1.startswith("auto_")
    assert k2.startswith("auto_")
    assert k1 != k2


def test_auto_sessions_never_saved_and_receive_full_history(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock, patch
    from antigravity_sdk.bridge import sessions
    from antigravity_sdk.types import ChatResponse

    sessions._session_map["real-sess"] = "cid-real"
    sessions._session_last_used["real-sess"] = 1.0
    monkeypatch.setattr(sessions, "SESSION_MAX_ENTRIES", 1)

    seen_prompts = []

    async def fake_chat(prompt, **kwargs):
        seen_prompts.append(prompt)
        return ChatResponse(text="ok", conversation_id="cid-auto-1")

    mock_client = MagicMock()
    mock_client.chat = fake_chat

    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client), patch(
        "antigravity_sdk.bridge.routes.purge_conversation_artifacts"
    ) as mock_purge:
        client = TestClient(app)
        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-helium-high",
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "First"},
                    {"role": "assistant", "content": "Reply"},
                    {"role": "user", "content": "Second"},
                ],
            },
        )
    assert r.status_code == 200
    assert "System: Be brief." in seen_prompts[0]
    assert "User: First" in seen_prompts[0]
    assert "Assistant: Reply" in seen_prompts[0]
    assert "User: Second" in seen_prompts[0]
    assert list(sessions._session_map.keys()) == ["real-sess"]
    mock_purge.assert_called_once_with("cid-auto-1", None)


def test_edited_or_regenerated_history_rotates_and_replays():
    from unittest.mock import MagicMock, patch
    from antigravity_sdk.bridge import sessions
    from antigravity_sdk.types import ChatResponse

    sessions._session_map.clear()
    sessions._system_hashes.clear()
    sessions._session_history_hashes.clear()

    calls = []
    counter = 0

    async def fake_chat(prompt, conversation_id=None, **kwargs):
        nonlocal counter
        counter += 1
        calls.append((conversation_id, prompt))
        return ChatResponse(text=f"ans-{counter}", conversation_id=f"cid-{counter}")

    mock_client = MagicMock()
    mock_client.chat = fake_chat

    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
        client = TestClient(app)
        # Turn 1
        r1 = client.post(
            "/v1/chat/completions",
            headers={"x-session-id": "edit-test"},
            json={"model": "gemini-helium-high", "messages": [{"role": "user", "content": "Hello"}]},
        )
        assert r1.status_code == 200
        assert calls[-1][0] is None

        # Turn 2 (normal append -> resumes cid-1, sends only last msg)
        r2 = client.post(
            "/v1/chat/completions",
            headers={"x-session-id": "edit-test"},
            json={
                "model": "gemini-helium-high",
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "ans-1"},
                    {"role": "user", "content": "Follow up"},
                ],
            },
        )
        assert r2.status_code == 200
        assert calls[-1] == ("cid-1", "Follow up")

        # Turn 3 (user edited turn 1 -> must rotate to None and replay full history)
        r3 = client.post(
            "/v1/chat/completions",
            headers={"x-session-id": "edit-test"},
            json={
                "model": "gemini-helium-high",
                "messages": [
                    {"role": "user", "content": "Hello EDITED"},
                    {"role": "assistant", "content": "ans-1"},
                    {"role": "user", "content": "Follow up"},
                ],
            },
        )
        assert r3.status_code == 200
        assert calls[-1][0] is None
        assert "User: Hello EDITED" in calls[-1][1]
        assert "User: Follow up" in calls[-1][1]


def test_global_concurrency_semaphore_caps_parallel_calls(monkeypatch):
    import asyncio
    from unittest.mock import MagicMock, patch
    import httpx
    from antigravity_sdk.types import ChatResponse

    monkeypatch.setenv("AGY_BRIDGE_MAX_CONCURRENT", "2")
    in_flight = 0
    max_seen = 0

    async def fake_chat(**kwargs):
        nonlocal in_flight, max_seen
        in_flight += 1
        max_seen = max(max_seen, in_flight)
        await asyncio.sleep(0.05)
        in_flight -= 1
        return ChatResponse(text="ok", conversation_id="cid")

    mock_client = MagicMock()
    mock_client.chat = fake_chat

    async def _run():
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as hc:
                await asyncio.gather(
                    *(
                        hc.post(
                            "/v1/chat/completions",
                            json={"model": "gemini-helium-high", "messages": [{"role": "user", "content": f"q{i}"}]},
                        )
                        for i in range(6)
                    )
                )

    asyncio.run(_run())
    assert max_seen == 2


def test_purge_passes_session_home_on_delete_and_reset(monkeypatch, tmp_path):
    from unittest.mock import AsyncMock, MagicMock, patch
    from antigravity_sdk.bridge import sessions
    from antigravity_sdk.types import ChatResponse

    sessions._session_map.clear()
    sessions._session_configs.clear()
    sessions._cid_homes.clear()

    custom_home = str(tmp_path / "custom-home")
    monkeypatch.setenv("AGY_BRIDGE_ALLOW_HOME_OVERRIDE", "1")
    monkeypatch.setenv("AGY_BRIDGE_ALLOWED_HOMES", str(tmp_path))

    mock_client = MagicMock()
    mock_client.chat = AsyncMock(return_value=ChatResponse(text="ok", conversation_id="cid-home-1"))

    purged = []
    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client), patch(
        "antigravity_sdk.bridge.routes.purge_conversation_artifacts",
        side_effect=lambda cid, home=None: purged.append((cid, home)),
    ):
        client = TestClient(app)
        r = client.post(
            "/v1/chat/completions",
            headers={"x-session-id": "home-sess"},
            json={"model": "gemini-helium-high", "home": custom_home, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 200
        d = client.delete("/v1/conversations/home-sess")
        assert d.status_code == 200

    assert ("cid-home-1", custom_home) in purged


def test_default_model_ids_match_live_agy_models():
    from antigravity_sdk.bridge.models import ChatCompletionRequest
    from antigravity_sdk.bridge.prompting import clean_model_name
    from antigravity_sdk.bridge.routes import _DEFAULT_MODELS

    req = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}])
    assert req.model in _DEFAULT_MODELS
    assert clean_model_name("auto") in _DEFAULT_MODELS


def test_callback_url_blocks_dns_rebinding():
    import socket
    from unittest.mock import patch
    from fastapi import HTTPException
    from antigravity_sdk.bridge.jobs import _post_callback_pinned, _validate_callback_url

    # Initial validation sees public IP
    with patch("socket.getaddrinfo", return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 80))]):
        assert _validate_callback_url("http://rebind.example/hook") == "http://rebind.example/hook"

    # At delivery time, DNS rebinds to loopback -> must be blocked before connecting
    with patch("socket.getaddrinfo", return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 80))]):
        with pytest.raises(HTTPException) as exc:
            _post_callback_pinned("http://rebind.example/hook", b"{}")
        assert exc.value.status_code == 400


def test_bridge_startup_logs_user_execution_warning(caplog):
    import asyncio
    import getpass
    import logging
    from unittest.mock import AsyncMock, MagicMock, patch
    from antigravity_sdk.bridge.app import lifespan

    mock_client = MagicMock()
    mock_client.list_models = AsyncMock(return_value=["gemini-helium-high"])

    import importlib
    bridge_app_module = importlib.import_module("antigravity_sdk.bridge.app")

    async def _run():
        with patch.object(bridge_app_module, "get_client", return_value=mock_client):
            async with lifespan(app):
                pass

    with caplog.at_level(logging.WARNING, logger="antigravity.bridge.app"):
        asyncio.run(_run())

    expected = f"Anyone with this key can run commands as {getpass.getuser()}"
    assert any(expected in rec.message for rec in caplog.records)


def test_default_session_uses_isolated_empty_temp_workdir_and_cleans_up():
    import os
    from unittest.mock import MagicMock, patch
    from antigravity_sdk.bridge import sessions
    from antigravity_sdk.types import ChatResponse

    sessions._session_map.clear()
    sessions._session_temp_cwds.clear()

    seen_cwds = []

    async def fake_chat(prompt, cwd=None, **kwargs):
        seen_cwds.append(cwd)
        assert cwd is not None and os.path.isdir(cwd)
        assert os.listdir(cwd) == []
        return ChatResponse(text="ok", conversation_id="cid-tmp")

    mock_client = MagicMock()
    mock_client.chat = fake_chat

    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
        client = TestClient(app)
        # Persistent session: temp dir created and reused across turns, then removed on delete
        r1 = client.post(
            "/v1/chat/completions",
            headers={"x-session-id": "tmp-cwd-sess"},
            json={"model": "gemini-helium-high", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r1.status_code == 200
        sess_dir = seen_cwds[0]
        assert os.path.isdir(sess_dir)

        r_del = client.delete("/v1/conversations/tmp-cwd-sess")
        assert r_del.status_code == 200
        assert not os.path.exists(sess_dir)

        # Ephemeral auto_ session: temp dir created and cleaned up immediately after turn
        r2 = client.post(
            "/v1/chat/completions",
            json={"model": "gemini-helium-high", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r2.status_code == 200
        auto_dir = seen_cwds[1]
        assert auto_dir != sess_dir
        assert not os.path.exists(auto_dir)


def test_dynamic_models_ttl_cache_and_auto_alias_updates(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock, patch
    from antigravity_sdk.bridge import routes
    from antigravity_sdk.types import ChatResponse

    routes._models_cache_ts = 0.0
    routes._models_cache_list = []
    monkeypatch.setenv("AGY_BRIDGE_MODELS_TTL", "60")

    current_models = ["custom-model-v1", "custom-model-v2"]
    seen_chat_models = []

    async def fake_list_models():
        return list(current_models)

    async def fake_chat(prompt, model=None, **kwargs):
        seen_chat_models.append(model)
        return ChatResponse(text="ok", conversation_id="cid-m")

    mock_client = MagicMock()
    mock_client.list_models = fake_list_models
    mock_client.chat = fake_chat

    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
        client = TestClient(app)
        # First call populates cache
        r1 = client.get("/v1/models")
        assert r1.status_code == 200
        assert [m["id"] for m in r1.json()["data"]] == ["custom-model-v1", "custom-model-v2"]

        # auto resolves to custom-model-v1
        c1 = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert c1.status_code == 200
        assert seen_chat_models[-1] == "custom-model-v1"

        # Change agy models output while cache is still warm -> cached list returned
        current_models = ["custom-model-v3"]
        r2 = client.get("/v1/models")
        assert [m["id"] for m in r2.json()["data"]] == ["custom-model-v1", "custom-model-v2"]

        # Expire TTL -> new model list and auto alias picked up
        import time
        routes._models_cache_ts = time.monotonic() - 120.0
        r3 = client.get("/v1/models")
        assert [m["id"] for m in r3.json()["data"]] == ["custom-model-v3"]

        c2 = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert c2.status_code == 200
        assert seen_chat_models[-1] == "custom-model-v3"


def test_ci_includes_macos_latest():
    from pathlib import Path

    ci_text = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "macos-latest" in ci_text
    assert "ubuntu-latest" in ci_text


def test_create_job_forwards_validated_home(monkeypatch, tmp_path):
    import asyncio
    from antigravity_sdk.bridge import jobs
    from antigravity_sdk.types import ChatResponse, Usage

    allowed_home = tmp_path / "acct"
    allowed_home.mkdir()
    monkeypatch.setenv("AGY_BRIDGE_ALLOW_HOME_OVERRIDE", "1")
    monkeypatch.setenv("AGY_BRIDGE_ALLOWED_HOMES", str(tmp_path))

    seen_homes = []

    class FakeClient:
        async def chat(self, **kwargs):
            seen_homes.append(kwargs.get("home"))
            return ChatResponse(text="ok", conversation_id="c-1", usage=Usage())

    async def run():
        jobs.set_accepting_jobs(True)
        created = jobs.create_job(
            {"prompt": "hello", "home": str(allowed_home)},
            lambda: FakeClient(),
        )
        await asyncio.gather(*list(jobs._active_job_tasks), return_exceptions=True)
        return jobs.get_job(created["job_id"])

    job = asyncio.run(run())
    assert job["status"] == "completed"
    assert seen_homes == [str(allowed_home)]


def test_job_callback_survives_max_jobs_pruning(monkeypatch):
    import asyncio
    from antigravity_sdk.bridge import jobs
    from antigravity_sdk.types import ChatResponse, Usage

    posted = []
    monkeypatch.setattr(jobs, "JOB_MAX_ENTRIES", 1)
    monkeypatch.setattr(jobs, "_validate_callback_url", lambda u: u)
    monkeypatch.setattr(jobs, "_post_callback_pinned", lambda u, payload: posted.append((u, payload)))

    class FakeClient:
        async def chat(self, **kwargs):
            # Simulate an older completed job already present before prune_completed_jobs runs
            jobs._jobs["old-job"] = {"job_id": "old-job", "status": "completed"}
            jobs._job_finished_at["old-job"] = 1e18
            return ChatResponse(text="ok", conversation_id="c-1", usage=Usage())

    async def run():
        jobs.set_accepting_jobs(True)
        jobs.create_job(
            {"prompt": "hello", "callback_url": "https://example.com/hook"},
            lambda: FakeClient(),
        )
        await asyncio.gather(*list(jobs._active_job_tasks), return_exceptions=True)

    asyncio.run(run())
    assert len(posted) == 1
    assert b'"status": "completed"' in posted[0][1]


def test_job_unexpected_error_is_sanitized():
    import asyncio
    from antigravity_sdk.bridge import jobs

    class BoomClient:
        async def chat(self, **kwargs):
            raise RuntimeError("/secret/internal/path leaked")

    async def run():
        jobs.set_accepting_jobs(True)
        created = jobs.create_job({"prompt": "boom"}, lambda: BoomClient())
        await asyncio.gather(*list(jobs._active_job_tasks), return_exceptions=True)
        return jobs.get_job(created["job_id"])

    job = asyncio.run(run())
    assert job["status"] == "failed"
    assert job["error"] == "An unexpected internal error occurred."


def test_fetch_available_models_coalesces_concurrent_cache_misses(monkeypatch):
    import asyncio
    from antigravity_sdk.bridge import routes

    routes._models_cache_list = []
    routes._models_cache_ts = 0.0
    monkeypatch.setenv("AGY_BRIDGE_MODELS_TTL", "60")
    calls = 0

    class SlowModelsClient:
        async def list_models(self):
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.03)
            return ["model-a", "model-b"]

    async def run():
        c = SlowModelsClient()
        return await asyncio.gather(*(routes._fetch_available_models(c) for _ in range(5)))

    results = asyncio.run(run())
    assert calls == 1
    assert all(r == ["model-a", "model-b"] for r in results)


def test_usage_reported_as_per_turn_deltas_not_cumulative():
    from unittest.mock import MagicMock, patch
    from antigravity_sdk.bridge import sessions
    from antigravity_sdk.types import ChatResponse, ResultEvent, TextDeltaEvent, Usage

    sessions._session_map.clear()
    sessions._system_hashes.clear()
    sessions._session_history_hashes.clear()
    sessions._cid_usage.clear()

    turns = [
        ChatResponse(
            text="first",
            conversation_id="cid-delta",
            usage=Usage(input_tokens=1000, output_tokens=100, total_tokens=1100),
        ),
        ChatResponse(
            text="second",
            conversation_id="cid-delta",
            usage=Usage(input_tokens=3500, output_tokens=350, total_tokens=3850),
        ),
    ]
    idx = 0

    async def fake_chat(**kwargs):
        nonlocal idx
        resp = turns[idx]
        idx += 1
        return resp

    async def fake_stream(**kwargs):
        yield TextDeltaEvent(event_type="text_delta", conversation_id="cid-delta", text="third")
        yield ResultEvent(
            event_type="result",
            conversation_id="cid-delta",
            status="SUCCESS",
            usage=Usage(input_tokens=6000, output_tokens=500, total_tokens=6500),
        )

    mock_client = MagicMock()
    mock_client.chat = fake_chat
    mock_client.stream_events = fake_stream

    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
        client = TestClient(app)
        r1 = client.post(
            "/v1/chat/completions",
            headers={"x-session-id": "delta-sess"},
            json={"model": "gemini-helium-high", "messages": [{"role": "user", "content": "1"}]},
        )
        assert r1.status_code == 200
        assert r1.json()["usage"] == {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}

        r2 = client.post(
            "/v1/chat/completions",
            headers={"x-session-id": "delta-sess"},
            json={
                "model": "gemini-helium-high",
                "messages": [
                    {"role": "user", "content": "1"},
                    {"role": "assistant", "content": "first"},
                    {"role": "user", "content": "2"},
                ],
            },
        )
        assert r2.status_code == 200
        assert r2.json()["usage"] == {"prompt_tokens": 2500, "completion_tokens": 250, "total_tokens": 2750}

        r3 = client.post(
            "/v1/chat/completions",
            headers={"x-session-id": "delta-sess"},
            json={
                "model": "gemini-helium-high",
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [
                    {"role": "user", "content": "1"},
                    {"role": "assistant", "content": "first"},
                    {"role": "user", "content": "2"},
                    {"role": "assistant", "content": "second"},
                    {"role": "user", "content": "3"},
                ],
            },
        )
        assert r3.status_code == 200
        import json
        usage_lines = [
            json.loads(line[len("data: "):])["usage"]
            for line in r3.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]" and '"usage"' in line
        ]
        assert usage_lines == [{"prompt_tokens": 2500, "completion_tokens": 150, "total_tokens": 2650}]

        # Deleting the session clears tracked usage
        assert "cid-delta" in sessions._cid_usage
        d = client.delete("/v1/conversations/delta-sess")
        assert d.status_code == 200
        assert "cid-delta" not in sessions._cid_usage
