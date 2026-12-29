from __future__ import annotations

import json
from pathlib import Path

from antigravity_sdk.bridge import sessions, sse


def test_format_sse_chunk_variants():
    role_chunk = sse.format_sse_chunk("chatcmpl-1", "gemini-3.8-flash", role="assistant")
    assert role_chunk.startswith("data: ")
    assert role_chunk.endswith("\n\n")
    payload = json.loads(role_chunk[len("data: "):].strip())
    assert payload["choices"][0]["delta"] == {"role": "assistant"}
    assert payload["choices"][0]["finish_reason"] is None

    content_chunk = sse.format_sse_chunk("chatcmpl-1", "gemini-3.8-flash", content="hello 🦇")
    payload = json.loads(content_chunk[len("data: "):].strip())
    assert payload["choices"][0]["delta"] == {"content": "hello 🦇"}

    done_chunk = sse.format_sse_chunk("chatcmpl-1", "gemini-3.8-flash", finish_reason="stop")
    payload = json.loads(done_chunk[len("data: "):].strip())
    assert payload["choices"][0]["delta"] == {}
    assert payload["choices"][0]["finish_reason"] == "stop"

    assert sse.format_sse_done() == "data: [DONE]\n\n"


def test_session_map_missing_and_corrupt_file(tmp_path, monkeypatch):
    missing_file = tmp_path / "does_not_exist.json"
    monkeypatch.setattr(sessions, "SESSION_FILE", str(missing_file))
    assert sessions.load_session_map() == {}

    corrupt_file = tmp_path / "corrupt.json"
    corrupt_file.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr(sessions, "SESSION_FILE", str(corrupt_file))
    assert sessions.load_session_map() == {}


def test_session_map_atomic_save_and_reload(tmp_path, monkeypatch):
    session_file = tmp_path / "nested" / "bridge_sessions.json"
    monkeypatch.setattr(sessions, "SESSION_FILE", str(session_file))

    data = {"discord:123": "uuid-abc", "cli:default": "uuid-xyz"}
    sessions.save_session_map(data)

    assert Path(session_file).exists()
    assert sessions.load_session_map() == data


def test_default_session_file_path_is_pypi_neutral(monkeypatch):
    import os

    monkeypatch.delenv("AGY_BRIDGE_SESSION_FILE", raising=False)
    assert sessions.resolve_session_file() == os.path.expanduser("~/.antigravity-sdk/bridge_sessions.json")

    monkeypatch.setenv("AGY_BRIDGE_SESSION_FILE", "/tmp/custom_bridge_sessions.json")
    assert sessions.resolve_session_file() == "/tmp/custom_bridge_sessions.json"


def test_get_session_lock_identity():
    lock_a1 = sessions._get_session_lock("session-a")
    lock_a2 = sessions._get_session_lock("session-a")
    lock_b = sessions._get_session_lock("session-b")

    assert lock_a1 is lock_a2
    assert lock_a1 is not lock_b


def test_deterministic_fallback_and_context_invalidation():
    from antigravity_sdk.bridge.models import ChatCompletionRequest, ChatMessage
    from antigravity_sdk.bridge.routes import extract_prompt_and_conversation

    # Separate first user messages without headers get distinct deterministic keys
    r1 = ChatCompletionRequest(messages=[ChatMessage(role="user", content="Hello A")])
    r2 = ChatCompletionRequest(messages=[ChatMessage(role="user", content="Hello B")])
    _, _, k1, _, _ = extract_prompt_and_conversation(r1, {})
    _, _, k2, _, _ = extract_prompt_and_conversation(r2, {})
    assert k1.startswith("auto_")
    assert k2.startswith("auto_")
    assert k1 != k2

    # prompt_cache_key alone is NOT a session key; session_id is honored
    r_cache = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Hi")],
        prompt_cache_key="cache-123",
    )
    _, _, k_cache, _, _ = extract_prompt_and_conversation(r_cache, {})
    assert k_cache.startswith("auto_")

    r_sess = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Hi")],
        session_id="sess-123",
    )
    _, _, k_sess, _, _ = extract_prompt_and_conversation(r_sess, {})
    assert k_sess == "sess-123"

    # Context change (model/cwd/system) invalidates active session
    sessions._session_map["ctx_sess"] = "conv_old"
    req_init = ChatCompletionRequest(
        model="gemini-3.8-flash-high",
        cwd="/tmp/a",
        messages=[
            ChatMessage(role="system", content="Sys 1"),
            ChatMessage(role="user", content="Turn 1"),
        ],
    )
    _, conv1, _, _, pending1 = extract_prompt_and_conversation(req_init, {"x-session-id": "ctx_sess"})
    assert conv1 == "conv_old"
    sessions._system_hashes["ctx_sess"] = pending1 or "hash1"

    req_changed = ChatCompletionRequest(
        model="claude-sonnet-4-6",
        cwd="/tmp/a",
        messages=[
            ChatMessage(role="system", content="Sys 1"),
            ChatMessage(role="user", content="Turn 2"),
        ],
    )
    _, conv2, _, _, _ = extract_prompt_and_conversation(req_changed, {"x-session-id": "ctx_sess"})
    assert conv2 is None
    sessions._session_map.pop("ctx_sess", None)
    sessions._system_hashes.pop("ctx_sess", None)


def test_session_ttl_and_lru_pruning(monkeypatch):
    sessions._session_map.clear()
    sessions._session_last_used.clear()
    monkeypatch.setattr(sessions, "SESSION_TTL_SECONDS", 10.0)
    monkeypatch.setattr(sessions, "SESSION_MAX_ENTRIES", 2)

    sessions._session_map["old"] = "cid_old"
    sessions._session_last_used["old"] = 100.0
    sessions._session_map["k1"] = "cid_1"
    sessions._session_last_used["k1"] = 200.0
    sessions._session_map["k2"] = "cid_2"
    sessions._session_last_used["k2"] = 201.0

    evicted = sessions.prune_stale_sessions(now=202.0)
    assert "cid_old" in evicted
    assert "old" not in sessions._session_map

    evicted2 = sessions.touch_session("k3", "cid_3")
    assert "cid_1" in evicted2
    assert "k1" not in sessions._session_map
    assert "k3" in sessions._session_map
    sessions._session_map.clear()
    sessions._session_last_used.clear()


def test_build_agy_env_cross_platform(tmp_path, monkeypatch):
    import os
    from antigravity_sdk.process import build_agy_env

    assert build_agy_env(None) is None

    iso_dir = tmp_path / "isolated_home"
    monkeypatch.setattr(os, "name", "posix")
    env_posix = build_agy_env(str(iso_dir))
    assert env_posix is not None
    assert env_posix["HOME"] == str(iso_dir)
    assert env_posix["DBUS_SESSION_BUS_ADDRESS"] == ""
    assert iso_dir.is_dir()

    monkeypatch.setattr(os, "name", "nt")
    env_win = build_agy_env(str(iso_dir))
    assert env_win is not None
    assert env_win["HOME"] == str(iso_dir)
    assert env_win["USERPROFILE"] == str(iso_dir)


def test_client_and_bridge_home_isolation(tmp_path, monkeypatch):
    import asyncio
    import os
    from antigravity_sdk.bridge import routes
    from antigravity_sdk.client import AsyncAntigravity

    script = tmp_path / "fake_agy_env.py"
    script.write_text(
        """#!/usr/bin/env python3
import json, os, sys
if len(sys.argv) > 1 and sys.argv[1] == "models":
    print(f"model-{os.path.basename(os.environ.get('HOME', ''))}")
    sys.exit(0)
_ = sys.stdin.readline()
print(json.dumps({
    "event": "result",
    "conversation_id": "cid-home",
    "result": {"status": "SUCCESS", "response": os.environ.get("HOME", "")},
}))
""",
        encoding="utf-8",
    )
    script.chmod(0o755)

    acct2 = tmp_path / "acct_two"

    async def _run():
        isolated = AsyncAntigravity(agy_path=str(script), home=str(acct2))
        models = await isolated.list_models()
        assert models == ["model-acct_two"]
        resp = await isolated.chat("hi")
        assert resp.text == str(acct2)

        default = AsyncAntigravity(agy_path=str(script))
        resp_default = await default.chat("hi")
        assert resp_default.text == os.environ.get("HOME", "")

    asyncio.run(_run())

    monkeypatch.setenv("AGY_BRIDGE_HOME", str(acct2))
    monkeypatch.setattr(routes, "_client", None)
    try:
        with monkeypatch.context() as m:
            import antigravity_sdk.client as client_mod
            m.setattr(client_mod, "find_agy_binary", lambda: str(script))
            client = routes.get_client()
            assert client.home == str(acct2)
    finally:
        monkeypatch.setattr(routes, "_client", None)


def test_purge_artifacts_respects_isolated_home_and_relative_session_file(tmp_path, monkeypatch):
    iso_home = tmp_path / "iso_home"
    brain_dir = iso_home / ".gemini" / "antigravity-cli" / "brain" / "cid-purge"
    brain_dir.mkdir(parents=True)
    (brain_dir / "note.txt").write_text("hi", encoding="utf-8")

    sessions.purge_conversation_artifacts("cid-purge", home=str(iso_home))
    assert not brain_dir.exists()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sessions, "SESSION_FILE", "rel_sessions.json")
    sessions.save_session_map({"s1": "c1"})
    assert (tmp_path / "rel_sessions.json").exists()
    assert sessions.load_session_map() == {"s1": "c1"}


def test_cwd_inheritance_and_home_change_invalidation():
    from antigravity_sdk.bridge.models import ChatCompletionRequest, ChatMessage
    from antigravity_sdk.bridge.prompting import extract_prompt_and_conversation

    sessions._session_map.clear()
    sessions._system_hashes.clear()
    sessions._session_configs.clear()

    r1 = ChatCompletionRequest(
        model="gemini-3.8-flash-high",
        cwd="/tmp/proj",
        home="/tmp/acct1",
        messages=[ChatMessage(role="user", content="Turn 1")],
    )
    _, conv1, _, _, pending1 = extract_prompt_and_conversation(r1, {"x-session-id": "s-cwd"})
    assert conv1 is None
    assert pending1 != ""
    sessions.touch_session("s-cwd", "cid-1", cwd="/tmp/proj", home="/tmp/acct1")
    sessions._system_hashes["s-cwd"] = pending1

    # Turn 2 omits cwd and home -> inherits effective values and keeps cid-1
    r2 = ChatCompletionRequest(
        model="gemini-3.8-flash-high",
        messages=[ChatMessage(role="user", content="Turn 2")],
    )
    _, conv2, _, _, _ = extract_prompt_and_conversation(
        r2,
        {"x-session-id": "s-cwd"},
        effective_cwd="/tmp/proj",
        effective_home="/tmp/acct1",
    )
    assert conv2 == "cid-1"

    # Turn 3 switches home -> invalidates cid-1
    r3 = ChatCompletionRequest(
        model="gemini-3.8-flash-high",
        home="/tmp/acct2",
        messages=[ChatMessage(role="user", content="Turn 3")],
    )
    _, conv3, _, _, _ = extract_prompt_and_conversation(
        r3,
        {"x-session-id": "s-cwd"},
        effective_cwd="/tmp/proj",
        effective_home="/tmp/acct2",
    )
    assert conv3 is None
    sessions._session_map.clear()
    sessions._system_hashes.clear()
    sessions._session_configs.clear()


def test_large_prompt_fast_exit_classifies_auth_instead_of_broken_pipe(tmp_path):
    import asyncio
    from antigravity_sdk.errors import AuthenticationError
    from antigravity_sdk.process import run_agy_stream

    script = tmp_path / "fast_exit_agy.py"
    script.write_text(
        "#!/usr/bin/env python3\nimport sys\nsys.stderr.write('Error: Please sign in\\n')\nsys.exit(1)\n",
        encoding="utf-8",
    )
    script.chmod(0o755)

    async def _run():
        try:
            async for _ in run_agy_stream("x" * 200_000, agy_path=str(script)):
                pass
            assert False, "Expected AuthenticationError"
        except AuthenticationError as exc:
            assert exc.http_status == 401

    asyncio.run(_run())


def test_async_job_sanitizes_antigravity_error(monkeypatch):
    import asyncio
    from antigravity_sdk.bridge import jobs
    from antigravity_sdk.errors import AuthenticationError

    jobs._jobs.clear()
    jobs._job_finished_at.clear()
    jobs.set_accepting_jobs(True)

    class _FailClient:
        async def chat(self, **kwargs):
            raise AuthenticationError(
                "raw secret /home/sooriya/token_123",
                returncode=1,
                stderr="raw secret /home/sooriya/token_123",
            )

    async def _run():
        res = jobs.create_job({"prompt": "hi"}, lambda: _FailClient())
        await asyncio.gather(*list(jobs._active_job_tasks), return_exceptions=True)
        job = jobs.get_job(res["job_id"])
        assert job["status"] == "failed"
        assert "token_123" not in job["error"]
        assert "Run 'agy' to sign in" in job["error"]

    asyncio.run(_run())


def test_list_models_stdout_auth_and_spinner_stripping(tmp_path):
    import asyncio
    from antigravity_sdk.client import AsyncAntigravity
    from antigravity_sdk.errors import AuthenticationError

    signed_out = tmp_path / "agy_stdout_auth.py"
    signed_out.write_text(
        "#!/usr/bin/env python3\nprint('Error: Please sign in to continue')\n",
        encoding="utf-8",
    )
    signed_out.chmod(0o755)

    spinner = tmp_path / "agy_spinner.py"
    spinner.write_text(
        "#!/usr/bin/env python3\nprint('⠙ Fetching models')\nprint('gemini-3.8-flash-high')\n",
        encoding="utf-8",
    )
    spinner.chmod(0o755)

    async def _run():
        try:
            await AsyncAntigravity(agy_path=str(signed_out)).list_models()
            assert False, "Expected AuthenticationError"
        except AuthenticationError:
            pass

        models = await AsyncAntigravity(agy_path=str(spinner)).list_models()
        assert models == ["gemini-3.8-flash-high"]

    asyncio.run(_run())


def test_conversation_stream_handles_result_error_and_fallback(tmp_path):
    from antigravity_sdk.client import Antigravity
    from antigravity_sdk.errors import AuthenticationError
    from antigravity_sdk.types import ResultEvent

    client = Antigravity(agy_path="/usr/bin/agy") if False else None

    class _FakeClient:
        def __init__(self, events):
            self._events = events

        def stream_events(self, **kwargs):
            return iter(self._events)

    conv_ok = Antigravity.__new__(Antigravity)
    from antigravity_sdk.conversation import Conversation

    c1 = Conversation(_FakeClient([ResultEvent(event_type="result", conversation_id="c1", status="SUCCESS", response="fallback")]))
    assert list(c1.stream("hi")) == ["fallback"]
    assert c1.history[-1]["content"] == "fallback"

    c2 = Conversation(_FakeClient([ResultEvent(event_type="result", conversation_id="c2", status="ERROR", response="Error: Please sign in")]))
    try:
        list(c2.stream("hi"))
        assert False, "Expected AuthenticationError"
    except AuthenticationError:
        pass
    assert c2.history == []


def test_cors_options_bypasses_bearer_auth_and_lock_cleanup(monkeypatch):
    import asyncio
    import httpx
    from antigravity_sdk.bridge.app import app

    monkeypatch.delenv("AGY_BRIDGE_NO_AUTH", raising=False)
    monkeypatch.setenv("AGY_BRIDGE_API_KEY", "secret-key")
    monkeypatch.setenv("AGY_BRIDGE_CORS_ORIGINS", "http://localhost:3000")
    sessions._session_locks.clear()

    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as hc:
            opt = await hc.options(
                "/v1/chat/completions",
                headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"},
            )
            assert opt.status_code != 401

            del_res = await hc.delete(
                "/v1/conversations/missing-key",
                headers={"Authorization": "Bearer secret-key"},
            )
            assert del_res.status_code == 404
            assert "missing-key" not in sessions._session_locks

    asyncio.run(_run())


def test_job_callback_rejects_http_redirects():
    import asyncio
    import http.server
    import threading
    from unittest.mock import patch
    from antigravity_sdk.bridge import jobs
    from antigravity_sdk.types import ChatResponse

    class _RedirectHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:18790/health")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), _RedirectHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    class _OkClient:
        async def chat(self, **kwargs):
            return ChatResponse(text="ok", conversation_id="c-cb")

    jobs._jobs.clear()
    jobs._job_finished_at.clear()
    jobs.set_accepting_jobs(True)

    async def _run():
        # Bypass initial localhost SSRF check to test redirect handler specifically
        with patch("antigravity_sdk.bridge.jobs._validate_callback_url", side_effect=lambda u: u):
            res = jobs.create_job(
                {"prompt": "hi", "callback_url": f"http://127.0.0.1:{port}/cb"},
                lambda: _OkClient(),
            )
            await asyncio.gather(*list(jobs._active_job_tasks), return_exceptions=True)
            assert jobs.get_job(res["job_id"])["status"] == "completed"

    try:
        asyncio.run(_run())
    finally:
        server.shutdown()
        server.server_close()


def test_streaming_tracks_usage_and_turns_without_include_usage():
    import json
    from unittest.mock import MagicMock, patch
    from fastapi.testclient import TestClient
    from antigravity_sdk.bridge import sessions
    from antigravity_sdk.bridge.app import app
    from antigravity_sdk.types import ResultEvent, TextDeltaEvent, Usage

    sessions._session_map.clear()
    sessions._system_hashes.clear()
    sessions._session_history_hashes.clear()
    sessions._cid_usage.clear()
    sessions._cid_turns.clear()

    turn_usage = [
        Usage(input_tokens=100, output_tokens=20, total_tokens=120),
        Usage(input_tokens=300, output_tokens=50, total_tokens=350),
    ]
    idx = 0

    async def fake_stream(**kwargs):
        nonlocal idx
        u = turn_usage[idx]
        idx += 1
        yield TextDeltaEvent(event_type="text_delta", conversation_id="cid-stream-track", text="ok")
        yield ResultEvent(event_type="result", conversation_id="cid-stream-track", status="SUCCESS", usage=u)

    mock_client = MagicMock()
    mock_client.stream_events = fake_stream

    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
        client = TestClient(app)
        # Turn 1: stream WITHOUT include_usage
        r1 = client.post(
            "/v1/chat/completions",
            headers={"x-session-id": "stream-track"},
            json={"model": "gemini-helium-low", "stream": True, "messages": [{"role": "user", "content": "1"}]},
        )
        assert r1.status_code == 200
        assert sessions._cid_turns["cid-stream-track"] == 1
        assert sessions._cid_usage["cid-stream-track"] == (100, 20, 120)

        # Turn 2: stream WITH include_usage -> must report delta, not cumulative
        r2 = client.post(
            "/v1/chat/completions",
            headers={"x-session-id": "stream-track"},
            json={
                "model": "gemini-helium-low",
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [
                    {"role": "user", "content": "1"},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "2"},
                ],
            },
        )
        assert r2.status_code == 200
        usage_payloads = [
            json.loads(line[len("data: "):])["usage"]
            for line in r2.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]" and '"usage"' in line
        ]
        assert usage_payloads == [{"prompt_tokens": 200, "completion_tokens": 30, "total_tokens": 230}]
        assert sessions._cid_turns["cid-stream-track"] == 2


def test_reset_during_non_streaming_chat_does_not_repopulate_cid_usage():
    import asyncio
    from unittest.mock import patch
    import httpx
    from antigravity_sdk.bridge import sessions
    from antigravity_sdk.bridge.app import app
    from antigravity_sdk.types import ChatResponse, Usage

    sessions._session_map.clear()
    sessions._cid_usage.clear()
    sessions._cid_turns.clear()
    entered = asyncio.Event()
    release = asyncio.Event()

    class SlowClient:
        async def chat(self, **kwargs):
            entered.set()
            await release.wait()
            return ChatResponse(
                text="done",
                conversation_id="cid-stale-usage",
                usage=Usage(input_tokens=50, output_tokens=10, total_tokens=60),
            )

    async def _run():
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=SlowClient()), patch(
            "antigravity_sdk.bridge.routes.purge_conversation_artifacts"
        ):
            transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as hc:
                req = asyncio.create_task(
                    hc.post(
                        "/v1/chat/completions",
                        headers={"x-session-id": "reset-usage-race"},
                        json={"model": "gemini-helium-low", "messages": [{"role": "user", "content": "hi"}]},
                    )
                )
                await entered.wait()
                await hc.post("/v1/conversations/reset", json={})
                release.set()
                res = await req
                assert res.status_code == 200

    asyncio.run(_run())
    assert "cid-stale-usage" not in sessions._cid_usage
    assert "cid-stale-usage" not in sessions._cid_turns


def test_load_session_map_ignores_non_dict_json(tmp_path, monkeypatch):
    from antigravity_sdk.bridge import sessions

    bad_file = tmp_path / "sessions.json"
    monkeypatch.setattr(sessions, "SESSION_FILE", str(bad_file))
    for payload in ("[]", "null", '"hello"', "42"):
        bad_file.write_text(payload, encoding="utf-8")
        assert sessions.load_session_map() == {}


def test_create_job_rejects_non_string_fields_with_400():
    from fastapi import HTTPException
    import pytest
    from antigravity_sdk.bridge import jobs

    jobs.set_accepting_jobs(True)
    for bad_body in (
        {"prompt": 123},
        {"prompt": "hi", "model": 123},
        {"prompt": "hi", "cwd": 123},
        {"prompt": "hi", "home": 123},
        {"prompt": "hi", "callback_url": 123},
    ):
        with pytest.raises(HTTPException) as exc:
            jobs.create_job(bad_body, lambda: None)  # type: ignore[arg-type]
        assert exc.value.status_code == 400


def test_delete_conversation_pops_cid_homes_when_cfg_home_present(tmp_path):
    from fastapi.testclient import TestClient
    from unittest.mock import patch
    from antigravity_sdk.bridge import sessions
    from antigravity_sdk.bridge.app import app

    sessions.touch_session("cfg-home-del", "cid-cfg-home", home=str(tmp_path))
    assert "cid-cfg-home" in sessions._cid_homes
    with patch("antigravity_sdk.bridge.routes.save_session_map"), patch(
        "antigravity_sdk.bridge.routes.purge_conversation_artifacts"
    ):
        res = TestClient(app).delete("/v1/conversations/cfg-home-del")
    assert res.status_code == 200
    assert "cid-cfg-home" not in sessions._cid_homes


def test_streaming_invalid_image_does_not_leak_session_lock():
    from fastapi.testclient import TestClient
    from antigravity_sdk.bridge import sessions
    from antigravity_sdk.bridge.app import app

    sessions._session_locks.clear()
    res = TestClient(app).post(
        "/v1/chat/completions",
        headers={"x-session-id": "bad-img-lock"},
        json={
            "model": "gemini-helium-low",
            "stream": True,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,!!!invalid!!!"}},
                    ],
                }
            ],
        },
    )
    assert res.status_code == 400
    assert "bad-img-lock" not in sessions._session_locks


def test_lifespan_logs_generated_api_key(monkeypatch, caplog):
    import asyncio
    import importlib
    import logging
    from unittest.mock import AsyncMock, MagicMock, patch
    from antigravity_sdk.bridge import jobs
    from antigravity_sdk.bridge.app import _GENERATED_API_KEY, app, lifespan

    monkeypatch.delenv("AGY_BRIDGE_NO_AUTH", raising=False)
    monkeypatch.delenv("AGY_BRIDGE_API_KEY", raising=False)
    bridge_app = importlib.import_module("antigravity_sdk.bridge.app")
    mock_client = MagicMock()
    mock_client.list_models = AsyncMock(return_value=["gemini-helium-high"])

    async def _run():
        with patch.object(bridge_app, "get_client", return_value=mock_client):
            async with lifespan(app):
                pass

    try:
        with caplog.at_level(logging.WARNING, logger="antigravity.bridge.app"):
            asyncio.run(_run())
    finally:
        jobs.set_accepting_jobs(True)

    assert any(_GENERATED_API_KEY in rec.message for rec in caplog.records)


def test_run_agy_stream_handles_null_payload_objects(tmp_path):
    import asyncio
    import stat
    import sys
    from antigravity_sdk.process import run_agy_stream
    from antigravity_sdk.types import InitEvent, ResultEvent

    script = tmp_path / "fake_agy_nulls.py"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "_ = sys.stdin.readline()\n"
        'print(json.dumps({"event": "init", "conversation_id": "c1", "init": None}), flush=True)\n'
        'print(json.dumps({"event": "step_update", "step_update": None}), flush=True)\n'
        'print(json.dumps({"event": "step_update", "step_update": {"step_type": "tool", "state": "ACTIVE", "tool_name": "t", "tool_info": None}}), flush=True)\n'
        'print(json.dumps({"event": "result", "result": None}), flush=True)\n',
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)

    async def _run():
        return [ev async for ev in run_agy_stream("hi", agy_path=str(script))]

    events = asyncio.run(_run())
    assert isinstance(events[0], InitEvent)
    assert isinstance(events[-1], ResultEvent)


def test_list_conversations_returns_snapshot_copy():
    import asyncio
    from antigravity_sdk.bridge import routes, sessions

    sessions._session_map.clear()
    sessions._session_map["s1"] = "c1"
    res = asyncio.run(routes.list_conversations())
    assert res["sessions"] == {"s1": "c1"}
    assert res["sessions"] is not sessions._session_map
    sessions._session_map.clear()


def test_sse_releases_session_lock_before_purge_and_emits_keepalive(monkeypatch):
    import asyncio
    from unittest.mock import MagicMock, patch
    from fastapi.testclient import TestClient
    from antigravity_sdk.bridge import routes, sessions
    from antigravity_sdk.bridge.app import app
    from antigravity_sdk.types import ResultEvent, TextDeltaEvent, Usage

    monkeypatch.setattr(routes, "SSE_KEEPALIVE_INTERVAL", 0.02)
    purge_lock_state = []

    def check_purge(cid, home=None):
        lock = sessions._session_locks.get("keepalive-sess")
        purge_lock_state.append(lock.locked() if lock is not None else False)

    async def fake_stream(**kwargs):
        await asyncio.sleep(0.06)
        yield TextDeltaEvent(event_type="text_delta", conversation_id="cid-ephem-ka", text="hi")
        yield ResultEvent(event_type="result", conversation_id="cid-ephem-ka", status="SUCCESS", usage=Usage())

    mock_client = MagicMock()
    mock_client.stream_events = fake_stream

    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client), patch(
        "antigravity_sdk.bridge.routes.purge_conversation_artifacts", side_effect=check_purge
    ):
        client = TestClient(app)
        res = client.post(
            "/v1/chat/completions",
            headers={"x-session-id": "keepalive-sess"},
            json={
                "model": "gemini-helium-low",
                "stream": True,
                "tools": [{"type": "function", "function": {"name": "noop", "parameters": {"type": "object"}}}],
                "messages": [{"role": "user", "content": "hi"}],
            },
        )

    assert res.status_code == 200
    assert ": keepalive\n\n" in res.text
    assert purge_lock_state == [False]


def test_sse_stream_without_result_event_completes_and_emits_done():
    from unittest.mock import MagicMock, patch
    from fastapi.testclient import TestClient
    from antigravity_sdk.bridge import sessions
    from antigravity_sdk.bridge.app import app
    from antigravity_sdk.types import InitEvent, TextDeltaEvent

    sessions._session_map.clear()

    async def stream_no_result(**kwargs):
        yield InitEvent(event_type="init", conversation_id="cid-nores")
        yield TextDeltaEvent(event_type="text_delta", conversation_id="cid-nores", text="hello")

    async def empty_stream_no_result(**kwargs):
        yield InitEvent(event_type="init", conversation_id="cid-empty-nores")

    mock_client = MagicMock()
    mock_client.stream_events = stream_no_result
    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client), patch(
        "antigravity_sdk.bridge.routes.save_session_map"
    ):
        res = TestClient(app).post(
            "/v1/chat/completions",
            headers={"x-session-id": "nores-sess"},
            json={"model": "gemini-helium-low", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
    assert res.status_code == 200
    assert '"finish_reason": "stop"' in res.text
    assert "data: [DONE]" in res.text
    assert sessions._session_map.get("nores-sess") == "cid-nores"

    mock_client.stream_events = empty_stream_no_result
    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
        res_empty = TestClient(app).post(
            "/v1/chat/completions",
            headers={"x-session-id": "empty-nores-sess"},
            json={"model": "gemini-helium-low", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
    assert res_empty.status_code == 200
    assert '"empty_response"' in res_empty.text
    assert "data: [DONE]" in res_empty.text
    sessions._session_map.clear()


def test_turn1_persistent_failure_cleans_up_temp_workdir():
    import os
    from unittest.mock import AsyncMock, MagicMock, patch
    from fastapi.testclient import TestClient
    from antigravity_sdk.bridge import sessions
    from antigravity_sdk.bridge.app import app
    from antigravity_sdk.errors import ProcessTimeoutError

    sessions._session_map.clear()
    sessions._session_temp_cwds.clear()
    seen_cwds = []

    async def fail_chat(cwd=None, **kwargs):
        seen_cwds.append(cwd)
        raise ProcessTimeoutError("timed out", timeout_seconds=5)

    mock_client = MagicMock()
    mock_client.chat = fail_chat
    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
        res = TestClient(app).post(
            "/v1/chat/completions",
            headers={"x-session-id": "fail-t1"},
            json={"model": "gemini-helium-low", "messages": [{"role": "user", "content": "hi"}]},
        )
    assert res.status_code == 504
    assert len(seen_cwds) == 1
    assert not os.path.exists(seen_cwds[0])
    assert "fail-t1" not in sessions._session_temp_cwds


def test_non_dict_image_url_returns_400_instead_of_500():
    from fastapi.testclient import TestClient
    from antigravity_sdk.bridge.app import app

    tc = TestClient(app)
    for bad_item in (
        {"type": "image_url", "image_url": "https://example.com/a.png"},
        {"type": "image_url", "image_url": {"url": 123}},
    ):
        for stream in (True, False):
            res = tc.post(
                "/v1/chat/completions",
                json={
                    "model": "gemini-helium-low",
                    "stream": stream,
                    "messages": [{"role": "user", "content": [bad_item]}],
                },
            )
            assert res.status_code == 400


def test_auto_model_turn1_does_not_rotate_when_resumed_with_resolved_model():
    from unittest.mock import AsyncMock, MagicMock, patch
    from fastapi.testclient import TestClient
    from antigravity_sdk.bridge import routes, sessions
    from antigravity_sdk.bridge.app import app
    from antigravity_sdk.types import ChatResponse

    sessions._session_map.clear()
    sessions._system_hashes.clear()
    sessions._session_history_hashes.clear()
    routes._models_cache_list = []
    routes._models_cache_ts = 0.0

    calls = []

    async def fake_chat(model=None, conversation_id=None, **kwargs):
        calls.append((model, conversation_id))
        return ChatResponse(text="ok", conversation_id="cid-auto-resolved")

    mock_client = MagicMock()
    mock_client.list_models = AsyncMock(return_value=["gemini-resolved-1"])
    mock_client.chat = fake_chat

    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client), patch(
        "antigravity_sdk.bridge.routes.save_session_map"
    ):
        tc = TestClient(app)
        r1 = tc.post(
            "/v1/chat/completions",
            headers={"x-session-id": "auto-match"},
            json={"model": "auto", "messages": [{"role": "user", "content": "1"}]},
        )
        assert r1.status_code == 200
        r2 = tc.post(
            "/v1/chat/completions",
            headers={"x-session-id": "auto-match"},
            json={
                "model": "gemini-resolved-1",
                "messages": [
                    {"role": "user", "content": "1"},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "2"},
                ],
            },
        )
        assert r2.status_code == 200

    assert calls == [("gemini-resolved-1", None), ("gemini-resolved-1", "cid-auto-resolved")]
    sessions._session_map.clear()


def test_resumed_streaming_turn_persists_evictions(monkeypatch):
    from unittest.mock import MagicMock, patch
    from fastapi.testclient import TestClient
    from antigravity_sdk.bridge import sessions
    from antigravity_sdk.bridge.app import app
    from antigravity_sdk.types import ResultEvent, TextDeltaEvent, Usage

    sessions._session_map.clear()
    sessions._session_last_used.clear()
    sessions._system_hashes.clear()
    monkeypatch.setattr(sessions, "SESSION_TTL_SECONDS", 10.0)
    sessions._session_map["expired-key"] = "cid-expired"
    sessions._session_last_used["expired-key"] = 1.0
    sessions._session_map["live-key"] = "cid-live"
    sessions._session_last_used["live-key"] = 1e18

    async def fake_stream(**kwargs):
        yield TextDeltaEvent(event_type="text_delta", conversation_id="cid-live", text="hi")
        yield ResultEvent(event_type="result", conversation_id="cid-live", status="SUCCESS", usage=Usage())

    saved_snapshots = []
    mock_client = MagicMock()
    mock_client.stream_events = fake_stream

    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client), patch(
        "antigravity_sdk.bridge.routes.save_session_map", side_effect=lambda s: saved_snapshots.append(dict(s))
    ), patch("antigravity_sdk.bridge.routes.purge_conversation_artifacts"):
        res = TestClient(app).post(
            "/v1/chat/completions",
            headers={"x-session-id": "live-key"},
            json={"model": "gemini-helium-low", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
    assert res.status_code == 200
    assert saved_snapshots == [{"live-key": "cid-live"}]
    sessions._session_map.clear()


def test_create_job_rejects_bad_callback_port_and_non_string_fields():
    from fastapi import HTTPException
    import pytest
    from antigravity_sdk.bridge import jobs

    jobs.set_accepting_jobs(True)
    for bad_body in (
        {"prompt": "hi", "callback_url": "https://example.com:notaport/hook"},
        {"prompt": "hi", "effort": 5},
        {"prompt": "hi", "conversation_id": 123},
    ):
        with pytest.raises(HTTPException) as exc:
            jobs.create_job(bad_body, lambda: None)  # type: ignore[arg-type]
        assert exc.value.status_code == 400


def test_is_auth_error_text_ignores_substrings_1401_and_login_filename():
    from antigravity_sdk.errors import is_auth_error_text

    assert is_auth_error_text("Process exited with code 1401") is False
    assert is_auth_error_text("Traceback in login_check.py line 10") is False
    assert is_auth_error_text("HTTP 401 unauthorized") is True
    assert is_auth_error_text("Error: please login") is True


def test_build_agy_env_raises_invalid_config_on_oserror(tmp_path):
    import pytest
    from antigravity_sdk.errors import InvalidConfigurationError
    from antigravity_sdk.process import build_agy_env

    blocking_file = tmp_path / "not_a_dir"
    blocking_file.write_text("x", encoding="utf-8")
    with pytest.raises(InvalidConfigurationError):
        build_agy_env(str(blocking_file))


def test_conversation_tracks_usage_deltas_and_preserves_cid_on_failed_stream():
    import pytest
    from antigravity_sdk.conversation import Conversation
    from antigravity_sdk.errors import AgentExecutionError
    from antigravity_sdk.types import ChatResponse, InitEvent, ResultEvent, Usage

    class _FakeClient:
        def chat(self, **kwargs):
            turn = len(c.history) // 2
            usage = Usage(input_tokens=100, output_tokens=20, total_tokens=120) if turn == 0 else Usage(
                input_tokens=300, output_tokens=50, total_tokens=350
            )
            return ChatResponse(text=f"r{turn}", conversation_id="cid-conv", usage=usage)

        def stream_events(self, **kwargs):
            return iter([
                InitEvent(event_type="init", conversation_id="cid-stream-fail"),
                ResultEvent(event_type="result", conversation_id="cid-stream-fail", status="FAILED"),
            ])

    c = Conversation(_FakeClient())
    c.say("one")
    c.say("two")
    assert c.cumulative_usage == Usage(input_tokens=300, output_tokens=50, total_tokens=350)

    c_fail = Conversation(_FakeClient())
    with pytest.raises(AgentExecutionError) as exc:
        list(c_fail.stream("hi"))
    assert exc.value.conversation_id == "cid-stream-fail"
    assert c_fail.conversation_id is None


def test_non_streaming_ephemeral_error_purges_after_lock_release():
    from unittest.mock import MagicMock, patch
    from fastapi.testclient import TestClient
    from antigravity_sdk.bridge import sessions
    from antigravity_sdk.bridge.app import app
    from antigravity_sdk.errors import AgentExecutionError

    purge_lock_states = []

    def check_purge(cid, home=None):
        lock = sessions._session_locks.get("ephem-err-sess")
        purge_lock_states.append((cid, lock.locked() if lock is not None else False))

    async def fail_chat(**kwargs):
        raise AgentExecutionError("boom", status="FAILED", conversation_id="cid-ephem-err")

    mock_client = MagicMock()
    mock_client.chat = fail_chat
    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client), patch(
        "antigravity_sdk.bridge.routes.purge_conversation_artifacts", side_effect=check_purge
    ):
        res = TestClient(app).post(
            "/v1/chat/completions",
            json={
                "model": "gemini-helium-low",
                "tools": [{"type": "function", "function": {"name": "noop", "parameters": {"type": "object"}}}],
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
    assert res.status_code == 502
    assert purge_lock_states == [("cid-ephem-err", False)]


def test_sync_client_forwards_permissions_mode_and_continue_recent():
    from unittest.mock import patch
    from antigravity_sdk.client import Antigravity
    from antigravity_sdk.types import ResultEvent, TextDeltaEvent

    seen = []

    async def fake_run_agy_stream(**kwargs):
        seen.append(kwargs)
        yield TextDeltaEvent(event_type="text_delta", text="hi", conversation_id="c1")
        yield ResultEvent(event_type="result", conversation_id="c1", status="SUCCESS", response="hi")

    client = Antigravity(agy_path="/usr/bin/agy")
    with patch("antigravity_sdk.client.run_agy_stream", side_effect=fake_run_agy_stream):
        client.chat("p", dangerously_skip_permissions=True, mode="plan", continue_recent=True)
        list(client.stream("p", dangerously_skip_permissions=False, mode="accept-edits", continue_recent=True))
        list(client.stream_events("p", dangerously_skip_permissions=True, mode="plan", continue_recent=False))

    assert seen[0]["dangerously_skip_permissions"] is True and seen[0]["mode"] == "plan" and seen[0]["continue_recent"] is True
    assert seen[1]["dangerously_skip_permissions"] is False and seen[1]["mode"] == "accept-edits" and seen[1]["continue_recent"] is True
    assert seen[2]["dangerously_skip_permissions"] is True and seen[2]["mode"] == "plan" and seen[2]["continue_recent"] is False


def test_dynamic_cors_headers_on_allowed_origin(monkeypatch):
    from fastapi.testclient import TestClient
    from antigravity_sdk.bridge.app import app

    monkeypatch.setenv("AGY_BRIDGE_CORS_ORIGINS", "http://localhost:3000")
    tc = TestClient(app)
    opt = tc.options(
        "/v1/chat/completions",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"},
    )
    assert opt.status_code == 200
    assert opt.headers.get("access-control-allow-origin") == "http://localhost:3000"

    get_res = tc.get("/health", headers={"Origin": "http://localhost:3000"})
    assert get_res.status_code == 200
    assert get_res.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_uniterated_streaming_response_does_not_create_session_lock():
    import asyncio
    from unittest.mock import MagicMock
    from antigravity_sdk.bridge import routes, sessions
    from antigravity_sdk.bridge.models import ChatCompletionRequest, ChatMessage

    sessions._session_locks.clear()
    req = ChatCompletionRequest(
        model="gemini-helium-low",
        stream=True,
        messages=[ChatMessage(role="user", content="hi")],
    )
    fake_request = MagicMock()
    fake_request.headers = {"x-session-id": "uniterated-stream"}
    resp = asyncio.run(routes.chat_completions(req, fake_request))
    assert resp.status_code == 200
    assert "uniterated-stream" not in sessions._session_locks
