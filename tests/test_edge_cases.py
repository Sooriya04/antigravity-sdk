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

    # prompt_cache_key and session_id are honored
    r_cache = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Hi")],
        prompt_cache_key="cache-123",
    )
    _, _, k_cache, _, _ = extract_prompt_and_conversation(r_cache, {})
    assert k_cache == "cache-123"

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
            from antigravity_sdk import process as proc_mod
            m.setattr(proc_mod, "find_agy_binary", lambda: str(script))
            client = routes.get_client()
            assert client.home == str(acct2)
    finally:
        monkeypatch.setattr(routes, "_client", None)
