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


def test_get_session_lock_identity():
    lock_a1 = sessions._get_session_lock("session-a")
    lock_a2 = sessions._get_session_lock("session-a")
    lock_b = sessions._get_session_lock("session-b")

    assert lock_a1 is lock_a2
    assert lock_a1 is not lock_b
