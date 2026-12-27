from __future__ import annotations

import asyncio
import base64
import glob
import os
import tempfile
from unittest.mock import patch

import httpx
import pytest

from antigravity_sdk.bridge import routes, sessions
from antigravity_sdk.bridge.app import app
from antigravity_sdk.types import ChatResponse, ResultEvent, TextDeltaEvent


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


def test_session_map_snapshot_consistency():
    captured_dicts = []

    def fake_save(m):
        # Verify the worker thread receives an isolated snapshot, not the live dict
        assert m is not sessions._session_map
        captured_dicts.append(dict(m))
        sessions._session_map["mutated_during_save"] = "cid_extra"

    async def _run():
        sessions._session_map["k1"] = "cid1"
        with patch("antigravity_sdk.bridge.sessions.save_session_map", side_effect=fake_save):
            await sessions.save_session_map_async(sessions._session_map)

    asyncio.run(_run())
    assert captured_dicts == [{"k1": "cid1"}]
    assert "mutated_during_save" in sessions._session_map


def test_concurrent_persistence_across_different_session_keys():
    async def _run():
        async def persist_key(i: int):
            sessions._session_map[f"sess_{i}"] = f"cid_{i}"
            await sessions.save_session_map_async()

        await asyncio.gather(*(persist_key(i) for i in range(25)))

    asyncio.run(_run())
    loaded = sessions.load_session_map()
    assert len(loaded) == 25
    assert loaded["sess_0"] == "cid_0"
    assert loaded["sess_24"] == "cid_24"


def test_concurrent_requests_same_session_are_serialized():
    turn1_entered = asyncio.Event()
    allow_turn1_finish = asyncio.Event()
    observed_conv_ids = []

    class FakeClient:
        async def chat(self, prompt, conversation_id=None, **kwargs):
            observed_conv_ids.append((prompt, conversation_id))
            if prompt == "turn 1":
                turn1_entered.set()
                await allow_turn1_finish.wait()
                return ChatResponse(text="reply 1", conversation_id="cid-created")
            return ChatResponse(text="reply 2", conversation_id=conversation_id or "unexpected")

    async def _run():
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=FakeClient()):
            transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                t1 = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        headers={"x-session-id": "shared-sess"},
                        json={"model": "gemini-3.8-flash-high", "messages": [{"role": "user", "content": "turn 1"}]},
                    )
                )
                await turn1_entered.wait()
                t2 = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        headers={"x-session-id": "shared-sess"},
                        json={"model": "gemini-3.8-flash-high", "messages": [{"role": "user", "content": "turn 2"}]},
                    )
                )
                await asyncio.sleep(0)
                allow_turn1_finish.set()
                r1, r2 = await asyncio.gather(t1, t2)
                assert r1.status_code == 200
                assert r2.status_code == 200

    asyncio.run(_run())
    assert observed_conv_ids == [("turn 1", None), ("turn 2", "cid-created")]


def test_context_change_while_another_request_is_active():
    turn1_entered = asyncio.Event()
    allow_turn1_finish = asyncio.Event()
    observed = []

    class FakeClient:
        async def chat(self, prompt, conversation_id=None, model=None, **kwargs):
            observed.append((prompt, conversation_id, model))
            if prompt.endswith("first"):
                turn1_entered.set()
                await allow_turn1_finish.wait()
                return ChatResponse(text="ok 1", conversation_id="cid-1")
            return ChatResponse(text="ok 2", conversation_id="cid-2")

    async def _run():
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=FakeClient()):
            transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                t1 = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        headers={"x-session-id": "ctx-race"},
                        json={
                            "model": "gemini-3.8-flash-high",
                            "messages": [
                                {"role": "system", "content": "Sys A"},
                                {"role": "user", "content": "first"},
                            ],
                        },
                    )
                )
                await turn1_entered.wait()
                # Request 2 changes model while Request 1 is active
                t2 = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        headers={"x-session-id": "ctx-race"},
                        json={
                            "model": "claude-sonnet-4-6",
                            "messages": [
                                {"role": "system", "content": "Sys A"},
                                {"role": "user", "content": "second"},
                            ],
                        },
                    )
                )
                await asyncio.sleep(0)
                allow_turn1_finish.set()
                r1, r2 = await asyncio.gather(t1, t2)
                assert r1.status_code == 200
                assert r2.status_code == 200

    asyncio.run(_run())
    assert observed[0][1] is None
    assert observed[1][1] is None  # rotated cleanly due to model change
    assert sessions._session_map["ctx-race"] == "cid-2"


def test_image_attachments_preserved_during_concurrent_session_extraction():
    turn1_entered = asyncio.Event()
    allow_turn1_finish = asyncio.Event()
    b64_png = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
    turn2_files = []

    class FakeClient:
        async def chat(self, prompt, conversation_id=None, add_dirs=None, **kwargs):
            if prompt == "first":
                turn1_entered.set()
                await allow_turn1_finish.wait()
                return ChatResponse(text="ok 1", conversation_id="cid-img")
            assert "[Attached image:" in prompt
            assert add_dirs and os.path.isdir(add_dirs[0])
            turn2_files.extend(os.listdir(add_dirs[0]))
            return ChatResponse(text="ok 2", conversation_id="cid-img")

    async def _run():
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=FakeClient()):
            transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                t1 = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        headers={"x-session-id": "img-sess"},
                        json={"model": "gemini-3.8-flash-high", "messages": [{"role": "user", "content": "first"}]},
                    )
                )
                await turn1_entered.wait()
                t2 = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        headers={"x-session-id": "img-sess"},
                        json={
                            "model": "gemini-3.8-flash-high",
                            "messages": [
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "text", "text": "look"},
                                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                                    ],
                                }
                            ],
                        },
                    )
                )
                await asyncio.sleep(0)
                allow_turn1_finish.set()
                r1, r2 = await asyncio.gather(t1, t2)
                assert r1.status_code == 200
                assert r2.status_code == 200

    asyncio.run(_run())
    assert len(turn2_files) == 1
    assert turn2_files[0].endswith(".png")


def test_temp_image_dir_cleaned_up_on_validation_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    b64_png = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")

    async def _run():
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=object()):
            transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                for stream_flag in (False, True):
                    res = await client.post(
                        "/v1/chat/completions",
                        headers={"x-session-id": f"bad-img-{stream_flag}"},
                        json={
                            "model": "gemini-3.8-flash-high",
                            "stream": stream_flag,
                            "messages": [
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,!!!not_base64!!!"}},
                                    ],
                                }
                            ],
                        },
                    )
                    assert res.status_code == 400

    asyncio.run(_run())
    assert glob.glob(str(tmp_path / "agy_img_*")) == []


def test_session_reset_during_active_request_prevents_recreation():
    turn_entered = asyncio.Event()
    allow_turn_finish = asyncio.Event()
    purged = []

    class FakeClient:
        async def chat(self, prompt, conversation_id=None, **kwargs):
            turn_entered.set()
            await allow_turn_finish.wait()
            return ChatResponse(text="done", conversation_id="cid-stale-after-reset")

    async def _run():
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=FakeClient()), patch(
            "antigravity_sdk.bridge.routes.purge_conversation_artifacts",
            side_effect=lambda cid: purged.append(cid),
        ):
            transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                t1 = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        headers={"x-session-id": "reset-race"},
                        json={"model": "gemini-3.8-flash-high", "messages": [{"role": "user", "content": "hi"}]},
                    )
                )
                await turn_entered.wait()
                reset_res = await client.post("/v1/conversations/reset", json={})
                assert reset_res.status_code == 200
                allow_turn_finish.set()
                r1 = await t1
                assert r1.status_code == 200

    asyncio.run(_run())
    assert "reset-race" not in sessions._session_map
    assert "cid-stale-after-reset" in purged


def test_session_lifecycle_create_restore_expire_and_delete(tmp_path, monkeypatch):
    sessions._session_map["s1"] = "cid-1"
    sessions._session_last_used["s1"] = 100.0
    sessions._session_map["s2"] = "cid-2"
    sessions._session_last_used["s2"] = 500.0
    monkeypatch.setattr(sessions, "SESSION_TTL_SECONDS", 50.0)
    evicted = sessions.prune_stale_sessions(now=510.0)
    assert evicted == ["cid-1"]
    assert "s1" not in sessions._session_map
    assert sessions._session_map["s2"] == "cid-2"

    # Persistence restore
    sessions.save_session_map(sessions._session_map)
    assert sessions.load_session_map() == {"s2": "cid-2"}

    # Delete endpoint
    async def _run_delete():
        with patch("antigravity_sdk.bridge.routes.purge_conversation_artifacts"):
            transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                res = await client.delete("/v1/conversations/s2")
                assert res.status_code == 200
                assert res.json()["conversation_id"] == "cid-2"

    asyncio.run(_run_delete())
    assert "s2" not in sessions._session_map


def test_concurrent_purge_metadata_is_thread_safe(tmp_path, monkeypatch):
    import json

    cache_dir = tmp_path / ".gemini" / "antigravity-cli" / "cache"
    cache_dir.mkdir(parents=True)
    meta_file = cache_dir / "conversation_metadata.json"
    cids = [f"cid-{i}" for i in range(20)]
    meta_file.write_text(json.dumps({"conversations": {c: {"title": c} for c in cids}}), encoding="utf-8")

    orig_expanduser = os.path.expanduser
    monkeypatch.setattr(
        os.path,
        "expanduser",
        lambda p: str(tmp_path / p[2:]) if p.startswith("~/") else orig_expanduser(p),
    )

    async def _run():
        await asyncio.gather(*(asyncio.to_thread(sessions.purge_conversation_artifacts, c) for c in cids))

    asyncio.run(_run())
    remaining = json.loads(meta_file.read_text(encoding="utf-8"))["conversations"]
    assert remaining == {}


def test_reset_conversations_clears_cid_homes(tmp_path):
    from antigravity_sdk.bridge import routes, sessions

    sessions.touch_session("custom-home-sess", "cid-custom-1", home=str(tmp_path))
    assert "cid-custom-1" in sessions._cid_homes

    async def _run():
        with patch("antigravity_sdk.bridge.routes.purge_conversation_artifacts"):
            await routes.reset_conversations()

    asyncio.run(_run())
    assert sessions._cid_homes == {}


def test_session_rotation_persists_and_purges_old_cid(tmp_path, monkeypatch):
    import json
    from antigravity_sdk.bridge import routes, sessions

    session_file = tmp_path / "sessions.json"
    monkeypatch.setattr(sessions, "SESSION_FILE", str(session_file))
    purged = []
    sessions.touch_session("rot-sess", "cid-old")
    sessions._system_hashes["rot-sess"] = "old-hash"
    sessions.save_session_map(dict(sessions._session_map))

    class FailingClient:
        async def chat(self, **kwargs):
            raise RuntimeError("boom after rotation")

    async def _run():
        with patch("antigravity_sdk.bridge.routes.get_client", return_value=FailingClient()), patch(
            "antigravity_sdk.bridge.routes.purge_conversation_artifacts",
            side_effect=lambda cid, home=None: purged.append(cid),
        ):
            transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                res = await client.post(
                    "/v1/chat/completions",
                    headers={"x-session-id": "rot-sess"},
                    json={"model": "gemini-4-hydrogen-low", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert res.status_code == 500

    asyncio.run(_run())
    assert purged == ["cid-old"]
    assert "rot-sess" not in json.loads(session_file.read_text(encoding="utf-8"))
