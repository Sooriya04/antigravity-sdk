from __future__ import annotations

import asyncio
import json
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from antigravity_sdk.bridge import jobs, sessions
from antigravity_sdk.bridge.app import app
from antigravity_sdk.bridge.models import ChatCompletionRequest, ChatMessage
from antigravity_sdk.bridge.prompting import (
    extract_prompt_and_conversation,
    format_tools_instruction,
    parse_tool_calls,
)
from antigravity_sdk.types import ChatResponse, ResultEvent, TextDeltaEvent, Usage


SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "fact_store",
            "description": "Store or search durable facts in Holographic memory. " + ("x" * 300),
            "parameters": {
                "type": "object",
                "properties": {"action": {"type": "string"}, "query": {"type": "string"}},
                "required": ["action"],
            },
        },
    }
]


@pytest.fixture(autouse=True)
def _clean_state():
    sessions._session_map.clear()
    sessions._system_hashes.clear()
    sessions._session_history_hashes.clear()
    sessions._cid_usage.clear()
    sessions._cid_turns.clear()
    sessions._session_configs.clear()
    sessions._session_temp_cwds.clear()
    jobs._jobs.clear()
    jobs._job_finished_at.clear()
    jobs._active_job_tasks.clear()
    jobs.set_accepting_jobs(True)
    yield


def test_tool_schema_injection_and_tool_history_formatting():
    instr_required = format_tools_instruction(SAMPLE_TOOLS, tool_choice="required")
    assert "MUST emit at least one tool call" in instr_required
    assert "fact_store" in instr_required
    assert "..." in instr_required  # description truncated

    instr_none = format_tools_instruction(SAMPLE_TOOLS, tool_choice="none")
    assert "do NOT call any tools" in instr_none

    instr_forced = format_tools_instruction(
        SAMPLE_TOOLS,
        tool_choice={"type": "function", "function": {"name": "fact_store"}},
    )
    assert "MUST call the tool 'fact_store'" in instr_forced

    req = ChatCompletionRequest(
        model="gemini-helium-low",
        tools=SAMPLE_TOOLS,
        tool_choice="auto",
        messages=[
            ChatMessage(role="user", content="Remember I like coffee."),
            ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "fact_store", "arguments": '{"action":"store"}'},
                    }
                ],
            ),
            ChatMessage(
                role="tool",
                tool_call_id="call_1",
                name="fact_store",
                content='{"saved": true}',
            ),
            ChatMessage(role="user", content="Did you save it?"),
        ],
    )
    prompt, conv_id, _, ephemeral, _ = extract_prompt_and_conversation(
        req, {"x-session-id": "tool-sess"}
    )
    assert conv_id is None
    assert ephemeral is True
    assert "[EXTERNAL TOOLS — IMPORTANT]" in prompt
    assert "Assistant tool_calls:" in prompt
    assert "Tool result (id=call_1, name=fact_store): {\"saved\": true}" in prompt


def test_parse_tool_calls_variants():
    tagged = parse_tool_calls(
        '<tool_calls>{"tool_calls":[{"name":"fact_store","arguments":{"action":"search","query":"coffee"}}]}</tool_calls>'
    )
    assert tagged is not None
    assert len(tagged) == 1
    assert tagged[0]["type"] == "function"
    assert tagged[0]["id"].startswith("call_")
    assert tagged[0]["function"]["name"] == "fact_store"
    assert json.loads(tagged[0]["function"]["arguments"]) == {"action": "search", "query": "coffee"}

    assert parse_tool_calls("Just a normal answer with no tools.") is None


def test_chat_completions_non_streaming_tool_calls_and_read_only_mode():
    seen_kwargs = {}

    async def fake_chat(prompt, **kwargs):
        seen_kwargs.update(kwargs)
        return ChatResponse(
            text='<tool_calls>{"tool_calls":[{"name":"fact_store","arguments":{"action":"search"}}]}</tool_calls>',
            conversation_id="cid-t1",
            usage=Usage(input_tokens=100, output_tokens=20, total_tokens=120),
        )

    mock_client = MagicMock()
    mock_client.chat = fake_chat

    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
        client = TestClient(app)
        res = client.post(
            "/v1/chat/completions",
            headers={"x-session-id": "hermes-tool-1"},
            json={
                "model": "gemini-helium-low",
                "tools": SAMPLE_TOOLS,
                "tool_choice": "auto",
                "messages": [{"role": "user", "content": "check my facts"}],
            },
        )
    assert res.status_code == 200
    body = res.json()
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    assert choice["message"]["tool_calls"][0]["function"]["name"] == "fact_store"
    assert seen_kwargs["dangerously_skip_permissions"] is False
    assert seen_kwargs["mode"] == "plan"
    assert "hermes-tool-1" not in sessions._session_map


def test_chat_completions_streaming_sse_tool_calls():
    seen_kwargs = {}

    async def fake_stream(prompt, **kwargs):
        seen_kwargs.update(kwargs)
        yield TextDeltaEvent(event_type="text_delta", conversation_id="cid-s1", text="<tool_calls>")
        yield TextDeltaEvent(
            event_type="text_delta",
            conversation_id="cid-s1",
            text='{"tool_calls":[{"name":"fact_store","arguments":{"action":"get"}}]}</tool_calls>',
        )
        yield ResultEvent(
            event_type="result",
            conversation_id="cid-s1",
            status="SUCCESS",
            usage=Usage(input_tokens=50, output_tokens=15, total_tokens=65),
        )

    mock_client = MagicMock()
    mock_client.stream_events = fake_stream

    with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
        client = TestClient(app)
        res = client.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-helium-low",
                "stream": True,
                "tools": SAMPLE_TOOLS,
                "messages": [{"role": "user", "content": "get facts"}],
            },
        )
    assert res.status_code == 200
    assert seen_kwargs["dangerously_skip_permissions"] is False
    assert seen_kwargs["mode"] == "plan"

    events = [
        json.loads(line[len("data: "):])
        for line in res.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    tool_chunks = [e for e in events if e["choices"] and e["choices"][0]["delta"].get("tool_calls")]
    assert len(tool_chunks) == 1
    tc = tool_chunks[0]["choices"][0]["delta"]["tool_calls"][0]
    assert tc["index"] == 0
    assert tc["function"]["name"] == "fact_store"
    finish_reasons = [e["choices"][0]["finish_reason"] for e in events if e["choices"] and e["choices"][0]["finish_reason"]]
    assert finish_reasons == ["tool_calls"]
    assert "data: [DONE]" in res.text


def test_jobs_route_keeps_accept_edits_skip_permissions_and_continue_recent():
    seen_kwargs = {}

    async def fake_chat(prompt, **kwargs):
        seen_kwargs.update(kwargs)
        return ChatResponse(text="edited repo", conversation_id="cid-job-1")

    mock_client = MagicMock()
    mock_client.chat = fake_chat

    async def _run():
        created = jobs.create_job({"prompt": "fix bug", "model": "gemini-helium-low"}, lambda: mock_client)
        await asyncio.gather(*list(jobs._active_job_tasks))
        return jobs.get_job(created["job_id"])

    result = asyncio.run(_run())
    assert result["status"] == "completed"
    assert seen_kwargs["dangerously_skip_permissions"] is True
    assert seen_kwargs["mode"] == "accept-edits"
    assert seen_kwargs["continue_recent"] is True


def test_session_rotates_on_max_turns_and_max_input_tokens(monkeypatch):
    sessions._session_map["rot-turns"] = "cid-old-turns"
    sessions._cid_turns["cid-old-turns"] = 3
    monkeypatch.setattr(sessions, "SESSION_MAX_TURNS", 3)
    monkeypatch.setattr(sessions, "SESSION_MAX_INPUT_TOKENS", 0)

    rotated = []
    req1 = ChatCompletionRequest(
        model="gemini-helium-low",
        messages=[
            ChatMessage(role="user", content="1"),
            ChatMessage(role="assistant", content="a1"),
            ChatMessage(role="user", content="2"),
        ],
    )
    _, conv1, _, _, _ = extract_prompt_and_conversation(
        req1, {"x-session-id": "rot-turns"}, rotated_cid_holder=rotated
    )
    assert conv1 is None
    assert rotated == ["cid-old-turns"]
    assert "rot-turns" not in sessions._session_map

    sessions._session_map["rot-tokens"] = "cid-old-tokens"
    sessions._cid_usage["cid-old-tokens"] = (250_000, 1_000, 251_000)
    monkeypatch.setattr(sessions, "SESSION_MAX_TURNS", 0)
    monkeypatch.setattr(sessions, "SESSION_MAX_INPUT_TOKENS", 200_000)

    rotated2 = []
    _, conv2, _, _, _ = extract_prompt_and_conversation(
        req1, {"x-session-id": "rot-tokens"}, rotated_cid_holder=rotated2
    )
    assert conv2 is None
    assert rotated2 == ["cid-old-tokens"]
    assert "rot-tokens" not in sessions._session_map


def test_flattened_prompt_trims_oldest_messages_and_preserves_tools_system_latest(monkeypatch, caplog):
    import logging

    monkeypatch.setenv("AGY_BRIDGE_MAX_PROMPT_CHARS", "1200")
    sys_msg = ChatMessage(role="system", content="You are a precise assistant.")
    old1 = ChatMessage(role="user", content="OLD_MSG_1 " + ("a" * 500))
    old2 = ChatMessage(role="assistant", content="OLD_MSG_2 " + ("b" * 500))
    recent = ChatMessage(role="assistant", content="RECENT_REPLY_OK")
    latest = ChatMessage(role="user", content="LATEST_USER_TURN_MUST_SURVIVE")

    req = ChatCompletionRequest(
        model="gemini-helium-low",
        tools=SAMPLE_TOOLS,
        messages=[sys_msg, old1, old2, recent, latest],
    )
    with caplog.at_level(logging.WARNING, logger="antigravity.bridge.prompting"):
        prompt, conv_id, _, ephemeral, _ = extract_prompt_and_conversation(
            req, {"x-session-id": "trim-sess"}
        )

    assert conv_id is None
    assert ephemeral is True
    assert "[EXTERNAL TOOLS — IMPORTANT]" in prompt
    assert "System: You are a precise assistant." in prompt
    assert "OLD_MSG_1" not in prompt
    assert "OLD_MSG_2" not in prompt
    assert "[... 2 earlier messages omitted to fit prompt budget ...]" in prompt
    assert "Assistant: RECENT_REPLY_OK" in prompt
    assert prompt.endswith("User: LATEST_USER_TURN_MUST_SURVIVE")
    assert len(prompt) <= 1200
    assert any("trim-sess" in r.message and "dropped 2 earlier messages" in r.message for r in caplog.records)


def test_flattened_prompt_within_budget_untouched(monkeypatch, caplog):
    import logging

    monkeypatch.setenv("AGY_BRIDGE_MAX_PROMPT_CHARS", "50000")
    req = ChatCompletionRequest(
        model="gemini-helium-low",
        tools=SAMPLE_TOOLS,
        messages=[
            ChatMessage(role="system", content="Sys rule."),
            ChatMessage(role="user", content="Turn 1"),
            ChatMessage(role="assistant", content="Reply 1"),
            ChatMessage(role="user", content="Turn 2"),
        ],
    )
    with caplog.at_level(logging.WARNING, logger="antigravity.bridge.prompting"):
        prompt, _, _, _, _ = extract_prompt_and_conversation(req, {"x-session-id": "ok-sess"})

    assert "omitted to fit prompt budget" not in prompt
    assert "User: Turn 1" in prompt
    assert "Assistant: Reply 1" in prompt
    assert "User: Turn 2" in prompt
    assert not any("Trimmed flattened prompt" in r.message for r in caplog.records)


def test_flattened_prompt_trim_disabled_when_zero(monkeypatch):
    monkeypatch.setenv("AGY_BRIDGE_MAX_PROMPT_CHARS", "0")
    big = "x" * 2000
    req = ChatCompletionRequest(
        model="gemini-helium-low",
        tools=SAMPLE_TOOLS,
        messages=[
            ChatMessage(role="system", content="Sys."),
            ChatMessage(role="user", content=f"OLD_{big}"),
            ChatMessage(role="user", content="LATEST"),
        ],
    )
    prompt, _, _, _, _ = extract_prompt_and_conversation(req, {"x-session-id": "no-trim"})
    assert "omitted to fit prompt budget" not in prompt
    assert f"OLD_{big}" in prompt
    assert "User: LATEST" in prompt


def test_flattened_prompt_never_drops_latest_even_when_over_budget(monkeypatch, caplog):
    import logging

    monkeypatch.setenv("AGY_BRIDGE_MAX_PROMPT_CHARS", "100")
    req = ChatCompletionRequest(
        model="gemini-helium-low",
        tools=SAMPLE_TOOLS,
        messages=[
            ChatMessage(role="system", content="Sys rules here."),
            ChatMessage(role="user", content="EARLY_DROP_ME"),
            ChatMessage(role="user", content="FINAL_MUST_KEEP"),
        ],
    )
    with caplog.at_level(logging.WARNING, logger="antigravity.bridge.prompting"):
        prompt, _, _, _, _ = extract_prompt_and_conversation(req, {"x-session-id": "tiny-budget"})

    assert "[EXTERNAL TOOLS — IMPORTANT]" in prompt
    assert "System: Sys rules here." in prompt
    assert "EARLY_DROP_ME" not in prompt
    assert "[... 1 earlier message omitted to fit prompt budget ...]" in prompt
    assert prompt.endswith("User: FINAL_MUST_KEEP")
    assert any("dropped 1 earlier message" in r.message for r in caplog.records)


def test_default_max_prompt_chars_is_180k():
    from antigravity_sdk.bridge import prompting

    assert prompting._DEFAULT_MAX_PROMPT_CHARS == 180_000


def test_flattened_prompt_clips_old_tool_outputs_first_and_pins_latest_user(monkeypatch, caplog):
    import logging

    monkeypatch.setenv("AGY_BRIDGE_MAX_PROMPT_CHARS", "9000")
    msgs = [
        ChatMessage(role="system", content="System instructions."),
        ChatMessage(role="user", content="ACTIVE_USER_REQUEST_MUST_STAY"),
    ]
    for i in range(10):
        msgs.append(ChatMessage(role="assistant", content=f"Reading file {i}"))
        msgs.append(ChatMessage(role="tool", name="read_file", tool_call_id=f"c{i}", content=f"FILE_{i}_" + ("x" * 1500)))

    req = ChatCompletionRequest(model="gemini-helium-low", tools=SAMPLE_TOOLS, messages=msgs)
    with caplog.at_level(logging.WARNING, logger="antigravity.bridge.prompting"):
        prompt, _, _, _, _ = extract_prompt_and_conversation(req, {"x-session-id": "tool-clip-sess"})

    assert len(prompt) <= 9000
    assert "User: ACTIVE_USER_REQUEST_MUST_STAY" in prompt
    assert "[... tool output truncated ...]" in prompt
    assert f"FILE_9_{'x' * 1500}" in prompt
    assert "omitted to fit prompt budget" not in prompt
    assert any("clipped" in r.message and "tool outputs" in r.message for r in caplog.records)


def test_flattened_prompt_pins_latest_user_even_when_tool_loop_drops_intermediate(monkeypatch, caplog):
    import logging

    monkeypatch.setenv("AGY_BRIDGE_MAX_PROMPT_CHARS", "1500")
    msgs = [
        ChatMessage(role="system", content="Sys."),
        ChatMessage(role="user", content="VERY_OLD_USER_TURN"),
        ChatMessage(role="assistant", content="VERY_OLD_ASST_TURN"),
        ChatMessage(role="user", content="CURRENT_PINNED_USER_ASK"),
    ]
    for i in range(5):
        msgs.append(ChatMessage(role="assistant", content=f"INTERMEDIATE_ASST_{i} " + ("a" * 300)))
        msgs.append(ChatMessage(role="tool", name="read_file", tool_call_id=f"t{i}", content=f"TOOL_{i}_" + ("b" * 300)))

    req = ChatCompletionRequest(model="gemini-helium-low", tools=SAMPLE_TOOLS, messages=msgs)
    with caplog.at_level(logging.WARNING, logger="antigravity.bridge.prompting"):
        prompt, _, _, _, _ = extract_prompt_and_conversation(req, {"x-session-id": "pin-user-sess"})

    assert "System: Sys." in prompt
    assert "VERY_OLD_USER_TURN" not in prompt
    assert "User: CURRENT_PINNED_USER_ASK" in prompt
    assert "TOOL_4_" in prompt
    assert "omitted to fit prompt budget" in prompt
    assert any("dropped" in r.message and "pin-user-sess" in r.message for r in caplog.records)
