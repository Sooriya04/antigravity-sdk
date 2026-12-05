import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient

from antigravity_sdk.process import find_agy_binary
from antigravity_sdk.types import Usage, ChatResponse, TextDeltaEvent
from antigravity_sdk.bridge.sse import format_sse_chunk, format_sse_done
from antigravity_sdk.bridge.routes import (
    clean_model_name,
    extract_content_text,
    is_ephemeral_request,
    extract_prompt_and_conversation,
    _session_map,
    _system_hashes,
)
from antigravity_sdk.bridge.models import ChatCompletionRequest, ChatMessage
from antigravity_sdk.bridge.app import app


class TestAntigravitySDK(unittest.TestCase):
    def test_find_agy_binary(self):
        with patch("shutil.which", return_value="/usr/local/bin/agy"):
            binary = find_agy_binary()
            self.assertTrue(binary.endswith("agy"))

    def test_usage_from_dict(self):
        data = {
            "input_tokens": 100,
            "output_tokens": 50,
            "thinking_tokens": 20,
            "total_tokens": 150,
        }
        usage = Usage.from_dict(data)
        self.assertEqual(usage.input_tokens, 100)
        self.assertEqual(usage.output_tokens, 50)
        self.assertEqual(usage.total_tokens, 150)

    def test_text_delta_event(self):
        evt = TextDeltaEvent(event_type="text_delta", text="hello", step_index=1)
        self.assertEqual(evt.text, "hello")
        self.assertEqual(evt.step_index, 1)

    def test_clean_model_name(self):
        self.assertEqual(clean_model_name("antigravity/gemini-3.8-flash-high"), "gemini-3.8-flash-high")
        self.assertEqual(clean_model_name("ag/claude-sonnet-4-6"), "claude-sonnet-4-6")
        self.assertEqual(clean_model_name("auto"), "gemini-4-hydrogen-high")

    def test_sse_chunk(self):
        chunk = format_sse_chunk("chunk-1", "gemini-3.8-flash-high", "hello world")
        self.assertTrue(chunk.startswith("data: "))
        self.assertIn("hello world", chunk)
        self.assertEqual(format_sse_done(), "data: [DONE]\n\n")

    def test_extract_content_text(self):
        self.assertEqual(extract_content_text("simple text"), "simple text")
        blocks = [{"type": "text", "text": "part 1"}, {"type": "text", "text": "part 2"}]
        self.assertEqual(extract_content_text(blocks), "part 1 part 2")
        self.assertEqual(extract_content_text(["a", "b"]), "a b")

    def test_is_ephemeral_request(self):
        ephemeral_req = ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="You are a summarization agent. Compress text.")]
        )
        self.assertTrue(is_ephemeral_request(ephemeral_req))

        normal_req = ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="Hello Barb!")]
        )
        self.assertFalse(is_ephemeral_request(normal_req))

    def test_system_prompt_preservation_on_resume(self):
        # Simulate active session
        _session_map["test_session"] = "mock_conv_123"
        _system_hashes.pop("test_session", None)
        req = ChatCompletionRequest(
            messages=[
                ChatMessage(role="system", content="You are Barb."),
                ChatMessage(role="user", content="Hello"),
            ]
        )
        prompt, target_conv, session_key, ephemeral, pending_hash = extract_prompt_and_conversation(
            req, {"x-conversation-id": "test_session"}
        )
        self.assertEqual(target_conv, "mock_conv_123")
        self.assertIn("System Context & Instructions:\nYou are Barb.", prompt)
        self.assertIn("User: Hello", prompt)
        self.assertTrue(pending_hash)

        # Hash is NOT committed until turn succeeds
        self.assertNotIn("test_session", _system_hashes)
        _system_hashes["test_session"] = pending_hash

        # Unchanged system prompt on next turn sends only user message
        req2 = ChatCompletionRequest(
            messages=[
                ChatMessage(role="system", content="You are Barb."),
                ChatMessage(role="user", content="Hello again"),
            ]
        )
        prompt2, _, _, _, pending_hash2 = extract_prompt_and_conversation(
            req2, {"x-conversation-id": "test_session"}
        )
        self.assertEqual(prompt2, "Hello again")
        self.assertEqual(pending_hash2, "")

        # Changed system prompt triggers refresh
        req3 = ChatCompletionRequest(
            messages=[
                ChatMessage(role="system", content="You are Verity."),
                ChatMessage(role="user", content="Status?"),
            ]
        )
        prompt3, _, _, _, pending_hash3 = extract_prompt_and_conversation(
            req3, {"x-conversation-id": "test_session"}
        )
        self.assertIn("System Context & Instructions:\nYou are Verity.", prompt3)
        self.assertIn("User: Status?", prompt3)
        self.assertTrue(pending_hash3)

    def test_run_agy_stream_raises_on_nonzero_exit(self):
        from antigravity_sdk.process import run_agy_stream

        mock_proc = MagicMock()
        mock_proc.returncode = 1
        mock_proc.stdin = MagicMock()
        mock_proc.stdin.drain = AsyncMock()
        mock_proc.stdout = MagicMock()
        mock_proc.stdout.readline = AsyncMock(return_value=b"")
        mock_proc.stderr = MagicMock()
        mock_proc.stderr.read = AsyncMock(return_value=b"auth failed")
        mock_proc.wait = AsyncMock(return_value=1)

        async def _run():
            with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=mock_proc)):
                async for _ in run_agy_stream("hello", agy_path="/usr/bin/agy"):
                    pass

        with self.assertRaises(RuntimeError) as ctx:
            asyncio.run(_run())
        self.assertIn("auth failed", str(ctx.exception))

    def test_bridge_api_endpoints(self):
        async def fake_list_models():
            return ["gemini-4-hydrogen-low"]

        mock_client = MagicMock()
        mock_client.list_models = fake_list_models

        with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
            client = TestClient(app)
            # Health check
            res = client.get("/health")
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["status"], "ok")

            # Models
            res = client.get("/v1/models")
            self.assertEqual(res.status_code, 200)
            data = res.json()["data"]
            self.assertTrue(len(data) > 0)
            ids = [m["id"] for m in data]
            self.assertIn("gemini-4-hydrogen-low", ids)

            # Conversations
            res = client.get("/v1/conversations")
            self.assertEqual(res.status_code, 200)
            self.assertIn("sessions", res.json())

    def test_async_client_chat_aggregates_events(self):
        from antigravity_sdk.client import AsyncAntigravity
        from antigravity_sdk.types import ResultEvent, TextDeltaEvent, ToolCallEvent, ToolResultEvent, Usage

        async def fake_stream(*args, **kwargs):
            yield TextDeltaEvent(event_type="text_delta", conversation_id="c-1", text="Hello ")
            yield ToolCallEvent(
                event_type="tool_call",
                conversation_id="c-1",
                tool_name="run_command",
                parameters={"cmd": "ls"},
            )
            yield ToolResultEvent(
                event_type="tool_result",
                conversation_id="c-1",
                tool_name="run_command",
                output="ok",
                duration_seconds=0.1,
            )
            yield ResultEvent(
                event_type="result",
                conversation_id="c-1",
                response="Hello world",
                usage=Usage(input_tokens=5, output_tokens=3, total_tokens=8),
            )

        with patch("antigravity_sdk.client.run_agy_stream", side_effect=fake_stream):
            client = AsyncAntigravity(agy_path="/usr/bin/agy")
            resp = asyncio.run(client.chat("hi"))

        self.assertEqual(resp.text, "Hello ")
        self.assertEqual(resp.conversation_id, "c-1")
        self.assertEqual(len(resp.tool_calls), 1)
        self.assertEqual(resp.tool_calls[0].output, "ok")
        self.assertEqual(resp.usage.total_tokens, 8)

    def test_bridge_chat_completions_sse(self):
        from antigravity_sdk.types import ResultEvent, TextDeltaEvent, Usage

        async def fake_stream_events(*args, **kwargs):
            yield TextDeltaEvent(event_type="text_delta", conversation_id="c-2", text="Hi!")
            yield ResultEvent(
                event_type="result",
                conversation_id="c-2",
                response="Hi!",
                usage=Usage(input_tokens=2, output_tokens=1, total_tokens=3),
            )

        mock_client = MagicMock()
        mock_client.stream_events = fake_stream_events

        with patch("antigravity_sdk.bridge.routes.get_client", return_value=mock_client):
            client = TestClient(app)
            res = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gemini-4-hydrogen-low",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )

        self.assertEqual(res.status_code, 200)
        self.assertIn("Hi!", res.text)
        self.assertIn("data: [DONE]", res.text)

    def test_bridge_base64_image_extraction(self):
        import base64
        import os
        import shutil
        from antigravity_sdk.bridge.routes import extract_content_with_images

        b64_png = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
        holder = []
        try:
            text = extract_content_with_images(
                [
                    {"type": "text", "text": "Describe this:"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                ],
                holder,
            )
            self.assertIn("Describe this:", text)
            self.assertIn("[Attached image:", text)
            self.assertEqual(len(holder), 1)
            img_files = os.listdir(holder[0])
            self.assertEqual(len(img_files), 1)
            self.assertTrue(img_files[0].endswith(".png"))
        finally:
            if holder:
                shutil.rmtree(holder[0], ignore_errors=True)

    def test_bridge_delete_conversation(self):
        _session_map["test-sess"] = "cid-test-123"
        _system_hashes["test-sess"] = "hash-123"
        with patch("antigravity_sdk.bridge.routes.save_session_map"), patch(
            "antigravity_sdk.bridge.routes.purge_conversation_artifacts"
        ) as mock_purge:
            client = TestClient(app)
            res = client.delete("/v1/conversations/test-sess")
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["conversation_id"], "cid-test-123")
            mock_purge.assert_called_once_with("cid-test-123")

            res_404 = client.delete("/v1/conversations/test-sess")
            self.assertEqual(res_404.status_code, 404)


if __name__ == "__main__":
    unittest.main()
