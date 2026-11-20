import unittest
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
)
from antigravity_sdk.bridge.models import ChatCompletionRequest, ChatMessage
from antigravity_sdk.bridge.app import app


class TestAntigravitySDK(unittest.TestCase):
    def test_find_agy_binary(self):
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
        self.assertEqual(clean_model_name("auto"), "gemini-3.8-flash-high")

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
        req = ChatCompletionRequest(
            messages=[
                ChatMessage(role="system", content="You are Barb."),
                ChatMessage(role="user", content="Hello"),
            ]
        )
        prompt, target_conv, session_key, ephemeral = extract_prompt_and_conversation(
            req, {"x-conversation-id": "test_session"}
        )
        self.assertEqual(target_conv, "mock_conv_123")
        self.assertIn("System Context & Instructions:\nYou are Barb.", prompt)
        self.assertIn("User: Hello", prompt)

    def test_bridge_api_endpoints(self):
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
        self.assertIn("gemini-3.8-flash-low", ids)

        # Conversations
        res = client.get("/v1/conversations")
        self.assertEqual(res.status_code, 200)
        self.assertIn("sessions", res.json())


if __name__ == "__main__":
    unittest.main()
