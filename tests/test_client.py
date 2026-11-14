import unittest
from antigravity_sdk.process import find_agy_binary
from antigravity_sdk.types import Usage, ChatResponse, TextDeltaEvent
from antigravity_sdk.bridge.sse import format_sse_chunk, format_sse_done
from antigravity_sdk.bridge.routes import clean_model_name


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


if __name__ == "__main__":
    unittest.main()
