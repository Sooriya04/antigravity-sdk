# Using the Official OpenAI SDK with `agy-bridge`

## 1. Start `agy-bridge`

```bash
AGY_BRIDGE_API_KEY="my-local-key" agy-bridge --port 18790
```

## 2. Python (`openai`)

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:18790/v1",
    api_key="my-local-key",
)

# Streaming with usage
stream = client.chat.completions.create(
    model="gemini-helium-high",
    messages=[{"role": "user", "content": "Write a haiku."}],
    stream=True,
    stream_options={"include_usage": True},
    extra_headers={"x-session-id": "my-session-1"},
)

for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
```
