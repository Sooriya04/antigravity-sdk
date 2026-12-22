# Connecting Agents, Gateways, and Frameworks (`agy-bridge`)

`agy-bridge` exposes an OpenAI-compatible API at `http://127.0.0.1:18790/v1` (`/v1/models`, `/v1/chat/completions`, `/v1/jobs`). Any tool that supports a custom OpenAI `base_url` can connect to it.

## 1. Start the Bridge

Authentication is **on by default**:

```bash
AGY_BRIDGE_API_KEY="my-local-key" agy-bridge --port 18790
```

*(For local testing without auth, pass `--no-auth`. If a browser-based UI connects from another origin, set `AGY_BRIDGE_CORS_ORIGINS="http://localhost:3000"`.)*

---

## 2. Important: How `tools` / `tool_calls` Work

`agy` is a full agent CLI, not a raw stateless LLM API:

- `POST /v1/chat/completions` **ignores** incoming OpenAI `tools`, `tool_choice`, and `parallel_tool_calls` (unless `AGY_BRIDGE_STRICT_PARAMS=1`, which rejects them with `400`).
- `agy-bridge` **does not** emit OpenAI `tool_calls` JSON back to the caller; `agy` runs its own internal tools inside its session workdir instead.

**What this means in practice:**
- **Works great today:** Chat UIs (Open WebUI, Chatbox), LLM routers/chains (LiteLLM, LangChain), OpenAI SDKs, and **Hermes / OpenClaw** when using `agy-bridge` as a chat or delegated-agent backend.
- **Limitation:** External coding harnesses that rely on driving their **own** bash/file tools via OpenAI `tool_calls` (such as Pi Agent, Cline, or Roo Code) can chat through `agy-bridge`, but cannot trigger their own tools. For full agentic tool control, use [`antigravity-sdk`](sdk.md) directly (`stream_events()`) or [`POST /v1/jobs`](bridge.md).

---

## 3. Connection Recipes

### Hermes / OpenClaw / Custom OpenAI-Compatible Gateways
Point the gateway's custom OpenAI provider at:

- **Base URL:** `http://127.0.0.1:18790/v1`
- **API Key:** `my-local-key` (matches `AGY_BRIDGE_API_KEY`)
- **Model:** `gemini-helium-high` (or `auto`, or any ID returned by `GET /v1/models`)
- **Multi-turn session header (optional):** `x-session-id: <thread-or-channel-id>` (note: `user` and `prompt_cache_key` are not used for session persistence).

### Official OpenAI Python Client

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:18790/v1",
    api_key="my-local-key",
)

resp = client.chat.completions.create(
    model="gemini-helium-high",
    messages=[{"role": "user", "content": "Summarize this."}],
    extra_headers={"x-session-id": "my-thread-1"},
)
print(resp.choices[0].message.content)
```

### LangChain (`langchain-openai`)

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    base_url="http://127.0.0.1:18790/v1",
    api_key="my-local-key",
    model="gemini-helium-high",
)
print(llm.invoke("Hello from LangChain!").content)
```

### LiteLLM

```python
import litellm

resp = litellm.completion(
    model="openai/gemini-helium-high",
    api_base="http://127.0.0.1:18790/v1",
    api_key="my-local-key",
    messages=[{"role": "user", "content": "Hello from LiteLLM!"}],
)
print(resp.choices[0].message.content)
```

### Open WebUI / Browser Chat UIs
1. Start the bridge with the UI's origin allowed:
   ```bash
   AGY_BRIDGE_API_KEY="my-local-key" \
   AGY_BRIDGE_CORS_ORIGINS="http://localhost:3000" \
   agy-bridge --port 18790
   ```
2. In the UI's OpenAI connection settings, set **API Base URL** to `http://127.0.0.1:18790/v1` and **API Key** to `my-local-key`.

### Delegated Agentic Work (`/v1/jobs`)
If an external agent or script wants `agy` to run a long-running task inside an allowed workspace (requires `AGY_BRIDGE_ALLOW_CWD_OVERRIDE=1` and `AGY_BRIDGE_ALLOWED_CWDS`):

```bash
curl -X POST http://127.0.0.1:18790/v1/jobs \
  -H "Authorization: Bearer my-local-key" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Run pytest and summarize failures", "model": "gemini-helium-high", "cwd": "/path/to/repo"}'
```
