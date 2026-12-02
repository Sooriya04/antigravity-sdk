# Antigravity SDK (`antigravity-sdk`)

> [!IMPORTANT]
> **Terms & Acceptable Use:** This SDK is an independent MIT-licensed wrapper around the official, unmodified **Antigravity (`agy`) CLI**. By using it, you are responsible for complying with **Google Antigravity's Terms of Service** (enforced by Antigravity, not by this project). Do not use this SDK or `agy-bridge` for credential/OAuth harvesting, quota pooling or reselling across multiple users, or bypassing rate limits — violating Antigravity's policy may result in Antigravity account suspension or ban.

A lightweight, powerful Python SDK and drop-in OpenAI-compatible bridge server wrapping the **Antigravity (`agy`) CLI** in headless mode.

Bring the full agentic capabilities of Antigravity—including Gemini 3.8 Flash, Claude Sonnet 4.6, subagents, and filesystem/terminal tools—into any Python application, Discord bot, Hermes Gateway, or standard OpenAI client.

---

## ⚡ Features

- 🐍 **Native Python SDK**: Simple, idiomatic `Antigravity` (sync) and `AsyncAntigravity` (async) clients.
- 🌊 **Real-Time Token Streaming**: True SSE & generator streaming directly from `agy`'s NDJSON output.
- 🛠️ **Agent Tool Interception**: Inspect and react to tool execution events (`run_command`, `view_file`, etc.) in real time.
- 🧵 **Multi-Turn Sessions**: Stateful `Conversation` tracking with automatic UUID mapping and token accounting.
- 🌐 **Drop-in OpenAI Bridge Server**: Run `agy-bridge --port 8090` to expose `/v1/chat/completions` and `/v1/models` to any OpenAI client or router.

---

## 🚀 Quickstart

### 1. Installation

```bash
git clone https://github.com/Sooriya04/antigravity-sdk.git
cd antigravity-sdk
pip install -e .
# Or with bridge server dependencies:
pip install -e ".[bridge]"
# Or with bridge + openai client:
pip install -e ".[all]"
```

*(Ensure `agy` is installed and authenticated on your machine: run `agy --version` to verify.)*

---

### 2. Python SDK Usage

#### Simple Chat

```python
from antigravity_sdk import Antigravity

client = Antigravity()
response = client.chat("Explain quantum entanglement in one sentence.")

print(response.text)
print(f"Tokens used: {response.usage.total_tokens}")
```

#### Real-Time Streaming

```python
import sys
from antigravity_sdk import Antigravity

client = Antigravity()

for token in client.stream("Write a haiku about midnight hacking."):
    sys.stdout.write(token)
    sys.stdout.flush()
print()
```

#### Async Client

```python
import asyncio
from antigravity_sdk import AsyncAntigravity

async def main():
    client = AsyncAntigravity()
    resp = await client.chat("Summarize what this repo does in one sentence.")
    print(resp.text)

asyncio.run(main())
```

#### CLI (`agy-sdk`)

```bash
agy-sdk chat "Explain this repository"
agy-sdk serve --port 8090
```

```python
from antigravity_sdk import Antigravity

client = Antigravity()
conv = client.conversation()

# Turn 1
r1 = conv.say("My name is Sooriya. Remember that.")
print(r1.text)

# Turn 2 (Context is maintained by agy conversation session)
r2 = conv.say("What is my name?")
print(r2.text)
```

#### Inspecting Tool Executions

```python
from antigravity_sdk import Antigravity, ToolCallEvent, ToolResultEvent

client = Antigravity()

for event in client.stream_events("List the current directory contents."):
    if isinstance(event, ToolCallEvent):
        print(f"🔧 Tool Invoked: {event.tool_name} -> {event.parameters}")
    elif isinstance(event, ToolResultEvent):
        print(f"✅ Tool Output ({event.duration_seconds:.2f}s):\n{event.output}")
```

---

## 🌉 OpenAI Bridge Server

Start the local bridge to expose an OpenAI-compatible REST API:

```bash
# Start server on default port 8090
agy-bridge --port 8090

# Or via python module:
python3 -m antigravity_sdk.bridge.server --port 8090
```

### Supported Endpoints

- `GET /v1/models` — Returns available models (`gemini-3.8-flash-high`, `claude-sonnet-4-6`, `auto`, etc.)
- `POST /v1/chat/completions` — Standard OpenAI completions endpoint (supports `stream: true` via SSE)
- `GET /v1/conversations` — Active conversation session mappings
- `GET /health` — Health check status

### Using with OpenAI Python Client

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8090/v1",
    api_key="not-needed",
)

stream = client.chat.completions.create(
    model="antigravity/gemini-3.8-flash-high",
    messages=[{"role": "user", "content": "Hello Antigravity!"}],
    stream=True,
)

for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
```

---

## 📁 Repository Structure

```
antigravity-sdk/
├── pyproject.toml
├── README.md
├── antigravity_sdk/
│   ├── __init__.py          # Public exports
│   ├── client.py            # Antigravity & AsyncAntigravity clients
│   ├── conversation.py      # Stateful Conversation classes
│   ├── process.py           # Subprocess & stream-json NDJSON parser
│   ├── types.py             # Event, Usage, and Response dataclasses
│   ├── cli.py               # agy-sdk CLI entrypoint
│   └── bridge/              # OpenAI Bridge server
│       ├── app.py           # FastAPI application
│       ├── models.py        # Pydantic OpenAI schemas
│       ├── routes.py        # /v1 API routes
│       ├── server.py        # Uvicorn launcher
│       └── sse.py           # SSE formatter
├── examples/
│   ├── 01_simple_chat.py
│   ├── 02_streaming.py
│   ├── 03_tools_and_events.py
│   ├── 04_multi_turn.py
│   └── 05_openai_compat.py
└── tests/
    └── test_client.py
```

---

## 📜 License
MIT License. Crafted with 🦇 by Barbara Vane & Sooriya.
